import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import cast

import httpx

from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.providers._gemini_stream import read_stream_text
from agent_runtime.providers._json import decode_json
from agent_runtime.providers._retry import retry_model_request, validate_max_retries
from agent_runtime.providers._usage import read_usage


@dataclass(frozen=True)
class _GeminiToolCall(ToolCall):
    thought_steps: tuple[dict[str, object], ...] = field(repr=False)


@dataclass(frozen=True)
class _GeminiMessage(Message):
    steps: tuple[dict[str, object], ...] = field(repr=False, compare=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Message):
            return NotImplemented
        return self.role == other.role and self.content == other.content


class GeminiModel:
    """Send synchronous text and tool requests to the Gemini Interactions v1 API.

    Accept one optional system message at the beginning.
    The caller owns the supplied HTTPX client.
    """

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        client: httpx.Client,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key
        self._client = client

    def generate(self, messages: Sequence[ConversationItem]) -> Message:
        reply = self.generate_with_tools(messages, tools={})
        assert isinstance(reply, Message)
        return reply

    def generate_with_tools(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall:
        payload = _build_payload(self._model_name, messages, tools=tools)
        response = self._client.post(
            "https://generativelanguage.googleapis.com/v1/interactions",
            headers={"x-goog-api-key": self._api_key},
            json=payload,
            follow_redirects=False,
        )
        return _read_response(response, tools=tools)


class AsyncGeminiModel:
    """Send asynchronous text and tool requests to the Gemini Interactions v1 API.

    Accept one optional system message at the beginning.
    The caller owns the supplied HTTPX client.
    """

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        client: httpx.AsyncClient,
        max_retries: int = 0,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key
        self._client = client
        self._max_retries = validate_max_retries(max_retries)

    async def generate_async(self, messages: Sequence[ConversationItem]) -> Message:
        reply = await self.generate_with_tools_async(messages, tools={})
        assert isinstance(reply, Message)
        return reply

    async def stream_async(
        self, messages: Sequence[ConversationItem]
    ) -> AsyncGenerator[str]:
        """Yield text from one Gemini request without replaying visible output."""
        payload = _build_payload(self._model_name, messages, tools={})
        payload["stream"] = True

        async with self._client.stream(
            "POST",
            "https://generativelanguage.googleapis.com/v1/interactions",
            headers={"x-goog-api-key": self._api_key},
            json=payload,
            follow_redirects=False,
        ) as response:
            response.raise_for_status()
            async with aclosing(read_stream_text(response)) as stream:
                async for piece in stream:
                    yield piece

    async def generate_with_tools_async(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall:
        payload = _build_payload(self._model_name, messages, tools=tools)

        async def send_once() -> Message | ToolCall:
            response = await self._client.post(
                "https://generativelanguage.googleapis.com/v1/interactions",
                headers={"x-goog-api-key": self._api_key},
                json=payload,
                follow_redirects=False,
            )
            return _read_response(response, tools=tools)

        return await retry_model_request(send_once, max_retries=self._max_retries)


def _build_payload(
    model_name: str,
    messages: Sequence[ConversationItem],
    *,
    tools: Mapping[str, dict[str, object]],
) -> dict[str, object]:
    steps: list[dict[str, object]] = []
    payload: dict[str, object] = {
        "model": model_name,
        "input": steps,
        "store": False,
    }

    history = iter(messages)
    for index, message in enumerate(history):
        if isinstance(message, ToolResult):
            raise ValueError("Unexpected tool result without a call")

        if isinstance(message, ToolCall):
            result = next(history, None)
            if not isinstance(result, ToolResult) or result.call_id != message.call_id:
                raise ValueError("Expected a matching tool result")

            if isinstance(message, _GeminiToolCall):
                steps.extend(message.thought_steps)
            steps.append(
                {
                    "type": "function_call",
                    "id": message.call_id,
                    "name": message.name,
                    "arguments": message.arguments,
                }
            )
            value = result.result
            output = (
                value if isinstance(value, str) else json.dumps(value, allow_nan=False)
            )
            steps.append(
                {
                    "type": "function_result",
                    "name": message.name,
                    "call_id": message.call_id,
                    "result": output,
                }
            )
            continue

        if isinstance(message, _GeminiMessage):
            steps.extend(message.steps)
            continue

        if message.role is Role.SYSTEM:
            if index != 0:
                raise ValueError("Gemini supports only one leading system message")
            payload["system_instruction"] = message.content
            continue

        if message.role is Role.USER:
            step_type = "user_input"
        elif message.role is Role.ASSISTANT:
            step_type = "model_output"
        else:
            raise ValueError(f"Unsupported message role: {message.role!r}")

        steps.append(
            {
                "type": step_type,
                "content": [{"type": "text", "text": message.content}],
            }
        )

    if tools:
        payload["tools"] = [
            {"type": "function", "name": name, "parameters": schema}
            for name, schema in tools.items()
        ]

    return payload


def _read_response(
    response: httpx.Response,
    *,
    tools: Mapping[str, dict[str, object]],
) -> Message | ToolCall:
    response.raise_for_status()

    try:
        body = decode_json(response.content)
    except ValueError as exc:
        raise ValueError("Gemini response contains invalid JSON") from exc

    reply = _parse_response(body)
    if isinstance(reply, ToolCall) and reply.name not in tools:
        raise ValueError(f"Gemini requested an unadvertised tool: {reply.name!r}")
    return reply


def _require_object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return cast(dict[str, object], value)


def _require_array(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return cast(list[object], value)


def _parse_function_call(step: dict[str, object]) -> ToolCall:
    if step.get("type") != "function_call":
        raise ValueError("Expected a Gemini function call")

    call_id = step.get("id")
    name = step.get("name")

    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("Expected a non-empty function call id")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a non-empty function name")

    arguments = _require_object(step.get("arguments"), "Function arguments")
    return ToolCall(call_id=call_id, name=name, arguments=arguments)


def _parse_response(payload: object) -> Message | ToolCall:
    body = _require_object(payload, "Gemini response")
    reply = _parse_steps(body)
    raw_usage = body.get("usage")
    if not isinstance(raw_usage, dict):
        return reply

    counts = cast(dict[str, object], raw_usage)
    usage = read_usage(
        input_tokens=counts.get("total_input_tokens"),
        output_tokens=counts.get("total_output_tokens"),
        total_tokens=counts.get("total_tokens"),
    )
    return replace(reply, usage=usage)


def _parse_steps(body: dict[str, object]) -> Message | ToolCall:
    if body.get("status") == "completed":
        return _parse_completed(body)

    if body.get("status") == "requires_action":
        steps = _require_array(body.get("steps"), "Gemini steps")
        thoughts: list[dict[str, object]] = []

        for index, raw_step in enumerate(steps):
            step = _require_object(raw_step, "Gemini step")
            if step.get("type") == "thought":
                if "signature" in step:
                    signature = step["signature"]
                    if not isinstance(signature, str) or not signature.strip():
                        raise ValueError("Invalid Gemini thought signature")
                thoughts.append(step)
                continue

            if step.get("type") != "function_call" or index != len(steps) - 1:
                break

            call = _parse_function_call(step)
            if not thoughts:
                return call

            return _GeminiToolCall(
                call_id=call.call_id,
                name=call.name,
                arguments=call.arguments,
                thought_steps=tuple(thoughts),
            )

    raise ValueError("Expected a completed Gemini interaction or one function call")


def _parse_completed(body: dict[str, object]) -> Message:
    steps: list[dict[str, object]] = []
    chunks: list[str] = []

    for raw_step in _require_array(body.get("steps"), "Gemini steps"):
        step = _require_object(raw_step, "Gemini step")
        steps.append(step)
        step_type = step.get("type")

        if step_type == "thought":
            continue
        if step_type != "model_output":
            raise ValueError("Unsupported Gemini step")

        for raw_part in _require_array(
            step.get("content"), "Gemini model output content"
        ):
            part = _require_object(raw_part, "Gemini content part")

            if part.get("type") != "text":
                raise ValueError("Unsupported Gemini content part")

            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("Gemini text field must be a string")

            chunks.append(text)

    if not chunks:
        raise ValueError("Gemini response has no answer text")

    content = "".join(chunks)
    if any(step.get("type") == "thought" for step in steps):
        return _GeminiMessage(Role.ASSISTANT, content, tuple(steps))
    return Message(Role.ASSISTANT, content)
