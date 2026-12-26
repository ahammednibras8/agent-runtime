import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import cast

import httpx

from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.providers._json import decode_json
from agent_runtime.providers._openai_stream import read_stream_text
from agent_runtime.providers._retry import retry_model_request, validate_max_retries
from agent_runtime.providers._usage import read_usage


@dataclass(frozen=True)
class _OpenAIToolCall(ToolCall):
    """Keep reasoning items with the call that needs them for replay."""

    reasoning_items: tuple[dict[str, object], ...] = field(repr=False)


class OpenAIModel:
    """Send synchronous text and tool requests to the OpenAI Responses API."""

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
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            follow_redirects=False,
        )
        return _read_response(response, tools=tools)


class AsyncOpenAIModel:
    """Send asynchronous text and tool requests to the OpenAI Responses API."""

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
        """Yield text from one OpenAI request without replaying visible output."""
        payload = _build_payload(self._model_name, messages, tools={})
        payload["stream"] = True

        async with self._client.stream(
            "POST",
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {self._api_key}"},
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
                "https://api.openai.com/v1/responses",
                headers={"Authorization": f"Bearer {self._api_key}"},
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
    inputs: list[dict[str, object]] = []
    history = iter(messages)

    for item in history:
        if isinstance(item, Message):
            inputs.append({"role": item.role.value, "content": item.content})
            continue

        if not isinstance(item, ToolCall):
            raise ValueError("Unexpected tool result without a call")

        result = next(history, None)
        if not isinstance(result, ToolResult) or result.call_id != item.call_id:
            raise ValueError("Expected a matching tool result")

        if isinstance(item, _OpenAIToolCall):
            inputs.extend(item.reasoning_items)

        inputs.append(
            {
                "type": "function_call",
                "call_id": item.call_id,
                "name": item.name,
                "arguments": json.dumps(item.arguments, allow_nan=False),
            }
        )
        value = result.result
        output = value if isinstance(value, str) else json.dumps(value, allow_nan=False)
        inputs.append(
            {
                "type": "function_call_output",
                "call_id": result.call_id,
                "output": output,
            }
        )

    payload: dict[str, object] = {
        "model": model_name,
        "input": inputs,
        "store": False,
    }

    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "name": name,
                "parameters": schema,
                "strict": False,
            }
            for name, schema in tools.items()
        ]
        payload["parallel_tool_calls"] = False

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
        raise ValueError("OpenAI response contains invalid JSON") from exc

    reply = _parse_response(body)
    if isinstance(reply, ToolCall) and reply.name not in tools:
        raise ValueError(f"OpenAI requested an unadvertised tool: {reply.name!r}")
    return reply


def _require_object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return cast(dict[str, object], value)


def _require_array(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return cast(list[object], value)


def _parse_function_call(item: dict[str, object]) -> ToolCall:
    if item.get("type") != "function_call":
        raise ValueError("Expected an OpenAI function call")
    if item.get("status", "completed") != "completed":
        raise ValueError("Expected a completed OpenAI function call")

    call_id = item.get("call_id")
    name = item.get("name")
    raw = item.get("arguments")

    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("Expected a non-empty call_id")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a non-empty function name")
    if not isinstance(raw, str):
        raise ValueError("Function arguments must be a JSON string")

    arguments = _require_object(decode_json(raw), "Function arguments")
    return ToolCall(call_id=call_id, name=name, arguments=arguments)


def _parse_response(payload: object) -> Message | ToolCall:
    body = _require_object(payload, "OpenAI response")
    reply = _parse_output(body)
    raw_usage = body.get("usage")
    if not isinstance(raw_usage, dict):
        return reply

    counts = cast(dict[str, object], raw_usage)
    usage = read_usage(
        input_tokens=counts.get("input_tokens"),
        output_tokens=counts.get("output_tokens"),
        total_tokens=counts.get("total_tokens"),
    )
    return replace(reply, usage=usage)


def _parse_output(body: dict[str, object]) -> Message | ToolCall:
    status = body.get("status")
    if status in ("incomplete", "failed"):
        raise ValueError(f"OpenAI response is {status}")
    if status != "completed":
        raise ValueError("Expected a completed OpenAI response")

    output = _require_array(body.get("output"), "OpenAI output")
    chunks: list[str] = []
    reasoning: list[dict[str, object]] = []

    for raw_item in output:
        item = _require_object(raw_item, "OpenAI output item")
        item_type = item.get("type")

        if item_type == "reasoning":
            reasoning.append(item)
            continue

        if item_type == "function_call":
            if len(output) != len(reasoning) + 1:
                raise ValueError("Unsupported OpenAI output item")

            call = _parse_function_call(item)
            if not reasoning:
                return call

            for entry in reasoning:
                encrypted = entry.get("encrypted_content")
                if not isinstance(encrypted, str) or not encrypted.strip():
                    raise ValueError("Missing encrypted reasoning content")
                if entry.get("status", "completed") != "completed":
                    raise ValueError("Expected a completed reasoning item")

            return _OpenAIToolCall(
                call_id=call.call_id,
                name=call.name,
                arguments=call.arguments,
                reasoning_items=tuple(reasoning),
            )

        if item_type != "message":
            raise ValueError("Unsupported OpenAI output item")
        if item.get("role") != "assistant" or item.get("status") != "completed":
            raise ValueError("Expected a completed assistant message")

        for raw_part in _require_array(item.get("content"), "Assistant content"):
            part = _require_object(raw_part, "Assistant content part")
            part_type = part.get("type")
            if part_type == "refusal":
                raise ValueError("OpenAI response contains a refusal")
            if part_type != "output_text":
                raise ValueError("Unsupported OpenAI assistant content part")

            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("OpenAI output_text text field must be a string")
            chunks.append(text)

    if not chunks:
        raise ValueError("OpenAI response has no output_text")
    return Message(role=Role.ASSISTANT, content="".join(chunks))
