from collections.abc import Sequence
from typing import cast

import httpx

from agent_runtime.messages import ConversationItem, Message, Role


class OpenAIModel:
    """Send synchronous text requests to the OpenAI Responses API."""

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
        inputs: list[dict[str, str]] = []

        for message in messages:
            if not isinstance(message, Message):
                raise ValueError("OpenAI provider supports text messages only")

            inputs.append({"role": message.role.value, "content": message.content})

        payload = {
            "model": self._model_name,
            "input": inputs,
            "store": False,
        }

        response = self._client.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            follow_redirects=False,
        )
        response.raise_for_status()

        try:
            body: object = response.json()
        except ValueError as exc:
            raise ValueError("OpenAI response contains invalid JSON") from exc

        return Message(role=Role.ASSISTANT, content=_extract_text(body))


def _require_object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return cast(dict[str, object], value)


def _require_array(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return cast(list[object], value)


def _extract_text(payload: object) -> str:
    body = _require_object(payload, "OpenAI response")
    status = body.get("status")
    if status in ("incomplete", "failed"):
        raise ValueError(f"OpenAI response is {status}")
    if status != "completed":
        raise ValueError("Expected a completed OpenAI response")

    chunks: list[str] = []
    for raw_item in _require_array(body.get("output"), "OpenAI output"):
        item = _require_object(raw_item, "OpenAI output item")
        item_type = item.get("type")
        if item_type == "reasoning":
            continue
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
    return "".join(chunks)
