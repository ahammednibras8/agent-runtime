from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import cast

import httpx

from agent_runtime.providers._json import decode_json


@dataclass(frozen=True)
class StreamEvent:
    text: str | None = None
    completed: bool = False


def parse_stream_event(event: dict[str, object]) -> StreamEvent:
    event_type = event.get("event_type")
    if not isinstance(event_type, str) or not event_type:
        raise ValueError("Expected a Gemini stream event type")

    if event_type == "step.delta":
        delta_value = event.get("delta")
        if not isinstance(delta_value, dict):
            raise ValueError("Gemini stream delta must be an object")
        delta = cast(dict[str, object], delta_value)
        if delta.get("type") != "text":
            return StreamEvent()

        text = delta.get("text")
        if not isinstance(text, str):
            raise ValueError("Gemini text delta must contain a string")
        return StreamEvent(text=text)

    if event_type in (
        "interaction.failed",
        "interaction.incomplete",
        "interaction.cancelled",
        "error",
    ):
        raise ValueError(f"Gemini stream received {event_type}")

    if event_type != "interaction.completed":
        return StreamEvent()

    interaction_value = event.get("interaction")
    if not isinstance(interaction_value, dict):
        raise ValueError("Gemini completion must include an interaction object")

    interaction = cast(dict[str, object], interaction_value)

    if interaction.get("status") != "completed":
        raise ValueError("Gemini interaction did not complete successfully")

    return StreamEvent(completed=True)


async def read_stream_text(response: httpx.Response) -> AsyncGenerator[str]:
    data: list[str] = []
    async for line in response.aiter_lines():
        if line:
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
            continue

        if not data:
            continue

        payload = decode_json("\n".join(data))
        data.clear()
        if not isinstance(payload, dict):
            raise ValueError("Gemini stream event must be an object")

        event = parse_stream_event(cast(dict[str, object], payload))
        if event.completed:
            return
        if event.text is not None:
            yield event.text

    raise ValueError("Gemini stream ended before interaction.completed")
