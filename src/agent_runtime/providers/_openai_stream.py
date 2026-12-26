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
    event_type = event.get("type")
    if not isinstance(event_type, str) or not event_type:
        raise ValueError("Expected an OpenAI stream event type")

    if event_type == "response.output_text.delta":
        delta = event.get("delta")
        if not isinstance(delta, str):
            raise ValueError("OpenAI text delta must be a string")
        return StreamEvent(text=delta)

    if event_type in ("error", "response.failed", "response.incomplete"):
        raise ValueError(f"OpenAI stream received {event_type}")

    return StreamEvent(completed=event_type == "response.completed")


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
            raise ValueError("OpenAI stream event must be an object")

        event = parse_stream_event(cast(dict[str, object], payload))
        if event.completed:
            return
        if event.text is not None:
            yield event.text

    raise ValueError("OpenAI stream ended before response.completed")
