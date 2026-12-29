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

    if event_type == "interaction.status_update":
        status = event.get("status")
        if status not in ("in_progress", "completed"):
            raise ValueError("Gemini interaction cannot continue")
        return StreamEvent()

    if event_type == "step.delta":
        delta_value = event.get("delta")
        if not isinstance(delta_value, dict):
            raise ValueError("Gemini stream delta must be an object")
        delta = cast(dict[str, object], delta_value)
        delta_type = delta.get("type")
        if not isinstance(delta_type, str) or not delta_type:
            raise ValueError("Expected a Gemini delta type")
        if delta_type != "text":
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
    output_steps: set[int] = set()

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

        raw = cast(dict[str, object], payload)
        if raw.get("event_type") == "step.start":
            index = raw.get("index")
            if type(index) is not int or index < 0:
                raise ValueError("Invalid Gemini step index")

            step_value = raw.get("step")
            if not isinstance(step_value, dict):
                raise ValueError("Gemini step must be an object")

            step = cast(dict[str, object], step_value)
            step_type = step.get("type")
            if not isinstance(step_type, str) or not step_type:
                raise ValueError("Expected a Gemini step type")
            if step_type == "model_output":
                output_steps.add(index)
            else:
                output_steps.discard(index)
            continue

        event = parse_stream_event(raw)
        if event.completed:
            return

        if raw.get("event_type") in ("step.delta", "step.stop"):
            index = raw.get("index")
            if type(index) is not int or index < 0:
                raise ValueError("Invalid Gemini step index")

            if raw["event_type"] == "step.stop":
                output_steps.discard(index)
            elif index in output_steps and event.text is not None:
                yield event.text

    raise ValueError("Gemini stream ended before interaction.completed")
