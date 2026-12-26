from dataclasses import dataclass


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
