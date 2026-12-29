import asyncio

import httpx
import pytest

from agent_runtime.providers._gemini_stream import parse_stream_event, read_stream_text


def test_parse_gemini_text_delta() -> None:
    event = parse_stream_event(
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "Payment "},
        }
    )

    assert event.text == "Payment "
    assert not event.completed


def test_parse_gemini_non_text_delta() -> None:
    event = parse_stream_event(
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "thought", "text": "private thought"},
        }
    )

    assert event.text is None
    assert not event.completed


def test_gemini_reader_requires_interaction_completed() -> None:
    async def chunks():
        yield (
            b'data: {"event_type":"step.start","index":0,"step":{"type":"thought"}}\n\n'
        )
        yield (
            b'data: {"event_type":"step.delta","index":0,'
            b'"delta":{"type":"text","text":"Hidden"}}\n\n'
        )
        yield b'data: {"event_type":"step.stop","index":0}\n\n'
        yield (
            b'data: {"event_type":"step.start","index":1,'
            b'"step":{"type":"model_output"}}\n\n'
        )
        yield (
            b'data: {"event_type":"step.delta","index":1,'
            b'"delta":{"type":"text","text":"Payment "}}\n\n'
        )
        yield (
            b'data: {"event_type":"interaction.completed",'
            b'"interaction":{"status":"completed"}}\n\n'
        )

    async def scenario() -> None:
        response = httpx.Response(200, content=chunks())
        pieces = [piece async for piece in read_stream_text(response)]
        assert pieces == ["Payment "]

    asyncio.run(scenario())


def test_gemini_reader_raises_when_stream_ends_before_completion() -> None:
    async def scenario() -> None:
        response = httpx.Response(
            200,
            content=b'data: {"event_type":"step.delta","index":0,'
            b'"delta":{"type":"text","text":"Payment "}}\n\n',
        )
        with pytest.raises(ValueError, match="before interaction.completed"):
            async for _piece in read_stream_text(response):
                pass

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "event_type",
    ["interaction.failed", "interaction.incomplete", "interaction.cancelled"],
)
def test_gemini_reader_raises_for_unsuccessful_terminal_event(event_type: str) -> None:
    async def scenario() -> None:
        response = httpx.Response(
            200,
            content=(f'data: {{"event_type":"{event_type}"}}\n\n'.encode()),
        )
        with pytest.raises(ValueError, match=event_type):
            async for _piece in read_stream_text(response):
                pass

    asyncio.run(scenario())


def test_gemini_rejects_incomplete_interaction() -> None:
    with pytest.raises(ValueError):
        parse_stream_event(
            {
                "event_type": "interaction.completed",
                "interaction": {"status": "incomplete"},
            }
        )


@pytest.mark.parametrize(
    "event",
    [
        {"event_type": "step.delta", "index": 0, "delta": {"text": "is paid."}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": 7}},
        {"event_type": "interaction.status_update", "status": "failed"},
        {"event_type": "interaction.status_update", "status": "cancelled"},
        {"event_type": "interaction.status_update", "status": "incomplete"},
        {"event_type": "error", "error": {"message": "Request failed"}},
    ],
)
def test_gemini_rejects_bad_stream_events(event: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        parse_stream_event(event)


@pytest.mark.parametrize("status", ["in_progress", "completed"])
def test_gemini_status_update_does_not_finish_stream(status: str) -> None:
    event = parse_stream_event(
        {"event_type": "interaction.status_update", "status": status}
    )
    assert not event.completed
    assert event.text is None
