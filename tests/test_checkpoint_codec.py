import json
from typing import cast

import pytest

from agent_runtime.checkpoint_codec import (
    decode_history,
    decode_message,
    decode_tool_call,
    decode_tool_result,
    encode_history,
    encode_message,
    encode_tool_call,
    encode_tool_result,
)
from agent_runtime.messages import Message, Role, ToolCall, ToolResult
from agent_runtime.providers._gemini_replay import GeminiMessage, GeminiToolCall
from agent_runtime.providers._openai_replay import OpenAIToolCall
from agent_runtime.usage import TokenUsage


def test_message_round_trip() -> None:
    original = Message(Role.SYSTEM, " Keep replies short.\n")

    saved = json.dumps(encode_message(original), allow_nan=False)
    restored = decode_message(json.loads(saved))

    assert restored.role is Role.SYSTEM
    assert restored.content == original.content
    assert restored.usage is None


def test_message_preserves_partial_usage() -> None:
    usage = TokenUsage(input_tokens=150, output_tokens=None, total_tokens=155)
    original = Message(Role.ASSISTANT, "Paid", usage=usage)

    saved = json.dumps(encode_message(original), allow_nan=False)
    restored = decode_message(json.loads(saved))

    assert restored.usage == usage


def test_tool_call_round_trip() -> None:
    call = ToolCall(
        "call_1",
        "lookup_payment",
        {"payment_id": "pay_42", "options": {"fields": ["status"]}},
        usage=TokenUsage(150, None, 155),
    )

    saved = json.dumps(encode_tool_call(call), allow_nan=False)
    restored = decode_tool_call(json.loads(saved))

    assert restored == call
    assert restored.usage == call.usage


@pytest.mark.parametrize("value", [("status",), {1: "paid"}, float("nan")])
def test_tool_call_rejects_lossy_arguments(value: object) -> None:
    call = ToolCall("call_1", "lookup_payment", {"options": [value]})

    with pytest.raises(ValueError):
        encode_tool_call(call)


@pytest.mark.parametrize(
    ("call_id", "name", "field"),
    [
        ("   ", "lookup_payment", "call_id"),
        ("call_1", "", "name"),
        (1, "lookup_payment", "call_id"),
        ("call_1", None, "name"),
    ],
)
def test_invalid_tool_identifiers(call_id: object, name: object, field: str) -> None:
    call = ToolCall(cast(str, call_id), cast(str, name), {})
    record: dict[str, object] = {
        "type": "tool_call",
        "call_id": call_id,
        "name": name,
        "arguments": {},
    }

    with pytest.raises(ValueError, match=field):
        encode_tool_call(call)
    with pytest.raises(ValueError, match=field):
        decode_tool_call(record)


@pytest.mark.parametrize("value", ["paid", None, {"payments": [{"status": "paid"}]}])
def test_tool_result_round_trip(value: object) -> None:
    original = ToolResult("call_1", value)
    saved = json.dumps(encode_tool_result(original), allow_nan=False)

    assert decode_tool_result(json.loads(saved)) == original


def test_tool_result_requires_result_field() -> None:
    with pytest.raises(ValueError):
        decode_tool_result({"type": "tool_result", "call_id": "call_1"})


def test_tool_result_rejects_nested_tuple() -> None:
    item = ToolResult("call_1", {"statuses": ("paid",)})

    with pytest.raises(ValueError):
        encode_tool_result(item)


def test_history_round_trip() -> None:
    usage = TokenUsage(150, None, 155)
    history = (
        Message(Role.USER, "Has the payment cleared?"),
        ToolCall("call_1", "lookup_payment", {"id": "pay_42"}, usage=usage),
        ToolResult("call_1", "paid"),
        Message(Role.ASSISTANT, "Yes, it cleared."),
    )

    state = encode_history(history)
    assert state["version"] == 1
    restored = decode_history(json.loads(json.dumps(state, allow_nan=False)))

    assert restored == history
    assert isinstance(restored[1], ToolCall)
    assert restored[1].usage == usage


@pytest.mark.parametrize("version", [2, True, 1.0, "1"])
def test_history_rejects_unsupported_version(version: object) -> None:
    with pytest.raises(ValueError, match="version"):
        decode_history({"version": version, "messages": []})


@pytest.mark.parametrize("messages", ["paid", [None], [{"type": "unknown"}]])
def test_history_rejects_malformed_messages(messages: object) -> None:
    with pytest.raises(ValueError):
        decode_history({"version": 1, "messages": messages})


def test_openai_call_preserves_replay_order() -> None:
    items: tuple[dict[str, object], ...] = (
        {"type": "reasoning", "encrypted_content": "opaque-a", "summary": []},
        {"type": "reasoning", "encrypted_content": "opaque-b", "id": "rs_2"},
    )
    call = OpenAIToolCall(
        "call_1",
        "lookup_payment",
        {"id": "pay_42"},
        reasoning_items=items,
        usage=TokenUsage(150, None, 155),
    )
    history = (call, ToolResult("call_1", "paid"))

    saved = json.dumps(encode_history(history), allow_nan=False)
    restored = decode_history(json.loads(saved))

    assert restored == history
    assert isinstance(restored[0], OpenAIToolCall)
    assert restored[0].reasoning_items == items
    assert restored[0].usage == call.usage


@pytest.mark.parametrize("items", [[], [{"type": "reasoning"}]])
def test_openai_call_rejects_incomplete_replay(items: object) -> None:
    record = encode_tool_call(ToolCall("call_1", "lookup_payment", {}))
    record.update(type="openai_tool_call", reasoning_items=items)

    with pytest.raises(ValueError, match="reasoning"):
        decode_tool_call(record)


def test_gemini_replay_round_trip() -> None:
    call = GeminiToolCall(
        "call_1",
        "lookup_payment",
        {},
        thought_steps=({"type": "thought", "signature": "tool-sig"},),
        usage=TokenUsage(10, 2, 12),
    )
    answer = GeminiMessage(
        Role.ASSISTANT,
        "Paid.",
        steps=(
            {"type": "model_output", "content": [{"type": "text", "text": "Paid"}]},
            {"type": "thought", "signature": "answer-sig"},
            {"type": "model_output", "content": [{"type": "text", "text": "."}]},
        ),
        usage=TokenUsage(20, 3, 23),
    )
    history = (call, ToolResult("call_1", "paid"), answer)
    saved = json.dumps(encode_history(history), allow_nan=False)
    restored = decode_history(json.loads(saved))

    assert restored == history
    assert isinstance(restored[0], GeminiToolCall)
    assert restored[0].thought_steps == call.thought_steps
    assert restored[0].usage == call.usage
    assert isinstance(restored[2], GeminiMessage)
    assert restored[2].steps == answer.steps
    assert restored[2].usage == answer.usage


def test_gemini_answer_rejects_blank_signature() -> None:
    with pytest.raises(ValueError, match="signature"):
        decode_message(
            {
                "type": "gemini_message",
                "steps": [
                    {"type": "thought", "signature": " "},
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Paid"}],
                    },
                ],
            }
        )
