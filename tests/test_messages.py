from dataclasses import FrozenInstanceError

import pytest

from agent_runtime.messages import Message, Role, ToolCall
from agent_runtime.usage import TokenUsage


def test_role_string_values() -> None:
    assert {role.name: role.value for role in Role} == {
        "SYSTEM": "system",
        "USER": "user",
        "ASSISTANT": "assistant",
    }


@pytest.mark.parametrize("content", ["Hello", "", "   ", " hello\n"])
def test_message_preserves_content(content: str) -> None:
    message = Message(role=Role.USER, content=content)

    assert message.content == content


def test_message_rejects_content_reassignment() -> None:
    message = Message(role=Role.USER, content="Hello")

    with pytest.raises(FrozenInstanceError):
        message.content = "Edited"  # pyright: ignore[reportAttributeAccessIssue]


def test_message_rejects_role_reassignment() -> None:
    message = Message(role=Role.USER, content="Hello")

    with pytest.raises(FrozenInstanceError):
        message.role = Role.ASSISTANT  # pyright: ignore[reportAttributeAccessIssue]


def test_payment_tool_call_carries_optional_usage() -> None:
    args: dict[str, object] = {"payment_id": "pay_123"}
    plain = ToolCall("call_1", "lookup_payment", args)
    usage = TokenUsage(100, 10, 110)
    call = ToolCall("call_1", "lookup_payment", args, usage=usage)

    assert plain.usage is None
    assert call.usage == usage
    assert call == plain
    assert repr(call) == repr(plain)


def test_payment_answer_carries_optional_usage() -> None:
    text = "Payment pay_123 is paid."
    plain = Message(Role.ASSISTANT, text)
    usage = TokenUsage(150, 5, 155)
    answer = Message(Role.ASSISTANT, text, usage=usage)

    assert plain.usage is None
    assert answer.usage == usage
    assert answer == plain
    assert repr(answer) == repr(plain)
