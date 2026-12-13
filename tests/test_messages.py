from dataclasses import FrozenInstanceError

import pytest

from agent_runtime.messages import Message, Role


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
