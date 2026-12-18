from collections.abc import Sequence
from typing import Protocol

from agent_runtime.messages import ConversationItem, Message, Role, ToolCall


class MockModel:
    """Return a configured response on every call."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.requests: list[tuple[ConversationItem, ...]] = []

    def generate(self, messages: Sequence[ConversationItem]) -> Message:
        """Return the configured assistant message without changing the input."""
        self.requests.append(tuple(messages))
        return Message(role=Role.ASSISTANT, content=self.response)


class Model(Protocol):
    """Describe a synchronous conversation model."""

    def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
        """Return an assistant message or a tool request."""
        ...
