from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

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

    async def generate_async(self, messages: Sequence[ConversationItem]) -> Message:
        """Return the configured reply and record the request when awaited."""
        return self.generate(messages)


class Model(Protocol):
    """Describe a synchronous conversation model."""

    def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
        """Return an assistant message or a tool request."""
        ...


class AsyncModel(Protocol):
    """Describe an asynchronous conversation model."""

    async def generate_async(
        self, messages: Sequence[ConversationItem]
    ) -> Message | ToolCall:
        """Return an assistant message or a tool request."""
        ...


@runtime_checkable
class ToolAwareModel(Model, Protocol):
    """Accept tool names and input schemas for one model request."""

    def generate_with_tools(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall: ...


@runtime_checkable
class AsyncToolAwareModel(AsyncModel, Protocol):
    """Accept tool names and input schemas for one async model request."""

    async def generate_with_tools_async(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall: ...
