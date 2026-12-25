from dataclasses import dataclass, field
from enum import StrEnum

from agent_runtime.usage import TokenUsage


class Role(StrEnum):
    """Identify who produced a conversation message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class Message:
    """Represent a conversation entry with unchanged text."""

    role: Role
    content: str
    usage: TokenUsage | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


@dataclass(frozen=True)
class ToolCall:
    """Request one registered tool by name with its supplied arguments."""

    call_id: str
    name: str
    arguments: dict[str, object]
    usage: TokenUsage | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


@dataclass(frozen=True)
class ToolResult:
    """Pair a tool's Python return value with the call that produced it."""

    call_id: str
    result: object


type ConversationItem = Message | ToolCall | ToolResult
