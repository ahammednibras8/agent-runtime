from dataclasses import dataclass
from enum import StrEnum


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


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, object]
