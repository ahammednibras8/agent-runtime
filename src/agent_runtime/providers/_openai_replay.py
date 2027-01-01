from collections.abc import Sequence
from dataclasses import dataclass, field

from agent_runtime.messages import ToolCall


@dataclass(frozen=True)
class OpenAIToolCall(ToolCall):
    """Keep reasoning items with the call that needs them for replay."""

    reasoning_items: tuple[dict[str, object], ...] = field(repr=False)


def validate_reasoning(items: Sequence[dict[str, object]]) -> None:
    if not items:
        raise ValueError("Expected OpenAI reasoning items")

    for entry in items:
        if entry.get("type") != "reasoning":
            raise ValueError("Expected a reasoning item")

        encrypted = entry.get("encrypted_content")
        if not isinstance(encrypted, str) or not encrypted.strip():
            raise ValueError("Missing encrypted reasoning content")

        if entry.get("status", "completed") != "completed":
            raise ValueError("Expected a completed reasoning item")
