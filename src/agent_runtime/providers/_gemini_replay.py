from dataclasses import dataclass, field
from typing import cast

from agent_runtime.messages import Message, Role, ToolCall


@dataclass(frozen=True)
class GeminiToolCall(ToolCall):
    thought_steps: tuple[dict[str, object], ...] = field(repr=False)


@dataclass(frozen=True)
class GeminiMessage(Message):
    steps: tuple[dict[str, object], ...] = field(repr=False, compare=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Message):
            return NotImplemented
        return self.role == other.role and self.content == other.content


def require_object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return cast(dict[str, object], value)


def require_array(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return cast(list[object], value)


def validate_thought(step: dict[str, object]) -> None:
    if step.get("type") != "thought":
        raise ValueError("Expected a Gemini thought")

    if "signature" in step:
        signature = step["signature"]
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError("Invalid Gemini thought signature")


def parse_completed(raw_steps: object) -> Message:
    steps: list[dict[str, object]] = []
    chunks: list[str] = []

    for raw_step in require_array(raw_steps, "Gemini steps"):
        step = require_object(raw_step, "Gemini step")
        steps.append(step)
        step_type = step.get("type")

        if step_type == "thought":
            validate_thought(step)
            continue

        if step_type != "model_output":
            raise ValueError("Unsupported Gemini step")

        for raw_part in require_array(
            step.get("content"), "Gemini model output content"
        ):
            part = require_object(raw_part, "Gemini content part")

            if part.get("type") != "text":
                raise ValueError("Unsupported Gemini content part")

            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("Gemini text field must be a string")

            chunks.append(text)

    if not chunks:
        raise ValueError("Gemini response has no answer text")

    content = "".join(chunks)
    if any(step.get("type") == "thought" for step in steps):
        return GeminiMessage(Role.ASSISTANT, content, tuple(steps))
    return Message(Role.ASSISTANT, content)
