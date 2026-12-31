from typing import cast

from agent_runtime.messages import Message, Role
from agent_runtime.usage import TokenUsage


def _count(value: object) -> int | None:
    if value is None or (type(value) is int and value >= 0):
        return value
    raise ValueError("Invalid token count")


def _decode_usage(value: object) -> TokenUsage | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Invalid usage record")

    counts = cast(dict[object, object], value)
    if counts.keys() != {"input_tokens", "output_tokens", "total_tokens"}:
        raise ValueError("Invalid usage fields")

    return TokenUsage(
        input_tokens=_count(counts["input_tokens"]),
        output_tokens=_count(counts["output_tokens"]),
        total_tokens=_count(counts["total_tokens"]),
    )


def encode_message(message: Message) -> dict[str, object]:
    if type(message) is not Message:
        raise ValueError("Only plain messages are supported")

    data: dict[str, object] = {
        "type": "message",
        "role": message.role.value,
        "content": message.content,
    }
    if message.usage is not None:
        data["usage"] = {
            "input_tokens": _count(message.usage.input_tokens),
            "output_tokens": _count(message.usage.output_tokens),
            "total_tokens": _count(message.usage.total_tokens),
        }
    return data


def decode_message(data: dict[str, object]) -> Message:
    match data:
        case {
            "type": "message",
            "role": str(role),
            "content": str(content),
            **rest,
        } if rest.keys() <= {"usage"}:
            return Message(Role(role), content, usage=_decode_usage(rest.get("usage")))
        case _:
            raise ValueError("Invalid message record")
