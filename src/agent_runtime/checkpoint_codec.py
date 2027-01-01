import math
from typing import cast

from agent_runtime.messages import Message, Role, ToolCall, ToolResult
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


def _usage_fields(usage: TokenUsage | None) -> dict[str, object]:
    if usage is None:
        return {}
    return {
        "usage": {
            "input_tokens": _count(usage.input_tokens),
            "output_tokens": _count(usage.output_tokens),
            "total_tokens": _count(usage.total_tokens),
        }
    }


def encode_message(message: Message) -> dict[str, object]:
    if type(message) is not Message:
        raise ValueError("Only plain messages are supported")

    return {
        "type": "message",
        "role": message.role.value,
        "content": message.content,
        **_usage_fields(message.usage),
    }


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


def _json_value(value: object) -> object:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [_json_value(item) for item in cast(list[object], value)]
    if type(value) is dict:
        result: dict[str, object] = {}
        for key, item in cast(dict[object, object], value).items():
            if type(key) is not str:
                raise ValueError("JSON object keys must be strings")
            result[key] = _json_value(item)
        return result
    raise ValueError("Value cannot round-trip through JSON")


def _checkpoint_value(value: object) -> object:
    try:
        return _json_value(value)
    except RecursionError as exc:
        raise ValueError("Circular or deeply nested checkpoint value") from exc


def _arguments(value: object) -> dict[str, object]:
    arguments = _checkpoint_value(value)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return cast(dict[str, object], arguments)


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a non-empty {field}")
    return value


def encode_tool_call(call: ToolCall) -> dict[str, object]:
    if type(call) is not ToolCall:
        raise ValueError("Only plain tool calls are supported")
    return {
        "type": "tool_call",
        "call_id": _identifier(call.call_id, "call_id"),
        "name": _identifier(call.name, "name"),
        "arguments": _arguments(call.arguments),
        **_usage_fields(call.usage),
    }


def decode_tool_call(data: dict[str, object]) -> ToolCall:
    match data:
        case {
            "type": "tool_call",
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            **rest,
        } if rest.keys() <= {"usage"}:
            return ToolCall(
                _identifier(call_id, "call_id"),
                _identifier(name, "name"),
                _arguments(arguments),
                usage=_decode_usage(rest.get("usage")),
            )
        case _:
            raise ValueError("Invalid tool call record")


def encode_tool_result(item: ToolResult) -> dict[str, object]:
    if type(item) is not ToolResult:
        raise ValueError("Only plain tool results are supported")
    return {
        "type": "tool_result",
        "call_id": _identifier(item.call_id, "call_id"),
        "result": _checkpoint_value(item.result),
    }


def decode_tool_result(data: dict[str, object]) -> ToolResult:
    match data:
        case {
            "type": "tool_result",
            "call_id": call_id,
            "result": result,
            **extra,
        } if not extra:
            return ToolResult(
                _identifier(call_id, "call_id"), _checkpoint_value(result)
            )
        case _:
            raise ValueError("Invalid tool result record")
