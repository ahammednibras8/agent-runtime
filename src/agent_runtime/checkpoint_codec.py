import math
from collections.abc import Sequence
from dataclasses import replace
from typing import cast

from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.providers._gemini_replay import (
    GeminiMessage,
    GeminiToolCall,
    parse_completed,
    validate_thought,
)
from agent_runtime.providers._openai_replay import OpenAIToolCall, validate_reasoning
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


def _gemini_thoughts(value: object) -> list[dict[str, object]]:
    copied = _checkpoint_value(value)
    if not isinstance(copied, list) or not copied:
        raise ValueError("Expected Gemini thought steps")

    steps = [_record(item) for item in cast(list[object], copied)]

    for step in steps:
        validate_thought(step)

    return steps


def _gemini_answer(value: object) -> GeminiMessage:
    answer = parse_completed(_checkpoint_value(value))

    if not isinstance(answer, GeminiMessage):
        raise ValueError("Expected a Gemini answer with thought steps")

    return answer


def encode_message(message: Message) -> dict[str, object]:
    if type(message) is GeminiMessage:
        answer = _gemini_answer(list(message.steps))

        if answer.role is not message.role or answer.content != message.content:
            raise ValueError("Gemini steps disagree with message")

        return {
            "type": "gemini_message",
            "steps": list(answer.steps),
            **_usage_fields(message.usage),
        }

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
        case {"type": "gemini_message", "steps": steps, **rest} if rest.keys() <= {
            "usage"
        }:
            return replace(
                _gemini_answer(steps), usage=_decode_usage(rest.get("usage"))
            )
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


def _reasoning_items(value: object) -> list[dict[str, object]]:
    copied = _checkpoint_value(value)
    if not isinstance(copied, list):
        raise ValueError("Expected a list of reasoning items")

    items = [_record(item) for item in cast(list[object], copied)]
    validate_reasoning(items)
    return items


def encode_tool_call(call: ToolCall) -> dict[str, object]:
    data: dict[str, object] = {
        "call_id": _identifier(call.call_id, "call_id"),
        "name": _identifier(call.name, "name"),
        "arguments": _arguments(call.arguments),
        **_usage_fields(call.usage),
    }

    if type(call) is OpenAIToolCall:
        data["type"] = "openai_tool_call"
        data["reasoning_items"] = _reasoning_items(list(call.reasoning_items))
    elif type(call) is GeminiToolCall:
        data["type"] = "gemini_tool_call"
        data["thought_steps"] = _gemini_thoughts(list(call.thought_steps))
    elif type(call) is ToolCall:
        data["type"] = "tool_call"
    else:
        raise ValueError("Unsupported tool call type")

    return data


def decode_tool_call(data: dict[str, object]) -> ToolCall:
    fields = data.copy()
    kind = fields.pop("type", None)
    call_id = _identifier(fields.pop("call_id", None), "call_id")
    name = _identifier(fields.pop("name", None), "name")
    arguments = _arguments(fields.pop("arguments", None))
    usage = _decode_usage(fields.pop("usage", None))

    if kind == "tool_call" and not fields:
        return ToolCall(call_id, name, arguments, usage=usage)

    if kind == "openai_tool_call" and fields.keys() == {"reasoning_items"}:
        return OpenAIToolCall(
            call_id,
            name,
            arguments,
            reasoning_items=tuple(_reasoning_items(fields["reasoning_items"])),
            usage=usage,
        )

    if kind == "gemini_tool_call" and fields.keys() == {"thought_steps"}:
        return GeminiToolCall(
            call_id,
            name,
            arguments,
            thought_steps=tuple(_gemini_thoughts(fields["thought_steps"])),
            usage=usage,
        )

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


_HISTORY_VERSION = 1


def _encode_item(item: ConversationItem) -> dict[str, object]:
    match item:
        case Message():
            return encode_message(item)
        case ToolCall():
            return encode_tool_call(item)
        case ToolResult():
            return encode_tool_result(item)
        case _:
            raise ValueError("Unknown conversation item")


def encode_history(history: Sequence[ConversationItem]) -> dict[str, object]:
    return {
        "version": _HISTORY_VERSION,
        "messages": [_encode_item(item) for item in history],
    }


def _record(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Expected a checkpoint object")
    return cast(dict[str, object], value)


def _decode_item(value: object) -> ConversationItem:
    record = _record(value)
    match record.get("type"):
        case "message" | "gemini_message":
            return decode_message(record)
        case "tool_call" | "openai_tool_call" | "gemini_tool_call":
            return decode_tool_call(record)
        case "tool_result":
            return decode_tool_result(record)
        case _:
            raise ValueError("Unknown conversation item type")


def decode_history(state: object) -> tuple[ConversationItem, ...]:
    record = _record(state)
    if record.keys() != {"version", "messages"}:
        raise ValueError("Invalid history fields")

    version = record["version"]
    if type(version) is not int or version != _HISTORY_VERSION:
        raise ValueError("Unsupported history version")

    messages = record["messages"]
    if not isinstance(messages, list):
        raise ValueError("Expected a list of messages")
    return tuple(_decode_item(item) for item in cast(list[object], messages))
