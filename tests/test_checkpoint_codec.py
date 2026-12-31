import json

from agent_runtime.checkpoint_codec import decode_message, encode_message
from agent_runtime.messages import Message, Role
from agent_runtime.usage import TokenUsage


def test_message_round_trip() -> None:
    original = Message(Role.SYSTEM, " Keep replies short.\n")

    saved = json.dumps(encode_message(original), allow_nan=False)
    restored = decode_message(json.loads(saved))

    assert restored.role is Role.SYSTEM
    assert restored.content == original.content
    assert restored.usage is None


def test_message_preserves_partial_usage() -> None:
    usage = TokenUsage(input_tokens=150, output_tokens=None, total_tokens=155)
    original = Message(Role.ASSISTANT, "Paid", usage=usage)

    saved = json.dumps(encode_message(original), allow_nan=False)
    restored = decode_message(json.loads(saved))

    assert restored.usage == usage
