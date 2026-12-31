import json

from agent_runtime.checkpoint_codec import decode_message, encode_message
from agent_runtime.messages import Message, Role


def test_message_round_trip() -> None:
    original = Message(Role.SYSTEM, " Keep replies short.\n")

    saved = json.dumps(encode_message(original), allow_nan=False)
    restored = decode_message(json.loads(saved))

    assert restored.role is Role.SYSTEM
    assert restored.content == original.content
    assert restored.usage is None
