import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import pytest

from agent_runtime import Agent
from agent_runtime.checkpoint_codec import decode_history
from agent_runtime.checkpoints import (
    CheckpointConfig,
    initialize_db,
    load_checkpoint,
)
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult


def test_payment_committed_before_follow_up(tmp_path: Path) -> None:
    db = tmp_path / "payments.db"
    prompt = "Is pay_123 paid?"
    user = Message(Role.USER, prompt)
    call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
    expected = (user, call, ToolResult("call_1", "paid"))

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            if tuple(messages) == (user,):
                return call

            assert tuple(messages) == expected
            with closing(sqlite3.connect(db)) as reader:
                saved = load_checkpoint(reader, "run-1")
                assert saved is not None
                step, state = saved
                assert step == 1
                assert decode_history(state) == expected

            raise RuntimeError("follow-up failed")

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        return {"pay_123": "paid"}[payment_id]

    with closing(sqlite3.connect(db)) as writer:
        initialize_db(writer)
        config = CheckpointConfig(writer, "run-1")
        with pytest.raises(RuntimeError, match="follow-up failed"):
            agent.run(prompt, checkpoint=config)
