import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import Agent
from agent_runtime.checkpoints import CheckpointConfig, initialize_db, load_checkpoint
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult

prompt = "Was pay_42 paid?"
call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_42"})


def run(directory: Path, *, crash: bool) -> None:
    log = directory / "lookups.txt"
    requests: list[tuple[ConversationItem, ...]] = []

    class PaymentModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            requests.append(tuple(messages))
            last = messages[-1]
            if not isinstance(last, ToolResult):
                return call
            if crash:
                os._exit(17)
            return Message(Role.ASSISTANT, f"Payment is {last.result}.")

    agent = Agent(PaymentModel())

    @agent.tool
    def lookup_payment(payment_id: str) -> str:
        with log.open("a") as out:
            print(payment_id, file=out)
        return {"pay_42": "paid"}[payment_id]

    with closing(sqlite3.connect(directory / "runs.db")) as conn:
        checkpoint = CheckpointConfig(conn, "demo")
        if crash:
            initialize_db(conn)
            agent.run(prompt, checkpoint=checkpoint)
            raise AssertionError("Expected an interrupted request")

        saved = load_checkpoint(conn, "demo")
        assert saved is not None and saved[0] == 1
        result = agent.resume(checkpoint)

    expected = (Message(Role.USER, prompt), call, ToolResult("call_1", "paid"))
    assert requests == [expected]
    calls = log.read_text().splitlines()
    assert calls == ["pay_42"]
    assert result.output == "Payment is paid."
    print(result.output)
    print("Tool executions across both processes:", len(calls))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--crash":
        run(Path(sys.argv[2]), crash=True)
    else:
        with TemporaryDirectory() as directory:
            child = subprocess.run([sys.executable, __file__, "--crash", directory])
            assert child.returncode == 17
            run(Path(directory), crash=False)
