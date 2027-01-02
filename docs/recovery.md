# Save and resume a run

Use a SQLite checkpoint when you need to finish a synchronous run after the process exits. The SDK saves the conversation after every completed tool call. Your application decides when to resume it.

**Availability** · [Source checkout](installation.md#set-up-a-development-checkout) with `Agent.resume()`. The v0.3.0 wheel, `AsyncAgent` and text streams do not support recovery.

## Start a run

Use a new ID for each task and a dedicated SQLite connection. The following snippets assume you've already [created an agent and registered its tools](tools.md).

```python
import sqlite3
from contextlib import closing

from agent_runtime.checkpoints import CheckpointConfig, initialize_db

with closing(sqlite3.connect("runs.db")) as conn:
    initialize_db(conn)
    checkpoint = CheckpointConfig(conn, "ticket-42")
    result = agent.run("Was pay_42 paid?", checkpoint=checkpoint)
```

`initialize_db()` creates missing tables. `run()` reserves the ID before the first model request. If the run fails before saving a tool result, the ID remains reserved but there is no checkpoint to resume.

## Resume after an interruption

Recreate the agent with the same model and tools. Open the database and use the original run ID. The saved transcript already contains the prompt.

```python
import sqlite3
from contextlib import closing

from agent_runtime.checkpoints import CheckpointConfig

with closing(sqlite3.connect("runs.db")) as conn:
    result = agent.resume(CheckpointConfig(conn, "ticket-42"))
    print(result.output)
```

To ask a new question after a successful run, use [`message_history=result.messages`](tools.md#continue-or-branch-a-conversation). The checkpoint ends at the latest tool result, so resuming it after success can repeat the final model request.

## Run the crash demo

Save this as `recovery_demo.py` in a source checkout. It uses a scripted model, a temporary database and two Python processes. The first agent exits during the follow-up request. A fresh agent reads the checkpoint and completes the answer.

```python
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import Agent
from agent_runtime.checkpoints import CheckpointConfig, initialize_db, load_checkpoint
from agent_runtime.messages import Message, Role, ToolCall, ToolResult

prompt = "Was pay_42 paid?"
call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_42"})


def run(directory: Path, *, crash: bool) -> None:
    log = directory / "lookups.txt"
    requests = []

    class PaymentModel:
        def generate(self, messages):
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
```

```bash
uv run --offline --locked python recovery_demo.py
```

```text
Payment is paid.
Tool executions across both processes: 1
```

The first assertion after resume checks the exact request the new model sees. The tool also appends one line to a separate file on every invocation. That catches duplicate executions even if the saved conversation looks correct.

## What carries over

| State | After restart |
| --- | --- |
| Tool budget | Pass the same `max_tool_calls` again. If two of three calls completed, one remains. |
| Token usage | Earlier reports stay in the transcript. `result.usage` counts new replies only. The provider can charge for replayed input. |
| Model client and functions | Recreate these in the new process. Only serializable conversation data goes into SQLite. |
| Failed tool or save | The exception propagates. The last committed checkpoint remains available, if one exists. |

**External writes can repeat.** A refund may succeed before SQLite commits the result. Check the external service and reuse the original idempotency key if it supports one. An interrupted model request can also repeat. [See the failure cases](design.md#failure-cases).

[All guides](README.md) · [Checkpoint tests](../tests/test_agent_checkpoints.py) · [Provider replay tests](../tests/test_checkpoint_replay.py)
