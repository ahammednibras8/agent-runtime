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

Run the [recovery example](../examples/recovery_demo.py) from the repository root.
It uses a local model, a temporary SQLite database and two Python processes.
No API key is required.

```bash
uv run --offline --locked python examples/recovery_demo.py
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
