# Agent Runtime

A typed Python SDK for reliable AI agent execution.

Agent Runtime is developer infrastructure: a reusable library that sits between an application and its models and tools. Its goal is to handle the execution loop, conversation state, tool dispatch, output validation, failures, and resource limits so application developers can focus on their agents' behavior.

The project’s defining engineering goal is **recovering from interrupted agent execution** through persisted state and checkpointing.

## Status

**Version 0.3.0** requires Python 3.13 or newer. The public API is provisional. [Install the release wheel](#install-the-release-wheel) to try the SDK without cloning the repository.

- Use `Agent.run()` for synchronous execution or [await `AsyncAgent.run()`](#await-a-single-text-reply-offline) for a complete reply. Both support conversation history, validated tool calls and structured output validation with Pydantic.
- [Run async tools](#run-an-async-tool-loop-offline) one at a time with [OpenAI Responses](#run-an-async-tool-with-openai) or [Gemini Interactions](#run-an-async-tool-with-gemini). You can [limit concurrent runs](#limit-concurrent-runs), [set a run deadline](#set-a-deadline-for-an-entire-run), [handle execution limits](#handle-execution-limits) and [opt in to model request retries](#retry-an-async-model-request).
- [Stream text offline](#stream-text-offline), [from OpenAI](#stream-text-from-openai) or [from Gemini](#stream-text-from-gemini). If a stream fails, treat any text already displayed as partial. The SDK never retries a stream.
- Read [token usage](#read-token-usage-for-one-run) after a completed run and [estimate its cost](#estimate-the-cost-of-a-run) with your own rates.

From a source checkout, you can opt in to [automatic SQLite checkpoints for completed tool calls](#verify-sqlite-checkpoints-offline) in synchronous `Agent.run()` ahead of v0.4. Automatic resume and async checkpointing are still planned. See the [changelog](CHANGELOG.md) for details.

The package provides `Role` and `Message` in `agent_runtime.messages`. A message holds a system, user, or assistant role and preserves its text exactly, including empty strings and whitespace. Its fields cannot be reassigned after creation. Pyright checks the field types statically.

`agent_runtime.models` provides the synchronous `Model` protocol and `MockModel`, which returns a configured assistant reply and records each request as a tuple of messages. The mock runs locally without credentials or network access.

`Agent.run()` starts a fresh conversation by default. Pass a previous result's `messages` as `message_history` to continue it. A text reply ends the run. A structured `ToolCall` asks the runner to execute a registered function and send its result back to the model. The frozen `RunResult` contains the final assistant text and the full transcript. Use `result.parse_output()` to [validate a JSON reply with Pydantic](#validate-a-json-reply-with-pydantic).

You can [run a tool loop offline](#run-a-tool-loop-offline) or [register, inspect, validate, and execute tools directly](#register-validate-and-execute-tools). The synchronous [OpenAI Responses](#run-with-openai) and [Gemini Interactions](#run-with-gemini) adapters support text and sequential function calls.

The [developer assistant](examples/developer_assistant/README.md) reads this project's Python requirement and test instructions. Try the offline check, then use OpenAI or Gemini for an interactive conversation or a [JSON project report](examples/developer_assistant/README.md#get-a-json-project-report). Report mode checks both fields against the tool results before printing them.

## Why build this?

Calling a language model is only one part of running an agent. Developers also need to represent messages, execute tools, validate inputs and outputs, track usage, and decide what happens when execution fails.

This project has two goals:

- Build a useful SDK with explicit, testable execution behavior.
- Develop the ability to implement and explain its core mechanisms independently, from Python modules to state machines and failure recovery.

The SDK implements the execution loop without depending on an existing agent framework.

## Run a tool loop offline

After [setting up a development checkout](#set-up-a-development-checkout), run this example without an API key. The model is scripted, but the runner calls the registered Python function and uses its actual return value.

```bash
uv run --locked python - <<'PY'
from collections.abc import Sequence

from agent_runtime import Agent
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult


class DoublingModel:
    def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
        last = messages[-1]
        if isinstance(last, ToolResult) and last.call_id == "double-1":
            return Message(Role.ASSISTANT, f"The answer is {last.result}.")
        return ToolCall("double-1", "multiply", {"value": 4})


agent = Agent(DoublingModel())


@agent.tool
def multiply(value: int, *, factor: int = 2) -> int:
    return value * factor


result = agent.run("Double four", max_tool_calls=1)
print(result.output)  # The answer is 8.
print([type(item).__name__ for item in result.messages])
# ['Message', 'ToolCall', 'ToolResult', 'Message']
PY
```

The first model call requests `multiply`. The runner validates the arguments, applies the default factor of 2, and executes the tool once. It appends the request and a `ToolResult` with the same `call_id` to the transcript. The second model call receives that transcript and returns the answer.

- Each model turn returns one `ToolCall` or an assistant `Message`. Text such as `multiply(value=4)` stays text and never triggers execution.
- `max_tool_calls` defaults to 10 per run. Set it to 0 to disallow execution. After the last allowed call, the model can still answer, but another tool request raises [`ToolCallLimitError`](#handle-execution-limits) before the tool runs.
- Unknown tools, invalid arguments, and tool exceptions stop the run without a retry. A tool that raises may already have changed external state.

## Roadmap

The SDK implements the milestones through v0.3. Durable execution is planned for v0.4.

| Milestone | Focus | Capabilities |
| --- | --- | --- |
| **v0.1** | SDK foundation | Python package setup, public interface, message types, model protocol, mock provider, one-turn execution |
| **v0.2** | Tool-capable agents | OpenAI and Gemini adapters, conversation history, tool registration, schema generation, argument validation, automatic tool execution, structured outputs |
| **v0.3** | Reliable execution | Async execution, bounded concurrency, streaming, error hierarchy, retries, timeouts, cancellation, token and cost accounting |
| **v0.4** | Durable execution | SQLite persistence, checkpoints, crash recovery, human approval, pause and resume |
| **v0.5** | Infrastructure integrations | MCP client support, PostgreSQL persistence, OpenTelemetry tracing, evaluation framework |
| **v1.0** | Public release | CLI, documentation website, reproducible benchmarks, PyPI publication, technical articles |

## Reliability demonstration

The central experiment will be a workflow that survives a process crash:

1. Run a ten-step workflow and persist completed checkpoints.
2. Deliberately crash the process after step seven has been checkpointed.
3. Restart and restore the saved execution state.
4. Resume steps eight through ten, reusing checkpointed results.

We will measure duplicate model requests, recovery latency, token consumption, and repeated tool executions.

Checkpointing alone does **not** guarantee exactly-once execution of external side effects. A process can fail after a tool changes an external system but before its result is persisted. Recovery will need explicit idempotency mechanisms and documented behavior for that failure window. Model requests whose results were not checkpointed may also be repeated.

These are design goals to validate through failure experiments, not guarantees the project currently provides.

## Planned stack

Dependencies will be introduced when a milestone needs them.

| Purpose | Technology |
| --- | --- |
| Language | Python 3.13 or newer, with Python 3.15 for development |
| Package management and build | uv, Hatchling |
| Validation and networking | Pydantic, HTTPX |
| Asynchronous execution | asyncio |
| Type checking and linting | Pyright, Ruff |
| Testing | pytest, pytest-asyncio, Hypothesis |
| Model providers | OpenAI, Google Gemini |
| Tool protocol | Official MCP Python SDK |
| Persistence | SQLite initially; PostgreSQL later |
| Observability | OpenTelemetry |
| Documentation | MkDocs |
| CI and distribution | GitHub Actions, PyPI |

The initial scope is a Python library. FastAPI, React, Docker, and Kubernetes are outside that scope; a hosted execution service would be a separate future direction.

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The commands below use a macOS or Linux shell.

### Install the release wheel

For v0.3.0, use these two assets from [GitHub Releases](https://github.com/ahammednibras8/agent-runtime/releases) in an empty directory outside the repository.

- `agent_runtime-0.3.0-py3-none-any.whl` installs the SDK.
- `agent_runtime-0.3.0.tar.gz` contains the [developer assistant](examples/developer_assistant/README.md) and the project files its tools read.

Create a fresh environment and check which package Python imports. Installation may download Python and dependencies. To try Python 3.14 or 3.15, repeat these steps in a fresh directory with that version in the first command.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python ./agent_runtime-0.3.0-py3-none-any.whl
.venv/bin/python -I - <<'PYTHON'
from importlib.metadata import version
import agent_runtime

print(version("agent-runtime"))
print(agent_runtime.__file__)
PYTHON
```

Expect `0.3.0` and a path inside `.venv` ending in `site-packages/agent_runtime/__init__.py`. The `-I` flag keeps the current directory and `PYTHONPATH` off Python's import path.

Extract the source archive and run the example with the wheel's Python environment. Both commands work offline without API keys.

```bash
tar -xzf agent_runtime-0.3.0.tar.gz
.venv/bin/python -I agent_runtime-0.3.0/examples/developer_assistant/main.py
.venv/bin/python -I agent_runtime-0.3.0/examples/developer_assistant/main.py --stream
```

The first run reads `requires-python` from the extracted `pyproject.toml`. The second streams a scripted answer in two pieces. They may appear together in your terminal.

```text
>=3.13
Model requests: 0
Run tests with less output.
```

### Set up a development checkout

For the `uv run` examples and tests, clone the repository in a separate directory and install the development dependencies.

```bash
git clone https://github.com/ahammednibras8/agent-runtime.git
cd agent-runtime
uv sync --locked
uv run --locked python -c "import agent_runtime; print(agent_runtime.__file__)"
```

The project pins Python 3.15 in `.python-version`. uv creates a local `.venv` and installs the package in editable mode, so imports use the source files in `src/agent_runtime`. It can download the selected interpreter if needed.

`pyproject.toml` declares Python 3.13 or newer. The tests passed locally on Python 3.13, 3.14, and 3.15.

### Continue or branch a conversation

Your application chooses which conversation to continue. This offline example asks two independent follow-up questions about the same plan.

```bash
uv run --locked python - <<'PY'
from agent_runtime import Agent
from agent_runtime.messages import Message, Role
from agent_runtime.models import MockModel

model = MockModel("OK")
agent = Agent(model, system_prompt="Be concise.")

first = agent.run("Plan a trip to Kochi.")
costs = agent.run("What will it cost?", message_history=first.messages)
dates = agent.run("When should I go?", message_history=first.messages)

for request in model.requests:
    print([item.content for item in request if isinstance(item, Message) and item.role is Role.USER])
# ['Plan a trip to Kochi.']
# ['Plan a trip to Kochi.', 'What will it cost?']
# ['Plan a trip to Kochi.', 'When should I go?']
PY
```

Both follow-ups start from `first.messages`. To include the cost discussion in the third request, use `message_history=costs.messages` instead. Each result already contains the full transcript, including the latest assistant reply. Combining it with earlier results would repeat messages.

`MockModel` always replies with `"OK"`. The example prints just the user messages from each recorded request so you can see which questions reached the model. Sending history does not guarantee that a model will recall facts correctly.

The agent keeps no conversation state between runs. Omitting `message_history` or passing an empty sequence starts fresh. Each `ConversationItem` in the history can be a `Message`, `ToolCall`, or `ToolResult`. Past calls are context, not instructions to execute again. The runner takes a shallow tuple snapshot of the sequence, so nested arguments and results are still shared. Validate untrusted client data before constructing a history.

History may contain one system message at the start. The runner keeps it if present, otherwise it prepends the agent's configured prompt if any. When both supply a prompt, the text must match exactly, including whitespace. An empty string counts as a prompt. Conflicting prompts, repeated system messages, and system messages after the first position raise `ValueError` before the model is called.

### Await a single text reply offline

Run this example from a [development checkout](#set-up-a-development-checkout). It sends a support ticket to `MockModel`, which always replies with `"Billing"` and needs no credentials.

```bash
uv run --locked python - <<'PY'
import asyncio

from agent_runtime import AsyncAgent
from agent_runtime.models import MockModel


async def main() -> None:
    model = MockModel("Billing")
    agent = AsyncAgent(model, system_prompt="Route support tickets.")
    result = await agent.run("I was charged twice.")
    print(result.output)  # Billing
    print(len(model.requests))  # 1


asyncio.run(main())
PY
```

Awaiting `agent.run(...)` gives you the same `RunResult` type as a synchronous run. Pass `message_history=result.messages` to [continue the conversation](#continue-or-branch-a-conversation). Both runners apply the same system prompt and assistant role checks.

An async model implements `agent_runtime.models.AsyncModel` by providing `async def generate_async(self, messages)`. When no tools are registered or the model lacks `generate_with_tools_async`, the agent calls `generate_async` once. It propagates errors from the model and raises `RuntimeError` if this text-only request returns a `ToolCall`.

The mock replies immediately. To see another task make progress while a reply is pending, run the [test that pauses the model with asyncio events](tests/test_async_agent.py).

```bash
uv run --locked pytest -q tests/test_async_agent.py::test_other_task_can_progress_while_model_waits
```

### Stream text offline

Run this from a [development checkout](#set-up-a-development-checkout). The first request stops after `"Payment "`. The second prints each piece as it arrives. Both use the same agent with one available slot.

```bash
uv run --offline --locked python - <<'PY'
import asyncio
from contextlib import aclosing

from agent_runtime import AsyncAgent
from agent_runtime.models import StreamingMockModel


async def main() -> None:
    model = StreamingMockModel("Payment ", "is paid.")
    agent = AsyncAgent(model, max_concurrency=1)
    prompt = "Is payment pay_123 paid?"

    async with aclosing(agent.stream(prompt)) as stream:
        async for piece in stream:
            print(repr(piece))
            break

    async with aclosing(agent.stream(prompt)) as stream:
        async for piece in stream:
            print(piece, end="", flush=True)
        print()


asyncio.run(main())
PY
```

The first line uses `repr()` to show the space after `Payment`.

```text
'Payment '
Payment is paid.
```

`break` stops the loop. Leaving the `async with` block closes the stream and frees the [concurrency slot](#limit-concurrent-runs) for the next request. If the model fails midway, the caller receives the error. The agent does not replay the text. Treat the reply as complete only when the stream ends normally.

`stream()` uses the same system prompt and `message_history` rules as `run()`. It yields strings from one request and skips tool execution. Use `await agent.run(prompt)` for a complete `RunResult`.

Models opt in by providing `stream_async(messages)` alongside `generate_async(messages)`, as defined by `agent_runtime.models.AsyncStreamingModel`. `StreamingMockModel`, [`AsyncOpenAIModel`](#stream-text-from-openai) and [`AsyncGeminiModel`](#stream-text-from-gemini) support streaming. With `MockModel`, the first read raises `RuntimeError` before any request.

### Limit concurrent runs

Use one shared `AsyncAgent` to process several support tickets at once. With `max_concurrency=2`, two tickets can reach the model while the third waits for a slot. A waiting run makes no model requests and executes no tools.

Run this example offline from a [development checkout](#set-up-a-development-checkout). The local model pauses until you release the first two requests, so you can see how many tickets have started.

```bash
uv run --offline --locked python - <<'PY'
import asyncio
from collections.abc import Sequence

from agent_runtime import AsyncAgent
from agent_runtime.messages import ConversationItem, Message, Role


async def main() -> None:
    tickets = ["Double charge", "Password reset", "Missing invoice"]
    started: list[str] = []
    two_started = asyncio.Event()
    release = asyncio.Event()

    class TicketModel:
        async def generate_async(self, messages: Sequence[ConversationItem]) -> Message:
            ticket = messages[-1]
            assert isinstance(ticket, Message)
            started.append(ticket.content)
            if len(started) == 2:
                two_started.set()
            await release.wait()
            return Message(Role.ASSISTANT, f"Handled: {ticket.content}")

    agent = AsyncAgent(TicketModel(), max_concurrency=2)
    pending = asyncio.gather(*(agent.run(ticket) for ticket in tickets))
    await two_started.wait()
    print("Started before release:", len(started))  # 2
    release.set()
    results = await pending
    print("Completed:", len(results))  # 3


asyncio.run(main())
PY
```

- **Scope.** The limit applies to one agent instance within one event loop. Separate agents have independent slots, even when they share a model. Omit `max_concurrency` or pass `None` for unlimited runs. Otherwise, pass a positive integer by keyword. Zero, negative numbers, booleans and other types raise `ValueError` at construction.
- **Slot lifetime.** A run keeps its slot through model requests, awaited tools and follow-up requests. Completion, failure or cancellation releases the slot. Cancelling a waiting run leaves capacity unchanged. Each run takes a shallow snapshot of its history before waiting and has its own `max_tool_calls` budget.
- **Request rate.** A single run can make several model requests. As soon as a slot opens, another run can start. The limit sets no cap on requests per minute or on the number of tickets waiting.

### Run an async tool loop offline

Run this from a [development checkout](#set-up-a-development-checkout) without credentials or network access. The scripted model requests a lookup for the synthetic payment ID `pay_123`. Its second reply uses the status returned by the local lookup. Both token reports are simulated. The [cost estimate](#estimate-the-cost-of-a-run) uses fictional rates of $2 per million input tokens and $8 per million output tokens.

```bash
uv run --offline --locked python - <<'PY'
import asyncio
from collections.abc import Mapping, Sequence
from decimal import Decimal

from agent_runtime import AsyncAgent
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.models import MockModel
from agent_runtime.usage import TokenUsage


class PaymentModel(MockModel):
    async def generate_with_tools_async(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall:
        if "lookup_payment" not in tools:
            return await self.generate_async(messages)

        self.requests.append(tuple(messages))
        last = messages[-1]
        if isinstance(last, ToolResult) and last.call_id == "call_1":
            return Message(
                Role.ASSISTANT,
                f"Payment pay_123 is {last.result}.",
                usage=TokenUsage(150, 5, 155),
            )
        return ToolCall(
            "call_1",
            "lookup_payment",
            {"payment_id": "pay_123"},
            usage=TokenUsage(100, 10, 110),
        )


async def main() -> None:
    model = PaymentModel("Payment lookup is unavailable.")
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    result = await agent.run("Is payment pay_123 paid?", max_tool_calls=1, timeout=30)
    print(result.output)  # Payment pay_123 is paid.
    print(len(model.requests), calls)  # 2 ['pay_123']
    print(result.messages[2])  # ToolResult(call_id='call_1', result='paid')
    print(result.usage)  # TokenUsage(input_tokens=250, output_tokens=15, total_tokens=265)
    estimate = result.usage.estimate_cost(
        input_per_million=Decimal("2"),
        output_per_million=Decimal("8"),
    )
    print(estimate)  # 0.00062


asyncio.run(main())
PY
```

`PaymentModel` inherits `generate_async` from `MockModel` and adds `generate_with_tools_async` to implement `agent_runtime.models.AsyncToolAwareModel`. With tools registered, the runner sends the model their names and input schemas. It validates each requested call, awaits the tool, and appends the call and its result with the same ID before asking the model again.

- Register an `async def` coroutine function with `@agent.tool`. Registration rejects regular functions, generators and async generators with `TypeError`. Use nonblocking I/O inside the coroutine so other tasks can run while it waits.
- For a direct lookup, replace everything from `result = await agent.run(...)` through `print(estimate)` in `main()` with `print(await agent.execute_tool("lookup_payment", {"payment_id": "pay_123"}))`. This prints `paid` without calling the model. Both agents use the same [input schemas and strict argument validation](#register-validate-and-execute-tools).
- Within each run, tools execute one at a time. The [same execution limit](#run-a-tool-loop-offline) applies to both agents. Here the model can answer after one lookup. Another tool request raises [`ToolCallLimitError`](#handle-execution-limits) before a second lookup starts.
- Tool failures and cancellation propagate to the caller. The runner stops without retrying or making another model request. Cancellation cannot undo a side effect that already occurred.

The [async loop tests](tests/test_async_tool_loop.py) use `asyncio.Event` to pause the lookup, check that another task can run, and verify cancellation.

```bash
uv run --offline --locked pytest -q tests/test_async_tool_loop.py -W error
```

### Read token usage for one run

In the [offline payment example](#run-an-async-tool-loop-offline), the scripted model reports 110 tokens for the lookup request and 155 for the answer. The local lookup produces no token report. Both `Agent.run()` and `AsyncAgent.run()` return the combined counts in `result.usage`. To inspect individual counts, replace `print(result.usage)` inside `main()` with these lines.

```python
print(result.usage.input_tokens)  # 250
print(result.usage.output_tokens)  # 15
print(result.usage.total_tokens)  # 265
```

The OpenAI Responses and Gemini Interactions adapters read each count separately. The SDK adds the reported totals directly because Gemini can include thought tokens beyond input and output. Custom models can supply `usage=TokenUsage(...)` on each `ToolCall` and assistant `Message`.

- **Missing counts.** A reported zero stays zero. The built-in adapters treat a missing count or a malformed value such as a boolean, negative number, float or string as unknown. That count becomes `None` for the run. Other complete counts remain available. If any reply has no usable report, all three counts are `None`. Use `is None` to check for an unknown count.
- **History.** Each run counts only its new model replies. If you pass `message_history`, the provider can count that text in the new request's input. The SDK never adds the old replies' reports again. Concurrent runs keep separate totals.
- **Retries.** A follow-up that returns HTTP 503 and then succeeds contributes the successful reply once. The SDK cannot tell whether the provider charged for a failed attempt.

### Estimate the cost of a run

The [offline payment example](#run-an-async-tool-loop-offline) uses 250 input tokens and 15 output tokens across two replies. At the fictional rates above, the input costs $0.00050 and the output costs $0.00012. The estimate is **$0.00062**. Rounding to cents would display $0.00.

After either agent finishes, pass `input_per_million` and `output_per_million` to `result.usage.estimate_cost` as `Decimal` amounts in the same currency. Zero is valid. Negative or non-finite rates raise `ValueError`. The method uses the counts already on the result and makes no network requests.

The method returns a `Decimal` when the input and output counts are known, even if the total is missing. It returns `None` if either count is missing or if the reported total differs from their sum. For example, the [simulated Gemini payment](tests/test_gemini.py) reports 272 tokens. The two rates cover only 265, leaving seven thought tokens without a price.

Actual charges can differ because of cache discounts, separate reasoning rates, tiered pricing or unreported charges for failed attempts.

### Set a deadline for an entire run

In the [offline payment example](#run-an-async-tool-loop-offline), `timeout=30` gives the ticket 30 seconds in total. If it waits 8 seconds for a [concurrency slot](#limit-concurrent-runs), spends 5 seconds on the first model request and 10 seconds on the lookup, the follow-up request has 7 seconds left.

Pass `timeout` by keyword in seconds as an `int` or `float` greater than zero and at most `sys.float_info.max` (Python's largest finite float). Omit it or pass `None` for no run deadline. Invalid values, including booleans and integers above this limit, raise `ValueError` before the run queues or calls the model.

- **One local deadline.** `AsyncAgent.run()` starts one [`asyncio.timeout()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.timeout) before waiting for a slot. It covers every model request and awaited tool, even with unlimited concurrency. A ticket that expires in the queue never calls the model or a tool. An active run releases its slot during cleanup.
- **Cooperative cancellation.** When the deadline expires, Python cancels the task and the caller receives [`RunTimeoutError`](#handle-execution-limits) after cleanup. Blocking code can delay cancellation. If a tool catches `asyncio.CancelledError` to clean up, it should re-raise it. If cleanup itself raises an exception, the runner passes that exception through unchanged. Explicit cancellation by the caller still raises `asyncio.CancelledError`.
- **Network timeouts.** [HTTPX timeouts](https://www.python-httpx.org/advanced/timeouts/) separately limit operations such as connecting or waiting for the next chunk of data. If the model or tool raises before the deadline, its original error propagates. The SDK does not send the run deadline to remote services.

Run the queue, model and tool timeout tests offline. The shared deadline test simulates 36 seconds of work and checks that a 30-second budget expires while a 40-second budget succeeds.

```bash
uv run --offline --locked pytest -q tests/test_async_agent.py tests/test_async_tool_loop.py -k "timeout or times_out or deadline"
```

### Handle execution limits

Suppose the payment lookup raises `TimeoutError` five seconds into a 30-second run. The run stops with 25 seconds left and the caller receives the original exception. If the run spends all 30 seconds waiting for a slot, the caller gets `RunTimeoutError`. In that case, the model and lookup never started.

Catch the specific exceptions first. Python uses the first matching handler. Existing `except TimeoutError` handlers also catch `RunTimeoutError`, and `except RuntimeError` handlers also catch `ToolCallLimitError`.

In the [offline payment example](#run-an-async-tool-loop-offline), update the `agent_runtime` import as shown below. Add `show_payment_status()` above `main()`. Inside `main()`, replace everything from `result = await agent.run(...)` through `print(estimate)` with `await show_payment_status(agent)`.

```python
from agent_runtime import AsyncAgent, RunTimeoutError, ToolCallLimitError


async def show_payment_status(agent: AsyncAgent) -> None:
    try:
        result = await agent.run(
            "Is payment pay_123 paid?", max_tool_calls=1, timeout=30
        )
    except RunTimeoutError:
        print("The run deadline expired.")
    except ToolCallLimitError:
        print("The agent reached its tool call limit.")
    except TimeoutError:
        print("The model or tool timed out.")
    else:
        print(result.output)
```

Try each change separately with the local model.

- Set `max_tool_calls=0` to block the first lookup. Both `Agent.run()` and `AsyncAgent.run()` raise `ToolCallLimitError` before executing the extra call.
- Replace the return statement in `lookup_payment()` with `raise TimeoutError("Payment service timed out")`. The last handler prints `The model or tool timed out.`
- Set `timeout=0.05` and put `await asyncio.sleep(1)` before the return statement in `lookup_payment()`. The first handler prints `The run deadline expired.`

**Before retrying a payment**, check its status. A service can complete a charge before the confirmation reaches the caller. A timeout alone cannot tell you whether the charge went through. The runner never automatically repeats a failed tool or restarts a run.

### Retry an async model request

The model asks for `lookup_payment("pay_123")`. The lookup returns `"paid"`, but the follow-up request gets HTTP 503. Restarting the run could repeat the lookup. With `max_retries=1`, the adapter resends the same follow-up, including the call ID, result and provider history. If that succeeds, the run finishes after **three HTTP attempts and one lookup**.

Retries are off by default (`max_retries=0`). This setting applies to `run()`. When [streaming from OpenAI](#stream-text-from-openai) or [Gemini](#stream-text-from-gemini), the SDK makes one attempt even if you enable retries. To opt in to retries, add `max_retries=1` to the model constructor in the [OpenAI](#run-an-async-tool-with-openai) or [Gemini](#run-an-async-tool-with-gemini) example. Here is the change for OpenAI.

```python
model = AsyncOpenAIModel(
    model_name=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    client=client,
    max_retries=1,
)
```

**A provider may process or charge for the same request more than once.** Each model request gets its own retry limit. With one retry, the initial request and the follow-up each get up to two SDK attempts, for up to four in this example. A custom HTTP transport can add its own retries.

- **Configuration.** `AsyncOpenAIModel` and `AsyncGeminiModel` accept `max_retries` by keyword. Negative values, booleans and non-integers raise `ValueError` at construction.
- **Failures.** Only `httpx.ConnectError`, `httpx.ConnectTimeout` and HTTP 503 qualify. Read timeouts, authentication failures, malformed replies and tool errors propagate immediately. When retries run out, the adapter raises the last error.
- **Timing.** The adapter waits without blocking the event loop. It picks a random delay between zero and a limit that starts at 0.5 seconds and doubles up to 8 seconds. A valid `Retry-After` on a 503 overrides this delay, even above 8 seconds. It can specify whole seconds or an HTTP date. Zero or a past date allows an immediate retry.
- **Deadline.** All attempts and waits share the [original run deadline](#set-a-deadline-for-an-entire-run). Cancellation or expiry during a wait releases the concurrency slot and prevents the next attempt.

Run the payment retry tests offline. They check that both follow-up bodies match, including any OpenAI encrypted reasoning or Gemini thought signatures.

```bash
uv run --offline --locked pytest -q tests/test_openai.py tests/test_gemini.py -k "payment_lookup and retry"
```

### Await a text reply from OpenAI

From a [development checkout](#set-up-a-development-checkout), set `OPENAI_API_KEY` in your environment and set `OPENAI_MODEL` to a Responses API model available to your project. This example sends the routing instruction and ticket below to OpenAI in **one live request** that may incur charges. The model's answer can vary.

```bash
uv run --locked python - <<'PY'
import asyncio
import os

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.openai import AsyncOpenAIModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        model = AsyncOpenAIModel(
            model_name=os.environ["OPENAI_MODEL"],
            api_key=os.environ["OPENAI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model, system_prompt="Route support tickets.")
        result = await agent.run("I was charged twice.")
        print(result.output)


asyncio.run(main())
PY
```

Your application owns the HTTPX client. Reuse it for more runs inside the `async with` block, which closes the client on exit. Each run sends `store=false`. To continue the ticket, pass `message_history=result.messages` to the next `await agent.run(...)`.

With no tools registered, `AsyncAgent` asks for a complete text reply. `AsyncOpenAIModel` raises `ValueError` for malformed replies, incomplete responses and requests for unadvertised tools. It disables redirects and makes one HTTP attempt by default. You can [enable retries](#retry-an-async-model-request).

### Stream text from OpenAI

The caller can display `"Payment "` while OpenAI is still generating `"is paid."`. The text and the way it splits into pieces can vary.

From a [development checkout](#set-up-a-development-checkout), set `OPENAI_API_KEY` and choose a Responses API model for `OPENAI_MODEL`. This example sends a synthetic payment status to OpenAI in **one live request** that may incur charges. It never contacts a payment service.

```bash
uv run --locked python - <<'PY'
import asyncio
import os
from contextlib import aclosing

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.openai import AsyncOpenAIModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        model = AsyncOpenAIModel(
            model_name=os.environ["OPENAI_MODEL"],
            api_key=os.environ["OPENAI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)
        prompt = "Payment pay_123 has status paid. Confirm it in one short sentence."
        async with aclosing(agent.stream(prompt)) as stream:
            async for piece in stream:
                print(piece, end="", flush=True)
        print()


asyncio.run(main())
PY
```

To stop early, use `break` inside the loop as in the [offline example](#stream-text-offline). Leaving the `aclosing` block closes the HTTP response and releases the agent's slot. You can reuse the client until its outer block ends.

The adapter yields each `response.output_text.delta` once, including spaces. A text part can end before the whole reply succeeds. If the connection ends before `response.completed`, the caller gets an error. Treat any text already displayed as partial. The SDK never retries the stream, even when [retries are enabled for `run()`](#retry-an-async-model-request).

Streaming yields text only. Use `await agent.run(prompt)` for tool execution, message history in the result or token usage.

### Run an async tool with OpenAI

This example uses the same synthetic payment as the [offline tool loop](#run-an-async-tool-loop-offline). The lookup runs locally and never contacts a payment service. OpenAI receives the prompt, tool schema and, if the model requests the lookup, its result.

From a [development checkout](#set-up-a-development-checkout), set `OPENAI_API_KEY` in your environment and choose a Responses API model that supports function calling for `OPENAI_MODEL`. Running this example makes **up to two live requests** that may incur charges.

```bash
uv run --locked python - <<'PY'
import asyncio
import os

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.openai import AsyncOpenAIModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        model = AsyncOpenAIModel(
            model_name=os.environ["OPENAI_MODEL"],
            api_key=os.environ["OPENAI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)
        calls: list[str] = []

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            return {"pay_123": "paid"}[payment_id]

        result = await agent.run(
            "Is synthetic payment pay_123 paid? Call lookup_payment exactly once "
            "with payment_id pay_123. After receiving the tool result, answer in "
            "one short sentence using the payment ID and status. "
            "Do not call the tool again.",
            max_tool_calls=1,
        )
        print("Lookup IDs:", calls)
        print(result.output)


asyncio.run(main())
PY
```

Check the first line to see whether the tool ran. `Lookup IDs: ['pay_123']` means the agent awaited the lookup once. An empty list means the model answered directly.

The agent advertises only its registered tools and validates arguments before execution. With `store=false`, the second request replays any encrypted reasoning items in order, followed by the function call and its result with the same `call_id`. With `max_tool_calls=1`, the model can still answer after the lookup. If it asks for another lookup, the agent raises `ToolCallLimitError` before executing it.

In a live check with `gpt-5.4-nano-2026-03-17`, both requests returned HTTP 200. The lookup ran once for `pay_123`, and the model answered “Payment ID pay_123 has status paid.” That run returned no reasoning items. The [offline tests](tests/test_openai.py) cover replay with and without those items, invalid calls and the execution limit.

Run the async OpenAI tests without credentials or network access.

```bash
uv run --offline --locked pytest -q tests/test_openai.py -k "async or stream or text_delta"
```

### Await a text reply from Gemini

From a [development checkout](#set-up-a-development-checkout), set `GEMINI_API_KEY` in your environment and set `GEMINI_MODEL` to a model available to your project through [Gemini Interactions v1](https://aistudio.google.com/api-reference/interactions-api/create-interaction?api-version=v1). This example sends the routing instruction and ticket below to Gemini in **one live request** that may incur charges. The answer can vary.

```bash
uv run --locked python - <<'PY'
import asyncio
import os

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.gemini import AsyncGeminiModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        model = AsyncGeminiModel(
            model_name=os.environ["GEMINI_MODEL"],
            api_key=os.environ["GEMINI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model, system_prompt="Route support tickets.")
        result = await agent.run("I was charged twice.")
        print(result.output)


asyncio.run(main())
PY
```

Your application owns the HTTPX client. Reuse it inside the `async with` block, which closes it on exit. Each run sends `store=false`. To continue the ticket, pass `message_history=result.messages` to the next `await agent.run(...)`. This preserves Gemini's ordered steps and [thought signatures](https://aistudio.google.com/docs/thinking#stateless-mode). The displayed text in `result.output` omits those signatures.

With no tools registered, `AsyncAgent` asks for a complete text reply. `AsyncGeminiModel` raises `ValueError` for malformed replies and unadvertised function calls. The adapter disables redirects and makes one HTTP attempt by default. You can [enable retries](#retry-an-async-model-request).

### Stream text from Gemini

From a [development checkout](#set-up-a-development-checkout), set `GEMINI_API_KEY` and choose a model that supports [Gemini Interactions v1](https://aistudio.google.com/api-reference/interactions-api?api-version=v1) for `GEMINI_MODEL`. This example sends a fictional payment status to Gemini in **one live request** that may incur charges. It never contacts a payment service.

```bash
uv run --locked python - <<'PY'
import asyncio
import os
from contextlib import aclosing

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.gemini import AsyncGeminiModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        model = AsyncGeminiModel(
            model_name=os.environ["GEMINI_MODEL"],
            api_key=os.environ["GEMINI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)
        prompt = "Payment pay_123 has status paid. Confirm it in one short sentence."
        async with aclosing(agent.stream(prompt)) as stream:
            async for piece in stream:
                print(piece, end="", flush=True)
        print()


asyncio.run(main())
PY
```

To stop early, add `break` after the `print` inside the loop, as in the [offline example](#stream-text-offline). Leaving the `aclosing` block closes the HTTP response and frees the agent's slot. You can reuse the HTTPX client inside its outer block.

The adapter yields text from active `model_output` steps in order, including spaces. It skips thoughts, signatures and metadata. A `step.stop` event ends one step. The reply succeeds only when `interaction.completed` reports status `completed`. If the connection drops after `"Payment "`, the next read raises an error. Treat the displayed text as partial. The SDK never retries or replays the stream.

To continue a previous `run()`, pass `message_history=result.messages` to `agent.stream(...)`. The request preserves signed steps and sends `store=false`. Streaming yields strings. Use `await agent.run(prompt)` for tool execution, a new transcript or token usage.

### Run an async tool with Gemini

This example checks the same synthetic payment as the [offline tool loop](#run-an-async-tool-loop-offline). The lookup runs locally and never contacts a payment service. Gemini receives the prompt and tool schema. If it requests the lookup, the second request also includes Gemini's earlier steps and the lookup result.

From a [development checkout](#set-up-a-development-checkout), set `GEMINI_API_KEY` in your environment and choose a `GEMINI_MODEL` that supports function calling through Gemini Interactions v1. Running this example makes **up to two live requests** that may incur charges.

```bash
uv run --locked python - <<'PY'
import asyncio
import os

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.gemini import AsyncGeminiModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        model = AsyncGeminiModel(
            model_name=os.environ["GEMINI_MODEL"],
            api_key=os.environ["GEMINI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)
        calls: list[str] = []

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            return {"pay_123": "paid"}[payment_id]

        result = await agent.run(
            "Is payment pay_123 paid? Call lookup_payment once with payment_id "
            "pay_123. Answer in one sentence with the payment ID and status.",
            max_tool_calls=1,
        )
        print("Lookup IDs:", calls)
        print(result.output)


asyncio.run(main())
PY
```

Check the first line to see whether the lookup ran. `Lookup IDs: ['pay_123']` means the agent awaited it once. `Lookup IDs: []` means Gemini answered directly.

The adapter accepts one advertised function call per response. The agent validates the arguments before execution. With `max_tool_calls=1`, Gemini can answer after receiving the result. If it requests another lookup, the agent raises `ToolCallLimitError` before a second execution.

With `store=false`, the adapter replays Gemini's thought steps in order and pairs the function call with its result using the call ID. For a follow-up question, pass `message_history=result.messages` to the next `await agent.run(...)`. This preserves the signatures from both the call and the answer without rerunning the recorded lookup.

In a live check with `gemini-3.5-flash-lite`, both requests returned HTTP 200. The lookup ran once for `pay_123`. The second request replayed the signed thought step and function call, then sent `paid` with the matching call ID. Gemini returned another signed thought step and answered “Payment pay_123 is paid.” The [offline replay test](tests/test_gemini.py) checks that a follow-up preserves both signatures.

Run the [async Gemini tests](tests/test_gemini.py) and [stream reader tests](tests/test_gemini_stream.py) without credentials or network access. They cover the payment lookup, signed history, invalid calls, execution limits, early text delivery, interruption and cleanup.

```bash
uv run --offline --locked pytest -q tests/test_gemini.py tests/test_gemini_stream.py -k "async or stream"
```

### Validate a JSON reply with Pydantic

Pass a Pydantic model class to `result.parse_output()` to get an instance of that class. In this offline example, a support desk reads the team and review flag from a completed reply.

```bash
uv run --locked python - <<'PY'
from typing import Literal

from pydantic import BaseModel

from agent_runtime import Agent
from agent_runtime.models import MockModel


class TicketRoute(BaseModel):
    team: Literal["billing", "technical"]
    needs_review: bool


model = MockModel('{"team":"billing","needs_review":false}')
result = Agent(model).run("I was charged twice.")
route = result.parse_output(TicketRoute)

print(route.team, route.needs_review)  # billing False
assert route.team == "billing"
assert route.needs_review is False
assert len(model.requests) == 1
PY
```

With a live model, ask for JSON in your prompt. Parsing runs locally after the model answers. It sends no schema to the provider and cannot tell whether the model chose the right team.

- The decoder requires the entire reply to be JSON. Malformed JSON, Markdown code fences, duplicate keys and non-finite numbers raise `ValueError`.
- Pydantic validates the decoded value in strict mode. JSON `false` becomes Python `False`. The string `"false"`, a missing field or an unsupported team raises `pydantic.ValidationError`. Your model controls how to handle extra fields.

If you handle these failures separately, catch `ValidationError` first because it inherits from `ValueError`. On success or failure, parsing preserves `result.output` and `result.messages` without repairing the reply, calling the model or executing tools. Retrying the whole run could repeat a tool's side effects.

### Register, validate, and execute tools

`@agent.tool` registers a function by name on one agent. `tool_schema()` describes the inputs as JSON Schema. Use `validate_tool_args()` to check a dictionary of named arguments without running the tool. Use `execute_tool()` to validate the arguments and call the function locally. Neither method calls the model.

```bash
uv run --locked python - <<'PY'
from agent_runtime import Agent
from agent_runtime.models import MockModel

agent = Agent(MockModel("OK"))

@agent.tool
def multiply(value: int, *, factor: int = 2) -> int:
    return value * factor

print(agent.tool_schema("multiply")["required"])
# ['value']

print(agent.validate_tool_args("multiply", {"value": 4}))
# {'value': 4, 'factor': 2}

print(agent.execute_tool("multiply", {"value": 4}))
# 8

print(agent.execute_tool("multiply", {"value": 4, "factor": 0}))
# 0

try:
    agent.execute_tool("multiply", {"value": True})
except ValueError as error:
    print(error)
# Invalid argument 'value'
PY
```

Validation returns a new dictionary and leaves the caller's input unchanged. Only omitted arguments receive their defaults, so an explicit `factor=0` stays zero. Strict validation rejects both `True` and `"4"` for an `int` parameter.

Tools can use positional-or-keyword and keyword-only parameters annotated with `int`, `float`, `str`, or `bool`. An unknown tool raises `KeyError`. Unsupported signatures, missing required arguments, and unexpected names raise `TypeError`. A value that fails validation raises `ValueError` naming the argument.

`Agent.execute_tool()` rejects coroutine functions, generator functions, and async generator functions with `TypeError`. For coroutine functions, [register the tool on an `AsyncAgent` and await `agent.execute_tool(...)`](#run-an-async-tool-loop-offline). Invalid inputs fail before the tool runs. For a valid call, the agent invokes the function once and returns its Python result unchanged. If the function raises, the original exception propagates without a retry. The tool may already have performed a side effect before it raised.

### Build distributions

From the repository root, export the committed files at `HEAD` into a fresh directory. This keeps uncommitted changes and local files out of the source archive. Build the wheel from that archive so a missing build input surfaces before distribution.

```bash
work=$(mktemp -d) &&
mkdir "$work/source" &&
git archive --format=tar --output="$work/source.tar" HEAD &&
tar -xf "$work/source.tar" -C "$work/source" &&
uv build --sdist "$work/source" --out-dir "$work/dist" &&
uv build --wheel "$work"/dist/*.tar.gz --out-dir "$work/dist" &&
ls -l "$work/dist"
```

Inspect both archives before sharing them. Check that the source archive includes the example, `pyproject.toml` and `README.md`, and that the wheel contains the SDK. The [installation check](#install-the-release-wheel) uses these two files together.

### Run with OpenAI

Set `OPENAI_API_KEY` in your environment and set `OPENAI_MODEL` to a Responses API model identifier available to your project. This example makes up to two live requests that may incur usage charges. The registered function returns a fixed README excerpt and never opens a file or runs a shell command.

```bash
uv run --locked python - <<'PY'
import os

import httpx

from agent_runtime import Agent
from agent_runtime.providers.openai import OpenAIModel

with httpx.Client(timeout=30.0) as client:
    model = OpenAIModel(
        model_name=os.environ["OPENAI_MODEL"],
        api_key=os.environ["OPENAI_API_KEY"],
        client=client,
    )
    agent = Agent(model)

    @agent.tool
    def read_project_readme() -> str:
        return "Run uv run --locked pytest"

    result = agent.run("How do I run this project's tests?", max_tool_calls=1)
    print(result.output)
PY
```

For text alone, omit the tool registration and call `agent.run("What is an HTTP adapter?")`. The caller owns the HTTPX client, and the `with` block closes it. The [HTTPX timeout](https://www.python-httpx.org/advanced/timeouts/) applies to network operations. The adapter propagates HTTPX errors and adds no retries.

The model can answer directly or request a function. When it requests `read_project_readme`, the runner validates the arguments, calls the function locally and appends the call and result to the transcript. The next request includes both items with the same `call_id`. With `max_tool_calls=1`, a second tool request stops the run before another execution.

- Each agent supplies its own tool names and schemas per request. Models that implement only `generate(messages)` keep their existing behavior. A model implementing `ToolAwareModel` receives those schemas through `generate_with_tools(messages, tools=...)` when tools are registered.
- The adapter sets `parallel_tool_calls=false` and accepts one function call per turn, optionally preceded by encrypted reasoning items. With `store=false`, it replays those items in order before the call and its output. String results pass through unchanged. Other results must be JSON serializable with finite numbers.
- Function definitions use `strict=false` so the model can omit optional arguments. The runner still validates inputs strictly and applies Python defaults only for omitted arguments.
- A refusal, incomplete response, unadvertised function, duplicate JSON key, multiple calls or a mix of text and calls raises `ValueError` before execution. Text such as `read_project_readme()` stays text. A later HTTP failure can occur after a tool has run. Retrying the entire run can repeat that effect.

#### Verify the exchange offline

The [OpenAI adapter tests](tests/test_openai.py) use `httpx.MockTransport` to simulate the Responses API without credentials or network access. The README test executes a local function once and checks both HTTP requests, the matching IDs, reasoning order and final answer. It covers omitted arguments and an explicit zero. The [developer assistant verification notes](examples/developer_assistant/README.md#verification) record a live OpenAI conversation and a run that hit the tool limit.

```bash
uv run --offline --locked pytest -q tests/test_openai.py -k readme_tool_loop
```

### Run with Gemini

Set `GEMINI_API_KEY` in your environment and set `GEMINI_MODEL` to a model available to your project that supports function calling through Interactions v1. This example makes up to two live requests that may incur usage charges. The registered function returns a fixed README excerpt without opening a file or running a shell command.

```bash
uv run --locked python - <<'PY'
import os

import httpx

from agent_runtime import Agent
from agent_runtime.providers.gemini import GeminiModel

with httpx.Client(timeout=30.0) as client:
    model = GeminiModel(
        model_name=os.environ["GEMINI_MODEL"],
        api_key=os.environ["GEMINI_API_KEY"],
        client=client,
    )
    agent = Agent(model, system_prompt="Be concise.")

    @agent.tool
    def read_project_readme() -> str:
        return "Run uv run --locked pytest"

    result = agent.run("How do I run this project's tests?", max_tool_calls=1)
    print(result.output)
PY
```

Gemini can answer directly or request `read_project_readme`. The runner validates the arguments, executes the function locally and sends the result back. With `max_tool_calls=1`, a second tool request raises `ToolCallLimitError` before another execution. For text alone, omit the tool registration and call `agent.run("What is an HTTP adapter?")`.

The adapter sends `POST https://generativelanguage.googleapis.com/v1/interactions` with `x-goog-api-key` authentication and no dated `Api-Revision` header. It follows the [Gemini Interactions v1 REST reference](https://aistudio.google.com/api-reference/interactions-api/create-interaction?api-version=v1).

- Each agent advertises its own tool names and schemas per request, even when agents share a model.
- One optional leading system message becomes `system_instruction`. Later or additional system messages raise `ValueError` before any request. User and assistant messages retain their order, whitespace and empty strings.
- For `completed` responses, the adapter joins the text from `model_output` steps in order. Thought steps stay out of the displayed answer. Text such as `read_project_readme()` never triggers execution.
- For `requires_action` responses, the adapter accepts one advertised `function_call`, optionally preceded by thought steps. The call's `id` becomes the `call_id` of the matching `function_result`. String results pass through unchanged. Other results must be JSON serializable with finite numbers.
- Malformed function calls, duplicate JSON keys, unadvertised tools, multiple calls in one turn and mixed text and calls raise `ValueError` before execution. Unsupported statuses, media and missing answer text also raise `ValueError`.

Each request uses `store=false`. To continue the conversation, pass `message_history=result.messages` to the next `agent.run()`. The adapter replays prior calls, results and [thought signatures](https://aistudio.google.com/docs/thinking#stateless-mode) in order without executing past calls again. Rebuilding history from `result.output` alone loses those signatures.

The caller owns the client and closes it through the `with` block. The [HTTPX timeout](https://www.python-httpx.org/advanced/timeouts/) limits individual network operations. The adapter disables redirects, propagates HTTPX failures and adds no retries. A caller-configured transport can have its own retry policy. If a request fails after a tool has executed, retrying the entire run can repeat that side effect.

#### Verify Gemini offline

The [Gemini adapter tests](tests/test_gemini.py) use `httpx.MockTransport` without credentials or network access. The README tool test checks two simulated requests and one local tool execution. A follow-up test checks that a third request preserves the signatures from both the call and the answer without running the tool again. The [developer assistant verification notes](examples/developer_assistant/README.md#verification) record a live two-question Gemini session.

```bash
uv run --offline --locked pytest -W error -q tests/test_gemini.py
```

### Verify SQLite checkpoints offline

A payment lookup returns `paid`, then the process crashes during the next model request. With checkpointing enabled, `Agent.run()` has already committed the full conversation through the tool result. The saved call identifies the payment, and its `call_id` links it to the result.

Run this from the repository root after `uv sync --locked`. The first Python process uses a local model and deliberately exits with code 17 during the follow-up request. The second process reopens SQLite and verifies the recovered history. Both processes run offline.

```bash
(
set -e
db=$(mktemp)
trap 'rm -f "$db"' EXIT
exit_code=0

uv run --offline --locked python - "$db" <<'PY' || exit_code=$?
import os
import sqlite3
import sys

from agent_runtime import Agent
from agent_runtime.checkpoints import CheckpointConfig, initialize_db
from agent_runtime.messages import ToolCall, ToolResult
from agent_runtime.usage import TokenUsage


class PaymentModel:
    def generate(self, messages):
        if isinstance(messages[-1], ToolResult):
            os._exit(17)  # Simulate a crash during the follow-up request.
        return ToolCall(
            "call_1",
            "lookup_payment",
            {"payment_id": "pay_42"},
            usage=TokenUsage(150, None, 155),
        )


agent = Agent(PaymentModel())


@agent.tool
def lookup_payment(payment_id: str) -> str:
    return {"pay_42": "paid"}[payment_id]


conn = sqlite3.connect(sys.argv[1])
initialize_db(conn)
agent.run("Was pay_42 paid?", checkpoint=CheckpointConfig(conn, "demo"))
PY
test "$exit_code" -eq 17

uv run --offline --locked python - "$db" <<'PY'
import sqlite3
import sys
from contextlib import closing

from agent_runtime.checkpoint_codec import decode_history
from agent_runtime.checkpoints import load_checkpoint
from agent_runtime.messages import Message, Role, ToolCall, ToolResult
from agent_runtime.usage import TokenUsage

with closing(sqlite3.connect(sys.argv[1])) as conn:
    checkpoint = load_checkpoint(conn, "demo")

assert checkpoint is not None
step, state = checkpoint
assert step == 1
assert state["version"] == 1
prompt, call, tool_result = decode_history(state)
assert isinstance(prompt, Message) and prompt.role is Role.USER
assert prompt.content == "Was pay_42 paid?"
assert isinstance(call, ToolCall) and call.name == "lookup_payment"
assert call.arguments == {"payment_id": "pay_42"}
assert call.usage == TokenUsage(150, None, 155)
assert isinstance(tool_result, ToolResult) and tool_result.result == "paid"
assert call.call_id == tool_result.call_id == "call_1"
print(f"Recovered step {step} — {call.call_id} returned {tool_result.result}")
PY
)
```

Expect `Recovered step 1 — call_1 returned paid`.

- **Step 1** represents the first completed tool call in this run. SQLite keeps the latest checkpoint for each run. Only a higher step number replaces it. Loading an unknown run returns `None`.
- **Version 1** identifies the conversation format. `encode_history()` produces a dictionary that the store writes as JSON. `decode_history()` uses the version to validate the format and rebuild the typed objects in order.

Use a fresh run ID and a dedicated, idle SQLite connection. Call `initialize_db(conn)` before the first run to create any missing tables. The runtime reserves the ID before the first model request. Once reserved, the ID stays in use even if the run fails.

If a tool fails, the previous checkpoint stays intact. If encoding or saving fails, the error propagates before the next model request. The runtime never automatically retries a tool.

**Crash window.** A process can crash after a tool changes an external system but before SQLite commits the result. For example, restarting a run could issue a second refund. If the service supports idempotency keys, reuse the same key for the same refund across runs.

The [offline replay tests](tests/test_checkpoint_replay.py) compare the next OpenAI and Gemini requests before and after restoration, including encrypted reasoning and thought signatures. Loading history does not automatically resume a run.

## Development checks

After `uv sync --locked`, run the development checks:

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest
```

To apply formatting changes locally, run `uv run --locked ruff format .` and review the diff.

The [CI workflow](.github/workflows/ci.yml) is configured to run these checks and build the distributions on Ubuntu with Python 3.15 for pushes to `main` and pull requests.

## Architectural references

We will study these projects to understand established SDK design and its trade-offs:

- [Pydantic AI](https://github.com/pydantic/pydantic-ai) — agent abstractions, model adapters, typed outputs, tools, and testing.
- [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) — runners, lifecycle management, tool dispatch, sessions, and tracing.
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) — protocol interfaces, transports, and client-server communication.

Genuine bugs or improvements discovered during this work are opportunities to contribute upstream.

## License

Licensed under the [MIT License](LICENSE).
