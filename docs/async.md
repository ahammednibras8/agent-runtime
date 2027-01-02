# Async runs and streaming

Use `AsyncAgent` when an application needs to handle several requests while it waits for a model or a tool. The examples below run without provider credentials.

## Await a single text reply offline

`await agent.run()` returns the same [`RunResult`](../README.md#working-with-results) as the synchronous API. A mock lets you check the prompt your application sends.

```python
import asyncio

from agent_runtime import AsyncAgent
from agent_runtime.models import MockModel


async def main() -> None:
    model = MockModel("billing")
    agent = AsyncAgent(model, system_prompt="Choose billing or technical.")
    result = await agent.run("I need an invoice.", timeout=10)
    print(result.output)  # billing
    print(model.requests[0][0].content)  # Choose billing or technical.


asyncio.run(main())
```

For a live request, use [`AsyncOpenAIModel`](openai.md#await-a-text-reply-from-openai) or [`AsyncGeminiModel`](gemini.md#await-a-text-reply-from-gemini). Keep the HTTP client open for the lifetime of the agent's requests.

## Run an async tool loop offline

Read the Python requirement from this repository. Run the following script from the [checkout](installation.md#set-up-a-development-checkout) root. The model requests the tool by name. The answer comes from `pyproject.toml`.

```python
import asyncio
import tomllib
from pathlib import Path

from agent_runtime import AsyncAgent
from agent_runtime.messages import Message, Role, ToolCall, ToolResult
from agent_runtime.models import MockModel


class ProjectModel(MockModel):
    async def generate_with_tools_async(self, messages, *, tools):
        assert "python_requirement" in tools
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Message(Role.ASSISTANT, f"Python {last.result}")
        return ToolCall("req-1", "python_requirement", {})


async def main() -> None:
    agent = AsyncAgent(ProjectModel("No tools available."))

    @agent.tool
    async def python_requirement() -> str:
        path = Path("pyproject.toml")
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
        return tomllib.loads(text)["project"]["requires-python"]

    result = await agent.run("Which Python versions work?", max_tool_calls=1)
    print(result.output)  # Python >=3.13


asyncio.run(main())
```

`ProjectModel` inherits `generate_async()` from `MockModel`. When tools are registered, the agent calls `generate_with_tools_async()` with their schemas. A custom async model needs both methods to request tools.

`AsyncAgent.tool` requires an `async def` function. Here `asyncio.to_thread` moves a blocking file read off the event loop. For a network tool, await an async client directly.

To test the function without the model, use `await agent.execute_tool("python_requirement", {})` inside `main()` after registration. Tools execute one at a time within a run.

## Limit concurrent runs

Set `max_concurrency` on the shared agent. The example submits three prompts and allows at most two runs to occupy slots at once.

```python
import asyncio

from agent_runtime import AsyncAgent
from agent_runtime.models import MockModel


async def main() -> None:
    agent = AsyncAgent(MockModel("received"), max_concurrency=2)
    tickets = ["Invoice missing", "Cannot sign in", "Change my plan"]
    results = await asyncio.gather(*(agent.run(t, timeout=15) for t in tickets))
    for ticket, result in zip(tickets, results, strict=True):
        print(ticket, result.output)


asyncio.run(main())
```

Runs and streams share the slots on that agent. Separate agents have separate limits. The default is unlimited. A concurrency limit controls work in progress, so a provider's requests-per-minute quota may still require a rate limiter.

## Set a deadline for an entire run

`timeout=15` gives the run 15 seconds **including time in the queue**. Waiting two seconds for a slot leaves about 13 seconds for requests, retry delays and tools. A [client timeout](https://www.python-httpx.org/advanced/timeouts/) applies separately to network operations.

## Handle execution limits

Catch SDK exceptions before their Python base classes.

```python
from agent_runtime import AsyncAgent, RunTimeoutError, ToolCallLimitError


async def answer(agent: AsyncAgent, prompt: str) -> str:
    try:
        result = await agent.run(prompt, timeout=15, max_tool_calls=3)
    except RunTimeoutError:
        return "The run exceeded 15 seconds."
    except ToolCallLimitError:
        return "The model requested a fourth tool call."
    except TimeoutError:
        return "A model or tool raised its own timeout."
    return result.output
```

`RunTimeoutError` extends `TimeoutError`. `ToolCallLimitError` extends `RuntimeError`. A deadline cancels the coroutine, but a worker thread or external service may still finish its work. Check the outcome before repeating a write.

## Retry an async model request

The [OpenAI](openai.md#await-a-text-reply-from-openai) and [Gemini](gemini.md#await-a-text-reply-from-gemini) async adapters accept `max_retries`. The default is zero. A value of two allows up to three attempts for each eligible request.

| Failure | Behavior with retries enabled |
| --- | --- |
| Connection error, connect timeout or HTTP 503 | Retry the same request, including any completed tool results. |
| Read timeout, HTTP 429, invalid reply or tool exception | Propagate the error. |
| Interrupted stream | Stop the stream. Text already displayed is partial. |

The adapter uses randomized backoff and honors a valid `Retry-After` on a 503. Each attempt uses the remaining run deadline and may incur charges. Retrying a request preserves the current transcript. Starting a new run can repeat work.

## Stream text offline

Use `stream()` for incremental text. `aclosing` releases the stream and its concurrency slot even if you leave the loop early.

```python
import asyncio
from contextlib import aclosing

from agent_runtime import AsyncAgent
from agent_runtime.models import StreamingMockModel


async def main() -> None:
    agent = AsyncAgent(StreamingMockModel("Ready", " to ship."))
    async with aclosing(agent.stream("Status?")) as stream:
        async for part in stream:
            print(part, end="", flush=True)
    print()


asyncio.run(main())
```

Output is `Ready to ship.` Streaming skips tools and produces no final transcript or usage report. For those, use `run()`. To limit a stream's duration, wrap the consumption loop in `asyncio.timeout(...)`.

[All guides](README.md) · [OpenAI streaming](openai.md#stream-text-from-openai) · [Gemini streaming](gemini.md#stream-text-from-gemini)
