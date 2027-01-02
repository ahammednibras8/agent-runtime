# Agent Runtime

A typed Python SDK for building AI agents with OpenAI, Google Gemini, or your own model.

Register Python functions as tools and run an agent synchronously or asynchronously. The SDK builds tool schemas from type hints, validates arguments, executes calls, and returns the final answer with the conversation history and token usage.

[Quickstart](#quickstart) · [Documentation](docs/README.md) · [Examples](examples/developer_assistant/README.md) · [Releases](https://github.com/ahammednibras8/agent-runtime/releases) · [Roadmap](#roadmap)

<a id="install-the-release-wheel"></a>

## Installation

Requires **Python 3.13+**. Install [v0.3.0](https://github.com/ahammednibras8/agent-runtime/releases/tag/v0.3.0) from GitHub in a virtual environment.

```bash
python -m pip install https://github.com/ahammednibras8/agent-runtime/releases/download/v0.3.0/agent_runtime-0.3.0-py3-none-any.whl
```

[Install with uv](docs/installation.md#install-the-release-wheel) · [Set up a source checkout](docs/installation.md#set-up-a-development-checkout)

## Quickstart

Give an agent a date calculator. The model chooses the arguments and Python does the arithmetic.

Set `OPENAI_API_KEY` and `OPENAI_MODEL` to use a model that supports function calling. This example makes live requests that may incur charges. You can also [run a tool loop offline](docs/tools.md#run-a-tool-loop-offline).

```python
import os
from datetime import date, timedelta

import httpx

from agent_runtime import Agent
from agent_runtime.providers.openai import OpenAIModel

with httpx.Client(timeout=30) as client:
    model = OpenAIModel(
        os.environ["OPENAI_MODEL"],
        api_key=os.environ["OPENAI_API_KEY"],
        client=client,
    )
    agent = Agent(model)

    @agent.tool
    def add_days(start_date: str, days: int) -> str:
        return (date.fromisoformat(start_date) + timedelta(days=days)).isoformat()

    result = agent.run("Use add_days to find the date 90 days after 2026-01-01.")
    print(result.output)
```

The tool returns `2026-04-01`. The model writes the final response. To switch to [Gemini](docs/gemini.md#run-with-gemini), pass a `GeminiModel` to `Agent` and keep the same tool.

### Working with results

Both `Agent.run()` and `await AsyncAgent.run()` return a [`RunResult`](src/agent_runtime/agent.py).

| API | Use |
| --- | --- |
| `result.output` | Read the assistant's final text. |
| `result.messages` | Inspect the full conversation, including tool calls and results. |
| `result.parse_output(MyModel)` | Validate a JSON reply against a Pydantic model. |
| `result.usage` | Read token counts and estimate cost with your own rates. |

Each run starts with a fresh conversation by default. To [continue or branch it](docs/tools.md#continue-or-branch-a-conversation), pass `message_history=result.messages` to the next call.

## Async and streaming

Use `await agent.run(...)` for a complete result with async tools, or `agent.stream(...)` for text as it arrives. This example runs locally with a mock model.

```python
import asyncio

from agent_runtime import AsyncAgent
from agent_runtime.models import StreamingMockModel


async def main() -> None:
    agent = AsyncAgent(StreamingMockModel("Hello", " world!"))
    async for text in agent.stream("Say hello"):
        print(text, end="", flush=True)


asyncio.run(main())
```

Stream from [OpenAI](docs/openai.md#stream-text-from-openai) or [Gemini](docs/gemini.md#stream-text-from-gemini) using the same interface. Streaming yields text only. Use `run()` when you need tools, history or usage.

## Documentation

| Guide | Topics |
| --- | --- |
| [Tools and conversations](docs/tools.md) | Tool schemas, strict validation, conversation history and structured output |
| Model providers | [OpenAI Responses](docs/openai.md) and [Gemini Interactions](docs/gemini.md) |
| [Async execution](docs/async.md) | Async tools, concurrency limits, deadlines, retries and errors |
| [Token usage](docs/usage.md) | Per-run counts, missing usage and cost estimates |
| [Checkpointing](docs/recovery.md) | Save and resume synchronous runs with SQLite. Available from source ahead of v0.4. |
| [Architecture](docs/design.md) | The execution loop, persistence and failure handling |

The [developer assistant](examples/developer_assistant/README.md) is a complete example that reads project files, answers questions and returns a validated JSON report.

## Roadmap

The SDK has its own execution loop and model interfaces. The next milestone is durable execution for long-running agents.

| Version | Scope |
| --- | --- |
| v0.1 | Python package, typed messages, model protocol and mock provider |
| [v0.2](docs/releases/v0.2.0.md) | OpenAI and Gemini adapters, tool calling, conversation history and structured output |
| [v0.3](docs/releases/v0.3.0.md) | Async execution, streaming, concurrency, retries, deadlines, cancellation and usage tracking |
| **v0.4 · In progress** | SQLite checkpoints, crash recovery, async persistence, pause and resume, and human approval |
| v0.5 | MCP client, PostgreSQL, OpenTelemetry tracing and evaluations |
| v1.0 | CLI, documentation site, reproducible benchmarks, PyPI release and technical articles |

[Design goals and planned stack](docs/design.md) · [Changelog](CHANGELOG.md)

## Development checks

From a [source checkout](docs/installation.md#set-up-a-development-checkout), install dependencies and run the same checks as [CI](.github/workflows/ci.yml).

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest
```

## License

[MIT](LICENSE)
