# Gemini Interactions

[Install Agent Runtime](installation.md), then set `GEMINI_API_KEY` and `GEMINI_MODEL` in your environment. Choose a model that supports [Gemini Interactions](https://ai.google.dev/gemini-api/docs/interactions) and function calling.

The Python examples make live requests and may incur charges. [Check the adapter offline](#verify-gemini-offline) to run the tests without credentials.

## Run with Gemini

Calculate the duration of a trip using ISO calendar dates. The calculation uses Python’s `datetime` module.

```python
import os
from datetime import date

import httpx

from agent_runtime import Agent
from agent_runtime.providers.gemini import GeminiModel

with httpx.Client(timeout=30) as client:
    model = GeminiModel(
        os.environ["GEMINI_MODEL"],
        api_key=os.environ["GEMINI_API_KEY"],
        client=client,
    )
    agent = Agent(model)

    @agent.tool
    def nights(check_in: str, check_out: str) -> int:
        return (date.fromisoformat(check_out) - date.fromisoformat(check_in)).days

    prompt = "Use nights for a stay from 2026-06-29 to 2026-07-03."
    result = agent.run(prompt, max_tool_calls=1)
    print(result.output)
```

The tool returns `4`. The model may also answer directly. To see which happened, inspect `result.messages` for a `ToolCall` and its matching `ToolResult`. For text alone, omit the decorated function and pass your prompt to `agent.run()`.

The SDK sends the leading system prompt as `system_instruction` and uses `store=false`. It pairs a `function_call` with its `function_result` by ID. The full transcript includes Gemini thought signatures, even though `result.output` contains only the final text.

To continue the conversation, pass `message_history=result.messages` to the next run while the client is open. This preserves the thought signatures and tool results needed to replay the request.

## Await a text reply from Gemini

Use `result = await agent.run(prompt)` with an `AsyncAgent`. For a text-only reply, leave out the tool registration in the example below and use your own prompt.

## Run an async tool with Gemini

Read the version of the installed SDK without blocking the event loop. The tool shares only the version string with the model. Your application owns the HTTP client. Create it once and reuse it for the requests in the run.

```python
import asyncio
import os
from importlib.metadata import version

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.gemini import AsyncGeminiModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        model = AsyncGeminiModel(
            os.environ["GEMINI_MODEL"],
            api_key=os.environ["GEMINI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)

        @agent.tool
        async def installed_sdk_version() -> str:
            return await asyncio.to_thread(version, "agent-runtime")

        result = await agent.run(
            "Use installed_sdk_version to check which SDK is installed.",
            max_tool_calls=1,
            timeout=30,
        )
        print(result.output)
        print(result.usage)


asyncio.run(main())
```

The client timeout applies to network operations. The run has a 30-second deadline across all requests and tools. To enable [request retries](async.md#retry-an-async-model-request), pass `max_retries=2` to `AsyncGeminiModel`. The default is zero.

## Stream text from Gemini

Use `stream()` to display the first words while the rest of the answer arrives.

```python
import asyncio
import os
from contextlib import aclosing

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.gemini import AsyncGeminiModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        model = AsyncGeminiModel(
            os.environ["GEMINI_MODEL"],
            api_key=os.environ["GEMINI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)
        prompt = "Give me two tips for planning a train journey."
        async with aclosing(agent.stream(prompt)) as stream:
            async for text in stream:
                print(text, end="", flush=True)
        print()


asyncio.run(main())
```

The adapter forwards text from model output steps and skips thoughts and signatures. A step can end before the interaction completes. If the stream raises, treat displayed text as partial. Streams do not run tools or report usage. The SDK never retries a stream.

## Errors

- `httpx.HTTPError` covers transport and HTTP status failures. A follow-up request can fail after the tool has run.
- `ValueError` can mean an unsupported interaction status, missing text or a malformed function call. Both adapters reject unadvertised tools, duplicate JSON keys, multiple calls in one turn and mixed text and calls.
- `ToolCallLimitError` stops the next tool before it executes. The model can still answer after reaching the limit.

## Verify Gemini offline

From a [source checkout](installation.md#set-up-a-development-checkout), run the HTTP transport tests. They exercise thought signatures, tool calls, retries and streaming.

```bash
uv run --offline --locked pytest -q tests/test_gemini.py tests/test_gemini_stream.py
```

[All guides](README.md) · [OpenAI Responses](openai.md) · [Usage and cost](usage.md)
