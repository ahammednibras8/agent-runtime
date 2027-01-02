# OpenAI Responses

[Install Agent Runtime](installation.md), then set `OPENAI_API_KEY` and `OPENAI_MODEL` in your environment. Choose a model that supports [function calling with the Responses API](https://developers.openai.com/api/docs/guides/function-calling).

The Python examples make live requests and may incur charges. [Check the adapter offline](#verify-openai-offline) to run the tests without credentials.

## Run with OpenAI

Calculate how much fabric to order when a supplier sells full rolls only. The model supplies the measurements and a local function rounds up.

```python
import os
from math import ceil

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
    def rolls_needed(metres: int, roll_length: int = 25) -> int:
        return ceil(metres / roll_length)

    prompt = "Use rolls_needed for 112 metres of fabric in 25-metre rolls."
    result = agent.run(prompt, max_tool_calls=1)
    print(result.output)
```

The tool returns `5`. The model may also answer directly. To see which happened, inspect `result.messages` for a `ToolCall` and its matching `ToolResult`. For text alone, omit the decorated function and pass your prompt to `agent.run()`.

The adapter sets `store=false` and `parallel_tool_calls=false`. The tool schema uses `strict=false` so a model can omit an optional parameter like `roll_length`. Python applies the default and the SDK validates the arguments strictly before calling the function.

To continue the conversation, pass `message_history=result.messages` to the next run while the client is open. This preserves encrypted reasoning items and tool results needed to replay the request.

## Await a text reply from OpenAI

Use `result = await agent.run(prompt)` with an `AsyncAgent`. For a text-only reply, leave out the tool registration in the example below and use your own prompt.

## Run an async tool with OpenAI

Let the model check which Python version is running. The tool reads the interpreter version locally and returns it to the model. Your application owns the HTTP client. Create it once and reuse it for the requests in the run.

```python
import asyncio
import os
import platform

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.openai import AsyncOpenAIModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        model = AsyncOpenAIModel(
            os.environ["OPENAI_MODEL"],
            api_key=os.environ["OPENAI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)

        @agent.tool
        async def python_version() -> str:
            return await asyncio.to_thread(platform.python_version)

        result = await agent.run(
            "Use python_version to check the interpreter version.",
            max_tool_calls=1,
            timeout=30,
        )
        print(result.output)
        print(result.usage)


asyncio.run(main())
```

The client timeout applies to network operations. The run has a 30-second deadline across all requests and tools. To enable [request retries](async.md#retry-an-async-model-request), pass `max_retries=2` to `AsyncOpenAIModel`. The default is zero.

## Stream text from OpenAI

Use `stream()` to display the first words while the rest of the answer arrives.

```python
import asyncio
import os
from contextlib import aclosing

import httpx

from agent_runtime import AsyncAgent
from agent_runtime.providers.openai import AsyncOpenAIModel


async def main() -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        model = AsyncOpenAIModel(
            os.environ["OPENAI_MODEL"],
            api_key=os.environ["OPENAI_API_KEY"],
            client=client,
        )
        agent = AsyncAgent(model)
        prompt = "Explain a Python iterator in two sentences."
        async with aclosing(agent.stream(prompt)) as stream:
            async for text in stream:
                print(text, end="", flush=True)
        print()


asyncio.run(main())
```

The adapter forwards each output text delta, including whitespace. A text part can end before the response completes. If the stream raises, treat displayed text as partial. Streams do not run tools or report usage. The SDK never retries a stream.

## Errors

- `httpx.HTTPError` covers transport and HTTP status failures. A follow-up request can fail after the tool has run.
- `ValueError` can mean a refusal, incomplete response or malformed function call. Both adapters reject unadvertised tools, duplicate JSON keys, multiple calls in one turn and mixed text and calls.
- `ToolCallLimitError` stops the next tool before it executes. The model can still answer after reaching the limit.

## Verify OpenAI offline

From a [source checkout](installation.md#set-up-a-development-checkout), run the HTTP transport tests. They exercise reasoning replay, tool calls, retries and streaming.

```bash
uv run --offline --locked pytest -q tests/test_openai.py
```

[All guides](README.md) · [Gemini Interactions](gemini.md) · [Usage and cost](usage.md)
