# How Agent Runtime works

The SDK runs inside your Python process. Your application supplies a model and registers functions. The agent manages the conversation and decides when to call each function, request another reply or return a result.

## Follow a run

A model can answer immediately or request a tool. For a question like “When does my return window close?”, a single tool call produces this transcript.

| Item | Example | Added by |
| --- | --- | --- |
| `Message` | User asks for the return deadline | Application |
| `ToolCall` | `return_by(purchased="2026-02-15")` | Model |
| `ToolResult` | `2026-03-17` | Agent |
| `Message` | “Return by March 17.” | Model |

The [execution loop](../src/agent_runtime/agent.py) checks the remaining tool budget, validates arguments and calls the registered function. It pairs the call and result by ID. Both go into the next model request. A final assistant message ends the loop. [Run the example](tools.md#run-a-tool-loop-offline).

## Connect your own model

A class can implement the [model protocols](../src/agent_runtime/models.py) without inheriting from an SDK base class. Here a local model turns a user message into a short issue title.

```python
from collections.abc import Sequence

from agent_runtime import Agent
from agent_runtime.messages import ConversationItem, Message, Role


class TitleModel:
    def generate(self, messages: Sequence[ConversationItem]) -> Message:
        last = messages[-1]
        if not isinstance(last, Message) or last.role != Role.USER:
            raise ValueError("Expected a user message")
        return Message(Role.ASSISTANT, last.content.splitlines()[0][:72])


agent = Agent(TitleModel())
print(agent.run("Search fails on mobile\nSteps to reproduce...").output)
# Search fails on mobile
```

| Capability | Implement |
| --- | --- |
| Synchronous replies | `generate(messages)` returning `Message` or `ToolCall` |
| Async replies | `generate_async(messages)` as a coroutine returning a `Message` |
| Tool discovery | Add `generate_with_tools(messages, *, tools)` or `generate_with_tools_async` to receive registered schemas |
| Async text streaming | Add `stream_async(messages)` yielding strings |

A custom async model must implement both `generate_async` and `generate_with_tools_async` to request tools. [See a working example](async.md#run-an-async-tool-loop-offline).

The [OpenAI](../src/agent_runtime/providers/openai.py) and [Gemini](../src/agent_runtime/providers/gemini.py) adapters translate between these types and the provider's HTTP format. A custom model can attach `TokenUsage` to each reply.

## State and persistence

- **Conversation history** belongs to the caller. Pass `result.messages` to a new run to continue a conversation. Each new run has its own tool budget.
- **A checkpoint** belongs to an interrupted run. The [SQLite store](../src/agent_runtime/checkpoints.py) keeps the latest completed step per run ID. Only a higher step replaces it. The [codec](../src/agent_runtime/checkpoint_codec.py) writes a versioned JSON transcript, including provider replay data.
- **The step number** counts only the current run's tools. If you import a conversation with three old calls and execute one new tool, the checkpoint is step one. [See the budget test](../tests/test_agent_checkpoints.py).

## Failure cases

| Interruption | State available to the caller |
| --- | --- |
| Before the first checkpoint | The ID is reserved. No step can be resumed. |
| After an external write, before the commit | The previous checkpoint, if any. Verify the external write before retrying. |
| After the commit, during the next request | The saved tool result. The interrupted model request can repeat. |
| After the final answer | The last tool checkpoint. Store the final answer separately if your application needs to retrieve it later. |

[Run the crash demo](recovery.md#run-the-crash-demo) or inspect the [provider replay tests](../tests/test_checkpoint_replay.py).

## Planned work

The [roadmap](../README.md#roadmap) includes a ten-step recovery benchmark. The experiment will interrupt a run after step seven and measure recovery latency, repeated requests, duplicate tool executions and token usage while completing steps eight through ten.

The runtime uses Pydantic, HTTPX, asyncio and SQLite. Development uses Python 3.15, uv, Hatchling, pytest, Pyright, Ruff and GitHub Actions. Future integrations include the MCP Python SDK, PostgreSQL and OpenTelemetry. Testing and distribution plans include pytest-asyncio, Hypothesis, MkDocs and PyPI. A hosted service would be a separate project.

## Design references

- [Pydantic AI](https://ai.pydantic.dev/tools/) for typed tools and model adapters.
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/running_agents/) for run lifecycles and conversation state.
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) for protocol and transport interfaces.

[All guides](README.md) · [SDK overview](../README.md)
