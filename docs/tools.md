# Tools and conversations

A tool is a Python function the model can ask your application to run. Use `@agent.tool` to register one. The SDK reads the parameter types, checks the arguments, and returns the function's result to the model.

[Install the SDK](installation.md) and run these examples with Python 3.13 or later. They work offline.

## Run a tool loop offline

Calculate a return deadline from the purchase date. The local model below makes a fixed request so you can try different return policies without an API key.

```python
from datetime import date, timedelta

from agent_runtime import Agent
from agent_runtime.messages import Message, Role, ToolCall, ToolResult


class ReturnsModel:
    def generate(self, messages):
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Message(Role.ASSISTANT, f"Return by {last.result}.")
        return ToolCall("return-1", "return_by", {"purchased": "2026-02-15"})


agent = Agent(ReturnsModel())


@agent.tool
def return_by(purchased: str, *, days: int = 30) -> str:
    return (date.fromisoformat(purchased) + timedelta(days=days)).isoformat()


result = agent.run("When can I return my order?", max_tool_calls=1)
print(result.output)  # Return by 2026-03-17.
print([type(item).__name__ for item in result.messages])
# ['Message', 'ToolCall', 'ToolResult', 'Message']
```

Change `days` to `14` and run the example again. The answer changes to `2026-03-01` because the model omitted that argument and Python supplied the default.

With [OpenAI](openai.md) or [Gemini](gemini.md), the provider chooses the tool and its arguments from the schemas the agent sends. A plain text reply that mentions a function never runs it.

## Register, validate, and execute tools

You can test a registered function before connecting a provider. Run this after the example above.

```python
print(agent.tool_schema("return_by")["required"])
# ['purchased']

args = {"purchased": "2026-02-15", "days": 0}
print(agent.validate_tool_args("return_by", args))
# {'purchased': '2026-02-15', 'days': 0}

print(agent.execute_tool("return_by", args))  # 2026-02-15
```

Only `execute_tool()` invokes the function. None of these methods contacts the model.

- Use named parameters annotated with `str`, `int`, `float` or `bool`. Keyword-only parameters work. Positional-only parameters, `*args` and `**kwargs` are unsupported.
- Validation is strict. Passing `"30"` for an integer raises `ValueError`. A missing required argument or an extra keyword raises `TypeError`. Validate business rules such as a nonnegative return window inside the tool.
- Each tool name must be unique on an agent. Use a regular function with `Agent` and a coroutine function with [`AsyncAgent`](async.md#run-an-async-tool-loop-offline).
- Return a string or a JSON-compatible value for provider calls and checkpoints. Avoid non-finite numbers.

The default limit is ten executions per run. Set `max_tool_calls=0` to prevent execution. When the budget is spent, the model can still answer. Another call raises `ToolCallLimitError` before the tool runs. A tool exception stops the run immediately.

## Continue or branch a conversation

Each call to `run()` starts fresh. Pass the same transcript to two calls to explore separate follow-ups.

```python
from agent_runtime import Agent
from agent_runtime.messages import Message, Role
from agent_runtime.models import MockModel

model = MockModel("OK")
agent = Agent(model, system_prompt="Plan short trips.")
trip = agent.run("Plan a weekend in Kochi.")
agent.run("Can we go by train?", message_history=trip.messages)
agent.run("Where can we stay?", message_history=trip.messages)

for request in model.requests[1:]:
    print(
        [m.content for m in request if isinstance(m, Message) and m.role == Role.USER]
    )
```

```text
['Plan a weekend in Kochi.', 'Can we go by train?']
['Plan a weekend in Kochi.', 'Where can we stay?']
```

Keep `result.messages` intact. It includes the tool calls, results and provider data needed for the next request. Replaying history does not execute earlier calls. A system message can appear only at the beginning and must agree with the agent's configured system prompt.

## Validate a JSON reply with Pydantic

Route a support ticket to a known queue. `MockModel` supplies a sample JSON reply so the validation is reproducible.

```python
from typing import Literal

from pydantic import BaseModel, ConfigDict

from agent_runtime import Agent
from agent_runtime.models import MockModel


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    queue: Literal["billing", "technical"]
    urgent: bool


agent = Agent(MockModel('{"queue": "billing", "urgent": false}'))
result = agent.run("Classify this ticket as JSON. I need a copy of my invoice.")
ticket = result.parse_output(Ticket)
print(ticket.queue)  # billing
```

`parse_output()` checks the final text locally. It makes no model request. With a live model, describe the JSON format in the prompt and catch `ValueError` for invalid JSON or a failed schema check. Pydantic raises the more specific `ValidationError` for schema failures. The [developer assistant](../examples/developer_assistant/README.md#get-a-json-project-report) also checks that the fields agree with the tool results.

[All guides](README.md) · [Async tools](async.md) · [Token usage](usage.md)
