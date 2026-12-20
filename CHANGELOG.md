# Changelog

## 0.2.0

Agent Runtime's first release combines the Python SDK and a [developer assistant](examples/developer_assistant/README.md) that reads project files. It requires Python 3.13 or newer. See the [installation instructions](README.md#install-the-release-wheel) for the wheel and example.

### Added

- Run an agent with OpenAI Responses, Gemini Interactions, a custom synchronous model, or a local `MockModel` that records requests.
- Continue or branch a conversation by passing `RunResult.messages` to `Agent.run(message_history=...)`. The transcript preserves tool calls and their results without re-executing them.
- Register Python functions with `@agent.tool`. The SDK generates input schemas, applies defaults for omitted arguments and validates values before calling a tool.
- Limit tool executions with `max_tool_calls` (default 10 per run). Once the limit is reached, the model can still answer. A further tool request raises `RuntimeError` before execution.
- Validate a completed JSON reply locally with `RunResult.parse_output()` and a Pydantic model. Parsing makes no additional model request.
- Run the developer assistant offline or ask either provider for a JSON report. The assistant checks the Python requirement and test command against tool results before printing the report.

### Limitations

- The public API is provisional. Execution is synchronous and supports one tool call per model turn.
- Tool parameters must be positional-or-keyword or keyword-only and annotated with `int`, `float`, `str` or `bool`.
- The SDK has no automatic retries or durable checkpoints. Restarting a failed run can repeat a tool's side effects.
