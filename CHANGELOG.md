# Changelog

## 0.3.0

Use `AsyncAgent.run()` to await a complete answer or `AsyncAgent.stream()` to display text as it arrives. Both support OpenAI Responses and Gemini Interactions. The synchronous `Agent` remains available.

### Added

- Register async tools with `@agent.tool`. Within a run, `AsyncAgent` validates and awaits one tool call at a time and sends the result back to the model.
- Set `max_concurrency` to limit active runs and streams on one agent. Set `timeout` on `AsyncAgent.run()` to share one deadline across queueing, model requests, retry delays and tools.
- Enable `max_retries` on either async provider adapter to retry connection failures, connect timeouts and HTTP 503 responses during `run()`. A retry resends the failed model request with any completed tool results. Retries are off by default and can incur additional charges.
- Read `result.usage` after a synchronous or async run. Missing token counts stay unknown. Call `result.usage.estimate_cost()` with your own input and output rates per million tokens to estimate the cost.

### Changed

- Both agents raise `ToolCallLimitError` (a subclass of `RuntimeError`) before executing a tool beyond the limit. An expired async run deadline raises `RunTimeoutError` (a subclass of `TimeoutError`).
- The [developer assistant](examples/developer_assistant/README.md) now runs asynchronously, supports `--stream` and accepts optional pricing with `--rates`. In `--report` mode it prints validated JSON only after the HTTP client closes successfully.

### Limitations

- Streaming yields text only. It skips tools and returns no transcript or usage report. If a stream fails, any text already displayed is partial. The SDK does not retry the stream or replay its output.
- Interrupted runs have no durable checkpoint. Restarting a run can repeat tool side effects.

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
