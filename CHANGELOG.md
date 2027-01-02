# Changelog

[Release downloads](https://github.com/ahammednibras8/agent-runtime/releases) · [Installation](docs/installation.md) · [Roadmap](README.md#roadmap)

## Unreleased

- Synchronous runs can [checkpoint completed tool calls in SQLite](docs/recovery.md). Call `agent.resume(checkpoint)` to continue from the last saved step. The saved tool calls count toward the run's limit. The returned usage covers replies received after resuming.
- Recovery preserves OpenAI reasoning items and Gemini thought signatures. A request in progress can repeat. An external write can also repeat if the process stops before the result is committed.

## 0.3.0

[Release notes](docs/releases/v0.3.0.md) · [Download](https://github.com/ahammednibras8/agent-runtime/releases/tag/v0.3.0)

### Added

- `AsyncAgent.run()` supports coroutine tools with OpenAI Responses and Gemini Interactions. `AsyncAgent.stream()` yields text as it arrives.
- `max_concurrency` limits active runs and streams per agent. A run's `timeout` includes queueing, requests, retry delays and tool execution.
- Async adapters accept `max_retries` for connection errors, connect timeouts and HTTP 503. The default is zero.
- Both agents report `result.usage`. Pass your rates to `estimate_cost()` to price the reported input and output tokens.

### Changed

- Both agents raise `ToolCallLimitError` before exceeding the tool limit. It inherits from `RuntimeError`. An expired async deadline raises `RunTimeoutError`, a subclass of `TimeoutError`.
- The [developer assistant](examples/developer_assistant/README.md) runs asynchronously and adds `--stream` and `--rates`. Report mode waits for client cleanup before writing JSON.

### Limitations

Streams skip tools, return no transcript or usage report and do not retry. The v0.3.0 wheel cannot resume interrupted runs.

## 0.2.0

[Release notes](docs/releases/v0.2.0.md) · [Download](https://github.com/ahammednibras8/agent-runtime/releases/tag/v0.2.0)

### Added

- First release for Python 3.13+. `Agent.run()` accepts an OpenAI, Gemini, custom or mock model.
- `@agent.tool` registers a function, builds its input schema and validates arguments. The default budget is ten executions per run.
- `message_history` lets callers continue or branch a conversation. `result.parse_output()` validates JSON locally with Pydantic.
- The developer assistant reads the project's Python requirement and test command. Report mode verifies both values against the tool results.

### Limitations

Execution is synchronous with one tool call per model turn. The runner raises `RuntimeError` at the tool limit. Tool arguments support `int`, `float`, `str` and `bool`. There are no automatic retries or durable checkpoints in this version.
