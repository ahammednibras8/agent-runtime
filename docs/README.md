# Agent Runtime documentation

[Install the Python SDK](installation.md) and [run your first agent](../README.md#quickstart). The local examples work without an API key. The provider guides include live Python examples and offline tests.

## Build an agent

- [Register a Python tool](tools.md#run-a-tool-loop-offline) and check its arguments before it runs.
- [Continue a conversation](tools.md#continue-or-branch-a-conversation) or ask two independent follow-up questions.
- [Validate a JSON reply](tools.md#validate-a-json-reply-with-pydantic) with a Pydantic model.
- [Connect your own model](design.md#connect-your-own-model) using the SDK's Python protocols.

## Choose a provider

| Task | OpenAI Responses | Gemini Interactions |
| --- | --- | --- |
| Call a function | [Calculate a material order](openai.md#run-with-openai) | [Count nights between dates](gemini.md#run-with-gemini) |
| Await a tool | [Check the interpreter version](openai.md#run-an-async-tool-with-openai) | [Read the installed SDK version](gemini.md#run-an-async-tool-with-gemini) |
| Stream text | [OpenAI streaming](openai.md#stream-text-from-openai) | [Gemini streaming](gemini.md#stream-text-from-gemini) |

## Run an application

- [Async execution](async.md) covers concurrent runs, deadlines, retries and cancellation.
- [Token usage](usage.md) explains how to calculate costs and handle missing counts.
- [SQLite recovery](recovery.md) shows how to resume an interrupted synchronous run from a source checkout.
- [Developer assistant](../examples/developer_assistant/README.md) combines tools, conversation history and a validated JSON report in a command-line application.

[Architecture](design.md) · [Release notes](../CHANGELOG.md) · [Roadmap](../README.md#roadmap)
