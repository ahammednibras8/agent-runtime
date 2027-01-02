# Developer assistant

Ask which Python versions a project supports and how to run its tests. This example uses [`AsyncAgent`](../../docs/async.md) with two read-only tools. See the complete application in [main.py](main.py).

| Tool | Reads |
| --- | --- |
| `read_python_requirement` | `project.requires-python` in [pyproject.toml](../../pyproject.toml) |
| `read_development_checks` | The [Development checks](../../README.md#development-checks) section of the README |

The tools return text. They never execute the test command.

## Check locally

From a [source checkout](../../docs/installation.md#set-up-a-development-checkout), run these commands in a macOS or Linux shell. Keep the same shell for the examples below.

```bash
uv sync --locked
assistant=examples/developer_assistant/main.py
.venv/bin/python -I "$assistant"
```

```text
>=3.13
Model requests: 0
```

The default command calls the Python requirement tool directly. It needs no credentials.

### Check the installed wheel

If you're using the [v0.3.0 wheel and extracted source archive](../../docs/releases/v0.3.0.md#try-the-developer-assistant), run the commands from the directory containing `.venv` and set `assistant=agent_runtime-0.3.0/examples/developer_assistant/main.py` instead. Keep the project files beside the example.

## Stream text offline

```bash
.venv/bin/python -I "$assistant" --stream
```

```text
Run tests with less output.
```

The mock supplies the answer in two chunks. They may appear together in your terminal.

## Run a conversation

Choose one provider. Set its model ID and API key in the environment. Use a model that supports tool calling. **Provider commands make live requests and may incur charges.** Each provider receives the prompts, tool definitions and any tool results included in the conversation.

| Provider | Environment variables | Command |
| --- | --- | --- |
| [OpenAI](../../docs/openai.md) | `OPENAI_MODEL`, `OPENAI_API_KEY` | `.venv/bin/python -I "$assistant" --openai` |
| [Gemini](../../docs/gemini.md) | `GEMINI_MODEL`, `GEMINI_API_KEY` | `.venv/bin/python -I "$assistant" --gemini` |

The first question asks for the minimum Python version. At the follow-up prompt, try `How do I run the tests?`. Press Enter on an empty line to finish.

Each turn prints new calls and their matching results, then the answer. `No tool ran.` means the model replied directly. Each question allows one tool call and has a 30-second deadline. A second tool request stops the turn.

## Get a JSON project report

To use the answer in another program, choose one of the following commands.

```bash
.venv/bin/python -I "$assistant" --openai --report
```

```bash
.venv/bin/python -I "$assistant" --gemini --report
```

Example output for this repository

```json
{"requires_python":">=3.13","test_command":"uv run --locked pytest"}
```

The assistant checks the Python requirement against the configuration file and verifies that the test command is a documented pytest command. It prints JSON to stdout only after validation and HTTP client cleanup succeed. Diagnostics go to stderr. A failed report leaves stdout empty and exits with status 1.

## Stream from a provider

Add `--stream` to either provider command to ask what `pytest -q` does. This uses one text request and sends no project files or tools. A failed stream may leave partial text on screen. Press Ctrl+C to stop it.

## Read usage and estimate cost

Add `--rates INPUT OUTPUT` to a conversation or JSON report. For example, the following uses hypothetical prices of $2 per million input tokens and $8 per million output tokens.

```bash
.venv/bin/python -I "$assistant" --openai --report --rates 2 8
```

The CLI writes counts and the [estimated cost](../../docs/usage.md) to stderr for each turn. Unknown counts display as `unknown`. Streaming provides no usage report. Combining `--stream` with `--rates` or `--report` exits with status 2 before making a request.

## Verification

Run the [CLI tests](../../tests/test_developer_assistant.py) from the repository root. They simulate both providers, interrupt a stream, force timeouts and check that a client cleanup failure cannot produce a successful JSON report.

```bash
uv run --offline --locked pytest -q tests/test_developer_assistant.py
```

For results from the earlier synchronous assistant, see the [v0.2.0 verification notes](../../docs/releases/v0.2.0.md#verification-and-limits).

[SDK overview](../../README.md) · [All guides](../../docs/README.md)
