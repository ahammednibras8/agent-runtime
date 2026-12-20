# Developer assistant

Ask which Python versions this repository supports, then ask how to run its tests. The [application](main.py) uses the public Agent Runtime SDK. Its two read-only tools accept no arguments and run locally.

| Tool | Evidence to check |
| --- | --- |
| `read_python_requirement` | `project.requires-python` in [pyproject.toml](../../pyproject.toml) |
| `read_development_checks` | The [Development checks](../../README.md#development-checks) section up to the next level-two heading |

## Check locally

For a GitHub release, follow [Install the release wheel](../../README.md#install-the-release-wheel) to run the offline check with the matching source distribution.

For a development checkout, run these commands from the repository root. The initial sync may download dependencies. The checks need no API credentials.

```bash
uv sync --locked
uv run --offline --locked python examples/developer_assistant/main.py
uv run --offline --locked pytest -q tests/test_developer_assistant.py
```

With no arguments, the application calls the Python tool directly through `Agent.execute_tool()`. It prints the current requirement and `Model requests: 0`. The [tests](../../tests/test_developer_assistant.py) use temporary project files and a scripted model to exercise the report without credentials. A complete report takes four scripted model requests and zero HTTP attempts.

## Run a conversation

Live runs are opt-in and may incur charges. Set the key in your environment using a secret manager or a private shell prompt. Keep credentials out of source files, logs and chat.

| Provider | Required environment variables | Pricing and data use |
| --- | --- | --- |
| OpenAI Responses | `OPENAI_API_KEY`, `OPENAI_MODEL` | [OpenAI pricing](https://developers.openai.com/api/docs/pricing) |
| Gemini Interactions v1 | `GEMINI_API_KEY`, `GEMINI_MODEL` | [Gemini pricing](https://aistudio.google.com/docs/pricing) |

The selected provider receives the model name, system instructions, questions, tool names and input schemas. Later requests include the conversation history, tool calls and results, including any Python requirement or README section returned. Both adapters set `store=false`. Review provider data policies before sending private material. Google may use free-tier content to improve its products.

Choose one command per session. The inline model setting applies to that command only. Use a model with function calling enabled for your project.

```bash
OPENAI_MODEL=gpt-5.4-nano uv run --locked python examples/developer_assistant/main.py --openai
```

```bash
GEMINI_MODEL=gemini-3.5-flash-lite uv run --locked python examples/developer_assistant/main.py --gemini
```

1. The application starts with “What is the minimum supported Python version? Use the project configuration.”
2. At the follow-up prompt, enter `How do I run its tests?`
3. Press Enter on an empty line to finish and see the HTTP attempt count. Start a new process to try the other provider with fresh history.

For each answer, match the `Call` and `Result` IDs and compare the result with the source above. `No tool ran.` means the model answered directly on that turn. The application passes the full transcript to the next turn and displays only new activity. A provider can request the same tool again, but passing history alone never runs it.

Each question allows one tool execution and up to two HTTP attempts. A second tool request on the same question raises `RuntimeError` before execution. On failure, the attempt count still prints. The failed turn has no completed transcript to display, so a missing call line alone cannot establish whether a file was read.

## Get a JSON project report

Choose one command after setting the corresponding API key as described [above](#run-a-conversation). Each command makes up to four live requests and may incur charges. The provider receives the Python requirement and the README's Development checks section when the tools return them.

```bash
OPENAI_MODEL=gpt-5.4-nano uv run --locked python examples/developer_assistant/main.py --openai --report
```

```bash
GEMINI_MODEL=gemini-3.5-flash-lite uv run --locked python examples/developer_assistant/main.py --gemini --report
```

For this checkout, a successful run writes one JSON object to stdout and exits with status 0.

```json
{"requires_python":">=3.13","test_command":"uv run --locked pytest"}
```

The model name and HTTP attempt count go to stderr. A program consuming the report should check the exit status before parsing stdout. Invalid JSON, a schema error, missing tool evidence or a conflicting answer leaves stdout empty and exits with status 1. The CLI explains the failure on stderr without retrying. Using `--report` without a provider exits with status 2 before any model request.

The first turn asks for the full Python version specifier. The second turn receives the first turn's transcript, asks for the pytest command and requests both fields as JSON. Each turn allows one tool call. Formatting the report takes no additional model request.

1. **Check the shape.** The application calls `second.parse_output(ProjectReport)` locally after the reply arrives. Both fields must be strings and extra fields are rejected. The provider receives a prompt asking for JSON. It does not enforce the `ProjectReport` schema.
2. **Check the evidence.** A string like `">=3.15"` passes the shape check but contradicts this checkout's `">=3.13"`. The application matches each tool call to its result by ID in the corresponding turn. It requires the exact Python specifier and a complete line from Development checks starting with a supported pytest invocation (`pytest`, `python -m pytest`, `uv run pytest` or `uv run --locked pytest`). It never executes the returned command.

## Verification

| Run | Observed behavior |
| --- | --- |
| OpenAI, `gpt-5.4-nano-2026-03-17`, before the system prompt | Two HTTP 200 responses. The Python tool ran once, then the SDK blocked a second tool request. The first question received no final answer. |
| OpenAI, same model, with the system prompt | Four HTTP 200 responses. The Python tool returned `>=3.13` and the README tool returned the section containing `uv run --locked pytest`. Both answers matched the files. Each file opened once, and request three included the first exchange. |
| Gemini, `gemini-3.5-flash-lite`, with the system prompt | Four HTTP 200 responses. Gemini answered Python 3.13 or newer, then recommended `uv sync --locked` and `uv run --locked pytest`. Both answers matched the files. Each file opened once, and request three included the first exchange. |

In each successful conversation, the model requested `read_python_requirement` on the first question and `read_development_checks` on the second. Each call had empty arguments and a matching result ID. We checked the HTTP inputs against the files and counted file opens separately from the displayed transcript. This distinguished replaying the previous result from running the tool again.

### Live reports with the 0.2.0 wheel

On Python 3.15.2, we installed the locally built wheel and ran the saved CLI from the matching source distribution at commit `4cdb463`. Both reports exited with status 0 and printed only the [expected JSON](#get-a-json-project-report) to stdout. We checked both fields against the checkout.

| Provider | Requested model | HTTP responses | Tool executions | File reads |
| --- | --- | --- | --- | --- |
| OpenAI | `gpt-5.4-nano` | 4 × 200 | 2 | 1 per file |
| Gemini | `gemini-3.5-flash-lite` | 4 × 200 | 2 | 1 per file |

We counted HTTP attempts, tool invocations and file opens separately. In each run, the first response triggered a read of `pyproject.toml`. Request three carried that result forward without opening the file again. The third response triggered a read of `README.md`, and request four included both tool results. The assistant returned the test command without running it.

These observations describe individual runs. Model choices and answers can vary. Routine tests make no live provider requests.

## Check the installed wheel

To test a local build before publication, run these commands from the repository root. The example reads files from the checkout. The temporary environment supplies the SDK. Python's `-I` flag ignores `PYTHONPATH` and keeps the script directory off the import path.

```bash
work=$(mktemp -d)
uv build --wheel --out-dir "$work"
uv venv --python 3.15 "$work/venv"
uv pip install --python "$work/venv/bin/python" "$work"/agent_runtime-*.whl
"$work/venv/bin/python" -I - <<'PY'
from importlib.metadata import version
import agent_runtime

print(version("agent-runtime"))
print(agent_runtime.__file__)
PY
"$work/venv/bin/python" -I examples/developer_assistant/main.py
```

Expect `0.2.0` and a path inside the temporary environment's `site-packages/agent_runtime`. The offline output should match the checkout's Python requirement with zero model requests.

To run a live report against this same wheel, follow the [provider setup](#run-a-conversation) and replace `uv run --locked python` in the [report command](#get-a-json-project-report) with `"$work/venv/bin/python" -I` in the same shell. Each report can make up to four billable requests.
