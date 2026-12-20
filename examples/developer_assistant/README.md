# Developer assistant

Ask which Python versions this repository supports, then ask how to run its tests. The [application](main.py) uses the public Agent Runtime SDK. Its two read-only tools accept no arguments and run locally.

| Tool | Evidence to check |
| --- | --- |
| `read_python_requirement` | `project.requires-python` in [pyproject.toml](../../pyproject.toml) |
| `read_development_checks` | The [Development checks](../../README.md#development-checks) section up to the next level-two heading |

## Check locally

Run these commands from the repository root. The initial sync may download dependencies. The checks need no API credentials.

```bash
uv sync --locked
uv run --offline --locked python examples/developer_assistant/main.py
uv run --offline --locked pytest -q tests/test_developer_assistant.py
```

With no provider flag, the application calls the Python tool directly through `Agent.execute_tool()`. It prints the current requirement and `Model requests: 0`. The [test](../../tests/test_developer_assistant.py) supplies temporary project files with different contents and checks both registered tools.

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

## Verification

| Run | Observed behavior |
| --- | --- |
| OpenAI, `gpt-5.4-nano-2026-03-17`, before the system prompt | Two HTTP 200 responses. The Python tool ran once, then the SDK blocked a second tool request. The first question received no final answer. |
| OpenAI, same model, with the system prompt | Four HTTP 200 responses. The Python tool returned `>=3.13` and the README tool returned the section containing `uv run --locked pytest`. Both answers matched the files. Each file opened once, and request three included the first exchange. |
| Gemini, `gemini-3.5-flash-lite`, with the system prompt | Four HTTP 200 responses. Gemini answered Python 3.13 or newer, then recommended `uv sync --locked` and `uv run --locked pytest`. Both answers matched the files. Each file opened once, and request three included the first exchange. |

In each successful conversation, the model requested `read_python_requirement` on the first question and `read_development_checks` on the second. Each call had empty arguments and a matching result ID. We checked the HTTP inputs against the files and counted file opens separately from the displayed transcript. This distinguished replaying the previous result from running the tool again.

These observations describe individual runs. Model choices and answers can vary. Routine tests make no live provider requests.

## Check the installed wheel

From the repository root, use a fresh environment to check where the SDK loads from. The example and its source files stay in the checkout.

```bash
work=$(mktemp -d)
uv build --wheel --out-dir "$work"
uv venv --python 3.15 "$work/venv"
uv pip install --python "$work/venv/bin/python" "$work"/agent_runtime-*.whl
"$work/venv/bin/python" -I -c 'import agent_runtime; print(agent_runtime.__file__)'
"$work/venv/bin/python" -I examples/developer_assistant/main.py
```

The import path should point into the temporary environment's `site-packages/agent_runtime`. The offline output should match the checkout's Python requirement with zero model requests. We verified this with the `0.1.0.dev0` wheel on Python 3.15.2.
