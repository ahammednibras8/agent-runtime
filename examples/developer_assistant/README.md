# Developer assistant

Ask which Python versions this repository supports, then ask how to run its tests. The [application](main.py) uses `AsyncAgent` to answer both questions or produce a JSON report. Its two read-only tools accept no arguments and run locally.

| Tool | Evidence to check |
| --- | --- |
| `read_python_requirement` | `project.requires-python` in [pyproject.toml](../../pyproject.toml) |
| `read_development_checks` | The [Development checks](../../README.md#development-checks) section up to the next level-two heading |

## Check locally

Choose one setup below. Stay in the same directory and shell for the remaining examples. Installation may download Python and dependencies. The offline checks need no API keys.

### Check the installed wheel

Follow [Install the release wheel](../../README.md#install-the-release-wheel) to install the 0.3.0 wheel and extract the matching source archive. From the directory containing `.venv` and `agent_runtime-0.3.0/`, set the path to the example.

```bash
assistant=agent_runtime-0.3.0/examples/developer_assistant/main.py
```

The SDK should load from the environment's `site-packages`. The tools read `pyproject.toml` and `README.md` from the extracted archive. Keep that directory intact.

### Use a development checkout

From the repository root, install the project and its development dependencies.

```bash
uv sync --locked
assistant=examples/developer_assistant/main.py
```

### Read the Python requirement

With either setup, run the assistant without arguments.

```bash
.venv/bin/python -I "$assistant"
```

The application awaits `AsyncAgent.execute_tool()` directly. Compare the first line with `project.requires-python` in the corresponding `pyproject.toml`.

```text
>=3.13
Model requests: 0
```

## Stream text offline

```bash
.venv/bin/python -I "$assistant" --stream
```

```text
Run tests with less output.
```

The question is “What does pytest -q do?” A `StreamingMockModel` yields `"Run tests "` and then `"with less output."`. The CLI flushes each string as it arrives. Both can appear together on a fast terminal. The [early delivery test](../../tests/test_developer_assistant.py) checks stdout before the model yields the second piece.

`AsyncAgent.stream()` skips tools and yields strings. There is no final `RunResult`, token count or cost estimate. Use a conversation or report for questions that require project files. The CLI rejects `--stream` combined with `--report` or `--rates`.

To check the incompatible options offline, capture the exit status and both output streams separately.

```bash
capture=$(mktemp -d)
code=0
.venv/bin/python -I "$assistant" --stream --report >"$capture/out" 2>"$capture/err" || code=$?
printf 'Exit status %s\n' "$code"
wc -c <"$capture/out"
cat "$capture/err"
```

Expect status `2`, zero bytes on stdout and an argument error naming both options on stderr. Argument parsing stops before any model request.

## Run a conversation

Live runs are opt-in and may incur charges. Set the key in your environment using a secret manager or a private shell prompt. Keep credentials out of source files, logs and chat.

| Provider | Required environment variables | Pricing and data use |
| --- | --- | --- |
| OpenAI Responses | `OPENAI_API_KEY`, `OPENAI_MODEL` | [OpenAI pricing](https://developers.openai.com/api/docs/pricing) |
| Gemini Interactions v1 | `GEMINI_API_KEY`, `GEMINI_MODEL` | [Gemini pricing](https://aistudio.google.com/docs/pricing) |

For conversations and reports, the selected provider receives the model name, system instructions, questions, tool names and input schemas. Later requests include the conversation history, tool calls and results, including any Python requirement or README section returned. Both adapters set `store=false`. Review provider data policies before sending private material. Google may use free-tier content to improve its products.

Choose one command per session. The inline model setting applies to that command only. Use a model with function calling enabled for your project.

```bash
OPENAI_MODEL=gpt-5.4-nano .venv/bin/python -I "$assistant" --openai
```

```bash
GEMINI_MODEL=gemini-3.5-flash-lite .venv/bin/python -I "$assistant" --gemini
```

1. The application starts with “What is the minimum supported Python version? Use the project configuration.”
2. At the follow-up prompt, enter `How do I run its tests?`
3. Press Enter on an empty line to finish and see the HTTP attempt count. Start a new process to try the other provider with fresh history.

For each answer, match the `Call` and `Result` IDs and compare the result with the source above. `No tool ran.` means the model answered directly on that turn. The application passes the full transcript to the next turn and displays only new activity. A provider can request the same tool again, but passing history alone never runs it.

Each question allows one tool execution and up to two HTTP attempts. A second tool request on the same question raises `ToolCallLimitError` before execution. On failure, the attempt count still prints. The failed turn has no completed transcript to display, so a missing call line alone cannot establish whether a file was read.

## Stream from a provider

After [setting the API key](#run-a-conversation), choose one command. Each sends the same short pytest question as the offline stream in one potentially billable request. No project files or tool definitions are sent.

```bash
OPENAI_MODEL=gpt-5.4-nano .venv/bin/python -I "$assistant" --openai --stream
```

```bash
GEMINI_MODEL=gemini-3.5-flash-lite .venv/bin/python -I "$assistant" --gemini --stream
```

Expect an explanation of quiet mode on stdout and the model name and `HTTP attempts: 1` on stderr. Wording varies. The CLI uses `aclosing` to close the stream on early exit. If the connection drops or the completion event is missing, the CLI leaves any partial text on stdout, reports `Stream interrupted:` with the reason on stderr and exits with status 1. It never replays the answer. Ctrl+C exits with status 130.

## Get a JSON project report

Choose one command after setting the corresponding API key as described [above](#run-a-conversation). Each command makes up to four live requests and may incur charges. The provider receives the Python requirement and the README's Development checks section when the tools return them.

```bash
OPENAI_MODEL=gpt-5.4-nano .venv/bin/python -I "$assistant" --openai --report
```

```bash
GEMINI_MODEL=gemini-3.5-flash-lite .venv/bin/python -I "$assistant" --gemini --report
```

With the 0.3.0 project files, a successful run writes one JSON object to stdout and exits with status 0.

```json
{"requires_python":">=3.13","test_command":"uv run --locked pytest"}
```

The model name, token counts, optional cost estimates and HTTP attempt count go to stderr. A program consuming the report should check the exit status before parsing stdout. Invalid JSON, a schema error, missing tool evidence or a conflicting answer leaves stdout empty and exits with status 1. The CLI explains the failure on stderr without retrying. Using `--report` without a provider exits with status 2 before any model request.

The CLI waits for the HTTP client to finish closing before printing JSON. If closing raises an HTTPX error, the CLI exits with status 1 and leaves stdout empty, even if the report passed validation. A new invocation starts over. It cannot resume an interrupted run.

The first turn asks for the full Python version specifier. The second turn receives the first turn's transcript, asks for the pytest command and requests both fields as JSON. Each turn allows one tool call. Formatting the report takes no additional model request.

1. **Check the shape.** The application calls `second.parse_output(ProjectReport)` locally after the reply arrives. Both fields must be strings and extra fields are rejected. The provider receives a prompt asking for JSON. It does not enforce the `ProjectReport` schema.
2. **Check the evidence.** A string like `">=3.15"` passes the shape check but contradicts the project's `">=3.13"`. The application matches each tool call to its result by ID in the corresponding turn. It requires the exact Python specifier and a complete line from Development checks starting with a supported pytest invocation (`pytest`, `python -m pytest`, `uv run pytest` or `uv run --locked pytest`). It never executes the returned command.

## Read usage and estimate cost

Each completed `AsyncAgent.run()` reports its own token counts on stderr. A tool turn includes both the request that selected the tool and the request that used its result. A two-turn report prints two usage lines.

Add `--rates INPUT OUTPUT` to a conversation or report to call `TokenUsage.estimate_cost()`. Supply two finite, non-negative prices per million tokens in the same currency. The numbers below are examples. Check your provider's pricing before using an estimate. Omitting `--rates` skips cost estimation.

This optional live report can make up to four billable requests. The shell captures stdout and sends it to a JSON parser only if the report succeeds. Diagnostics stay on the terminal.

```bash
report=$(OPENAI_MODEL=gpt-5.4-nano .venv/bin/python -I "$assistant" --openai --report --rates 2 8) &&
  printf '%s\n' "$report" | .venv/bin/python -I -m json.tool
```

The [offline tests](../../tests/test_developer_assistant.py) use the same example rates. Their scripted first turn reports 10 input tokens and 3 output tokens. The second turn omits usage. The CLI writes these lines to stderr.

```text
Tokens: input=10 output=3 total=13
Estimated cost: 0.000044
Tokens: input=unknown output=unknown total=unknown
Estimated cost: unknown
```

The first estimate is `(10 × 2 + 3 × 8) / 1,000,000`. A reported zero stays zero. A missing input or output count, or a reported total that disagrees with their sum, makes the estimate `unknown`.

## Deadlines and offline tests

Each conversation question and each report turn gets a 30-second deadline. The first model request, the tool and the next request share that time. If the deadline expires, the CLI writes `Run timed out after 30 seconds.` to stderr and exits with status 1. Even if the first report turn succeeded, a timeout on the second leaves stdout empty. The text stream uses the HTTP client's timeout separately.

From a [development checkout](#use-a-development-checkout), run all example tests or focus on the failure paths without credentials.

```bash
uv run --offline --locked pytest -q tests/test_developer_assistant.py
uv run --offline --locked pytest -q tests/test_developer_assistant.py -k 'stream_interruption or run_timeout or report_cli or report_client_close_failure'
```

The timeout tests shorten the deadline to 0.1 seconds and delay a scripted reply. The interruption tests check that the first piece appears exactly once. The report tests exercise both provider selections with four scripted model requests and zero HTTP attempts. One test injects an HTTPX close error after a valid report and checks that stdout stays empty.

## Verification

The following live observations cover the earlier synchronous assistant. See [Deadlines and offline tests](#deadlines-and-offline-tests) for the async example’s scripted checks.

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
