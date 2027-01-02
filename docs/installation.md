# Install Agent Runtime

Use Python 3.13 or later. For an application, install the [v0.3.0 wheel](#install-the-release-wheel). For development and the SQLite recovery example, use a [source checkout](#set-up-a-development-checkout).

## Install the release wheel

Run this in your project's virtual environment.

```bash
python -m pip install https://github.com/ahammednibras8/agent-runtime/releases/download/v0.3.0/agent_runtime-0.3.0-py3-none-any.whl
```

With [uv](https://docs.astral.sh/uv/getting-started/installation/), create a fresh environment and install the same wheel.

```bash
uv venv --python 3.13
uv pip install https://github.com/ahammednibras8/agent-runtime/releases/download/v0.3.0/agent_runtime-0.3.0-py3-none-any.whl
```

### Check the installation

Save this as `check_sdk.py` and run it with the environment's Python interpreter. With uv on macOS or Linux, use `.venv/bin/python check_sdk.py`.

```python
from importlib.metadata import version

from agent_runtime import Agent
from agent_runtime.models import MockModel

print(version("agent-runtime"))
print(Agent(MockModel("Ready")).run("Status?").output)
```

```text
0.3.0
Ready
```

The mock runs entirely on your machine. Try [registering a tool](tools.md) next, or connect [OpenAI](openai.md) or [Gemini](gemini.md).

## Set up a development checkout

Clone the repository and install the locked dependencies. Run the rest of the commands from its root.

```bash
git clone https://github.com/ahammednibras8/agent-runtime.git
cd agent-runtime
uv sync --locked
uv run --offline --locked python examples/developer_assistant/main.py
```

The [developer assistant](../examples/developer_assistant/README.md) reads the project's Python requirement and prints the number of model requests it made.

```text
>=3.13
Model requests: 0
```

The checkout pins Python 3.15 for development. uv can download that interpreter and creates a local environment with an editable installation. The SDK itself supports Python 3.13 and newer.

## Troubleshooting

- **Imports resolve to the wrong version.** Run `python -c "import agent_runtime; print(agent_runtime.__file__)"` with your chosen interpreter. A checkout should point into `src/agent_runtime`, a wheel into `site-packages`.
- **The examples directory is missing.** The wheel contains the library. Download the [matching source archive](https://github.com/ahammednibras8/agent-runtime/releases/download/v0.3.0/agent_runtime-0.3.0.tar.gz) for the examples and their project files. See the [release walkthrough](releases/v0.3.0.md#try-the-developer-assistant).
- **`Agent.resume` is missing.** The published v0.3.0 release predates checkpoints. Use a source revision that includes [SQLite recovery](recovery.md).

## Build distributions

For maintainers, this builds the committed source from `HEAD` in a temporary directory. Building the wheel from the source archive catches files left out of the archive.

```bash
(
set -e
work=$(mktemp -d)
mkdir "$work/source"
git archive --format=tar --output="$work/source.tar" HEAD
tar -xf "$work/source.tar" -C "$work/source"
uv build --sdist "$work/source" --out-dir "$work/dist"
uv build --wheel "$work"/dist/*.tar.gz --out-dir "$work/dist"
ls -l "$work/dist"
)
```

Check the source archive for the example files, `README.md` and `pyproject.toml`. Check that the wheel contains `agent_runtime` and its type information.

[All guides](README.md) · [Development checks](../README.md#development-checks)
