import asyncio
import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from decimal import Decimal
from functools import partial
from pathlib import Path
from unittest.mock import Mock, call, patch

import httpx
import pytest

from agent_runtime import AsyncAgent, ToolCallLimitError
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall
from agent_runtime.models import MockModel, StreamingMockModel
from agent_runtime.usage import TokenUsage
from examples.developer_assistant import main


@pytest.fixture
def project_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python = ">=3.12,<3.14"\n', encoding="utf-8"
    )
    (tmp_path / "README.md").write_text(
        "# Demo\n\n## Development checks\n\npytest -q\n\n## License\n\nMIT\n",
        encoding="utf-8",
    )


@pytest.mark.usefixtures("project_files")
def test_registered_tools_read_project_files() -> None:
    model = MockModel("OK")
    agent = main.build_agent(model)

    requirement = asyncio.run(agent.execute_tool("read_python_requirement", {}))
    checks = asyncio.run(agent.execute_tool("read_development_checks", {}))
    assert requirement == ">=3.12,<3.14"
    assert checks == "pytest -q"
    assert model.requests == []


class ScriptedModel:
    def __init__(self, reply: str) -> None:
        self.requests: list[tuple[ConversationItem, ...]] = []
        self.replies = iter(
            [
                ToolCall(
                    "py", "read_python_requirement", {}, usage=TokenUsage(4, 1, 5)
                ),
                Message(Role.ASSISTANT, ">=3.12,<3.14", usage=TokenUsage(6, 2, 8)),
                ToolCall("tests", "read_development_checks", {}),
                Message(Role.ASSISTANT, reply),
            ]
        )

    async def generate_async(self, messages: Sequence[ConversationItem]) -> Message:
        raise AssertionError("Expected a request with tools")

    async def generate_with_tools_async(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall:
        assert set(tools) == {"read_python_requirement", "read_development_checks"}
        self.requests.append(tuple(messages))
        return next(self.replies)


@pytest.mark.usefixtures("project_files")
@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ('{"requires_python":">=3.12,<3.14","test_command":"pytest -q"}', None),
        (
            '{"requires_python":">=3.15","test_command":"pytest -q"}',
            "requires_python differs",
        ),
    ],
    ids=["valid", "wrong-version"],
)
def test_run_report(reply: str, error: str | None) -> None:
    model = ScriptedModel(reply)
    agent = main.build_agent(model)

    with patch.object(agent, "execute_tool", wraps=agent.execute_tool) as execute:
        if error is None:
            report = asyncio.run(main.run_report(agent))
            assert report.requires_python == ">=3.12,<3.14"
            assert report.test_command == "pytest -q"
        else:
            with pytest.raises(ValueError, match=error):
                asyncio.run(main.run_report(agent))

    assert len(model.requests) == 4
    assert execute.await_args_list == [
        call("read_python_requirement", {}),
        call("read_development_checks", {}),
    ]


@pytest.mark.usefixtures("project_files")
def test_offline_cli(capsys: pytest.CaptureFixture[str]) -> None:
    main.main([])

    captured = capsys.readouterr()
    assert captured.out == ">=3.12,<3.14\nModel requests: 0\n"
    assert captured.err == ""


def test_report_requires_provider(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main.main(["--report"])

    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.out == ""
    assert "--report requires --openai or --gemini" in captured.err


@pytest.mark.usefixtures("project_files")
@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize(
    ("reply", "success"),
    [
        ('{"requires_python":">=3.12,<3.14","test_command":"pytest -q"}', True),
        ("{", False),
        ('{"requires_python":">=3.12,<3.14"}', False),
        ('{"requires_python":">=3.15","test_command":"pytest -q"}', False),
    ],
    ids=["valid", "malformed", "missing-field", "wrong-version"],
)
def test_report_cli(
    provider: str,
    reply: str,
    success: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = ScriptedModel(reply)
    monkeypatch.setitem(main.PROVIDERS, provider, Mock(return_value=model))
    monkeypatch.setenv(f"{provider.upper()}_MODEL", "test-model")
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "dummy")
    args = [f"--{provider}", "--report", "--rates", "2", "8"]

    if success:
        main.main(args)
        captured = capsys.readouterr()
        assert json.loads(captured.out) == {
            "requires_python": ">=3.12,<3.14",
            "test_command": "pytest -q",
        }
    else:
        with pytest.raises(SystemExit) as exc:
            main.main(args)
        captured = capsys.readouterr()
        assert exc.value.code == 1
        assert captured.out == ""
        assert "Report failed:" in captured.err

    assert "Model: test-model" in captured.err
    assert "HTTP attempts: 0" in captured.err
    assert "Estimated cost: 0.000044\n" in captured.err
    assert "Estimated cost: unknown\n" in captured.err
    assert "Estimated cost:" not in captured.out
    assert "Tokens: input=10 output=3 total=13" in captured.err
    assert "Tokens: input=unknown output=unknown total=unknown" in captured.err
    assert len(model.requests) == 4


@pytest.mark.usefixtures("project_files")
@pytest.mark.parametrize("command", ["uv run --locked pyright", "pytest"])
def test_report_rejects_wrong_command(tmp_path: Path, command: str) -> None:
    (tmp_path / "README.md").write_text(
        "## Development checks\n\nuv run --locked pyright\npytest -q\n",
        encoding="utf-8",
    )
    reply = json.dumps({"requires_python": ">=3.12,<3.14", "test_command": command})
    model = ScriptedModel(reply)

    with pytest.raises(ValueError, match="documented pytest command"):
        asyncio.run(main.run_report(main.build_agent(model)))

    assert len(model.requests) == 4


def test_stream_cli(capsys: pytest.CaptureFixture[str]) -> None:
    main.main(["--stream"])

    captured = capsys.readouterr()
    assert captured.out == "Run tests with less output.\n"
    assert captured.err == ""


def test_stream_prints_first_piece_early(capsys: pytest.CaptureFixture[str]) -> None:
    class Model(StreamingMockModel):
        async def stream_async(
            self, messages: Sequence[ConversationItem]
        ) -> AsyncGenerator[str]:
            yield "Run tests "
            assert capsys.readouterr().out == "Run tests "
            yield "quietly."

    asyncio.run(main.stream_answer(AsyncAgent(Model())))
    assert capsys.readouterr().out == "quietly.\n"


def test_stream_rejects_report(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main.main(["--stream", "--report"])

    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("complete", [True, False])
def test_provider_stream(
    provider: str,
    complete: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(f"{provider.upper()}_MODEL", "test-model")
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "dummy")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        assert "tools" not in body
        if provider == "openai":
            text = 'data: {"type":"response.output_text.delta","delta":"Run tests"}\n\n'
            end = 'data: {"type":"response.completed"}\n\n'
        else:
            text = (
                'data: {"event_type":"step.start","index":0,'
                '"step":{"type":"model_output"}}\n\n'
                'data: {"event_type":"step.delta","index":0,'
                '"delta":{"type":"text","text":"Run tests"}}\n\n'
            )
            end = (
                'data: {"event_type":"interaction.completed",'
                '"interaction":{"status":"completed"}}\n\n'
            )
        return httpx.Response(200, text=text + end if complete else text)

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", client)
    args = [f"--{provider}", "--stream"]
    if complete:
        main.main(args)
    else:
        with pytest.raises(SystemExit) as exc:
            main.main(args)
        assert exc.value.code == 1

    captured = capsys.readouterr()
    assert captured.out == "Run tests\n"
    assert "Model: test-model\nHTTP attempts: 1\n" in captured.err
    assert ("Stream interrupted:" in captured.err) is not complete


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (ValueError("missing completion"), 1, "Stream interrupted: missing completion"),
        (httpx.ReadError("disconnected"), 1, "Stream interrupted: disconnected"),
        (KeyboardInterrupt(), 130, "Stream interrupted by user."),
    ],
)
def test_stream_interruption(
    error: BaseException, code: int, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    class InterruptedModel(StreamingMockModel):
        async def stream_async(
            self, messages: Sequence[ConversationItem]
        ) -> AsyncGenerator[str]:
            self.requests.append(tuple(messages))
            yield "Run tests"
            raise error

    model = InterruptedModel()
    with patch.object(main, "StreamingMockModel", return_value=model):
        with pytest.raises(SystemExit) as exc:
            main.main(["--stream"])

    captured = capsys.readouterr()
    assert exc.value.code == code
    assert captured.out == "Run tests\n"
    assert captured.err == message + "\n"
    assert len(model.requests) == 1


@pytest.mark.usefixtures("project_files")
def test_follow_up_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = ScriptedModel("pytest -q")
    monkeypatch.setitem(main.PROVIDERS, "openai", Mock(return_value=model))
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with patch("builtins.input", side_effect=["How do I run tests?", ""]):
        main.main(["--openai", "--rates", "2", "8"])

    assert len(model.requests) == 4
    assert model.requests[2] == model.requests[1] + (
        Message(Role.ASSISTANT, ">=3.12,<3.14"),
        Message(Role.USER, "How do I run tests?"),
    )
    captured = capsys.readouterr()
    assert "HTTP attempts: 0" in captured.err
    assert "Estimated cost: 0.000044\n" in captured.err
    assert "Estimated cost: unknown\n" in captured.err
    assert "Estimated cost:" not in captured.out
    assert "Tokens: input=10 output=3 total=13" in captured.err
    assert "Tokens: input=unknown output=unknown total=unknown" in captured.err
    output = captured.out
    assert output.count("Call: py ") == 1
    assert output.count("Call: tests ") == 1
    assert "Answer: pytest -q" in output


@pytest.mark.usefixtures("project_files")
def test_ask_limits_tools_per_turn() -> None:
    model = ScriptedModel("unused")
    model.replies = iter(
        [
            ToolCall("py", "read_python_requirement", {}),
            ToolCall("tests", "read_development_checks", {}),
        ]
    )
    agent = main.build_agent(model)
    with patch.object(agent, "execute_tool", wraps=agent.execute_tool) as execute:
        with pytest.raises(ToolCallLimitError):
            asyncio.run(main.ask(agent))
        execute.assert_awaited_once_with("read_python_requirement", {})


@pytest.mark.usefixtures("project_files")
@pytest.mark.parametrize("report,slow_request", [(False, 1), (True, 1), (True, 3)])
def test_run_timeout(
    report: bool,
    slow_request: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class SlowModel(ScriptedModel):
        async def generate_with_tools_async(
            self,
            messages: Sequence[ConversationItem],
            *,
            tools: Mapping[str, dict[str, object]],
        ) -> Message | ToolCall:
            reply = await super().generate_with_tools_async(messages, tools=tools)
            if len(self.requests) == slow_request:
                await asyncio.sleep(1)
                raise AssertionError("Run deadline was not enforced")
            return reply

    model = SlowModel("unused")
    monkeypatch.setitem(main.PROVIDERS, "openai", Mock(return_value=model))
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(main, "RUN_TIMEOUT", 0.1)

    with pytest.raises(SystemExit) as exc:
        main.main(["--openai", "--report"] if report else ["--openai"])

    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert captured.out == ""
    assert "Run timed out after 0.1 seconds." in captured.err
    assert len(model.requests) == slow_request


def test_usage_preserves_zero(capsys: pytest.CaptureFixture[str]) -> None:
    main.print_usage(TokenUsage(0, None, None))

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Tokens: input=0 output=unknown total=unknown\n"


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (TokenUsage(10, 3, 13), "0.000044"),
        (TokenUsage(0, 0, 0), "0"),
        (TokenUsage(10, None, None), "unknown"),
        (TokenUsage(10, 3, 15), "unknown"),
    ],
)
def test_estimated_cost(
    usage: TokenUsage, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    main.print_usage(usage, main.Rates(Decimal("2"), Decimal("8")))

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(f"Estimated cost: {expected}\n")


@pytest.mark.parametrize(
    "args",
    [
        ["--openai", "--rates", "2"],
        ["--openai", "--rates", "-1", "8"],
        ["--openai", "--rates", "2", "NaN"],
        ["--openai", "--rates", "bad", "8"],
        ["--openai", "--stream", "--rates", "2", "8"],
        ["--rates", "2", "8"],
    ],
)
def test_invalid_rates(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(main, "provider_settings") as settings:
        with pytest.raises(SystemExit) as exc:
            main.main(args)
        settings.assert_not_called()

    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


@pytest.mark.usefixtures("project_files")
def test_report_client_close_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = ScriptedModel(
        '{"requires_python":">=3.12,<3.14","test_command":"pytest -q"}'
    )
    monkeypatch.setitem(main.PROVIDERS, "openai", Mock(return_value=model))
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    with patch.object(httpx, "AsyncClient") as client:
        client.return_value.__aexit__.side_effect = httpx.CloseError("close failed")
        with pytest.raises(SystemExit) as exc:
            main.main(["--openai", "--report"])

    captured = capsys.readouterr()
    assert len(model.requests) == 4
    assert exc.value.code == 1
    assert captured.out == ""
    assert "Report failed: close failed" in captured.err
