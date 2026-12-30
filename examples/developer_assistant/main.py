import argparse
import asyncio
import os
import sys
import tomllib
from contextlib import aclosing
from itertools import pairwise
from pathlib import Path

import httpx
from pydantic import BaseModel

from agent_runtime import Agent, AsyncAgent
from agent_runtime.messages import ConversationItem, ToolCall, ToolResult
from agent_runtime.models import MockModel, Model, StreamingMockModel
from agent_runtime.providers.gemini import AsyncGeminiModel, GeminiModel
from agent_runtime.providers.openai import AsyncOpenAIModel, OpenAIModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProjectReport(BaseModel, extra="forbid"):
    requires_python: str
    test_command: str


def read_python_requirement() -> str:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)
    return config["project"]["requires-python"]


def read_development_checks() -> str:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    _, heading, rest = readme.partition("## Development checks\n")
    if not heading:
        raise ValueError("README is missing the Development checks section")
    return rest.partition("\n## ")[0].strip()


def build_agent(model: Model) -> Agent:
    agent = Agent(
        model,
        system_prompt=(
            "Use read_python_requirement for Python version questions and "
            "read_development_checks for test instructions. "
            "You may call at most one tool per question. "
            "After a tool returns, answer from its result. "
            "If the result is insufficient, say what is missing."
        ),
    )
    agent.tool(read_python_requirement)
    agent.tool(read_development_checks)
    return agent


def tool_text(messages: tuple[ConversationItem, ...], name: str) -> str:
    for call, result in pairwise(messages):
        if (
            isinstance(call, ToolCall)
            and call.name == name
            and isinstance(result, ToolResult)
            and result.call_id == call.call_id
            and isinstance(result.result, str)
        ):
            return result.result
    raise ValueError(f"Missing text result from {name}")


def run_report(agent: Agent) -> ProjectReport:
    first = agent.run(
        "Use read_python_requirement and return the exact requires-python "
        "specifier, including all operators and version bounds.",
        max_tool_calls=1,
    )
    requirement = tool_text(first.messages, "read_python_requirement")

    second = agent.run(
        "Use read_development_checks to find the documented pytest command. "
        "Return only one JSON object with two string fields: requires_python "
        "from the previous tool result and test_command from this one. "
        "Copy both values exactly. Do not use Markdown.",
        message_history=first.messages,
        max_tool_calls=1,
    )
    report = second.parse_output(ProjectReport)
    new_messages = second.messages[len(first.messages) :]
    checks = tool_text(new_messages, "read_development_checks")

    if report.requires_python != requirement:
        raise ValueError("requires_python differs from the project requirement")

    command = report.test_command
    runners = ("pytest", "python -m pytest", "uv run pytest", "uv run --locked pytest")
    if command not in checks.splitlines() or not any(
        command == runner or command.startswith(runner + " ") for runner in runners
    ):
        raise ValueError("test_command must be a documented pytest command")

    return report


async def stream_answer(agent: AsyncAgent) -> None:
    started = False
    try:
        async with aclosing(agent.stream("What does pytest -q do?")) as stream:
            async for piece in stream:
                print(piece, end="", flush=True)
                started = True
    finally:
        if started:
            print(flush=True)


def ask(agent: Agent) -> None:
    prompt = (
        "What is the minimum supported Python version? Use the project configuration."
    )
    history = ()

    while prompt:
        result = agent.run(prompt, message_history=history, max_tool_calls=1)
        used_tool = False
        for item in result.messages[len(history) :]:
            if isinstance(item, ToolCall):
                print("Call:", item.call_id, item.name, item.arguments)
            elif isinstance(item, ToolResult):
                print("Result:", item.call_id, item.result)
                used_tool = True

        if not used_tool:
            print("No tool ran.")
        print("Answer:", result.output)
        history = result.messages

        try:
            prompt = input("Follow-up (Enter to finish): ").strip()
        except EOFError:
            break


PROVIDERS = {"openai": OpenAIModel, "gemini": GeminiModel}
ASYNC_PROVIDERS = {"openai": AsyncOpenAIModel, "gemini": AsyncGeminiModel}


def provider_settings(
    parser: argparse.ArgumentParser, provider: str
) -> tuple[str, str]:
    prefix = provider.upper()
    model_name = os.getenv(f"{prefix}_MODEL")
    api_key = os.getenv(f"{prefix}_API_KEY")
    if not model_name or not api_key:
        parser.error(f"--{provider} requires {prefix}_MODEL and {prefix}_API_KEY")
    return model_name, api_key


async def stream_live(provider: str, model_name: str, api_key: str) -> None:
    attempts = 0

    async def count_request(_request: httpx.Request) -> None:
        nonlocal attempts
        attempts += 1

    print("Model:", model_name, file=sys.stderr)
    async with httpx.AsyncClient(
        timeout=30.0, event_hooks={"request": [count_request]}
    ) as client:
        model = ASYNC_PROVIDERS[provider](model_name, api_key=api_key, client=client)
        try:
            await stream_answer(AsyncAgent(model))
        finally:
            print("HTTP attempts:", attempts, file=sys.stderr)


def run_live(
    provider: str, model_name: str, api_key: str, *, report: bool = False
) -> None:
    attempts = 0

    def count_request(_request: httpx.Request) -> None:
        nonlocal attempts
        attempts += 1

    diagnostics = sys.stderr if report else sys.stdout
    print("Model:", model_name, file=diagnostics)
    model_class = PROVIDERS[provider]
    with httpx.Client(timeout=30.0, event_hooks={"request": [count_request]}) as client:
        model = model_class(model_name=model_name, api_key=api_key, client=client)
        agent = build_agent(model)
        try:
            if report:
                print(run_report(agent).model_dump_json())
            else:
                ask(agent)
        finally:
            print("HTTP attempts:", attempts, file=diagnostics)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="Print a JSON report")
    mode.add_argument("--stream", action="store_true", help="Stream a text answer")
    group = parser.add_mutually_exclusive_group()
    for name in PROVIDERS:
        group.add_argument(
            f"--{name}", dest="provider", action="store_const", const=name
        )
    args = parser.parse_args(argv)

    if args.stream:
        try:
            if args.provider:
                model_name, api_key = provider_settings(parser, args.provider)
                asyncio.run(stream_live(args.provider, model_name, api_key))
            else:
                model = StreamingMockModel("Run tests ", "with less output.")
                asyncio.run(stream_answer(AsyncAgent(model)))
        except KeyboardInterrupt:
            parser.exit(130, "Stream interrupted by user.\n")
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            parser.exit(1, f"Stream interrupted: {exc}\n")
        return

    if not args.provider:
        if args.report:
            parser.error("--report requires --openai or --gemini")
        mock = MockModel("OK")
        agent = build_agent(mock)
        print(agent.execute_tool("read_python_requirement", {}))
        print("Model requests:", len(mock.requests))
        return

    model_name, api_key = provider_settings(parser, args.provider)

    try:
        run_live(args.provider, model_name, api_key, report=args.report)
    except (ValueError, RuntimeError, httpx.HTTPError) as exc:
        if not args.report:
            raise
        parser.exit(1, f"Report failed: {exc}\n")


if __name__ == "__main__":
    main()
