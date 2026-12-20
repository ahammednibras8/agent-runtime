import argparse
import os
import tomllib
from pathlib import Path

import httpx

from agent_runtime import Agent
from agent_runtime.messages import ToolCall, ToolResult
from agent_runtime.models import MockModel, Model
from agent_runtime.providers.gemini import GeminiModel
from agent_runtime.providers.openai import OpenAIModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def run_live(provider: str, model_name: str, api_key: str) -> None:
    attempts = 0

    def count_request(_request: httpx.Request) -> None:
        nonlocal attempts
        attempts += 1

    print("Model:", model_name)
    model_class = PROVIDERS[provider]
    with httpx.Client(timeout=30.0, event_hooks={"request": [count_request]}) as client:
        model = model_class(model_name=model_name, api_key=api_key, client=client)
        try:
            ask(build_agent(model))
        finally:
            print("HTTP attempts:", attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    for name in PROVIDERS:
        group.add_argument(
            f"--{name}", dest="provider", action="store_const", const=name
        )
    args = parser.parse_args()

    if args.provider:
        prefix = args.provider.upper()
        model_name = os.getenv(f"{prefix}_MODEL")
        api_key = os.getenv(f"{prefix}_API_KEY")
        if not model_name or not api_key:
            parser.error(
                f"--{args.provider} requires {prefix}_MODEL and {prefix}_API_KEY"
            )

        run_live(args.provider, model_name, api_key)
    else:
        mock = MockModel("OK")
        agent = build_agent(mock)
        print(agent.execute_tool("read_python_requirement", {}))
        print("Model requests:", len(mock.requests))
