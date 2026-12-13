from collections.abc import Sequence
from dataclasses import FrozenInstanceError

import pytest

from agent_runtime import Agent, RunResult
from agent_runtime.messages import Message, Role
from agent_runtime.models import MockModel


class StubModel:
    def __init__(self, outcome: Message | Exception) -> None:
        self.outcome = outcome
        self.requests: list[Sequence[Message]] = []

    def generate(self, messages: Sequence[Message]) -> Message:
        self.requests.append(messages)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_runs_keep_separate_conversations_and_preserve_text() -> None:
    reply = Message(role=Role.ASSISTANT, content="  Hello\n")
    model = MockModel(reply.content)
    agent = Agent(model, system_prompt=" Be concise. ")
    system = Message(role=Role.SYSTEM, content=" Be concise. ")
    first_user = Message(role=Role.USER, content=" Hi\n")
    second_user = Message(role=Role.USER, content="Again")

    first = agent.run(first_user.content)
    second = agent.run(second_user.content)

    assert model.requests == [(system, first_user), (system, second_user)]
    assert first == RunResult(
        output=reply.content, messages=(system, first_user, reply)
    )
    assert second == RunResult(
        output=reply.content, messages=(system, second_user, reply)
    )


@pytest.mark.parametrize("system_prompt", [None, ""])
def test_optional_system_prompt_and_tuple_input(system_prompt: str | None) -> None:
    reply = Message(role=Role.ASSISTANT, content="")
    model = StubModel(reply)
    agent = Agent(model, system_prompt=system_prompt)
    user = Message(role=Role.USER, content="")
    system = Message(role=Role.SYSTEM, content="")

    result = agent.run("")

    inputs = (user,) if system_prompt is None else (system, user)
    assert model.requests == [inputs]
    assert result == RunResult(output="", messages=(*inputs, reply))


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.USER])
def test_run_rejects_a_non_assistant_reply(role: Role) -> None:
    agent = Agent(StubModel(Message(role=role, content="Unexpected reply")))

    with pytest.raises(ValueError, match="assistant"):
        agent.run("Hi")


def test_run_propagates_the_original_exception_without_retrying() -> None:
    failure = RuntimeError("Provider failed")
    model = StubModel(failure)

    with pytest.raises(RuntimeError) as raised:
        Agent(model).run("Hi")

    assert raised.value is failure
    assert len(model.requests) == 1


def test_run_result_rejects_field_reassignment() -> None:
    result = Agent(MockModel("Hello")).run("Hi")

    with pytest.raises(FrozenInstanceError):
        result.output = "Edited"  # pyright: ignore[reportAttributeAccessIssue]
