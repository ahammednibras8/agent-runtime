from collections.abc import Sequence
from dataclasses import FrozenInstanceError

import pytest

from agent_runtime import Agent, RunResult
from agent_runtime.messages import ConversationItem, Message, Role
from agent_runtime.models import MockModel


class StubModel:
    def __init__(self, outcome: Message | Exception) -> None:
        self.outcome = outcome
        self.requests: list[Sequence[ConversationItem]] = []

    def generate(self, messages: Sequence[ConversationItem]) -> Message:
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


def test_continuations_can_branch_and_switch_conversations() -> None:
    model = MockModel("OK")
    agent = Agent(model, system_prompt="Be concise.")
    first = agent.run("  Plan A\n")
    other = agent.run("Plan B")
    history = list(first.messages)

    left = agent.run("Costs?", message_history=history)
    separate = agent.run("Risks?", message_history=other.messages)
    right = agent.run("Timeline?", message_history=first.messages)

    system = Message(role=Role.SYSTEM, content="Be concise.")
    reply = Message(role=Role.ASSISTANT, content="OK")
    plan_a = (system, Message(role=Role.USER, content="  Plan A\n"), reply)
    plan_b = (system, Message(role=Role.USER, content="Plan B"), reply)
    assert history == list(plan_a)
    assert first.messages == plan_a
    assert other.messages == plan_b
    assert model.requests[2:] == [
        (*plan_a, Message(role=Role.USER, content="Costs?")),
        (*plan_b, Message(role=Role.USER, content="Risks?")),
        (*plan_a, Message(role=Role.USER, content="Timeline?")),
    ]
    results = (left, separate, right)
    for request, result in zip(model.requests[2:], results, strict=True):
        assert result == RunResult(output="OK", messages=(*request, reply))


def test_run_uses_the_same_snapshot_for_request_and_result() -> None:
    previous = Message(role=Role.USER, content="Hello")
    reply = Message(role=Role.ASSISTANT, content="  Hi\n")
    history = [previous, reply]
    follow_up = Message(role=Role.USER, content="Continue")

    class ClearingModel:
        def generate(self, messages: Sequence[ConversationItem]) -> Message:
            # Simulate the caller editing its own list while the model runs.
            history.clear()
            assert messages == (previous, reply, follow_up)
            return Message(role=Role.ASSISTANT, content="Done")

    result = Agent(ClearingModel()).run(follow_up.content, message_history=history)

    assert result.messages == (
        previous,
        reply,
        follow_up,
        Message(role=Role.ASSISTANT, content="Done"),
    )


@pytest.mark.parametrize("system_prompt", [None, ""])
def test_optional_system_prompt_and_tuple_input(system_prompt: str | None) -> None:
    reply = Message(role=Role.ASSISTANT, content="")
    model = StubModel(reply)
    agent = Agent(model, system_prompt=system_prompt)
    user = Message(role=Role.USER, content="")
    system = Message(role=Role.SYSTEM, content="")

    result = agent.run("")
    empty = agent.run("", message_history=[])

    inputs = (user,) if system_prompt is None else (system, user)
    assert model.requests == [inputs, inputs]
    assert empty == result == RunResult(output="", messages=(*inputs, reply))


@pytest.mark.parametrize(
    ("configured", "in_history", "expected"),
    [(None, " Keep spaces ", " Keep spaces "), ("", None, ""), ("", "", "")],
)
def test_history_resolves_one_leading_system_message(
    configured: str | None, in_history: str | None, expected: str
) -> None:
    model = MockModel("OK")
    history = [Message(role=Role.USER, content="Hi")]
    if in_history is not None:
        history.insert(0, Message(role=Role.SYSTEM, content=in_history))

    Agent(model, system_prompt=configured).run("More", message_history=history)

    assert model.requests == [
        (
            Message(role=Role.SYSTEM, content=expected),
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.USER, content="More"),
        )
    ]


@pytest.mark.parametrize(
    "history",
    [
        [Message(role=Role.SYSTEM, content=" ")],
        [Message(role=Role.USER, content="Hi"), Message(role=Role.SYSTEM, content="")],
        [Message(role=Role.SYSTEM, content=""), Message(role=Role.SYSTEM, content="")],
    ],
    ids=["whitespace-conflict", "late", "repeated"],
)
def test_invalid_system_messages_fail_before_generation(history: list[Message]) -> None:
    model = MockModel("OK")
    original = tuple(history)

    with pytest.raises(ValueError, match="system"):
        Agent(model, system_prompt="").run("Hi", message_history=history)

    assert model.requests == []
    assert tuple(history) == original


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.USER])
def test_run_rejects_a_non_assistant_reply(role: Role) -> None:
    agent = Agent(StubModel(Message(role=role, content="Unexpected reply")))
    first = Agent(MockModel("Hello")).run("Hi")
    history = list(first.messages)

    with pytest.raises(ValueError, match="assistant"):
        agent.run("Continue", message_history=history)

    assert tuple(history) == first.messages


def test_run_propagates_the_original_exception_without_retrying() -> None:
    failure = RuntimeError("Provider failed")
    model = StubModel(failure)
    first = Agent(MockModel("Hello")).run("Hi")
    history = list(first.messages)

    with pytest.raises(RuntimeError) as raised:
        Agent(model).run("Continue", message_history=history)

    assert raised.value is failure
    assert len(model.requests) == 1
    assert tuple(history) == first.messages


def test_run_result_rejects_field_reassignment() -> None:
    result = Agent(MockModel("Hello")).run("Hi")

    with pytest.raises(FrozenInstanceError):
        result.output = "Edited"  # pyright: ignore[reportAttributeAccessIssue]
