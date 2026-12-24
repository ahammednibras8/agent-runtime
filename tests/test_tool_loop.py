from collections.abc import Mapping, Sequence

import pytest

from agent_runtime import Agent, ToolCallLimitError
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.models import MockModel


class DoublingModel:
    def __init__(self) -> None:
        self.requests: list[tuple[ConversationItem, ...]] = []

    def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
        self.requests.append(tuple(messages))

        if len(self.requests) == 1:
            return ToolCall(
                call_id="call_1",
                name="multiply",
                arguments={"value": 4},
            )

        last = messages[-1]

        assert isinstance(last, ToolResult)
        assert last.call_id == "call_1"
        assert last.result == 8

        return Message(
            role=Role.ASSISTANT,
            content=f"The answer is {last.result}.",
        )


def test_run_executes_tool_and_returns_answer() -> None:
    model = DoublingModel()
    agent = Agent(model)
    calls: list[tuple[int, int]] = []

    @agent.tool
    def multiply(value: int, *, factor: int = 2) -> int:
        calls.append((value, factor))
        return value * factor

    result = agent.run("Double four", max_tool_calls=1)

    user = Message(Role.USER, "Double four")
    call = ToolCall("call_1", "multiply", {"value": 4})
    tool_result = ToolResult("call_1", 8)
    reply = Message(Role.ASSISTANT, "The answer is 8.")

    assert calls == [(4, 2)]
    assert model.requests == [(user,), (user, call, tool_result)]
    assert result.output == reply.content
    assert result.messages == (user, call, tool_result, reply)


@pytest.mark.parametrize("limit", [0, 2])
def test_tool_limit_blocks_extra_calls(limit: int) -> None:
    class RepeatingModel:
        def __init__(self) -> None:
            self.requests = 0

        def generate(self, messages: Sequence[ConversationItem]) -> ToolCall:
            self.requests += 1
            assert self.requests <= limit + 1
            return ToolCall(f"call_{self.requests}", "increment", {})

    model = RepeatingModel()
    agent = Agent(model)
    count = 0

    @agent.tool
    def increment() -> int:
        nonlocal count
        count += 1
        return count

    with pytest.raises(RuntimeError) as raised:
        agent.run("Keep counting", max_tool_calls=limit)

    assert isinstance(raised.value, ToolCallLimitError)
    assert str(raised.value) == "Maximum tool calls exceeded"
    assert count == limit
    assert model.requests == limit + 1


@pytest.mark.parametrize(
    ("call", "error", "expected_writes"),
    [
        (ToolCall("1", "missing", {"value": 4}), KeyError, []),
        (ToolCall("2", "save", {"value": "4"}), ValueError, []),
        (ToolCall("3", "save", {"value": 4}), OSError, [4]),
    ],
)
def test_tool_failure_stops_run(
    call: ToolCall, error: type[Exception], expected_writes: list[int]
) -> None:
    class RequestModel:
        def __init__(self) -> None:
            self.requests = 0

        def generate(self, messages: Sequence[ConversationItem]) -> ToolCall:
            self.requests += 1
            return call

    model = RequestModel()
    agent = Agent(model)
    writes: list[int] = []

    @agent.tool
    def save(value: int) -> None:
        writes.append(value)
        raise OSError("Connection lost after write")

    with pytest.raises(error):
        agent.run("Save four")

    assert model.requests == 1
    assert writes == expected_writes


def test_tool_call_text_is_not_executed() -> None:
    text = "multiply(value=4)"
    model = MockModel(text)
    agent = Agent(model)

    @agent.tool
    def multiply(value: int) -> int:
        pytest.fail("Plain text must not execute a tool")

    result = agent.run("Show me how to call multiply")

    assert result.output == text
    assert result.messages[-1] == Message(Role.ASSISTANT, text)
    assert len(model.requests) == 1


def test_shared_model_keeps_agent_tools_separate() -> None:
    seen: list[dict[str, dict[str, object]]] = []

    class RecordingModel(MockModel):
        def generate_with_tools(
            self,
            messages: Sequence[ConversationItem],
            *,
            tools: Mapping[str, dict[str, object]],
        ) -> Message:
            seen.append(dict(tools))
            return self.generate(messages)

    model = RecordingModel("OK")
    docs = Agent(model)
    releases = Agent(model)

    @docs.tool
    def read_project_readme() -> str:
        pytest.fail("The model never requested the README")

    @releases.tool
    def read_changelog(version: str) -> str:
        pytest.fail("The model never requested the changelog")

    docs.run("How do I run this project's tests?")
    releases.run("What changed in version 1.0?")

    assert seen == [
        {"read_project_readme": docs.tool_schema("read_project_readme")},
        {"read_changelog": releases.tool_schema("read_changelog")},
    ]
