from collections.abc import AsyncIterator, Callable, Iterator

import pytest

from agent_runtime import Agent
from agent_runtime.models import MockModel


def test_execute_tool_calls_multiply_once_per_valid_request_without_model() -> None:
    model = MockModel("OK")
    agent = Agent(model)
    calls: list[tuple[int, int]] = []

    @agent.tool
    def multiply(value: int, *, factor: int = 2) -> int:
        calls.append((value, factor))
        return value * factor

    supplied: dict[str, object] = {"value": 4}
    assert agent.execute_tool("multiply", supplied) == 8
    assert supplied == {"value": 4}
    assert agent.execute_tool("multiply", {"value": 4, "factor": 0}) == 0

    with pytest.raises(ValueError, match="'value'"):
        agent.execute_tool("multiply", {"value": True})
    with pytest.raises(TypeError, match="value"):
        agent.execute_tool("multiply", {})
    with pytest.raises(KeyError, match="missing"):
        agent.execute_tool("missing", {"value": 4})

    assert calls == [(4, 2), (4, 0)]
    assert model.requests == []


def test_execute_tool_passes_validated_values_to_the_function() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def echo(value: float) -> float:
        return value

    supplied: dict[str, object] = {"value": 4}
    result = agent.execute_tool("echo", supplied)
    assert isinstance(result, float)
    assert result == 4.0
    assert isinstance(supplied["value"], int)


def test_execute_tool_returns_original_result() -> None:
    agent = Agent(MockModel("OK"))
    result = object()

    @agent.tool
    def lookup() -> object:
        return result

    assert agent.execute_tool("lookup", {}) is result


def test_execute_tool_propagates_original_exception_without_retrying() -> None:
    model = MockModel("OK")
    agent = Agent(model)
    failure = RuntimeError("Failed after saving")
    saved: list[int] = []

    @agent.tool
    def save(value: int) -> None:
        saved.append(value)
        raise failure

    with pytest.raises(RuntimeError) as raised:
        agent.execute_tool("save", {"value": 4})

    assert raised.value is failure
    assert saved == [4]
    assert model.requests == []


async def fetch() -> int:
    return 1


def rows() -> Iterator[int]:
    yield 1


async def stream() -> AsyncIterator[int]:
    yield 1


@pytest.mark.parametrize("func", [fetch, rows, stream])
def test_execute_tool_rejects_async_and_generator_functions(
    func: Callable[[], object],
) -> None:
    model = MockModel("OK")
    agent = Agent(model)
    agent.tool(func)

    with pytest.raises(TypeError, match=func.__name__):
        agent.execute_tool(func.__name__, {})

    assert model.requests == []
