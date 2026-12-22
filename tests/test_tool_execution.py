import asyncio
from collections.abc import AsyncIterator, Callable, Iterator

import pytest

from agent_runtime import Agent, AsyncAgent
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


def test_async_execute_tool_runs_only_valid_lookups() -> None:
    model = MockModel("OK")
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    async def scenario() -> None:
        args: dict[str, object] = {"payment_id": "pay_123"}

        # Valid lookup
        result = await agent.execute_tool("lookup_payment", args)
        assert result == "paid"

        # Invalid payment ID
        with pytest.raises(ValueError, match="payment_id"):
            await agent.execute_tool("lookup_payment", {"payment_id": 123})

        # Missing payment ID
        with pytest.raises(TypeError, match="payment_id"):
            await agent.execute_tool("lookup_payment", {})

        # Unknown tool
        with pytest.raises(KeyError, match="missing"):
            await agent.execute_tool("missing", args)

    asyncio.run(scenario())

    assert calls == ["pay_123"]
    assert model.requests == []
