import asyncio
from typing import assert_type

import pytest

from agent_runtime import Agent, AsyncAgent
from agent_runtime.models import MockModel


def test_tool_decorator_preserves_signature_without_running_tool_or_model() -> None:
    model = MockModel("OK")
    agent = Agent(model)
    calls = 0

    @agent.tool
    def double(value: int) -> int:
        nonlocal calls
        calls += 1
        return value * 2

    assert calls == 0
    assert model.requests == []
    result = double(value=4)
    assert_type(result, int)
    assert result == 8
    assert calls == 1


def test_duplicate_name_keeps_original_tool_and_is_local_to_one_agent() -> None:
    agent = Agent(MockModel("OK"))
    other = Agent(MockModel("OK"))

    @agent.tool
    def double(value: int) -> int:
        return value * 2

    def replacement(value: int) -> int:
        return value * 3

    replacement.__name__ = "double"
    with pytest.raises(ValueError, match="double"):
        agent.tool(replacement)

    assert agent._tools["double"] is double  # pyright: ignore[reportPrivateUsage]
    assert other.tool(replacement) is replacement


def test_async_registration_leaves_lookup_idle_until_awaited() -> None:
    model = MockModel("OK")
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    assert agent._tools["lookup_payment"] is lookup_payment  # pyright: ignore[reportPrivateUsage]
    assert calls == []

    assert asyncio.run(lookup_payment("pay_123")) == "paid"
    assert calls == ["pay_123"]
    assert model.requests == []


def test_async_registration_rejects_sync_tool() -> None:
    agent = AsyncAgent(MockModel("OK"))

    def lookup_payment(payment_id: str) -> str:
        raise AssertionError("Registration ran the tool")

    with pytest.raises(TypeError, match="coroutine"):
        agent.tool(lookup_payment)
