from typing import assert_type

import pytest

from agent_runtime import Agent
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
