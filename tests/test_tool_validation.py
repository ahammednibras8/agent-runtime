import pytest

from agent_runtime import Agent, AsyncAgent
from agent_runtime.models import MockModel


def test_validate_multiply_arguments_without_running_tool_or_model() -> None:
    model = MockModel("OK")
    agent = Agent(model)
    calls = 0

    @agent.tool
    def multiply(value: int, factor: int = 2) -> int:
        nonlocal calls
        calls += 1
        return value * factor

    supplied: dict[str, object] = {"value": 4}
    result = agent.validate_tool_args("multiply", supplied)
    assert result == {"value": 4, "factor": 2}
    assert supplied == {"value": 4}

    explicit: dict[str, object] = {"value": 4, "factor": 0}
    result = agent.validate_tool_args("multiply", explicit)
    assert result == {"value": 4, "factor": 0}
    assert result is not explicit

    for invalid in ("4", True):
        with pytest.raises(ValueError, match="'value'"):
            agent.validate_tool_args("multiply", {"value": invalid})

    with pytest.raises(ValueError, match="'factor'"):
        agent.validate_tool_args("multiply", {"value": 4, "factor": "2"})

    assert calls == 0
    assert model.requests == []


def test_validation_requires_keyword_only_arguments_and_rejects_extra_keys() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def multiply(value: int, *, factor: int) -> int:
        raise AssertionError("Validation executed the tool")

    assert agent.validate_tool_args("multiply", {"value": 4, "factor": 3}) == {
        "value": 4,
        "factor": 3,
    }
    with pytest.raises(TypeError, match="factor"):
        agent.validate_tool_args("multiply", {"value": 4})
    with pytest.raises(TypeError, match="extra"):
        agent.validate_tool_args("multiply", {"value": 4, "factor": 3, "extra": 0})


def test_validation_rejects_unknown_tools_and_unsupported_signatures() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def positional(value: int, /) -> int:
        return value

    @agent.tool
    def total(values: list[int]) -> int:
        return sum(values)

    with pytest.raises(KeyError, match="multiply"):
        agent.validate_tool_args("multiply", {})
    with pytest.raises(TypeError, match="positional-only"):
        agent.validate_tool_args("positional", {"value": 4})
    with pytest.raises(TypeError, match="values"):
        agent.validate_tool_args("total", {"values": [4]})


def test_async_tool_schema_and_validation_leave_lookup_idle() -> None:
    # Arrange
    model = MockModel("OK")
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    # Check the generated schema
    assert agent.tool_schema("lookup_payment") == {
        "type": "object",
        "properties": {"payment_id": {"type": "string"}},
        "required": ["payment_id"],
        "additionalProperties": False,
    }

    # Check valid arguments
    args: dict[str, object] = {"payment_id": "pay_123"}
    assert agent.validate_tool_args("lookup_payment", args) == args

    # Check incorrect argument type
    with pytest.raises(ValueError, match="payment_id"):
        agent.validate_tool_args("lookup_payment", {"payment_id": 123})

    # Check missing argument
    with pytest.raises(TypeError, match="payment_id"):
        agent.validate_tool_args("lookup_payment", {})

    # Check that nothing executed
    assert calls == []
    assert model.requests == []
