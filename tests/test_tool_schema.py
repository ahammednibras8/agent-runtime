import json
from typing import Annotated

import pytest

from agent_runtime import Agent
from agent_runtime.models import MockModel


def test_tool_schema_describes_multiply_without_running_tool_or_model() -> None:
    model = MockModel("OK")
    agent = Agent(model)
    calls = 0

    @agent.tool
    def multiply(value: int, factor: int = 2) -> int:
        nonlocal calls
        calls += 1
        return value * factor

    assert agent.tool_schema("multiply") == {
        "type": "object",
        "properties": {
            "value": {"type": "integer"},
            "factor": {"type": "integer"},
        },
        "required": ["value"],
        "additionalProperties": False,
    }
    assert calls == 0
    assert model.requests == []


def test_tool_schema_rejects_positional_only_parameter_after_registration() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def multiply(value: int, /, factor: int = 2) -> int:
        return value * factor

    with pytest.raises(TypeError, match="value"):
        agent.tool_schema("multiply")


def test_tool_schema_accepts_required_keyword_only_parameter() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def multiply(value: int, *, factor: int) -> int:
        return value * factor

    assert agent.tool_schema("multiply")["required"] == ["value", "factor"]


def test_tool_schema_rejects_variable_arguments_after_registration() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def positional(*values: int) -> None:
        pass

    @agent.tool
    def named(**factors: int) -> None:
        pass

    with pytest.raises(TypeError, match="values"):
        agent.tool_schema("positional")
    with pytest.raises(TypeError, match="factors"):
        agent.tool_schema("named")


def test_tool_schema_identifies_unregistered_tool() -> None:
    agent = Agent(MockModel("OK"))

    with pytest.raises(KeyError, match=r"(?i)tool.*multiply"):
        agent.tool_schema("multiply")


def test_tool_schema_preserves_order_and_falsey_defaults() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def configure(
        rate: float, retries: int = 0, label: str = "", *, enabled: bool = False
    ) -> list[str]:
        return [label]

    schema = agent.tool_schema("configure")
    assert schema["required"] == ["rate"]
    properties = json.loads(json.dumps(schema))["properties"]
    assert list(properties) == ["rate", "retries", "label", "enabled"]
    assert properties == {
        "rate": {"type": "number"},
        "retries": {"type": "integer"},
        "label": {"type": "string"},
        "enabled": {"type": "boolean"},
    }


def test_tool_schema_rejects_missing_annotation() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def untyped(value) -> None:  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
        pass

    with pytest.raises(TypeError, match="value"):
        agent.tool_schema("untyped")


def test_tool_schema_names_parameter_with_unsupported_annotation() -> None:
    agent = Agent(MockModel("OK"))

    @agent.tool
    def total(values: Annotated[list[int], {"minItems": 1}]) -> int:
        return sum(values)

    with pytest.raises(TypeError, match="values"):
        agent.tool_schema("total")
