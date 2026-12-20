from collections.abc import Sequence
from typing import Literal, assert_type

import pytest
from pydantic import BaseModel, ValidationError

from agent_runtime import Agent
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.models import MockModel


class TicketRoute(BaseModel):
    team: Literal["billing", "technical"]
    needs_review: bool


def test_parse_output_returns_typed_route() -> None:
    reply = '{"team":"billing","needs_review":false}'
    model = MockModel(reply)
    result = Agent(model).run("I was charged twice.")
    transcript = result.messages

    route = result.parse_output(TicketRoute)

    assert_type(route, TicketRoute)
    assert route.team == "billing"
    assert route.needs_review is False
    assert result.output == reply
    assert result.messages == transcript
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    ("reply", "field"),
    [
        ('{"team":"billing","needs_review":"false"}', "needs_review"),
        ('{"team":"billing"}', "needs_review"),
        ('{"team":"sales","needs_review":false}', "team"),
    ],
    ids=["string-boolean", "missing-field", "unsupported-team"],
)
def test_parse_output_rejects_invalid_route(reply: str, field: str) -> None:
    model = MockModel(reply)
    result = Agent(model).run("I was charged twice.")
    transcript = result.messages

    with pytest.raises(ValidationError) as exc:
        result.parse_output(TicketRoute)

    assert exc.value.errors()[0]["loc"] == (field,)
    assert result.output == reply
    assert result.messages == transcript
    assert len(model.requests) == 1


def test_parse_output_respects_extra_fields_policy() -> None:
    class ClosedTicketRoute(TicketRoute, extra="forbid"):
        pass

    model = MockModel('{"team":"billing","needs_review":false,"amount":20}')
    result = Agent(model).run("I was charged twice.")

    route = result.parse_output(TicketRoute)
    assert route.model_dump() == {"team": "billing", "needs_review": False}

    with pytest.raises(ValidationError) as exc:
        result.parse_output(ClosedTicketRoute)

    assert exc.value.errors()[0]["loc"] == ("amount",)
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        '{"team":"billing","needs_review":false',
        '```json\n{"team":"billing","needs_review":false}\n```',
        '{"team":"technical","team":"billing","needs_review":false}',
        '{"team":"billing","needs_review":false,"amount":NaN}',
        '{"team":"billing","needs_review":false,"amount":1e400}',
    ],
    ids=["malformed", "fenced", "duplicate-key", "nan", "overflow"],
)
def test_parse_output_rejects_invalid_json(reply: str) -> None:
    model = MockModel(reply)
    result = Agent(model).run("I was charged twice.")

    with pytest.raises(ValueError) as exc:
        result.parse_output(TicketRoute)

    assert not isinstance(exc.value, ValidationError)
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    ("reply", "valid"),
    [
        ('{"team":"billing","needs_review":false}', True),
        ('{"team":"billing","needs_review":"false"}', False),
    ],
    ids=["valid", "invalid-boolean"],
)
def test_parse_output_does_not_repeat_tool_run(reply: str, valid: bool) -> None:
    class BillingModel:
        def __init__(self) -> None:
            self.requests = 0

        def generate(self, messages: Sequence[ConversationItem]) -> Message | ToolCall:
            self.requests += 1
            if self.requests == 1:
                return ToolCall("call_1", "record_dispute", {"charge_id": "ch_123"})

            assert messages[-1] == ToolResult("call_1", "recorded")
            return Message(Role.ASSISTANT, reply)

    model = BillingModel()
    agent = Agent(model)
    disputes: list[str] = []

    @agent.tool
    def record_dispute(charge_id: str) -> str:
        disputes.append(charge_id)
        return "recorded"

    result = agent.run("I was charged twice.")
    transcript = result.messages
    assert model.requests == 2
    assert disputes == ["ch_123"]

    if valid:
        assert result.parse_output(TicketRoute).team == "billing"
    else:
        with pytest.raises(ValidationError):
            result.parse_output(TicketRoute)

    assert model.requests == 2
    assert disputes == ["ch_123"]
    assert result.output == reply
    assert result.messages == transcript
