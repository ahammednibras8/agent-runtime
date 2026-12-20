from typing import Literal, assert_type

import pytest
from pydantic import BaseModel, ValidationError

from agent_runtime import Agent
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


def test_parse_output_rejects_string_boolean() -> None:
    reply = '{"team":"billing","needs_review":"false"}'
    model = MockModel(reply)
    result = Agent(model).run("I was charged twice.")
    transcript = result.messages

    with pytest.raises(ValidationError) as exc:
        result.parse_output(TicketRoute)

    assert exc.value.errors()[0]["loc"] == ("needs_review",)
    assert result.output == reply
    assert result.messages == transcript
    assert len(model.requests) == 1
