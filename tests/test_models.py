import asyncio

import pytest

from agent_runtime.messages import Message, Role
from agent_runtime.models import AsyncModel, MockModel, Model, StreamingMockModel


@pytest.mark.parametrize("response", ["Hello", "", "   ", " hello\n"])
def test_mock_returns_configured_assistant_message(response: str) -> None:
    model: Model = MockModel(response)
    expected = Message(role=Role.ASSISTANT, content=response)
    conversation = (Message(role=Role.USER, content="Hello"),)

    assert model.generate([]) == expected
    assert model.generate(conversation) == expected


def test_mock_records_snapshot_without_mutating_input() -> None:
    system = Message(role=Role.SYSTEM, content="Be concise")
    user = Message(role=Role.USER, content="Hello")
    conversation = [system, user]
    model = MockModel("Hi")

    model.generate(conversation)

    # Calling the model must leave the caller's conversation unchanged.
    assert conversation == [system, user]

    # Editing that conversation afterward must not rewrite the record.
    conversation[0] = Message(role=Role.USER, content="Changed")
    conversation.append(Message(role=Role.USER, content="Another"))

    follow_up = Message(role=Role.USER, content="One more question")
    model.generate((follow_up,))

    assert model.requests == [(system, user), (follow_up,)]


def test_mock_instances_have_independent_histories() -> None:
    first = MockModel("First response")
    second = MockModel("Second response")
    first_message = Message(role=Role.USER, content="First request")
    second_message = Message(role=Role.USER, content="Second request")

    first.generate([first_message])

    assert second.requests == []

    second.generate([second_message])

    assert first.requests == [(first_message,)]
    assert second.requests == [(second_message,)]


def test_mock_records_request_when_awaited() -> None:
    model: AsyncModel = MockModel("Billing")
    user = Message(role=Role.USER, content="I was charged twice")

    pending = model.generate_async([user])
    assert model.requests == []

    reply = asyncio.run(pending)

    assert model.requests == [(user,)]
    assert reply == Message(role=Role.ASSISTANT, content="Billing")


def test_streaming_mock_yields_exact_pieces_in_one_request() -> None:
    async def scenario() -> None:
        model = StreamingMockModel("Payment ", "is paid.")
        user = Message(Role.USER, "Is payment pay_123 paid?")
        stream = model.stream_async([user])
        assert model.requests == []

        first = await anext(stream)
        assert first == "Payment "
        second = await anext(stream)
        assert second == "is paid."
        assert await anext(stream, None) is None
        assert first + second == "Payment is paid."
        assert model.requests == [(user,)]

    asyncio.run(scenario())
