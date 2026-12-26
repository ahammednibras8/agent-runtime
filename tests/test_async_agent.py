import asyncio
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from unittest.mock import patch

import pytest

from agent_runtime import Agent, AsyncAgent, RunResult, RunTimeoutError
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall
from agent_runtime.models import MockModel, StreamingMockModel


class StubAsyncModel:
    def __init__(self, outcome: Message | ToolCall | Exception) -> None:
        self.outcome = outcome
        self.requests: list[tuple[ConversationItem, ...]] = []

    async def generate_async(
        self, messages: Sequence[ConversationItem]
    ) -> Message | ToolCall:
        self.requests.append(tuple(messages))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_async_run_preserves_history_and_returns_full_transcript() -> None:
    model = MockModel("Billing")
    system = Message(Role.SYSTEM, "Route support tickets.")
    previous = Message(Role.USER, "I was charged twice")
    user = Message(Role.USER, "Which team can help?")
    reply = Message(Role.ASSISTANT, "Billing")
    agent = AsyncAgent(model, system_prompt=system.content)

    result = asyncio.run(agent.run(user.content, message_history=[previous]))

    assert model.requests == [(system, previous, user)]
    assert result == RunResult(
        output="Billing",
        messages=(system, previous, user, reply),
    )


def test_other_task_can_progress_while_model_waits() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        class WaitingModel:
            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                started.set()
                await release.wait()
                return Message(Role.ASSISTANT, "Billing")

        agent = AsyncAgent(WaitingModel())
        previous = Message(Role.USER, "I was charged twice")
        history = [previous]
        pending = asyncio.create_task(
            agent.run("Who can help?", message_history=history)
        )

        await started.wait()
        history.clear()
        assert not pending.done()

        release.set()
        result = await pending
        assert result.output == "Billing"
        assert result.messages[0] == previous

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_async_run_propagates_the_original_exception_without_retrying() -> None:
    failure = TimeoutError("Model timed out")
    model = StubAsyncModel(failure)
    user = Message(Role.USER, "I was charged twice")

    with pytest.raises(TimeoutError) as raised:
        asyncio.run(AsyncAgent(model).run(user.content, timeout=30))

    assert raised.value is failure
    assert model.requests == [(user,)]


def test_async_run_rejects_tool_calls_without_execution() -> None:
    call = ToolCall(call_id="1", name="refund", arguments={"amount": 50})
    model = StubAsyncModel(call)
    user = Message(Role.USER, "I was charged twice")

    with patch.object(Agent, "execute_tool") as execute:
        with pytest.raises(RuntimeError, match="does not support tool calls"):
            asyncio.run(AsyncAgent(model).run(user.content))

    execute.assert_not_called()
    assert model.requests == [(user,)]


def test_async_run_rejects_conflicting_system_prompt_before_generation() -> None:
    model = MockModel("Billing")
    agent = AsyncAgent(model, system_prompt="Route support tickets.")
    history = [Message(Role.SYSTEM, "Approve refunds.")]

    with pytest.raises(ValueError, match="system prompt conflicts"):
        asyncio.run(agent.run("I was charged twice", message_history=history))

    assert model.requests == []


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.USER])
def test_async_run_rejects_non_assistant_reply(role: Role) -> None:
    model = StubAsyncModel(Message(role, "Billing"))
    user = Message(Role.USER, "I was charged twice")

    with pytest.raises(ValueError, match="assistant reply"):
        asyncio.run(AsyncAgent(model).run(user.content))

    assert model.requests == [(user,)]


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "2"])
def test_async_agent_rejects_invalid_concurrency(limit: object) -> None:
    model = MockModel("Billing")
    with pytest.raises(ValueError, match="max_concurrency"):
        AsyncAgent(model, max_concurrency=limit)  # pyright: ignore[reportArgumentType]

    assert model.requests == []


def test_async_run_limits_active_tickets_and_preserves_queued_history() -> None:
    async def scenario() -> None:
        requests: list[tuple[ConversationItem, ...]] = []
        started = [asyncio.Event() for _ in range(3)]
        release = [asyncio.Event() for _ in range(3)]

        class PausedModel:
            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                index = len(requests)
                requests.append(tuple(messages))
                started[index].set()
                await release[index].wait()
                return Message(Role.ASSISTANT, "Done")

        agent = AsyncAgent(PausedModel(), max_concurrency=2)
        first = asyncio.create_task(agent.run("Double charge"))
        await started[0].wait()
        second = asyncio.create_task(agent.run("Password reset"))
        await started[1].wait()

        submitted = asyncio.Event()
        previous = Message(Role.USER, "Order 42")
        history = [previous]

        async def submit_third() -> RunResult:
            submitted.set()
            return await agent.run("Missing invoice", message_history=history)

        third = asyncio.create_task(submit_third())
        await submitted.wait()
        history.clear()
        assert len(requests) == 2
        assert not third.done()

        release[0].set()
        await started[2].wait()
        assert not second.done()
        assert requests[2] == (previous, Message(Role.USER, "Missing invoice"))

        release[1].set()
        release[2].set()
        await asyncio.gather(first, second, third)
        assert len(requests) == 3

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_cancelling_waiting_and_active_runs_preserves_capacity() -> None:
    async def scenario() -> None:
        requests: list[str] = []
        first_started = asyncio.Event()
        next_started = asyncio.Event()
        release = asyncio.Event()

        class PausedModel:
            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                ticket = messages[-1]
                assert isinstance(ticket, Message)
                requests.append(ticket.content)
                if ticket.content == "Double charge":
                    first_started.set()
                elif ticket.content == "Missing invoice":
                    next_started.set()
                await release.wait()
                return Message(Role.ASSISTANT, "Done")

        agent = AsyncAgent(PausedModel(), max_concurrency=1)

        async def enqueue(prompt: str) -> asyncio.Task[RunResult]:
            submitted = asyncio.Event()

            async def submit() -> RunResult:
                submitted.set()
                return await agent.run(prompt)

            task = asyncio.create_task(submit())
            await submitted.wait()
            return task

        active = asyncio.create_task(agent.run("Double charge"))
        await first_started.wait()

        waiting = await enqueue("Password reset")
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

        replacement = await enqueue("Missing invoice")
        assert requests == ["Double charge"]

        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active

        await next_started.wait()
        last = await enqueue("Refund status")
        assert requests == ["Double charge", "Missing invoice"]

        release.set()
        await asyncio.gather(replacement, last)
        assert requests == ["Double charge", "Missing invoice", "Refund status"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("mode", ["default", "explicit_none", "separate_agents"])
def test_three_tickets_can_start_together(mode: str) -> None:
    async def scenario() -> None:
        tickets = ["Double charge", "Password reset", "Missing invoice"]
        requests: list[str] = []
        all_started = asyncio.Event()
        release = asyncio.Event()

        class PausedModel:
            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                ticket = messages[-1]
                assert isinstance(ticket, Message)
                requests.append(ticket.content)
                if len(requests) == len(tickets):
                    all_started.set()
                await release.wait()
                return Message(Role.ASSISTANT, ticket.content)

        model = PausedModel()
        if mode == "separate_agents":
            agents = [AsyncAgent(model, max_concurrency=1) for _ in tickets]
        elif mode == "explicit_none":
            agents = [AsyncAgent(model, max_concurrency=None)] * len(tickets)
        else:
            agents = [AsyncAgent(model)] * len(tickets)

        tasks = [
            asyncio.create_task(agent.run(ticket))
            for agent, ticket in zip(agents, tickets, strict=True)
        ]
        await all_started.wait()
        assert sorted(requests) == sorted(tickets)
        assert all(not task.done() for task in tasks)

        release.set()
        results = await asyncio.gather(*tasks)
        assert [result.output for result in results] == tickets

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


class BlockingModel:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.requests: list[str] = []

    async def generate_async(self, messages: Sequence[ConversationItem]) -> Message:
        ticket = messages[-1]
        assert isinstance(ticket, Message)
        self.requests.append(ticket.content)
        self.started.set()
        await self.release.wait()
        return Message(Role.ASSISTANT, "Done")


def test_queued_timeout_preserves_capacity() -> None:
    async def scenario() -> None:
        model = BlockingModel()
        agent = AsyncAgent(model, max_concurrency=1)
        first = asyncio.create_task(agent.run("Double charge"))
        await model.started.wait()

        try:
            for payment_id in ("pay_123", "pay_456"):
                with pytest.raises(RunTimeoutError):
                    await agent.run(f"Is payment {payment_id} paid?", timeout=0.05)
                assert model.requests == ["Double charge"]
                assert not first.done()
        finally:
            model.release.set()
            await first

        result = await agent.run("Missing invoice")
        assert result.output == "Done"
        assert model.requests == ["Double charge", "Missing invoice"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("limit", [None, 1])
def test_blocked_model_times_out_without_retrying(limit: int | None) -> None:
    async def scenario() -> None:
        model = BlockingModel()
        agent = AsyncAgent(model, max_concurrency=limit)
        prompt = "Is payment pay_123 paid?"

        with pytest.raises(RunTimeoutError):
            await agent.run(prompt, timeout=0.05)

        assert model.requests == [prompt]
        model.release.set()
        result = await agent.run("Missing invoice", timeout=1)
        assert result.output == "Done"
        assert model.requests == [prompt, "Missing invoice"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        -0.5,
        True,
        False,
        "30",
        float("inf"),
        float("-inf"),
        float("nan"),
        pytest.param(int(sys.float_info.max) + 1, id="above-float-max"),
        pytest.param(10**400, id="oversized-integer"),
    ],
)
def test_async_run_rejects_invalid_timeout(timeout: object) -> None:
    model = MockModel("Paid")
    agent = AsyncAgent(model)

    with pytest.raises(ValueError, match="timeout"):
        asyncio.run(
            agent.run("Paid?", timeout=timeout)  # pyright: ignore[reportArgumentType]
        )

    assert model.requests == []


def test_async_run_accepts_largest_finite_timeout() -> None:
    model = MockModel("Paid")
    agent = AsyncAgent(model)
    user = Message(Role.USER, "Is payment pay_123 paid?")

    result = asyncio.run(agent.run(user.content, timeout=sys.float_info.max))

    assert result.output == "Paid"
    assert model.requests == [(user,)]


def test_stream_preserves_text_and_history() -> None:
    async def scenario() -> None:
        model = StreamingMockModel("Payment ", "is paid.")
        system = Message(Role.SYSTEM, "Answer payment questions.")
        previous = Message(Role.USER, "My payment ID is pay_123.")
        user = Message(Role.USER, "Is it paid?")
        agent = AsyncAgent(model, system_prompt=system.content)

        pieces: list[str] = []
        async for piece in agent.stream(user.content, message_history=[previous]):
            pieces.append(piece)

        assert pieces == ["Payment ", "is paid."]
        assert model.requests == [(system, previous, user)]

    asyncio.run(scenario())


def test_stream_rejects_unsupported_model_before_request() -> None:
    async def scenario() -> None:
        model = MockModel("Payment is paid.")
        agent = AsyncAgent(model)

        with pytest.raises(RuntimeError, match="does not support text streaming"):
            await anext(agent.stream("Is payment pay_123 paid?"))

        assert model.requests == []

    asyncio.run(scenario())


def test_stream_delivers_first_piece_before_second_is_available() -> None:
    async def scenario() -> None:
        allow_second = asyncio.Event()

        class PausedModel:
            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                raise AssertionError("Expected a streaming request")

            async def stream_async(
                self, messages: Sequence[ConversationItem]
            ) -> AsyncGenerator[str]:
                yield "Payment "
                await allow_second.wait()
                yield "is paid."

        agent = AsyncAgent(PausedModel())
        async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
            first = await anext(stream)
            assert first == "Payment "

            allow_second.set()
            second = await anext(stream)
            assert first + second == "Payment is paid."
            assert await anext(stream, None) is None

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("stop_early", [False, True], ids=["complete", "early-close"])
def test_stream_releases_slot_for_queued_run(stop_early: bool) -> None:
    async def scenario() -> None:
        submitted = asyncio.Event()
        events: list[str] = []

        class PaymentModel:
            async def stream_async(
                self, messages: Sequence[ConversationItem]
            ) -> AsyncGenerator[str]:
                try:
                    yield "Payment "
                    events.append("second piece")
                    yield "is paid."
                finally:
                    events.append("stream closed")

            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                events.append("next run started")
                return Message(Role.ASSISTANT, "Pending")

        agent = AsyncAgent(PaymentModel(), max_concurrency=1)

        async def next_payment() -> RunResult:
            submitted.set()
            return await agent.run("Is payment pay_456 paid?")

        async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
            assert await anext(stream) == "Payment "

            queued = asyncio.create_task(next_payment())
            await submitted.wait()
            assert not queued.done()
            assert events == []

            if not stop_early:
                assert await anext(stream) == "is paid."
                assert await anext(stream, None) is None

        assert "stream closed" in events
        result = await queued
        assert result.output == "Pending"
        if stop_early:
            assert events == ["stream closed", "next run started"]
        else:
            assert events == ["second piece", "stream closed", "next run started"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_stream_failure_reaches_caller_once_and_releases_slot() -> None:
    async def scenario() -> None:
        failure = ConnectionError("Connection lost after first piece")
        closed = asyncio.Event()
        submitted = asyncio.Event()

        class FailingModel(MockModel):
            async def stream_async(
                self, messages: Sequence[ConversationItem]
            ) -> AsyncGenerator[str]:
                self.requests.append(tuple(messages))
                try:
                    yield "Payment "
                    raise failure
                finally:
                    closed.set()

        model = FailingModel("Pending")
        agent = AsyncAgent(model, max_concurrency=1)
        first = Message(Role.USER, "Is payment pay_123 paid?")
        second = Message(Role.USER, "Is payment pay_456 paid?")

        async def next_payment() -> RunResult:
            submitted.set()
            return await agent.run(second.content)

        async with aclosing(agent.stream(first.content)) as stream:
            assert await anext(stream) == "Payment "

            queued = asyncio.create_task(next_payment())
            await submitted.wait()
            assert not queued.done()
            assert model.requests == [(first,)]

            with pytest.raises(ConnectionError) as raised:
                await anext(stream)

            assert raised.value is failure
            assert closed.is_set()

        result = await queued
        assert result.output == "Pending"
        assert model.requests == [(first,), (second,)]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_cancelling_stream_closes_model_and_releases_slot() -> None:
    async def scenario() -> None:
        waiting_for_second = asyncio.Event()
        allow_second = asyncio.Event()
        submitted = asyncio.Event()
        events: list[str] = []

        class PaymentModel:
            async def stream_async(
                self, messages: Sequence[ConversationItem]
            ) -> AsyncGenerator[str]:
                try:
                    yield "Payment "
                    waiting_for_second.set()
                    await allow_second.wait()
                    yield "is paid."
                except asyncio.CancelledError:
                    events.append("model cancelled")
                    raise
                finally:
                    events.append("stream closed")

            async def generate_async(
                self, messages: Sequence[ConversationItem]
            ) -> Message:
                events.append("next run started")
                return Message(Role.ASSISTANT, "Pending")

        agent = AsyncAgent(PaymentModel(), max_concurrency=1)

        async def read_payment() -> None:
            async with aclosing(agent.stream("Is payment pay_123 paid?")) as stream:
                async for piece in stream:
                    events.append(piece)

        async def next_payment() -> RunResult:
            submitted.set()
            return await agent.run("Is payment pay_456 paid?")

        active = asyncio.create_task(read_payment())
        await waiting_for_second.wait()
        assert events == ["Payment "]

        queued = asyncio.create_task(next_payment())
        await submitted.wait()
        assert not queued.done()
        assert events == ["Payment "]

        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active

        result = await queued
        assert result.output == "Pending"
        assert events == [
            "Payment ",
            "model cancelled",
            "stream closed",
            "next run started",
        ]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
