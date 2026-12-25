import asyncio
from collections.abc import Mapping, Sequence
from unittest.mock import patch

import pytest

from agent_runtime import AsyncAgent, RunTimeoutError, ToolCallLimitError
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult
from agent_runtime.usage import TokenUsage


class ScriptedModel:
    def __init__(self, *replies: Message | ToolCall) -> None:
        self.replies = iter(replies)
        self.requests: list[tuple[ConversationItem, ...]] = []

    async def generate_async(self, messages: Sequence[ConversationItem]) -> Message:
        raise AssertionError("Expected a request with tools")

    async def generate_with_tools_async(
        self,
        messages: Sequence[ConversationItem],
        *,
        tools: Mapping[str, dict[str, object]],
    ) -> Message | ToolCall:
        self.requests.append(tuple(messages))
        assert tools["lookup_payment"]["required"] == ["payment_id"]
        return next(self.replies)


def test_async_run_looks_up_payment_once() -> None:
    user = Message(Role.USER, "I was charged twice.")
    call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
    reply = Message(Role.ASSISTANT, "Payment pay_123 is paid.")
    model = ScriptedModel(call, reply)
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    result = asyncio.run(agent.run(user.content, max_tool_calls=1))

    tool_result = ToolResult("call_1", "paid")
    assert calls == ["pay_123"]
    assert model.requests == [(user,), (user, call, tool_result)]
    assert result.messages == (user, call, tool_result, reply)
    assert result.output == reply.content


def test_other_task_can_progress_while_payment_lookup_waits() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        user = Message(Role.USER, "I was charged twice.")
        call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
        reply = Message(Role.ASSISTANT, "Payment pay_123 is paid.")
        model = ScriptedModel(call, reply)
        agent = AsyncAgent(model)

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            started.set()
            await release.wait()
            return {"pay_123": "paid"}[payment_id]

        pending = asyncio.create_task(agent.run(user.content, max_tool_calls=1))
        await started.wait()

        assert not pending.done()
        assert model.requests == [(user,)]

        release.set()
        result = await pending

        tool_result = ToolResult("call_1", "paid")
        assert model.requests == [(user,), (user, call, tool_result)]
        assert result.output == reply.content

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_concurrent_payment_runs_keep_usage_separate() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[str] = []
        first = Message(Role.USER, "Is pay_123 paid?")
        second = Message(Role.USER, "Which payment ID did I give you?")
        history = (
            Message(Role.USER, "My payment ID is pay_123."),
            Message(Role.ASSISTANT, "Got it.", usage=TokenUsage(10, 2, 12)),
        )
        call = ToolCall(
            "call_1",
            "lookup_payment",
            {"payment_id": "pay_123"},
            usage=TokenUsage(100, 10, 110),
        )
        id_reply = Message(Role.ASSISTANT, "pay_123", usage=TokenUsage(20, 3, 23))
        answer = Message(Role.ASSISTANT, "Paid.", usage=TokenUsage(150, 5, 155))
        model = ScriptedModel(call, id_reply, answer)
        agent = AsyncAgent(model)

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            started.set()
            await release.wait()
            return "paid"

        pending = asyncio.create_task(agent.run(first.content, max_tool_calls=1))
        await started.wait()
        other = await agent.run(second.content, message_history=history)
        assert not pending.done()

        release.set()
        payment = await pending

        assert calls == ["pay_123"]
        assert model.requests == [
            (first,),
            (*history, second),
            (first, call, ToolResult("call_1", "paid")),
        ]
        assert payment.usage == TokenUsage(250, 15, 265)
        assert other.usage == TokenUsage(20, 3, 23)

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize(
    ("lookup_usage", "answer_usage", "expected"),
    [
        (None, None, TokenUsage(None, None, None)),
        (None, TokenUsage(150, 5, 155), TokenUsage(None, None, None)),
        (TokenUsage(100, 10, 110), None, TokenUsage(None, None, None)),
        (
            TokenUsage(100, 10, 110),
            TokenUsage(150, None, 155),
            TokenUsage(250, None, 265),
        ),
        (TokenUsage(100, 10, None), TokenUsage(150, 5, 155), TokenUsage(250, 15, None)),
        (TokenUsage(0, 0, 0), TokenUsage(0, 0, 0), TokenUsage(0, 0, 0)),
    ],
    ids=[
        "no-reports",
        "missing-lookup",
        "missing-answer",
        "missing-output",
        "missing-total",
        "reported-zeros",
    ],
)
def test_payment_usage_with_incomplete_or_zero_reports(
    lookup_usage: TokenUsage | None,
    answer_usage: TokenUsage | None,
    expected: TokenUsage,
) -> None:
    call = ToolCall(
        "call_id",
        "lookup_payment",
        {"payment_id": "pay_123"},
        usage=lookup_usage,
    )
    answer = Message(Role.ASSISTANT, "Payment is paid.", usage=answer_usage)
    model = ScriptedModel(call, answer)
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return {"pay_123": "paid"}[payment_id]

    result = asyncio.run(agent.run("Is pay_123 paid?", max_tool_calls=1))

    assert calls == ["pay_123"]
    assert len(model.requests) == 2
    assert result.output == "Payment is paid."
    assert result.usage == expected


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_async_run_blocks_lookups_beyond_limit(limit: int) -> None:
    model = ScriptedModel(
        ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"}),
        ToolCall("call_2", "lookup_payment", {"payment_id": "pay_123"}),
        ToolCall("call_3", "lookup_payment", {"payment_id": "pay_123"}),
    )
    agent = AsyncAgent(model)
    calls: list[str] = []

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        return "paid"

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(agent.run("I was charged twice.", max_tool_calls=limit))

    assert isinstance(raised.value, ToolCallLimitError)
    assert str(raised.value) == "Maximum tool calls exceeded"
    assert calls == ["pay_123"] * limit
    assert len(model.requests) == limit + 1


@pytest.mark.parametrize("during_cleanup", [False, True])
def test_async_run_propagates_payment_timeout_without_retrying(
    during_cleanup: bool,
) -> None:
    user = Message(Role.USER, "I was charged twice.")
    call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
    model = ScriptedModel(call)
    agent = AsyncAgent(model)
    calls: list[str] = []
    failure = TimeoutError("Payment service timed out")

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        if during_cleanup:
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                raise failure from None
            pytest.fail("The run deadline should have cancelled the lookup")
        raise failure

    with pytest.raises(TimeoutError) as raised:
        asyncio.run(agent.run(user.content, timeout=0.05 if during_cleanup else 30))

    assert raised.value is failure
    assert calls == ["pay_123"]
    assert model.requests == [(user,)]


def test_cancelling_run_stops_payment_lookup_without_retrying() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()
        user = Message(Role.USER, "I was charged twice.")
        call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
        model = ScriptedModel(call)
        agent = AsyncAgent(model)
        calls: list[str] = []

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            pytest.fail("The lookup should have been cancelled")

        pending = asyncio.create_task(agent.run(user.content, timeout=30))
        await started.wait()
        pending.cancel()

        with pytest.raises(asyncio.CancelledError):
            await pending

        assert cancelled.is_set()
        assert calls == ["pay_123"]
        assert model.requests == [(user,)]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("pause_at", ["tool", "follow_up"])
def test_run_holds_slot_until_final_reply(pause_at: str) -> None:
    async def scenario() -> None:
        paused = asyncio.Event()
        release = asyncio.Event()
        submitted = asyncio.Event()
        calls: list[str] = []

        class PausedModel(ScriptedModel):
            async def generate_with_tools_async(
                self,
                messages: Sequence[ConversationItem],
                *,
                tools: Mapping[str, dict[str, object]],
            ) -> Message | ToolCall:
                reply = await super().generate_with_tools_async(messages, tools=tools)
                if pause_at == "follow_up" and len(self.requests) == 2:
                    paused.set()
                    await release.wait()
                return reply

        first = Message(Role.USER, "Double charge")
        second = Message(Role.USER, "Missing invoice")
        call_a = ToolCall("a", "lookup_payment", {"payment_id": "pay_123"})
        call_b = ToolCall("b", "lookup_payment", {"payment_id": "pay_456"})
        reply = Message(Role.ASSISTANT, "Paid")
        model = PausedModel(call_a, reply, call_b, reply)
        agent = AsyncAgent(model, max_concurrency=1)

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            if pause_at == "tool" and payment_id == "pay_123":
                paused.set()
                await release.wait()
            return "paid"

        async def submit_second() -> None:
            submitted.set()
            await agent.run(second.content, max_tool_calls=1)

        active = asyncio.create_task(agent.run(first.content, max_tool_calls=1))
        await paused.wait()
        waiting = asyncio.create_task(submit_second())
        await submitted.wait()

        assert len(model.requests) == (1 if pause_at == "tool" else 2)
        assert calls == ["pay_123"]
        assert not waiting.done()

        release.set()
        await asyncio.gather(active, waiting)
        assert calls == ["pay_123", "pay_456"]
        assert model.requests == [
            (first,),
            (first, call_a, ToolResult("a", "paid")),
            (second,),
            (second, call_b, ToolResult("b", "paid")),
        ]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("fail_at", ["model", "tool"])
def test_queued_run_proceeds_after_failure(fail_at: str) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        submitted = asyncio.Event()
        fail_now = asyncio.Event()
        failure = TimeoutError(f"{fail_at} timed out")
        calls: list[str] = []

        class FailingModel(ScriptedModel):
            async def generate_with_tools_async(
                self,
                messages: Sequence[ConversationItem],
                *,
                tools: Mapping[str, dict[str, object]],
            ) -> Message | ToolCall:
                reply = await super().generate_with_tools_async(messages, tools=tools)
                if fail_at == "model" and len(self.requests) == 1:
                    started.set()
                    await fail_now.wait()
                    raise failure
                return reply

        first = Message(Role.USER, "Double charge")
        second = Message(Role.USER, "Missing invoice")
        call = ToolCall("a", "lookup_payment", {"payment_id": "pay_123"})
        model = FailingModel(call, Message(Role.ASSISTANT, "Invoice found"))
        agent = AsyncAgent(model, max_concurrency=1)

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            started.set()
            await fail_now.wait()
            raise failure

        async def submit_second() -> str:
            submitted.set()
            result = await agent.run(second.content)
            return result.output

        active = asyncio.create_task(agent.run(first.content))
        await started.wait()
        waiting = asyncio.create_task(submit_second())
        await submitted.wait()
        assert model.requests == [(first,)]
        assert not waiting.done()

        fail_now.set()
        with pytest.raises(TimeoutError) as raised:
            await active

        assert raised.value is failure
        assert await waiting == "Invoice found"
        assert model.requests == [(first,), (second,)]
        assert calls == ([] if fail_at == "model" else ["pay_123"])

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_run_timeout_cancels_payment_lookup_and_releases_slot() -> None:
    async def scenario() -> None:
        user = Message(Role.USER, "Is payment pay_123 paid?")
        next_user = Message(Role.USER, "Missing invoice")
        call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
        model = ScriptedModel(call, Message(Role.ASSISTANT, "Invoice found"))
        agent = AsyncAgent(model, max_concurrency=1)
        calls: list[str] = []
        cancelled = asyncio.Event()

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            pytest.fail("The lookup should have been cancelled")

        with pytest.raises(TimeoutError) as raised:
            await agent.run(user.content, timeout=0.05)

        assert isinstance(raised.value, RunTimeoutError)
        assert cancelled.is_set()
        assert calls == ["pay_123"]
        assert model.requests == [(user,)]

        result = await agent.run(next_user.content, timeout=1)
        assert result.output == "Invoice found"
        assert model.requests == [(user,), (next_user,)]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


@pytest.mark.parametrize("budget", [30, 40])
def test_model_and_payment_lookup_share_one_deadline(budget: int) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        real_time = loop.time
        elapsed = 0

        async def spend_12_seconds() -> None:
            nonlocal elapsed
            ready = asyncio.Event()
            loop.call_later(12, ready.set)
            elapsed += 12
            await ready.wait()

        class TimedModel(ScriptedModel):
            async def generate_with_tools_async(
                self,
                messages: Sequence[ConversationItem],
                *,
                tools: Mapping[str, dict[str, object]],
            ) -> Message | ToolCall:
                reply = await super().generate_with_tools_async(messages, tools=tools)
                await spend_12_seconds()
                return reply

        user = Message(Role.USER, "Is payment pay_123 paid?")
        call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
        reply = Message(Role.ASSISTANT, "Payment pay_123 is paid.")
        model = TimedModel(call, reply)
        agent = AsyncAgent(model)
        calls: list[str] = []

        @agent.tool
        async def lookup_payment(payment_id: str) -> str:
            calls.append(payment_id)
            await spend_12_seconds()
            return "paid"

        with patch.object(loop, "time", lambda: real_time() + elapsed):
            if budget == 30:
                with pytest.raises(RunTimeoutError):
                    await agent.run(user.content, timeout=budget)
            else:
                result = await agent.run(user.content, timeout=budget)
                assert result.output == reply.content

        assert elapsed == 36
        assert calls == ["pay_123"]
        assert model.requests == [(user,), (user, call, ToolResult("call_1", "paid"))]

    asyncio.run(asyncio.wait_for(scenario(), timeout=60))
