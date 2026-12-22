import asyncio
from collections.abc import Mapping, Sequence

import pytest

from agent_runtime import AsyncAgent
from agent_runtime.messages import ConversationItem, Message, Role, ToolCall, ToolResult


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

    with pytest.raises(RuntimeError, match="Maximum tool calls exceeded"):
        asyncio.run(agent.run("I was charged twice.", max_tool_calls=limit))

    assert calls == ["pay_123"] * limit
    assert len(model.requests) == limit + 1


def test_async_run_propagates_payment_timeout_without_retrying() -> None:
    user = Message(Role.USER, "I was charged twice.")
    call = ToolCall("call_1", "lookup_payment", {"payment_id": "pay_123"})
    model = ScriptedModel(call)
    agent = AsyncAgent(model)
    calls: list[str] = []
    failure = TimeoutError("Payment service timed out")

    @agent.tool
    async def lookup_payment(payment_id: str) -> str:
        calls.append(payment_id)
        raise failure

    with pytest.raises(TimeoutError) as raised:
        asyncio.run(agent.run(user.content))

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

        pending = asyncio.create_task(agent.run(user.content))
        await started.wait()
        pending.cancel()

        with pytest.raises(asyncio.CancelledError):
            await pending

        assert cancelled.is_set()
        assert calls == ["pay_123"]
        assert model.requests == [(user,)]

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
