import asyncio
from collections.abc import Mapping, Sequence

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
