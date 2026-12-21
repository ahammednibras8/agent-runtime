import asyncio

from agent_runtime import AsyncAgent, RunResult
from agent_runtime.messages import Message, Role
from agent_runtime.models import MockModel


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
