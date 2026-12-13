from collections.abc import Sequence
from dataclasses import dataclass

from agent_runtime.messages import Message, Role
from agent_runtime.models import Model


@dataclass(frozen=True)
class RunResult:
    """Represent one completed run and its full transcript."""

    output: str
    messages: tuple[Message, ...]


class Agent:
    """Execute one synchronous model call per run."""

    def __init__(self, model: Model, *, system_prompt: str | None = None) -> None:
        self._model = model
        self._system_prompt = system_prompt

    def run(
        self,
        prompt: str,
        *,
        message_history: Sequence[Message] | None = None,
    ) -> RunResult:
        """Run once with an optional caller-owned conversation history."""
        history = () if message_history is None else tuple(message_history)

        for index, message in enumerate(history):
            if message.role is Role.SYSTEM and index != 0:
                raise ValueError("History supports only one leading system message")

        if history and history[0].role is Role.SYSTEM:
            if (
                self._system_prompt is not None
                and history[0].content != self._system_prompt
            ):
                raise ValueError(
                    "History system prompt conflicts with Agent system prompt"
                )
        elif self._system_prompt is not None:
            history = (
                Message(role=Role.SYSTEM, content=self._system_prompt),
            ) + history

        inputs = history + (Message(role=Role.USER, content=prompt),)
        response = self._model.generate(inputs)

        if response.role is not Role.ASSISTANT:
            raise ValueError(f"Expected an assistant reply, got {response.role!r}")

        return RunResult(
            output=response.content,
            messages=inputs + (response,),
        )
