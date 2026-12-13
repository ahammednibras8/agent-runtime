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

    def run(self, prompt: str) -> RunResult:
        messages: list[Message] = []
        if self._system_prompt is not None:
            messages.append(Message(role=Role.SYSTEM, content=self._system_prompt))
        messages.append(Message(role=Role.USER, content=prompt))

        inputs = tuple(messages)
        response = self._model.generate(inputs)

        if response.role is not Role.ASSISTANT:
            raise ValueError(f"Expected an assistant reply, got {response.role!r}")

        return RunResult(
            output=response.content,
            messages=inputs + (response,),
        )
