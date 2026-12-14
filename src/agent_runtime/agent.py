import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError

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
        self._tools: dict[str, Callable[..., object]] = {}

    def tool[F: Callable[..., object]](self, func: F) -> F:
        """Register a function by name and return it unchanged."""
        name = func.__name__
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")
        self._tools[name] = func
        return func

    def _tool_spec(self, name: str) -> tuple[inspect.Signature, dict[str, object]]:
        """Inspect a registered tool and describe its inputs."""
        func = self._tools.get(name)
        if func is None:
            raise KeyError(f"Tool {name!r} is not registered")
        signature = inspect.signature(func)
        types = {int: "integer", str: "string", float: "number", bool: "boolean"}
        properties: dict[str, dict[str, str]] = {}
        required: list[str] = []

        for param in signature.parameters.values():
            if param.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                raise TypeError(
                    f"Unsupported {param.kind.description} parameter {param.name!r}"
                )

            try:
                schema_type = types[param.annotation]
            except (KeyError, TypeError):
                raise TypeError(f"Unsupported annotation for {param.name!r}") from None

            properties[param.name] = {"type": schema_type}

            if param.default is inspect.Parameter.empty:
                required.append(param.name)

        return signature, {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    def tool_schema(self, name: str) -> dict[str, object]:
        """Describe a registered tool's inputs without calling it."""
        _, schema = self._tool_spec(name)
        return schema

    def run(
        self,
        prompt: str,
        *,
        message_history: Sequence[Message] | None = None,
    ) -> RunResult:
        """Run once with an optional caller-owned conversation history."""
        if message_history is None:
            history = ()
        else:
            history = tuple(message_history)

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

    def validate_tool_args(
        self, name: str, arguments: dict[str, object]
    ) -> dict[str, object]:
        """Validate arguments without executing the tool."""
        signature, _ = self._tool_spec(name)

        bound = signature.bind(**arguments)
        bound.apply_defaults()

        validated: dict[str, object] = {}

        for key, value in bound.arguments.items():
            annotation = signature.parameters[key].annotation
            adapter = TypeAdapter[object](annotation)

            try:
                validated[key] = adapter.validate_python(value, strict=True)
            except ValidationError as exc:
                raise ValueError(f"Invalid argument {key!r}") from exc

        return validated

    def execute_tool(self, name: str, arguments: dict[str, object]) -> object:
        """Validate arguments and execute a registered tool once."""
        validated = self.validate_tool_args(name, arguments)
        func = self._tools[name]

        if (
            inspect.iscoroutinefunction(func)
            or inspect.isgeneratorfunction(func)
            or inspect.isasyncgenfunction(func)
        ):
            raise TypeError(f"Tool {name!r} cannot be async or a generator")

        return func(**validated)
