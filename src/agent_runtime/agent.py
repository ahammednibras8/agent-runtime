import asyncio
import inspect
import sys
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing, nullcontext
from dataclasses import dataclass, field

from pydantic import BaseModel, TypeAdapter, ValidationError

from agent_runtime.checkpoint_codec import decode_history, encode_history
from agent_runtime.checkpoints import (
    CheckpointConfig,
    load_checkpoint,
    reserve_run_id,
    save_checkpoint,
)
from agent_runtime.errors import RunTimeoutError, ToolCallLimitError
from agent_runtime.messages import (
    ConversationItem,
    Message,
    Role,
    ToolCall,
    ToolResult,
)
from agent_runtime.models import (
    AsyncModel,
    AsyncStreamingModel,
    AsyncToolAwareModel,
    Model,
    ToolAwareModel,
)
from agent_runtime.providers._json import decode_json
from agent_runtime.usage import TokenUsage

_UNKNOWN_USAGE = TokenUsage(None, None, None)


@dataclass(frozen=True)
class RunResult:
    """Represent one completed run and its full transcript."""

    output: str
    messages: tuple[ConversationItem, ...]
    usage: TokenUsage = field(default=_UNKNOWN_USAGE, kw_only=True)

    def parse_output[T: BaseModel](self, output_type: type[T]) -> T:
        """Validate the final reply against a Pydantic model."""
        data = decode_json(self.output)
        return output_type.model_validate(data, strict=True)


def _validate_system_position(history: Sequence[ConversationItem]) -> None:
    for index, message in enumerate(history):
        if isinstance(message, Message) and message.role is Role.SYSTEM and index != 0:
            raise ValueError("History supports only one leading system message")


def _prepare_inputs(
    prompt: str,
    message_history: Sequence[ConversationItem] | None,
    system_prompt: str | None,
) -> tuple[ConversationItem, ...]:
    """Validate history and build the initial model request."""
    history = () if message_history is None else tuple(message_history)

    _validate_system_position(history)

    if history and isinstance(history[0], Message) and history[0].role is Role.SYSTEM:
        if system_prompt is not None and history[0].content != system_prompt:
            raise ValueError("History system prompt conflicts with Agent system prompt")
    elif system_prompt is not None:
        history = (Message(role=Role.SYSTEM, content=system_prompt),) + history

    return history + (Message(role=Role.USER, content=prompt),)


def _finish_run(
    inputs: tuple[ConversationItem, ...],
    response: Message,
    *,
    first_reply: int,
) -> RunResult:
    """Count only model replies generated during this run."""
    if response.role is not Role.ASSISTANT:
        raise ValueError(f"Expected an assistant reply, got {response.role!r}")

    messages = inputs + (response,)
    usage = TokenUsage(0, 0, 0)
    for item in messages[first_reply:]:
        if isinstance(item, ToolResult):
            continue
        if item.usage is None:
            usage = _UNKNOWN_USAGE
            break
        usage = usage.add(item.usage)

    return RunResult(output=response.content, messages=messages, usage=usage)


class _ToolRegistry:
    def __init__(self) -> None:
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


class Agent(_ToolRegistry):
    """Run a synchronous model with bounded, sequential tool execution."""

    def __init__(self, model: Model, *, system_prompt: str | None = None) -> None:
        self._model = model
        self._system_prompt = system_prompt
        super().__init__()

    def run(
        self,
        prompt: str,
        *,
        message_history: Sequence[ConversationItem] | None = None,
        max_tool_calls: int = 10,
        checkpoint: CheckpointConfig | None = None,
    ) -> RunResult:
        """Run until the model answers, allowing up to max_tool_calls executions.

        A further tool request raises ToolCallLimitError before execution.
        Tool errors propagate without retrying, even if the tool already had
        side effects.
        """
        if type(max_tool_calls) is not int or max_tool_calls < 0:
            raise ValueError("max_tool_calls must be a non-negative integer")

        inputs = _prepare_inputs(prompt, message_history, self._system_prompt)

        if checkpoint is not None:
            reserve_run_id(checkpoint.conn, checkpoint.run_id)

        return self._run(inputs, max_tool_calls, checkpoint, tool_calls=0)

    def resume(
        self, checkpoint: CheckpointConfig, *, max_tool_calls: int = 10
    ) -> RunResult:
        """Continue a saved run. Usage covers only new model replies."""
        if type(max_tool_calls) is not int or max_tool_calls < 0:
            raise ValueError("max_tool_calls must be a non-negative integer")

        if checkpoint.conn.in_transaction:
            raise ValueError("checkpoint connection must be idle")

        saved = load_checkpoint(checkpoint.conn, checkpoint.run_id)
        if saved is None:
            raise ValueError("Checkpoint not found")

        step, state = saved
        inputs = decode_history(state)
        _validate_system_position(inputs)
        if type(step) is not int or step < 1 or len(inputs) < 2 * step + 1:
            raise ValueError("Invalid checkpoint step")

        start = len(inputs) - 2 * step
        prompt = inputs[start - 1]
        if not isinstance(prompt, Message) or prompt.role is not Role.USER:
            raise ValueError("Missing checkpoint prompt")

        i = 0
        while i < len(inputs):
            call = inputs[i]
            if i < start and isinstance(call, Message):
                i += 1
                continue

            result = inputs[i + 1]
            if (
                not isinstance(call, ToolCall)
                or not isinstance(result, ToolResult)
                or call.call_id != result.call_id
            ):
                raise ValueError("Invalid checkpoint tool pair")
            i += 2

        return self._run(inputs, max_tool_calls, checkpoint, tool_calls=step)

    def _run(
        self,
        inputs: tuple[ConversationItem, ...],
        max_tool_calls: int,
        checkpoint: CheckpointConfig | None,
        *,
        tool_calls: int,
    ) -> RunResult:
        first_reply = len(inputs)

        while True:
            if self._tools and isinstance(self._model, ToolAwareModel):
                tools = {name: self.tool_schema(name) for name in self._tools}
                response = self._model.generate_with_tools(inputs, tools=tools)
            else:
                response = self._model.generate(inputs)

            if isinstance(response, ToolCall):
                if tool_calls >= max_tool_calls:
                    raise ToolCallLimitError("Maximum tool calls exceeded")

                result = self.execute_tool(response.name, response.arguments)
                tool_calls += 1

                tool_result = ToolResult(
                    call_id=response.call_id,
                    result=result,
                )

                inputs = inputs + (response, tool_result)

                if checkpoint is not None:
                    save_checkpoint(
                        checkpoint.conn,
                        checkpoint.run_id,
                        tool_calls,
                        encode_history(inputs),
                    )

                continue

            return _finish_run(inputs, response, first_reply=first_reply)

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


class AsyncAgent(_ToolRegistry):
    """Run an asynchronous model with bounded, sequential tool execution."""

    def __init__(
        self,
        model: AsyncModel,
        *,
        system_prompt: str | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        if max_concurrency is not None and (
            type(max_concurrency) is not int or max_concurrency < 1
        ):
            raise ValueError("max_concurrency must be a positive integer or None")

        self._model = model
        self._system_prompt = system_prompt
        self._semaphore = (
            asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        )
        super().__init__()

    def tool[F: Callable[..., object]](self, func: F) -> F:
        """Register a coroutine function by name."""
        if not inspect.iscoroutinefunction(func):
            raise TypeError("AsyncAgent tools must be coroutine functions")
        return super().tool(func)

    async def execute_tool(self, name: str, arguments: dict[str, object]) -> object:
        """Validate arguments and await a registered tool once."""
        validated = self.validate_tool_args(name, arguments)
        func = self._tools[name]

        if not inspect.iscoroutinefunction(func):
            raise TypeError(f"Tool {name!r} must be a coroutine function")

        return await func(**validated)

    async def stream(
        self,
        prompt: str,
        *,
        message_history: Sequence[ConversationItem] | None = None,
    ) -> AsyncGenerator[str]:
        """Yield text pieces from one model request."""
        model = self._model
        if not isinstance(model, AsyncStreamingModel):
            raise RuntimeError("This model does not support text streaming")

        inputs = _prepare_inputs(prompt, message_history, self._system_prompt)
        slot = self._semaphore if self._semaphore is not None else nullcontext()
        async with slot, aclosing(model.stream_async(inputs)) as stream:
            async for piece in stream:
                yield piece

    async def run(
        self,
        prompt: str,
        *,
        message_history: Sequence[ConversationItem] | None = None,
        max_tool_calls: int = 10,
        timeout: float | None = None,
    ) -> RunResult:
        """Share one timeout in seconds across queueing, model requests and tools."""
        if type(max_tool_calls) is not int or max_tool_calls < 0:
            raise ValueError("max_tool_calls must be a non-negative integer")

        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 < timeout <= sys.float_info.max
        ):
            raise ValueError(
                "timeout must be a positive number up to sys.float_info.max or None"
            )

        inputs = _prepare_inputs(prompt, message_history, self._system_prompt)

        deadline = asyncio.timeout(timeout)
        inner_timeout = False
        try:
            async with deadline:
                try:
                    if self._semaphore is None:
                        return await self._run(inputs, max_tool_calls)

                    async with self._semaphore:
                        return await self._run(inputs, max_tool_calls)
                except TimeoutError:
                    # A tool can time out even during cancellation cleanup.
                    inner_timeout = True
                    raise
        except TimeoutError as exc:
            if inner_timeout or not deadline.expired():
                raise
            raise RunTimeoutError("Run deadline exceeded") from exc

    async def _run(
        self,
        inputs: tuple[ConversationItem, ...],
        max_tool_calls: int,
    ) -> RunResult:
        model = self._model
        first_reply = len(inputs)

        if not self._tools or not isinstance(model, AsyncToolAwareModel):
            response = await model.generate_async(inputs)
            if isinstance(response, ToolCall):
                raise RuntimeError("This model request does not support tool calls")
            return _finish_run(inputs, response, first_reply=first_reply)

        tool_calls = 0
        while True:
            tools = {name: self.tool_schema(name) for name in self._tools}
            response = await model.generate_with_tools_async(inputs, tools=tools)
            if isinstance(response, Message):
                return _finish_run(inputs, response, first_reply=first_reply)

            if tool_calls >= max_tool_calls:
                raise ToolCallLimitError("Maximum tool calls exceeded")

            result = await self.execute_tool(response.name, response.arguments)
            tool_calls += 1
            tool_result = ToolResult(call_id=response.call_id, result=result)
            inputs = inputs + (response, tool_result)
