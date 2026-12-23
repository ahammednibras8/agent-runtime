"""Errors raised when a run reaches an execution limit."""


class RunTimeoutError(TimeoutError):
    """The deadline set by AsyncAgent.run() expired."""


class ToolCallLimitError(RuntimeError):
    """The model requested another tool after reaching max_tool_calls."""
