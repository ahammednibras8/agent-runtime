from agent_runtime.usage import TokenUsage


def _read_count(value: object) -> int | None:
    if type(value) is not int or value < 0:
        return None
    return value


def read_usage(
    *, input_tokens: object, output_tokens: object, total_tokens: object
) -> TokenUsage:
    """Treat missing or malformed counts as unknown, field by field."""
    return TokenUsage(
        input_tokens=_read_count(input_tokens),
        output_tokens=_read_count(output_tokens),
        total_tokens=_read_count(total_tokens),
    )
