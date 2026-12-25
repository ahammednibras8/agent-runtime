from dataclasses import dataclass


def _add_counts(first: int | None, second: int | None) -> int | None:
    if first is None or second is None:
        return None
    return first + second


@dataclass(frozen=True)
class TokenUsage:
    """Each count is None if any reply omitted that count."""

    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None

    def add(self, other: "TokenUsage") -> "TokenUsage":
        """Combine two reports without changing either one."""
        return TokenUsage(
            input_tokens=_add_counts(self.input_tokens, other.input_tokens),
            output_tokens=_add_counts(self.output_tokens, other.output_tokens),
            total_tokens=_add_counts(self.total_tokens, other.total_tokens),
        )
