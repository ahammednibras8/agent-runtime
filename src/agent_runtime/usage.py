from dataclasses import dataclass
from decimal import Decimal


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

    def estimate_cost(
        self, *, input_per_million: Decimal, output_per_million: Decimal
    ) -> Decimal | None:
        """Estimate cost using two rates in the same currency per million tokens."""
        for rate in (input_per_million, output_per_million):
            if not rate.is_finite() or rate < 0:
                raise ValueError("Token rates must be finite and non-negative")

        if self.input_tokens is None or self.output_tokens is None:
            return None

        priced_tokens = self.input_tokens + self.output_tokens
        if self.total_tokens is not None and self.total_tokens != priced_tokens:
            return None

        return (
            self.input_tokens * input_per_million
            + self.output_tokens * output_per_million
        ) / 1_000_000
