from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by a provider"""

    input_tokens: int
    output_tokens: int
    total_tokens: int

    def add(self, other: "TokenUsage") -> "TokenUsage":
        """Combine two reports without changing either one."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )
