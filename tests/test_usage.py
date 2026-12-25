from agent_runtime.usage import TokenUsage


def test_payment_usage_includes_both_replies() -> None:
    lookup = TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110)
    answer = TokenUsage(input_tokens=150, output_tokens=5, total_tokens=155)

    assert lookup.add(answer) == TokenUsage(250, 15, 265)


def test_payment_usage_preserves_reported_totals() -> None:
    lookup = TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110)
    answer = TokenUsage(input_tokens=150, output_tokens=5, total_tokens=162)

    assert lookup.add(answer) == TokenUsage(250, 15, 272)
