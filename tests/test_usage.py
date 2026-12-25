import pytest

from agent_runtime.providers._usage import read_usage
from agent_runtime.usage import TokenUsage


def test_payment_usage_includes_both_replies() -> None:
    lookup = TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110)
    answer = TokenUsage(input_tokens=150, output_tokens=5, total_tokens=155)

    assert lookup.add(answer) == TokenUsage(250, 15, 265)


def test_payment_usage_preserves_reported_totals() -> None:
    lookup = TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110)
    answer = TokenUsage(input_tokens=150, output_tokens=5, total_tokens=162)

    assert lookup.add(answer) == TokenUsage(250, 15, 272)


def test_missing_output_only_affects_output() -> None:
    lookup = TokenUsage(100, 10, 110)
    answer = TokenUsage(150, None, 155)

    assert lookup.add(answer) == TokenUsage(250, None, 265)


def test_missing_report_leaves_all_counts_unknown() -> None:
    lookup = TokenUsage(None, None, None)
    answer = TokenUsage(150, 5, 155)

    assert lookup.add(answer) == TokenUsage(None, None, None)


def test_reported_zero_counts_are_known() -> None:
    lookup = TokenUsage(100, 10, 110)
    answer = TokenUsage(0, 0, 0)

    assert lookup.add(answer) == TokenUsage(100, 10, 110)


@pytest.mark.parametrize("value", [True, False, -1, 5.0, "5", None, [], {}])
def test_unusable_output_count_keeps_other_payment_counts(value: object) -> None:
    lookup = TokenUsage(100, 10, 110)
    answer = read_usage(input_tokens=150, output_tokens=value, total_tokens=155)

    assert answer == TokenUsage(150, None, 155)
    assert lookup.add(answer) == TokenUsage(250, None, 265)


def test_read_usage_preserves_zero_and_independent_total() -> None:
    answer = read_usage(input_tokens=150, output_tokens=0, total_tokens=157)

    assert answer == TokenUsage(150, 0, 157)
