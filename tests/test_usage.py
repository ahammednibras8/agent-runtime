from decimal import Decimal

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


@pytest.mark.parametrize(
    ("input_rate", "output_rate", "expected"),
    [
        ("2", "8", "0.00062"),
        ("0.50", "1.25", "0.00014375"),
        ("0", "8", "0.00012"),
        ("2", "0", "0.00050"),
        ("0", "0", "0"),
    ],
)
def test_payment_cost(input_rate: str, output_rate: str, expected: str) -> None:
    usage = TokenUsage(250, 15, 265)

    estimate = usage.estimate_cost(
        input_per_million=Decimal(input_rate),
        output_per_million=Decimal(output_rate),
    )

    assert isinstance(estimate, Decimal)
    assert estimate == Decimal(expected)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (TokenUsage(0, 0, 0), Decimal("0")),
        (TokenUsage(250, 15, None), Decimal("0.00062")),
        (TokenUsage(None, 15, 265), None),
        (TokenUsage(250, None, 265), None),
        (TokenUsage(250, 15, 272), None),
    ],
)
def test_cost_from_reported_counts(usage: TokenUsage, expected: Decimal | None) -> None:
    estimate = usage.estimate_cost(
        input_per_million=Decimal("2"),
        output_per_million=Decimal("8"),
    )

    assert estimate == expected


@pytest.mark.parametrize("value", ["-1", "NaN", "Infinity", "-Infinity"])
def test_cost_rejects_invalid_rates(value: str) -> None:
    usage = TokenUsage(250, 15, 265)
    invalid = Decimal(value)

    with pytest.raises(ValueError):
        usage.estimate_cost(input_per_million=invalid, output_per_million=Decimal("8"))

    with pytest.raises(ValueError):
        usage.estimate_cost(input_per_million=Decimal("2"), output_per_million=invalid)
