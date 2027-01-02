# Token usage and cost

A run can make several model requests. `result.usage` adds the counts the provider reports for each reply in that run, including replies that request tools. Executing a Python function locally adds no model tokens.

## Read token usage for one run

Run this example offline. The first reply asks for a stock count and reports 110 tokens. The final answer reports 155.

```python
from agent_runtime import Agent
from agent_runtime.messages import Message, Role, ToolCall, ToolResult
from agent_runtime.usage import TokenUsage


class StockModel:
    def generate(self, messages):
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Message(
                Role.ASSISTANT,
                f"{last.result} in stock.",
                usage=TokenUsage(150, 5, 155),
            )
        return ToolCall(
            "stock-1", "stock", {"sku": "A12"}, usage=TokenUsage(100, 10, 110)
        )


agent = Agent(StockModel())


@agent.tool
def stock(sku: str) -> int:
    return {"A12": 7}[sku]


result = agent.run("How many A12s do we have?")
print(result.output)
print(result.usage)
```

```text
7 in stock.
TokenUsage(input_tokens=250, output_tokens=15, total_tokens=265)
```

The same fields are available after `await agent.run(...)`. With either agent, the SDK adds input, output and total counts independently. A provider's total may include additional reasoning tokens.

## Estimate the cost of a run

Continue with the result above. These example rates are $2 per million input tokens and $8 per million output tokens. Supply your own rates in the same currency.

```python
from decimal import Decimal

cost = result.usage.estimate_cost(
    input_per_million=Decimal("2"),
    output_per_million=Decimal("8"),
)
print(cost)  # 0.00062
```

The estimate covers 250 input tokens ($0.00050) and 15 output tokens ($0.00012). Keep the decimal precision when adding up many small requests.

## Why a count or estimate is missing

| Provider report | SDK behavior |
| --- | --- |
| A count is zero | The SDK preserves zero. |
| A reply omits one count | That field is `None` for the run. Other counts can still be available. |
| A reply has no usage report | All three counts are `None` for the run. |
| Input or output is unknown | The cost estimate is `None`. |
| Total is unknown, but input and output are known | Both rates apply and an estimate is available. |
| Reported total differs from input plus output | The two rates cannot price every token reliably. The estimate is `None`. |

Check `cost is None` before displaying the amount. Negative or non-finite rates raise `ValueError`.

## History, retries and streaming

- Passing `message_history` or [resuming a run](recovery.md) preserves earlier usage reports in the transcript. Only new replies enter `result.usage`. The provider may count replayed history as new input.
- Retries can incur charges even when an earlier attempt returned no usage report. Discounts and provider-specific pricing also affect the final bill.
- `stream()` returns text only. Use `run()` when you need usage data.

[All guides](README.md) · [Async execution](async.md)
