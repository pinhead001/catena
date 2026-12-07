# Cost tracking

Every [`Response`](../reference/models.md#catena.models.Response) carries a [`Usage`](../reference/models.md#catena.models.Usage):

| Field | Meaning |
|---|---|
| `input_tokens` | The whole prompt, cached parts included |
| `output_tokens` | The reply, thinking included |
| `cache_read_tokens` | Part of the prompt reread from the provider's [cache](caching.md#prompt-caching) |
| `cache_write_tokens` | Part of the prompt written to it |
| `cost_usd` | What the call cost |
| `total_tokens` | `input_tokens + output_tokens` |

`ctx.add_response()` adds each call's usage to `ctx.usage`, so `result.usage` after a chain run is the total. Usages add and subtract: `run_a.usage + run_b.usage`.

## Spending caps

Cap what a run may spend with `max_cost_usd`:

```python
result = await chain.run("Research this topic", max_cost_usd=0.50)
run = await provider.run_tools(messages, tools=[search], max_cost_usd=0.20)
results = await map_parallel(chain, documents, max_cost_usd=5.00)  # all runs together
```

Or cap everything inside a block, and see what it spent:

```python
from catena import budget

with budget(2.00) as spend:
    await chain.run("...")
    await other_chain.run("...")
print(f"${spend.spent_usd:.4f} of ${spend.max_cost_usd:.2f}")
```

Every model call through a Catena provider is checked against the budget before it starts and charged to it after: steps, retries, tool loops, structured-output retries and streams alike. Once the budget is spent, the next call raises [`BudgetExceededError`](../reference/budget.md#catena.budget.BudgetExceededError) instead of running, and a chain step does not retry it.

- The error says how much was spent (`error.budget.spent_usd`). From `chain.run`, `error.context` is the context as the last completed step left it; from `run_tools`, `error.messages` is the conversation so far.
- A call's cost is only known once it finishes, so a run can go over by the cost of one call; under `map_parallel`, by one call per run in flight.
- Budgets nest: a call is charged to every enclosing budget, and whichever runs out first stops it.
- Cache hits are free and are never refused.
- Costs come from Catena's [price table](#how-cost-is-worked-out); a model that isn't in it costs $0 and is never stopped. Catena logs a warning the first time it sees such a model; add its price with `set_price()`.

Custom providers are metered too: subclass `Provider` and implement `complete()` and `stream()` as usual.

## How cost is worked out

Catena prices each call from its token counts and a built-in table of current OpenAI and Anthropic prices:

- uncached prompt tokens at the input price;
- cache reads at the model's cache price;
- cache writes at 1.25x the input price, or 2x when kept for an hour (Anthropic `prompt_cache="1h"`) or 24 hours (OpenAI `prompt_cache_retention="24h"`);
- output at the output price;
- past a model's long-context threshold (272K prompt tokens on recent OpenAI models, 100K on Claude Haiku 5.5), the higher long-context rates for the whole call.

The table is checked by hand; prices change. A model that isn't in it is tracked at $0, which includes local models. Model ids are matched by name, so an entry for `my-model` also prices `my-model-2026-01-01`.

## Adding or correcting a price

```python
from catena.models import set_price

set_price("my-model", 0.50, 1.50)   # USD per million input / output tokens
set_price("my-model", 0.50, 1.50, cached_input_per_million=0.05)
```

For long-context tiers, add a [`ModelPrice`](../reference/models.md#catena.models.ModelPrice) to `catena.models.PRICING` directly. `catena.models.price_for("model-id")` shows which price a model id gets.
