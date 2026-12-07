# Batch processing

When answers can wait, send requests as a batch job: Anthropic and OpenAI run them at **half the price**, usually within an hour and always within 24 hours.

```python
from catena import Message, providers

provider = providers.anthropic()
responses = await provider.complete_batch(
    [[Message.user(f"Summarize in two sentences:\n\n{doc}")] for doc in documents],
    system="You write crisp summaries.",
    max_tokens=500,
)

for doc, response in zip(documents, responses):
    print(response.content)
print(f"${sum(r.usage.cost_usd for r in responses):.2f}")  # already halved
```

- Each item is a conversation (a list of messages); keyword arguments (`model`, `system`, `max_tokens`, `tools`, `prompt_cache`, ...) apply to all of them, exactly as for `complete()`.
- Results come back in the order of the requests, with batch-discounted cost.
- `complete_batch()` waits, checking every `poll_interval` seconds (default 30).

## When a request fails

A request that got no answer has a [`BatchItemError`](../reference/batch.md#catena.batch.BatchItemError) in its place, so the rest are kept:

```python
from catena.batch import BatchItemError

failed = [r for r in responses if isinstance(r, BatchItemError)]
retry = [requests[e.index] for e in failed if e.retryable]
```

`kind` is `"errored"`, `"canceled"` or `"expired"`; `retryable` is False for a request the API rejected as invalid.

## Not waiting

Start a batch and collect it later, even from another process:

```python
batch_id = await provider.submit_batch(requests, max_tokens=500)
...
responses = await provider.batch_results(batch_id)
```

Or give `complete_batch()` a `timeout` in seconds: when it runs out, [`BatchNotFinishedError`](../reference/batch.md#catena.batch.BatchNotFinishedError) is raised with the `batch_id`, and the batch keeps running.

## Batches or `map_parallel`?

| | `complete_batch` | [`map_parallel`](parallel.md) |
|---|---|---|
| Price | Half | Full |
| Answers | Within 24 hours | Right away |
| Runs | One model call per request | Whole chains: several steps, tools, your own code between calls |

A batch holds single model calls, so it can't run a multi-step chain. For a pipeline, batch each stage: send every document's first call as one batch, then the follow-ups as the next.

Batches are available on the OpenAI and Anthropic providers. Spending [caps](cost-tracking.md#spending-caps) apply: a spent budget stops a batch from being submitted, and the batch's cost is charged when its results arrive.
