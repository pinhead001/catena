# Observability

## Watching runs

Attach an observer with `chain.observe()`. It sees every run of the chain, failed ones included.

```python
from catena.middleware import ConsoleObserver

chain = Chain(name="my-chain")
chain.observe(ConsoleObserver(verbose=True))
```

```text
[catena] Starting chain: my-chain
[catena]   -> draft
[catena]   <- draft (2341ms, 1520 tokens, $0.0091)
[catena]   -> tighten
[catena]   <- tighten (1203ms, 1688 tokens, $0.0084)
[catena] Complete: 3208 tokens, $0.0175
```

Each step's tokens and cost are what that step added, not the running total.

## Collecting traces

`TraceCollector` keeps a trace of each run for export:

```python
from catena.middleware import TraceCollector

traces = chain.observe(TraceCollector())
await chain.run("Hello")
traces.to_dict()
```

```python
[{"chain": "my-chain", "duration_ms": 3544.2, "success": True,
  "total_tokens": 3208, "total_cost_usd": 0.0175,
  "steps": [{"name": "draft", "duration_ms": 2341.0, "success": True,
             "error": None, "tokens": 1520, "cost_usd": 0.0091}, ...]}]
```

Runs that overlap, such as under [`map_parallel`](parallel.md), each get their own trace. A trace's total covers only what that run added, even when it continues an earlier context.

## Your own observer

Subclass [`Observer`](../reference/observe.md#catena.middleware.observe.Observer) to send runs to your own logging or metrics:

```python
from catena.middleware import Observer

class MetricsObserver(Observer):
    def on_chain_start(self, chain_name, ctx=None): ...
    def on_step_start(self, step_name): ...
    def on_step_end(self, step_name, ctx, duration): ...
    def on_step_error(self, step_name, error): ...
    def on_chain_end(self, ctx): ...
```

Or subclass `TraceCollector` and override `_report_step` and `_report_chain` to get finished traces with per-step usage worked out for you.

## Hooks

For a one-off callback, hook an event directly:

```python
@chain.on("on_error")  # also "before_step", "after_step"
def alert(name, error, ctx):
    print(f"{name} failed: {error}")
```
