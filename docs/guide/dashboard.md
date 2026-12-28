# Run history and dashboard

`RunStore` keeps a record of every chain run, step and model call in a local
SQLite file. `catena dashboard` shows it in your browser: spend per day, spend
by model and by chain, failure rate, and each run's steps and calls.

```python
from catena.store import RunStore

RunStore().record()  # from now on, everything goes to .catena/runs.db
```

Then, from the same directory:

```console
$ catena dashboard --open
Catena dashboard: http://127.0.0.1:8321  (reading .catena/runs.db; Ctrl+C to stop)
```

![The dashboard, showing demo data](../assets/dashboard.png)

The store keeps names, timing, status, token counts, cost and error messages.
It has no place for prompts or replies, but a provider's error message can
quote part of your input.

## What gets recorded

- **Runs**: each `chain.run()`, with its status, error, tokens and cost. A
  chain run from inside another chain's step is recorded as a nested run under
  its parent; the dashboard lists top-level runs and links to the nested ones.
- **Steps**: each step's name, duration, status and what it cost.
- **Model calls**: every `complete()`, `stream()` and batch result, inside a
  chain or not, with model, provider, tokens (cached ones too) and cost.

Totals come from the model calls, so calls you make outside any chain count
toward spend too.

## From the terminal

```console
$ catena runs --days 1
started              status  chain           time  tokens     cost  id
-------------------  ------  ------------  ------  ------  -------  ------------
2026-12-08 06:29:59  ok      triage-email   2.60s   7,872  $0.0134  845c897a61fe
...

$ catena costs --by model
model              calls      input   output    cost
-----------------  -----  ---------  -------  ------
claude-opus-5-5      352  1,098,340  277,388  $11.04
...
Total $16.52 over 788 calls (last 30 days)
```

`catena runs --failed` lists only failures; `catena costs --by` takes `model`,
`provider`, `chain` or `day`. Every command takes `--db` for another store.

## From Python

```python
store = RunStore(read_only=True)
store.summary(since=time.time() - 86_400)  # spend, runs, calls, error rate
store.costs(by="chain")
store.runs(limit=20, status="error")
store.run(run_id)  # with its steps, calls and nested runs
```

Use `with RunStore("runs.db"):` to record only inside a block, and
`store.clear()` to start over.

## Your own listeners

The store is one listener on Catena's run events. Anything with
`on_run_start`, `on_run_end`, `on_step_end` and `on_call_end` methods can
listen too, for example to send runs to your own database:

```python
from catena import events


class Printer:
    def on_run_start(self, run): ...
    def on_run_end(self, run):
        print(run.chain, run.status, run.usage.cost_usd)

    def on_step_end(self, step): ...
    def on_call_end(self, call): ...


events.add_listener(Printer())
```

A listener that raises is logged and skipped; it never breaks a run.

## Security

The dashboard listens on 127.0.0.1 and answers only requests addressed to
this machine by a local name, so a web page you visit can't read it. It opens
the store read-only. `--host 0.0.0.0` makes it reachable from other machines,
with no login: only do that on a network you trust.
