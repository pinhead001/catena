# Design notes

Why Catena is built the way it is, what each choice costs, and where it falls short.

## Steps are plain async functions

A chain is a list of functions that take a `Context` and return one. There are no prompt templates, agent classes or graph language, so a step can use any Python code and be tested by calling it.

**The cost:** a chain runs its steps in order. Branching and loops are ordinary Python inside a step, so Catena can't draw or resume them.

Each attempt at a step gets its own copy of the context. If a step adds a message and then fails, the retry starts clean instead of sending that message twice.

## Spending caps are checked before a call, charged after

A call's cost is only known once the reply arrives. Catena checks the budget before each call and charges it afterwards; once the budget is spent, the next call raises `BudgetExceededError`.

**The cost:** a budget can be overrun by the calls already under way, at most one per concurrent run. Reserving an estimated cost up front would be stricter, but it would refuse calls that would have fitted.

Budgets live in a `ContextVar`, so they reach every call made inside a block, including calls in other tasks, without being passed around. Steps never retry `BudgetExceededError`, because trying again can only spend more.

A call cut off by a timeout or cancellation never reports its usage, but the provider may still bill for it. Catena charges an estimate, at four characters per token, for the prompt and any text already streamed, and marks the call as estimated in the run history.

**Known gap:** that estimate leaves out a reply the model was still writing, including its thinking, because nothing says how long it was. A stream the caller stops reading early is not charged at all.

## Metering wraps every provider automatically

`Provider.__init_subclass__` wraps `complete()` and `stream()` when a provider class is defined. A custom provider gets budgets, tracing and run history without its author doing anything, and can't forget to.

**The cost:** it is less obvious than a decorator. A provider that calls another one also has to be charged only once, which takes a guard flag.

Responses served from Catena's own cache skip metering: they cost nothing, and they don't appear as model calls in the run history.

## Parallel runs use a fixed set of workers

The simple approach, a task per input behind a semaphore, creates every task before the first one finishes. Instead, `max_concurrency` workers each take the next input when they are free, and finished results wait in a queue of the same size. If the consumer is slow, the queue fills and the workers pause.

Peak Python memory for a chain that does nothing, with 10 workers:

| Approach | 10,000 inputs | 100,000 inputs |
| --- | --- | --- |
| `iter_parallel` | 0.1 MB | 0.1 MB |
| `map_parallel` | 5.9 MB | 61 MB |
| A task per input | 15 MB | 146 MB |

`iter_parallel` stays flat because it hands each result over and forgets it. `map_parallel` returns a list in input order, so it has to keep every result. These are single runs measured with `tracemalloc`; real contexts are larger.

## Run history is a listener, not part of the chain

Chains and providers report events, and `RunStore` is one listener that writes them to SQLite. An error in a listener is logged and never reaches your run.

**The cost:** listeners run inline, so each event is a small SQLite write on the event loop. That is minor next to a model call that takes seconds, but it would matter for very fast steps.

The store has no columns for prompts or replies. It does keep error messages, and a provider's error can quote part of your input.

## The dashboard has no dependencies

It is Python's `http.server`, one HTML page, one stylesheet and one script, with charts drawn as SVG. It works offline and adds nothing to install.

It has no login, so it relies on being local:

- It listens on 127.0.0.1 and rejects requests whose `Host` is not a local name. Without that check, a website could point its own domain at your machine and read your data (DNS rebinding).
- It opens the store read-only.
- It inserts names as text, never as HTML, and a content security policy blocks inline scripts.

`--host 0.0.0.0` gives up the first protection, so the command prints a warning.

## What Catena is not for

- **Long-running or resumable workflows:** state lives in memory, and a crashed run starts again.
- **Monitoring a team's production traffic:** the run store is one file on one machine. Use the [OpenTelemetry export](guide/observability.md) with a tracing service instead.
