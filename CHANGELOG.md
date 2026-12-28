# Changelog

## 0.6.0

### Added

- **Run history**: `catena.store.RunStore().record()` keeps every chain run,
  step and model call (status, timing, tokens, cost; never prompts or
  replies) in a local SQLite file, with `summary()`, `runs()`, `run()` and
  `costs(by=...)` to read it back. Nested runs keep their parent.
- **`catena dashboard`**: a local web page over the run store: spend, runs,
  calls and failure rate; spend per day, by model and by chain; recent runs
  with each run's steps and model calls. Standard library only, works
  offline, light and dark. Listens on 127.0.0.1 and reads the store
  read-only.
- **`catena` command**: `catena dashboard`, `catena runs` and `catena costs`.
- **Run events**: `catena.events.add_listener()` for your own listeners on
  run start and end, step end and model call end.
- **`iter_parallel`**: yields `(index, result)` as runs finish, buffering at
  most `max_concurrency` results, so memory stays flat however many inputs.
- **`client=`** on the OpenAI and Anthropic providers: bring your own SDK
  client, for Azure OpenAI or custom timeouts, retries and HTTP settings.

### Changed

- `map_parallel` runs a fixed pool of workers that read inputs as they free
  up, instead of a task per input. Inputs can be any iterable or async
  iterable. It still returns every result in a list; use `iter_parallel` for
  jobs too large to hold in memory.

### Fixed

- A model call cut off by a timeout or cancellation now counts towards
  budgets and appears in the run history. The provider reports no usage for
  it, so its prompt and any text already streamed are charged as an estimate.
  Before, a step that kept timing out could spend past its budget.

## 0.5.0

### Added

- **`python -m catena.smoke`**: checks a plain call, a chain, a tool loop,
  structured output, streaming, prompt caching and cost tracking (and with
  `--batch`, a batch job) against the real APIs with your keys, under a
  spending cap, and prints PASS / WARN / FAIL with what each check cost.
- **Batch processing**: `provider.complete_batch(requests, ...)` runs many
  requests through Anthropic's Message Batches or OpenAI's Batch API at half
  price, returning responses in order (with `BatchItemError` for requests that
  failed) and batch-discounted cost. `submit_batch()` / `batch_results()` to
  collect later.
- **OpenTelemetry tracing**: `catena.telemetry.instrument()` records a span
  per chain run, step, model call and tool call, with GenAI semantic
  convention attributes (model, provider, tokens, cache tokens, finish
  reason) plus `catena.cost_usd`. Prompts and replies are never recorded.
  Install with `pip install "catena-ai[otel]"`.
- **Spending caps**: `chain.run(..., max_cost_usd=)`, `run_tools(...,
  max_cost_usd=)`, `map_parallel(..., max_cost_usd=)` (shared by all runs) and
  `with budget(...)`. Every model call is checked against the budgets in force
  before it starts and charged after; once spent, the next call raises
  `BudgetExceededError`, which steps don't retry.
- **Prompt caching for Anthropic**: `providers.anthropic(prompt_cache=True)` (or
  `"1h"`, or `prompt_cache=` per call) caches the tools, system prompt and
  conversation so later calls in a chain or tool loop reread them at a tenth of
  the input price or less.
- **Cache-aware usage and cost**: `Usage` gains `cache_read_tokens` and
  `cache_write_tokens`, filled in by the Anthropic and OpenAI providers, and
  cost prices cache reads, cache writes (including 1-hour / 24-hour retention)
  and long-context surcharges.
- **Documentation site** (`docs/`, built with Zensical): guides for every
  feature plus an API reference generated from the docstrings. Build it with
  `pip install -e ".[docs]"` and `zensical serve`.
- Prices for current OpenAI models (GPT-6.2 Astra and Sol, GPT-6.1, GPT-6,
  GPT-5.x, GPT-4.1, o-series). `set_price()` takes cache rates;
  `catena.models.price_for()` and `ModelPrice` describe a model's full price.

### Changed (may affect existing code)

- **Python 3.11 or newer is required.** Python 3.10 reached end of life in
  October 2026. The `llm` and `docs` extras no longer need a Python-version
  marker, and `Role` is now a `StrEnum`, so `str(Role.USER)` is `"user"`.
- Minimum SDK versions are now `openai>=1.55.3` and `anthropic>=0.64.0`. The
  old minimums (1.0.0 and 0.18.0) crash on startup with current `httpx`, and
  lack APIs Catena now uses (`max_completion_tokens`, Message Batches, the
  1-hour cache-write breakdown).
- The OpenAI provider defaults to `gpt-6.2-sol` (was `gpt-4o`).
- `max_tokens` goes to OpenAI as `max_completion_tokens`; reasoning models
  reject `max_tokens`. Servers set with `base_url` (Ollama, vLLM) still get
  `max_tokens`.
- `Usage.input_tokens` from the Anthropic provider now counts the whole prompt,
  cached parts included (Anthropic reports only the uncached remainder).
- `PRICING` values are `ModelPrice` objects instead of `(input, output)` tuples.
- `@chain.step()` returns the function unchanged (it used to replace a plain
  function with a coroutine wrapper). Steps now reject `timeout <= 0` and a
  negative `retry_delay`.
- Tool errors sent back to the model name the exception type
  (`Error: KeyError: 'x'` instead of `Error: 'x'`).
- The Anthropic provider raises `ValueError` when there is no user message,
  instead of sending an invented "Hello".

### Fixed

- `@chain.step()` used `asyncio.iscoroutinefunction`, which is deprecated in
  Python 3.14 and removed in 3.16, where every chain would have broken. Steps
  are now detected by what they return, so `functools.partial` and callable
  objects work as async steps too.
- `MemoryCache` stored the response it returned, so a caller changing that
  response (or its tool-call arguments) changed what later hits returned.
- An assistant turn with no text and no tool calls (a refusal, or a reply cut
  off while thinking) was sent to Anthropic as empty content, which the API
  rejects; such turns are now skipped.
- Models missing from the price table cost $0 silently, which also meant
  spending caps could never stop them; Catena now logs a warning once per
  model. Added prices for Claude Opus 4.5 and Sonnet 4.5.
- Cost could count negative uncached tokens if a provider reported more
  cached tokens than prompt tokens.
- OpenAI refusals were dropped; they are now in `response.metadata["refusal"]`.
- A tool whose normal output started with "Error: " was traced as failed.
- CI and release workflows used GitHub Actions versions on the deprecated
  Node.js 20 runtime; CI now also tests Python 3.14.


## 0.4.0

### Added

- **Any model through `llm`**: `providers.llm("model-id")` runs Catena on every
  model the [`llm`](https://llm.datasette.io) library can reach. Install with
  `pip install "catena-ai[llm]"` (Python 3.11+).
- **Tool loop**: `provider.run_tools(messages, tools=[...])` calls the model,
  runs the tools it asks for, and repeats until it answers.
- **Better tool schemas**: `@tool` describes lists, dicts, optionals, `Literal`,
  `Enum` and Pydantic models to the model, takes argument descriptions from
  the docstring's `Args:` section, and converts the model's JSON arguments to
  the annotated types before calling your function.
- **Observers**: `chain.observe(TraceCollector())` or `ConsoleObserver()` records
  every run, with the time, tokens and cost of each step.
- **Persistent cache**: `SQLiteCache("file.db")` keeps answers between runs.
  `provider.cached(cache)` attaches any cache.
- **Streaming**: `stream()` accepts `tools=`, and its final chunk carries the
  complete reply as `chunk.response`.
- **Structured output** accepts `RootModel` schemas (for example a bare list).
- `set_price()` to add or correct a model's price; `Context.add_response()` and
  `Context.text`; `map_parallel(..., return_exceptions=True)`; reusable steps
  with `@step` and `chain.add_step()`; `retry_on=` to choose which errors a step
  retries.

### Changed (may affect existing code)

- `retries` now means tries *after* the first failure. `retries=0` runs a step
  once (it used to never run it), and the default of 3 allows 4 attempts.
- Steps no longer retry errors a retry cannot fix: a bad API key or invalid
  request (HTTP 4xx other than 408/409/429), `StructuredOutputError` and
  `ToolLoopError`. Pass `retry_on=lambda error: True` for the old behavior.
- `temperature` is sent only when you pass it (it used to default to 0.7).
  Current Claude models and OpenAI reasoning models reject it.
- `Chain.run(input, context=ctx)` adds `input` to the context instead of
  ignoring it. `chain1 >> chain2` keeps the hooks of both chains.
- `Chain.on()` raises on an unknown event name instead of ignoring the hook.
- `Context.clone()` copies messages, so a step editing a message no longer
  changes the caller's copy.
- Provider classes are imported from `catena.providers`
  (`from catena.providers import OpenAIProvider`); the modules
  `catena.providers.openai` and `catena.providers.anthropic` are gone.
- Trace `usage` per step is what that step added, not the running total.
- The unused `cache=` option of `chain.step()` is removed.

### Fixed

- `providers.openai()` and `providers.anthropic()` failed when called a second
  time in one process.
- Sending tool results back to OpenAI or Anthropic produced requests the APIs
  reject; tool round trips now use each API's own format.
- `system=` only worked on the Anthropic provider; it now works on all three.
- The cache returned the same answer for requests that differed only in system
  prompt, schema or provider options, and ignored a per-call `ttl`.
- `MemoryCache` evicted the oldest entry rather than the least recently used.
- A failed attempt's messages leaked into the retry.
- Prices added to `PRICING` after import were ignored.

## 0.3.0

- Structured output (`complete_structured`), streaming, tool calling, and the
  OpenAI and Anthropic providers.
