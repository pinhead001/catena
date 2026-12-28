# Catena

**Lightweight AI agent orchestration for Python.**

Chain LLM calls together with automatic retries, caching, cost tracking, and parallel execution. Think "LangChain but actually simple."

**Documentation:** <https://pinhead001.github.io/catena/>

```python
from catena import Chain, Context
from catena import providers

provider = providers.openai()  # gpt-6.2-sol
chain = Chain()


@chain.step()
async def analyze(ctx: Context) -> Context:
    response = await provider.complete(ctx.messages)
    ctx.add_response(response)
    return ctx


result = await chain.run("Explain quantum computing")
print(result.text)
print(f"Cost: ${result.usage.cost_usd:.4f}")
```

## Features

- **Simple API** - Decorator-based chains, no complex abstractions
- **Multi-provider** - OpenAI and Anthropic built in, plus every model the [`llm`](https://llm.datasette.io) library supports
- **Cost tracking** - Know exactly what you're spending, and cap it
- **Caching** - Stop paying for repeated calls
- **Retries** - Built-in exponential backoff
- **Parallel execution** - Process many inputs concurrently, or as half-price batch jobs
- **Composable** - Chain chains together with `>>`
- **Observable** - Trace every step's time, tokens and cost; export to OpenTelemetry
- **Dashboard** - Keep a local history of runs and spend; browse it with `catena dashboard`
- **Tools** - Turn a function into a tool; one call runs the whole tool loop
- **Structured output** - Typed responses validated against a Pydantic model
- **Any model** - OpenAI, Anthropic, or anything with an `llm` plugin

![The Catena dashboard: spend per day, by model and by chain, and recent runs (demo data)](https://raw.githubusercontent.com/pinhead001/catena/HEAD/docs/assets/dashboard.png)

*`catena dashboard`, showing demo data. For how Catena works and why, see the [design notes](https://github.com/pinhead001/catena/blob/HEAD/docs/design.md).*

## Installation

```bash
pip install catena-ai

# With provider support
pip install "catena-ai[openai]"
pip install "catena-ai[anthropic]"
pip install "catena-ai[structured]"  # Pydantic, for structured output
pip install "catena-ai[llm]"         # any model with an `llm` plugin
pip install "catena-ai[otel]"        # OpenTelemetry tracing
pip install "catena-ai[all]"
```

Check everything works with your key (a few cents, capped at $1):

```bash
python -m catena.smoke
```

## Quick Start

### Basic Chain

```python
import asyncio
from catena import Chain, Context
from catena import providers


async def main():
    provider = providers.openai()
    chain = Chain()

    @chain.step(retries=3, timeout=30.0)
    async def generate(ctx: Context) -> Context:
        response = await provider.complete(ctx.messages)
        ctx.add_response(response)
        return ctx

    result = await chain.run("Hello, world!")
    print(result.text)


asyncio.run(main())
```

### Multi-Agent Pipeline

```python
# Chain composition with >>
researcher = Chain(name="research")
writer = Chain(name="write")
editor = Chain(name="edit")

# Each chain has its own steps...

# Compose into a pipeline
pipeline = researcher >> writer >> editor
result = await pipeline.run("Write about AI safety")
```

### Parallel Processing

```python
from catena.parallel import map_parallel

# Process 100 documents with 10 concurrent workers
results = await map_parallel(summarize_chain, documents, max_concurrency=10)

total_cost = sum(r.usage.cost_usd for r in results)
print(f"Processed {len(results)} docs for ${total_cost:.2f}")
```

One failed document raises and stops the rest. To keep what succeeded, ask for failures in place:

```python
results = await map_parallel(summarize_chain, documents, return_exceptions=True)
failed = [r for r in results if isinstance(r, Exception)]
```

Inputs can be any iterable or async iterable, read only as workers free up. For results as they finish, without holding them all, use `iter_parallel`:

```python
from catena.parallel import iter_parallel

async for index, result in iter_parallel(summarize_chain, read_rows("docs.csv")):
    save(index, result.text)
```

### Batch Processing

Thousands of requests at half price, when answers can wait (usually under an hour, at most 24):

```python
responses = await provider.complete_batch(
    [[Message.user(f"Summarize: {doc}")] for doc in documents],
    max_tokens=500,
)
```

Results come back in order with halved costs; a request that failed has a `BatchItemError` in its place. `submit_batch()` and `batch_results(batch_id)` start a batch and collect it later. Works with the OpenAI and Anthropic providers.

### Caching

```python
from catena.middleware import MemoryCache

cache = MemoryCache(max_size=1000, default_ttl=3600)
provider = providers.openai().cached(cache)

# First call hits API, second call is free
await chain.run("What is 2+2?")  # Costs $0.0001
await chain.run("What is 2+2?")  # Costs $0.0000

cache.hit_rate  # 0.5
```

A call is served from the cache only when everything that shapes the answer matches: messages, model, system prompt, tools, and options. Tool loops and structured output are cached too; streaming is not.

`MemoryCache` lasts as long as the process. To keep answers between runs (handy while developing: rerunning a script replays earlier answers instantly and for free), use a file:

```python
from catena.middleware import SQLiteCache

provider = providers.openai().cached(SQLiteCache(".catena-cache.db"))
```

### Prompt Caching

This is different from the caching above: the provider still answers, but rereads the parts of the prompt it has seen recently (tools, system prompt, earlier turns) at a fraction of the price. Chains, tool loops and structured-output retries resend the growing conversation on every call, so they benefit most.

OpenAI caches long prompts on its own. For Anthropic, turn it on:

```python
provider = providers.anthropic(prompt_cache=True)  # entries last 5 minutes from last use
provider = providers.anthropic(prompt_cache="1h")  # for gaps of 5 to 60 minutes
await provider.complete(messages, prompt_cache=False)  # or decide per call
```

Catena marks the end of the tools and system prompt, and the end of the latest turn, so each call rereads everything before it. Rereading costs a tenth of the input price or less; writing a new entry costs 1.25x (2x for `"1h"`). That pays off from the second call that shares a prefix. Prompts below the model's minimum (512 tokens on current Claude models) are not cached.

Usage shows what happened: `usage.input_tokens` is the whole prompt, and `usage.cache_read_tokens` / `usage.cache_write_tokens` are the parts read from and written to the cache. Cost accounts for both.

### Spending Caps

Stop a run before it spends more than you meant to:

```python
from catena import budget

result = await chain.run("Research this topic", max_cost_usd=0.50)
results = await map_parallel(chain, documents, max_cost_usd=5.00)  # all runs together

with budget(2.00) as spend:  # or cap a whole block
    await chain.run("...")
```

Every model call is checked before it starts; once the budget is spent the next call raises `BudgetExceededError` (not retried), carrying what was spent and the work so far. A run can go over by at most the cost of the call in flight.

### Cost Tracking

Every response carries its token counts and cost, and `ctx.add_response()` totals them across a chain. Prices for current OpenAI and Anthropic models are built in, including prompt-cache rates and long-context surcharges. A model with no known price is tracked at $0, so add your own:

```python
from catena.models import set_price

set_price("my-model", 0.50, 1.50)  # USD per million input / output tokens
set_price("my-model", 0.50, 1.50, cached_input_per_million=0.05)
```

### Context & State

```python
@chain.step()
async def step1(ctx: Context) -> Context:
    # Store data for later steps
    ctx.set("user_id", 123)
    ctx.set("preferences", {"tone": "casual"})
    return ctx


@chain.step()
async def step2(ctx: Context) -> Context:
    # Retrieve data from previous steps
    user_id = ctx.get("user_id")
    prefs = ctx.get("preferences", {})
    return ctx
```

### Observability

```python
from catena.middleware import ConsoleObserver

chain = Chain(name="my-chain")
chain.observe(ConsoleObserver(verbose=True))

# Output:
# [catena] Starting chain: my-chain
# [catena]   -> step1
# [catena]   <- step1 (234ms, 150 tokens, $0.0003)
# [catena] Complete: 150 tokens, $0.0003
```

Collect traces instead of printing them, with what each step took and cost:

```python
from catena.middleware import TraceCollector

traces = chain.observe(TraceCollector())
await chain.run("Hello")
traces.to_dict()
# [{"chain": "my-chain", "duration_ms": 234.1, "success": True,
#   "total_tokens": 150, "total_cost_usd": 0.0003,
#   "steps": [{"name": "step1", "duration_ms": 233.9, "success": True,
#              "error": None, "tokens": 150, "cost_usd": 0.0003}]}]
```

Or send every run, step, model call and tool call to any OpenTelemetry backend, with GenAI-standard attributes for model, tokens and cost:

```python
from catena import telemetry

telemetry.instrument()  # after setting up the OpenTelemetry SDK and an exporter
```

Or keep a local history of every run, step and model call, and browse it:

```python
from catena.store import RunStore

RunStore().record()  # to .catena/runs.db; never stores prompts or replies
```

```bash
catena dashboard --open    # spend per day, by model and chain, failures, run details
catena costs --by model    # or: catena runs --failed
```

For one-off callbacks, hook an event directly:

```python
@chain.on("on_error")  # also "before_step", "after_step"
def alert(name, error, ctx):
    print(f"{name} failed: {error}")
```

### Tool Calling

Turn any function into a tool. Its type hints become the schema and its docstring tells the model when and how to use it:

```python
from typing import Literal
from catena import Message, providers, tool


@tool
def get_weather(city: str, units: Literal["c", "f"] = "c") -> str:
    """Get the current weather for a city.

    Args:
        city: The city name, e.g. "Tokyo".
        units: Celsius or Fahrenheit.
    """
    return f"22 degrees and sunny in {city}"


provider = providers.openai()
run = await provider.run_tools(
    [Message.user("What's the weather in Tokyo?")],
    tools=[get_weather],
)

print(run.content)  # "It's 22 degrees and sunny in Tokyo."
print(run.turns)  # 2 model calls: one to ask for the tool, one to answer
print(run.usage.cost_usd)  # total across both
```

`run_tools` calls the model, runs the tools it asks for (in parallel), sends the results back, and repeats until the model answers. Arguments are converted to the types you annotated (a dict becomes your Pydantic model, a string your Enum). A tool that raises, or arguments that don't fit, are reported to the model so it can recover. `max_turns` (default 10) caps the number of model calls; beyond it `ToolLoopError` is raised, carrying the conversation and cost so far.

Inside a chain step, keep the whole exchange in the context:

```python
@chain.step()
async def research(ctx: Context) -> Context:
    run = await provider.run_tools(ctx.messages, tools=[get_weather])
    ctx.messages = run.messages
    ctx.add_usage(run.usage)
    return ctx
```

To run the loop yourself, pass `tools=` to `provider.complete()` and use `catena.tools.run_tool_calls` on `response.tool_calls`.

### Structured Output

Get validated, typed objects instead of strings. Requires `pip install "catena-ai[structured]"`.

```python
from datetime import date
from pydantic import BaseModel


class Invoice(BaseModel):
    company: str
    amount: float
    due_date: date


result = await provider.complete_structured(
    [Message.user(f"Extract this invoice: {text}")],
    schema=Invoice,
    retries=2,  # invalid output is sent back to the model with the error
)

result.output.amount  # float
result.output.due_date  # datetime.date
result.usage.cost_usd  # total across all attempts
```

Raises `StructuredOutputError` if the model can't produce valid output within the retry budget; its `usage` attribute holds what the failed attempts cost.

For output that isn't an object, such as a bare list, use a Pydantic `RootModel`:

```python
class Tags(RootModel[list[str]]):
    pass


result = await provider.complete_structured(messages, schema=Tags)
result.output.root  # list[str]
```

### Streaming

```python
provider = providers.anthropic()

async for chunk in provider.stream([Message.user("Write a haiku")]):
    if chunk.done:
        print(f"\nCost: ${chunk.usage.cost_usd:.4f}")
    else:
        print(chunk.delta, end="", flush=True)
```

The final chunk also carries the complete reply as `chunk.response`, so a step can show text as it arrives and still record the result:

```python
@chain.step()
async def answer(ctx: Context) -> Context:
    async for chunk in provider.stream(ctx.messages):
        print(chunk.delta, end="", flush=True)
        if chunk.done:
            ctx.add_response(chunk.response)
    return ctx
```

`stream()` accepts `tools=` and `tool_choice=` like `complete()`; any tool calls the model makes are on `chunk.response.tool_calls`.

### Any Model, via `llm`

[`llm`](https://llm.datasette.io) reaches dozens of hosted and local models through plugins. `providers.llm()` puts all of them behind Catena's chains, retries, cost tracking and caching. Requires `pip install "catena-ai[llm]"`.

```python
# One-time setup, on the command line:
#   llm keys set openai          (or: llm install llm-ollama, llm-gemini, ...)

provider = providers.llm("gpt-6-luna")  # any id from `llm models`
provider = providers.llm()  # your `llm models default`

response = await provider.complete([Message.user("Hello!")])
```

It supports everything the built-in providers do: tool calling, streaming and `complete_structured` (which uses the model's own schema support where its plugin has it). Model options go in as keyword arguments, e.g. `provider.complete(messages, seed=7)`. Keys are read from `llm`'s own key store.

Cost is reported for models in Catena's price table (matched by name) and is `0` for others, such as local models.

## Why Catena?

| Feature | Catena | LangChain | Raw API |
|---------|--------|-----------|---------|
| Lines to "Hello World" | 8 | 15+ | 12 |
| Built-in cost tracking | Yes | Plugin | No |
| Caching | Yes | Plugin | No |
| Bundle size | ~50KB | ~5MB | ~100KB |
| Learning curve | 10 min | Days | 1 hour |

## API Reference

### Chain

```python
Chain(name: str = "chain")

# Decorator to add steps
@chain.step(
    name: str = None,      # Step name (defaults to function name)
    retries: int = 3,      # Tries after the first failure (0 = run once)
    retry_delay: float = 1.0,  # Seconds before the first retry; doubles each time
    timeout: float = None, # Timeout per attempt, in seconds
    retry_on: Callable[[Exception], bool] = should_retry,
)
# By default every error is retried except ones a retry cannot fix: a bad API
# key or invalid request (HTTP 4xx other than 408/409/429), and errors that
# already used their own budget (StructuredOutputError, ToolLoopError).

# Run the chain
await chain.run(
    input: str | list[Message] | Context,
    context: Context = None,  # Continue from an earlier result; input is added to it
) -> Context

# Hooks: "before_step", "after_step", "on_error"
@chain.on("after_step")
def log(name, ctx, duration): ...

# Compose chains (steps and hooks of both)
combined = chain1 >> chain2 >> chain3
```

### Context

```python
Context(
    messages: list[Message] = [],
    data: dict[str, Any] = {},
    usage: Usage = Usage(),
)

ctx.add_response(response: Response)  # the reply joins the history, its usage the total
ctx.add_message(message: Message)
ctx.add_usage(usage: Usage)
ctx.text                              # text of the latest message
ctx.get(key: str, default: Any = None) -> Any
ctx.set(key: str, value: Any)
ctx.clone() -> Context
```

### Providers

```python
from catena import providers

# OpenAI
openai = providers.openai(
    api_key: str = None,  # Defaults to OPENAI_API_KEY
    model: str = "gpt-6.2-sol",
    base_url: str = None,  # any OpenAI-compatible server (Ollama, vLLM, proxies)
)

# Anthropic
anthropic = providers.anthropic(
    api_key: str = None,  # Defaults to ANTHROPIC_API_KEY
    model: str = "claude-opus-5-5",
    prompt_cache: bool | str = False,  # True / "5m" or "1h"; also per call
)

# Any model with an `llm` plugin (keys and default model come from llm's config)
llm = providers.llm(
    model: str = None,    # Defaults to `llm models default`
    key: str = None,      # Defaults to llm's key store
)

# All providers implement:
await provider.complete(
    messages: list[Message],
    model: str = None,
    temperature: float = None,  # sent only when given; some models reject it
    max_tokens: int = None,
    system: str = None,         # system prompt, on top of any system messages
    tools: list[Tool] = None,
    tool_choice: str = None,  # "auto", "none", "required", or one tool's name
) -> Response

# Tool loop: call the model and run its tool calls until it answers
await provider.run_tools(
    messages: list[Message],
    tools: list[Tool],
    max_turns: int = 10,      # cap on model calls; ToolLoopError beyond it
    tool_choice: str = None,  # applies to the first model call only
) -> ToolRun  # .content, .response, .messages, .usage, .turns

# Streaming (yields StreamChunk; the last chunk has done=True, `usage`,
# and the complete `response`)
async for chunk in provider.stream(
    messages: list[Message],
    model: str = None,
    temperature: float = None,
    max_tokens: int = None,
    tools: list[Tool] = None,
    tool_choice: str = None,
):
    ...

# Cache repeated calls (MemoryCache, SQLiteCache)
provider = provider.cached(cache: Cache, ttl: float = None)
```

## Development

```bash
pip install -e ".[dev,all]"
python -m ruff check . && python -m ruff format --check . && python -m mypy src && python -m pytest
python -m ruff format .     # fix formatting

pip install -e ".[docs]"
zensical serve             # docs preview at http://localhost:8000
```

## License

MIT
