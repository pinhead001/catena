# Catena

**Lightweight AI agent orchestration for Python.**

Catena chains LLM calls together with automatic retries, caching, cost tracking and parallel execution. Steps are plain async functions; there are no prompt templates, agent classes or runtime to learn.

```python
from catena import Chain, Context, providers

provider = providers.anthropic()
chain = Chain()


@chain.step(retries=3, timeout=60)
async def answer(ctx: Context) -> Context:
    ctx.add_response(await provider.complete(ctx.messages))
    return ctx


result = await chain.run("Explain vector databases in two sentences.")
print(result.text)
print(f"${result.usage.cost_usd:.4f}")
```

## What you get

<div class="grid cards" markdown>

- **[Chains](guide/chains.md)**: decorator steps with retries, timeouts and hooks; compose chains with `>>`.
- **[Any model](guide/providers.md)**: OpenAI, Anthropic, or anything the [`llm`](https://llm.datasette.io) library reaches, behind one interface.
- **[Tools](guide/tools.md)**: turn a function into a tool; one call runs the whole tool loop.
- **[Structured output](guide/structured-output.md)**: typed results validated against a Pydantic model, with automatic retries.
- **[Caching](guide/caching.md)**: skip repeated calls entirely, and reread long prompts at a fraction of the price.
- **[Cost tracking](guide/cost-tracking.md)**: tokens and dollars on every response, totalled across a chain, with spending caps.
- **[Observability](guide/observability.md)**: per-step time, tokens and cost for every run, and OpenTelemetry export.
- **[Parallel runs](guide/parallel.md)**: map a chain over many inputs with a concurrency limit.
- **[Batch processing](guide/batches.md)**: thousands of requests at half price, when answers can wait.

</div>

## Install

```bash
pip install "catena-ai[anthropic]"   # or [openai], [llm], [structured], [all]
```

Then follow [Getting started](getting-started.md).
