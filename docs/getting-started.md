# Getting started

## Install

Catena itself has no dependencies. Install the extras for the providers you use:

```bash
pip install "catena-ai[openai]"
pip install "catena-ai[anthropic]"
pip install "catena-ai[llm]"          # any model with an llm plugin (Python 3.11+)
pip install "catena-ai[structured]"   # Pydantic, for structured output
pip install "catena-ai[otel]"         # OpenTelemetry tracing
pip install "catena-ai[all]"
```

Set the API key for your provider:

```bash
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY
```

## Your first chain

A chain is a list of steps. Each step is an async function that takes the [`Context`](reference/models.md#catena.context.Context), the conversation and data so far, and returns it.

```python
import asyncio

from catena import Chain, Context, Message, providers

provider = providers.anthropic()
chain = Chain(name="draft-and-tighten")


@chain.step()
async def draft(ctx: Context) -> Context:
    ctx.add_response(await provider.complete(ctx.messages))
    return ctx


@chain.step()
async def tighten(ctx: Context) -> Context:
    ctx.add_message(Message.user("Now cut that to one sentence."))
    ctx.add_response(await provider.complete(ctx.messages))
    return ctx


async def main() -> None:
    result = await chain.run("Explain what a vector database is.")
    print(result.text)
    print(f"{result.usage.total_tokens} tokens, ${result.usage.cost_usd:.4f}")


asyncio.run(main())
```

What happens:

1. `chain.run("...")` starts a context with that text as the user's message.
2. `draft` sends the conversation to the model and records the reply with `ctx.add_response()`, which adds the message and its cost.
3. `tighten` adds a follow-up question and asks again, with the whole conversation so far.
4. `result.text` is the latest message; `result.usage` totals every call.

If a step raises, it is retried (three more times by default, with backoff). See [Chains](guide/chains.md) for retries, timeouts, hooks and composition.

## Next

- Give the model functions to call: [Tools](guide/tools.md).
- Get typed objects back instead of text: [Structured output](guide/structured-output.md).
- Run a chain over a batch of inputs: [Parallel runs](guide/parallel.md).
- Cut costs on long conversations: [Caching](guide/caching.md).
