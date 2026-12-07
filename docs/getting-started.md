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

## Check your setup

One command runs every feature against the real API with your key: a plain call, a two-step chain, a tool loop, structured output, streaming, prompt caching and cost tracking.

```bash
python -m catena.smoke                        # every provider with a key set
python -m catena.smoke --provider anthropic   # just one
python -m catena.smoke --batch                # also a batch job (can take a while)
```

```text
anthropic (claude-opus-5-5)
  PASS  complete             $0.0012    1.4s  replied 'pong'
  PASS  chain                $0.0031    3.2s  2 steps, 412 tokens, final 'PARIS'
  PASS  tool loop            $0.0040    4.1s  2 model calls, answered 6912
  PASS  structured output    $0.0028    2.6s  Acme Corp, 1200.5, 2026-10-01 in 1
  PASS  streaming            $0.0011    1.1s  9 chunks, 48 output tokens
  PASS  prompt caching       $0.0272    3.0s  second call reread 4870 cached tokens (first wrote 4870)
  PASS  cost tracking                   0.0s  $0.0394 tracked across checks

Total: $0.0394 (cap $1.00)
All checks passed.
```

(The figures above are illustrative.) It runs under a spending cap (`--max-cost`, default $1.00), uses low effort on Claude models to keep costs down (`--effort`), and exits non-zero if anything failed. `--model` checks a model other than the default; `--provider llm --model <id>` checks any model the `llm` library reaches.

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
