# Chains

A [`Chain`](../reference/chain.md#catena.chain.Chain) runs its steps in order, passing one [`Context`](../reference/models.md#catena.context.Context) from each step to the next.

## Steps

Register a step with `@chain.step()`. Steps can be async or plain functions; either way they take the context and return it.

```python
from catena import Chain, Context, providers

provider = providers.openai()
chain = Chain(name="support")

@chain.step()
async def answer(ctx: Context) -> Context:
    ctx.add_response(await provider.complete(ctx.messages))
    return ctx

@chain.step()
def tag(ctx: Context) -> Context:
    ctx.set("needs_human", "refund" in ctx.text.lower())
    return ctx
```

A step that forgets `return ctx` gets a clear `TypeError` rather than a confusing failure in the next step.

## The context

The context carries three things between steps:

| Field | What it holds |
|---|---|
| `ctx.messages` | The conversation, as a list of `Message` |
| `ctx.data` | Anything else steps want to share; use `ctx.set(key, value)` and `ctx.get(key, default)` |
| `ctx.usage` | Tokens and cost so far |

Helpers:

- `ctx.add_response(response)` adds a model reply to the conversation and its usage to the total.
- `ctx.add_message(Message.user("..."))` adds any message.
- `ctx.text` is the text of the latest message.

## Running a chain

```python
result = await chain.run("A question")              # a string becomes a user message
result = await chain.run([Message.system("..."), Message.user("...")])
result = await chain.run("Follow-up", context=result)  # continue an earlier run
```

`run()` never changes the context or messages you pass in; it works on a copy and returns the result.

## Retries and timeouts

```python
@chain.step(retries=2, retry_delay=1.0, timeout=30)
async def flaky(ctx: Context) -> Context: ...
```

- `retries` is how many times to try again after a failure; `0` runs the step once. The default is 3.
- `retry_delay` is the wait before the first retry, in seconds; it doubles each time, with some jitter so parallel runs don't retry in lockstep.
- `timeout` applies to each attempt.

Each attempt starts from the context as it was before the step, so a failed attempt's messages don't leak into the next one.

Not every error is worth retrying. By default a step does **not** retry:

- HTTP 4xx errors other than 408, 409 and 429: a bad API key or an invalid request will fail the same way again;
- `StructuredOutputError` and `ToolLoopError`, which have already used their own retry budget.

Choose your own rule with `retry_on`:

```python
@chain.step(retries=5, retry_on=lambda error: isinstance(error, TimeoutError))
async def slow_upstream(ctx: Context) -> Context: ...
```

## Hooks

Run code before or after every step, or when one fails:

```python
@chain.on("before_step")
def started(name, ctx): ...

@chain.on("after_step")
def finished(name, ctx, duration): ...

@chain.on("on_error")
def failed(name, error, ctx): ...
```

Hooks can be async. An unknown event name raises `ValueError`. For timing and cost per step, an [observer](observability.md) is usually simpler.

## Composing chains

`>>` joins chains into one, with the steps, hooks and observers of both:

```python
researcher = Chain(name="research")
writer = Chain(name="write")
pipeline = researcher >> writer
result = await pipeline.run("Write about AI safety")
```

## Reusable steps

To share a step between chains, define it with the standalone `@step` decorator and add it to each chain. Its retry settings travel with it.

```python
from catena import step

@step(retries=1, timeout=60)
async def summarize(ctx: Context) -> Context:
    ctx.add_response(await provider.complete(ctx.messages, system="Summarize."))
    return ctx

reports.add_step(summarize)
digests.add_step(summarize)
```
