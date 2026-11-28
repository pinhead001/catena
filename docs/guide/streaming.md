# Streaming

`stream()` yields text as it is generated. The last chunk has `done=True`, the total `usage`, and the complete reply as `response`.

```python
async for chunk in provider.stream([Message.user("Write a haiku")]):
    if chunk.done:
        print(f"\n${chunk.usage.cost_usd:.4f}")
    else:
        print(chunk.delta, end="", flush=True)
```

In a chain step, show the text as it arrives and still record the reply:

```python
@chain.step()
async def answer(ctx: Context) -> Context:
    async for chunk in provider.stream(ctx.messages):
        print(chunk.delta, end="", flush=True)
        if chunk.done:
            ctx.add_response(chunk.response)
    return ctx
```

`stream()` takes the same arguments as `complete()`, including `system=`, `tools=` and `tool_choice=`. Tool calls arrive on the final chunk's `response.tool_calls`. Streaming responses are not [cached](caching.md).
