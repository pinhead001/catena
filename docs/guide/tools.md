# Tools

## Defining a tool

`@tool` turns a function into a [`Tool`](../reference/tools.md#catena.tools.Tool). The function's name, docstring and type hints become what the model sees:

```python
from enum import Enum
from typing import Literal

from catena import tool


@tool
def get_weather(city: str, units: Literal["c", "f"] = "c") -> str:
    """Get the current weather for a city.

    Args:
        city: The city name, e.g. "Tokyo".
        units: Celsius or Fahrenheit.
    """
    return f"22 degrees and sunny in {city}"
```

- The docstring's first part is the tool's description; the `Args:` section describes each parameter. `Annotated[str, "description"]` works too.
- Type hints become a JSON schema: `str`, `int`, `float`, `bool`, lists, dicts, optionals, `Literal`, `Enum` and Pydantic models are all understood.
- Parameters without a default are required.
- Tools can be async.

When the model calls a tool, its JSON arguments are converted to your types before your function runs: a dict becomes your Pydantic model, a string your `Enum` member. Arguments that don't fit are reported back to the model, naming the argument, without calling your function.

Return whatever is useful. Strings are sent as they are; dicts, lists, numbers and Pydantic models are sent as JSON.

## Running the tool loop

`provider.run_tools()` calls the model, runs the tools it asks for (in parallel when it asks for several), sends the results back, and repeats until the model answers:

```python
from catena import Message, providers

provider = providers.openai()
run = await provider.run_tools(
    [Message.user("What's the weather in Tokyo?")],
    tools=[get_weather],
)

run.content         # "It's 22 degrees and sunny in Tokyo."
run.turns           # 2: one call to ask for the tool, one to answer
run.usage.cost_usd  # total across both
run.messages        # the whole exchange, tool calls and results included
```

- A tool that raises is reported to the model as an error, so it can recover or explain.
- `max_turns` (default 10) caps the number of model calls. Past it, [`ToolLoopError`](../reference/tools.md#catena.tools.ToolLoopError) is raised, carrying the conversation and cost so far.
- `tool_choice` applies to the first call only, so the model is free to answer once it has what it needs.

Inside a chain step, keep the whole exchange in the context:

```python
@chain.step()
async def research(ctx: Context) -> Context:
    run = await provider.run_tools(ctx.messages, tools=[get_weather])
    ctx.messages = run.messages
    ctx.add_usage(run.usage)
    return ctx
```

## Running the loop yourself

Pass `tools=` to `complete()` and run the calls with [`run_tool_calls`](../reference/tools.md#catena.tools.run_tool_calls):

```python
from catena.tools import run_tool_calls

response = await provider.complete(messages, tools=[get_weather])
messages.append(response.message)
for tool_call_id, content in await run_tool_calls([get_weather], response.tool_calls):
    messages.append(Message.tool(content, tool_call_id=tool_call_id))
response = await provider.complete(messages, tools=[get_weather])
```
