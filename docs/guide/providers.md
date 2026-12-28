# Providers

A provider sends messages to a model and returns a [`Response`](../reference/models.md#catena.models.Response) with the text, any tool calls, and the tokens and cost. All providers share one interface, so steps don't change when you switch models.

```python
from catena import providers

openai = providers.openai()  # gpt-6.2-sol
anthropic = providers.anthropic()  # claude-opus-5-5
local = providers.llm("gpt-6-luna")  # any model the llm library reaches
```

## Calling a model

```python
response = await provider.complete(
    messages,
    model="...",  # override the provider's default
    system="Be terse.",  # added after any system messages in `messages`
    max_tokens=2_000,
    temperature=0.2,  # sent only when given; many current models reject it
    tools=[...],  # see Tools
    tool_choice="auto",  # "auto", "none", "required", or one tool's name
)
response.content  # the text
response.tool_calls  # tools the model asked to call
response.usage  # tokens and cost
```

Other keyword arguments go to the provider's API unchanged, such as `reasoning_effort` for OpenAI or `output_config` for Anthropic.

Every provider also has [`stream()`](streaming.md), [`run_tools()`](tools.md), [`complete_structured()`](structured-output.md) and [`cached()`](caching.md); OpenAI and Anthropic have [`complete_batch()`](batches.md) too.

## OpenAI

```python
provider = providers.openai(
    api_key=None,  # defaults to OPENAI_API_KEY
    model="gpt-6.2-sol",
    base_url=None,  # any OpenAI-compatible server: Ollama, vLLM, a proxy
)
```

`max_tokens` is sent to OpenAI as `max_completion_tokens` (reasoning models reject `max_tokens`); servers set with `base_url` get `max_tokens`. OpenAI caches long prompts automatically; cache reads and writes show up in [usage and cost](cost-tracking.md).

## Anthropic

```python
provider = providers.anthropic(
    api_key=None,  # defaults to ANTHROPIC_API_KEY
    model="claude-opus-5-5",
    prompt_cache=False,  # True / "5m" or "1h": see Caching
)
```

Notes for current Claude models:

- `temperature` is rejected; leave it out.
- Forcing a specific tool is not supported, so `tool_choice="required"` or a tool name becomes an instruction in the system prompt, with the API's choice left on `auto`. `tool_choice="none"` works as usual.
- `max_tokens` defaults to 16,000, since thinking counts toward it.
- [Prompt caching](caching.md#prompt-caching) can cut the cost of chains and tool loops a lot.

## Your own SDK client

For timeouts, retries, HTTP settings or Azure, make the async client yourself and pass it in:

```python
from anthropic import AsyncAnthropic
from openai import AsyncAzureOpenAI

claude = providers.anthropic(client=AsyncAnthropic(timeout=300, max_retries=3))

azure = providers.openai(
    client=AsyncAzureOpenAI(azure_endpoint="https://example.openai.azure.com", api_version="..."),
    model="my-deployment",
)
```

Azure calls are priced by deployment name. If it doesn't contain a known model id, add its price with [`set_price()`](cost-tracking.md), or its cost is tracked as $0 and spending caps can't stop it.

## Any model, via `llm`

[`llm`](https://llm.datasette.io) reaches dozens of hosted and local models through plugins. `providers.llm()` puts all of them behind Catena. Requires `pip install "catena-ai[llm]"`.

```bash
llm keys set openai            # or: llm install llm-ollama, llm-gemini, ...
llm models                     # list the model ids you can use
```

```python
provider = providers.llm("gpt-6-luna")  # any id from `llm models`
provider = providers.llm()  # your `llm models default`
```

Tool calling, streaming and structured output all work; structured output uses the model's own schema support when its plugin has it. Model options go in as keyword arguments, e.g. `provider.complete(messages, seed=7)`. Keys come from llm's own key store. Cost is reported for models in Catena's [price table](cost-tracking.md) and is 0 for others, such as local models.

## Your own provider

Subclass [`Provider`](../reference/providers.md#catena.providers.base.Provider) and implement `complete()` and `stream()`; tool loops, structured output and caching come with the base class.

```python
from catena import Provider, Response, StreamChunk, Usage


class EchoProvider(Provider):
    default_model = "echo"

    async def complete(self, messages, **kwargs) -> Response:
        return Response(content=messages[-1].content, usage=Usage())

    async def stream(self, messages, **kwargs):
        response = await self.complete(messages, **kwargs)
        yield StreamChunk(delta=response.content)
        yield StreamChunk(done=True, usage=response.usage, response=response)
```
