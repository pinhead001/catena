# Caching

Catena has two kinds of caching, and they work together:

| | Response cache | Prompt caching |
|---|---|---|
| What it skips | The whole call: a repeated request is answered from the cache | The cost of rereading a prompt the provider has seen recently |
| Where it lives | Your process or a SQLite file | The provider's servers |
| Price of a hit | Free | A tenth of the input price or less |
| Good for | Re-running scripts, tests, identical requests | Chains, tool loops and retries that resend a growing conversation |

## Response cache

`provider.cached(cache)` answers repeated calls from a cache, at no cost:

```python
from catena.middleware import MemoryCache

cache = MemoryCache(max_size=1000, default_ttl=3600)
provider = providers.openai().cached(cache)

await chain.run("What is 2+2?")  # calls the API
await chain.run("What is 2+2?")  # answered from the cache, $0
cache.hit_rate                   # 0.5
```

A call is served from the cache only when everything that shapes the answer matches: messages, model, system prompt, tools, schema and options. Tool loops and structured output are cached too, since they are built on `complete()`; streaming is not. A cached response has `response.metadata["cached"] == True`.

- `MemoryCache` keeps entries for the life of the process and evicts the least recently used when full. `default_ttl` is in seconds; `None` keeps entries until evicted.
- `SQLiteCache` keeps entries in a file, so answers survive restarts. Handy while developing: rerunning a script replays earlier answers instantly and for free.

```python
from catena.middleware import SQLiteCache

provider = providers.anthropic().cached(SQLiteCache(".catena-cache.db"))
```

Pass `ttl=` to `cached()` for a different lifetime than the cache's default.

!!! warning
    `SQLiteCache` stores prompts and replies in plain text. Keep the file out of version control (add it to `.gitignore`) and away from shared directories if your prompts contain anything sensitive.

## Prompt caching

Each step of a chain, each turn of a tool loop and each structured-output retry sends the whole conversation again. With prompt caching, the provider rereads the part it has already seen from its cache instead of processing it again, at a fraction of the input price.

**OpenAI** caches long prompts automatically; there is nothing to turn on.

**Anthropic** needs it turned on:

```python
provider = providers.anthropic(prompt_cache=True)   # entries last 5 minutes from last use
provider = providers.anthropic(prompt_cache="1h")   # for gaps of 5 to 60 minutes between calls
await provider.complete(messages, prompt_cache=False)  # or decide per call
```

Catena marks two points for the cache: the end of the tools and system prompt, and the end of the latest turn. Each call then rereads everything up to the previous call's last turn.

Is it worth it?

- Rereading costs 0.1x the input price (0.05x on Claude Opus 5.5 and Sonnet 5.5, 0.025x on Claude Fable 5.2).
- Writing a new entry costs 1.25x the input price (2x for `"1h"`).
- So it pays off from the second call that shares a prefix: a chain with two or more steps, or any tool loop. A one-off call pays the 25% write premium for nothing, which is why it is off by default.
- Prompts shorter than the model's minimum (512 tokens on current Claude models, up to 4,096 on some older ones) are not cached, and cost nothing extra.

To keep hits coming, keep the start of the prompt stable: the same tools in the same order and a fixed system prompt. Anything that changes there, such as a timestamp in the system prompt, makes every call a miss.

### Checking that it works

```python
response = await provider.complete(messages)
response.usage.input_tokens       # the whole prompt
response.usage.cache_read_tokens  # the part reread from the cache
response.usage.cache_write_tokens # the part written to it
```

In a healthy loop, `cache_read_tokens` grows call by call and `cache_write_tokens` stays small: just the latest turn. [Cost](cost-tracking.md) accounts for both.
