# Parallel runs

`map_parallel` runs a chain over many inputs, a limited number at a time, and returns the results in the order of the inputs:

```python
from catena.parallel import map_parallel

results = await map_parallel(summarize, documents, max_concurrency=10)

for result in results:
    print(result.text)
print(f"${sum(r.usage.cost_usd for r in results):.2f}")
```

Inputs can be strings, message lists or contexts, as for `chain.run()`, in any
iterable or async iterable, and are read as workers free up. The returned list
holds every result, so for very large jobs use `iter_parallel`.

## Results as they finish

`iter_parallel` yields `(index, result)` pairs in the order runs finish, so
you can save each result as it comes instead of holding them all:

```python
from catena.parallel import iter_parallel

async for index, result in iter_parallel(summarize, read_rows("docs.csv")):
    save(index, result.text)
```

It reads ahead only as far as `max_concurrency`, and leaving the loop early
cancels the runs still going.

## When one fails

By default the first failure is raised and the remaining runs are cancelled, so they stop spending. To keep what succeeded, ask for failures in place:

```python
results = await map_parallel(summarize, documents, return_exceptions=True)
failed = [(doc, r) for doc, r in zip(documents, results) if isinstance(r, Exception)]
```

Each step's own [retries](chains.md#retries-and-timeouts) happen before a run counts as failed.

## Running different chains at once

`parallel()` gathers any runs you start yourself:

```python
from catena.parallel import parallel

revenue, costs = await parallel(
    analyst.run("Analyze revenue"),
    analyst.run("Analyze costs"),
)
```

For single calls that can wait up to a day, [batch processing](batches.md) costs half as much.

Many runs at once can hit the provider's rate limits; `max_concurrency` is the simplest control. With [prompt caching](caching.md#prompt-caching), runs that share a long prefix only reuse each other's cache once the first has started answering, so starting one run before the rest can save money.
