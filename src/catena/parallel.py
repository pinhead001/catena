"""Parallel execution utilities."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Iterable
from typing import Any, Literal, cast, overload

from catena.budget import Budget, _active, check_budgets
from catena.context import Context
from catena.models import Message


async def parallel(*coros: Any) -> list[Context]:
    """Execute multiple chain runs in parallel.

    Example:
        ```python
        results = await parallel(
            chain.run("Analyze revenue"),
            chain.run("Analyze costs"),
            chain.run("Analyze growth"),
        )

        for result in results:
            print(result.messages[-1].content)
        ```
    """
    return cast(list[Context], await asyncio.gather(*coros))


ChainInput = str | list[Message] | Context
Inputs = Iterable[ChainInput] | AsyncIterable[ChainInput]


async def _numbered(inputs: Inputs) -> AsyncGenerator[tuple[int, ChainInput], None]:
    """Inputs with their positions, read lazily from a sync or async iterable."""
    index = 0
    if isinstance(inputs, AsyncIterable):
        async for item in inputs:
            yield index, item
            index += 1
    else:
        for item in inputs:
            yield index, item
            index += 1


_DONE = object()


async def iter_parallel(
    chain: Any,  # Chain type, avoiding circular import
    inputs: Inputs,
    max_concurrency: int = 5,
    *,
    return_exceptions: bool = False,
    max_cost_usd: float | None = None,
) -> AsyncIterator[tuple[int, Context | BaseException]]:
    """Run a chain over inputs, yielding `(index, result)` as each run finishes.

    For large jobs: `max_concurrency` workers pull inputs one at a time, so
    `inputs` can be a generator or async iterator of any length, and results
    are handed over as they complete instead of being kept. A slow consumer
    slows the workers down rather than piling up results.

    `index` is the input's position. By default the first failure is raised
    and the remaining runs are cancelled; with `return_exceptions=True` a
    failed run yields its exception instead. `max_cost_usd` caps what all
    runs together may spend (see `map_parallel`).

    Example:
        ```python
        async for index, result in iter_parallel(summarize, read_documents()):
            save(index, result.text)
        ```
    """
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")

    # Each worker runs in its own copy of the caller's context, so it sees the
    # budgets in force here, plus this job's own budget shared by all workers.
    context = contextvars.copy_context()
    if max_cost_usd is not None:
        shared = Budget(max_cost_usd)
        context.run(_active.set, (*_active.get(), shared))

    source = _numbered(inputs)
    source_lock = asyncio.Lock()
    results: asyncio.Queue[Any] = asyncio.Queue(maxsize=max_concurrency)
    stop = asyncio.Event()

    async def worker() -> None:
        while not stop.is_set():
            async with source_lock:
                try:
                    index, item = await anext(source)
                except StopAsyncIteration:
                    return
            try:
                check_budgets()  # don't start a run the budget can't pay for
                outcome: Any = await chain.run(item)
            except Exception as e:
                outcome = e
            await results.put((index, outcome))

    async def run_workers() -> None:
        try:
            await asyncio.gather(*workers)
            await results.put(_DONE)
        except BaseException as e:  # the inputs themselves failed
            await results.put(("source-error", e))

    workers = [
        asyncio.create_task(worker(), context=context.copy()) for _ in range(max_concurrency)
    ]
    supervisor = asyncio.create_task(run_workers())
    try:
        while True:
            item = await results.get()
            if item is _DONE:
                return
            index, outcome = item
            if index == "source-error":
                raise outcome
            if isinstance(outcome, BaseException) and not return_exceptions:
                raise outcome
            yield index, outcome
    finally:
        # Stop and clean up whatever is still running: after a failure, a
        # consumer that stopped early, or cancellation.
        stop.set()
        for task in (*workers, supervisor):
            task.cancel()
        await asyncio.gather(*workers, supervisor, return_exceptions=True)
        await source.aclose()


@overload
async def map_parallel(
    chain: Any,
    inputs: Inputs,
    max_concurrency: int = 5,
    return_exceptions: Literal[False] = False,
    max_cost_usd: float | None = None,
) -> list[Context]: ...


@overload
async def map_parallel(
    chain: Any,
    inputs: Inputs,
    max_concurrency: int = 5,
    *,
    return_exceptions: Literal[True],
    max_cost_usd: float | None = None,
) -> list[Context | BaseException]: ...


async def map_parallel(
    chain: Any,  # Chain type, avoiding circular import
    inputs: Inputs,
    max_concurrency: int = 5,
    return_exceptions: bool = False,
    max_cost_usd: float | None = None,
) -> list[Context] | list[Context | BaseException]:
    """Map a chain over multiple inputs with concurrency control.

    Results come back in the order of `inputs`. By default the first failure
    is raised and the remaining runs are cancelled; with
    `return_exceptions=True` every input finishes and a failed one has its
    exception in its place.

    `max_cost_usd` caps what all the runs together may spend. Once it is
    reached, no run starts another model call: each raises
    `BudgetExceededError` (in place, with `return_exceptions=True`).

    Only `max_concurrency` runs exist at a time, and inputs are read as
    they are needed, so a generator works. To avoid holding every result in
    memory too, use `iter_parallel`.

    Example:
        ```python
        documents = ["doc1.txt content", "doc2.txt content", "doc3.txt content"]
        results = await map_parallel(summarize_chain, documents, max_concurrency=3)
        ```
    """
    found: dict[int, Context | BaseException] = {}
    async for index, outcome in iter_parallel(
        chain,
        inputs,
        max_concurrency,
        return_exceptions=return_exceptions,
        max_cost_usd=max_cost_usd,
    ):
        found[index] = outcome
    return [found[index] for index in range(len(found))]
