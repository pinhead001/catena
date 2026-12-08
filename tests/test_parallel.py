"""Tests for parallel execution."""

import asyncio

import pytest

from catena import Chain, Context, Message
from catena.parallel import map_parallel, parallel


def _echo_chain(fail_on: str | None = None, delay: float = 0) -> tuple[Chain, dict]:
    chain = Chain()
    state = {"running": 0, "peak": 0, "finished": 0}

    @chain.step(retries=0)
    async def echo(ctx: Context) -> Context:
        state["running"] += 1
        state["peak"] = max(state["peak"], state["running"])
        try:
            await asyncio.sleep(delay)
            if ctx.messages[0].content == fail_on:
                raise RuntimeError(f"cannot process {fail_on}")
            ctx.add_message(Message.assistant(ctx.messages[0].content.upper()))
            state["finished"] += 1
            return ctx
        finally:
            state["running"] -= 1

    return chain, state


@pytest.mark.asyncio
async def test_map_parallel_keeps_input_order_and_limits_concurrency():
    chain, state = _echo_chain(delay=0.01)

    results = await map_parallel(chain, ["a", "b", "c", "d", "e"], max_concurrency=2)

    assert [r.messages[-1].content for r in results] == ["A", "B", "C", "D", "E"]
    assert state["peak"] == 2


@pytest.mark.asyncio
async def test_map_parallel_raises_the_first_failure_and_stops_the_rest():
    chain, state = _echo_chain(fail_on="a", delay=0.01)

    with pytest.raises(RuntimeError, match="cannot process a"):
        await map_parallel(chain, ["a", "b", "c", "d"], max_concurrency=1)

    await asyncio.sleep(0.05)
    assert state["finished"] == 0
    assert state["running"] == 0


@pytest.mark.asyncio
async def test_map_parallel_can_return_failures_in_place():
    chain, _ = _echo_chain(fail_on="b")

    results = await map_parallel(chain, ["a", "b", "c"], return_exceptions=True)

    assert results[0].messages[-1].content == "A"
    assert isinstance(results[1], RuntimeError)
    assert results[2].messages[-1].content == "C"


@pytest.mark.asyncio
async def test_map_parallel_rejects_zero_concurrency():
    chain, _ = _echo_chain()

    with pytest.raises(ValueError, match="max_concurrency"):
        await map_parallel(chain, ["a"], max_concurrency=0)


@pytest.mark.asyncio
async def test_parallel_gathers_runs():
    chain, _ = _echo_chain()

    results = await parallel(chain.run("a"), chain.run("b"))

    assert [r.messages[-1].content for r in results] == ["A", "B"]


@pytest.mark.asyncio
async def test_inputs_are_read_lazily_and_only_max_concurrency_runs_exist():
    chain, state = _echo_chain(delay=0.005)
    pulled = []

    def documents():
        for i in range(50):
            pulled.append(i)
            # Never more than the running runs plus the one being started.
            assert len(pulled) - state["finished"] <= 3 + 1
            yield f"doc{i}"

    results = await map_parallel(chain, documents(), max_concurrency=3)

    assert len(results) == 50
    assert [r.messages[-1].content for r in results[:3]] == ["DOC0", "DOC1", "DOC2"]
    assert state["peak"] == 3


@pytest.mark.asyncio
async def test_async_iterable_inputs():
    chain, _ = _echo_chain()

    async def documents():
        for name in ["a", "b", "c"]:
            await asyncio.sleep(0)
            yield name

    results = await map_parallel(chain, documents(), max_concurrency=2)

    assert [r.messages[-1].content for r in results] == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_iter_parallel_yields_as_runs_finish_with_their_index():
    from catena.parallel import iter_parallel

    chain = Chain()

    @chain.step(retries=0)
    async def wait(ctx: Context) -> Context:
        await asyncio.sleep({"slow": 0.05, "fast": 0.0}[ctx.messages[0].content])
        return ctx

    seen = [(i, r.messages[0].content) async for i, r in iter_parallel(chain, ["slow", "fast"])]

    assert seen == [(1, "fast"), (0, "slow")]


@pytest.mark.asyncio
async def test_iter_parallel_holds_results_back_when_the_consumer_is_slow():
    from catena.parallel import iter_parallel

    chain, state = _echo_chain()
    consumed = 0
    most_unread = 0

    async for _index, _result in iter_parallel(chain, [str(i) for i in range(40)], 2):
        consumed += 1
        await asyncio.sleep(0.002)  # a slow consumer
        most_unread = max(most_unread, state["finished"] - consumed)

    assert consumed == state["finished"] == 40
    # Finished-but-unread results never exceed the queue (2) plus a run per worker (2).
    assert most_unread <= 4


@pytest.mark.asyncio
async def test_stopping_iter_parallel_early_cancels_the_rest():
    from catena.parallel import iter_parallel

    chain, state = _echo_chain(delay=0.01)
    pulled = []

    def documents():
        for i in range(1_000):
            pulled.append(i)
            yield str(i)

    stream = iter_parallel(chain, documents(), max_concurrency=4)
    async for _ in stream:
        break
    await stream.aclose()
    await asyncio.sleep(0.05)

    assert len(pulled) < 20
    assert state["running"] == 0


@pytest.mark.asyncio
async def test_a_failing_input_source_raises():
    chain, _ = _echo_chain()

    def documents():
        yield "a"
        raise OSError("disk gone")

    with pytest.raises(OSError, match="disk gone"):
        await map_parallel(chain, documents(), max_concurrency=2)


@pytest.mark.asyncio
async def test_empty_inputs():
    chain, _ = _echo_chain()

    assert await map_parallel(chain, []) == []
