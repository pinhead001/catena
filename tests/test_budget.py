"""Tests for spending caps."""

import asyncio

import pytest

from catena import (
    Budget,
    BudgetExceededError,
    Chain,
    Context,
    Message,
    Provider,
    Response,
    StreamChunk,
    ToolCall,
    Usage,
    budget,
    tool,
)
from catena.middleware import MemoryCache
from catena.parallel import map_parallel


class PricedProvider(Provider):
    """Each call costs `cost`; records how many calls actually ran."""

    default_model = "priced"

    def __init__(self, cost: float = 0.10, delay: float = 0.0) -> None:
        self.cost = cost
        self.delay = delay
        self.calls = 0

    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        await asyncio.sleep(self.delay)
        return Response(content=f"reply {self.calls}", usage=Usage(cost_usd=self.cost))

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        response = Response(content="streamed", usage=Usage(cost_usd=self.cost))
        yield StreamChunk(delta="streamed")
        yield StreamChunk(done=True, usage=response.usage, response=response)


def _chain(provider: Provider, steps: int) -> Chain:
    chain = Chain(name="spender")
    for index in range(steps):

        async def call(ctx: Context) -> Context:
            ctx.add_response(await provider.complete(ctx.messages))
            return ctx

        chain.step(name=f"call{index}", retries=3, retry_delay=0)(call)
    return chain


@pytest.mark.asyncio
async def test_budget_counts_every_call_and_refuses_once_spent():
    provider = PricedProvider(cost=0.10)

    with budget(0.25) as spend:
        await provider.complete([Message.user("1")])
        await provider.complete([Message.user("2")])
        await provider.complete([Message.user("3")])  # starts at $0.20: allowed
        with pytest.raises(BudgetExceededError) as exc_info:
            await provider.complete([Message.user("4")])

    assert provider.calls == 3
    assert spend.spent_usd == pytest.approx(0.30)
    assert exc_info.value.budget is spend
    assert "$0.25" in str(exc_info.value)


@pytest.mark.asyncio
async def test_no_budget_means_no_limit():
    provider = PricedProvider(cost=100.0)

    for _ in range(3):
        await provider.complete([Message.user("x")])

    assert provider.calls == 3


@pytest.mark.asyncio
async def test_chain_run_stops_before_the_step_that_would_overspend():
    provider = PricedProvider(cost=0.10)
    chain = _chain(provider, steps=5)

    with pytest.raises(BudgetExceededError) as exc_info:
        await chain.run("go", max_cost_usd=0.20)

    # Two calls reach $0.20; the third is refused and, unlike other errors,
    # not retried.
    assert provider.calls == 2
    partial = exc_info.value.context
    assert [m.content for m in partial.messages] == ["go", "reply 1", "reply 2"]
    assert partial.usage.cost_usd == pytest.approx(0.20)


@pytest.mark.asyncio
async def test_each_chain_run_gets_its_own_budget():
    provider = PricedProvider(cost=0.10)
    chain = _chain(provider, steps=2)

    await chain.run("a", max_cost_usd=0.25)
    await chain.run("b", max_cost_usd=0.25)

    assert provider.calls == 4


@pytest.mark.asyncio
async def test_budgets_nest_and_the_tightest_wins():
    provider = PricedProvider(cost=0.10)
    chain = _chain(provider, steps=3)

    with budget(0.15) as outer:
        with pytest.raises(BudgetExceededError) as exc_info:
            await chain.run("go", max_cost_usd=10.0)

    assert provider.calls == 2
    assert exc_info.value.budget is outer


@pytest.mark.asyncio
async def test_run_tools_budget_keeps_the_conversation_so_far():
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    class Looping(PricedProvider):
        async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            return Response(
                content="",
                usage=Usage(cost_usd=self.cost),
                tool_calls=[ToolCall(id=f"c{self.calls}", name="ping")],
            )

    provider = Looping(cost=0.10)

    with pytest.raises(BudgetExceededError) as exc_info:
        await provider.run_tools([Message.user("go")], tools=[ping], max_cost_usd=0.30)

    assert provider.calls == 3
    messages = exc_info.value.messages
    assert messages[0].content == "go"
    assert [m.content for m in messages if m.tool_call_id] == ["pong"] * 3


@pytest.mark.asyncio
async def test_map_parallel_budget_is_shared_by_all_runs():
    provider = PricedProvider(cost=0.10, delay=0.01)
    chain = _chain(provider, steps=2)

    results = await map_parallel(
        chain, [f"doc {i}" for i in range(10)], max_concurrency=2,
        return_exceptions=True, max_cost_usd=0.50,
    )  # fmt: skip

    finished = [r for r in results if isinstance(r, Context)]
    refused = [r for r in results if isinstance(r, BudgetExceededError)]
    assert len(finished) + len(refused) == 10
    assert refused
    # Checked before each call: at most one call per concurrent run past the cap.
    assert provider.calls * 0.10 <= 0.50 + 2 * 0.10 + 1e-9
    assert sum(r.usage.cost_usd for r in finished) <= 0.50 + 1e-9


@pytest.mark.asyncio
async def test_map_parallel_budget_raises_by_default():
    provider = PricedProvider(cost=0.10)
    chain = _chain(provider, steps=3)

    with pytest.raises(BudgetExceededError):
        await map_parallel(chain, ["a", "b", "c"], max_concurrency=1, max_cost_usd=0.25)


@pytest.mark.asyncio
async def test_stream_is_charged_once_and_checked_first():
    provider = PricedProvider(cost=0.10)

    with budget(0.10) as spend:
        chunks = [c async for c in provider.stream([Message.user("x")])]
        with pytest.raises(BudgetExceededError):
            [c async for c in provider.stream([Message.user("y")])]

    assert chunks[-1].done
    assert spend.spent_usd == pytest.approx(0.10)
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_subclass_calling_super_is_charged_once():
    class Wrapped(PricedProvider):
        async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            response = await super().complete(messages, **kwargs)
            response.content = response.content.upper()
            return response

        async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            async for chunk in super().stream(messages, **kwargs):
                yield chunk

    provider = Wrapped(cost=0.10)

    with budget(1.0) as spend:
        await provider.complete([Message.user("x")])
        [c async for c in provider.stream([Message.user("x")])]

    assert spend.spent_usd == pytest.approx(0.20)


@pytest.mark.asyncio
async def test_cache_hits_are_free_and_not_refused():
    provider = PricedProvider(cost=0.10).cached(MemoryCache())

    with budget(0.10) as spend:
        await provider.complete([Message.user("same")])
        again = await provider.complete([Message.user("same")])  # budget spent, but cached

    assert again.metadata["cached"] is True
    assert spend.spent_usd == pytest.approx(0.10)


@pytest.mark.asyncio
async def test_structured_output_retries_count_against_the_budget():
    from pydantic import BaseModel

    class Answer(BaseModel):
        value: int

    class Wrong(PricedProvider):
        async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            return Response(
                content="",
                usage=Usage(cost_usd=self.cost),
                tool_calls=[ToolCall(id="c", name="Answer", arguments={"value": "nope"})],
            )

    provider = Wrong(cost=0.10)

    with budget(0.15), pytest.raises(BudgetExceededError):
        await provider.complete_structured([Message.user("x")], schema=Answer, retries=5)

    assert provider.calls == 2


def test_budget_validation_and_properties():
    with pytest.raises(ValueError):
        Budget(-1)

    spend = Budget(1.0)
    spend.charge(0.25)

    assert spend.remaining_usd == 0.75
    assert not spend.exhausted
    spend.charge(1.0)
    assert spend.remaining_usd == 0.0
    assert spend.exhausted


def test_built_in_providers_are_metered():
    from catena.providers import AnthropicProvider, OpenAIProvider

    classes = [OpenAIProvider, AnthropicProvider]
    try:
        from catena.providers import LLMProvider
    except ImportError:  # the llm extra is optional
        pass
    else:
        classes.append(LLMProvider)

    for cls in classes:
        assert hasattr(cls.complete, "__wrapped__"), cls
        assert hasattr(cls.stream, "__wrapped__"), cls


class SlowProvider(Provider):
    """Never finishes a reply in time. 4,000 prompt characters cost an estimated $0.004."""

    default_model = "claude-opus-5-5"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.error:
            raise self.error
        await asyncio.sleep(30)

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        yield StreamChunk(delta="y" * 400)
        await asyncio.sleep(30)


PROMPT = [Message.user("x" * 4000)]


@pytest.mark.asyncio
async def test_a_call_cut_off_by_a_timeout_is_charged_for_its_prompt():
    with budget(1) as spend:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(SlowProvider().complete(PROMPT), timeout=0.01)

    assert spend.spent_usd == pytest.approx(0.004)


@pytest.mark.asyncio
async def test_a_budget_stops_a_step_that_keeps_timing_out():
    provider = SlowProvider()
    chain = Chain(name="slow")

    @chain.step(retries=10, retry_delay=0, timeout=0.01)
    async def call(ctx: Context) -> Context:
        ctx.add_response(await provider.complete(PROMPT))
        return ctx

    with budget(0.01):
        with pytest.raises(BudgetExceededError):
            await chain.run("go")

    assert provider.calls == 3  # $0.004 each: the third passes $0.01


@pytest.mark.asyncio
async def test_an_sdk_timeout_is_charged_but_other_errors_are_not():
    class APITimeoutError(Exception):  # the name both SDKs use; not a TimeoutError
        pass

    with budget(1) as timed_out, pytest.raises(APITimeoutError):
        await SlowProvider(APITimeoutError("Request timed out.")).complete(PROMPT)
    with budget(1) as refused, pytest.raises(RuntimeError):
        await SlowProvider(RuntimeError("bad request")).complete(PROMPT)

    assert timed_out.spent_usd == pytest.approx(0.004)
    assert refused.spent_usd == 0


@pytest.mark.asyncio
async def test_a_stream_cut_off_is_charged_for_prompt_and_text_received():
    async def read(provider: Provider) -> None:
        async for _ in provider.stream(PROMPT):
            pass

    with budget(1) as spend:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(read(SlowProvider()), timeout=0.01)

    assert spend.spent_usd == pytest.approx(0.004 + 0.002)


@pytest.mark.asyncio
async def test_a_cut_off_call_through_a_wrapping_provider_is_charged_once():
    class Router(Provider):
        default_model = "claude-opus-5-5"

        async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            return await SlowProvider().complete(messages)

        async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            async for chunk in SlowProvider().stream(messages):
                yield chunk

    async def read() -> None:
        async for _ in Router().stream(PROMPT):
            pass

    with budget(1) as completed, pytest.raises(TimeoutError):
        await asyncio.wait_for(Router().complete(PROMPT), timeout=0.01)
    with budget(1) as streamed, pytest.raises(TimeoutError):
        await asyncio.wait_for(read(), timeout=0.01)

    assert completed.spent_usd == pytest.approx(0.004)
    assert streamed.spent_usd == pytest.approx(0.006)
