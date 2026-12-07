"""Tests for the live smoke test, run against fake providers."""

import pytest

from catena import Budget, Provider, Response, StreamChunk, ToolCall, Usage, smoke


class GoodProvider(Provider):
    """Answers every smoke check the way a working model would."""

    provider_name = "anthropic"
    default_model = "claude-opus-5-5"

    def __init__(self) -> None:
        self.cached_systems: set[str] = set()
        self.calls: list[dict] = []

    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(kwargs)
        usage = Usage(input_tokens=50, output_tokens=5, cost_usd=0.001)
        text = messages[-1].content
        tools = kwargs.get("tools") or []

        system = kwargs.get("system")
        if system and kwargs.get("prompt_cache"):
            if system in self.cached_systems:
                usage.cache_read_tokens = 4_000
            else:
                usage.cache_write_tokens = 4_000
                self.cached_systems.add(system)

        if tools and tools[0].name == "Invoice":
            arguments = {"company": "Acme Corp", "amount": 1200.5, "due_date": "2026-10-01"}
            call = ToolCall(id="s1", name="Invoice", arguments=arguments)
            return Response(content="", usage=usage, tool_calls=[call])
        if tools and not any(m.tool_call_id for m in messages):
            call = ToolCall(id="t1", name="add", arguments={"a": 1234, "b": 5678})
            return Response(content="", usage=usage, tool_calls=[call])
        if tools:
            return Response(content=f"The sum is {messages[-1].content}.", usage=usage)
        if "pong" in text:
            return Response(content="pong", usage=usage)
        if "capital of France" in text:
            return Response(content="Paris", usage=usage)
        if "capital letters" in text:
            return Response(content="PARIS", usage=usage)
        return Response(content="ok", usage=usage)

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        parts = ["1, ", "2, ", "3, ", "4, ", "5"]
        for part in parts:
            yield StreamChunk(delta=part)
        usage = Usage(input_tokens=10, output_tokens=9, cost_usd=0.001)
        response = Response(content="".join(parts), usage=usage)
        yield StreamChunk(done=True, usage=usage, response=response)


class BrokenProvider(GoodProvider):
    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        if kwargs.get("tools"):
            raise RuntimeError("tools are broken")
        return Response(content="nope", usage=Usage(cost_usd=0.001))


@pytest.mark.asyncio
async def test_every_check_passes_on_a_working_provider():
    config = smoke.SmokeConfig(call_options={"output_config": {"effort": "low"}})

    results = await smoke.run_checks(GoodProvider(), config, Budget(1.0))

    assert {r.name: r.status for r in results} == {
        "complete": "PASS",
        "chain": "PASS",
        "tool loop": "PASS",
        "structured output": "PASS",
        "streaming": "PASS",
        "prompt caching": "PASS",
        "cost tracking": "PASS",
    }
    assert all(r.cost_usd > 0 for r in results if r.name != "cost tracking")


@pytest.mark.asyncio
async def test_call_options_reach_every_call():
    provider = GoodProvider()
    config = smoke.SmokeConfig(call_options={"output_config": {"effort": "low"}})

    await smoke.run_checks(provider, config, Budget(1.0))

    assert provider.calls
    assert all(call.get("output_config") == {"effort": "low"} for call in provider.calls)


@pytest.mark.asyncio
async def test_failures_are_reported_and_the_rest_still_run():
    results = await smoke.run_checks(BrokenProvider(), smoke.SmokeConfig(), Budget(1.0))

    by_name = {r.name: r for r in results}
    assert by_name["complete"].status == "FAIL"
    assert "RuntimeError: tools are broken" in by_name["tool loop"].detail
    assert by_name["streaming"].status == "PASS"
    assert len(results) == 7


@pytest.mark.asyncio
async def test_the_spending_cap_stops_checks():
    results = await smoke.run_checks(GoodProvider(), smoke.SmokeConfig(), Budget(0.0025))

    stopped = [r for r in results if "spending cap" in r.detail]
    assert stopped
    assert all(r.status == "FAIL" for r in stopped)


@pytest.mark.asyncio
async def test_unpriced_model_warns_about_cost():
    provider = GoodProvider()
    provider.default_model = "my-local-model"

    results = await smoke.run_checks(provider, smoke.SmokeConfig(), Budget(1.0))

    assert results[-1].name == "cost tracking"
    assert results[-1].status == "WARN"


@pytest.mark.asyncio
async def test_main_reports_and_sets_the_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(smoke, "_make_provider", lambda name, model: GoodProvider())
    assert await smoke.main(["--provider", "anthropic"]) == 0
    out = capsys.readouterr().out
    assert "PASS  tool loop" in out
    assert "All checks passed." in out

    monkeypatch.setattr(smoke, "_make_provider", lambda name, model: BrokenProvider())
    assert await smoke.main(["--provider", "anthropic"]) == 1
    assert "Some checks FAILED." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_main_without_keys_explains_what_to_set(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert await smoke.main([]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_batch_check_runs_only_when_asked(monkeypatch):
    class Batching(GoodProvider):
        async def complete_batch(self, requests, **kwargs):  # type: ignore[no-untyped-def]
            return [Response(content="one"), Response(content="two")]

    plain = await smoke.run_checks(Batching(), smoke.SmokeConfig(), Budget(1.0))
    batched = await smoke.run_checks(Batching(), smoke.SmokeConfig(batch=True), Budget(1.0))

    assert "batch" not in {r.name for r in plain}
    assert {r.name: r.status for r in batched}["batch"] == "PASS"


def test_long_system_prompt_is_long_enough_to_cache_everywhere():
    # 4,096 tokens is the largest minimum (older models); ~4 characters per token.
    assert len(smoke._long_system_prompt()) > 4 * 4_096
