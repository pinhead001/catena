"""Tests for OpenTelemetry tracing."""

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode  # noqa: E402

from catena import (  # noqa: E402
    Chain,
    Context,
    Message,
    Provider,
    Response,
    StreamChunk,
    ToolCall,
    Usage,
    telemetry,
    tool,
)


class TracedProvider(Provider):
    provider_name = "test-provider"
    default_model = "test-model"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.turn = 0

    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        if self.fail:
            raise RuntimeError("upstream down")
        self.turn += 1
        calls = [ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})]
        return Response(
            content="ok",
            model="test-model-2026",
            usage=Usage(
                input_tokens=100,
                output_tokens=10,
                cost_usd=0.01,
                cache_read_tokens=80,
                cache_write_tokens=5,
            ),
            metadata={"stop_reason": "end_turn"},
            tool_calls=calls if kwargs.get("tools") and self.turn == 1 else [],
        )

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        response = Response(content="hi", usage=Usage(input_tokens=5, output_tokens=2))
        yield StreamChunk(delta="hi")
        yield StreamChunk(done=True, usage=response.usage, response=response)


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    telemetry.instrument(provider)
    try:
        yield exporter
    finally:
        telemetry.uninstrument()


def _by_name(exporter):
    return {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.asyncio
async def test_chain_run_step_and_model_call_spans_nest(spans):
    provider = TracedProvider()
    chain = Chain(name="support")

    @chain.step()
    async def answer(ctx: Context) -> Context:
        ctx.add_response(await provider.complete(ctx.messages, max_tokens=500))
        return ctx

    await chain.run("hi")

    found = _by_name(spans)
    run = found["invoke_workflow support"]
    step = found["step answer"]
    call = found["chat test-model"]
    assert step.parent.span_id == run.context.span_id
    assert call.parent.span_id == step.context.span_id

    assert run.attributes["gen_ai.operation.name"] == "invoke_workflow"
    assert run.attributes["gen_ai.workflow.name"] == "support"
    assert run.attributes["catena.cost_usd"] == pytest.approx(0.01)
    assert step.attributes["gen_ai.usage.input_tokens"] == 100

    assert call.attributes["gen_ai.operation.name"] == "chat"
    assert call.attributes["gen_ai.provider.name"] == "test-provider"
    assert call.attributes["gen_ai.request.model"] == "test-model"
    assert call.attributes["gen_ai.request.max_tokens"] == 500
    assert call.attributes["gen_ai.response.model"] == "test-model-2026"
    assert call.attributes["gen_ai.response.finish_reasons"] == ("end_turn",)
    assert call.attributes["gen_ai.usage.output_tokens"] == 10
    assert call.attributes["gen_ai.usage.cache_read.input_tokens"] == 80
    assert call.attributes["gen_ai.usage.cache_creation.input_tokens"] == 5
    assert call.attributes["catena.cost_usd"] == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_failures_are_marked_on_every_span(spans):
    provider = TracedProvider(fail=True)
    chain = Chain(name="flaky")

    @chain.step(retries=0)
    async def answer(ctx: Context) -> Context:
        ctx.add_response(await provider.complete(ctx.messages))
        return ctx

    with pytest.raises(RuntimeError):
        await chain.run("hi")

    for span in spans.get_finished_spans():
        assert span.status.status_code == StatusCode.ERROR, span.name
        assert any(event.name == "exception" for event in span.events), span.name


@pytest.mark.asyncio
async def test_tool_loop_records_tool_spans(spans):
    @tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    @tool
    def broken() -> str:
        """Always fails."""
        raise ValueError("nope")

    provider = TracedProvider()
    await provider.run_tools([Message.user("1+2?")], tools=[add, broken])

    found = _by_name(spans)
    assert found["execute_tool add"].attributes["gen_ai.tool.name"] == "add"
    assert found["execute_tool add"].attributes["gen_ai.tool.call.id"] == "c1"
    assert found["execute_tool add"].status.status_code == StatusCode.UNSET
    assert len([s for s in spans.get_finished_spans() if s.name.startswith("chat")]) == 2


@pytest.mark.asyncio
async def test_failed_tool_call_is_marked(spans):
    from catena.tools import run_tool_calls

    @tool
    def broken() -> str:
        """Always fails."""
        raise ValueError("nope")

    await run_tool_calls([broken], [ToolCall(id="c9", name="broken")])

    span = _by_name(spans)["execute_tool broken"]
    assert span.status.status_code == StatusCode.ERROR
    assert "nope" in span.status.description


@pytest.mark.asyncio
async def test_stream_span_covers_the_stream(spans):
    provider = TracedProvider()

    chunks = [c async for c in provider.stream([Message.user("hi")])]

    span = _by_name(spans)["chat test-model"]
    assert chunks[-1].done
    assert span.attributes["gen_ai.request.stream"] is True
    assert span.attributes["gen_ai.usage.output_tokens"] == 2
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_stopping_a_stream_early_is_not_an_error(spans):
    provider = TracedProvider()

    stream = provider.stream([Message.user("hi")])
    async for _ in stream:
        break
    await stream.aclose()

    span = _by_name(spans)["chat test-model"]
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_nothing_is_recorded_when_not_instrumented():
    exporter = InMemorySpanExporter()
    provider = TracedProvider()

    await provider.complete([Message.user("hi")])

    assert not telemetry.is_instrumented()
    assert exporter.get_finished_spans() == ()


def test_prompts_and_replies_are_never_recorded():
    import inspect

    source = inspect.getsource(telemetry)
    assert "gen_ai.input.messages" not in source
    assert "gen_ai.output.messages" not in source


@pytest.mark.asyncio
async def test_tool_returning_text_that_starts_with_error_is_not_a_failure(spans):
    from catena.tools import run_tool_calls

    @tool
    def report() -> str:
        """Returns a report."""
        return "Error: none found, all systems normal"

    await run_tool_calls([report], [ToolCall(id="c1", name="report")])

    assert _by_name(spans)["execute_tool report"].status.status_code == StatusCode.UNSET
