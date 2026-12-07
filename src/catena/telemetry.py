"""OpenTelemetry tracing for chain runs, steps, model calls and tool calls.

Turn it on once at startup:

```python
from catena import telemetry

telemetry.instrument()  # uses the global TracerProvider you configured
```

Spans follow the OpenTelemetry GenAI semantic conventions where they apply
(`gen_ai.*` attributes), plus `catena.cost_usd` for what each span spent.
Prompts and replies are never recorded. Needs `pip install "catena-ai[otel]"`
and an OpenTelemetry SDK and exporter of your choice.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from opentelemetry.trace import Span, Tracer, TracerProvider

    from catena.models import Response, Usage

_tracer: Tracer | None = None

# Attribute names from the OpenTelemetry GenAI semantic conventions.
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
REQUEST_MODEL = "gen_ai.request.model"
REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
REQUEST_TEMPERATURE = "gen_ai.request.temperature"
REQUEST_STREAM = "gen_ai.request.stream"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
CACHE_WRITE_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
WORKFLOW_NAME = "gen_ai.workflow.name"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
# Catena's own.
COST_USD = "catena.cost_usd"
STEP_NAME = "catena.step.name"


def instrument(tracer_provider: TracerProvider | None = None) -> None:
    """Start recording spans, through `tracer_provider` or the global one.

    Each chain run becomes an `invoke_workflow` span holding a span per
    step, and each model call a `chat` span (inside the step that made it)
    with the model, token counts, cache tokens and cost. Tools run by
    `run_tools()` get `execute_tool` spans.
    """
    global _tracer
    try:
        from opentelemetry import trace
    except ImportError:
        raise ImportError(
            'OpenTelemetry is not installed. Install with: pip install "catena-ai[otel]"'
        ) from None
    from catena import __version__

    _tracer = trace.get_tracer("catena", __version__, tracer_provider=tracer_provider)


def uninstrument() -> None:
    """Stop recording spans."""
    global _tracer
    _tracer = None


def is_instrumented() -> bool:
    return _tracer is not None


@contextmanager
def span(name: str, attributes: dict[str, Any]) -> Iterator[Span | None]:
    """A span when tracing is on (recording errors on it), otherwise nothing."""
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name, attributes=attributes) as current:
        yield current


def start_span(name: str, attributes: dict[str, Any]) -> Span | None:
    """A span that is not made current, for work that yields (streams); end it yourself."""
    if _tracer is None:
        return None
    return _tracer.start_span(name, attributes=attributes)


def end_span(current: Span | None, error: BaseException | None = None) -> None:
    """End a span from `start_span`, marking it failed if `error` is given."""
    if current is None:
        return
    if error is not None:
        from opentelemetry.trace import Status, StatusCode

        current.record_exception(error)
        current.set_status(Status(StatusCode.ERROR, str(error)))
    current.end()


def set_usage(current: Span | None, usage: Usage) -> None:
    """Record tokens and cost on a span."""
    if current is None:
        return
    current.set_attribute(INPUT_TOKENS, usage.input_tokens)
    current.set_attribute(OUTPUT_TOKENS, usage.output_tokens)
    if usage.cache_read_tokens:
        current.set_attribute(CACHE_READ_TOKENS, usage.cache_read_tokens)
    if usage.cache_write_tokens:
        current.set_attribute(CACHE_WRITE_TOKENS, usage.cache_write_tokens)
    current.set_attribute(COST_USD, usage.cost_usd)


def model_call_attributes(provider: Any, kwargs: dict[str, Any], stream: bool) -> dict[str, Any]:
    """The request attributes of a `chat` span."""
    attributes: dict[str, Any] = {
        OPERATION: "chat",
        PROVIDER: getattr(provider, "provider_name", type(provider).__name__.lower()),
        REQUEST_MODEL: kwargs.get("model") or getattr(provider, "default_model", "unknown"),
    }
    if kwargs.get("max_tokens") is not None:
        attributes[REQUEST_MAX_TOKENS] = kwargs["max_tokens"]
    if kwargs.get("temperature") is not None:
        attributes[REQUEST_TEMPERATURE] = kwargs["temperature"]
    if stream:
        attributes[REQUEST_STREAM] = True
    return attributes


def record_response(current: Span | None, response: Response) -> None:
    """Record a model reply on its `chat` span."""
    if current is None:
        return
    if response.model:
        current.set_attribute(RESPONSE_MODEL, response.model)
    reason = response.metadata.get("finish_reason") or response.metadata.get("stop_reason")
    if reason:
        current.set_attribute(RESPONSE_FINISH_REASONS, [str(reason)])
    set_usage(current, response.usage)
