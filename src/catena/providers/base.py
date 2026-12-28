"""Base provider interface."""

from __future__ import annotations

import asyncio
import functools
import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar

from catena import events, telemetry
from catena.batch import BatchItemError, wait_until
from catena.budget import BudgetExceededError, budget, charge_budgets, check_budgets
from catena.models import Message, Response, StreamChunk, Usage, calculate_cost
from catena.structured import (
    StructuredOutputError,
    StructuredResponse,
    T,
    parse_output,
    schema_tool,
)
from catena.tools import Tool, ToolLoopError, ToolRun, run_tool_calls

if TYPE_CHECKING:
    from catena.middleware.cache import Cache

ProviderT = TypeVar("ProviderT", bound="Provider")

# Set while a provider call is being metered, so a provider whose complete()
# calls another's (a subclass calling super(), a router) is charged once.
_metering: ContextVar[bool] = ContextVar("catena_metering", default=False)


def _metered_complete(
    complete: Callable[..., Awaitable[Response]],
) -> Callable[..., Awaitable[Response]]:
    """Wrap a provider's complete(): check budgets before the call, charge them after."""

    @functools.wraps(complete)
    async def metered(self: Provider, messages: list[Message], **kwargs: Any) -> Response:
        if _metering.get():
            return await complete(self, messages, **kwargs)
        check_budgets()
        attributes = telemetry.model_call_attributes(self, kwargs, stream=False)
        model = attributes[telemetry.REQUEST_MODEL]
        started = time.time()
        token = _metering.set(True)
        try:
            with telemetry.span(f"chat {model}", attributes) as span:
                response = await complete(self, messages, **kwargs)
                telemetry.record_response(span, response)
        except BaseException as e:
            _record_failure(self, model, started, e, messages, kwargs)
            raise
        finally:
            _metering.reset(token)
        charge_budgets(response.usage.cost_usd)
        events.call_event(self, response.model or model, started, status="ok", usage=response.usage)
        return response

    return metered


def _metered_stream(
    stream: Callable[..., AsyncIterator[StreamChunk]],
) -> Callable[..., AsyncIterator[StreamChunk]]:
    """Wrap a provider's stream(): check budgets first, charge the final chunk's usage."""

    @functools.wraps(stream)
    async def metered(
        self: Provider, messages: list[Message], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        check_budgets()
        attributes = telemetry.model_call_attributes(self, kwargs, stream=True)
        model = attributes[telemetry.REQUEST_MODEL]
        span = telemetry.start_span(f"chat {model}", attributes)
        started = time.time()
        error: BaseException | None = None
        received = 0  # characters of reply so far
        finished = False
        try:
            async for chunk in stream(self, messages, **kwargs):
                # A stream that wraps another passes the same final chunk through:
                # charge it once.
                received += len(chunk.delta)
                finished = finished or chunk.done
                if chunk.done and chunk.usage and not chunk.__dict__.get("_catena_charged"):
                    chunk.__dict__["_catena_charged"] = True
                    charge_budgets(chunk.usage.cost_usd)
                    if chunk.response is not None:
                        telemetry.record_response(span, chunk.response)
                        model = chunk.response.model or model
                    else:
                        telemetry.set_usage(span, chunk.usage)
                    events.call_event(
                        self, model, started, status="ok", usage=chunk.usage, stream=True
                    )
                yield chunk
        except GeneratorExit:
            raise  # the caller stopped reading early: not a failure
        except BaseException as e:
            error = e
            if not (finished and _cut_off(e)):  # a finished reply is already recorded
                _record_failure(self, model, started, e, messages, kwargs, received, stream=True)
            raise
        finally:
            telemetry.end_span(span, error)

    return metered


_CHARS_PER_TOKEN = 4  # a rough average for English text


def _cut_off(error: BaseException) -> bool:
    """Whether a call was stopped while the provider may still have been working on it."""
    return (
        isinstance(error, (asyncio.CancelledError, TimeoutError))
        # What the OpenAI and Anthropic SDKs raise when a request times out.
        or type(error).__name__ == "APITimeoutError"
    )


def _estimated_usage(
    model: str, messages: list[Message], system: str | None, received: int
) -> Usage:
    """Usage of a call that never reported any, from the length of its text."""
    prompt = len(system or "") + sum(
        len(m.content) + sum(len(str(tc.arguments)) for tc in m.tool_calls or []) for m in messages
    )
    input_tokens = prompt // _CHARS_PER_TOKEN
    output_tokens = received // _CHARS_PER_TOKEN
    return Usage(input_tokens, output_tokens, calculate_cost(model, input_tokens, output_tokens))


def _record_failure(
    provider: Provider,
    model: str,
    started: float,
    error: BaseException,
    messages: list[Message],
    kwargs: dict[str, Any],
    received: int = 0,
    *,
    stream: bool = False,
) -> None:
    """Report a failed call. One that was cut off may still be billed: charge an estimate."""
    if not _cut_off(error):
        if isinstance(error, Exception):
            events.call_event(
                provider, model, started, status="error", error=_describe(error), stream=stream
            )
        return
    if error.__dict__.get("_catena_charged"):  # by the provider this one wraps
        return
    error.__dict__["_catena_charged"] = True
    usage = _estimated_usage(model, messages, kwargs.get("system"), received)
    charge_budgets(usage.cost_usd)
    events.call_event(
        provider,
        model,
        started,
        status="error",
        error=f"Cut off before the reply finished ({_describe(error)}); usage is estimated",
        usage=usage,
        stream=stream,
    )


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


class Provider(ABC):
    """Abstract base class for LLM providers.

    Subclasses implement `complete()` and `stream()`. Every call through them
    is metered: it is checked against the budgets in force (see
    `catena.budget`) and charged to them.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "complete" in cls.__dict__ and not getattr(
            cls.__dict__["complete"], "__isabstractmethod__", False
        ):
            cls.complete = _metered_complete(cls.__dict__["complete"])  # type: ignore[method-assign, assignment]
        if "stream" in cls.__dict__ and not getattr(
            cls.__dict__["stream"], "__isabstractmethod__", False
        ):
            cls.stream = _metered_stream(cls.__dict__["stream"])  # type: ignore[method-assign]

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system: str | None = None,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Response:
        """Generate a completion from the given messages.

        Args:
            messages: Conversation history
            model: Model to use (provider-specific)
            system: System prompt, added after any system messages in `messages`
            temperature: Sampling temperature; the model's default when omitted
            max_tokens: Maximum tokens to generate
            tools: Tools the model may call
            tool_choice: "auto", "none", "required", or the name of one tool to call
            **kwargs: Provider-specific options

        Returns:
            Response with content and usage statistics
        """
        ...

    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system: str | None = None,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from the given messages.

        Yields `StreamChunk`s as text arrives, then a final chunk with
        `done=True`, the total `usage`, and the complete `response`
        (including any tool calls the model made).
        """
        ...

    async def complete_structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        retries: int = 2,
        **kwargs: Any,
    ) -> StructuredResponse[T]:
        """Generate output validated against a Pydantic model.

        The model is asked to call a tool whose parameters are `schema`'s JSON
        schema. Invalid output is sent back to the model with the validation
        error, up to `retries` more times.

        Example:
            ```python
            class Invoice(BaseModel):
                company: str
                amount: float

            result = await provider.complete_structured(messages, schema=Invoice)
            result.output.amount  # float
            ```
        """
        try:
            from pydantic import ValidationError
        except ImportError:
            raise ImportError(
                "Structured output needs Pydantic. "
                'Install with: pip install "catena-ai[structured]"'
            ) from None

        if retries < 0:
            raise ValueError(f"retries must be >= 0, got {retries}")
        if "tools" in kwargs or "tool_choice" in kwargs:
            raise TypeError(
                "complete_structured() sets tools and tool_choice itself; don't pass them"
            )

        tool = schema_tool(schema)
        history = list(messages)
        usage = Usage()
        error = ""
        raw = ""

        for attempt in range(1, retries + 2):
            response = await self.complete(history, tools=[tool], tool_choice=tool.name, **kwargs)
            usage = usage + response.usage

            call = next((tc for tc in response.tool_calls if tc.name == tool.name), None)
            if call is None:
                raw = response.content
                error = f"You did not call the {tool.name} tool."
            elif call.error:
                raw = error = call.error
            else:
                raw = json.dumps(call.arguments)
                try:
                    output = parse_output(schema, call.arguments)
                    return StructuredResponse(output=output, usage=usage, attempts=attempt)
                except ValidationError as e:
                    error = f"The arguments failed validation:\n{e}"

            # Hand the failure back the way the model expects: its own turn,
            # then a result for every tool call it made.
            retry = f"Call the {tool.name} tool again with corrected arguments."
            if response.tool_calls:
                history.append(response.message)
                for made in response.tool_calls:
                    feedback = error if made is call or call is None else "Not used."
                    history.append(Message.tool(f"{feedback}\n\n{retry}", tool_call_id=made.id))
            else:
                if raw:
                    history.append(Message.assistant(raw))
                history.append(Message.user(f"{error} {retry}"))

        raise StructuredOutputError(
            f"No valid {schema.__name__} after {retries + 1} attempts: {error}",
            raw_output=raw,
            usage=usage,
        )

    async def run_tools(
        self,
        messages: list[Message],
        tools: list[Tool],
        *,
        max_turns: int = 10,
        tool_choice: str | None = None,
        max_cost_usd: float | None = None,
        **kwargs: Any,
    ) -> ToolRun:
        """Let the model use tools until it answers.

        Calls the model, runs the tools it asks for (in parallel), sends the
        results back, and repeats until the model replies without a tool call.
        A tool that raises is reported to the model as an error so it can
        recover. `tool_choice` applies to the first model call only; `max_turns`
        caps the number of model calls, raising `ToolLoopError` beyond it.
        `max_cost_usd` caps what the loop may spend, raising
        `BudgetExceededError` (with the conversation so far) before the call
        that would start past it.

        Example:
            ```python
            run = await provider.run_tools(ctx.messages, tools=[get_weather])
            ctx.messages = run.messages
            ctx.add_usage(run.usage)
            ```
        """
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")

        history = list(messages)
        usage = Usage()

        with budget(max_cost_usd) if max_cost_usd is not None else nullcontext():
            for turn in range(1, max_turns + 1):
                try:
                    response = await self.complete(
                        history,
                        tools=tools,
                        tool_choice=tool_choice if turn == 1 else None,
                        **kwargs,
                    )
                except BudgetExceededError as e:
                    e.messages = e.messages or history
                    raise
                usage = usage + response.usage
                history.append(response.message)

                if not response.tool_calls:
                    return ToolRun(response=response, messages=history, usage=usage, turns=turn)

                for tool_call_id, content in await run_tool_calls(tools, response.tool_calls):
                    history.append(Message.tool(content, tool_call_id=tool_call_id))

        raise ToolLoopError(
            f"The model was still calling tools after {max_turns} turns",
            messages=history,
            usage=usage,
        )

    async def complete_batch(
        self,
        requests: Sequence[list[Message]],
        *,
        poll_interval: float = 30.0,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[Response | BatchItemError]:
        """Send many independent requests as one batch job, at half the price.

        Each item of `requests` is a conversation; keyword arguments (`model`,
        `system`, `max_tokens`, `tools`, ...) apply to all of them, as for
        `complete()`. The provider answers within 24 hours, usually much
        sooner; this waits, checking every `poll_interval` seconds.

        Returns one `Response` per request, in order, with batch-discounted
        cost; a request that got no answer has a `BatchItemError` in its
        place. With `timeout` (seconds), raises `BatchNotFinishedError` when
        it runs out; the batch keeps running, and `batch_results()` collects
        it later.

        Example:
            ```python
            responses = await provider.complete_batch(
                [[Message.user(f"Summarize: {doc}")] for doc in documents],
                system="Two sentences.",
            )
            ```
        """
        check_budgets()
        batch_id = await self.submit_batch(requests, **kwargs)
        return await self.batch_results(batch_id, poll_interval=poll_interval, timeout=timeout)

    async def submit_batch(self, requests: Sequence[list[Message]], **kwargs: Any) -> str:
        """Start a batch job without waiting for it; returns its id for `batch_results()`."""
        if not requests:
            raise ValueError("A batch needs at least one request")
        check_budgets()
        return await self._submit_batch(list(requests), kwargs)

    async def batch_results(
        self, batch_id: str, *, poll_interval: float = 30.0, timeout: float | None = None
    ) -> list[Response | BatchItemError]:
        """Wait for a batch job and return its results, in request order.

        Charges the batch's cost to the budgets in force.
        """
        await wait_until(lambda: self._batch_finished(batch_id), batch_id, poll_interval, timeout)
        results = await self._batch_results(batch_id)
        charge_budgets(sum(r.usage.cost_usd for r in results if isinstance(r, Response)))
        now = time.time()
        for result in results:
            if isinstance(result, Response):
                events.call_event(
                    self, result.model, now, status="ok", usage=result.usage, batch=True
                )
            else:
                model = getattr(self, "default_model", "unknown")
                events.call_event(self, model, now, status="error", error=str(result), batch=True)
        return results

    async def _submit_batch(self, requests: list[list[Message]], kwargs: dict[str, Any]) -> str:
        raise NotImplementedError(
            f"{type(self).__name__} has no batch API; "
            "use map_parallel() to run requests concurrently instead"
        )

    async def _batch_finished(self, batch_id: str) -> bool:
        raise NotImplementedError

    async def _batch_results(self, batch_id: str) -> list[Response | BatchItemError]:
        raise NotImplementedError

    def cached(self: ProviderT, cache: Cache, ttl: float | None = None) -> ProviderT:
        """Serve repeated `complete()` calls from `cache`; returns this provider.

        Covers everything built on `complete()`: `run_tools()` and
        `complete_structured()` too. Streaming is not cached.

        Example:
            ```python
            provider = providers.openai().cached(MemoryCache())
            ```
        """
        self.complete = cache.wrap(self.complete, ttl)  # type: ignore[method-assign]
        return self

    async def __aenter__(self) -> Provider:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass
