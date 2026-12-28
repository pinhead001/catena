"""Anthropic provider implementation."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any, Literal

from catena.batch import BATCH_DISCOUNT, BatchItemError, custom_id, in_order, index_of
from catena.models import Message, Response, Role, StreamChunk, ToolCall, Usage, calculate_cost
from catena.providers.base import Provider
from catena.tools import Tool, tool_choice_instruction


def _split_system_and_messages(
    messages: list[Message], system: str | None
) -> tuple[str | None, list[dict[str, Any]]]:
    """Collect system text and convert the rest to Anthropic's format."""
    system_parts: list[str] = []
    chat_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.role.value if isinstance(msg.role, Role) else msg.role
        if role == "system":
            system_parts.append(msg.content)
        elif role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
            }
            previous = chat_messages[-1] if chat_messages else None
            # The API wants all results for one assistant turn in a single user message.
            if previous and previous["role"] == "user" and isinstance(previous["content"], list):
                previous["content"].append(result)
            else:
                chat_messages.append({"role": "user", "content": [result]})
        elif role == "assistant" and not msg.content and not msg.tool_calls:
            # A reply with no text (a refusal, or output cut off while thinking):
            # the API rejects empty turns, and there is nothing in it to send.
            continue
        elif role == "assistant" and msg.tool_calls:
            blocks: list[dict[str, Any]] = (
                [{"type": "text", "text": msg.content}] if msg.content else []
            )
            blocks += [
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                for call in msg.tool_calls
            ]
            chat_messages.append({"role": "assistant", "content": blocks})
        else:
            chat_messages.append({"role": role, "content": msg.content})

    if system:
        system_parts.append(system)

    if not chat_messages:
        raise ValueError("Anthropic needs at least one user message besides the system prompt")

    return "\n\n".join(system_parts) or None, chat_messages


def _request_kwargs(
    model: str,
    messages: list[Message],
    system: str | None,
    temperature: float | None,
    max_tokens: int | None,
) -> dict[str, Any]:
    """Build the arguments shared by messages.create() and messages.stream()."""
    system_msg, chat_messages = _split_system_and_messages(messages, system)
    request: dict[str, Any] = {
        "model": model,
        "messages": chat_messages,
        # Current models always think, and thinking counts toward max_tokens.
        "max_tokens": max_tokens or 16000,
    }
    if system_msg:
        request["system"] = system_msg
    if temperature is not None:
        request["temperature"] = temperature
    return request


PromptCache = bool | Literal["5m", "1h"]


def _cache_control(prompt_cache: PromptCache) -> dict[str, str] | None:
    """The cache_control marker for a prompt_cache setting (None: caching off)."""
    if prompt_cache is False:
        return None
    if prompt_cache is True or prompt_cache == "5m":
        return {"type": "ephemeral"}
    if prompt_cache == "1h":
        return {"type": "ephemeral", "ttl": "1h"}
    raise ValueError(f'prompt_cache must be True, False, "5m" or "1h", got {prompt_cache!r}')


def _add_cache_breakpoints(request: dict[str, Any], marker: dict[str, str]) -> None:
    """Mark the end of the fixed prefix and the end of the conversation for caching.

    The first breakpoint (on the system prompt, or the last tool when there is
    no system prompt) caches tools and system together; the second, on the last
    block of the last message, lets the next request reread everything so far.
    """
    if request.get("system"):
        request["system"] = [{"type": "text", "text": request["system"], "cache_control": marker}]
    elif request.get("tools"):
        *earlier, last_tool = request["tools"]
        request["tools"] = [*earlier, {**last_tool, "cache_control": marker}]

    # Write every message as blocks, so a turn sent now as the marked last
    # message reappears byte for byte as history in the next request.
    for message in request["messages"]:
        if isinstance(message["content"], str) and message["content"]:
            message["content"] = [{"type": "text", "text": message["content"]}]

    last = request["messages"][-1]
    content = last["content"]
    if content and not isinstance(content, str):  # an empty turn has no block to mark
        last["content"] = [*content[:-1], {**content[-1], "cache_control": marker}]


def _tool_kwargs(
    tools: list[Tool] | None, tool_choice: str | None, system: str | None
) -> tuple[dict[str, Any], str | None]:
    """Tool arguments for a request, and the system prompt they imply."""
    request: dict[str, Any] = {}
    if tools:
        request["tools"] = [t.to_anthropic() for t in tools]
    if tool_choice == "none":
        request["tool_choice"] = {"type": "none"}
    elif tool_choice:
        # Current Claude models reject forced tool_choice ("tool"/"any") with a 400,
        # so ask in the system prompt and leave the choice on auto.
        request["tool_choice"] = {"type": "auto"}
        instruction = tool_choice_instruction(tool_choice)
        if instruction:
            system = f"{system}\n\n{instruction}" if system else instruction
    return request, system


def _usage(usage: Any, model_name: str) -> Usage:
    """Catena usage from Anthropic's, where input_tokens excludes cached tokens."""
    cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
    breakdown = getattr(usage, "cache_creation", None)
    long_writes = getattr(breakdown, "ephemeral_1h_input_tokens", None) or 0
    input_tokens = usage.input_tokens + cache_read + cache_write
    return Usage(
        input_tokens=input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=calculate_cost(
            model_name,
            input_tokens,
            usage.output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_long_tokens=long_writes,
        ),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def _to_response(message: Any, model_name: str) -> Response:
    """Convert an Anthropic message to a Response; thinking blocks are left out."""
    content = ""
    tool_calls: list[ToolCall] = []
    for block in message.content:
        if getattr(block, "type", None) == "text":
            content += block.text
        elif getattr(block, "type", None) == "tool_use":
            tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))

    return Response(
        content=content,
        model=model_name,
        usage=_usage(message.usage, model_name),
        metadata={"stop_reason": message.stop_reason},
        tool_calls=tool_calls,
    )


class AnthropicProvider(Provider):
    """Anthropic Claude API provider.

    `prompt_cache` turns on Anthropic's prompt caching: True (or "5m") keeps
    cached prompts for five minutes from their last use, "1h" for an hour.
    Each call then rereads the earlier conversation, tools and system prompt
    from the cache at a tenth of the input price or less, which pays off from
    the second call that shares them (a chain's next step, a tool loop's next
    turn). Writing to the cache costs 1.25x input (2x for "1h"). Prompts under
    the model's minimum (512 to 4096 tokens) are not cached. Any call can
    override it with `prompt_cache=`.

    `client` takes an async client you made yourself, such as
    `AsyncAnthropic` with its own timeout, retries or HTTP settings.

    Example:
        ```python
        from catena import providers

        provider = providers.anthropic()  # claude-opus-5-5
        response = await provider.complete([Message.user("Hello!")])
        ```
    """

    provider_name = "anthropic"  # gen_ai.provider.name in traces

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-opus-5-5",
        prompt_cache: PromptCache = False,
        client: Any = None,
    ) -> None:
        if client is not None and api_key:
            raise ValueError("Set api_key on the client itself, not beside client=")
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "Anthropic package not installed. Install with: pip install catena-ai[anthropic]"
            )

        _cache_control(prompt_cache)  # reject a bad value now, not on the first call
        self.default_model = model
        self.prompt_cache = prompt_cache
        self._client: AsyncAnthropic = client or AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
        )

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
        prompt_cache: PromptCache | None = None,
        **kwargs: Any,
    ) -> Response:
        """Generate a completion using Anthropic Claude.

        `temperature` is sent only when given: current Claude models reject it.
        `prompt_cache` overrides the provider's setting for this call.
        """
        model_name = model or self.default_model
        request = self._request(
            model_name, messages, system, temperature, max_tokens, tools, tool_choice, prompt_cache
        )
        response = await self._client.messages.create(**request, **kwargs)
        return _to_response(response, model_name)

    def _request(
        self,
        model_name: str,
        messages: list[Message],
        system: str | None,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[Tool] | None,
        tool_choice: str | None,
        prompt_cache: PromptCache | None,
    ) -> dict[str, Any]:
        """The request arguments shared by complete() and stream()."""
        tool_kwargs, system = _tool_kwargs(tools, tool_choice, system)
        request = {
            **_request_kwargs(model_name, messages, system, temperature, max_tokens),
            **tool_kwargs,
        }
        marker = _cache_control(self.prompt_cache if prompt_cache is None else prompt_cache)
        if marker is not None:
            _add_cache_breakpoints(request, marker)
        return request

    async def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system: str | None = None,
        tools: list[Tool] | None = None,
        tool_choice: str | None = None,
        prompt_cache: PromptCache | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion using Anthropic Claude."""
        model_name = model or self.default_model
        request = self._request(
            model_name, messages, system, temperature, max_tokens, tools, tool_choice, prompt_cache
        )
        async with self._client.messages.stream(**request, **kwargs) as stream:
            async for text in stream.text_stream:
                yield StreamChunk(delta=text)

            final = _to_response(await stream.get_final_message(), model_name)
            yield StreamChunk(
                done=True,
                finish_reason=final.metadata["stop_reason"],
                usage=final.usage,
                response=final,
            )

    async def _submit_batch(self, requests: list[list[Message]], kwargs: dict[str, Any]) -> str:
        """Submit a Message Batch; each request is built exactly as complete() builds it."""
        options = dict(kwargs)
        model_name = options.pop("model", None) or self.default_model
        named = {
            name: options.pop(name, None)
            for name in ("system", "temperature", "max_tokens", "tools", "tool_choice")
        }
        prompt_cache = options.pop("prompt_cache", None)
        batch_requests: list[Any] = [
            {
                "custom_id": custom_id(index),
                "params": {
                    **self._request(
                        model_name,
                        messages,
                        named["system"],
                        named["temperature"],
                        named["max_tokens"],
                        named["tools"],
                        named["tool_choice"],
                        prompt_cache,
                    ),
                    **options,
                },
            }
            for index, messages in enumerate(requests)
        ]
        batch = await self._client.messages.batches.create(requests=batch_requests)
        return str(batch.id)

    async def _batch_finished(self, batch_id: str) -> bool:
        batch = await self._client.messages.batches.retrieve(batch_id)
        return bool(batch.processing_status == "ended")

    async def _batch_results(self, batch_id: str) -> list[Response | BatchItemError]:
        counts = (await self._client.messages.batches.retrieve(batch_id)).request_counts
        total = (
            counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
        )
        found: dict[int, Response | BatchItemError] = {}
        async for item in await self._client.messages.batches.results(batch_id):
            index = index_of(item.custom_id)
            result = item.result
            if result.type == "succeeded":
                response = _to_response(result.message, result.message.model)
                response.usage.cost_usd *= BATCH_DISCOUNT
                response.metadata["batch_id"] = batch_id
                found[index] = response
            elif result.type == "errored":
                error = result.error.error
                found[index] = BatchItemError(
                    index,
                    "errored",
                    f"{error.type}: {error.message}",
                    retryable=error.type != "invalid_request_error",
                )
            else:
                found[index] = BatchItemError(index, result.type, "the batch ended before it ran")
        return in_order(found, total)

    async def __aexit__(self, *args: Any) -> None:
        await self._client.close()
