"""OpenAI provider implementation."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

from catena.batch import BATCH_DISCOUNT, BatchItemError, custom_id, in_order, index_of
from catena.models import Message, Response, Role, StreamChunk, ToolCall, Usage, calculate_cost
from catena.providers.base import Provider
from catena.tools import Tool


def _parse_tool_call(id: str, name: str, raw_arguments: str | None) -> ToolCall:
    """Parse tool-call arguments, recording bad JSON on the call instead of raising."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as e:
        error = f"Arguments were not valid JSON ({e}): {raw_arguments}"
        return ToolCall(id=id, name=name, error=error)
    if not isinstance(arguments, dict):
        error = f"Arguments must be a JSON object: {raw_arguments}"
        return ToolCall(id=id, name=name, error=error)
    return ToolCall(id=id, name=name, arguments=arguments)


def _to_openai_messages(messages: list[Message], system: str | None = None) -> list[dict[str, Any]]:
    """Convert to Chat Completions messages, including tool calls and tool results.

    `system` becomes a system message placed after any that open the conversation.
    """
    if system:
        leading = 0
        while leading < len(messages) and messages[leading].role in (Role.SYSTEM, "system"):
            leading += 1
        messages = [*messages[:leading], Message.system(system), *messages[leading:]]

    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.role.value if isinstance(msg.role, Role) else msg.role
        if role == "tool":
            converted.append(
                {"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.content}
            )
        elif role == "assistant" and msg.tool_calls:
            converted.append(
                {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in msg.tool_calls
                    ],
                }
            )
        else:
            converted.append({"role": role, "content": msg.content})
    return converted


def _request_kwargs(
    model: str,
    messages: list[Message],
    system: str | None,
    temperature: float | None,
    max_tokens: int | None,
    max_tokens_name: str = "max_completion_tokens",
) -> dict[str, Any]:
    """Build the arguments shared by complete() and stream()."""
    request: dict[str, Any] = {
        "model": model,
        "messages": _to_openai_messages(messages, system),
    }
    # Sent only when given: reasoning models reject a non-default temperature.
    if temperature is not None:
        request["temperature"] = temperature
    if max_tokens is not None:
        request[max_tokens_name] = max_tokens
    return request


def _usage(usage: Any, model_name: str, long_retention: bool) -> Usage:
    """Catena usage from OpenAI's; prompt_tokens already counts cached tokens."""
    if usage is None:
        return Usage()
    details = getattr(usage, "prompt_tokens_details", None)
    cache_read = getattr(details, "cached_tokens", None) or 0
    cache_write = getattr(details, "cache_write_tokens", None) or 0
    return Usage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cost_usd=calculate_cost(
            model_name,
            usage.prompt_tokens,
            usage.completion_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_long_tokens=cache_write if long_retention else 0,
        ),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def _tool_kwargs(tools: list[Tool] | None, tool_choice: str | None) -> dict[str, Any]:
    request: dict[str, Any] = {}
    if tools:
        request["tools"] = [t.to_openai() for t in tools]
    if tool_choice in ("auto", "none", "required"):
        request["tool_choice"] = tool_choice
    elif tool_choice:
        request["tool_choice"] = {"type": "function", "function": {"name": tool_choice}}
    return request


def _to_response(completion: Any, model_name: str, long_retention: bool) -> Response:
    """Convert a chat completion to a Response."""
    message = completion.choices[0].message
    tool_calls = [
        _parse_tool_call(tc.id, tc.function.name, tc.function.arguments)
        for tc in (message.tool_calls or [])
        if tc.type == "function"
    ]
    metadata: dict[str, Any] = {"finish_reason": completion.choices[0].finish_reason}
    if getattr(message, "refusal", None):
        metadata["refusal"] = message.refusal  # the model declined; content is empty
    return Response(
        content=message.content or "",
        model=model_name,
        usage=_usage(completion.usage, model_name, long_retention),
        metadata=metadata,
        tool_calls=tool_calls,
    )


class OpenAIProvider(Provider):
    """OpenAI API provider, or any server with an OpenAI-compatible API (`base_url`).

    OpenAI caches long prompts on its own; cache reads and writes show up in
    each response's usage and cost. `client` takes an async client you made
    yourself: `AsyncAzureOpenAI`, or `AsyncOpenAI` with its own timeout,
    retries or HTTP settings.

    Example:
        ```python
        from catena import providers

        provider = providers.openai()  # gpt-6.2-sol
        response = await provider.complete([Message.user("Hello!")])
        ```
    """

    provider_name = "openai"  # gen_ai.provider.name in traces

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-6.2-sol",
        base_url: str | None = None,
        client: Any = None,
    ) -> None:
        if client is not None and (api_key or base_url):
            raise ValueError("Set api_key and base_url on the client itself, not beside client=")
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install catena-ai[openai]"
            )

        self.default_model = model
        self._client: AsyncOpenAI = client or AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url,
        )
        # OpenAI takes max_completion_tokens (max_tokens is deprecated and rejected
        # by reasoning models); compatible servers may know only max_tokens.
        self._batch_retention: dict[str, bool] = {}  # batch id -> 24h cache retention
        if client is not None:
            server: str | None = str(client.base_url)
        else:
            server = base_url or os.environ.get("OPENAI_BASE_URL")
        is_openai = server is None or "api.openai.com" in server
        self._max_tokens_name = "max_completion_tokens" if is_openai else "max_tokens"

    def _request(
        self,
        model_name: str,
        messages: list[Message],
        system: str | None,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[Tool] | None,
        tool_choice: str | None,
    ) -> dict[str, Any]:
        """The request arguments shared by complete() and stream()."""
        return {
            **_request_kwargs(
                model_name, messages, system, temperature, max_tokens, self._max_tokens_name
            ),
            **_tool_kwargs(tools, tool_choice),
        }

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
        """Generate a completion using OpenAI.

        `temperature` and `max_tokens` are sent only when given; `max_tokens`
        goes out as `max_completion_tokens` to OpenAI itself. Other keyword
        arguments (`reasoning_effort`, `prompt_cache_key`, ...) are passed through.
        """
        model_name = model or self.default_model

        response = await self._client.chat.completions.create(
            **self._request(
                model_name, messages, system, temperature, max_tokens, tools, tool_choice
            ),
            **kwargs,
        )

        long_retention = kwargs.get("prompt_cache_retention") == "24h"
        return _to_response(response, model_name, long_retention)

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
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion using OpenAI."""
        model_name = model or self.default_model

        response = await self._client.chat.completions.create(
            **self._request(
                model_name, messages, system, temperature, max_tokens, tools, tool_choice
            ),
            stream=True,
            stream_options={"include_usage": True},
            **kwargs,
        )

        finish_reason: str | None = None
        usage_data: Any = None
        content = ""
        # Tool calls arrive in pieces keyed by index: the id and name once,
        # the JSON arguments a fragment at a time.
        pending: dict[int, dict[str, str]] = {}

        async for chunk in response:
            if chunk.usage:
                usage_data = chunk.usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            for piece in getattr(choice.delta, "tool_calls", None) or []:
                call = pending.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
                call["id"] += piece.id or ""
                if piece.function:
                    call["name"] += piece.function.name or ""
                    call["arguments"] += piece.function.arguments or ""
            delta = choice.delta.content or ""
            if delta:
                content += delta
                yield StreamChunk(delta=delta)

        usage = _usage(usage_data, model_name, kwargs.get("prompt_cache_retention") == "24h")
        yield StreamChunk(
            done=True,
            finish_reason=finish_reason,
            usage=usage,
            response=Response(
                content=content,
                model=model_name,
                usage=usage,
                metadata={"finish_reason": finish_reason},
                tool_calls=[
                    _parse_tool_call(call["id"], call["name"], call["arguments"])
                    for _, call in sorted(pending.items())
                ],
            ),
        )

    async def _submit_batch(self, requests: list[list[Message]], kwargs: dict[str, Any]) -> str:
        """Upload the requests as a JSONL file and start a Batch on chat completions."""
        options = dict(kwargs)
        model_name = options.pop("model", None) or self.default_model
        named = {
            name: options.pop(name, None)
            for name in ("system", "temperature", "max_tokens", "tools", "tool_choice")
        }
        lines = [
            json.dumps(
                {
                    "custom_id": custom_id(index),
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        **self._request(
                            model_name,
                            messages,
                            named["system"],
                            named["temperature"],
                            named["max_tokens"],
                            named["tools"],
                            named["tool_choice"],
                        ),
                        **options,
                    },
                }
            )
            for index, messages in enumerate(requests)
        ]
        upload = await self._client.files.create(
            file=("catena-batch.jsonl", "\n".join(lines).encode()), purpose="batch"
        )
        batch = await self._client.batches.create(
            input_file_id=upload.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"created_by": "catena"},
        )
        self._batch_retention[batch.id] = options.get("prompt_cache_retention") == "24h"
        return str(batch.id)

    async def _batch_finished(self, batch_id: str) -> bool:
        batch = await self._client.batches.retrieve(batch_id)
        if batch.status == "failed":
            reasons = (
                "; ".join(e.message or "" for e in (batch.errors.data or []))
                if (batch.errors)
                else "no reason given"
            )
            raise RuntimeError(f"Batch {batch_id} failed: {reasons}")
        return batch.status in ("completed", "expired", "cancelled")

    async def _batch_results(self, batch_id: str) -> list[Response | BatchItemError]:
        from openai.types.chat import ChatCompletion

        batch = await self._client.batches.retrieve(batch_id)
        long_retention = self._batch_retention.get(batch_id, False)
        found: dict[int, Response | BatchItemError] = {}
        for file_id in (batch.output_file_id, batch.error_file_id):
            if not file_id:
                continue
            content = await self._client.files.content(file_id)
            for line in content.text.splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                index = index_of(item["custom_id"])
                reply = item.get("response") or {}
                if reply.get("status_code") == 200 and not item.get("error"):
                    completion = ChatCompletion.model_validate(reply["body"])
                    response = _to_response(completion, completion.model, long_retention)
                    response.usage.cost_usd *= BATCH_DISCOUNT
                    response.metadata["batch_id"] = batch_id
                    found[index] = response
                else:
                    error = item.get("error") or (reply.get("body") or {}).get("error") or {}
                    status = reply.get("status_code")
                    found[index] = BatchItemError(
                        index,
                        "errored",
                        error.get("message") or f"HTTP {status}",
                        retryable=status is None or status in (408, 409, 429) or status >= 500,
                    )
        total = batch.request_counts.total if batch.request_counts else len(found)
        kind = "expired" if batch.status == "expired" else "canceled"
        for index in range(total):
            if index not in found and batch.status != "completed":
                found[index] = BatchItemError(index, kind, "the batch ended before it ran")
        return in_order(found, total)

    async def __aexit__(self, *args: Any) -> None:
        await self._client.close()
