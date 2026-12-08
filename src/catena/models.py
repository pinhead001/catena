"""Core data models for Catena."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger("catena")


class Role(StrEnum):
    """Message role."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Message:
    """A chat message."""

    role: Role | str
    content: str
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: list[ToolCall] | None = None) -> Message:
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)

    @classmethod
    def tool(cls, content: str, tool_call_id: str, name: str | None = None) -> Message:
        """Create a message carrying the result of a tool call."""
        return cls(role=Role.TOOL, content=content, tool_call_id=tool_call_id, name=name)

    def to_dict(self) -> dict[str, Any]:
        role = self.role.value if isinstance(self.role, Role) else self.role
        d: dict[str, Any] = {"role": role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in self.tool_calls
            ]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class Usage:
    """Token usage and cost tracking.

    `input_tokens` counts the whole prompt, cached parts included;
    `cache_read_tokens` and `cache_write_tokens` say how much of it was read
    from or written to the provider's prompt cache.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )

    def __sub__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens - other.input_tokens,
            output_tokens=self.output_tokens - other.output_tokens,
            cost_usd=self.cost_usd - other.cost_usd,
            cache_read_tokens=self.cache_read_tokens - other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens - other.cache_write_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class Response:
    """LLM response with metadata."""

    content: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def message(self) -> Message:
        return Message.assistant(self.content, tool_calls=self.tool_calls or None)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable form of the response; `from_dict` reverses it."""
        return {
            "content": self.content,
            "model": self.model,
            "usage": asdict(self.usage),
            "metadata": self.metadata,
            "tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments, "error": tc.error}
                for tc in self.tool_calls
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Response:
        return cls(
            content=data["content"],
            model=data.get("model", ""),
            usage=Usage(**data.get("usage", {})),
            metadata=dict(data.get("metadata", {})),
            tool_calls=[ToolCall(**tc) for tc in data.get("tool_calls", [])],
        )


@dataclass
class StreamChunk:
    """A single chunk of a streamed completion."""

    delta: str = ""
    done: bool = False
    usage: Usage | None = None
    finish_reason: str | None = None
    response: Response | None = None
    """On the final chunk: the complete reply, with its text, tool calls and usage."""


@dataclass(frozen=True)
class ModelPrice:
    """A model's price in USD per million tokens.

    `cached_input` is the price of prompt tokens read from the provider's cache
    (the full input price when not given). `cache_write` is the price of
    tokens written to it (1.25 times the input price when not given; writes
    kept for an hour or longer cost twice the input price). Above
    `long_context_threshold` prompt tokens, the whole request is billed at
    `long_input` and `long_output`, with cache rates scaled like the input.
    """

    input: float
    output: float
    cached_input: float | None = None
    cache_write: float | None = None
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None


def _openai(
    input: float,
    cached: float | None,
    output: float,
    *,
    long_context: bool = False,
    bills_writes: bool = False,
) -> ModelPrice:
    """An OpenAI price.

    `long_context`: past 272K prompt tokens, input costs double and output
    half as much again (GPT-5.4 and later). `bills_writes`: cache writes cost
    1.25x input (GPT-5.6 and later).
    """
    return ModelPrice(
        input,
        output,
        cached_input=cached,
        cache_write=input * 1.25 if bills_writes else input,
        long_context_threshold=272_000 if long_context else None,
        long_input=input * 2 if long_context else None,
        long_output=output * 1.5 if long_context else None,
    )


def _claude(input: float, output: float, cached: float | None = None) -> ModelPrice:
    """Anthropic price: cache reads are 0.1x input unless given, writes 1.25x."""
    return ModelPrice(input, output, cached_input=input * 0.1 if cached is None else cached)


# Model id (or a part of it) to price. Checked 2026-11-27: Anthropic against
# its published prices; OpenAI model ids against the openai SDK and prices
# against LiteLLM's price table. Correct or add entries with set_price().
PRICING: dict[str, ModelPrice] = {
    # OpenAI
    "gpt-6.2-astra": _openai(8.00, 0.40, 40.00, long_context=True, bills_writes=True),
    "gpt-6.2-sol": _openai(2.00, 0.10, 10.00, long_context=True, bills_writes=True),
    "gpt-6.1-sol": _openai(2.00, 0.10, 10.00, long_context=True, bills_writes=True),
    "gpt-6.1-terra": _openai(1.00, 0.05, 5.00, long_context=True, bills_writes=True),
    "gpt-6-astra": _openai(10.00, 1.00, 50.00, long_context=True, bills_writes=True),
    "gpt-6-sol": _openai(2.00, 0.20, 10.00, long_context=True, bills_writes=True),
    "gpt-6-luna": _openai(0.10, 0.01, 0.50, long_context=True, bills_writes=True),
    "gpt-5.6-sol": _openai(4.00, 0.40, 20.00, long_context=True, bills_writes=True),
    "gpt-5.6-terra": _openai(2.00, 0.20, 12.00, long_context=True, bills_writes=True),
    "gpt-5.6-luna": _openai(0.20, 0.02, 1.20, long_context=True, bills_writes=True),
    "gpt-5.5": _openai(5.00, 0.50, 30.00, long_context=True),
    "gpt-5.4": _openai(2.50, 0.25, 15.00, long_context=True),
    "gpt-5.4-mini": _openai(0.75, 0.075, 4.50),
    "gpt-5.4-nano": _openai(0.20, 0.02, 1.25),
    "gpt-5.2-pro": _openai(21.00, None, 168.00),
    "gpt-5.2": _openai(1.75, 0.175, 14.00),
    "gpt-5.1": _openai(1.25, 0.125, 10.00),
    "gpt-5": _openai(1.25, 0.125, 10.00),
    "gpt-5-mini": _openai(0.25, 0.025, 2.00),
    "gpt-5-nano": _openai(0.05, 0.005, 0.40),
    "gpt-4.1": _openai(2.00, 0.50, 8.00),
    "gpt-4.1-mini": _openai(0.40, 0.10, 1.60),
    "gpt-4.1-nano": _openai(0.10, 0.025, 0.40),
    "o4-mini": _openai(1.10, 0.275, 4.40),
    "o3-mini": _openai(1.10, 0.55, 4.40),
    "o3": _openai(2.00, 0.50, 8.00),
    "o1": _openai(15.00, 7.50, 60.00),
    "gpt-4o": _openai(2.50, 1.25, 10.00),
    "gpt-4o-mini": _openai(0.15, 0.075, 0.60),
    "gpt-4-turbo": _openai(10.00, None, 30.00),
    "gpt-3.5-turbo": _openai(0.50, None, 1.50),
    # Anthropic
    "claude-fable-5-2": _claude(8.00, 40.00, cached=0.20),
    "claude-fable-5-1": _claude(10.00, 50.00, cached=0.25),
    "claude-fable-5": _claude(10.00, 50.00),
    "claude-opus-5-5": _claude(4.00, 20.00, cached=0.20),
    "claude-opus-5": _claude(5.00, 25.00),
    "claude-opus-4-8": _claude(5.00, 25.00),
    "claude-opus-4-7": _claude(5.00, 25.00),
    "claude-opus-4-6": _claude(5.00, 25.00),
    "claude-opus-4-5": _claude(5.00, 25.00),
    "claude-sonnet-5-5": _claude(2.00, 10.00, cached=0.10),
    "claude-sonnet-5": _claude(2.00, 10.00),
    "claude-sonnet-4-6": _claude(3.00, 15.00),
    "claude-sonnet-4-5": _claude(3.00, 15.00),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.01, None, 100_000, 0.50, 2.50),
    "claude-haiku-4-5": _claude(1.00, 5.00),
    "claude-3-opus": _claude(15.00, 75.00),
    "claude-3-sonnet": _claude(3.00, 15.00),
    "claude-3-haiku": _claude(0.25, 1.25),
    "claude-3-5-sonnet": _claude(3.00, 15.00),
    "claude-3-5-haiku": _claude(0.80, 4.00),
}


def set_price(
    model: str,
    input_per_million: float,
    output_per_million: float,
    *,
    cached_input_per_million: float | None = None,
    cache_write_per_million: float | None = None,
) -> None:
    """Add or correct a model's price, in USD per million tokens.

    The name matches any model id that contains it, so "my-model" also prices
    "my-model-2026-01-01". Models with no price are tracked at a cost of 0.
    Pass a `ModelPrice` into `PRICING` directly for long-context tiers.
    """
    PRICING[model.lower()] = ModelPrice(
        input_per_million,
        output_per_million,
        cached_input=cached_input_per_million,
        cache_write=cache_write_per_million,
    )


_unpriced_warned: set[str] = set()


def _warn_unpriced(model: str) -> None:
    """Say once per model that its cost is tracked as $0 (spending caps can't stop it)."""
    if not model or model in _unpriced_warned:
        return
    _unpriced_warned.add(model)
    logger.warning(
        "No price known for model %r: its cost is tracked as $0, and spending caps "
        "will not stop it. Add one with catena.models.set_price().",
        model,
    )


def price_for(model: str) -> ModelPrice | None:
    """The price of a model id, or None if it is not in `PRICING`."""
    model_key = model.lower()
    # Longest name first, so "gpt-4o-mini" wins over "gpt-4o".
    for key in sorted(PRICING, key=len, reverse=True):
        if key in model_key:
            return PRICING[key]
    return None


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_long_tokens: int = 0,
) -> float:
    """Calculate cost in USD for a given model and token counts.

    `input_tokens` is the whole prompt; `cache_read_tokens` and
    `cache_write_tokens` are the parts of it read from and written to the
    prompt cache, and `cache_write_long_tokens` the part of the writes kept
    for an hour or longer.
    """
    price = price_for(model)
    if price is None:
        _warn_unpriced(model)
        return 0.0

    input_price, output_price = price.input, price.output
    if price.long_context_threshold is not None and input_tokens > price.long_context_threshold:
        input_price = price.long_input if price.long_input is not None else input_price
        output_price = price.long_output if price.long_output is not None else output_price
    scale = input_price / price.input if price.input else 1.0

    cached_price = (price.input if price.cached_input is None else price.cached_input) * scale
    write_price = (price.input * 1.25 if price.cache_write is None else price.cache_write) * scale
    long_write_price = price.input * 2 * scale

    short_writes = cache_write_tokens - cache_write_long_tokens
    # Never negative, whatever a provider reports.
    uncached = max(input_tokens - cache_read_tokens - cache_write_tokens, 0)
    dollars = (
        uncached * input_price
        + cache_read_tokens * cached_price
        + short_writes * write_price
        + cache_write_long_tokens * long_write_price
        + output_tokens * output_price
    )
    return dollars / 1_000_000
