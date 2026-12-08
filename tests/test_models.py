"""Tests for data models."""

import pytest

from catena.models import Message, Response, Role, StreamChunk, ToolCall, Usage, calculate_cost


def test_message_creation():
    """Test creating messages."""
    msg = Message(role=Role.USER, content="Hello")
    assert msg.role == Role.USER
    assert msg.content == "Hello"


def test_message_factory_methods():
    """Test convenience factory methods."""
    assert Message.user("Hi").role == Role.USER
    assert Message.assistant("Hello").role == Role.ASSISTANT
    assert Message.system("You are...").role == Role.SYSTEM


def test_message_to_dict():
    """Test converting message to dict."""
    msg = Message.user("Hello")
    d = msg.to_dict()
    assert d == {"role": "user", "content": "Hello"}


def test_usage_addition():
    """Test adding usage stats."""
    u1 = Usage(input_tokens=100, output_tokens=50, cost_usd=0.01)
    u2 = Usage(input_tokens=200, output_tokens=100, cost_usd=0.02)

    combined = u1 + u2

    assert combined.input_tokens == 300
    assert combined.output_tokens == 150
    assert combined.cost_usd == 0.03


def test_calculate_cost_gpt4o():
    """Test cost calculation for GPT-4o."""
    cost = calculate_cost("gpt-4o", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == 12.50  # $2.50 + $10.00


def test_calculate_cost_prefers_longest_matching_model():
    """gpt-4o-mini and claude-opus-5-5 must not be billed as gpt-4o / claude-opus-5."""
    assert calculate_cost("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert calculate_cost("claude-opus-5-5", 1_000_000, 1_000_000) == 24.00
    assert calculate_cost("claude-opus-5", 1_000_000, 1_000_000) == 30.00


def test_calculate_cost_unknown_model():
    """Test cost calculation for unknown model."""
    cost = calculate_cost("unknown-model", input_tokens=1000, output_tokens=1000)
    assert cost == 0.0


def test_message_tool_factory():
    """Test creating a tool-result message."""
    msg = Message.tool("72F and sunny", tool_call_id="call_1", name="get_weather")
    assert msg.role == Role.TOOL
    assert msg.tool_call_id == "call_1"
    assert msg.name == "get_weather"


def test_message_with_tool_calls_to_dict():
    """Test that tool_calls survive serialization to dict."""
    calls = [ToolCall(id="call_1", name="get_weather", arguments={"city": "NYC"})]
    msg = Message.assistant("", tool_calls=calls)
    d = msg.to_dict()
    assert d["tool_calls"] == [
        {"id": "call_1", "name": "get_weather", "arguments": {"city": "NYC"}}
    ]


def test_response_message_carries_tool_calls():
    """Test that Response.message includes tool_calls."""
    calls = [ToolCall(id="call_1", name="get_weather", arguments={"city": "NYC"})]
    response = Response(content="", tool_calls=calls)
    assert response.has_tool_calls
    assert response.message.tool_calls == calls


def test_stream_chunk_defaults():
    """Test StreamChunk default values."""
    chunk = StreamChunk(delta="hello")
    assert chunk.delta == "hello"
    assert chunk.done is False
    assert chunk.usage is None


def test_fable_5_2_is_priced_separately_from_fable_5():
    assert calculate_cost("claude-fable-5-2", 1_000_000, 1_000_000) == 48.0
    assert calculate_cost("claude-fable-5", 1_000_000, 1_000_000) == 60.0


def test_set_price_takes_effect_for_matching_model_ids(monkeypatch):
    from catena import models

    monkeypatch.setattr(models, "PRICING", dict(models.PRICING))
    assert calculate_cost("My-Model-2026-01-01", 1_000_000, 0) == 0.0

    models.set_price("my-model", 0.5, 1.5)

    assert calculate_cost("My-Model-2026-01-01", 1_000_000, 1_000_000) == 2.0
    # A longer, more specific name still wins.
    models.set_price("my-model-mini", 0.1, 0.1)
    assert calculate_cost("my-model-mini", 1_000_000, 0) == 0.1


def test_usage_subtraction_and_total_tokens():
    spent = Usage(input_tokens=300, output_tokens=150, cost_usd=0.03)
    before = Usage(input_tokens=100, output_tokens=50, cost_usd=0.01)

    added = spent - before

    assert (added.input_tokens, added.output_tokens) == (200, 100)
    assert added.total_tokens == 300


def test_context_clone_copies_messages():
    from catena import Context

    original = Context(messages=[Message.user("hi")])

    copy = original.clone()
    copy.messages[0].content = "changed"
    copy.add_message(Message.assistant("more"))

    assert original.messages[0].content == "hi"
    assert len(original.messages) == 1


def test_context_add_response_records_message_and_usage():
    from catena import Context

    ctx = Context(messages=[Message.user("hi")], usage=Usage(cost_usd=0.01))
    assert Context().text == ""

    ctx.add_response(Response(content="hello", usage=Usage(input_tokens=3, cost_usd=0.02)))

    assert ctx.text == "hello"
    assert ctx.messages[-1].role == Role.ASSISTANT
    assert ctx.usage.cost_usd == 0.03
    assert ctx.usage.input_tokens == 3


def test_cost_prices_cache_reads_and_writes():
    # claude-opus-5-5 per million: input $4, cache read $0.20, 5-minute write
    # $5 (1.25x), 1-hour write $8 (2x), output $20.
    cost = calculate_cost(
        "claude-opus-5-5",
        input_tokens=10_000,
        output_tokens=0,
        cache_read_tokens=4_000,
        cache_write_tokens=4_000,
        cache_write_long_tokens=1_000,
    )

    assert cost == pytest.approx((2_000 * 4 + 4_000 * 0.2 + 3_000 * 5 + 1_000 * 8) / 1e6)


def test_cache_read_price_defaults():
    # Claude models without an explicit cache price read at 0.1x input.
    assert calculate_cost("claude-opus-5", 1_000_000, 0, cache_read_tokens=1_000_000) == 0.5
    # Older OpenAI models bill cache writes as plain input.
    assert calculate_cost("gpt-4o", 1_000_000, 0, cache_write_tokens=1_000_000) == 2.5
    # A price without a cache rate charges reads at the full input price.
    assert calculate_cost("gpt-4-turbo", 1_000_000, 0, cache_read_tokens=1_000_000) == 10.0


@pytest.mark.parametrize(
    ("model", "prompt", "expected"),
    [
        # gpt-6.2-sol: $2 / $10 up to 272K prompt tokens, then $4 / $15.
        ("gpt-6.2-sol", 272_000, (272_000 * 2 + 1_000_000 * 10) / 1e6),
        ("gpt-6.2-sol", 300_000, (300_000 * 4 + 1_000_000 * 15) / 1e6),
        # claude-haiku-5-5: $0.10 / $0.50 up to 100K, then $0.50 / $2.50.
        ("claude-haiku-5-5", 150_000, (150_000 * 0.5 + 1_000_000 * 2.5) / 1e6),
    ],
)
def test_long_context_tier(model, prompt, expected):
    assert calculate_cost(model, prompt, 1_000_000) == pytest.approx(expected)


def test_long_context_tier_scales_cache_rates():
    # Past 272K, gpt-6.2-sol's cache read doubles with the input: $0.20.
    cost = calculate_cost("gpt-6.2-sol", 300_000, 0, cache_read_tokens=300_000)

    assert cost == pytest.approx(300_000 * 0.2 / 1e6)


def test_current_openai_models_are_priced_by_their_own_entry():
    from catena.models import price_for

    assert price_for("gpt-6.2-sol").input == 2.0
    assert price_for("gpt-6.2-astra").input == 8.0
    assert price_for("gpt-6-sol").cached_input == 0.2  # not gpt-6.2-sol's $0.10
    assert price_for("o3-mini").cached_input == 0.55  # not o3's
    assert price_for("gpt-5.4-mini").input == 0.75  # not gpt-5.4's
    assert price_for("my-local-model") is None


def test_set_price_with_cache_rates(monkeypatch):
    from catena import models

    monkeypatch.setattr(models, "PRICING", dict(models.PRICING))
    models.set_price("my-model", 1.0, 2.0, cached_input_per_million=0.1)

    assert calculate_cost("my-model", 1_000_000, 0, cache_read_tokens=1_000_000) == 0.1


def test_usage_arithmetic_carries_cache_counts():
    a = Usage(input_tokens=100, cache_read_tokens=60, cache_write_tokens=20)
    b = Usage(input_tokens=50, cache_read_tokens=10, cache_write_tokens=5)

    assert (a + b).cache_read_tokens == 70
    assert (a - b).cache_write_tokens == 15
    assert Response.from_dict(Response(content="x", usage=a).to_dict()).usage == a


def test_claude_4_5_models_are_priced():
    assert calculate_cost("claude-opus-4-5-20251101", 1_000_000, 0) == 5.0
    assert calculate_cost("claude-sonnet-4-5", 1_000_000, 0) == 3.0


def test_unpriced_model_warns_once(caplog):
    from catena import models

    models._unpriced_warned.discard("mystery-model-x")
    with caplog.at_level("WARNING", logger="catena"):
        calculate_cost("mystery-model-x", 10, 10)
        calculate_cost("mystery-model-x", 10, 10)

    warnings = [r for r in caplog.records if "mystery-model-x" in r.getMessage()]
    assert len(warnings) == 1
    assert "spending caps" in warnings[0].getMessage()


def test_cost_never_counts_negative_uncached_tokens():
    # A provider reporting more cached tokens than prompt tokens costs no less than the cache.
    cost = calculate_cost("gpt-6.2-sol", 1_000, 0, cache_read_tokens=900, cache_write_tokens=500)

    assert cost == pytest.approx((900 * 0.10 + 500 * 2.50) / 1e6)


def test_role_is_a_plain_string():
    assert str(Role.USER) == "user"
    assert f"{Role.ASSISTANT}" == "assistant"
    assert Role.TOOL == "tool"
