"""Tests for provider implementations, using mocked SDK clients."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import anthropic as anthropic_module
import openai as openai_module
import pytest
from anthropic.types import MessageParam
from openai.types.chat import ChatCompletionMessageParam
from pydantic import TypeAdapter

from catena import providers
from catena.models import Message, ToolCall
from catena.providers import AnthropicProvider, OpenAIProvider
from catena.tools import Tool

# --- OpenAI fakes ---------------------------------------------------------


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, id: str, name: str, arguments: str) -> None:
        self.id = id
        self.type = "function"
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self, content: str, tool_calls: list | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, message: _FakeMessage, finish_reason: str = "stop") -> None:
        self.message = message
        self.finish_reason = finish_reason


class _FakeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeCompletion:
    def __init__(self, content: str, tool_calls: list | None = None) -> None:
        self.choices = [_FakeChoice(_FakeMessage(content, tool_calls))]
        self.usage = _FakeUsage(10, 5)


class _FakeDelta:
    def __init__(self, content: str | None) -> None:
        self.content = content
        self.tool_calls = None


class _FakeStreamChoice:
    def __init__(self, content: str | None, finish_reason: str | None = None) -> None:
        self.delta = _FakeDelta(content)
        self.finish_reason = finish_reason


class _FakeStreamChunk:
    def __init__(self, choices: list, usage: _FakeUsage | None = None) -> None:
        self.choices = choices
        self.usage = usage


class _FakeAsyncStream:
    def __init__(self, chunks: list) -> None:
        self._chunks = chunks

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for chunk in self._chunks:
            yield chunk


@pytest.mark.asyncio
async def test_openai_complete_parses_tool_calls(monkeypatch):
    fake_response = _FakeCompletion(
        content="",
        tool_calls=[_FakeToolCall("call_1", "get_weather", '{"city": "NYC"}')],
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fake_response))
        )
    )
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    provider = OpenAIProvider(api_key="test")
    response = await provider.complete([Message.user("weather?")])

    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "NYC"}
    assert response.usage.input_tokens == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_arguments", ['{"city": "NY', "[1, 2]"])
async def test_openai_complete_records_bad_tool_arguments(monkeypatch, raw_arguments):
    fake_response = _FakeCompletion(
        content="", tool_calls=[_FakeToolCall("call_1", "get_weather", raw_arguments)]
    )
    create = AsyncMock(return_value=fake_response)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    provider = OpenAIProvider(api_key="test")
    response = await provider.complete([Message.user("weather?")])

    call = response.tool_calls[0]
    assert call.arguments == {}
    assert call.error is not None and raw_arguments in call.error


@pytest.mark.asyncio
async def test_openai_complete_forces_tool_choice(monkeypatch):
    create = AsyncMock(return_value=_FakeCompletion(content="ok"))
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    provider = OpenAIProvider(api_key="test")
    await provider.complete([Message.user("hi")], tool_choice="get_weather")

    assert create.call_args.kwargs["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_weather"},
    }


@pytest.mark.asyncio
async def test_openai_stream_yields_deltas_and_usage(monkeypatch):
    chunks = [
        _FakeStreamChunk([_FakeStreamChoice("Hello")]),
        _FakeStreamChunk([_FakeStreamChoice(" world", finish_reason="stop")]),
        _FakeStreamChunk([], usage=_FakeUsage(5, 2)),
    ]
    fake_stream = _FakeAsyncStream(chunks)
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fake_stream))
        )
    )
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    provider = OpenAIProvider(api_key="test")
    deltas = []
    final = None
    async for chunk in provider.stream([Message.user("hi")]):
        if chunk.done:
            final = chunk
        else:
            deltas.append(chunk.delta)

    assert deltas == ["Hello", " world"]
    assert final is not None
    assert final.finish_reason == "stop"
    assert final.usage.input_tokens == 5


# --- Anthropic fakes -------------------------------------------------------


class _FakeBlock:
    def __init__(
        self,
        type: str,
        text: str | None = None,
        id: str | None = None,
        name: str | None = None,
        input: dict | None = None,
    ) -> None:
        self.type = type
        self.text = text
        self.id = id
        self.name = name
        self.input = input


class _FakeAnthropicUsage:
    def __init__(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _FakeAnthropicResponse:
    def __init__(
        self,
        content: list,
        usage: _FakeAnthropicUsage,
        stop_reason: str = "end_turn",
    ) -> None:
        self.content = content
        self.usage = usage
        self.stop_reason = stop_reason


class _FakeAnthropicStream:
    def __init__(self, texts: list[str], final_message: _FakeAnthropicResponse) -> None:
        self._texts = texts
        self._final = final_message

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    @property
    def text_stream(self):
        return self._gen()

    async def _gen(self):
        for text in self._texts:
            yield text

    async def get_final_message(self):
        return self._final


@pytest.mark.asyncio
async def test_anthropic_complete_parses_tool_calls(monkeypatch):
    fake_response = _FakeAnthropicResponse(
        content=[_FakeBlock("tool_use", id="call_1", name="get_weather", input={"city": "NYC"})],
        usage=_FakeAnthropicUsage(10, 5),
    )
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=fake_response))
    )
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)

    provider = AnthropicProvider(api_key="test")
    response = await provider.complete([Message.user("weather?")])

    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "NYC"}


def _fake_anthropic_create(monkeypatch) -> AsyncMock:
    create = AsyncMock(
        return_value=_FakeAnthropicResponse(content=[], usage=_FakeAnthropicUsage(1, 1))
    )
    fake_client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)
    return create


@pytest.mark.asyncio
async def test_anthropic_tool_choice_uses_auto_and_system_instruction(monkeypatch):
    create = _fake_anthropic_create(monkeypatch)

    provider = AnthropicProvider(api_key="test")
    await provider.complete(
        [Message.system("Be terse."), Message.user("hi")], tool_choice="get_weather"
    )

    kwargs = create.call_args.kwargs
    assert kwargs["tool_choice"] == {"type": "auto"}
    assert "Be terse." in kwargs["system"]
    assert "Respond by calling the get_weather tool." in kwargs["system"]


@pytest.mark.asyncio
async def test_anthropic_defaults_to_current_model_without_temperature(monkeypatch):
    create = _fake_anthropic_create(monkeypatch)

    provider = AnthropicProvider(api_key="test")
    await provider.complete([Message.user("hi")])

    kwargs = create.call_args.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert "temperature" not in kwargs
    assert "system" not in kwargs


@pytest.mark.asyncio
async def test_anthropic_sends_temperature_when_given(monkeypatch):
    create = _fake_anthropic_create(monkeypatch)

    provider = AnthropicProvider(api_key="test", model="claude-haiku-4-5")
    await provider.complete([Message.user("hi")], temperature=0.2)

    assert create.call_args.kwargs["temperature"] == 0.2


@pytest.mark.asyncio
async def test_anthropic_stream_yields_deltas_and_usage(monkeypatch):
    final_message = _FakeAnthropicResponse(
        content=[], usage=_FakeAnthropicUsage(5, 2), stop_reason="end_turn"
    )
    fake_stream = _FakeAnthropicStream(["Hello", " world"], final_message)
    stream_kwargs: dict = {}

    def fake_stream_call(**kwargs):
        stream_kwargs.update(kwargs)
        return fake_stream

    fake_client = SimpleNamespace(messages=SimpleNamespace(stream=fake_stream_call))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)

    provider = AnthropicProvider(api_key="test")
    deltas = []
    final = None
    async for chunk in provider.stream([Message.user("hi")]):
        if chunk.done:
            final = chunk
        else:
            deltas.append(chunk.delta)

    assert deltas == ["Hello", " world"]
    assert final is not None
    assert final.usage.input_tokens == 5
    assert "temperature" not in stream_kwargs


def test_provider_factories_can_be_called_repeatedly(monkeypatch):
    """The factories must survive their own provider modules being imported."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")

    for _ in range(2):
        assert isinstance(providers.openai(), OpenAIProvider)
        assert isinstance(providers.anthropic(), AnthropicProvider)


# --- Tool round trips, checked against the SDKs' own request types ------------

_TOOL_HISTORY = [
    Message.system("Be terse."),
    Message.user("Weather in NYC and LA?"),
    Message.assistant(
        "Checking.",
        tool_calls=[
            ToolCall(id="c1", name="get_weather", arguments={"city": "NYC"}),
            ToolCall(id="c2", name="get_weather", arguments={"city": "LA"}),
        ],
    ),
    Message.tool("72F", tool_call_id="c1"),
    Message.tool("85F", tool_call_id="c2"),
]


def _fake_openai_create(monkeypatch) -> AsyncMock:
    create = AsyncMock(return_value=_FakeCompletion(content="ok"))
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)
    return create


@pytest.mark.asyncio
async def test_openai_sends_tool_calls_and_results_in_api_format(monkeypatch):
    create = _fake_openai_create(monkeypatch)

    await OpenAIProvider(api_key="test").complete(_TOOL_HISTORY)

    sent = create.call_args.kwargs["messages"]
    adapter = TypeAdapter(list[ChatCompletionMessageParam])
    list(adapter.validate_python(sent)[2]["tool_calls"])  # iterables validate when read
    assert sent[2] == {
        "role": "assistant",
        "content": "Checking.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
            },
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "LA"}'},
            },
        ],
    }
    assert sent[3] == {"role": "tool", "tool_call_id": "c1", "content": "72F"}
    assert sent[4] == {"role": "tool", "tool_call_id": "c2", "content": "85F"}


@pytest.mark.asyncio
async def test_openai_sends_temperature_and_max_tokens_only_when_given(monkeypatch):
    create = _fake_openai_create(monkeypatch)
    provider = OpenAIProvider(api_key="test")

    await provider.complete([Message.user("hi")])
    assert "temperature" not in create.call_args.kwargs
    assert "max_completion_tokens" not in create.call_args.kwargs

    await provider.complete([Message.user("hi")], temperature=0.2, max_tokens=50)
    assert create.call_args.kwargs["temperature"] == 0.2
    assert create.call_args.kwargs["max_completion_tokens"] == 50
    assert "max_tokens" not in create.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "none", "required"])
async def test_openai_passes_tool_choice_modes_through(monkeypatch, mode):
    create = _fake_openai_create(monkeypatch)

    await OpenAIProvider(api_key="test").complete([Message.user("hi")], tool_choice=mode)

    assert create.call_args.kwargs["tool_choice"] == mode


@pytest.mark.asyncio
async def test_anthropic_sends_tool_calls_and_results_in_api_format(monkeypatch):
    create = _fake_anthropic_create(monkeypatch)

    await AnthropicProvider(api_key="test").complete(_TOOL_HISTORY)

    sent = create.call_args.kwargs["messages"]
    adapter = TypeAdapter(list[MessageParam])
    for message in adapter.validate_python(sent):
        if not isinstance(message["content"], str):
            list(message["content"])  # iterables validate when read
    assert create.call_args.kwargs["system"] == "Be terse."
    assert sent == [
        {"role": "user", "content": "Weather in NYC and LA?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "NYC"}},
                {"type": "tool_use", "id": "c2", "name": "get_weather", "input": {"city": "LA"}},
            ],
        },
        # Both results travel in one user message, as the API requires.
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "72F"},
                {"type": "tool_result", "tool_use_id": "c2", "content": "85F"},
            ],
        },
    ]


@pytest.mark.asyncio
async def test_anthropic_tool_choice_none_and_required(monkeypatch):
    create = _fake_anthropic_create(monkeypatch)
    provider = AnthropicProvider(api_key="test")

    await provider.complete([Message.user("hi")], tool_choice="none")
    assert create.call_args.kwargs["tool_choice"] == {"type": "none"}
    assert "system" not in create.call_args.kwargs

    await provider.complete([Message.user("hi")], tool_choice="required")
    assert create.call_args.kwargs["tool_choice"] == {"type": "auto"}
    assert create.call_args.kwargs["system"] == "Respond by calling one of the available tools."

    await provider.complete([Message.user("hi")], tool_choice="auto")
    assert create.call_args.kwargs["tool_choice"] == {"type": "auto"}
    assert "system" not in create.call_args.kwargs


# --- Streaming with tools, replayed from wire-format events through the SDKs' own types ---


def _openai_chunk(delta: dict, finish_reason: str | None = None) -> object:
    from openai.types.chat import ChatCompletionChunk

    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def _openai_tool_piece(index: int, arguments: str, id: str | None = None, name: str | None = None):
    piece: dict = {"index": index, "function": {"arguments": arguments}}
    if id:
        piece.update(id=id, type="function")
        piece["function"]["name"] = name
    return {"tool_calls": [piece]}


@pytest.mark.asyncio
async def test_openai_stream_assembles_tool_calls_from_fragments(monkeypatch):
    from openai.types.chat import ChatCompletionChunk

    usage_chunk = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4o",
            "choices": [],
            "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29},
        }
    )
    chunks = [
        _openai_chunk({"role": "assistant", "content": "Checking"}),
        _openai_chunk(_openai_tool_piece(0, "", id="call_a", name="get_weather")),
        _openai_chunk(_openai_tool_piece(0, '{"city": ')),
        _openai_chunk(_openai_tool_piece(1, "", id="call_b", name="get_time")),
        _openai_chunk(_openai_tool_piece(0, '"Tokyo"}')),
        _openai_chunk(_openai_tool_piece(1, '{"zone": "JST"}')),
        _openai_chunk({}, finish_reason="tool_calls"),
        usage_chunk,
    ]
    create = AsyncMock(return_value=_FakeAsyncStream(chunks))
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)
    weather = Tool(name="get_weather", description="Weather.")

    provider = OpenAIProvider(api_key="test")
    received = [
        c async for c in provider.stream([Message.user("hi")], tools=[weather], tool_choice="auto")
    ]

    assert [c.delta for c in received[:-1]] == ["Checking"]
    final = received[-1]
    assert final.done and final.finish_reason == "tool_calls"
    assert final.response.content == "Checking"
    assert final.response.tool_calls == [
        ToolCall(id="call_a", name="get_weather", arguments={"city": "Tokyo"}),
        ToolCall(id="call_b", name="get_time", arguments={"zone": "JST"}),
    ]
    assert final.response.usage.input_tokens == 20
    sent = create.call_args.kwargs
    assert sent["tools"][0]["function"]["name"] == "get_weather"
    assert sent["tool_choice"] == "auto"
    # The streamed turn can go straight back to the API as history.
    from catena.providers._openai import _to_openai_messages

    adapter = TypeAdapter(list[ChatCompletionMessageParam])
    replayed = adapter.validate_python(_to_openai_messages([final.response.message]))
    assert [c["id"] for c in replayed[0]["tool_calls"]] == ["call_a", "call_b"]


@pytest.mark.asyncio
async def test_openai_stream_without_tools_still_ends_with_the_response(monkeypatch):
    chunks = [
        _FakeStreamChunk([_FakeStreamChoice("Hello")]),
        _FakeStreamChunk([_FakeStreamChoice(" world", finish_reason="stop")]),
        _FakeStreamChunk([], usage=_FakeUsage(5, 2)),
    ]
    create = AsyncMock(return_value=_FakeAsyncStream(chunks))
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    provider = OpenAIProvider(api_key="test")
    final = [c async for c in provider.stream([Message.user("hi")])][-1]

    assert final.response.content == "Hello world"
    assert final.response.tool_calls == []
    assert "tools" not in create.call_args.kwargs


@pytest.mark.asyncio
async def test_anthropic_stream_ends_with_tool_calls_and_skips_thinking(monkeypatch):
    from anthropic.types import Message as AnthropicMessage

    final_message = AnthropicMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "Need the weather.", "signature": "sig"},
                {"type": "text", "text": "Checking."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Tokyo"},
                },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 30, "output_tokens": 12},
        }
    )
    stream_kwargs: dict = {}

    def fake_stream_call(**kwargs):
        stream_kwargs.update(kwargs)
        return _FakeAnthropicStream(["Checking."], final_message)

    fake_client = SimpleNamespace(messages=SimpleNamespace(stream=fake_stream_call))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)
    weather = Tool(name="get_weather", description="Weather.")

    provider = AnthropicProvider(api_key="test")
    received = [
        c
        async for c in provider.stream(
            [Message.user("hi")], tools=[weather], tool_choice="get_weather"
        )
    ]

    final = received[-1]
    assert final.finish_reason == "tool_use"
    assert final.response.content == "Checking."
    assert final.response.tool_calls == [
        ToolCall(id="toolu_1", name="get_weather", arguments={"city": "Tokyo"})
    ]
    assert final.usage.input_tokens == 30
    assert stream_kwargs["tools"][0]["name"] == "get_weather"
    assert stream_kwargs["tool_choice"] == {"type": "auto"}
    assert "get_weather tool" in stream_kwargs["system"]


@pytest.mark.asyncio
async def test_openai_system_argument_follows_leading_system_messages(monkeypatch):
    create = _fake_openai_create(monkeypatch)

    await OpenAIProvider(api_key="test").complete(
        [Message.system("Be terse."), Message.user("hi")], system="Answer in French."
    )

    assert create.call_args.kwargs["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "hi"},
    ]
    assert "system" not in create.call_args.kwargs


@pytest.mark.asyncio
async def test_openai_system_argument_alone_opens_the_conversation(monkeypatch):
    create = _fake_openai_create(monkeypatch)

    await OpenAIProvider(api_key="test").complete([Message.user("hi")], system="Be terse.")

    assert create.call_args.kwargs["messages"][0] == {"role": "system", "content": "Be terse."}


# --- Token limits, prompt caching and cache-aware cost ---------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "env", "expected"),
    [
        (None, None, "max_completion_tokens"),
        ("https://api.openai.com/v1", None, "max_completion_tokens"),
        ("http://localhost:11434/v1", None, "max_tokens"),
        (None, "http://localhost:8000/v1", "max_tokens"),
    ],
)
async def test_openai_token_limit_name_depends_on_the_server(monkeypatch, base_url, env, expected):
    if env:
        monkeypatch.setenv("OPENAI_BASE_URL", env)
    else:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    create = _fake_openai_create(monkeypatch)

    await OpenAIProvider(api_key="test", base_url=base_url).complete(
        [Message.user("hi")], max_tokens=50
    )

    sent = create.call_args.kwargs
    other = ({"max_tokens", "max_completion_tokens"} - {expected}).pop()
    assert sent[expected] == 50
    assert other not in sent


def test_openai_defaults_to_a_current_model(monkeypatch):
    _fake_openai_create(monkeypatch)

    assert OpenAIProvider(api_key="test").default_model == "gpt-6.2-sol"


def _openai_completion(**prompt_details) -> object:
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6.2-sol",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 1_000,
                "total_tokens": 11_000,
                "prompt_tokens_details": prompt_details,
            },
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_cost"),
    [
        # 2,000 uncached at $2 + 6,000 read at $0.10 + 2,000 written at $2.50
        # + 1,000 output at $10, per million tokens.
        ({}, 0.0196),
        # Writes kept 24 hours cost twice the input price: $4.
        ({"prompt_cache_retention": "24h"}, 0.0226),
    ],
)
async def test_openai_usage_counts_cached_and_written_tokens(monkeypatch, kwargs, expected_cost):
    create = AsyncMock(
        return_value=_openai_completion(cached_tokens=6_000, cache_write_tokens=2_000)
    )
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kw: fake_client)

    response = await OpenAIProvider(api_key="test").complete([Message.user("hi")], **kwargs)

    assert response.usage.input_tokens == 10_000
    assert response.usage.cache_read_tokens == 6_000
    assert response.usage.cache_write_tokens == 2_000
    assert response.usage.cost_usd == pytest.approx(expected_cost)


def _anthropic_message(**usage) -> object:
    from anthropic.types import Message as AnthropicMessage

    return AnthropicMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": usage,
        }
    )


def _capture_anthropic(monkeypatch, message=None) -> AsyncMock:
    create = AsyncMock(return_value=message or _anthropic_message(input_tokens=1, output_tokens=1))
    fake_client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)
    return create


def _validated_anthropic_request(sent: dict) -> None:
    """Check the request against the SDK's own parameter types."""
    from anthropic.types import TextBlockParam, ToolParam

    messages = TypeAdapter(list[MessageParam])
    for message in messages.validate_python(sent["messages"]):
        if not isinstance(message["content"], str):
            list(message["content"])  # iterables validate when read
    if isinstance(sent.get("system"), list):
        system = TypeAdapter(list[TextBlockParam])
        list(system.validate_python(sent["system"]))
    if "tools" in sent:
        tools = TypeAdapter(list[ToolParam])
        list(tools.validate_python(sent["tools"]))


@pytest.mark.asyncio
async def test_anthropic_prompt_cache_is_off_by_default(monkeypatch):
    create = _capture_anthropic(monkeypatch)

    await AnthropicProvider(api_key="test").complete(
        [Message.user("hi")], system="Be terse.", tools=[Tool(name="t", description="T.")]
    )

    assert "cache_control" not in repr(create.call_args.kwargs)


@pytest.mark.asyncio
async def test_anthropic_prompt_cache_marks_system_and_latest_turn(monkeypatch):
    create = _capture_anthropic(monkeypatch)
    provider = AnthropicProvider(api_key="test", prompt_cache=True)

    await provider.complete(_TOOL_HISTORY, tools=[Tool(name="get_weather", description="W.")])

    sent = create.call_args.kwargs
    _validated_anthropic_request(sent)
    marker = {"type": "ephemeral"}
    assert sent["system"] == [{"type": "text", "text": "Be terse.", "cache_control": marker}]
    assert "cache_control" not in sent["tools"][-1]  # the system marker covers tools too
    last_turn = sent["messages"][-1]["content"]
    assert last_turn[-1]["cache_control"] == marker
    assert all("cache_control" not in block for block in last_turn[:-1])
    earlier = repr(sent["messages"][:-1])
    assert "cache_control" not in earlier
    assert _TOOL_HISTORY[0].content == "Be terse."  # the caller's messages are untouched


@pytest.mark.asyncio
async def test_anthropic_prompt_cache_marks_last_tool_when_there_is_no_system(monkeypatch):
    create = _capture_anthropic(monkeypatch)
    tools = [Tool(name="a", description="A."), Tool(name="b", description="B.")]

    await AnthropicProvider(api_key="test", prompt_cache="1h").complete(
        [Message.user("hi")], tools=tools
    )

    sent = create.call_args.kwargs
    _validated_anthropic_request(sent)
    marker = {"type": "ephemeral", "ttl": "1h"}
    assert "system" not in sent
    assert sent["tools"][-1]["cache_control"] == marker
    assert "cache_control" not in sent["tools"][0]
    assert sent["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": marker}]}
    ]


@pytest.mark.asyncio
async def test_anthropic_prompt_cache_can_be_set_per_call(monkeypatch):
    create = _capture_anthropic(monkeypatch)
    cached = AnthropicProvider(api_key="test", prompt_cache=True)
    plain = AnthropicProvider(api_key="test")

    await cached.complete([Message.user("hi")], prompt_cache=False)
    assert "cache_control" not in repr(create.call_args.kwargs)

    await plain.complete([Message.user("hi")], prompt_cache="5m")
    assert "cache_control" in repr(create.call_args.kwargs["messages"])
    assert "prompt_cache" not in create.call_args.kwargs


def test_anthropic_rejects_an_unknown_prompt_cache_value(monkeypatch):
    _capture_anthropic(monkeypatch)

    with pytest.raises(ValueError, match="prompt_cache"):
        AnthropicProvider(api_key="test", prompt_cache="10m")


@pytest.mark.asyncio
async def test_anthropic_stream_uses_prompt_cache_too(monkeypatch):
    final = _anthropic_message(input_tokens=1, output_tokens=1)
    stream_kwargs: dict = {}

    def fake_stream_call(**kwargs):
        stream_kwargs.update(kwargs)
        return _FakeAnthropicStream(["ok"], final)

    fake_client = SimpleNamespace(messages=SimpleNamespace(stream=fake_stream_call))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)

    provider = AnthropicProvider(api_key="test", prompt_cache=True)
    [c async for c in provider.stream([Message.user("hi")], system="Be terse.")]

    assert stream_kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_anthropic_usage_counts_the_whole_prompt_and_prices_cache_tokens(monkeypatch):
    message = _anthropic_message(
        input_tokens=1_000,
        output_tokens=100,
        cache_read_input_tokens=9_000,
        cache_creation_input_tokens=2_000,
        cache_creation={"ephemeral_5m_input_tokens": 1_500, "ephemeral_1h_input_tokens": 500},
    )
    _capture_anthropic(monkeypatch, message)

    response = await AnthropicProvider(api_key="test").complete([Message.user("hi")])

    usage = response.usage
    assert usage.input_tokens == 12_000  # uncached + read + written
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (9_000, 2_000)
    # Opus 5.5 per million: 1,000 at $4, 9,000 read at $0.20, 1,500 written
    # for 5 minutes at $5, 500 written for an hour at $8, 100 output at $20.
    assert usage.cost_usd == pytest.approx(0.0193)


def _without_cache_markers(value):
    if isinstance(value, dict):
        return {k: _without_cache_markers(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_markers(v) for v in value]
    return value


@pytest.mark.asyncio
async def test_anthropic_tool_loop_requests_share_a_cacheable_prefix(monkeypatch):
    """Each request must start with the previous one, byte for byte, or nothing is reread."""
    from catena import tool

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    def tool_use(id: str, a: int, b: int) -> object:
        message = _anthropic_message(input_tokens=1, output_tokens=1)
        message.content = [
            message.content[0].model_copy(update={"text": "Adding."}),
            __import__("anthropic").types.ToolUseBlock(
                type="tool_use", id=id, name="add", input={"a": a, "b": b}
            ),
        ]
        message.stop_reason = "tool_use"
        return message

    replies = [
        tool_use("t1", 2, 40),
        tool_use("t2", 42, 1),
        _anthropic_message(input_tokens=1, output_tokens=1),
    ]
    create = AsyncMock(side_effect=replies)
    fake_client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: fake_client)

    provider = AnthropicProvider(api_key="test", prompt_cache=True)
    await provider.run_tools([Message.user("2 + 40 + 1?")], tools=[add], system="Be exact.")

    requests = [_without_cache_markers(call.kwargs) for call in create.call_args_list]
    assert len(requests) == 3
    for previous, current in zip(requests, requests[1:]):
        assert current["system"] == previous["system"]
        assert current["tools"] == previous["tools"]
        assert current["messages"][: len(previous["messages"])] == previous["messages"]
    # And each request marks its own last turn for the next one to reread.
    for call in create.call_args_list:
        assert call.kwargs["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_anthropic_skips_empty_assistant_turns(monkeypatch):
    create = _capture_anthropic(monkeypatch)
    history = [Message.user("q"), Message.assistant(""), Message.user("again?")]

    await AnthropicProvider(api_key="test").complete(history)

    sent = create.call_args.kwargs["messages"]
    _validated_anthropic_request(create.call_args.kwargs)
    assert sent == [
        {"role": "user", "content": "q"},
        {"role": "user", "content": "again?"},
    ]


@pytest.mark.asyncio
async def test_anthropic_without_a_user_message_raises_instead_of_inventing_one(monkeypatch):
    create = _capture_anthropic(monkeypatch)

    with pytest.raises(ValueError, match="at least one user message"):
        await AnthropicProvider(api_key="test").complete([Message.system("Only a system prompt")])

    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_refusal_is_kept_in_metadata(monkeypatch):
    from openai.types.chat import ChatCompletion

    refusal = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6.2-sol",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": None, "refusal": "I can't help."},
                }
            ],
        }
    )
    create = AsyncMock(return_value=refusal)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kw: fake_client)

    response = await OpenAIProvider(api_key="test").complete([Message.user("hi")])

    assert response.content == ""
    assert response.metadata["refusal"] == "I can't help."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "max_tokens_name"),
    [
        ("https://api.openai.com/v1/", "max_completion_tokens"),
        ("https://example.openai.azure.com/openai/", "max_tokens"),
    ],
)
async def test_openai_provider_uses_the_client_it_is_given(base_url, max_tokens_name):
    sent: dict[str, Any] = {}

    async def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content="Hi", tool_calls=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)

    client = SimpleNamespace(
        base_url=base_url, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    response = await OpenAIProvider(client=client, model="my-deployment").complete(
        [Message.user("Hello")], max_tokens=50
    )

    assert response.content == "Hi"
    assert sent["model"] == "my-deployment"
    assert sent[max_tokens_name] == 50


@pytest.mark.asyncio
async def test_anthropic_provider_uses_the_client_it_is_given():
    async def create(**kwargs):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Hi")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    response = await AnthropicProvider(client=client).complete([Message.user("Hello")])

    assert response.content == "Hi"


@pytest.mark.parametrize(
    ("provider", "options"),
    [
        (OpenAIProvider, {"api_key": "k"}),
        (OpenAIProvider, {"base_url": "http://localhost"}),
        (AnthropicProvider, {"api_key": "k"}),
    ],
)
def test_client_cannot_be_combined_with_the_options_it_replaces(provider, options):
    with pytest.raises(ValueError, match="client"):
        provider(client=SimpleNamespace(base_url=""), **options)
