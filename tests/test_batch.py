"""Tests for batch processing, against fake clients that return the SDKs' own types."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anthropic as anthropic_module
import openai as openai_module
import pytest
from pydantic import TypeAdapter

from catena import Message, Provider, Response, Usage, budget
from catena.batch import BatchItemError, BatchNotFinishedError
from catena.providers import AnthropicProvider, OpenAIProvider

# --- Anthropic ---------------------------------------------------------------


def _anthropic_batch(status: str, total: int = 3) -> object:
    from anthropic.types.messages import MessageBatch

    done = total if status == "ended" else 0
    return MessageBatch.model_validate(
        {
            "id": "msgbatch_1",
            "type": "message_batch",
            "processing_status": status,
            "request_counts": {
                "processing": total - done,
                "succeeded": done,
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": "2026-12-07T00:00:00Z",
            "expires_at": "2026-12-08T00:00:00Z",
            "ended_at": None,
            "archived_at": None,
            "cancel_initiated_at": None,
            "results_url": None,
        }
    )


def _anthropic_result(custom_id: str, result: dict) -> object:
    from anthropic.types.messages import MessageBatchIndividualResponse

    return MessageBatchIndividualResponse.model_validate({"custom_id": custom_id, "result": result})


def _succeeded(text: str) -> dict:
    return {
        "type": "succeeded",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1_000, "output_tokens": 100},
        },
    }


class _AsyncLines:
    def __init__(self, items: list) -> None:
        self._items = items

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self._items:
            yield item


def _fake_anthropic_batches(monkeypatch, statuses: list[str], results: list) -> SimpleNamespace:
    batches = SimpleNamespace(
        create=AsyncMock(return_value=_anthropic_batch("in_progress")),
        retrieve=AsyncMock(side_effect=[_anthropic_batch(s) for s in statuses]),
        results=AsyncMock(return_value=_AsyncLines(results)),
    )
    client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    monkeypatch.setattr(anthropic_module, "AsyncAnthropic", lambda **kwargs: client)
    return batches


@pytest.mark.asyncio
async def test_anthropic_batch_returns_results_in_order_at_half_price(monkeypatch):
    results = [
        _anthropic_result("req-2", {"type": "expired"}),
        _anthropic_result("req-0", _succeeded("first")),
        _anthropic_result(
            "req-1",
            {
                "type": "errored",
                "error": {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "bad request"},
                },
            },
        ),
    ]
    batches = _fake_anthropic_batches(monkeypatch, ["in_progress", "ended", "ended"], results)
    provider = AnthropicProvider(api_key="test", prompt_cache=True)

    with budget(10.0) as spend:
        responses = await provider.complete_batch(
            [[Message.user("a")], [Message.user("b")], [Message.user("c")]],
            system="Be terse.",
            max_tokens=500,
            poll_interval=0,
        )

    first, second, third = responses
    assert isinstance(first, Response) and first.content == "first"
    # Opus 5.5: 1,000 in at $4 + 100 out at $20 per million = $0.006, halved.
    assert first.usage.cost_usd == pytest.approx(0.003)
    assert first.metadata["batch_id"] == "msgbatch_1"
    assert isinstance(second, BatchItemError)
    assert (second.index, second.kind, second.retryable) == (1, "errored", False)
    assert "bad request" in str(second)
    assert isinstance(third, BatchItemError) and third.kind == "expired"
    assert spend.spent_usd == pytest.approx(0.003)
    assert batches.retrieve.await_count == 3  # two polls, then the final count


@pytest.mark.asyncio
async def test_anthropic_batch_requests_match_the_sdk_types(monkeypatch):
    from anthropic.types.messages.batch_create_params import Request

    batches = _fake_anthropic_batches(
        monkeypatch, ["ended", "ended"], [_anthropic_result("req-0", _succeeded("x"))]
    )
    provider = AnthropicProvider(api_key="test", prompt_cache=True)

    await provider.complete_batch(
        [[Message.user("a")], [Message.user("b")]],
        system="Be terse.",
        output_config={"effort": "low"},
        poll_interval=0,
    )

    sent = batches.create.call_args.kwargs["requests"]
    adapter = TypeAdapter(list[Request])
    for request in adapter.validate_python(sent):
        for message in request["params"]["messages"]:
            list(message["content"])  # iterables validate when read
    assert [r["custom_id"] for r in sent] == ["req-0", "req-1"]
    params = sent[1]["params"]
    assert params["model"] == "claude-opus-5-5"
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert params["output_config"] == {"effort": "low"}
    assert params["messages"][-1]["content"][-1]["text"] == "b"


@pytest.mark.asyncio
async def test_batch_timeout_leaves_the_batch_running_for_later(monkeypatch):
    statuses = ["in_progress", "in_progress", "ended", "ended"]
    _fake_anthropic_batches(monkeypatch, statuses, [_anthropic_result("req-0", _succeeded("x"))])
    provider = AnthropicProvider(api_key="test")

    with pytest.raises(BatchNotFinishedError) as exc_info:
        await provider.complete_batch([[Message.user("a")]], poll_interval=0.01, timeout=0.015)

    later = await provider.batch_results(exc_info.value.batch_id, poll_interval=0)
    assert exc_info.value.batch_id == "msgbatch_1"
    assert later[0].content == "x"


# --- OpenAI ------------------------------------------------------------------


def _openai_batch(status: str, total: int, output: str | None, errors: str | None = None):
    import openai.types as ot

    return ot.Batch.model_validate(
        {
            "id": "batch_1",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "input_file_id": "file_in",
            "completion_window": "24h",
            "status": status,
            "created_at": 0,
            "output_file_id": output,
            "error_file_id": errors,
            "request_counts": {"total": total, "completed": 0, "failed": 0},
            "errors": {"object": "list", "data": [{"message": "quota exceeded"}]}
            if status == "failed"
            else None,
        }
    )


def _completion_line(custom_id: str, text: str) -> str:
    return json.dumps(
        {
            "id": "batch_req_1",
            "custom_id": custom_id,
            "response": {
                "status_code": 200,
                "request_id": "req_1",
                "body": {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "gpt-6.2-sol-2026-11-17",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1_000,
                        "completion_tokens": 100,
                        "total_tokens": 1_100,
                    },
                },
            },
            "error": None,
        }
    )


def _fake_openai(monkeypatch, batches_seen: list, files: dict[str, str]) -> SimpleNamespace:
    uploads: list = []

    async def create_file(*, file, purpose):
        uploads.append((file, purpose))
        return SimpleNamespace(id="file_in")

    async def content(file_id):
        return SimpleNamespace(text=files[file_id])

    client = SimpleNamespace(
        files=SimpleNamespace(create=create_file, content=content),
        batches=SimpleNamespace(
            create=AsyncMock(return_value=SimpleNamespace(id="batch_1")),
            retrieve=AsyncMock(side_effect=batches_seen),
        ),
        uploads=uploads,
    )
    monkeypatch.setattr(openai_module, "AsyncOpenAI", lambda **kwargs: client)
    return client


@pytest.mark.asyncio
async def test_openai_batch_uploads_jsonl_and_returns_results_in_order(monkeypatch):
    from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming

    output = "\n".join([_completion_line("req-1", "second"), _completion_line("req-0", "first")])
    errors = json.dumps(
        {
            "custom_id": "req-2",
            "response": {"status_code": 400, "body": {"error": {"message": "bad input"}}},
            "error": None,
        }
    )
    final = _openai_batch("completed", 3, "file_out", "file_err")
    client = _fake_openai(
        monkeypatch,
        [_openai_batch("in_progress", 3, None), final, final],
        {"file_out": output, "file_err": errors},
    )
    provider = OpenAIProvider(api_key="test")

    responses = await provider.complete_batch(
        [[Message.user("a")], [Message.user("b")], [Message.user("c")]],
        max_tokens=300,
        poll_interval=0,
    )

    assert [r.content for r in responses[:2]] == ["first", "second"]
    # gpt-6.2-sol: 1,000 in at $2 + 100 out at $10 per million = $0.003, halved.
    assert responses[0].usage.cost_usd == pytest.approx(0.0015)
    assert isinstance(responses[2], BatchItemError)
    assert not responses[2].retryable and "bad input" in str(responses[2])

    ((file, purpose),) = client.uploads
    assert purpose == "batch"
    lines = [json.loads(line) for line in file[1].decode().splitlines()]
    assert [line["custom_id"] for line in lines] == ["req-0", "req-1", "req-2"]
    assert {line["url"] for line in lines} == {"/v1/chat/completions"}
    adapter = TypeAdapter(CompletionCreateParamsNonStreaming)
    body = adapter.validate_python(lines[1]["body"])
    assert body["model"] == "gpt-6.2-sol"
    assert body["max_completion_tokens"] == 300
    assert client.batches.create.call_args.kwargs["endpoint"] == "/v1/chat/completions"


@pytest.mark.asyncio
async def test_openai_expired_batch_marks_unfinished_requests(monkeypatch):
    final = _openai_batch("expired", 2, "file_out")
    _fake_openai(
        monkeypatch,
        [final, final],
        {"file_out": _completion_line("req-0", "done")},
    )

    responses = await OpenAIProvider(api_key="test").complete_batch(
        [[Message.user("a")], [Message.user("b")]], poll_interval=0
    )

    assert responses[0].content == "done"
    assert isinstance(responses[1], BatchItemError) and responses[1].kind == "expired"


@pytest.mark.asyncio
async def test_openai_failed_batch_raises_with_the_reason(monkeypatch):
    _fake_openai(monkeypatch, [_openai_batch("failed", 1, None)], {})

    with pytest.raises(RuntimeError, match="quota exceeded"):
        await OpenAIProvider(api_key="test").complete_batch([[Message.user("a")]], poll_interval=0)


# --- Common ------------------------------------------------------------------


class NoBatchProvider(Provider):
    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        return Response(content="", usage=Usage())

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        yield


@pytest.mark.asyncio
async def test_provider_without_batch_api_says_so():
    with pytest.raises(NotImplementedError, match="map_parallel"):
        await NoBatchProvider().complete_batch([[Message.user("a")]])


@pytest.mark.asyncio
async def test_empty_batch_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        await NoBatchProvider().complete_batch([])


@pytest.mark.asyncio
async def test_spent_budget_stops_a_batch_before_submitting(monkeypatch):
    from catena import BudgetExceededError

    batches = _fake_anthropic_batches(monkeypatch, [], [])
    provider = AnthropicProvider(api_key="test")

    with budget(0.0), pytest.raises(BudgetExceededError):
        await provider.complete_batch([[Message.user("a")]])

    batches.create.assert_not_awaited()
