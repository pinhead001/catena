"""Tests for run events, the SQLite run store, the dashboard server and the CLI."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from catena import Chain, Context, Message, Provider, Response, StreamChunk, Usage, events
from catena.store import RunStore


class FakeProvider(Provider):
    default_model = "fake-1"
    provider_name = "fake"

    def __init__(self, cost: float = 0.01, fail: bool = False) -> None:
        self.cost = cost
        self.fail = fail

    async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        if self.fail:
            raise RuntimeError("provider down")
        return Response(
            content="ok",
            model=kwargs.get("model") or self.default_model,
            usage=Usage(input_tokens=10, output_tokens=5, cost_usd=self.cost),
        )

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        response = Response(content="ok", model=self.default_model, usage=Usage(10, 5, self.cost))
        yield StreamChunk(delta="ok")
        yield StreamChunk(done=True, usage=response.usage, response=response)


def _calling_chain(provider: Provider, name: str = "summarize", steps: int = 2) -> Chain:
    chain = Chain(name=name)
    for index in range(steps):

        async def call(ctx: Context) -> Context:
            ctx.add_response(await provider.complete(ctx.messages))
            return ctx

        chain.step(name=f"step{index}", retries=0)(call)
    return chain


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    s = RunStore(tmp_path / "runs.db").record()
    yield s
    s.close()


# --- events ----------------------------------------------------------------


class Collector:
    def __init__(self) -> None:
        self.seen: list[tuple[str, Any]] = []

    def on_run_start(self, run: events.RunEvent) -> None:
        self.seen.append(("run_start", run))

    def on_run_end(self, run: events.RunEvent) -> None:
        self.seen.append(("run_end", run))

    def on_step_end(self, step: events.StepEvent) -> None:
        self.seen.append(("step_end", step))

    def on_call_end(self, call: events.CallEvent) -> None:
        self.seen.append(("call_end", call))


@pytest.fixture
def collector() -> Iterator[Collector]:
    c = Collector()
    events.add_listener(c)
    yield c
    events.remove_listener(c)


@pytest.mark.asyncio
async def test_events_follow_a_run(collector: Collector) -> None:
    await _calling_chain(FakeProvider()).run("hi")
    kinds = [k for k, _ in collector.seen]
    assert kinds == ["run_start", "call_end", "step_end", "call_end", "step_end", "run_end"]
    run = collector.seen[-1][1]
    calls = [e for k, e in collector.seen if k == "call_end"]
    steps = [e for k, e in collector.seen if k == "step_end"]
    assert run.status == "ok" and run.ended_at is not None
    assert run.usage.cost_usd == pytest.approx(0.02)
    assert [c.run_id for c in calls] == [run.id, run.id]
    assert [c.step for c in calls] == ["step0", "step1"]
    assert calls[0].provider == "fake" and calls[0].model == "fake-1"
    assert [(s.index, s.name, s.status) for s in steps] == [(0, "step0", "ok"), (1, "step1", "ok")]
    assert steps[0].usage.cost_usd == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_a_listener_that_raises_does_not_break_the_run(collector: Collector) -> None:
    class Broken:
        def on_run_start(self, run: Any) -> None:
            raise ValueError("bad listener")

        on_run_end = on_step_end = on_call_end = on_run_start

    broken = Broken()
    events.add_listener(broken)
    try:
        ctx = await _calling_chain(FakeProvider()).run("hi")
    finally:
        events.remove_listener(broken)
    assert ctx.usage.cost_usd == pytest.approx(0.02)
    assert collector.seen[-1][1].status == "ok"


@pytest.mark.asyncio
async def test_no_listeners_no_events() -> None:
    assert not events.has_listeners()
    await _calling_chain(FakeProvider()).run("hi")  # nothing to check but that it runs


# --- the store -------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_records_runs_steps_and_calls(store: RunStore) -> None:
    await _calling_chain(FakeProvider()).run("hi")
    [run] = store.runs()
    assert run["chain"] == "summarize" and run["status"] == "ok"
    assert run["cost_usd"] == pytest.approx(0.02)
    assert run["input_tokens"] == 20 and run["output_tokens"] == 10
    assert run["duration_s"] >= 0

    detail = store.run(run["id"])
    assert detail is not None
    assert [s["name"] for s in detail["steps"]] == ["step0", "step1"]
    assert [c["step"] for c in detail["calls"]] == ["step0", "step1"]
    assert detail["children"] == []


@pytest.mark.asyncio
async def test_store_records_failures(store: RunStore) -> None:
    with pytest.raises(RuntimeError):
        await _calling_chain(FakeProvider(fail=True), name="flaky").run("hi")
    [run] = store.runs()
    assert run["status"] == "error"
    assert run["error"] == "RuntimeError: provider down"
    detail = store.run(run["id"])
    assert detail is not None
    assert detail["steps"][0]["status"] == "error"
    assert detail["calls"][0]["status"] == "error"
    assert detail["calls"][0]["error"] == "RuntimeError: provider down"
    assert store.runs(status="error")[0]["id"] == run["id"]
    assert store.runs(status="ok") == []

    summary = store.summary()
    assert summary["failed_runs"] == 1 and summary["failed_calls"] == 1
    assert summary["error_rate"] == 1.0


@pytest.mark.asyncio
async def test_store_records_a_call_cut_off_by_a_step_timeout(store: RunStore) -> None:
    class Hangs(Provider):
        default_model = "claude-opus-5-5"

        async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            await asyncio.sleep(30)

        async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            yield

    chain = Chain(name="slow")

    @chain.step(retries=0, timeout=0.01)
    async def ask(ctx: Context) -> Context:
        ctx.add_response(await Hangs().complete([Message.user("x" * 4000)]))
        return ctx

    with pytest.raises(TimeoutError):
        await chain.run("go")

    [call] = store.run(store.runs()[0]["id"])["calls"]  # type: ignore[index]
    assert (call["step"], call["status"], call["input_tokens"]) == ("ask", "error", 1000)
    assert call["cost_usd"] == pytest.approx(0.004)
    assert "estimated" in call["error"]


@pytest.mark.asyncio
async def test_nested_runs_keep_their_parent(store: RunStore) -> None:
    inner = _calling_chain(FakeProvider(), name="inner", steps=1)
    outer = Chain(name="outer")

    @outer.step(name="delegate")
    async def delegate(ctx: Context) -> Context:
        return await inner.run(ctx)

    await outer.run("hi")
    [top] = store.runs()  # only top-level runs
    assert top["chain"] == "outer"
    assert top["cost_usd"] == pytest.approx(0.01)
    detail = store.run(top["id"])
    assert detail is not None
    [child] = detail["children"]
    assert child["chain"] == "inner" and child["parent_id"] == top["id"]
    # The model call belongs to the run that made it.
    assert detail["calls"] == []
    child_detail = store.run(child["id"])
    assert child_detail is not None and len(child_detail["calls"]) == 1
    # By chain counts top-level runs only, so nothing is counted twice.
    assert [(c["key"], c["runs"]) for c in store.costs("chain")] == [("outer", 1)]


@pytest.mark.asyncio
async def test_calls_outside_a_chain_are_recorded(store: RunStore) -> None:
    provider = FakeProvider(cost=0.5)
    await provider.complete([])
    async for _ in provider.stream([]):
        pass
    calls = store._db.execute("SELECT run_id, stream FROM calls ORDER BY id").fetchall()
    assert [tuple(c) for c in calls] == [(None, 0), (None, 1)]
    summary = store.summary()
    assert summary["calls"] == 2 and summary["runs"] == 0
    assert summary["cost_usd"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_costs_group_by_model_provider_chain_and_day(store: RunStore) -> None:
    cheap, dear = FakeProvider(cost=0.01), FakeProvider(cost=0.10)
    dear.default_model = "fake-big"
    await _calling_chain(cheap, name="a").run("x")
    await _calling_chain(dear, name="b", steps=1).run("x")

    by_model = store.costs("model")
    assert [r["key"] for r in by_model] == ["fake-big", "fake-1"]  # largest first
    assert by_model[1]["calls"] == 2
    assert [r["key"] for r in store.costs("provider")] == ["fake"]
    assert [r["key"] for r in store.costs("chain")] == ["b", "a"]
    [day] = store.costs("day")
    assert day["key"] == time.strftime("%Y-%m-%d")
    assert day["cost_usd"] == pytest.approx(0.12)
    with pytest.raises(ValueError, match="by must be one of"):
        store.costs("prompt; DROP TABLE runs")


@pytest.mark.asyncio
async def test_since_filters(store: RunStore) -> None:
    await _calling_chain(FakeProvider()).run("x")
    future = time.time() + 60
    assert store.runs(since=future) == []
    assert store.costs("model", since=future) == []
    assert store.summary(since=future)["calls"] == 0


@pytest.mark.asyncio
async def test_stop_and_clear(store: RunStore) -> None:
    await _calling_chain(FakeProvider()).run("x")
    store.stop()
    await _calling_chain(FakeProvider()).run("x")
    assert len(store.runs()) == 1
    store.clear()
    assert store.runs() == [] and store.summary()["calls"] == 0


def test_read_only_store(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RunStore(tmp_path / "missing.db", read_only=True)
    RunStore(tmp_path / "runs.db").close()
    reader = RunStore(tmp_path / "runs.db", read_only=True)
    try:
        assert reader.runs() == []
        with pytest.raises(Exception, match="readonly"):
            reader.clear()
    finally:
        reader.close()


@pytest.mark.asyncio
async def test_store_never_keeps_prompts_or_replies(store: RunStore) -> None:
    await _calling_chain(FakeProvider()).run("a very secret prompt")
    dump = "\n".join(store._db.iterdump())
    assert "secret" not in dump


# --- dashboard server --------------------------------------------------------


@pytest.fixture
def dashboard(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    from catena.dashboard import make_server

    db = tmp_path / "runs.db"
    server = make_server(db, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", db
    server.shutdown()
    server.server_close()


def _get(url: str, host: str | None = None) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_dashboard_without_a_store(dashboard: tuple[str, Path]) -> None:
    url, _ = dashboard
    status, headers, body = _get(url + "/")
    assert status == 200 and b"<title>Catena dashboard</title>" in body
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    status, _, body = _get(url + "/api/summary")
    assert status == 404 and "No run store" in json.loads(body)["error"]


@pytest.mark.asyncio
async def test_dashboard_api(dashboard: tuple[str, Path]) -> None:
    url, db = dashboard
    with RunStore(db):
        await _calling_chain(FakeProvider(), name="<b>tagged</b>").run("x")

    for path in ("/app.js", "/app.css"):
        assert _get(url + path)[0] == 200
    status, _, body = _get(url + "/api/summary?days=7")
    summary = json.loads(body)
    assert status == 200 and summary["runs"] == 1 and summary["calls"] == 2
    [run] = json.loads(_get(url + "/api/runs")[2])
    assert run["chain"] == "<b>tagged</b>"  # data, escaped by the page, never by the API
    detail = json.loads(_get(url + "/api/runs/" + run["id"])[2])
    assert len(detail["steps"]) == 2
    assert _get(url + "/api/runs/nope")[0] == 404
    assert json.loads(_get(url + "/api/costs?by=chain")[2])[0]["key"] == "<b>tagged</b>"
    assert _get(url + "/api/costs?by=bogus")[0] == 400
    assert _get(url + "/api/nope")[0] == 404
    assert _get(url + "/etc/passwd")[0] == 404


def test_dashboard_refuses_other_host_names(dashboard: tuple[str, Path]) -> None:
    url, _ = dashboard
    assert _get(url + "/", host="evil.example")[0] == 403
    assert _get(url + "/", host="localhost:8321")[0] == 200


def test_the_page_only_inserts_text() -> None:
    from importlib import resources

    script = resources.files("catena.dashboard").joinpath("app.js").read_text()
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script
    assert "document.write" not in script and "eval(" not in script


# --- CLI ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cli_runs_and_costs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from catena.cli import main

    db = tmp_path / "runs.db"
    with RunStore(db):
        await _calling_chain(FakeProvider(), name="summarize").run("x")

    main(["runs", "--db", str(db)])
    out = capsys.readouterr().out
    assert "summarize" in out and "ok" in out and "$0.0200" in out

    main(["costs", "--db", str(db), "--by", "model"])
    out = capsys.readouterr().out
    assert "fake-1" in out and "Total $0.0200 over 2 calls (last 30 days)" in out

    main(["runs", "--db", str(db), "--failed"])
    assert capsys.readouterr().out.strip() == "No runs."


def test_cli_without_a_store(tmp_path: Path) -> None:
    from catena.cli import main

    with pytest.raises(SystemExit, match="no run store"):
        main(["runs", "--db", str(tmp_path / "missing.db")])
