"""Events for every chain run, step and model call, for stores and listeners.

Catena reports what it does here; a listener (such as `catena.store.RunStore`)
records it. With no listener registered, emitting costs next to nothing.

```python
from catena import events

class Printer:
    def on_run_start(self, run): ...
    def on_run_end(self, run): print(run.chain, run.status, run.usage.cost_usd)
    def on_step_end(self, step): ...
    def on_call_end(self, call): ...

events.add_listener(Printer())
```

Events carry names, timing, status, token counts and cost, never prompts or
replies.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol

from catena.models import Usage

logger = logging.getLogger("catena")


@dataclass
class RunEvent:
    """A chain run: sent when it starts (status "running") and when it ends."""

    id: str
    chain: str
    started_at: float
    parent_id: str | None = None
    ended_at: float | None = None
    status: str = "running"  # running, ok or error
    error: str | None = None
    usage: Usage = field(default_factory=Usage)


@dataclass
class StepEvent:
    """A step that finished or failed, with what it spent."""

    run_id: str
    index: int
    name: str
    started_at: float
    duration_s: float
    status: str  # ok or error
    error: str | None = None
    usage: Usage = field(default_factory=Usage)


@dataclass
class CallEvent:
    """A model call that finished or failed. `run_id` and `step` are None outside a chain."""

    provider: str
    model: str
    started_at: float
    duration_s: float
    status: str  # ok or error
    run_id: str | None = None
    step: str | None = None
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    stream: bool = False
    batch: bool = False


class Listener(Protocol):
    """Receives events. Implement any of the methods; the others are skipped."""

    def on_run_start(self, run: RunEvent) -> None: ...
    def on_run_end(self, run: RunEvent) -> None: ...
    def on_step_end(self, step: StepEvent) -> None: ...
    def on_call_end(self, call: CallEvent) -> None: ...


_listeners: list[Any] = []


def add_listener(listener: Any) -> None:
    """Start sending events to `listener`."""
    if listener not in _listeners:
        _listeners.append(listener)


def remove_listener(listener: Any) -> None:
    """Stop sending events to `listener`."""
    if listener in _listeners:
        _listeners.remove(listener)


def has_listeners() -> bool:
    return bool(_listeners)


def _emit(method: str, event: Any) -> None:
    for listener in list(_listeners):
        handler = getattr(listener, method, None)
        if handler is None:
            continue
        try:
            handler(event)
        except Exception:  # a broken listener must never break the user's run
            logger.exception("catena event listener %r failed in %s", listener, method)


@dataclass
class _Position:
    """Where the code is now: which run, and which step of it."""

    run: RunEvent
    step: str | None = None


_position: ContextVar[_Position | None] = ContextVar("catena_position", default=None)


def current_run_id() -> str | None:
    """The id of the chain run in progress, if any."""
    position = _position.get()
    return position.run.id if position else None


@contextmanager
def run_scope(chain: str) -> Iterator[RunEvent]:
    """Report a chain run: start, then end with its status. The caller sets `usage`."""
    parent = _position.get()
    run = RunEvent(
        id=uuid.uuid4().hex,
        chain=chain,
        started_at=time.time(),
        parent_id=parent.run.id if parent else None,
    )
    token = _position.set(_Position(run))
    _emit("on_run_start", run)
    try:
        yield run
    except BaseException as e:
        run.status, run.error = "error", f"{type(e).__name__}: {e}"
        raise
    else:
        run.status = "ok"
    finally:
        _position.reset(token)
        run.ended_at = time.time()
        _emit("on_run_end", run)


@contextmanager
def step_scope(index: int, name: str) -> Iterator[StepEvent]:
    """Report a step of the run in progress. The caller sets `usage`."""
    position = _position.get()
    step = StepEvent(
        run_id=position.run.id if position else "",
        index=index,
        name=name,
        started_at=time.time(),
        duration_s=0.0,
        status="ok",
    )
    token = _position.set(_Position(position.run, name)) if position else None
    try:
        yield step
    except BaseException as e:
        step.status, step.error = "error", f"{type(e).__name__}: {e}"
        raise
    finally:
        if token is not None:
            _position.reset(token)
        step.duration_s = time.time() - step.started_at
        if position:
            _emit("on_step_end", step)


def call_event(provider: Any, model: str, started_at: float, **fields: Any) -> None:
    """Report a model call, attributed to the run and step in progress."""
    if not _listeners:
        return
    position = _position.get()
    _emit(
        "on_call_end",
        CallEvent(
            provider=getattr(provider, "provider_name", type(provider).__name__.lower()),
            model=model,
            started_at=started_at,
            duration_s=time.time() - started_at,
            run_id=position.run.id if position else None,
            step=position.step if position else None,
            **fields,
        ),
    )
