"""Keep a record of every chain run and model call, for the dashboard and cost reports.

```python
from catena.store import RunStore

RunStore().record()   # from now on, every run and call goes to .catena/runs.db
```

Then look at it with `catena dashboard`, or `catena runs` and `catena costs`.
The store keeps names, timing, status, token counts and cost; it never
stores prompts or replies.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from catena import events
from catena.events import CallEvent, RunEvent, StepEvent

DEFAULT_PATH = Path(".catena") / "runs.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    parent_id TEXT,
    chain TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    status TEXT NOT NULL,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS runs_started ON runs (started_at);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    name TEXT NOT NULL,
    started_at REAL NOT NULL,
    duration_s REAL NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS steps_run ON steps (run_id);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    step TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    started_at REAL NOT NULL,
    duration_s REAL NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    stream INTEGER NOT NULL DEFAULT 0,
    batch INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS calls_started ON calls (started_at);
CREATE INDEX IF NOT EXISTS calls_run ON calls (run_id);
"""

# What spend can be grouped by, and the SQL that groups it. Fixed strings only:
# the caller picks a key, never supplies SQL.
_GROUPS = {
    "model": ("calls", "model"),
    "provider": ("calls", "provider"),
    "chain": ("runs", "chain"),
    "day": ("calls", "date(started_at, 'unixepoch', 'localtime')"),
}


class RunStore:
    """A SQLite record of chain runs, their steps, and every model call.

    Call `record()` to start recording everything Catena does in this
    process; `stop()` to stop. The query methods (`summary`, `runs`, `run`,
    `costs`) read it back; `catena dashboard` shows them in a browser.

    Nested runs (a step that runs another chain) keep their parent's id. A
    run is only as complete as what finished: a process that dies mid-run
    leaves it "running".
    """

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_PATH, *, read_only: bool = False):
        self.path = Path(path)
        if read_only:
            if not self.path.exists():
                raise FileNotFoundError(f"No run store at {self.path}")
            self._db = sqlite3.connect(
                f"file:{self.path.resolve()}?mode=ro", uri=True, check_same_thread=False
            )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Autocommit, and WAL so a dashboard can read while a program writes.
            self._db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
        self._db.row_factory = sqlite3.Row

    # --- recording -------------------------------------------------------

    def record(self) -> RunStore:
        """Record every run, step and model call from now on; returns the store."""
        events.add_listener(self)
        return self

    def stop(self) -> None:
        """Stop recording."""
        events.remove_listener(self)

    def close(self) -> None:
        self.stop()
        self._db.close()

    def __enter__(self) -> RunStore:
        return self.record()

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def on_run_start(self, run: RunEvent) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO runs (id, parent_id, chain, started_at, status) "
            "VALUES (?, ?, ?, ?, ?)",
            (run.id, run.parent_id, run.chain, run.started_at, run.status),
        )

    def on_run_end(self, run: RunEvent) -> None:
        u = run.usage
        self._db.execute(
            "UPDATE runs SET ended_at = ?, status = ?, error = ?, input_tokens = ?, "
            "output_tokens = ?, cache_read_tokens = ?, cache_write_tokens = ?, cost_usd = ? "
            "WHERE id = ?",
            (
                run.ended_at,
                run.status,
                run.error,
                u.input_tokens,
                u.output_tokens,
                u.cache_read_tokens,
                u.cache_write_tokens,
                u.cost_usd,
                run.id,
            ),
        )

    def on_step_end(self, step: StepEvent) -> None:
        u = step.usage
        self._db.execute(
            "INSERT INTO steps (run_id, idx, name, started_at, duration_s, status, error, "
            "input_tokens, output_tokens, cost_usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                step.run_id,
                step.index,
                step.name,
                step.started_at,
                step.duration_s,
                step.status,
                step.error,
                u.input_tokens,
                u.output_tokens,
                u.cost_usd,
            ),
        )

    def on_call_end(self, call: CallEvent) -> None:
        u = call.usage
        self._db.execute(
            "INSERT INTO calls (run_id, step, provider, model, started_at, duration_s, status, "
            "error, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
            "cost_usd, stream, batch) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                call.run_id,
                call.step,
                call.provider,
                call.model,
                call.started_at,
                call.duration_s,
                call.status,
                call.error,
                u.input_tokens,
                u.output_tokens,
                u.cache_read_tokens,
                u.cache_write_tokens,
                u.cost_usd,
                int(call.stream),
                int(call.batch),
            ),
        )

    # --- reading ---------------------------------------------------------

    def summary(self, since: float | None = None) -> dict[str, Any]:
        """Totals since a time (seconds since the epoch; None: everything).

        Spend and tokens come from the model calls, so calls made outside a
        chain count too.
        """
        start = since or 0.0
        calls = self._db.execute(
            "SELECT COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0) AS cost_usd, "
            "COALESCE(SUM(input_tokens), 0) AS input_tokens, "
            "COALESCE(SUM(output_tokens), 0) AS output_tokens, "
            "COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens, "
            "COALESCE(SUM(status = 'error'), 0) AS failed_calls "
            "FROM calls WHERE started_at >= ?",
            (start,),
        ).fetchone()
        runs = self._db.execute(
            "SELECT COUNT(*) AS runs, COALESCE(SUM(status = 'error'), 0) AS failed_runs "
            "FROM runs WHERE started_at >= ? AND parent_id IS NULL",
            (start,),
        ).fetchone()
        result = {**dict(calls), **dict(runs)}
        result["error_rate"] = result["failed_runs"] / result["runs"] if result["runs"] else 0.0
        return result

    def runs(
        self,
        limit: int = 50,
        *,
        since: float | None = None,
        chain: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """The most recent top-level runs, newest first."""
        clauses = ["parent_id IS NULL", "started_at >= ?"]
        params: list[Any] = [since or 0.0]
        if chain is not None:
            clauses.append("chain = ?")
            params.append(chain)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        rows = self._db.execute(
            f"SELECT * FROM runs WHERE {' AND '.join(clauses)} "  # noqa: S608 - fixed clauses
            "ORDER BY started_at DESC LIMIT ?",
            (*params, int(limit)),
        ).fetchall()
        return [_with_duration(dict(row)) for row in rows]

    def run(self, run_id: str) -> dict[str, Any] | None:
        """One run with its steps, its model calls and the runs nested in it."""
        row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        run = _with_duration(dict(row))
        run["steps"] = [
            dict(r)
            for r in self._db.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY idx, started_at", (run_id,)
            )
        ]
        run["calls"] = [
            dict(r)
            for r in self._db.execute(
                "SELECT * FROM calls WHERE run_id = ? ORDER BY started_at", (run_id,)
            )
        ]
        run["children"] = [
            _with_duration(dict(r))
            for r in self._db.execute(
                "SELECT * FROM runs WHERE parent_id = ? ORDER BY started_at", (run_id,)
            )
        ]
        return run

    def costs(self, by: str = "model", *, since: float | None = None) -> list[dict[str, Any]]:
        """Spend grouped by "model", "provider", "chain" or "day", largest first (days in order).

        By chain counts top-level runs (a nested run's cost is in its parent's).
        """
        if by not in _GROUPS:
            raise ValueError(f"by must be one of {sorted(_GROUPS)}, got {by!r}")
        table, key = _GROUPS[by]
        count = "COUNT(*) AS calls" if table == "calls" else "COUNT(*) AS runs"
        where = "started_at >= ?" + (" AND parent_id IS NULL" if table == "runs" else "")
        order = "key" if by == "day" else "cost_usd DESC, key"
        rows = self._db.execute(
            f"SELECT {key} AS key, {count}, SUM(cost_usd) AS cost_usd, "  # noqa: S608 - fixed
            "SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens "
            f"FROM {table} WHERE {where} GROUP BY key ORDER BY {order}",
            (since or 0.0,),
        ).fetchall()
        return [dict(row) for row in rows]

    def clear(self) -> None:
        """Delete every recorded run and call."""
        self._db.executescript("DELETE FROM runs; DELETE FROM steps; DELETE FROM calls;")


def _with_duration(run: dict[str, Any]) -> dict[str, Any]:
    end = run.get("ended_at") or time.time()
    run["duration_s"] = end - run["started_at"]
    return run
