"""The `catena` command: look at recorded runs and spend.

    catena dashboard [--db PATH] [--host HOST] [--port PORT] [--open]
    catena runs      [--db PATH] [--days N] [--limit N] [--chain NAME] [--failed]
    catena costs     [--db PATH] [--days N] [--by model|provider|chain|day]

Runs are recorded by `catena.store.RunStore().record()` in your program.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from catena import __version__
from catena.store import DEFAULT_PATH, RunStore


def _since(days: float) -> float | None:
    return time.time() - days * 86_400 if days > 0 else None


def _usd(value: float) -> str:
    return f"${value:.4f}" if 0 < value < 1 else f"${value:,.2f}"


def _table(headers: list[str], rows: list[list[str]], right: set[int]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def line(cells: list[str]) -> str:
        return "  ".join(
            c.rjust(w) if i in right else c.ljust(w) for i, (c, w) in enumerate(zip(cells, widths))
        ).rstrip()

    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def _open_store(path: str) -> RunStore:
    try:
        return RunStore(path, read_only=True)
    except FileNotFoundError:
        sys.exit(
            f"catena: no run store at {path}. Record runs with "
            "`from catena.store import RunStore; RunStore().record()`, or pass --db."
        )


def _dashboard(args: argparse.Namespace) -> None:
    from catena.dashboard import serve

    serve(args.db, args.host, args.port, open_browser=args.open)


def _runs(args: argparse.Namespace) -> None:
    store = _open_store(args.db)
    try:
        runs = store.runs(
            args.limit,
            since=_since(args.days),
            chain=args.chain,
            status="error" if args.failed else None,
        )
    finally:
        store.close()
    if not runs:
        print("No runs.")
        return
    rows = [
        [
            datetime.fromtimestamp(r["started_at"]).strftime("%Y-%m-%d %H:%M:%S"),
            r["status"],
            r["chain"],
            f"{r['duration_s']:.2f}s",
            f"{r['input_tokens'] + r['output_tokens']:,}",
            _usd(r["cost_usd"]),
            r["id"][:12],
        ]
        for r in runs
    ]
    headers = ["started", "status", "chain", "time", "tokens", "cost", "id"]
    print(_table(headers, rows, right={3, 4, 5}))


def _costs(args: argparse.Namespace) -> None:
    store = _open_store(args.db)
    try:
        since = _since(args.days)
        groups = store.costs(args.by, since=since)
        total: dict[str, Any] = store.summary(since)
    finally:
        store.close()
    if not groups:
        print("Nothing recorded.")
        return
    unit = "runs" if args.by == "chain" else "calls"
    rows = [
        [
            str(g["key"]),
            f"{g[unit]:,}",
            f"{g['input_tokens'] or 0:,}",
            f"{g['output_tokens'] or 0:,}",
            _usd(g["cost_usd"] or 0),
        ]
        for g in groups
    ]
    print(_table([args.by, unit, "input", "output", "cost"], rows, right={1, 2, 3, 4}))
    period = f"last {args.days:g} days" if args.days > 0 else "all time"
    print(f"\nTotal {_usd(total['cost_usd'])} over {total['calls']:,} calls ({period})")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="catena", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"catena {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help, description=help)
        p.add_argument(
            "--db", default=str(DEFAULT_PATH), help=f"run store (default {DEFAULT_PATH})"
        )
        return p

    p = add("dashboard", "Serve the dashboard in your browser.")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8321, help="port (default 8321; 0 picks one)")
    p.add_argument("--open", action="store_true", help="open it in a browser")
    p.set_defaults(func=_dashboard)

    p = add("runs", "List recent runs, newest first.")
    p.add_argument("--days", type=float, default=0, help="only the last N days")
    p.add_argument("--limit", type=int, default=20, help="at most N runs (default 20)")
    p.add_argument("--chain", help="only runs of this chain")
    p.add_argument("--failed", action="store_true", help="only failed runs")
    p.set_defaults(func=_runs)

    p = add("costs", "Show spend grouped by model, provider, chain or day.")
    p.add_argument("--days", type=float, default=30, help="the last N days (default 30; 0: all)")
    p.add_argument("--by", choices=["model", "provider", "chain", "day"], default="model")
    p.set_defaults(func=_costs)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
