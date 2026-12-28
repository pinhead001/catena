"""A local web dashboard over a `RunStore`: spend, runs, steps and model calls.

    catena dashboard                 # http://127.0.0.1:8321, reading .catena/runs.db
    catena dashboard --db other.db --port 9000

Standard library only. It reads the store read-only, and by default listens
on 127.0.0.1 and answers only requests addressed to this machine.
"""

from __future__ import annotations

import json
import logging
import time
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from catena.store import DEFAULT_PATH, RunStore

logger = logging.getLogger("catena")

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


def _since(query: dict[str, list[str]]) -> float | None:
    """The `days` query parameter as a start time; absent or 0 means everything."""
    days = float(query.get("days", ["0"])[0] or 0)
    return time.time() - days * 86_400 if days > 0 else None


class _Handler(BaseHTTPRequestHandler):
    server_version = "catena-dashboard"

    def __init__(self, *args: Any, db_path: Path, local_only: bool, **kwargs: Any) -> None:
        self.db_path = db_path
        self.local_only = local_only
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("dashboard: " + format, *args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802 - the http.server name
        # A page on another site can't reach this server through a hostname
        # that resolves to 127.0.0.1 (DNS rebinding): only local names are answered.
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if self.local_only and host not in LOOPBACK:
            self._send(HTTPStatus.FORBIDDEN, b"Forbidden", "text/plain")
            return

        url = urlparse(self.path)
        if url.path in _STATIC:
            name, content_type = _STATIC[url.path]
            body = resources.files(__package__).joinpath(name).read_bytes()
            self._send(HTTPStatus.OK, body, content_type)
            return
        if url.path.startswith("/api/"):
            try:
                self._api(url.path, parse_qs(url.query))
            except ValueError as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError:
                self._json({"error": f"No run store at {self.db_path}"}, HTTPStatus.NOT_FOUND)
            return
        self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

    def _api(self, path: str, query: dict[str, list[str]]) -> None:
        store = RunStore(self.db_path, read_only=True)
        try:
            since = _since(query)
            if path == "/api/summary":
                self._json({**store.summary(since), "db": str(self.db_path)})
            elif path == "/api/runs":
                limit = min(int(query.get("limit", ["100"])[0]), 1_000)
                self._json(store.runs(limit, since=since))
            elif path.startswith("/api/runs/"):
                run = store.run(path.removeprefix("/api/runs/"))
                if run is None:
                    self._json({"error": "No such run"}, HTTPStatus.NOT_FOUND)
                else:
                    self._json(run)
            elif path == "/api/costs":
                self._json(store.costs(query.get("by", ["model"])[0], since=since))
            else:
                self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        finally:
            store.close()


def make_server(
    db_path: str | Path = DEFAULT_PATH, host: str = "127.0.0.1", port: int = 8321
) -> ThreadingHTTPServer:
    """The dashboard server, not yet started (`serve_forever()` runs it)."""
    local_only = host in LOOPBACK
    handler = partial(_Handler, db_path=Path(db_path), local_only=local_only)
    return ThreadingHTTPServer((host, port), handler)


def serve(
    db_path: str | Path = DEFAULT_PATH,
    host: str = "127.0.0.1",
    port: int = 8321,
    *,
    open_browser: bool = False,
) -> None:
    """Serve the dashboard until interrupted (Ctrl+C)."""
    server = make_server(db_path, host, port)
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{shown}:{server.server_address[1]}"
    print(f"Catena dashboard: {url}  (reading {db_path}; Ctrl+C to stop)", flush=True)
    if host not in LOOPBACK:
        print(
            "Warning: listening beyond this machine, with no login. Anyone who can "
            "reach it can see your run history and costs.",
            flush=True,
        )
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
