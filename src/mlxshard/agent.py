"""The per-node agent: a token-authenticated control-plane HTTP server.

One small server per Mac, answering the read-only questions the CLI used to ssh
for, plus two verbs (`/reload`, `/shutdown`). Binds 0.0.0.0 so the LAN and the
Thunderbolt link reach it; the bearer token is the ONLY authorisation boundary.
An IP check on `/shutdown` is convenience, not security, and must never be
promoted to authz — see the comment on `do_POST`.

STRUCTURE BUDGET: this module is over the 300-line warn line. The pending split,
recorded so nobody mistakes the size for an endorsement: `AgentHandler` plus its
endpoint table (the request half) from the server lifecycle (`AgentServer`,
`_Token`, `main`, the signal handler). Do not add endpoints without making it.

This module is the SERVER half only. It imports the `local_*` probes from
`pair`, `sync` and `models` — the same functions `Shell.probe`'s answers come
from — and builds no ssh command of its own. The client half lives in
`agentclient`, which imports nothing from here; importing `shell` from here
would put ssh plumbing one import away from a server that must never use it.

Security posture, summarised (docs/plans/2026-11-29-node-agent-plan.md):

* No token file, an empty token file, or one with group/other readable bits:
  the agent REFUSES TO START. `compare_digest(b"", b"")` is True, so an empty
  token would authenticate every request on the LAN.
* The token is compared as BYTES both sides, and an empty presented header is
  refused before that comparison for the same reason.
* A pre-auth thread must be bounded: `timeout = 10` on the handler class, and
  the token check runs before any probe work.
"""

from __future__ import annotations

import hmac
import importlib.metadata
import ipaddress
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import pair, sync
from .config import AGENT_TOKEN_FILE

#: The package version, or "source" when running from a checkout. `/health`
#: publishes it so a client can tell which agent it reached; a source checkout
#: has no dist metadata and must not crash the server over a cosmetic header.
def _version() -> str:
    try:
        return importlib.metadata.version("mlxshard")
    except importlib.metadata.PackageNotFoundError:
        return "source"


_VERSION = _version()


class _Token:
    """The bearer token, re-readable, refusing an unusable one.

    `load` raises when the file is missing, empty or permissive (`st_mode &
    0o077`): the agent must not come up half-authenticated. `reload` re-reads
    for `/reload` and KEEPS the old token on any failure — a reload that
    de-authenticates the service is worse than a reload that does nothing.
    """

    def __init__(self) -> None:
        self.bytes = b""
        self.reason = ""

    def load(self, path: Path = AGENT_TOKEN_FILE) -> bool:
        """Read and validate `path`; False with `reason` set when unusable."""
        token = b""
        try:
            token = path.read_bytes().strip()
            too_open = bool(path.stat().st_mode & 0o077)
        except OSError as exc:
            self.reason = f"cannot read {path}: {exc}"
            return False
        if not token:
            self.reason = f"{path} is empty"
            return False
        if too_open:
            self.reason = f"{path} is group- or other-readable (mode 0o077 set)"
            return False
        self.bytes = token
        self.reason = ""
        return True


class _Memory:
    """The Metal working-set answer, cached for the process lifetime.

    `mx.device_info()` initialises Metal, which is a per-request cost on
    `/memory` and one a caller polls. Cached until `?refresh=1` busts it: the
    ceiling does not change while the process lives.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bytes: int | None = None

    def get(self, refresh: bool = False) -> int:
        with self._lock:
            if refresh or self._bytes is None:
                from .config import VENV_PY
                from .models import local_working_set_of

                self._bytes = local_working_set_of(str(VENV_PY))
            return self._bytes


class AgentHandler(BaseHTTPRequestHandler):
    """One request at a time per connection, over HTTP/1.0 (no keep-alive).

    `timeout = 10` bounds every read a client can hold open before the thread
    exits: unbounded pre-auth threads on 0.0.0.0 is the review finding 1a, and
    the token check runs before any probe work as the second half of the same
    fix.
    """

    timeout = 10
    server_version = f"mlxshard-agent/{_VERSION}"
    sys_version = ""
    error_content_type = "application/json"

    # --- plumbing ---------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:  # noqa: A002 - stdlib API
        """One stderr line per request, from the stdlib's own format."""
        print(f"{self.address_string()} - {fmt % args}", file=sys.stderr, flush=True)

    def handle_error(self, request, client_address):
        """One line, not a traceback wall (`error_content_type` guards the body)."""
        import sys as _sys

        exc = _sys.exception()
        msg = str(exc) if exc else "unknown handler error"
        print(f"agent: {client_address[0]} raised {msg}", file=sys.stderr, flush=True)

    def _send(self, status: int, payload: dict) -> None:
        """One JSON body, always with Content-Length (HTTP/1.0 closes anyway)."""
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, status: int, message: str) -> None:
        self._send(status, {"error": message})

    # --- auth -------------------------------------------------------------

    def _authorized(self) -> bool:
        """The bearer token, compared as bytes; False on any mismatch.

        An EMPTY presented header is refused before `compare_digest` for the
        same reason empty token files are refused at startup:
        `compare_digest(b"", b"")` is True, and refusing here keeps that from
        ever mattering.
        """
        header = self.headers.get("Authorization", "")
        scheme, _, presented = header.partition(" ")
        if scheme != "Bearer" or not presented:
            return False
        token = self.server.token.bytes
        return hmac.compare_digest(presented.encode("utf-8"), token)

    def _deny(self) -> None:
        self._fail(401, "missing or wrong token; see the agent's token file")

    # --- host / origin ----------------------------------------------------

    def _host_ok(self) -> bool:
        """Reject a host the agent does not serve (DNS-rebinding guard).

        An allowlist of literal forms, not an open set: a browser page that
        resolves one of this Mac's names must not reach `/models` with cookies
        or credentials it should not have. The loopback forms and this machine's
        own IP are the honest set; anything else is treated as rebinding.
        """
        host = urlsplit(f"http://{self.headers.get('Host', '')}").hostname or ""
        if not host:
            return False
        if host == "localhost":  # this machine's own DNS name; not rebinding
            return True
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return False
        if address.is_loopback:
            return True
        return any(address == ipaddress.ip_address(local)
                   for local in _local_ip_strings())

    def _origin_ok(self) -> bool:
        """Reject a cross-origin request: this agent has no browser clients."""
        origin = self.headers.get("Origin", "")
        return not origin  # absent is the normal case from curl / http.client

    # --- admission --------------------------------------------------------

    def _admit(self) -> bool:
        """The one pre-guard for every verb: Origin, Host, token — IN THAT ORDER.

        The order IS the security policy, so it is written once. Host and Origin
        first because they decide whether this request may address the agent at
        all (a rebinding browser context must not even reach the token check),
        then the token, which runs BEFORE any probe work — finding 1a: no probe
        runs for an unauthenticated caller. A second copy of this sequence in
        do_GET and do_POST could silently reorder and undo that.
        """
        if not self._origin_ok():
            self._fail(403, "unexpected Origin")
            return False
        if not self._host_ok():
            self._fail(403, f"host {self.headers.get('Host', '')!r} is not served")
            return False
        if not self._authorized():
            self._deny()
            return False
        return True

    # --- GET --------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        split = urlsplit(self.path)
        kind = split.path.rstrip("/")
        params = parse_qs(split.query)

        if not self._admit():
            return

        handlers = {
            "/health": self._health,
            "/state": self._state,
            "/memory": self._memory,
            "/models": self._models,
            "/free": self._free,
            "/addresses": self._addresses,
            "/has": self._has,
            "/processes": self._processes,
        }
        handler = handlers.get(kind)
        if handler is None:
            self._fail(404, f"no such endpoint: {kind}")
            return
        try:
            handler(params)
        except OSError as exc:
            self._fail(500, str(exc))

    def _health(self, _params: dict) -> None:
        self._send(200, {"version": _version(),
                         "uptime": round(time.time() - _START_TIME[0], 2)})

    def _state(self, _params: dict) -> None:
        self._send(200, pair.local_state())

    def _memory(self, params: dict) -> None:
        refresh = params.get("refresh", [""])[0] == "1"
        self._send(200, {"bytes": _MEMORY.get(refresh)})

    def _models(self, _params: dict) -> None:
        self._send(200, sync.local_models())

    def _free(self, _params: dict) -> None:
        self._send(200, {"bytes": sync.local_free_bytes()})

    def _addresses(self, _params: dict) -> None:
        # ALL addresses: filtering to a subnet is the CLIENT's decision — it is
        # the only side that knows which subnet it wants, and a filtered endpoint
        # would need the filter spelled in the query string.
        self._send(200, {"addresses": pair.local_addresses()})

    def _has(self, params: dict) -> None:
        name = params.get("name", [""])[0]
        self._send(200, {"present": pair.local_has_model(name)})

    def _processes(self, params: dict) -> None:
        """`pgrep -f` with the pattern as an argv element, NEVER a shell string.

        A NUL is refused before it reaches execve (`local_running`'s contract),
        and the pattern travels as data because the endpoint takes a REGEX from
        the wire — interpolating it into `sh -c` would let a caller run code.
        """
        pattern = params.get("pattern", [""])[0]
        pids = pair.local_pids(pattern)
        self._send(200, {"running": bool(pids), "pids": pids})

    # --- POST -------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        split = urlsplit(self.path)
        kind = split.path.rstrip("/")

        if not self._admit():
            return

        # Loopback-only. DEFENCE IN DEPTH, and deliberately so: the bearer token
        # above is the authorisation boundary. An IP check must never graduate to
        # authz — a spoofable header or a forwarded address would then control a
        # verb, and the plan records this explicitly.
        if kind == "/shutdown" and not _loopback(self.client_address):
            self._fail(403, "/shutdown is loopback-only")
            return
        if kind == "/reload":
            self._reload()
            return
        if kind == "/shutdown":
            self._shutdown()
            return
        self._fail(404, f"no such endpoint: {kind}")

    def _reload(self) -> None:
        """Re-read token and peer config without exiting.

        Re-invocable config resolution is the point: `config.peer_config()` reads
        the file NOW, rather than re-importing import-time constants that were
        frozen when the process started.

        A token that fails validation leaves the OLD token in place. A `/reload`
        that de-authenticates the service is worse than a reload that reports the
        failure and keeps serving under the token that worked, which is why the
        error is reported rather than swallowed.
        """
        holder: _Token = self.server.token
        ok = holder.load()
        from .config import peer_config
        self._send(200, {
            "reloaded": ok,
            "error": holder.reason if not ok else "",
            "peer": peer_config(),
        })

    def _shutdown(self) -> None:
        """Stop serving, exit non-zero.

        `server.shutdown()` deadlocks when called from the `serve_forever`
        thread, which the handler IS on: so the call goes through a worker
        thread regardless of which thread is answering. The non-zero exit is
        load-bearing — the plist's `KeepAlive: {SuccessfulExit: false}` relies on
        a deliberate stop looking like a stop, and a crash looking like a crash.
        """
        self._send(200, {"shutting_down": True})

        def stop() -> None:
            server: ThreadingHTTPServer = self.server  # type: ignore[assignment]
            server.shutdown()

        threading.Thread(target=stop, daemon=True).start()


def _loopback(client_address) -> bool:
    """Whether the client arrived over loopback, in any spelling of localhost."""
    try:
        return ipaddress.ip_address(client_address[0]).is_loopback
    except ValueError:
        return False


def _local_ip_strings() -> list[str]:
    """Every IPv4 address on this machine, as strings, for the Host allowlist."""
    try:
        return pair.local_addresses()
    except OSError:
        return []


_MEMORY = _Memory()
_START_TIME = [0.0]


class AgentServer(ThreadingHTTPServer):
    """The agent's HTTP server, carrying the token holder it authenticated with."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, token: _Token):
        self.token = token
        super().__init__(address, handler)


def _sigint(_sig, _frame) -> None:
    """A signal is a crash, not a stop: exit non-zero so launchd restarts.

    KeepAlive `{SuccessfulExit: false}` restarts a CRASH and lets a clean
    `/shutdown` stick; SIGINT/SIGTERM are treated as crashes here so an operator
    `kill` cannot leave the node dark.
    """
    os._exit(1)


def main(argv: list[str] | None = None) -> int:
    """Serve the agent on 0.0.0.0:$AGENT_PORT; non-zero exit on shutdown.

    Returns 1 on shutdown, and 2 when the token is unusable (which keeps the
    exit distinct for a log reader: "refused to start" vs "asked to stop").
    """
    from .config import AGENT_PORT

    holder = _Token()
    if not holder.load():
        print(f"agent: refusing to start: {holder.reason}", file=sys.stderr)
        return 2

    signal.signal(signal.SIGINT, _sigint)
    signal.signal(signal.SIGTERM, _sigint)

    _START_TIME[0] = time.time()
    server = AgentServer(("0.0.0.0", AGENT_PORT), AgentHandler, holder)
    print(f"agent: serving on 0.0.0.0:{AGENT_PORT}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
