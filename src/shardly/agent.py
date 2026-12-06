"""The per-node agent: a token-authenticated control-plane HTTP server.

One small server per Mac, answering the read-only questions the CLI used to ssh
for, plus four verbs (`/reload`, `/shutdown`, `/start`, `/stop`). Binds 0.0.0.0
so the LAN and the Thunderbolt link reach it; the bearer token is the ONLY
authorisation boundary. An IP check on `/shutdown` is convenience, not security,
and must never be promoted to authz — see the comment on `do_POST`.

STRUCTURE BUDGET: this module is over the 300-line warn line, and group B's
review fixes added to it. The pending split, recorded so nobody mistakes the
size for an endorsement: `AgentHandler` plus the endpoint tables (the request
half) from the server lifecycle (`AgentServer`, `_Token`, `_Memory`, `main`,
the signal handler). Do not add endpoints without making it.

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
* A pre-auth thread must be bounded: `timeout = 10` on the handler class bounds
  how long one connection may hold a thread, and `AgentServer.MAX_WORKERS`
  bounds how many threads exist at once. `timeout` alone bounds duration, not
  count.
"""

from __future__ import annotations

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

from . import config, launchd, pair, sync


#: The package version, or "source" when running from a checkout. `/health`
#: publishes it so a client can tell which agent it reached; a source checkout
#: has no dist metadata and must not crash the server over a cosmetic header.
def _version() -> str:
    try:
        return importlib.metadata.version("shardly")
    except importlib.metadata.PackageNotFoundError:
        return "source"


_VERSION = _version()

#: The endpoints this server actually serves, path -> handler method name. The
#: ONE definition of the server's vocabulary: `do_GET` dispatches from it, and
#: the client's question table is tested against it. A question the client can
#: send that is absent here is a 404 that no question-level stub can see.
GET_ENDPOINTS: dict[str, str] = {
    "/health": "_health",
    "/state": "_state",
    "/memory": "_memory",
    "/models": "_models",
    "/free": "_free",
    "/addresses": "_addresses",
    "/has": "_has",
    "/processes": "_processes",
}

#: The verbs. Separate from `GET_ENDPOINTS` because `do_POST` applies the
#: loopback gate to `/shutdown` and no GET may be dispatched there. `/start`
#: and `/stop` are lifecycle verbs: they forward to the supervisor's one
#: `/control` path rather than owning a model themselves.
POST_ENDPOINTS: frozenset[str] = frozenset({"/reload", "/shutdown", "/start", "/stop"})


class _Token:
    """The bearer token, re-readable, refusing an unusable one.

    `load` raises when the file is missing, empty or permissive (`st_mode &
    0o077`): the agent must not come up half-authenticated. `reload` re-reads
    for `/reload` and KEEPS the old token on any failure — a reload that
    de-authenticates the service is worse than a reload that does nothing.

    The default path is resolved at CALL time from `config`, never bound as a
    default argument: a default argument freezes the import-time value, so a
    `/reload` after `SHARDLY_AGENT_TOKEN` (or the config constant) changed would
    re-read the old file and report success. That is precisely the
    re-invocable-config property this holder exists to provide.
    """

    def __init__(self) -> None:
        self.bytes = b""
        self.reason = ""

    def load(self, path: Path | None = None) -> bool:
        """Read and validate `path` (default: config's now); False when unusable."""
        from . import launchd

        if path is None:
            from . import config

            path = config.AGENT_TOKEN_FILE
        code, reason = launchd.token_state(path)
        if code != "ok":
            self.reason = reason
            return False
        self.bytes = path.read_bytes().strip()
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
            cached = self._bytes
        if cached is not None and not refresh:
            return cached
        # The probe carries a 60 s budget; it runs OUTSIDE the lock so a second
        # `/memory` caller is answered from the old value immediately rather
        # than waiting behind it.
        from .config import VENV_PY
        from .models import local_working_set_of

        value = local_working_set_of(str(VENV_PY))
        with self._lock:
            self._bytes = value
        return value


class AgentHandler(BaseHTTPRequestHandler):
    """One request at a time per connection, over HTTP/1.0 (no keep-alive).

    `timeout = 10` bounds every read a client can hold open before the thread
    exits: unbounded pre-auth threads on 0.0.0.0 is the review finding 1a, and
    the token check runs before any probe work as the second half of the same
    fix.
    """

    timeout = 10
    server_version = f"shardly-agent/{_VERSION}"
    sys_version = ""

    # --- plumbing ---------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:  # noqa: A002 - stdlib API
        """One stderr line per request, from the stdlib's own format."""
        print(f"{self.address_string()} - {fmt % args}", file=sys.stderr, flush=True)

    def send_error(self, code, message=None, explain=None):
        """A JSON error body, not the stdlib's HTML page.

        `error_content_type` only relabels a header: `send_error` builds the BODY
        from `error_message_format`/`responses`, so a class attribute left the
        ~486 B HTML page intact. This agent is a JSON API, so the body is one
        JSON object for every error the stdlib itself raises (a malformed request
        line, an unsupported method, a too-long header line).
        """
        try:
            short, _long = self.responses[code]
        except KeyError:
            short = "error"
        text = str(message or short)
        body = json.dumps({"error": text}).encode("utf-8")
        self.log_error("code %d, message %s", code, text)
        self.close_connection = True
        self.send_response(code, message)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if getattr(self, "command", None) != "HEAD" and code >= 200 and code not in (204, 304):
            self.wfile.write(body)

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

        Delegates to `launchd.bearer_ok`, the ONE bearer check, against the bytes
        `_Token` loaded at start (`/reload` refreshes them). The comparison and
        the empty-header refusal live there; the validity of the token FILE was
        settled by `_Token.load` at startup, so a live agent never re-reads it on
        the request path.
        """
        # `self.headers` is passed as the Mapping it is, so the header lookup
        # stays case-insensitive; `dict(...)` would freeze the client's casing.
        return launchd.bearer_ok(self.headers, expected=self.server.token.bytes)[0] == launchd.OK

    def _deny(self) -> None:
        self._fail(401, launchd.TOKEN_REFUSAL)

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
        return any(address == ipaddress.ip_address(local) for local in self.server.addresses)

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

        handler_name = GET_ENDPOINTS.get(kind)
        if handler_name is None:
            self._fail(404, f"no such endpoint: {kind}")
            return
        handler = getattr(self, handler_name)
        try:
            handler(params)
        except OSError as exc:
            self._fail(500, str(exc))

    def _health(self, _params: dict) -> None:
        uptime = time.time() - self.server.started_at
        self._send(200, {"version": _VERSION, "uptime": round(uptime, 2)})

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
        """Which pids here match `pattern`, filtered to real servers.

        `pgrep -f` matches any command line containing the pattern, and rank 1 is
        launched as `ssh <peer> ... mlx_lm.server ...`, so an ssh CLIENT matches
        while being a client rather than a server. The local half learned this
        (`pair._local_server_pids` keeps only python processes); the peer's answer
        did not, so `Shell.peer_running` saw a wrapper as a server and `peer_kill`
        waited out all ten retries before reporting "still running after SIGKILL".

        When the pattern names no server at all (a diagnostic pattern), the
        unfiltered answer is the honest one: "nothing matches this" is the
        question, not "no python process matches this". That is why the filter is
        keyed on `SERVER_PATTERN` rather than applied blindly.

        A NUL is refused before it reaches execve (`local_running`'s contract),
        and the pattern travels as data because the endpoint takes a REGEX from
        the wire — interpolating it into `sh -c` would let a caller run code.
        """
        pattern = params.get("pattern", [""])[0]
        if pattern == config.SERVER_PATTERN:
            pids = [str(pid) for pid, _, _ in pair._local_server_pids(stamps=False)]
        else:
            pids = pair.local_pids(pattern)
        self._send(200, {"running": bool(pids), "pids": pids})

    # --- POST -------------------------------------------------------------

    #: Cap on a request body this agent will drain. A POST carries no payload
    #: today (the verbs take query parameters or nothing), but `command(...,
    #: body=...)` is public, and a body larger than the socket buffer would
    #: otherwise leave the client blocked mid-send and read as "unreachable".
    MAX_BODY = 64 * 1024

    def _drain_body(self) -> bool:
        """Consume the request body, or refuse one too large to be honest.

        Unread, a body larger than the socket buffer resets the connection while
        the client is still writing: the client sees a reset instead of the 200
        we sent, which is worse than a refusal. Draining makes the request
        complete regardless of what the client sent; an oversized one is refused
        with 413 so the failure is named rather than inferred.
        """
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._fail(400, "Content-Length is not a number")
            return False
        if length < 0:
            self._fail(400, "Content-Length is negative")
            return False
        if length > self.MAX_BODY:
            self._fail(413, f"request body exceeds {self.MAX_BODY} bytes")
            return False
        remaining = length
        while remaining:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)
        return True

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        split = urlsplit(self.path)
        kind = split.path.rstrip("/")

        if not self._admit():
            return
        if not self._drain_body():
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
        if kind in ("/start", "/stop"):
            self._supervisor_verb(kind.lstrip("/"))
            return
        self._fail(404, f"no such endpoint: {kind}")

    def _supervisor_verb(self, action: str) -> None:
        """Forward a model lifecycle verb to the supervisor's `/control`.

        The supervisor owns the model lifecycle and the client port; the agent
        only lends its wider, token-authenticated listener. The outbound call
        goes through `agentclient.command`, the one transport this project has,
        so the timeout table and the token path cannot drift into a second
        implementation.

        The budget is the supervisor's own WORST-CASE arithmetic
        (`supervisor.START_BUDGET` / `STOP_BUDGET`), not a guess: a shorter one
        times out while the supervisor is alive mid-start and reads as absence —
        the wrong diagnosis this feature exists to avoid. On a timeout the answer
        says it did not answer within Ns; only a refused connection asserts the
        supervisor is not running.

        The bearer presented is the SAME byte string `_admit` validated
        (`self.server.token.bytes`), NOT a fresh read of the token file. If the
        file is rotated on disk while the agent still holds the old bytes, a
        caller presenting the OLD token would pass `_admit`, and `command` would
        then read the NEW file and authenticate with it — executing the verb for
        a stale holder until `/reload`/restart. Presenting the admitted bytes
        makes a post-rotation stale token fail closed end to end.
        """
        from . import agentclient, config
        from .supervisor import START_BUDGET, STOP_BUDGET

        budget = START_BUDGET if action == "start" else STOP_BUDGET
        # `config.API_PORT` at CALL time, not `CLUSTER_DEFAULT.api_port`: the
        # Cluster field froze the value when the dataclass was defined, so a
        # repointed API port would send this verb to the old listener.
        result = agentclient.command(
            "control",
            method="POST",
            body={"action": action},
            host="127.0.0.1",
            port=config.API_PORT,
            timeout=budget,
            bearer=self.server.token.bytes.decode("utf-8"),
        )
        if result.unreachable:
            if result.refused:
                self._fail(
                    503,
                    "the supervisor is not running; its launchd job is "
                    "KeepAlive false, so it is not restarted automatically — "
                    "fix: shardly autostart install (or log in again)",
                )
            else:
                self._fail(
                    504,
                    f"the supervisor did not answer within {budget:.0f}s; the "
                    "operation may still be running — check: shardly ps",
                )
            return
        if result.ok:
            self._send(200, result.payload or {})
            return
        # The supervisor's MESSAGE, not `error()`: that prefixes the status
        # ("400 unknown action ...") and the status is already the HTTP code, so
        # the body would say it twice.
        message = ""
        if isinstance(result.payload, dict):
            raw = result.payload.get("error")
            message = raw.strip() if isinstance(raw, str) else ""
        self._fail(result.status or 502, message or "the supervisor refused")

    def _reload(self) -> None:
        """Re-read token and peer config without exiting.

        Re-invocable config resolution is the point: `_Token.load` resolves the
        token path at CALL time and `config.peer_config()` reads the file NOW,
        rather than re-importing import-time constants frozen when the process
        started.

        The status follows the reload: 200 only when the token was re-read and
        accepted. A failure answers 500 with the reason, because the one verb
        whose job is reporting a bad reload must not look successful — a client
        reading `Result.ok` would otherwise see a failed reload as a clean one.
        The OLD token remains in force either way: a `/reload` that
        de-authenticates the service is worse than one that reports the failure
        and keeps serving under the token that worked.
        """
        holder: _Token = self.server.token
        ok = holder.load()
        self.server.refresh_addresses()
        from .config import peer_config

        payload = {
            "reloaded": ok,
            "error": holder.reason if not ok else "",
            "peer": peer_config(),
        }
        self._send(200 if ok else 500, payload)

    def _shutdown(self) -> None:
        """Stop serving; `main()` then exits 0.

        `server.shutdown()` deadlocks when called from the `serve_forever`
        thread, which the handler IS on: so the call goes through a worker
        thread regardless of which thread is answering.

        The ZERO exit is load-bearing. The plist's `KeepAlive: {SuccessfulExit:
        false}` restarts the job on a NON-ZERO exit and leaves a zero exit
        stopped (`launchd.plist(5)`: "restarted in the inverse condition"), so a
        deliberate stop must exit 0 or launchd relaunches it within
        ThrottleInterval. A crash still exits 1 by the default
        unhandled-exception path, and SIGINT/SIGTERM exit 1 in `_sigint`: a
        signal is a crash.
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


_MEMORY = _Memory()


class AgentServer(ThreadingHTTPServer):
    """The agent's HTTP server, carrying the token holder it authenticated with.

    `handle_error` lives HERE, not on the handler: socketserver dispatches it
    through `BaseServer` (`BaseServer._handle_request_noblock` catches the
    exception the handler raised), so an override on `AgentHandler` never runs.
    The contract chosen deliberately: `process_request_thread` catches broadly
    and this logs one line instead of the stdlib's traceback wall. The client
    sees a FIN with no response, which is the honest answer for "the handler
    broke" — every caller already treats an unparsed answer as no answer.

    `addresses` is the Host allowlist, sampled once at start and refreshed by
    `/reload`: `ifconfig` on the pre-auth path let a LAN client fork a process
    per request with no token. The allowlist describes THIS machine and changes
    at reboot speed, so a cached copy is as correct as a per-request one.
    """

    daemon_threads = True
    allow_reuse_address = True

    #: Ceiling on concurrent handler threads. `timeout` bounds how long one
    #: socket may hold a thread; this bounds how many threads exist at once, so
    #: an unauthenticated flood cannot exhaust the process's thread table.
    MAX_WORKERS = 32

    def __init__(self, address, handler, token: _Token, addresses: list[str] | None = None):
        self.token = token
        self.started_at = time.time()
        self.addresses = list(addresses) if addresses is not None else pair.local_addresses()
        self._workers = threading.BoundedSemaphore(self.MAX_WORKERS)
        super().__init__(address, handler)

    def refresh_addresses(self) -> None:
        """Re-sample this machine's addresses, for `/reload`."""
        self.addresses = pair.local_addresses()

    def process_request(self, request, client_address) -> None:
        """Start one handler thread, refusing beyond `MAX_WORKERS`."""
        if not self._workers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._workers.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._workers.release()

    def handle_error(self, request, client_address) -> None:
        """One line, not a traceback wall: the handler broke, the client is gone."""
        exc = sys.exception()
        reason = f"{type(exc).__name__}: {exc}" if exc else "unknown handler error"
        print(f"agent: {client_address[0]} raised {reason}", file=sys.stderr, flush=True)


def _sigint(_sig, _frame) -> None:
    """A signal is a crash, not a stop: exit non-zero so launchd restarts.

    KeepAlive `{SuccessfulExit: false}` restarts on a NON-ZERO exit and leaves a
    zero exit stopped, so a `/shutdown` must exit 0; this handler covers the
    other direction. SIGINT/SIGTERM are treated as crashes here so an operator
    `kill` cannot leave the node dark.
    """
    os._exit(1)


def main(argv: list[str] | None = None) -> int:
    """Serve the agent on 0.0.0.0:$AGENT_PORT.

    Returns 0 after a deliberate `/shutdown` (launchd's `SuccessfulExit: false`
    leaves a zero exit stopped), 1 on an unhandled exception (a crash), and 2
    when the token is unusable, which keeps "refused to start" distinct for a
    log reader. Exit 2 relaunches under KeepAlive by design: it self-heals once
    the token file is fixed.
    """
    from .config import AGENT_PORT

    holder = _Token()
    if not holder.load():
        print(f"agent: refusing to start: {holder.reason}", file=sys.stderr)
        return 2

    signal.signal(signal.SIGINT, _sigint)
    signal.signal(signal.SIGTERM, _sigint)

    server = AgentServer(("0.0.0.0", AGENT_PORT), AgentHandler, holder)
    print(f"agent: serving on 0.0.0.0:{AGENT_PORT}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
