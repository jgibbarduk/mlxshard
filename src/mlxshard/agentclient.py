"""HTTP client for each node's read-only agent.

This module moves bytes and nothing else. It deliberately imports nothing from
`pair`, `sync` or `models`: every one of them answers through this client, so
an import back into them would be a cycle the moment the agent lands.

The answer shapes, which the agent's server must serve verbatim:
one JSON object per endpoint.

    GET /state             -> {"running": bool, "pid": str, "model": str}
    GET /memory            -> {"bytes": int}
    GET /models            -> {name: bytes}
    GET /free              -> {"bytes": int}
    GET /addresses         -> {"addresses": [str, ...]}
    GET /has?name=<name>   -> {"present": bool}
    GET /processes?pattern=<regex>
                           -> {"running": bool, "pids": [str, ...]}

Questions are named in this module's vocabulary; `_ENDPOINTS` below is the ONE
place a question is mapped to the path the server's table (`agent.GET_ENDPOINTS`)
actually serves, and a test asserts every question here is in that table. The
`address` question asks `/addresses` — a one-name difference that used to 404
silently, which is why the mapping is explicit and tested rather than implicit
in an f-string.

`/processes` is the general primitive: the pattern arrives as a query parameter
and the agent passes it to `pgrep -f` as an argv element, never interpolated into
a shell string. `/state` stays fixed to SERVER_PATTERN.

Failures are values, not exceptions. Every caller already has a "the peer did
not answer" default ({} models, 0 bytes, present=True), so a probe returns None
and each caller keeps its own default rather than inheriting this module's.

Verbs (`POST /reload`, `/shutdown`, `/start`, `/stop`) go through `command`,
whose `Result` keeps the distinction a bare None would collapse: unreachable,
401, 403 and 500-with-a-message are four different things, and a refused
shutdown must not read like a down agent. `/start` and `/stop` are relayed by
the agent to the supervisor's `/control`; the client still names the agent's
own route.
"""

from __future__ import annotations

import dataclasses
import http.client
import ipaddress
import json
import os
from pathlib import Path
from urllib.parse import urlencode

from .config import AGENT_PORT

#: Question name -> the path the server serves it at. THE ONE mapping, and it
#: goes one way: questions are client vocabulary, paths are server vocabulary.
#: `address` differs from its endpoint (`/addresses`) and that difference used
#: to be an implicit f-string, which 404'd silently on every pair. A test asserts
#: every value here is a path `agent` actually serves.
_ENDPOINTS: dict[str, str] = {
    "health": "/health",
    "state": "/state",
    "memory": "/memory",
    "models": "/models",
    "free": "/free",
    "address": "/addresses",
    "has": "/has",
    "processes": "/processes",
    "reload": "/reload",
    "shutdown": "/shutdown",
    "start": "/start",
    "stop": "/stop",
    # Served by the SUPERVISOR on the client port, not by the agent: the agent's
    # `/start` and `/stop` forward here. The seam test asserts this value equals
    # `control.CONTROL_PATH` rather than an agent endpoint.
    "control": "/control",
}


@dataclasses.dataclass(frozen=True)
class _Target:
    """A parsed `host[:port]`, or the reason it cannot be dialled."""

    host: str = "127.0.0.1"
    port: int | None = None
    error: str = ""


def _parse_target(raw: str) -> _Target:
    """Split `host[:port]` and refuse anything the agent's Host allowlist would.

    `AGENT_URL` (and an ssh peer's host part) is `host[:port]`, NOT a URL: an
    `http://…` spelling makes `HTTPConnection` fail with Errno 8. And a name that
    resolves to something other than a literal IP is refused by the agent's
    Host allowlist with a 403, which `probe` then collapses into a silent
    `None`. Both are checked HERE, once, so the caller gets a diagnosable reason
    instead of an empty peer: the allowlist admits literal IPs, `localhost` and
    loopback only.
    """
    from urllib.parse import urlsplit

    text = raw.strip()
    if not text:
        return _Target()
    if "://" in text:
        return _Target(
            error=(
                f"peer {text!r} is a URL; the agent takes host[:port], "
                "e.g. MLX_AGENT_URL=10.99.0.2:8422"
            )
        )
    try:
        split = urlsplit(f"//{text}")
        host = split.hostname or ""
        port = split.port
    except ValueError as exc:
        return _Target(error=f"peer {text!r} is not host[:port]: {exc}")
    if not host:
        return _Target(error=f"peer {text!r} names no host")
    if host != "localhost":
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return _Target(
                error=(
                    f"peer {host!r} is not a literal IP, so the agent's Host "
                    "allowlist would refuse it; set MLX_AGENT_URL=<ip>[:port]"
                )
            )
    return _Target(host, port)


def _agent_target(host: str = "") -> _Target:
    """Where to point, from an explicit host, `AGENT_URL`, then `MLX_AGENT_HOST`.

    One code path so an explicit peer host and the environment spelling cannot
    disagree about what is diallable. An explicit `host` wins over `AGENT_URL`
    (the deliberate override) and both fall away for the loopback default.
    `config.AGENT_URL` is read at CALL time, like the token path, so a repointed
    override takes effect in a live process and in a test.
    """
    from . import config

    return _parse_target(host or config.AGENT_URL or os.environ.get("MLX_AGENT_HOST", ""))


def target_problem(host: str = "") -> str:
    """Why `host` cannot be dialled, "" when it can. One parse, one answer."""
    return _agent_target(host).error


def timeout_for(kind: str) -> float:
    """The budget for one question, from `shell.PROBE_BUDGETS`.

    The table lives in `shell` because the LOCAL half of every probe runs there
    too: two copies let a raise to the peer's `models` budget leave the local
    listing at the old figure. Imported inside the function because `shell`
    imports this module at module level.
    """
    from .shell import probe_budget

    return probe_budget(kind)


def _token_file() -> Path:
    """Where the bearer token lives, read from `config` at CALL time.

    Not a module-level `from .config import AGENT_TOKEN_FILE`: that binds the
    path once at import, so a test that repoints it, or a process that sets
    `MLX_AGENT_TOKEN` after import, would keep reading the old file. The same
    frozen-default defect the agent's `_Token.load` had.
    """
    from . import config

    return config.AGENT_TOKEN_FILE


def _token() -> str:
    """The bearer token, or '' when none has been installed.

    `ValueError` beside `OSError` because `read_text(encoding="utf-8")` raises
    `UnicodeDecodeError` (a `ValueError`) for a non-UTF-8 file: no token is one
    this client can present, so it reports "" rather than raising.
    """
    try:
        return _token_file().read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def installed() -> bool:
    """True when an agent has been installed on this machine.

    The token file is the marker: the installer writes it and nothing else does.
    It survives `uninstall` and a failed `bootstrap`, so it is NOT "the agent is
    up" — only `status`/`doctor` answer that. ONE caller gates on it:
    `shell.Shell.probe`, to skip a TCP attempt before any agent exists (and to
    avoid adding a connect timeout to every probe on an install that has not
    adopted the agent). It is not an installation check for diagnostics.
    """
    try:
        return _token_file().is_file()
    except OSError:
        return False


@dataclasses.dataclass(frozen=True)
class Result:
    """One answer from a node agent, distinguishing what `probe` cannot.

    A REFUSED command must not read like a DOWN agent: `401` means the token is
    wrong (fix the client), `403` means the agent refused `kind` itself, and a
    500 carries the agent's own message. `status is None` — and only that —
    means unreachable, which is the state every read caller's conservative
    default already assumes.
    """

    status: int | None
    payload: dict | None
    #: The connection was REFUSED (ECONNREFUSED): nothing is listening there.
    #: Only this — never a timeout or a reset — supports "not running"; a timeout
    #: means the peer is alive but did not answer in the budget.
    refused: bool = False

    @property
    def ok(self) -> bool:
        return self.status == 200 and isinstance(self.payload, dict)

    @property
    def unreachable(self) -> bool:
        """The agent did not answer at all — there is no status to read."""
        return self.status is None

    def error(self) -> str:
        """One human line for a failure, "" when the command succeeded.

        The distinction the GET-only client collapsed, named: a refused
        `/shutdown` is an answer, not a dead agent. The agent's own message is
        always included — three different 403s (a wrong Origin, an unserved
        Host, `/shutdown` off-loopback) are the reason this class exists, and a
        bare "403 forbidden" made them indistinguishable. A `{"error": null}`
        renders the status alone rather than "500 None".
        """
        if self.ok:
            return ""
        if self.unreachable:
            reason = ""
            if isinstance(self.payload, dict):
                raw = self.payload.get("error")
                reason = raw.strip() if isinstance(raw, str) else ""
            if reason:
                return f"unreachable: {reason}"
            return "unreachable: connection refused" if self.refused else "unreachable"
        message = ""
        if isinstance(self.payload, dict):
            raw = self.payload.get("error")
            message = raw.strip() if isinstance(raw, str) else ""
        if message:
            return f"{self.status} {message}"
        hint = {401: "unauthorized", 403: "forbidden"}.get(self.status or 0, "error")
        return f"{self.status} {hint}"


def command(
    kind: str,
    *,
    method: str = "GET",
    body: dict | None = None,
    host: str = "",
    port: int | None = None,
    timeout: float | None = None,
    bearer: str | None = None,
    **params,
) -> Result:
    """Run one request against a node agent; the ONLY transport in this file.

    GETs answer in the path; POSTs in the body. The verb is a parameter, not
    separate functions, so a new verb adds no second HTTP implementation — the
    same timeout table and the same token path serve both. The question name is
    translated to a path through `_ENDPOINTS`, never by string concatenation.

    `http.client` rather than `urllib`, and `OSError` rather than
    `urllib.error.URLError`: an exception escaping a simple HTTP handler yields
    `RemoteDisconnected`, which is a `ConnectionResetError` (an `OSError`) and a
    `BadStatusLine` (a `http.client.HTTPException`), NOT a `URLError`. Catching
    `URLError` would let exactly the failure that matters escape uncaught. Any
    of them leaves `status` None — unreachable — rather than raising.

    `timeout` is passed to the connection itself, so it bounds connect, send and
    every recv; there is no path through this function without one. When the
    caller passes none, the per-question budget from `timeout_for` applies — a
    `du` listing and a `pgrep` do not deserve the same bound.

    `bearer` overrides the token file: a caller that has ALREADY authenticated a
    presented token (the agent relaying to its supervisor) must present those
    exact bytes, not re-read a file that may have been rotated since. Default
    None reads the file per call, so every ordinary caller is unchanged.
    """
    parsed = _agent_target(host)
    if parsed.error:
        # A peer we cannot honestly dial is unreachable with a reason, not an
        # exception: every caller already treats None as "no answer".
        return Result(None, {"error": parsed.error})
    target = parsed.host
    if port is not None:
        number = port
    else:
        number = parsed.port or AGENT_PORT
    budget = timeout_for(kind) if timeout is None else timeout
    path = _ENDPOINTS.get(kind)
    if path is None:
        # HARD FAILURE, not `f"/{kind}"`. A fallback that invents a path is how
        # `address` -> `/addresses` silently 404'd for a whole release: the
        # question name and the route happened to differ, and nothing failed
        # until a live pair answered 404. An unknown question is a bug in the
        # caller, so it says so instead of guessing.
        return Result(None, {"error": f"unknown question {kind!r}"})
    if params:
        path = f"{path}?{urlencode(params)}"
    token = _token() if bearer is None else bearer
    headers: dict[str, str] = {"Authorization": f"Bearer {token}"} if token else {}
    if body is not None:
        payload_bytes = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    else:
        payload_bytes = None

    conn = http.client.HTTPConnection(target, number, timeout=budget)
    try:
        conn.request(method, path, headers=headers, body=payload_bytes)
        response = conn.getresponse()
        status = response.status
        raw = response.read()
    except ConnectionRefusedError:
        # The ONE unreachable that means "nothing is listening": no timeout, no
        # reset, no read half-answer. Callers that must distinguish "not running"
        # from "alive but slow" read this flag and nothing else.
        return Result(None, None, refused=True)
    except TimeoutError:
        # Alive but silent within the budget — NOT absence. Naming the budget
        # stops a caller reporting a live operation as a dead service.
        return Result(None, {"error": f"no answer within {budget:.0f}s", "timeout": True})
    except (OSError, http.client.HTTPException, ValueError):
        # OSError covers a reset connection; HTTPException a malformed line;
        # ValueError the invalid-header case `putheader` raises for a CR/LF
        # bearer (`Bearer abc\ndef`) and the non-UTF-8 token from `_token`, so a
        # token file no client can present reports unreachable instead of
        # raising out of the caller. Kept AFTER the refused/timeout clauses
        # because those carry distinct semantics and `ValueError` is a fallback.
        return Result(None, None)
    finally:
        conn.close()

    if status != 200:
        payload: dict | None = None
        try:
            decoded = json.loads(raw)
        except ValueError:
            decoded = None
        if isinstance(decoded, dict):
            payload = decoded
        return Result(status, payload)
    try:
        decoded = json.loads(raw)
    except ValueError:
        return Result(status, None)
    return Result(status, decoded if isinstance(decoded, dict) else None)


def probe(
    kind: str, *, host: str = "", port: int | None = None, timeout: float | None = None, **params
) -> dict | None:
    """GET one read-only fact from a node agent; None when it cannot answer.

    The thin wrapper over `command` the read callers have always had: `probe`
    returns the payload only when the agent answered AND it succeeded, so a 401
    or a 500 is exactly as invisible to a read as an unreachable agent was —
    every read caller already has its own default for that.
    """
    result = command(kind, host=host, port=port, timeout=timeout, **params)
    return result.payload if result.ok else None
