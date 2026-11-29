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
    GET /address           -> {"addresses": [str, ...]}
    GET /has?name=<name>   -> {"present": bool}
    GET /processes?pattern=<regex>
                           -> {"running": bool, "pids": [str, ...]}

`/processes` is the general primitive: the pattern arrives as a query parameter
and the agent passes it to `pgrep -f` as an argv element, never interpolated into
a shell string. `/state` stays fixed to SERVER_PATTERN.

Failures are values, not exceptions. Every caller already has a "the peer did
not answer" default ({} models, 0 bytes, present=True), so a probe returns None
and each caller keeps its own default rather than inheriting this module's.

Verbs (`POST /reload`, `POST /shutdown`) go through `command`, whose `Result`
keeps the distinction a bare None would collapse: unreachable, 401, 403 and
500-with-a-message are four different things, and a refused shutdown must not
read like a down agent.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import os
from urllib.parse import urlencode

from .config import AGENT_PORT, AGENT_TOKEN_FILE, AGENT_URL


def timeout_for(kind: str) -> float:
    """The budget for one question, from `shell.PROBE_BUDGETS`.

    The table lives in `shell` because the LOCAL half of every probe runs there
    too: two copies let a raise to the peer's `models` budget leave the local
    listing at the old figure. Imported inside the function because `shell`
    imports this module at module level.
    """
    from .shell import probe_budget

    return probe_budget(kind)


def _agent_target() -> str:
    """Where to point when the caller named no host.

    An explicit `AGENT_URL` wins over `MLX_AGENT_HOST` because it is the
    deliberate override; both fall away so a caller with a `host=` argument
    (the peer path in `Shell.probe`) is never second-guessed.
    """
    return AGENT_URL or os.environ.get("MLX_AGENT_HOST", "").strip()


def _token() -> str:
    """The bearer token, or '' when none has been installed."""
    try:
        return AGENT_TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def installed() -> bool:
    """True when an agent has been installed on this machine.

    The token file is the marker: the installer writes it and nothing else does.
    Callers use this to skip a pointless TCP attempt before any agent exists.
    """
    try:
        return AGENT_TOKEN_FILE.is_file()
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
        `/shutdown` is an answer, not a dead agent.
        """
        if self.ok:
            return ""
        if self.unreachable:
            return "unreachable"
        if self.status == 401:
            return "401 unauthorized"
        if self.status == 403:
            return "403 forbidden"
        message = ""
        if isinstance(self.payload, dict):
            message = str(self.payload.get("error", ""))
        label = f"{self.status} {message}".strip()
        return label if " " in label else f"{self.status} error"


def command(kind: str, *, method: str = "GET", body: dict | None = None,
            host: str = "", port: int | None = None,
            timeout: float | None = None, **params) -> Result:
    """Run one request against a node agent; the ONLY transport in this file.

    GETs answer in the path; POSTs in the body. The verb is a parameter, not
    separate functions, so a new verb adds no second HTTP implementation — the
    same timeout table and the same token path serve both.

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
    """
    target = host or _agent_target() or "127.0.0.1"
    number = AGENT_PORT if port is None else port
    budget = timeout_for(kind) if timeout is None else timeout
    path = f"/{kind}"
    if params:
        path = f"{path}?{urlencode(params)}"
    token = _token()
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
    except (OSError, http.client.HTTPException):
        # OSError covers connect refusal, timeouts and a reset connection.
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


def probe(kind: str, *, host: str = "", port: int | None = None,
          timeout: float | None = None, **params) -> dict | None:
    """GET one read-only fact from a node agent; None when it cannot answer.

    The thin wrapper over `command` the read callers have always had: `probe`
    returns the payload only when the agent answered AND it succeeded, so a 401
    or a 500 is exactly as invisible to a read as an unreachable agent was —
    every read caller already has its own default for that.
    """
    result = command(kind, host=host, port=port, timeout=timeout, **params)
    return result.payload if result.ok else None
