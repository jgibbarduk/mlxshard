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
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlencode

from .config import CLUSTER

#: Default agent port. Defined here rather than in `config` only because this
#: group may not touch that module; group B moves it beside `API_PORT`.
AGENT_PORT = int(os.environ.get("MLX_AGENT_PORT", "8421"))

#: Bearer token written by the agent's installer. A missing file means "send no
#: header" rather than an error: the agent answers 401 and this returns None,
#: which is the same value as "unreachable" to every caller.
TOKEN_FILE = Path(os.environ.get("MLX_AGENT_TOKEN") or CLUSTER / "agent.token")


def timeout_for(kind: str) -> float:
    """The budget for one question, from `shell.PROBE_BUDGETS`.

    The table lives in `shell` because the LOCAL half of every probe runs there
    too: two copies let a raise to the peer's `models` budget leave the local
    listing at the old figure. Imported inside the function because `shell`
    imports this module at module level.
    """
    from .shell import probe_budget

    return probe_budget(kind)


def _token() -> str:
    """The bearer token, or '' when none has been installed."""
    try:
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def installed() -> bool:
    """True when an agent has been installed on this machine.

    The token file is the marker: the installer writes it and nothing else does.
    Callers use this to skip a pointless TCP attempt before any agent exists.
    """
    try:
        return TOKEN_FILE.is_file()
    except OSError:
        return False


def probe(kind: str, *, host: str = "", port: int | None = None,
          timeout: float | None = None, **params) -> dict | None:
    """GET one read-only fact from a node agent; None when it cannot answer.

    `http.client` rather than `urllib`, and `OSError` rather than
    `urllib.error.URLError`: an exception escaping a simple HTTP handler yields
    `RemoteDisconnected`, which is a `ConnectionResetError` (an `OSError`) and a
    `BadStatusLine` (a `http.client.HTTPException`), NOT a `URLError`. Catching
    `URLError` would let exactly the failure that matters escape uncaught.

    `timeout` is passed to the connection itself, so it bounds connect, send and
    every recv; there is no path through this function without one. When the
    caller passes none, the per-question budget from `timeout_for` applies — a
    `du` listing and a `pgrep` do not deserve the same bound.
    """
    target = host or os.environ.get("MLX_AGENT_HOST", "").strip() or "127.0.0.1"
    number = AGENT_PORT if port is None else port
    budget = timeout_for(kind) if timeout is None else timeout
    path = f"/{kind}"
    if params:
        path = f"{path}?{urlencode(params)}"
    token = _token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    conn = http.client.HTTPConnection(target, number, timeout=budget)
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            return None
        body = response.read()
        payload = json.loads(body)
    except (OSError, http.client.HTTPException, ValueError):
        # ValueError covers a truncated or non-JSON body; OSError covers connect
        # refusal, timeouts and a reset connection.
        return None
    finally:
        conn.close()
    return payload if isinstance(payload, dict) else None
