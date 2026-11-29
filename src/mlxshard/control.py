"""The supervisor's one control verb: model lifecycle over the client listener.

Kept out of `supervisor.py` rather than inline, because that file is already over
the structure budget and the control path is a genuinely separate concern: the
supervisor proxies bytes to a model it does not speak to; this module decides
whether an authenticated caller may change that model's life.

`POST /control {"action": "start" | "stop"}` is matched BEFORE the proxy branch in
`supervisor.handle_connection`, so a proxied client path can never reach it.

Auth is the SAME bearer token the node agent uses, validated through the ONE
predicate `launchd.token_state`. Loopback alone is NOT authorisation: the plan's
security model says an IP check must never graduate to authz, and any local
process could otherwise stop the model at will. An unusable token file (missing,
empty, permissive) makes the path UNAVAILABLE (503), never silently open.
"""

from __future__ import annotations

import hmac
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .supervisor import Supervisor

#: The one control path on the client listener.
CONTROL_PATH = "/control"

#: The actions this verb understands. Unknown ones are 400 with the reason.
ACTIONS = ("start", "stop")

TOKEN_REFUSAL = "missing or wrong token; see the agent's token file"


def _authorised(headers: dict[str, str]) -> tuple[int, str]:
    """`(status, reason)` for one control request: 200 or the refusal.

    The token path is resolved at CALL time, so a `/control` after a rotation
    uses the new file rather than an import-time constant.
    """
    from . import config, launchd

    path = config.AGENT_TOKEN_FILE
    code, reason = launchd.token_state(path)
    if code != "ok":
        return 503, f"control is unavailable: {reason}"
    try:
        expected = path.read_bytes().strip()
    except OSError as exc:
        return 503, f"control is unavailable: cannot read {path}: {exc}"
    header = headers.get("Authorization", "")
    scheme, _, presented = header.partition(" ")
    if scheme != "Bearer" or not presented:
        return 401, TOKEN_REFUSAL
    if not hmac.compare_digest(presented.encode("utf-8"), expected):
        return 401, TOKEN_REFUSAL
    return 200, ""


def is_control_request(method: str, path: str) -> bool:
    """Whether this request is the control verb, matched on the exact path."""
    return method == "POST" and path.split("?", 1)[0].rstrip("/") == CONTROL_PATH


def answer(supervisor: Supervisor, headers: dict[str, str],
           body: bytes) -> tuple[int, dict]:
    """Answer one `POST /control`.

    `start` is idempotent (the supervisor returns whether it is running); `stop`
    is `evict`, safe when nothing runs. The reply is `{"action", "running"}`, so a
    caller reports the state it observed rather than the verb it asked for. Auth
    is decided before the body is parsed.
    """
    status, reason = _authorised(headers)
    if status != 200:
        return status, {"error": reason}
    try:
        requested = json.loads(body or b"{}")
    except ValueError:
        return 400, {"error": "body is not JSON"}
    action = requested.get("action") if isinstance(requested, dict) else None
    if action == "start":
        try:
            running = supervisor.start()
        except Exception as exc:  # noqa: BLE001 - report, do not crash the listener
            return 503, {"action": action, "running": False,
                         "error": str(exc)}
        return 200, {"action": action, "running": bool(running)}
    if action == "stop":
        supervisor.evict()
        return 200, {"action": action, "running": supervisor.running()}
    return 400, {"action": action,
                 "error": f"unknown action {action!r}; expected "
                          + " or ".join(repr(a) for a in ACTIONS)}
