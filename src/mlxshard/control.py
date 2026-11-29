"""The supervisor's one control verb: model lifecycle over the client listener.

Kept out of `supervisor.py` rather than inline, because that file is already over
the structure budget and the control path is a genuinely separate concern: the
supervisor proxies bytes to a model it does not speak to; this module decides
whether an authenticated caller may change that model's life.

`/control` is claimed on the path ALONE, before the forwarding branch in
`supervisor.handle_connection`, and that branch returns — so no `/control`
request, of any method, is ever proxied to the model. A non-POST answers 405.

Auth is the SAME bearer token the node agent uses, through the ONE predicate
`launchd.bearer_ok` (which itself asks `launchd.token_state`). Loopback alone is
NOT authorisation: the plan's security model says an IP check must never
graduate to authz, and any local process could otherwise stop the model at will.
An unusable token file (missing, empty, permissive) makes the path UNAVAILABLE
(503), never silently open.

Every request gets bytes: a raising `start()` or `evict()` is answered 503 with
its text, matching the proxy branch's contract — a handler thread must not die
leaving the client with a FIN.

A successful `start` COUNTS AS ACTIVITY (`idle.touch()`). Without it the eviction
clock still reads the pre-start idle period, `should_evict()` stays True, and the
next tick unloads the model the operator just started — the normal case on a
supervisor that has been up longer than `idle_seconds`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .supervisor import Supervisor

#: The one control path on the client listener.
CONTROL_PATH = "/control"


def is_control_request(path: str) -> bool:
    """Whether this request addresses the control path, whatever its method."""
    return path.split("?", 1)[0].rstrip("/") == CONTROL_PATH


def _start(supervisor: Supervisor) -> bool:
    """Start the model and mark the supervisor active, if it came up."""
    running = bool(supervisor.start())
    if running:
        supervisor.idle.touch()
    return running


def _stop(supervisor: Supervisor) -> bool:
    """Evict the model; safe when nothing runs."""
    supervisor.evict()
    return supervisor.running()


#: Action -> the supervisor call it makes. THE one source the parser message and
#: the dispatch both read, so an action cannot be advertised and then 400.
HANDLERS: dict[str, Callable[[Supervisor], bool]] = {
    "start": _start,
    "stop": _stop,
}


def answer(supervisor: Supervisor, method: str, headers: Mapping[str, str],
           body: bytes) -> tuple[int, dict]:
    """Answer one request on the control path.

    `start` is idempotent (the supervisor returns whether it is running); `stop`
    is `evict`, safe when nothing runs. The reply is `{"action", "running"}`, so a
    caller reports the state it observed rather than the verb it asked for.
    """
    from . import launchd

    status, reason = launchd.bearer_ok(headers)
    if status != launchd.OK:
        return status, {"error": reason}
    if method != "POST":
        return 405, {"error": f"{method} is not allowed on {CONTROL_PATH}; "
                               "use POST"}
    try:
        requested = json.loads(body or b"{}")
    except ValueError:
        return 400, {"error": "body is not JSON"}
    action = requested.get("action") if isinstance(requested, dict) else None
    handler = HANDLERS.get(action) if isinstance(action, str) else None
    if handler is None:
        return 400, {"action": action,
                     "error": f"unknown action {action!r}; expected "
                              + " or ".join(repr(a) for a in HANDLERS)}
    try:
        running = handler(supervisor)
    except Exception as exc:  # noqa: BLE001 - a request must always get bytes
        return 503, {"action": action, "running": False, "error": str(exc)}
    return 200, {"action": action, "running": running}
