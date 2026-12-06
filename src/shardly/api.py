"""Talking to the served pair over its OpenAI-compatible API.

The client half is deliberately boring: it sends `model: default_model`
(the only value upstream maps to the resident weights) and reports what came
back. It is also the only honest readiness signal — `/health` answers 200
before the weights finish loading.
"""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import DEFAULT_MODEL_ID, Cluster, CLUSTER_DEFAULT

#: Everything a client round trip can raise instead of answering. Defined ONCE
#: because five sites used to carry hand-written tuples and four of them were
#: wrong: `http.client.IncompleteRead` / `BadStatusLine` / `LineTooLong` inherit
#: from `Exception` alone, so a truncated body or a garbage status line escaped
#: every `(URLError, OSError, ValueError)` catch and killed the caller.
#:
#: * `OSError` — resets, refusals, timeouts, and `urllib.error.URLError`
#:   (verified a subclass of `OSError`, so it is deliberately NOT listed).
#: * `ValueError` — a `json` decode fault, and the invalid-header `ValueError`
#:   `http.client.putheader` raises for CR/LF in a bearer token.
#: * `HTTPException` — `IncompleteRead`, `BadStatusLine`, `LineTooLong`.
TRANSPORT_ERRORS = (OSError, ValueError, http.client.HTTPException)


@dataclass
class Reply:
    """What one completion produced, or why it failed."""

    ok: bool
    #: The server returned a well-formed choice. Readiness means this, not
    #: `ok`: a reasoning model given a tiny budget answers with empty content
    #: and finish_reason="length", which still proves both ranks generated.
    completed: bool = False
    text: str = ""
    finish_reason: str = ""
    tool_calls: list[dict] | None = None
    error: str = ""
    seconds: float = 0.0


def _post(cluster: Cluster, path: str, body: dict, timeout: float) -> object:
    """POST and decode the body. Returns whatever `json.loads` produced.

    Annotated `object`, not `dict`: the bytes come from a server we do not
    control, and `[]` / `null` / a bare string are all valid JSON. `chat`
    validates the shape; claiming `dict` here would be a lie mypy could not see.
    """
    request = urllib.request.Request(
        f"{cluster.api_base}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def chat(
    cluster: Cluster = CLUSTER_DEFAULT,
    *,
    messages: list[dict],
    max_tokens: int = 64,
    tools: list[dict] | None = None,
    timeout: float = 300.0,
) -> Reply:
    """One non-streaming completion. Never raises; failures return `ok=False`."""
    body: dict = {
        "model": DEFAULT_MODEL_ID,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if tools:
        body["tools"] = tools
    started = time.time()
    try:
        payload = _post(cluster, "/v1/chat/completions", body, timeout)
    except urllib.error.HTTPError as exc:
        # The error body is read HERE, not by `_post`, so it is outside the
        # transport tuple above and its own read can raise. A server that dies
        # mid-generation answers 404 with a `Content-Length` it never fills, so
        # `exc.read()` raises `IncompleteRead` OUT OF the clause whose whole job
        # is to return `Reply(ok=False)` - the same escape this tuple exists to
        # close, one line deeper. Reproduced with a 500 whose body is short.
        try:
            detail = exc.read().decode(errors="replace")[:400]
        except TRANSPORT_ERRORS as read_error:
            detail = f"(error body unreadable: {type(read_error).__name__})"
        return Reply(False, error=f"HTTP {exc.code}: {detail}", seconds=time.time() - started)
    except TRANSPORT_ERRORS as exc:
        return Reply(False, error=f"{type(exc).__name__}: {exc}", seconds=time.time() - started)

    if not isinstance(payload, dict):
        return Reply(
            False,
            error=f"malformed payload: {type(payload).__name__} {json.dumps(payload)[:300]}",
            seconds=time.time() - started,
        )
    choices = payload.get("choices") or []
    if not isinstance(choices, list):
        return Reply(
            False,
            error=f"malformed payload: choices is {type(choices).__name__}",
            seconds=time.time() - started,
        )
    if not choices:
        return Reply(
            False, error=f"no choices: {json.dumps(payload)[:300]}", seconds=time.time() - started
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        return Reply(
            False,
            error=f"malformed payload: choice is {type(choice).__name__}",
            seconds=time.time() - started,
        )
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        return Reply(
            False,
            error=f"malformed payload: message is {type(message).__name__}",
            seconds=time.time() - started,
        )
    content = message.get("content") or ""
    if not isinstance(content, str):
        return Reply(
            False,
            error=f"malformed payload: content is {type(content).__name__}",
            seconds=time.time() - started,
        )
    content = content.strip()
    calls = message.get("tool_calls") or None
    finish = choice.get("finish_reason") or ""
    # A tool call with empty text is a success; empty text with no call is not.
    ok = bool(content) or bool(calls)
    return Reply(
        ok=ok,
        completed=True,
        text=content,
        finish_reason=finish,
        tool_calls=calls,
        error="" if ok else f"empty response (finish_reason={finish!r})",
        seconds=time.time() - started,
    )


def healthy(cluster: Cluster = CLUSTER_DEFAULT, *, timeout: float = 2.0) -> bool:
    """Is rank 0 answering HTTP? Not a readiness signal; see module docstring."""
    try:
        with urllib.request.urlopen(f"{cluster.api_base}/health", timeout=timeout) as response:
            return response.status == 200
    except TRANSPORT_ERRORS:
        return False


def wait_port(port: int, timeout: float, host: str = "127.0.0.1") -> bool:
    """Wait until something listens on a TCP port."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.5)
    return False
