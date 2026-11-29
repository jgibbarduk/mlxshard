"""Reading a child process's result line off stdout.

Two runtimes fork a helper interpreter and read one JSON line back: `image.py`
runs mflux, and `config.py` asks the serving interpreter what an architecture can
do. Both children run in an environment where this package is not installed, so
they cannot import the sentinel; `with_sentinel` injects it rather than letting a
second literal drift from this one.

The sentinel is load-bearing, not decoration: `mlx_lm.models.olmo` prints
"To run olmo install ai2-olmo: pip install ai2-olmo" on stdout while it imports.
A child that pipes that line ahead of its payload makes `json.loads(stdout)` raise,
which is how a loadable architecture was reported as unsupported.
"""

from __future__ import annotations

import json

#: Sentinel prefix a child prints on stdout before its JSON payload.
RESULT_PREFIX = "MLXSHARD_RESULT "


def with_sentinel(body: str) -> str:
    """A child script whose `RESULT_PREFIX` is this module's, bound once.

    The child cannot import this package (`uv tool` installs have no mlx-lm, and
    the probes must run in the *serving* interpreter), so the constant is written
    into the script instead of being retyped there. One definition, one value.
    """
    return f"RESULT_PREFIX = {RESULT_PREFIX!r}\n" + body


def parse_result(returncode: int, stdout: str) -> dict | None:
    """The child's sentinel-prefixed JSON payload, or None.

    Gates on returncode first: a failed run can still leave a sentinel line on
    stdout (a truncated flush, a retry's earlier attempt), and reporting that as
    a result is how a failed run gets recorded as a verified one.

    The **last** matching line wins, and a payload that is not a JSON object is
    None rather than an exception. Searching is normal, not defensive: a module
    that prints a pip hint on import puts that line ahead of the payload.
    """
    if returncode != 0:
        return None
    for line in reversed(stdout.splitlines()):
        if not line.startswith(RESULT_PREFIX):
            continue
        try:
            payload = json.loads(line[len(RESULT_PREFIX) :])
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None
    return None
