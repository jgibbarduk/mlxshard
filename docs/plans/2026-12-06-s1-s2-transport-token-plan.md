# Plan: S1/S2 — transport catch set (B1+B2+B6) and token bytes (B3)

Epic 3 of the bug-hunt sequencing. Worktree `fix/s1-s2-transport-token`.

## The two defects, as proven

### S1: transport catches miss `HTTPException`

`http.client.IncompleteRead` / `BadStatusLine` / `LineTooLong` inherit from
`HTTPException`, which inherits from `Exception` only — **not** `OSError`, **not**
`ValueError`. Verified against the real CPython:

```
IncompleteRead  mro: IncompleteRead, HTTPException, Exception, BaseException
issubclass(IncompleteRead, (OSError, ValueError)) -> False
```

Reproduced against the real `api.chat` with loopback sockets:

| server behaviour | result |
|---|---|
| `Content-Length: 500`, 18 bytes sent | **ESCAPED** `IncompleteRead` |
| garbage status line | **ESCAPED** `BadStatusLine` |
| 100 KiB header line | **ESCAPED** `LineTooLong` |
| non-UTF-8 body | returned `ok=False` (JSONDecodeError, a `ValueError`) — already handled |

`api.chat`'s docstring says "Never raises; failures return `ok=False`". Three
classes escape it. Callers do not guard: `models.py:367`, `models.py:747`,
`pair.py:1213`, `cli.py:1253`.

Affected catch sites and their current tuples:

| site | now | defect |
|---|---|---|
| `api.py:72` `chat` | `(URLError, OSError, ValueError)` | HTTPException escapes |
| `api.py:103` `healthy` | `(URLError, OSError, ValueError)` | BadStatusLine escapes (B2) |
| `agentclient.py:337` `command` | `(OSError, http.client.HTTPException)` | correct already |
| `supervisor.py:532` `_healthy_once` | `(URLError, OSError)` | HTTPException escapes |
| `supervisor.py:546` `_await_health` | `(URLError, OSError)` | HTTPException escapes; reached from `start()` at :275, so a malformed `/health` raises out of `start` instead of "did not become healthy" |

### B2: `ValueError` from a bad Bearer header

`agentclient.command:315` builds `f"Bearer {token}"`. `http.client.putheader`
raises `ValueError("Invalid header value ...")` for CR/LF, and no clause catches
`ValueError`. Reproduced: `Bearer abc\ndef` -> `ValueError`.

Also `agentclient._token:181` catches only `OSError`, so a non-UTF-8 token file
raises `UnicodeDecodeError` (a `ValueError`).

### B3: `token_state` certifies a token no client can present

`launchd.token_state` reads `read_bytes().strip()` and checks only
missing/unreadable/empty/permissive. Reproduced:

| token bytes | `token_state` | what the agent then does |
|---|---|---|
| `b"secret\r\nX-Injected: yes"` | `ok` | header with CRLF; every client raises `ValueError` |
| `b"\xff\xfe\xfdsecret"` | `ok` | **crashes** at `agent.py:434` `.decode("utf-8")` |
| `b"sec\nret"` | `ok` | every client raises `ValueError` |
| `b"sec\x00ret"` | `ok` | accepted by `http.client` |

Measured constraint — **and the plan's first draft had this wrong.** `http.client`
puts header values through a **latin-1** codec, so the full rule is three clauses:

| character | `putheader` |
|---|---|
| CR, LF (U+000D, U+000A) | `ValueError: Invalid header value` |
| NUL, tab, DEL (U+0000, U+0009, U+007F) | accepted |
| U+00E9, U+00FF | accepted |
| **U+0100, U+20AC (euro), U+1F600 (emoji)** | **`UnicodeEncodeError`** |

All four measured on this machine. So `valid UTF-8 + no CR/LF` is **not** enough:
a token holding a euro sign or an emoji certifies `"ok"` and then every client
raises `UnicodeEncodeError` — B3 exactly, over a narrower byte set.

The rule is therefore: valid UTF-8, no CR/LF, **and every character <= U+00FF**.
`UnicodeEncodeError` is itself a `ValueError`, so the catch tuple would swallow it,
which is why the token must be refused at the source rather than tolerated at the
client.

## Design

### One catch tuple, defined once

`api.py` does **not** currently import `http.client` (its imports are `json`,
`socket`, `time`, `urllib.error`, `urllib.request`, `dataclasses`, `.config`), so
the design adds it. `api.py` is imported by `cli`/`models`/`pair` and imports none
of them — no cycle. `agentclient` imports only `config.API_PORT`.
`supervisor` imports `config`. So `api.py` is the one place both may import from.

```python
# api.py
TRANSPORT_ERRORS = (OSError, ValueError, http.client.HTTPException)
```

Why each member:
- `OSError` — resets, refusals, `URLError` (a subclass, verified), timeouts.
- `ValueError` — `json` decode faults AND the invalid-header `ValueError` (B2).
- `http.client.HTTPException` — `IncompleteRead`, `BadStatusLine`, `LineTooLong`.

Consumers: `api.chat` (:72), `api.healthy` (:103), `supervisor._healthy_once`
(:532), `supervisor._await_health` (:546) as `(api.TRANSPORT_ERRORS)`.
`agentclient.command` keeps its own ordering — it must test `ConnectionRefusedError`
and `TimeoutError` *before* the tuple, because `is_refused`/`is_timeout` are
distinct semantics — and its tuple gains `ValueError`.

**`supervisor.forward` is deliberately NOT wrapped.** Its `except` is the caller
`handle_connection`'s blanket clause, which already turns any failure into a 503.
Wrapping it would convert an infrastructure fault into an upstream-failure tuple
and would lose the cause. B6's `forward` arm is therefore *read and declined*, with
that reasoning recorded in code.

### Token validation, one place

New code in `token_state`, placed after the empty check and **before** the mode
check (so a CRLF token with bad mode reports the content fault, which is the more
actionable one):

```python
try:
    text = token.decode("utf-8")
    text.encode("latin-1")  # http.client puts header values through latin-1
except UnicodeDecodeError:
    return "invalid", f"{path} is not valid UTF-8; {INVALID_TOKEN_FIX}"
except UnicodeEncodeError:
    return "invalid", f"{path} holds a character above U+00FF, which no HTTP header can carry; {INVALID_TOKEN_FIX}"
if "\r" in text or "\n" in text:
    return "invalid", f"{path} contains a newline; {INVALID_TOKEN_FIX}"
```

`INVALID_TOKEN_FIX` names the remedy the way the permissive refusal does, and
reuses the wording already at `sync.py:422`: ``delete it and run `mlxshard agent
install` ``. One string, one place.

The `"invalid"` code is added to the docstring's enumerated list at
`launchd.py:76-81` — that list is the module's stated contract — and to the two
other places that restate the codes (`control.py:17`, `sync.py:399`).

`ensure_token` already has `if code in ("missing", "empty"): mint` else
`raise TokenRefused(f"refusing to replace {target}: {_reason}")`. A new `"invalid"`
code therefore **refuses to overwrite and names why** — no change needed there,
and that is the safe direction: the user's file is not silently replaced.

Consumers that branch on `code == "ok"` / `!= "ok"` inherit the new code with no
edits: `token_problem` (launchd.py:98), `bearer_ok` (:144), `_Token.load`
(agent.py:112), `agentcli._token` (agentcli.py:257), `sync._local_token`
(sync.py:407).

**One consumer does not, and it matters.** The peer rotation program
`_TOKEN_PROGRAM` (sync.py:362-377) branches *only* on `code == "permissive"`
(exit 3) and **falls through to overwrite on everything else**. For `"invalid"`
that fall-through is the behaviour we want — rotation is how a corrupted peer
token gets repaired, and the peer agent is crash-looping on exit 2 until it is —
but it is now load-bearing and must be pinned by a test, or a future "hardening"
silently turns repair into a no-op.

**The two reviewers disagreed here; resolved from the repo.** PlanPy proposed
refusing on `"invalid"` in the peer program too, for symmetry with the local half.
That would break the repair path: `mirror_token` exists to write *this* Mac's good
token to the peer, and the local half's own refusal message (`sync.py:422`) tells
the user the remedy is *"rotate it on this Mac with `mlxshard agent install`"*. A
corrupt peer token is therefore **repaired by overwriting it**; refusing there
would make it unfixable without SSH, which is the thing the no-SSH install exists
to avoid. The asymmetry is correct and is recorded in the code: the local half is
the SOURCE and never spreads a bad secret, the peer half is the TARGET of a
known-good one.

**Dead code this closes.** `sync._local_token` re-decodes the token as UTF-8 at
`sync.py:417-426` and logs its own wording. Once `token_state` returns `"invalid"`
for non-UTF-8, that block is unreachable, and a second wording is free to drift.
Delete it; `token_state`'s one reason sentence is the whole report.

**Ordering consequence, decided deliberately.** Placing the content check before
the mode check flips one existing arm: a file that is *both* permissive and
invalid used to report `permissive` (rotation exits 3, preserving the file) and
now reports `"invalid"` (rotation overwrites it at 0600, which also fixes the
mode). For a rotation command that is correct repair, and the file was already
broken for every client, so overwrite is accepted. Pinned by test.

Also fix `agentclient._token` to catch `ValueError` beside `OSError` so a non-UTF-8
file reports as "no token" instead of raising.

## Verification

1. `uvx ruff@0.15.21 check src tests` and `format --check`.
2. Full unit suite — must stay green at 777+.
3. **The three reproduced escapes become `ok=False` / `False`**, by re-running the
   loopback repro against the changed modules:
   - truncated body -> `ok=False`, `IncompleteRead` gone
   - garbage status line -> `ok=False`
   - 100 KiB header -> `ok=False`
   - `api.healthy` against garbage -> `False`
4. **Three bad tokens report `"invalid"`** (CRLF, bare LF, non-UTF-8) **and a
   fourth, euro-sign, for the U+00FF rule**; NUL stays `"ok"` by measurement.
   `_Token.load` returns False.
5. **`ensure_token` refuses to overwrite** an `"invalid"` token and says why.
6. A CRLF token reaches no `putheader`: `agentclient.command` returns a `Result`
   instead of raising.

## Tests to add

- Parametrised transport test: each of the three malformed responses against
  `api.chat` asserts `ok is False`, and against `api.healthy` asserts `False`.
- Parametrised token test: CRLF, bare LF, non-UTF-8 each assert `"invalid"`, and
  `_Token.load` is False.
- `ensure_token` refuses an invalid token with `TokenRefused`.
- `agentclient.command` with a CRLF bearer token returns a `Result` and never
  raises (the B2 send half). Without this, dropping `ValueError` from `command`'s
  tuple would still pass the suite.
- `agentclient._token()` returns `""` for a non-UTF-8 token file.
- `supervisor._healthy_once` and `_await_health` return `False` (not raise) against
  a loopback listener that answers a garbage status line. This is the arm reached
  from `start()` at supervisor.py:275 and no other test exercises it.
- Peer rotation of an `"invalid"` token **overwrites it** (`_TOKEN_PROGRAM`
  fall-through), with a comment at `sync.py:365` saying why a peer token may be
  replaced when a local one may not. This pins the repair path.
- A pin that `bearer_ok` with `expected=None` returns 503 UNAVAILABLE for an
  invalid token file (the close-fail direction).
- A pin that tab / NUL / U+00FF tokens **stay** `"ok"`, so a future edit cannot
  over-validate past the measured constraint.
- An `"invalid"` token (euro sign) reports `"invalid"` and `ensure_token` leaves
  its **bytes unchanged** on refusal (mirroring `test_launchd.py:199`).
- `idle_loop` survives one tick against a garbage `/health` listener — the
  uncaught path is `_repair_if_collapsed` (:328-332) and `_pair_usable` (:391),
  neither of which wraps `_healthy_once`, so a `BadStatusLine` kills the
  eviction/repair thread silently.
- A regression pin that `TRANSPORT_ERRORS` covers `IncompleteRead`,
  `BadStatusLine`, `LineTooLong`, `URLError`, `ValueError`, `OSError` — so a future
  edit cannot narrow it back. Membership alone is not enough: the three behaviour
  tests above prove the five sites *use* it.

## The api.py:81 shape defect is IN scope

`choices[0]` need not be an object. `{"choices": ["x"]}` makes `choice.get(...)`
raise `AttributeError` out of `chat`, which is the last crashing path in B1's repro
set. The consolidated doc calls it "separate" but assigns it to no epic, so leaving
it unclaimed repeats the orphaning that final-review caught on C14/C16. It is a
two-line `isinstance` guard in a file this plan already edits, with the test
harness already built. Taking it.

## Non-goals

- No change to `forward`'s body handling (B6's streaming arm needs its own seam;
  the drop of SSE partial bytes is a streaming-contract defect).
- No change to `handle_connection`'s blanket clause: it already converts a raised
  `forward` into a well-formed 503 that carries `str(exc)`, so the cause is not
  lost and a second wrapper would add a layer nothing observes.
- Replacing `sync._local_token`'s own UTF-8 refusal message with a *second* policy
  — the opposite, in fact: that block is deleted as unreachable.
- **B8** (`agentcli._status:176-191` accepting any 200-dict) is assigned to S1 by
  the seam map but its fix site is `agentcli.py`, outside this epic's file set, and
  the catch-tuple fix does not fix it. Deferred, owner named: the S5/S10/S7 epic
  that already owns `agentcli`.
- No token-format change: CR/LF and non-UTF-8 only, per the measured constraint.

## Gate check (satisfied)

The final review gates `supervisor.py` and `launchd.token_state` on GroupA/S13.
Verified on this branch: S13's A1 fix (`_probe_cluster`, supervisor.py:334) is at
HEAD via `b5aafb0`, so the adjacent `_healthy_once` / `_await_health` edits do not
double-edit a file under another fix.
