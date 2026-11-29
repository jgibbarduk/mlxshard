# Node agent — group E review (`164ac2d`, MLXS-18)

Three reviewers in parallel: security-reviewer, code-reviewer, architect-reviewer,
python-pro. Controller-verified after the last edit: **645 passed** (`pytest
tests/unit -q`, 112 s) and `ruff check src tests` clean.

## The owner decision this group implemented

The plan said one process bound the client port *and* owned the model, so a model
crash took the control plane with it. **That premise was false against the code.**
`supervisor.py` listens on 8420 and runs the model as a `subprocess.Popen` **child** on
`api_port + 1`; `evict()` kills only the child and the listener survives. The split was
already there.

So the owner chose: **keep the two-port shape, give the agent lifecycle verbs over it,
move the agent to 8422.** The group therefore added *a test for a property that already
held*, plus the verbs — not a rewrite.

## The bug that survived four review rounds

The model's private port is `api_port + 1` = **8421**. `AGENT_PORT` was **also 8421** —
chosen in group B to avoid 8420, without anyone checking the model's *upstream*. Install
both services and whichever starts second dies with `Address already in use`, which
`cli.py` reports as a 420 s "pair did not generate".

It survived because every review reasoned about **one constant at a time**. A derived
port is invisible to a per-constant grep. Fixed: agent on 8422, clients 8420, model
upstream 8421, bench 8423 — with a test that asserts the set.

## BLOCKING

**None.** Security filed zero findings across six attack classes.

## Security: what was attacked and failed

Every one of these was tried against the real code and **failed closed**:

| attack | result |
|---|---|
| path traversal `/foo/../control`, `/v1//control`, `/./control` | no normalisation anywhere, so they arrive verbatim, fail exact equality, and are **proxied** to the model (404) — never re-dispatched |
| percent-encoding `/%63ontrol`, `/control%2F` | no unquoting step exists; proxied |
| absolute-form request line `POST http://host/control HTTP/1.1` | path is the literal URL; fails equality; proxied |
| `/control//`, `//control`, `/CONTROL` | fail equality or `rstrip` semantics; proxied |
| proxied request reaching the verb | impossible: the control test runs **before** the proxy branch (`supervisor.py:405` vs `forward` at 415) |
| unusable token file | 503 **before** any read; missing / empty / permissive / unreadable all refuse; there is no loopback shortcut at all on `/control` |

Also verified: `/start` builds argv from the registry, never from network data;
`compare_digest` on bytes both sides; auth-before-parse, so a 401/503 cannot be turned
into a start/stop by a body trick; `Supervisor.start` is under a lock and idempotent.

**Blast radius, stated not hidden:** a token-holding LAN caller *may* stop the model.
That is the documented intent — the agent only lends its wider, token-authenticated
listener, and `/shutdown` alone retains the loopback gate.

## SHOULD-FIX, forwarded

| # | item |
|---|---|
| S2 | **`/control`'s stop path has no catch-all.** `start` is wrapped; `evict()` is bare, and `handle_connection` gives the control branch no try/except — so a raising kill kills the handler thread with **no response**, while the proxy branch below answers 503 for the same failure class. |
| S4 | **The relay budgets misdiagnose a live supervisor.** Start is given `STARTUP_TIMEOUT + 60` but the real worst case is ~660 s (listener wait 300 + detached timeout 60 + health 300); stop gets a flat 60 s against ~180 s. On overrun the agent prints *"the supervisor is not running"* while it is alive mid-operation. |
| S1 | The bearer parse, `compare_digest` and the **refusal sentence** now exist twice (`agent._authorized`, `control._authorised`). Shared `token_state` means this is not the group-D divergence, but it is the DRY class the mandate names. |
| S3 | Two honest-failure paths are untested: start-raises → 503, and the agent relaying a supervisor 503. Honest failure is this verb's stated reason to exist. |
| S5 | The port test asserts the literal triple **first**, so on the real 8421 regression the distinctness assertion never runs — shadowed, not reinforcing. |

## Verified sound — do not re-litigate

- **The survival test is honest.** It stubs only `Popen`; `Supervisor.start()` runs the
  real lock, `_resident_path`, `_supervised_argv`, `Shell`, `_await_health`, and the
  "lazily restarted" assertion (`starts == 2`) is incremented by that real `start()`
  behind the real `handle_connection` branch. The proxied request in step (d) doubles as
  liveness evidence — a zombie accept loop accepts but cannot answer.
- `control.answer` does **not** duplicate `_write_response`: it returns `(status, dict)`
  and the caller owns the single write.
- The extraction is a genuine seam, not line-shuffling: `supervisor.py` gained ~14 lines
  (one import plus a 5-line dispatch) while auth policy and verb dispatch moved to their
  own module with their own test file.
- Exactly one `http.server` instance and one outbound client in `src`.

## Structure

| file | lines | decision |
|---|---|---|
| `supervisor.py` | 536 → 550 | **extract**: the control verb went to `control.py`; the file kept its proxy-vs-control seam instead of growing a second concern |
| `control.py` | new, ~95 | one verb: match, auth, dispatch |
| `agent.py` | two endpoint rows + one relay | handler/lifecycle split untouched |
| `cli.py` | untouched | already the repo's worst file at 4.44/10 |

## What the final review must cover

Per-group reviews each saw one diff. The Phase 3 pass has to cover what no single group
could: the feature's **whole** surface (all five groups in one diff), the cross-group
decisions that were each locally correct (`AGENT_PORT` choice, the token predicate, the
repo root), and the docs — the plan has been corrected three times mid-flight and needs
one read for consistency rather than five patch notes.

## Resolution (commit `a00a4ee`)

Controller-verified after the last edit: **657 passed** (`pytest tests/unit -q`, 150 s),
`ruff check src tests` clean, and `mlxshard agent start` against no supervisor exits **1**
on stderr with an empty stdout (no success claimed).

### The real bug this review found

`POST /start` started the model and then the idle timer — which `/start` never touched —
evicted it one tick later. Reproduced with `idle_seconds=1`: start answered
`running: true`, and 3 s later the model was gone. A supervisor up longer than the idle
period answered *success* and then killed what it started.

**Why the suite was green:** the control fixture hardcoded `idle_seconds=0`, which
disables eviction entirely — the fixture neutralised the mechanism under test. That is
the **second** false-green of this feature.

Fixed: `_start` calls `supervisor.idle.touch()`; the fixture runs `idle_seconds=1`; the
regression test forces a stale clock, asserts `should_evict()` before, POSTs start,
asserts `not should_evict()`, and drives one tick with real `evict` replaced by
`pytest.fail` — deterministic, no sleeps.

### Everything else that landed

| item | outcome |
|---|---|
| S1 bearer duplication | one `launchd.bearer_ok(headers, path, expected)`; **exactly one `compare_digest` in `src/`** (verified by grep) |
| S2 control catch-all | both `start()` and `evict()` wrapped, plus the branch guarded; 503 with the text |
| S4 dishonest budgets | `START_BUDGET = 2*STARTUP_TIMEOUT + 60`, `STOP_BUDGET ≈ 181 s`, derived where the waits are; `Result.refused` set only on `ConnectionRefusedError`; timeout → **504 "may still be running — check `mlxshard ps`"**; refused → 503 naming the real remedy (`autostart install`, not "launchd owns it") |
| GET /control proxied | matched on path alone; non-POST → **405**, never forwarded to the model |
| `ACTIONS` decorative | replaced by `HANDLERS: dict[str, Callable]`; the 400 message is built from its keys |
| port test shadowed | asserts pairwise distinctness of clients/upstream/agent/ring/**bench 8423** first, then the derivations |
| CLI gap | `agent start` / `agent stop` added — the same `ACTIONS` tuple builds the Typer literal, so `cli.py` needed no edit |
| N3 frozen port | resolved at call time |
| docstring drift | agent's "two verbs" → four; control's "never proxied" now states the 405 behaviour |

### Structure

`supervisor.py` 536 → 550 with the verb in `control.py` (its own module and test file).
`cli.py` still untouched. One `http.server`, one outbound client, one token predicate.

### Routed, not fixed

`mlxshard stop` (direct rank kill) and `mlxshard agent stop` (the supervised path) are two
true answers to "stop the model" with different safety properties. Reconciling them is a
behaviour change with its own review; `agent stop`'s help now says which is supervised.

### Verdict

Groups A–E are complete and closed. A single Mac works end to end. The pair's read path
is blocked only by MLXS-20 (token sync), which is owned and ticketed. The next step is
the Phase 3 final review on the full diff — the one pass no single group could make.
