# S13 plan review: `docs/plans/2026-12-05-s13-supervisor-plan.md` — 2026-12-05

Reviewer: S13Arch (architect-reviewer). Read-only; the plan was not edited.
Checked at HEAD `29b9a85` by reading `src/mlxshard/supervisor.py` in full,
plus `pair.py`, `shell.py`, `api.py`, `control.py`, `config.py`, `launchd.py`
and the two test files the plan cites. Owner decisions 1–4 are respected, not
re-argued; this review only checks facts and design shape.

## Verdict: correct-then-proceed

Every load-bearing file:line claim in the plan checks out. The A1 seam is right,
the A5 primitive is the right one, and the four-defect group is workable. Three
corrections are required before implementation (C1–C3 below, one per defect
A1/A2b/A5); one of them (C2) is a design change to the A6 lock, and one (C3)
changes a claim about what reaches which process on SIGTERM. The test plan is
runnable in CI as a whole only after the seams marked in §6 are made explicit.

---

## 1. Verified claims (all checked against source)

| Plan claim | Verified at | OK |
|---|---|---|
| `_repair_if_collapsed` calls `is_wedged(self.cluster)` | `supervisor.py:292-294` | ✓ |
| `pair.is_wedged` posts to `cluster.api_base` (8420) | `pair.py:1221-1252` → `api.chat:48`/`_post:37`/`api.healthy:98` → `config.py:485-486` (`api_base` = `http://127.0.0.1:{api_port}`) | ✓ |
| `handle_connection` wraps every forwarded request in `idle.begin()/end()` | `supervisor.py:523` begin, `:538` end (finally) | ✓ |
| Tick 5 s | `idle_loop(interval=5.0)` at `supervisor.py:240`; `serve_forever:634` starts the thread | ✓ |
| Idle default 300 s | `supervisor.py:117` | ✓ |
| `_healthy_once`/`_await_health` already dial the upstream base | `supervisor.py:424-446`; call site passes `self.upstream` (`:292`, `:198`) | ✓ |
| A5: `kill_leaks` finds pids then runs blanket `pkill -9 -f` + `peer_kill()` | `pair.py:1528-1536` | ✓ |
| A2b: no `signal.signal` in supervisor.py; only agent.py has one | no `import signal` in supervisor.py; `agent.py:613-614` | ✓ |
| `Shell.spawn` uses `start_new_session=True` | `shell.py:265` | ✓ |
| A6: reads `in_flight` under `idle.lock`, releases, probes ≤10 s, then `_kill()` | `supervisor.py:286-298`; `REPAIR_PROBE_TIMEOUT = 10.0` at `:71` | ✓ |
| `should_evict` returns False for `seconds <= 0` | `supervisor.py:101-106` | ✓ |
| `/control` `start` counts as activity via `idle.touch()` | `control.py:_start` | ✓ |

One wording inaccuracy (not a defect, folded into C1): the plan's A1 fix says to
probe `self.upstream` "for both the health read and the one-token completion."
The health read at `supervisor.py:292` **already** dials `self.upstream`
(`_healthy_once(self.upstream)`); only the completion probe
(`is_wedged` → `api.chat` at 8420) is on the wrong base. The change is one
argument, not two mechanisms.

---

## 2. A1 — is `self.upstream` the right seam, and is a third HTTP convention created?

**The seam is right.** The supervisor is the only process that may reach
`127.0.0.1:{self.upstream}` — `_supervised_argv` pins the upstream to loopback
precisely so the proxy is the only thing that should reach the raw server, and
the supervisor is the requester here. Probing 8421 cannot enter
`handle_connection`, therefore cannot call `idle.begin()/end()`, therefore
cannot re-arm the clock. The constraint "the fix must not change client-facing
behaviour of a healthy pair" is met: the proxy path is untouched.

**No third convention — provided the implementation is parameterisation, not a
sibling function.** The plan offers "a new `pair.is_wedged_at(base, ...)` or a
`base` parameter on the existing function." The second is right and cheaper than
either the plan's first option or any new helper:

- `supervisor.py:292` becomes
  `is_wedged(replace(self.cluster, api_port=self.upstream),
  probe_timeout=REPAIR_PROBE_TIMEOUT, expect_idle=True)`.
- `Cluster` is a frozen dataclass whose `api_base` is a derived property
  (`config.py:449,485-486`), so `replace` needs **no change to `api.py`, no
  change to `is_wedged`'s signature, and no second chat-probe implementation**.
- Other `is_wedged` callers (`cli._check_can_generate`, the repair tests) keep
  the default and are untouched.
- A side effect is *good*: with the base re-pointed, `is_wedged`'s internal
  `api.healthy` re-check also dials the upstream, so the redundant front-door
-healthy check disappears from the code path (it currently always answers True
  because 8420 is the supervisor's own listener).

**Correction C1 (concrete replacement) for the plan's Fix paragraph:**

> **Fix:** probe the upstream directly. The health read at
> `_repair_if_collapsed` already dials `self.upstream` via `_healthy_once`;
> re-point only the completion probe by passing the existing `is_wedged` a
> re-based cluster: `is_wedged(dataclasses.replace(self.cluster,
> api_port=self.upstream), probe_timeout=REPAIR_PROBE_TIMEOUT,
> expect_idle=True)`. Do **not** add `pair.is_wedged_at` and do **not** add a
> raw-urllib chat replica in the supervisor; there is exactly one completion
> probe in the codebase and it stays in `pair.is_wedged`.

Note for the implementer: `dataclasses.replace` re-derives `api_base`, since it
is a property; no field named `api_base` exists to go stale.

## 3. A6 — the lock design (correction C2)

The plan proposes "a repair lock that `idle.begin()` also takes, across
sample-probe-decide, plus a re-read of `in_flight` immediately before
`_kill()`." As written this has two problems: a serialisation cost the plan does
not acknowledge, and an undefined lock order that is a deadlock if implemented
in the natural way.

**What the shared lock costs.** `Idle.begin/end/touch/should_evict` each take
`idle.lock` for nanoseconds. If `idle.begin()` must also take a repair lock that
the idle-loop thread holds across a 10 s probe, then *every client request that
arrives during any probe stalls up to 10 s before it is even counted* — and the
probe it waits for is queued at a server the request itself is about to reach.
That is a 10 s latency regression on the exact path A6 exists to protect, bought
for no additional correctness (see below).

**The deadlock if the order is chosen wrong.** The repair path, after sampling,
holds the repair lock and still needs `idle.lock` for the re-read. If
`begin()`/`end()`/`touch()` acquire `idle.lock` first and the repair lock second
(the natural way to edit them), thread T1 (repair) holds repair-wants-idle while
thread T2 (a request) holds idle-wants-repair: classic deadlock. The order,
if a second lock is kept at all, **must** be repair-lock outer, idle-lock inner,
for every acquirer without exception.

**The design that needs no new lock.** A1 and A6 land in the same function, and
A6's stated goal is only "no request is killed." That is achieved with the lock
the code already has:

1. Sample `in_flight` under `idle.lock` exactly as today; release; probe
   (`REPAIR_PROBE_TIMEOUT`, never longer).
2. Re-acquire `idle.lock` and **hold it across the re-read and the entire
   `_kill()` call**: `with self.idle.lock: if self.idle.in_flight: return;
   self._kill()`.

A request beginning during the probe increments `in_flight` under the same lock,
so the re-read sees it and the pair is spared. A request that begins after the
re-read blocks on `idle.begin()` until `_kill()` returns; the pair is then down,
`running()` is False inside `handle_connection`, and
`handle_connection`'s own contract starts the model and replays the body —
so the request survives, which is the outcome the plan wants. Deadlock-free by
inspection: the only new nesting is `idle.lock` → `Supervisor._lock` (inside
`_kill`), and no path in the repo takes `Supervisor._lock` and then `idle.lock`
(`start()` holds `_lock` across `_await_health` and never touches idle;
`control._start` calls `idle.touch()` only after `start()` returns).

**Correction C2 (concrete replacement) for the plan's A6 Fix paragraph:**

> **Fix:** do not add a second lock. After the probe returns, re-acquire
> `idle.lock` and hold it across the `in_flight` re-read **and the whole
> `_kill()`**, so no `begin()`/`end()` can interpose between the last sample
> and the kill. Never hold `idle.lock` across the network probe itself: a
> request that arrives mid-probe would stall up to `REPAIR_PROBE_TIMEOUT`
> before being counted. A request that `begin()`s after the re-read is blocked
> until the kill finishes and then replays through `start()` — no lost turn.
> If a dedicated repair lock is nevertheless preferred, its order is
> repair-lock outer, idle-lock inner, for `begin()`, `end()`, `touch()` and the
> repair path alike; any other order deadlocks.

Add to the test table: a pin asserting an unserved request that began *after*
the re-read is not killed (it is replayed), and a pin that no test path holds
`idle.lock` while dialing the upstream (guards the rule above).

## 4. A5 — start-time compare-and-kill (correction C3a)

**`_local_server_pids` does not yet capture what is needed.** It returns
`(pid, etime_seconds)` (`pair.py:1410-1442`): a *relative age* used only for
`Leak.age` reporting. The plan's compare-and-kill needs an *absolute identity
token*, and nobody stores one. The leak dataclass and the local-pids helper both
need a start-time field.

**`ps -o lstart=` is the right macOS primitive.** It is a BSD ps keyword
(`lstart`, absolute calendar time, 1 s resolution), it exists wherever this
package runs, and comparing the raw string from the same command at discovery
and at signal time is exact to the second — far finer than the
seconds-to-minutes gap between `find_leaks` and `kill_leaks`. (`etime=` must be
kept alongside it: `Leak.age` is a reporting field with existing tests in
`tests/unit/test_learned_behaviour.py:302-355`.)

Two further points the plan should state, both consistent with what it already
says:

- **Signal the process group, not just the pid.** `SERVER_PATTERN` matches
  `mlxshard.server_shim`, i.e. a shim that may itself hold the real server as a
  child; killing the shim pid can orphan the child that actually holds the
  weights and the ring socket. `os.killpg(os.getpgid(pid), ...)` — the same
  primitive A2b introduces — reaches the shim's children. It is the same
  compare-first-then-signal recipe, so it costs the plan nothing and removes a
  half-kill failure mode.
- **The re-verification covers the same gap the pidfd article names:** not
  atomic with `kill()`, but it reduces an accidental hit on a reused pid to a
  same-second, same-lstart collision. That is the accepted bar (Pitchfork #877
  was fixed no more strongly), so no pidfd work is implied here.

**Correction C3 (concrete replacement) for the plan's A5 Fix paragraph:**

> **Fix:** kill exactly the leaked pids, local only, per the owner decision; a
> peer leak (`Leak(pid=0, where="peer")` or `where="port ..."` — both have
> `pid == 0`, so the rule is "skip anything with `pid <= 0`") is reported in the
> return value and logged, never auto-killed. Capture an absolute identity token
> per pid at identification: extend `_local_server_pids` to also run
> `ps -o lstart= -p <pid>` (it already runs `ps -o etime=`; keep etime for
> `Leak.age`), carry it on `Leak`, and immediately before signalling re-read
> `ps -o lstart=` and compare; on mismatch, skip and report. Signal the process
> group (`os.killpg(os.getpgid(pid), ...)`, SIGTERM then SIGKILL after a short
> bound) rather than bare `os.kill(pid, ...)`, because a `server_shim` leak may
> hold the real server as a child; `getpgid` failing with `ProcessLookupError`
> counts as "already gone." Replace `shell.local(["pkill", "-9", "-f",
> SERVER_PATTERN])` and the unconditional `shell.peer_kill()` with that loop.

(`where="port N"` leaks have no pid and cannot be signalled; they are reported
only today and the plan must keep them report-only — the `pid <= 0` rule does.)

## 5. A2b — `killpg` on a `start_new_session=True` child, and what happens to the peer (correction C3b)

The `os.killpg(os.getpgid(child_pid), ...)` mechanism is right for the **local
model tree**, but the plan's justification sentence is factually wrong and the
plan is missing one real bound. Both belong in the correction.

**Does the killpg reach the ssh holder for rank 1? No.** The rank 1 holder is
the local `ssh` child spawned by `Shell.remote_detached`
(`shell.py:310-315`), which is a **direct child of the supervisor process, with
no `start_new_session`** — it sits in the *supervisor's* process group, not the
model's. Signalling the model's group therefore cannot touch it, whatever
terminates the model. The plan's claim that `Popen.terminate()` "misses the ssh
holder for rank 1" is true of `terminate()` but for a different reason than
group escape: `terminate()` reaches only one pid, and the ssh holder is simply a
different pid owned by the supervisor, not a member of the model's group.

**What does reach it?** Today, in shard mode, `Supervisor._kill` →
`pair.stop` (`pair.py:148-153`) → local `pkill -9 -f SERVER_PATTERN`, which
matches the ssh client itself — `_local_server_pids`' docstring
(`pair.py:1413-1417`) measures exactly that: the matcher catches
"the peer launcher's `ssh ... export PATH=... mlx_lm.server`" — plus
`peer_kill` (`pair.py:230-244`), which verifies the remote rank 1 actually died
and falls back to a remote `pkill -9`. So for a **sharded** pair the peer and
the local ssh holder are already handled by the stop the SIGTERM handler
inherited, provided the handler runs `stop()`/`_kill()` rather than merely
signalling the child. For a **single-mode** supervisor there is no rank 1 and no
ssh holder; `killpg` on the model group is necessary *and sufficient* there
(it covers the `packed`/`server_shim` descendants of the direct child).
So the corrected mechanism is: handler → `stop()` → `_kill()`; inside `_kill`,
replace `process.terminate()/kill()` with the group form; leave `stop_pair` for
everything with a peer; do not attempt to `killpg` ssh — it is in the
supervisor's own group, and killing that group would be suicide.

**What happens to the peer?** Untouched by the killpg (its rank 1 is a process
on another machine). It is torn down by `_kill`'s existing
shard-mode `stop_pair`: local pkill (which also takes down the local ssh
session by argv match), then `peer_kill` with its verified
10 × 0.5 s poll and `pkill -9` fallback (`pair.py:230-244`). No change needed —
but the handler must be *in* the path that calls it, which is why
stop-signals-the-group alone would be incomplete.

**The missing bound — launchd's `ExitTimeOut` defaults to 20 s.**
`pair.stop`'s worst case is `STOP_BUDGET = 181 s` (`supervisor.py:61`: 120 s
local pkill budget + 30 s `peer_kill` + 1 s sleep + 20 + 10 s wait ladder) and
`peer_kill` alone can hold ~30 s. Under launchd, a handler still running at
+20 s is SIGKILLed mid-teardown and the plan's goal (no orphans) is lost in
exactly the sharded case that needs the most teardown. Two acceptable answers:
(a) the plist gains `ExitTimeOut` above the stop path's real bound (the plan
already lists `launchd.py (plist only if needed)` — it is needed), or (b) the
handler's stop uses tightened waits that fit inside 20 s (fast pkill, one short
`peer_kill`, no 10 s ladder), with the full-budget ladder left for the normal
CLI path. The plan must pick one; (a) is the smaller change. Note the
supervisor's plist is `KeepAlive: false` (`launchd.py:235-244`), so a clean
exit 0 leaves it stopped — consistent with decision 4.

**Correction C3 (concrete replacement) for the plan's A2b Fix paragraph:**

> **Fix:** install a SIGTERM handler that sets `_stopping`; `serve_forever`
> already polls `_stopping` once a second and its `finally` runs `stop()` —
> one definition of teardown, no re-entrant `stop()` from inside the handler.
> In `_kill`, signal the model's own process group
> (`os.killpg(os.getpgid(child), SIGTERM)`, then SIGKILL after a bound, both
> guarded for `ProcessLookupError`) instead of `Popen.terminate()`: the group
> form covers the shim/packed descendants a signal to the bare pid misses. The
> rank 1 ssh holder
> is *not* in that group — it is a direct child of the supervisor in the
> supervisor's own group — and is instead removed by the shard-mode `stop_pair`
> path (`pair.stop`'s local pkill matches the ssh argv; `peer_kill` verifies the
> remote rank died). Under launchd the whole stop must finish inside
> `ExitTimeOut` (default 20 s): add `ExitTimeOut` to the supervisor plist
> covering the stop path's bound, or use tightened waits in the signal-driven
> stop.

(Also worth one sentence in the plan, not a correction: `signal.signal`
handlers run in the main thread; the main thread is parked in
`listener.accept()` with a 1 s timeout, so the flag is seen within
one tick and no accept-loop surgery is needed.)

## 6. Test plan — CI-runnable?

| defect | proposed check | CI? | condition |
|---|---|---|---|
| A1 unit (probe target string, clock not advanced) | monkeypatched probe, assert URL + `last_activity` unchanged | ✓ | direct |
| A1 integration (tick with fake upstream, evict after window) | fake upstream HTTP thread + `idle_loop` tick | ✓ **only if** `pair.stop`/`Shell` are monkeypatched — the eviction path runs `pkill -9 -f SERVER_PATTERN` locally, which must never fire in CI | flag respected |
| A2b integration (SIGTERM → child gone, exit 0) | real supervisor subprocess + synthetic child standing in for the model | ✓ **only if** the child is a synthetic sleeper `spawn`ed through the same seam and `Supervisor._process` is pointed at it; the plan's wording "a live supervisor" must not mean a real model or a populated registry | flag |
| A2b regression (orphan count zero) | same harness, count survivors in the child's group | ✓ | same condition; the launchd `ExitTimeOut` interplay is **not** CI-testable — keep it as the manual live check |
| A5 unit (signal exactly the found pids) | mock `os.kill`/`ps` | ✓ | direct |
| A5 integration (two fake pids signalled, nothing else) | needs *real* pids to signal | ✓ **only if** the two targets are throwaway sleeper processes spawned for the test; "returning two pids" from a stub `find_leaks` with no processes behind them cannot be asserted with real signals, so the mock route is the honest one | flag |
| A6 integration (request begins during probe, no kill) | fake upstream whose completion blocks > probe timeout, `handle_connection` thread, `_kill`/`stop` monkeypatched | ✓ | flag respected |
| A6 regression (busy pair never repaired) | existing shape (`test_core.py:1443-1456`), survives C2 | ✓ | direct |
| live check (`--idle 20`, one request, gone at 30 s) | real model, real pair | ✗ not CI | correct to leave it as the manual gate; label it as such, which the plan already implies |

No integration check requires a second Mac — every sharded-path test in the
plan is already pinned at unit level with `pair.is_wedged` monkeypatched
(`tests/unit/test_core.py:1362-1480`), so shard behaviours stay out of CI.

Also name the existing pins the fixes must keep passing (the plan does not):
`TestSupervisorRepairsACollapsedPair` monkeypatches `pair.is_wedged` and asserts
on its kwargs (`expect_idle is True`, `test_core.py:1423-1440`) — C1 keeps the
call going through `pair.is_wedged`, so those pins hold; any `is_wedged_at`
sibling function would strand them. C2 turns "release then `_kill`" into
"re-acquire and `_kill`" — `test_an_in_flight_request_is_not_a_collapse`
(`test_core.py:1468-1480`) still passes, and a new pin for a request that begins
*near* the kill (replay, not destruction) should be added as in §3.

## 7. Budgets

- No proposed fix adds a boolean behaviour flag: A1's parameter is a Cluster,
  A5's peer rule is a value comparison (`pid <= 0`), not a mode switch; A2b has
  no flag. (The pre-existing `expect_idle: bool` on `is_wedged` is grandfathered
  and untouched.)
- `_repair_if_collapsed` is 40 lines (`supervisor.py:262-301`) with the probe
  and decide inside; the plan's own instruction — extract the probe-and-decide
  step as a pure seam — is what keeps both this function and the extraction
  under 50, and it is the right seam: the unit tests then target the extracted
  function without a live `start()` behind it.
- Nesting: the C2 shape is `with idle.lock:` around two statements; the C3
  kill loop is a flat for-loop over leaks; all ≤3.

## 8. One group or split?

Decision 2 (all four in one group) stands; the review supports it with one
sequencing constraint, because the coupling is real but narrow:

- **A1 and A6 are one change** — same function (`_repair_if_collapsed`), same
  tests, and C2's act-under-lock shape is meaningless without A1's re-pointed
  probe. Ship them as one commit, tests together.
- **A2b and A5 are independent of A1/A6** (different files, no shared test) but
  mildly coupled to each other: C3a (A5's group-kill) and C3b (A2b's `killpg`)
  introduce the same primitive. Keep them in the group, as separate commits.

Splitting the group into two PRs would cost two review round-trips to save
nothing: the shared file (`supervisor.py`) and the shared primitive make the
combined diff barely larger than the sum.

## Corrections summary

1. **C1 (A1).** Re-point only the completion probe by passing
   `dataclasses.replace(self.cluster, api_port=self.upstream)` to the existing
   `is_wedged`; no `is_wedged_at`, no second implementation, no signature
   change. The health read already probes upstream.
2. **C2 (A6).** Drop the shared repair lock. Re-acquire `idle.lock` after the
   probe and hold it across the `in_flight` re-read **and** `_kill()`. Never
   hold `idle.lock` across the network probe. If a second lock is kept despite
   this, its order is repair-outer/idle-inner for every acquirer.
3. **C3 (A5+A2b, three parts).**
   - A5: extend `_local_server_pids`/`Leak` with an absolute `lstart` identity
     token (`etime` stays for `age`); compare at signal time; signal the process
     group with `ProcessLookupError` tolerated; skip `pid <= 0` (peer and
     ring-port leaks are report-only).
   - A2b mechanism: the ssh rank 1 holder is a direct child in the *supervisor's*
     group and is not reached by the model's `killpg`; it is removed by the
     shard-mode `stop_pair` path, which must run inside the SIGTERM-driven stop.
     Handler sets `_stopping`; `serve_forever`'s `finally` performs the stop.
   - A2b bound: honour launchd `ExitTimeOut` (20 s) — either add it to the
     supervisor plist with a value above the stop path's real bound, or use
     tightened waits in the signal-driven stop.
4. **C4 (tests).** State the seams every CI test must inject (`pair.stop`,
   `Shell`, mock `os.kill` or throwaway sleeper children); label the
   `--idle 20` live check as not-CI; add the two new pins (post-re-read begin is
   replayed; a probe must not advance `last_activity` is already planned).
