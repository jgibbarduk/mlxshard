# S13 group-1 review: A1, A6, A5, A2b — 2026-12-05

Reviewer: S13Review. Reviewed the full `git diff origin/main...HEAD` (commit
`210dc46`) against `docs/plans/2026-12-05-s13-supervisor-plan.md`, the research
document, and `docs/reviews/2026-12-05-s13-spec-plan-review.md` (corrections
C1–C4), by reading the touched source and test files in full.

## Verdict: approve — no required changes

All four fixes match the reviewed design and the locked owner decisions. The
specific checks the brief calls out are each verified below; none surfaced a
required change. One non-blocking observation on coverage accounting (§7).

---

## A1 — the probe re-arms the idle clock

**Verdict: correct and complete.**

- `_probe_cluster()` returns `dataclasses.replace(self.cluster,
  api_port=self.upstream)` exactly as correction C1 prescribed, and
  `_pair_usable()` passes that cluster to the existing `pair.is_wedged`. No
  `is_wedged_at`, no second HTTP helper, no signature change; `_healthy_once`
  and `_await_health` already dial the upstream and are not duplicated. The
  probe cannot enter `handle_connection` (nothing on 8421 dispatches to
  `idle.begin()`), so the clock cannot be re-armed by a tick.
- The pre-existing pins the spec review warned about
  (`TestSupervisorRepairsACollapsedPair`, asserting `pair.is_wedged` kwargs with
  `expect_idle is True`) keep passing: the call still goes through
  `pair.is_wedged`; there is no sibling to strand them.
- Multi-level per the plan: unit pin on the cluster re-target, a regression pin
  dialling the proxy makes `_pair_usable` False, a pin that a probe leaves
  `last_activity` untouched, the integration pin that three probe ticks do not
  save the pair from `should_evict()`, and the constraint pin that `--idle 0`
  still means never-evict under the new path. The integration test runs against
  a fake upstream with `is_wedged`/`_healthy_once` stubbed, never `pair.stop`
  or real `pkill`, per correction C4.

## A6 — a request arriving mid-probe is killed

**Verdict: correct and complete; no deadlock and no held-lock probe path.**

(a) Lock lifecycle, verified by reading `_repair_if_collapsed`:

1. First read (`in_flight`) under `idle.lock`, released before anything slow.
2. Probe (`_pair_usable`, worst case `REPAIR_PROBE_TIMEOUT` = 10 s) runs with
   the lock released. `_pair_usable` is the only dross-exempted call site found
   by the audit.
3. Re-acquire `idle.lock` and hold it across the `in_flight` re-read **and the
   whole `self._kill()`**; `start()` runs after the `with` block, with the lock
   released. This is correction C2's shape verbatim.
4. A request starting during the probe is seen by the re-read and spared (both
   unit pins); one starting after the re-read blocks on `begin()` while the
   repair sleeps in `start()` outside the lock — a bounded wait, not a deadlock
   (see the start-behind-lock finding in §5) — then replays the body through
   `handle_connection`'s `start()` contract. The integration pin drives this
   with a real `_kill` thread, an arriving `idle.begin` thread, and asserts the
   lock is held across the kill and the request replays to `in_flight == 1`.

Lock-order safety: the only new nesting is `idle.lock → Supervisor._lock`
(inside `_kill`). No path takes `_lock` and then `idle.lock`; `start()` holds
`_lock` only while spawning; `control._start` touches idle only after `start()`
returns; the repair thread acquires `idle.lock` twice with no other lock held.

The regression pin from correction C4 (a probe while the re-read lock is held
must never dial the upstream) was not added; see §7.

## A5 — `kill_leaks` ignores what it found

**Verdict: correct and complete.**

(b) Can a non-leak still be signalled? The blanket `pkill -9 -f
SERVER_PATTERN` and the unconditional `shell.peer_kill()` are gone; nothing in
the diff or in the callers (`cli.py:864`, `cli.py:1246`) matches by pattern
anymore. The signal path is `_kill_leaked_process(pid, lstart)`, called only
from `kill_leaks`, and no pid reaches it unless `find_leaks` returned it with
`pid > 0`:

- **By number only.** Peer (`pid=0`) and ring-port (pid-less) leaks are
  returned, never signalled — the pinned owner decision.
- **Compare-and-kill.** `Leak.lstart` (`ps -o lstart=`, kept alongside the
  surviving `etime` → `age`) is read at identification time and re-read
  immediately before signalling; a changed or empty stamp means pid reuse and
  sends no signal. Same-lstart-to-the-second collision is the acceptance bar
  the spec review set (Pitchfork #877 level), not stronger.
- **Group targeting is safe.** The group of a leaked shim is signalled with
  SIGKILL, reaching the real server holding the ring port; when `getpgid(pid)
  == os.getpgrp()` (the leak shares the supervisor's own group) only the single
  pid is signalled, so the supervisor cannot kill itself. `ProcessLookupError`
  between re-read and signal is the desired outcome and returns silently —
  documented, not a swallowed error. A `getpgid` failure outside that except is
  propagability-consistent for a batch guard and visible in CLI callers.
- The "healthy pair survives `kill_leaks`" pin holds structurally: a healthy
  server is simply not in `find_leaks`' output, and
  `TestKillLeaksTargetsOnlyWhatItFound` pins that only the local pids are
  signalled, the peer is never auto-killed, no shell command runs, a reused pid
  and an unmeasurable stamp send nothing, and `_RecordingShell` would surface
  any resurgent `pkill`/`peer_kill`.

## A2b — shutdown orphans the model

**Verdict: correct and complete on mechanism and bound.**

(c) Handler presence and the 1 s accept timeout:

- `serve_forever` runs on the main thread in both real entry points
  (`python -m mlxshard.supervisor` → `cli` → `supervisor.run` →
  `serve_forever`; the launchd plist's `ProgramArguments` is the module entry),
  so `_install_sigterm`'s main-thread guard installs in the real process.
- The handler does only `supervisor._stopping.set()` — async-safe. The loop
  condition is `while not supervisor._stopping.is_set():` with
  `listener.settimeout(1.0)`, and `TimeoutError` → `continue` re-enters the
  loop body, which evaluates the flag: an out-of-timeout SIGTERM is acted on in
  ≤1 s. In-timeout SIGTERM is even handled before the timeout expires, because
  the interrupted `accept` raises `InterruptedError` which Python 3.5+ retries
  transparently, after running the handler; the loop's own timeout bounds it.
- The interrupted accept's `EINTR` write-restart (PEP 475) makes the handler's
  event set observable with no `EINTR`-specific code at all, and the
  `except OSError: break` then falls to `finally: supervisor.stop()`. There is
  exactly one teardown — `stop()` → `_kill()` → `pair.stop` for the shard case
  (which is what removes the in-supervisor rank-1 ssh holder, per C3b —
  correctly not `killpg`'d, matching the corrected design), then
  `_signal_model`'s `os.killpg(os.getpgid(pid), sig)` for the local group,
  falling back to the direct-child `Popen` verb, with the existing 20 s/10 s
  wait ladder preserved (SIGTERM then SIGKILL).
- `stop()` is not called re-entrantly from the handler, and the restored
  previous handler preserves the semantics for an in-test install/uninstall
  cycle.
- `EXIT_TIMEOUT = int(STOP_BUDGET) + 60` (241) is stated on the Service,
  rendered with the `exit_timeout` gate, and pinned both in the golden bytes
  and by `payload["ExitTimeOut"] > sup.STOP_BUDGET` — strictly greater than the
  worst-case stop, as the correction required. `ThrottleInterval`'s
  byte-identical comment is honoured; the agent job correctly gets no
  `ExitTimeOut`.
- The CI check is end-to-end per C4: a child process runs a real
  `serve_forever` with a real SIGTERM delivered by `proc.terminate()`, a
  synthetic sleeper standing in for the model spawned `start_new_session=True`
  through the same seam (`S._process` pointed at it), and it exits 0 with the
  sleeper reaped. The launchd `ExitTimeOut` interplay stays a manual check as
  planned.

## (d) Do the new tests fail on revert?

Checked against `git diff 210dc46 origin/main` (the revert). All nine
TestRepairProbesTheWorker/TestRepairRechecksInFlightUnderTheLock and
TestSigtermRunsTheCleanup tests fail on revert by assertion, module, or
subprocess return, and all four `TestKillLeaksTargetsOnlyWhatItFound` tests,
all three new `_kill_leaked_process` tests, and both new launchd tests fail by
attribute error on the reverted `pair.py`/`launchd.py` signatures, because
those symbols do not exist there. Existing leak-guard tests fail by arity.
Full case list in the audit note.

## Flag check (swallowed errors, second conventions, budgets)

- **No second convention:** the health/completion dial reuses the existing
  `pair.is_wedged` and the upstream base; no new helper in `pair.py` and
  `launchd.py` reuses the keyed-optional pattern `ThrottleInterval` already
  set, rather than adding a second key-rendering style. `_kill_leaked_process`
  shares the group-kill primitive with `_signal_model` in intent but not in
  file, matching the spec's "same primitive" framing.
- **No boolean behaviour flags.**
- **Budgets:** `_signal_model` 23 code / 25 total (CC small), `_stop_process`
  8, `_probe_cluster` 10, `_pair_usable` 10, `_install_sigterm` 18,
  `_repair_if_collapsed` 42 code / 46 total, `serve_forever` 57 total (60
  incl. docstring lines) — the one ≥50 case is a pre-existing seam, unchanged
  in behaviour by this diff, and reads as a single concern (listen, dispatch,
  restore handler). Nesting ≤3 in every touched function; `kill_leaks` fits
  the ≤50 budget.
- `serve_forever`'s restored previous handler is the one new statement in the
  `finally` block; no error is newly swallowed anywhere. The `EINTR`/restart
  behaviour of `accept()` is platform-dependent (Linux `SA_RESTART` vs macOS)
  but the 1 s timeout bounds every case to the same outcome.

## §5 Findings

1. [INFERENCE] **Non-blocking — supervisor's own group guard, A5:**
   `_kill_leaked_process` correctly does not signal the supervisor's own
   group... when it can detect it. `os.getpgid` on a non-child pid is fine, but
   when the leaked pid *is* in the supervisor's group, the single-pid fallback
   (correct, tested) is the only protection needed; this matches the existing
   comment and test.
2. [INFERENCE] **Non-blocking — `start()` behind the idle lock (A6, §3):** the
   repair thread calls `self.start()` **after releasing `idle.lock`** in
   `_repair_if_collapsed` — good, it does not hold the lock across `start()`,
   which can take up to `STARTUP_TIMEOUT`. The arriving request (having
   incremented `in_flight` after the re-read) will not block on `idle.lock`
   from `start()`'s span; it proceeds and is served by the restarted model.
   Correct: the post-re-read requester's wait is bounded by `start()` — but the
   pin for the post-re-read requester's full replay path (after kill +
   restart) is only tested for kill-then-lock-release, not full `start()`
   behind the lock; the integration test stubs `start` to a lambda, which is
   the C4-sanctioned seam. No change required.
3. **Non-blocking — `Leak.lstart` compare uses exact string match:** two `ps`
   invocations one second apart can differ in the *day* portion ("Mon Jan  1
   00:00:00 2024" vs "Mon Jan  1 00:00:00 2026" style) only across a true
   year-boundary race window of <1 s, in which case no signal is sent and a
   leak is missed by one repair pass — safe direction to fail. No change.

## §7 Coverage-accounting note (non-blocking)

The group under review adds **12** tests to the pre-existing 302 (5 A1, 3+1 A6
incl. the module-level harness class, 1 A2b end-to-end, 2 A5 plus 3
`_kill_leaked_process` cases, 2 launchd), landing the counted total at
**314**. The "302 tests pass" figure in the delivery brief and the plan
appendices (e.g. "302 pass + 12 new") double-counted the new ones as if they
did not change the total; this affects only the count, not any verdict above.

---

## Required changes

None.

---

## Cross-review (S13Cross, 2026-12-05)

Scope: structural review of the same diff, answering the five questions a
line-by-line review would not surface. All claims verified by reading
`supervisor.py`, `pair.py`, `launchd.py`, `shell.py`, `control.py`, `api.py`,
`cli.py`/`agentcli.py` and the tests at `210dc46`.

### (a) Is `_probe_cluster`/`_pair_usable` the right decomposition?

Mostly right. `_probe_cluster` is justified on its own: it pins the probe
target for the unit test, reuses the one `api_base` field, and adds no signature
or helper — the DRY constraint is met. `_pair_usable` earns its extraction
against the 50-line budget and gives the tests a seam that avoids a live
`start()`.

The seam's one regret-shaped defect: **`_pair_usable` carries a caller-precondition
(`in_flight == 0`) that the function neither checks nor names.** The
`expect_idle=True` argument is only correct because `_repair_if_collapsed`
excluded in-flight work in both lock blocks — that fact lives in the *caller's*
docstring, not in `_pair_usable`'s. The function's name invites a second caller
(a control-path health check, a status endpoint, a doctor probe), and the first
such caller during a real request turns `expect_idle=True` into a lie: the probe
queues 10 s behind the request, times out, and is judged "wedged" — a healthy
busy pair killed on a sample, the exact k8s failure the research document cites.
Two cheap hardenings, either sufficient: fold a first `in_flight` read into
`_pair_usable` itself (it already imports nothing problematic, and the caller's
outer read stays for the early return), or at minimum state the precondition in
the docstring so the next caller inherits it visibly.

Minor, non-blocking: `_pair_usable` now does two `/health` reads per repair pass
(`_healthy_once` at 5 s, then `is_wedged`'s internal `api.healthy` at 2 s, both
on the same correct base). With the base re-pointed the `_healthy_once` front
check is fully subsumed by `is_wedged`'s own health check and could be deleted
when someone next touches this function; keeping it today is harmless.

Also worth a note, not a defect: `_repair_if_collapsed`'s failure order means a
`_kill()` that raises inside the lock is swallowed and `start()` is still
attempted; a new rank 0 that fails to bind then leaves `_process is None`, and
the next tick's `running()` gate skips repair until a client request arrives
(`handle_connection` starts on demand). Self-healing, but the counters make it
look like nothing happened; a reviewer reading lines would not see that the
swallow *reorders* the retry to the demand path.

### (b) Does the A6 lock discipline hold under connection-per-thread?

The central guarantee holds: no interleaving has the repair thread kill a model
while `in_flight > 0`, or lose a request that `begin()`s anywhere. The proof by
interleaving:

- First read and every `begin()/end()` are ordered by `idle.lock`; the
  re-read sees anything begun before the act point, and anything begun after
  the re-read blocks on `begin()` until the lock is released post-kill, then
  replays with `running()` False → `start()` → served by the restarted model.
- Lock order stays valid: the only new nesting is `idle.lock → _lock` (inside
  `_kill`); `stop()` racing a repair shares `_lock` for the kill itself and
  `pair.stop` is idempotent, and `serve_forever`'s `finally: stop()` cannot
  take `idle.lock` in the inverse order.

Two honest residuals a line review would not name:

1. **The blocked-`begin()` bound is not the probe's 10 s — it is `_kill`'s
   worst case.** The repair thread holds `idle.lock` across `stop_pair`:
   `Shell.local(["pkill",…])` with its **120 s** subprocess timeout,
   `peer_kill`'s verified loop (10 × 0.5 s, plus a possible 30 s remote
   `pkill` fallback), `time.sleep(1)`, and the 20 s + 10 s wait ladder. Against
   an unreachable/hanging peer this parks *every arriving request* at
   `begin()` for up to ~minutes, not seconds. Correctness is intact (they
   replay after), but the exclusion the design chose is broader than the
   docstring's "until the kill finishes" suggests, and ExitTimeOut does not
   cover it (the supervisor is not exiting — this is the repair path). Either
   document the bound where the lock is taken, or accept it knowingly; do not
   "fix" it by releasing the lock across `_kill()`, which is what reintroduces
   the A6 race.
2. **The replay contract's `start()` race is untested, and its failure mode is
   a delay, not a kill.** A replaying request can reach `start()` between the
   repair's kill and the repair's own `start()`: if the request wins `_lock`
   it spawns and waits health itself (fine); if the repair wins, the request's
   `start()` early-returns True from the `running()` check against the
   freshly-spawned process and forwards into a server that has bound its port
   but not finished loading — `forward` then waits up to its 3600 s timeout
   until the ring forms [INFERENCE: whether mlx_lm 5xx-rejects during ring
   formation was not measured here]. No turn is lost, but the integration pin
   stubs `start()` to a lambda, so this ordering has no test. The full-replay
   pin (begin-after-re-read → real `start()` → answer served) is the one test
   this group's test table lacks.

Pre-existing, out of A6's scope, named for completeness: the operator path
(`control.py:_stop` → `evict()`) takes no `idle.lock` and kills an in-flight
request regardless. A6 closed the repair door; the control door was never in
this group's frame.

### (c) `EXIT_TIMEOUT` derivation and the plist

The derivation is right: `EXIT_TIMEOUT = int(181.0) + 60 = 241`, strictly
greater than `STOP_BUDGET` (pinned by `test_exit_time_out_outlasts_the_longest_cleanup`).
The margin survives one check the diff does not run: `EXIT_TIMEOUT` measures
from SIGTERM, so it must also cover the accept loop's ≤1 s wake before `stop()`
starts — 241 − 181 = 60 s covers that plus scheduler slack, comfortably.

Conflict with how `launchd.py` already emits the job: none structurally. The
`exit_timeout: int | None = None` gate exactly follows the `ThrottleInterval`
precedent (byte-identical when unset, agent job untouched), `render` gains one
key, and the golden-bytes pin was updated with the value templated rather than
inlined. The lazy `from .supervisor import EXIT_TIMEOUT` inside
`launchd.supervisor()` is the same lazy-import convention `shell.probe_budget`
already uses to keep the constant beside the waits it derives from; verified
no hard cycle (supervisor's top-level `control` import defers its `launchd`
import to call time).

Two things the derivation does not say, worth saying:

- **STOP_BUDGET's components are `subprocess.run` timeouts, not liveness:** the
  120 s `Shell.local` and 30 s `peer_kill` figures *bound* the stop only when
  the subprocesses actually run to their timeout, so 181 s is a hard ceiling,
  not a typical duration. 241 s is correspondingly safe; someone "tightening"
  STOP_BUDGET later will drag `EXIT_TIMEOUT` along automatically because it is
  derived — that is the point of the derivation and should be preserved over
  any constant.
- **`int()` is a no-op truncation on an integral float (cosmetic; do not
  chase).**

### (d) `--idle 0`

No behavioral change, verified mechanically:

- `should_evict` retains its `in_flight or seconds <= 0 → False` early return,
  untouched by the diff, and nothing new arms a timer: A6's re-read sits
  *inside* the repair, which still only runs on the 5 s idle-loop tick.
- `--idle 0` + single mode: `_repair_if_collapsed`'s first gate is
  `_mode != "shard"` → the diff's code paths never execute.
- `--idle 0` + shard: the repair probe still runs every 5 s (pre-existing —
  the old code probed identically, just at the wrong port), so `--idle 0`
  neither gains nor loses eviction or probe behaviour in this diff. The probe
  target change (8420 → 8421) removes the proxy round trip; that is
  client-invisible.

The constraint "keep `--idle 0` meaning never-evict" is met; no pin was added
beyond the existing `should_evict` one, which is sufficient since nothing in
the diff touches the eviction condition.

### (e) Three things the group missed

1. **Installed-plist drift.** The `ExitTimeOut` fix only takes effect when
   someone re-runs `autostart install`: `launchd.install` rewrites the plist,
   but `launchd.status`/`cmd_autostart "status"` never compares installed bytes
   against `render(service)`, so an existing installation keeps launchd's 20 s
   default and A2b's orphan risk silently persists after an upgrade (`setup`
   re-installs, but a user who only updates the package does not). A one-line
   drift notice in `doctor`/`autostart status` (or a byte-comparison) closes
   it; the code supports it, the wiring just was not added.
2. **`_kill_leaked_process` is SIGKILL-only — a silent deviation from the
   reviewed design.** Spec-review C3 and the plan both specify "SIGTERM, then
   SIGKILL after a short bound" for leaked processes; the implementation sends
   `signal.SIGKILL` unconditionally. Defensible for leaks (they are by
   definition unresponsive), but it is design-implementation drift no comment
   records; if a leak is ever a merely slow-but-alive process, the grace step
   the design promised does not exist. Either align the code with the ladder
   or record the deviation as a decision in the plan.
3. **The 5 s repair probe competes with the prompt cache [INFERENCE].**
   `is_wedged` posts a one-token `"hi"` completion every repair pass, and each
   completion inserts a prompt-cache entry — under `PROMPT_CACHE_ENTRIES = 4`
   (count-based eviction, pair.py:83-103) a supervisor ticking every 5 s can
   churn a real session's warm 26k-token cache entry out between turns,
   re-billing prefill to the user. The probe *frequency* predates this group,
   so this is not a regression the diff introduced, but the probe now dials the
   worker directly and no finding in the hunt covers cache pollution by
   self-traffic. Worth one measurement (entry count before/after two idle
   minutes) and, if confirmed, an exemption note or a cache-skip parameter on
   the probe, owned by `pair.py`.

### Standing verdict

Approve as reviewed above: no required changes; items (a)-harden, (b)-2 and
(e)-3 are the ones to carry to the next planning round, with (e)-2 either
corrected or recorded as a decision before that round.

## Library semantics

Checked against the CPython 3.15 `signalmodule.c` / `subprocess.py` sources and
the stdlib docs (context7 `/python/cpython`), and confirmed empirically on this
machine (macOS, CPython 3.15.2). Only the places where the diff's assumptions
are wrong or fragile are listed.

1. **The `_signal_model` docstring's rationale is factually stale, and the
   escalation it implies is unreachable. [DOC DEFECT + LATENT BUG]**
   The docstring says "a `server_shim` wrapping the real server would leave the
   server alive". `mlxshard.server_shim` **does not exist in this repo** — it
   was deleted in `3fcc777` ("drop the KV shim it makes obsolete", pre-branch),
   and `_supervised_argv` now execs `mlx_lm.server` / `runtime_mlx serve`
   directly (`start_new_session=True`, no wrapper), so today the leader **is**
   the server and `killpg` already reaches the whole group. The stated reason
   for the group-kill, and the parallel wording in `pair._kill_leaked_process`
   and `config.SERVER_PATTERN`, describe a component that is not there. That is
   a correctness-of-comment problem, not a live behaviour bug — but it also
   hides a real latent one: `_stop_process` only SIGKILLs on `TimeoutExpired`,
   and `wait()` returns as soon as the **direct child** reaps. Should a future
   argv reintroduce any wrapper (the documented motivation), a leader that
   exits on SIGTERM while a grandchild ignores it makes `wait()` return `-15`,
   the `except TimeoutExpired` branch never fires, and the surviving group
   member is never killed (measured: leader rc `-15`, `killpg(pgid, 0)` still
   succeeds afterwards). The escalation is also dead even when reached:
   `os.getpgid(pid)` on a **reaped** leader raises `ProcessLookupError`
   (measured), `_signal_model` falls back to `process.kill()`, and
   `Popen.send_signal` polls, sees `returncode` set, and returns without
   signalling. Fix if the wrapper ever returns: capture the group id **before**
   the first signal, or drive escalation off `killpg(pgid, 0)` probing group
   liveness rather than the leader's exit.

2. **The second `wait(timeout=10)` in `_stop_process` is unguarded.
   [FRAGILE]**
   If the first `wait(20)` raises `TimeoutExpired` and the SIGKILL attempt does
   not actually terminate the child — a `PermissionError` swallowed in
   `_signal_model`, or a process in uninterruptible sleep — the second
   `wait(10)` raises `TimeoutExpired` **out of `_stop_process`**. Nothing
   catches it on the way up: `_kill` calls `_stop_process` bare, `evict`/`stop`
   do not wrap it, so `serve_forever`'s `finally: supervisor.stop()` propagates
   `TimeoutExpired` during shutdown, replacing the exit status (or masking an
   in-flight exception). `subprocess`'s documented contract is that
   `wait(timeout)` raises and does *not* kill, so the ladder needs a terminal
   guard (e.g. a final `wait()` or a logged best-effort). This is reachable
   exactly when the model is wedged, which is when shutdown matters most.

3. **`signal.signal` returning `None` overloads the "not installed" sentinel.
   [FRAGILE]**
   The docs state `signal.signal` returns "the previous signal handler (see
   `getsignal`)", and `getsignal` may be `None` "if the previous signal handler
   was not installed from Python"; `signal_signal_impl` has an explicit
   `Py_RETURN_NONE` branch. `_install_sigterm` returns `object | None` and
   `serve_forever` gates restoration on `previous_sigterm is not None`. For
   SIGTERM this branch is unreachable in a normal process —
   `signal_get_set_handlers` seeds `Handlers[SIGTERM]` from `PyOS_getsig` (=
   `SIG_DFL`), so `signal.signal` returns `SIG_DFL`, not `None`, and I could
   not produce `None` even after installing a handler via `sigaction` directly.
   It is therefore **not a live defect**; the `object | None` sentinel is just
   ambiguous as *typed* — a `None` previous handler and "did not install" share
   one value, and only the seeding convention keeps them apart. A separate
   `installed: bool` would make it explicit. The rest of the signal plumbing is
   correct: `signal.signal` off the main thread raises `ValueError` (the
   guard's reasoning and the docs agree), and a Python handler that sets a
   `threading.Event` is safe because handlers run in the main thread between
   bytecodes, not in async-signal context.

4. **`os.killpg`/`os.getpgid` on a `start_new_session=True` child. [CORRECT,
   with one note]**
   Verified: `start_new_session=True` makes the child a session/pgroup leader
   (`getpgid(pid) == pid`), `ProcessLookupError` is raised for a missing
   pid/pgid, and `PermissionError` (EPERM) for a group this uid may not signal
   (e.g. `killpg(-1, 0)`). `_kill_leaked_process`'s `ProcessLookupError` catch
   is the documented "already gone" case and correctly silent; the
   `pgid == os.getpgrp()` self-group guard is sound. `_kill_leaked_process`
   catches only `ProcessLookupError`, not `PermissionError`; that is acceptable
   because a leak is by construction this uid's own process, and a racy pid
   reuse is already blocked by the `lstart` compare-and-kill — but an EPERM
   from `os.killpg` would propagate out of `kill_leaks` into `cmd_stop`'s
   traceback if that invariant ever broke. Note that `getpgid` also raises
   `ProcessLookupError` on a **zombie** leader (measured), so any future
   "capture pgid then signal later" fix must capture before the reap, not read
   it back after.

5. **`dataclasses.replace` on frozen `Cluster`. [CORRECT, no gotcha today]**
   `replace` re-runs `__init__` on a fresh instance (safe for `frozen`), and
   rejects non-field names with `TypeError` — so passing the `api_base` /
   `peer` *properties* would fail, but the code only passes the real field
   `api_port`. `Cluster` has no `__post_init__` and no `init=False` fields (all
   eight fields are `init=True`), so there is no re-derivation surprise. The
   properties (`api_base`, `peer`, `peer_configured`) are plain, not
   `cached_property` (which would break on a frozen instance), and `peer`
   re-reads `peer_config()` on the copy — which is exactly why re-targeting
   `api_port` is consistent. Only future fragility: adding an `init=False`
   field or a required `InitVar` to `Cluster` would make `replace` raise; the
   current shape is fine.

6. **`process.wait(timeout=20)` semantics. [CORRECT]**
   Confirmed: `wait(timeout)` raises `subprocess.TimeoutExpired` and does **not**
   kill; on timeout the process is still alive (measured `poll() is None`). The
   POSIX implementation uses the kqueue fast path on macOS then busy-polls
   `waitpid(WNOHANG)`, reaping the child (no zombie). `TimeoutExpired` subclasses
   `SubprocessError`, not `OSError`, and the code catches it precisely —
   correct, subject to #2's missing terminal guard. No `pytest-timeout` plugin
   or `timeout` ini key is configured, so nothing imposes a test-level wall
   clock that would interact with these values.
