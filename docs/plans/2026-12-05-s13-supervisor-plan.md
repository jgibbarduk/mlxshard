# S13 plan: supervisor evicts, shuts down cleanly, and kills only what it found

Date: 2026-12-05. Fix epic 1 of the 2026-12-05 bug hunt.
Research: `docs/research/2026-12-05-s13-supervisor-research.md`.

## Owner decisions locked this session

| # | question | decision |
|---|---|---|
| 1 | A1 fix shape | **Probe the worker directly** at `self.upstream` (8421), so the probe never enters the proxy and never calls `idle.begin()` |
| 2 | Scope | **All four** defects (A1, A2b, A5, A6) in one reviewed group |
| 3 | A5 peer behaviour | **Local pids only.** A peer leak is reported, never auto-killed |
| 4 | A2b shutdown | **Catch SIGTERM, stop the model, exit 0** |

## Scope

Files: `src/mlxshard/supervisor.py`, `src/mlxshard/pair.py`, `src/mlxshard/shell.py`,
`src/mlxshard/launchd.py` (plist only if needed), plus tests.

Out of scope: every other hunt finding. `omp.py`, `cli.py`, `config.py` are not touched.

## The four defects and their fixes

### A1: the probe re-arms the idle clock (severity: the supervisor's core job)

`_repair_if_collapsed` calls `is_wedged(self.cluster)`. `pair.is_wedged` posts to
`cluster.api_base` = `127.0.0.1:8420`, the supervisor's own listener.
`handle_connection` wraps every forwarded request in `idle.begin()` / `idle.end()`,
and both write `last_activity`. Tick is 5 s, idle is 300 s, so the clock never
reaches 300.

**Fix:** probe `http://127.0.0.1:{self.upstream}` directly, for both the health read
and the one-token completion. `_healthy_once` and `_await_health` already dial that
base, so this reuses an existing convention rather than adding one.

Source evidence: Envoy's health-check filter answers a probe on its own listener
"from itself" unless configured otherwise; nginx's `health_check` has an explicit
`port=` that defaults to the upstream but exists precisely to point elsewhere.

Where: `supervisor.py:_repair_if_collapsed` only. The health read at `:292` already
dials upstream through `_healthy_once`; only the completion probe is misdirected.
`Cluster` is a frozen dataclass with `api_port` as a field and `api_base` a derived
property, so `dataclasses.replace(self.cluster, api_port=self.upstream)` re-targets
the probe with **no signature change and no new HTTP helper**. The existing
`expect_idle` pins at `test_core.py:1423-1440` keep passing.

(Review correction C1: an `is_wedged_at` sibling was the first draft and would have
stranded those pins.)

### A2b: shutdown orphans the model (severity: crash/leak)

No SIGTERM handler anywhere in `supervisor.py` (only `agent.py` has one), and
`Shell.spawn` uses `start_new_session=True`, so the child is in its own process
group that launchd's group sweep cannot reach.

**Fix:** install a SIGTERM handler that sets `_stopping` and runs `stop()`, then
exits 0. Signal the model child's process group (`os.killpg(os.getpgid(pid), ...)`,
then SIGKILL after a bound) rather than `Popen.terminate()`, which reaches only the
direct child.

Review correction C3b, two parts:
- The plan's first draft claimed `killpg` "reaches the ssh holder for rank 1". **That
  is wrong.** `Shell.remote_detached` keeps the ssh child in the *supervisor's* group,
  not the model's, deliberately: holding it is what keeps rank 1 attributed to a real
  session so the peer's NECP policy permits the ring (see the method's docstring and
  its measured A/B). The ssh holder is removed by `stop()`'s shard path, which runs
  `pair.stop` and `peer_kill`, not by signalling it directly.
- `STOP_BUDGET` is `120 + 30 + 1 + 20 + 10 = 181 s`, but launchd's `ExitTimeOut`
  defaults to 20 s. Add `ExitTimeOut` to the supervisor plist (or tighten the waits)
  or launchd SIGKILLs the supervisor mid-cleanup, recreating the orphan.

Source evidence: `launchd.plist(5)` states a job SHOULD NOT `setsid`, SHOULD catch
SIGTERM, and `ExitTimeOut` defaults to 20 s. systemd's `KillMode=control-group`
sends to the whole cgroup for the same reason.

### A5: `kill_leaks` ignores what it found (severity: can kill a healthy pair)

`find_leaks` returns `Leak(pid, where, age, detail)`. `kill_leaks` then runs
`shell.local(["pkill","-9","-f",SERVER_PATTERN])` and an unconditional
`shell.peer_kill()`, discarding every pid.

**Fix:** kill exactly the leaked pids, local only, per the owner decision. A peer
leak is reported in the return value and logged, never auto-killed. Guard the
pid-reuse race by comparing the process start time captured at identification
against the value read immediately before the signal.

Two corrections from review C3a:
- `_local_server_pids` returns relative `etime`, which is useless for comparison.
  `Leak` needs an `lstart` field and the helper must capture `ps -o lstart=`.
- Signal the **process group** of each leaked pid, because a `server_shim` leak can
  hold the real server as a child. Skip `pid <= 0`; peer and ring-port leaks are
  pid-less and must stay report-only.

Source evidence: `start-stop-daemon`'s man page warns a pidfile alone "might cause
unintended processes to be acted on"; the pidfd article explains a start-time check
is not atomic with `kill()` but does make accidental hits vanishingly unlikely;
Pitchfork #877 is the real incident where a stale pid was reassigned to an unrelated
agent and force-killed.

### A6: a request arriving mid-probe is killed (severity: data loss, a failed turn)

`_repair_if_collapsed` reads `in_flight` under `idle.lock`, releases it, then probes
for up to `REPAIR_PROBE_TIMEOUT` (10 s) before `_kill()`.

**Fix:** after the probe, re-acquire `idle.lock` and hold it across the `in_flight`
re-read **and the whole `_kill()`**. No new lock.

A request beginning during the probe is seen by the re-read and spared. One beginning
after the re-read blocks on `begin()` until the kill finishes, then replays through
`start()` on the existing `handle_connection` contract, so no turn is lost.

Review correction C2: the first draft held a shared repair lock across the probe.
That stalls every arriving client request for up to 10 s before it is even counted,
and the natural lock order deadlocks against the repair thread's re-read. Verified
safe: `_lock` is taken only at `:158` and `:206`, neither nesting `idle.lock`, so
`idle.lock -> _lock` is a valid order.

Source evidence: Ollama re-takes `refMu` in the unload path and re-queues rather than
unloading when `refCount > 0`. Kubernetes documents the same failure from the other
direction: a liveness probe that acts on one sample "restarts the container under
high load".

## Structure and test plan

| defect | unit | integration | regression pin |
|---|---|---|---|
| A1 | table-driven: probe target string, idle clock not advanced by a probe | supervisor tick with a fake upstream, assert evict after the idle window | a probe must not change `last_activity` |
| A2b | handler sets `_stopping` and calls `stop()` | send SIGTERM to a live supervisor, assert the child is gone and exit is 0 | orphan count after SIGTERM is zero |
| A5 | `kill_leaks` signals the pids from `find_leaks` and nothing else | fake `find_leaks` returning two pids, assert exactly those two get signalled | a non-leak server survives `kill_leaks` |
| A6 | `in_flight` re-check at act time | request begins during the probe window, assert no kill | a busy pair is never repaired |

Budgets: every new function under 50 lines, nesting ≤3, no boolean behaviour flags.
`_repair_if_collapsed` is already long; extract the probe-and-decide step as a pure
seam rather than growing it.

## Constraints

- `--idle 0` must keep meaning "never evict": `should_evict` already returns False
  for `seconds <= 0`, and nothing in these fixes may arm a timer in that mode.
- No second convention: `_healthy_once` and `_await_health` already dial the upstream
  base. The probe must reuse that, not add a third HTTP helper.
- The fix must not change the client-facing behaviour of a healthy pair.

## Verification

```sh
pytest tests/unit/test_core.py tests/unit/test_learned_behaviour.py -q
```

plus a live check: start the supervisor with `--idle 20`, send one request, wait 30 s,
assert the model is gone. That is the check that fails today.

## Plane board (Phase 1b)

| item | id |
|---|---|
| module "Supervisor Lifecycle (S13)" | `9a1af5ef-1c25-4eef-aca4-3701d589557f` |
| work item MLXS-24 | `b108ee65-132e-412a-be28-bab03e16c8bb` |

Module-issue link verified by reading `/modules/{id}/module-issues/` back, not by
trusting the create response.

**Provenance note:** the `mcp__plane_*` tools are configured correctly (prebuilt binary
at `~/.local/bin/plane-mcp-server`) but did not attach this session, because
`mcp.startupTimeoutMs` was 2000 and the server takes 1.935 s to answer `initialize`.
I raised it to 8000 (`omp config set mcp.startupTimeoutMs 8000`), which takes effect
next session. This session used the documented REST surface, per the board rules.
