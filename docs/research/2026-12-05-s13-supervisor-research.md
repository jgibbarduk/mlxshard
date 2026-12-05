# S13 research: supervisor eviction, shutdown, and kill targeting

Phase 0 grounding for the first fix epic of the 2026-12-05 bug hunt.
Scope: four verified defects in `src/mlxshard/supervisor.py` and `src/mlxshard/pair.py`.

Every claim below is sourced from a fetched page or a read of the cited repository.
`[INFERENCE]` marks anything reasoned rather than read.

## The four defects, in one line each

- **A1**: the repair probe dials `cluster.api_base` (8420, the supervisor's own
  port) instead of `self.upstream` (8421, the model). The probe is served by the
  proxy, which wraps it in `idle.begin()/end()`, so the 300 s idle clock is
  re-armed every 5 s tick. A sharded model is never evicted.
- **A2b**: no SIGTERM handler, and `Shell.spawn` uses `start_new_session=True`, so
  launchd's process-group sweep cannot reach the model. `bootout` orphans it.
- **A5**: `kill_leaks` computes exact pids in `find_leaks`, then ignores them and
  runs a blanket `pkill -9 -f SERVER_PATTERN` plus an unconditional peer kill.
- **A6**: `_repair_if_collapsed` samples `in_flight` under the lock, releases it,
  then runs a probe up to 10 s long before `_kill()`. A request arriving in that
  window is killed.

# Research report: fix design for A1, A2b, A5, A6

## 1. Health-probe targeting — probe the worker, not the front door

**Finding.** Every mature supervisor addresses the *upstream endpoint*, never its own listener. Four mechanisms:

- **Distinct probe endpoint, configured separately.** Envoy attaches a health check to each *upstream cluster member*, and the member carries its own `HealthCheckConfig` with a separate `address`/`port` from the data path — the documented example sets `health_check_config.port_value: 8080` on an endpoint whose data address is `localhost:80`. nginx's `health_check` has an explicit `port=` parameter: "defines the port used when connecting to a server to perform a health check. By default, equals the server port." "Probe port ≠ service port" is a first-class knob in both.
- **The fronting proxy must not answer the probe itself.** Envoy names the failure mode: its health-check filter in "no pass through" mode "is never passed to the local service. Envoy will respond with a 200 or a 503 depending on the current draining state." A proxy that answers `/health` on its own listener reports *itself* healthy regardless of the worker. Envoy ships a second mode ("computed from upstream cluster health") precisely because the self-answer is the wrong answer. That is the exact A1 shape: `handle_connection` serves the probe from the proxy with a fast 200.
- **Probe over a private channel.** Gunicorn's arbiter never HTTP-probes a worker. Each worker holds a `WorkerTmp` temp file and `notify()`s it via `os.utime()`; the master reads `os.fstat(...).st_mtime` in `last_update()` and kills only when `time.monotonic() - worker.tmp.last_update() > timeout`. The liveness channel is a file descriptor, invisible to and un-resettable by client traffic.
- **Separate the questions.** Kubernetes probes the *container's own pod IP and port* (`httpGet.path/port`), with `readinessProbe` gating EndpointSlice membership and `livenessProbe` gating restart; a Service/proxy is never the probe target. systemd removes the question: the `.socket` unit binds and `sd_listen_fds()` passes the fd, so the worker never owns a listen port and there is no second door to mistake for the first.
- **supervisord** is the anti-pattern here: pure parent/reaper (`SIGCHLD`), no health probe; "liveness" is process existence.

**Sources.**
- Envoy health checking: https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/health_checking
- nginx `health_check port=`/`uri=`/`match`: https://nginx.org/en/docs/http/ngx_http_upstream_hc_module.html
- Gunicorn `WorkerTmp`: https://github.com/benoitc/gunicorn/blob/master/gunicorn/workers/workertmp.py (consumer `arbiter.murder_workers`)
- Kubernetes probes (liveness vs readiness, probe target = container port): https://kubernetes.io/docs/concepts/workloads/pods/probes/
- systemd socket activation: https://www.freedesktop.org/software/systemd/man/latest/sd_listen_fds.html

**Effect on our design.** Replace `is_wedged(self.cluster, ...)` with a variant that dials `http://127.0.0.1:{self.upstream}` (the base `_healthy_once`/`_await_health` already use) for both `/health` and the one-token completion, so the probe never enters `handle_connection` and never runs `idle.begin()/end()`.

## 2. Idle-eviction design — what counts as activity, and how self-traffic is excluded

**Finding.** Two shipped implementations agree: the timer is driven by *scheduler refcounts on real inference*, not by HTTP arrival at the front door.

- **Ollama (`keep_alive`).** The timer belongs to a loaded runner. `LlmRequest.useLoadedRunner` does `runner.refCount++` under `refMu` and stops the timer; the timer is (re)armed in `processCompleted` only when `runner.refCount--` reaches `<= 0` — `time.AfterFunc(runner.sessionDuration, …)` on first idle, `expireTimer.Reset(...)` later. While a request is in flight the timer is stopped, so a long generation cannot be evicted; when the queue drains, the clock starts. The expired-channel handler re-checks `refCount > 0` and *re-queues* (10 ms) rather than unloading. `OLLAMA_KEEP_ALIVE` parses negative as infinite and zero as "no keep alive" (`envconfig.KeepAlive`) — the same `0 = never` contract as our `--idle 0`.
- **llama.cpp `--sleep-idle-seconds`.** `server_queue` keeps `time_last_task`, and `post()` resets it only when `task_resets_idle_timer(type)`, i.e. `type != SERVER_TASK_TYPE_METRICS`. `should_sleep` requires `idle_sleep_ms >= 0`, `n_inflight == 0`, and `now - time_last_task >= idle_sleep_ms`. `/health`, `/props`, `/v1/models` are not enqueued as tasks at all (served in the HTTP layer; `server-http.cpp` lists them among routes it doesn't log), so they *cannot* reset the timer — the exemption is structural, not a path allowlist. Issue #18770 is the definitive discussion: the reporter thought `/models` polling kept the model awake; the maintainer confirmed it does not reset the timer on master and that the real exempt list is `/health` + `/props` because those never become tasks. (#19379 is a separate router-subprocess bug.)
- **vLLM has no idle timer.** Sleep mode is caller-driven: `--enable-sleep-mode` plus `POST /sleep?level=N`, `POST /wake_up`, `GET /is_sleeping`, behind `VLLM_SERVER_DEV_MODE=1`. The engine-args reference lists no idle/sleep-after-inactivity flag. vLLM is prior art for *what to unload* (weights vs KV, level 1 vs 2, `reset_connector`) and the in-flight contract (`mode="abort"` vs `mode="keep"`, retained requests recomputed after wake-up), not for *when*.
- **Triton** has explicit load/unload and lets in-flight work finish on unload, but has no inactivity trigger.

**Sources.**
- Ollama scheduler: https://github.com/ollama/ollama/blob/main/server/sched.go and https://github.com/ollama/ollama/blob/main/envconfig/config.go
- llama.cpp queue: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-queue.cpp; https://github.com/ggml-org/llama.cpp/issues/18770; `--sleep-idle-seconds` in tools/server/README.md
- vLLM sleep mode: https://docs.vllm.ai/en/latest/features/sleep_mode.html and https://docs.vllm.ai/en/latest/configuration/engine_args.html
- Triton in-flight-on-unload: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html

**Effect on our design.** Do not treat "an HTTP request arrived at `handle_connection`" as activity. Either count activity only for client requests and skip `begin()` for supervisor-internal probes, or adopt Ollama's arm-on-drain model: arm when `in_flight` hits 0, `Reset` only when a client request completes, never on a probe. `--idle 0` needs no change (`should_evict` returns False for `seconds <= 0`), but an arm-on-drain timer must skip arming entirely when `seconds <= 0`.

## 3. Graceful shutdown of a session-leader child

**Finding.** Every supervisor stops a process *tree*: catchable SIGTERM, bounded wait, SIGKILL.

- **systemd:** `KillMode=control-group` (default) sends `KillSignal=` (default SIGTERM) to all processes in the cgroup, then after `TimeoutStopSec=` sends `FinalKillSignal=` (default SIGKILL). `KillMode=process` is documented as not recommended because it lets processes escape lifecycle management. systemd also sends SIGCONT right after the stop signal.
- **supervisord:** `stopasgroup=true` sends the stop signal to the whole process group and implies `killasgroup`, added for programs that do not propagate stop signals to children.
- **Circus:** `stop_signal=SIGTERM`, `graceful_timeout=30.0`; `kill_process` signals, polls `is_alive()`, then `send_signal_process(process, SIGKILL, recursive=True)`; `stop_children` signals psutil `children(recursive=True)` first.
- **launchd** speaks directly to A2b: a job "SHOULD NOT … `setsid`", "SHOULD NOT Ignore the SIGTERM signal", "SHOULD Catch the SIGTERM signal". `ExitTimeOut` defaults to 20 s (zero = infinity). `AbandonProcessGroup` disables the default that "launchd kills any remaining processes with the same process group ID as the job" — and `start_new_session=True` puts the model in a different pgid, so that sweep cannot reach it. Python's default SIGTERM action exits without unwinding, so the `finally` never runs.

**Sources.**
- systemd.kill: https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html
- supervisord `stopasgroup`: https://supervisord.org/configuration.html
- Circus `kill_process`: https://github.com/circus-tent/circus/blob/master/circus/watcher.py
- `launchd.plist(5)`: https://github.com/apple-oss-distributions/launchd/blob/main/man/launchd.plist.5
- Python `start_new_session` = `setsid()`: https://docs.python.org/3/library/subprocess.html#subprocess.Popen

**Effect on our design.** Install a SIGTERM handler that sets `_stopping` and runs `stop()`, and signal the child's process group (`os.killpg(os.getpgid(pid), SIGTERM)`, then SIGKILL after a bound) rather than `process.terminate()`, which reaches only the direct child and not the ssh holder. Keep `keep_alive=False` semantics: catch, clean up, exit 0.

## 4. Targeted vs blanket kill, and the PID-reuse race

**Finding.** Blanket `pkill -f` is universally avoided. Alternatives: own the group/cgroup; signal exactly the discovered pids; verify identity at kill time.

- **Own the group.** systemd kills by cgroup membership, so pid reuse cannot redirect the signal; this is why `KillMode=process` is discouraged.
- **Exact pids.** `start-stop-daemon --pid`/`--ppid` match one process; its man page warns that `--pidfile` alone "might cause unintended processes to be acted on, if the old process terminated without being able to remove the pidfile". Gunicorn keys `self.WORKERS` by fork-returned pid and `kill_worker` does `os.kill(pid, sig)`. Circus signals its `Process` objects keyed by pid.
- **Compare-and-kill by start time, or pidfd.** The pidfd article: reading `/proc/<pid>` or comparing a start time "does not make the final `kill()` atomic with that check … there is always one more lookup of the numerical PID at the end"; `pidfd_send_signal()` "cannot silently redirect the signal to whichever process inherited the old number." Pitchfork #877 is the real failure: a stale pid was reassigned to `AMPDeviceDiscoveryAgent` and `supervisor stop` force-killed it because `is_running()` was a bare `kill(pid, 0)`; fixed in v2.26.0 by verifying identity. macOS analogue of `/proc/<pid>/stat` starttime is `ps -o lstart=`; the repo already runs `ps -o etime=` per pid in `_local_server_pids`.

**Sources.**
- systemd cgroup-scoped kill: https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html
- `start-stop-daemon` matching and pidfile caveat: https://man7.org/linux/man-pages/man8/start-stop-daemon.8.html
- gunicorn exact-pid kill: https://github.com/benoitc/gunicorn/blob/master/gunicorn/arbiter.py
- pidfd vs start-time comparison: https://dixon.cx/blog/linux-pidfds-closing-pid-reuse-race.html
- Real incident and fix: https://github.com/jdx/pitchfork/discussions/877

**Effect on our design.** `kill_leaks` must signal the pids `find_leaks` returned (`os.kill(pid, SIGTERM)`, wait, SIGKILL) and call `peer_kill()` only when a peer leak was actually reported (`Leak(pid=0, where="peer")`). Re-verify identity at signal time by comparing `ps -o lstart=` captured at discovery, or make the child a member of a supervisor-owned group and kill the group.

## 5. in_flight races — not killing a worker that just became busy

**Finding.** Three patterns, all real:

- **Refcount under lock, re-checked at act time.** Ollama: `useLoadedRunner` takes `refMu`, increments `refCount`, stops the timer. The unload path re-takes `refMu` and does `if runner.refCount > 0 { … re-queue an expired event after 10 ms … continue }`. The decision is re-validated under the same lock that guards the count, and the race resolves in favour of the request. `findRunnerToUnload` separately prefers `refCount == 0` runners.
- **Heartbeat, not sample-once.** Gunicorn kills only when `time.monotonic() - worker.tmp.last_update() > timeout`, and the worker refreshes the file in its loop — a worker mid-request is by construction still updating. Two-stage escalation (`SIGABRT`, then `SIGKILL`) tolerates a merely slow worker.
- **Let in-flight work finish on unload.** Triton allows in-flight requests to a removed model version to complete; new ones fail. vLLM `sleep(mode="keep")` retains and recomputes.
- Kubernetes is the counter-example: liveness probes "do not wait for readiness probes to succeed" and its docs warn that incorrect liveness probes cause "restarting of container under high load" — the A6 failure mode, and why k8s uses `failureThreshold` rather than acting on one sample.

**Sources.**
- Ollama `refMu`/`refCount`/expired-requeue: https://github.com/ollama/ollama/blob/main/server/sched.go
- Gunicorn heartbeat + `murder_workers`: https://github.com/benoitc/gunicorn/blob/master/gunicorn/workers/workertmp.py and https://github.com/benoitc/gunicorn/blob/master/gunicorn/arbiter.py
- Triton in-flight completion on unload: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html
- k8s liveness caution: https://kubernetes.io/docs/concepts/workloads/pods/probes/

**Effect on our design.** Re-read `in_flight` after the probe returns and before `_kill()` — non-zero means the timeout was queueing, so return (Ollama's re-check-at-act-time) — and hold `idle.lock` (or a dedicated repair lock that `idle.begin()` also takes) across sample-and-decide, so a request cannot start between the `busy` read and the kill. Re-check alone shrinks the window; the lock closes it.

## Cross-cutting: `--idle 0`

Nothing above disturbs it. Ollama gives the same contract (negative → MaxInt64, zero → no keep alive), and `Idle.should_evict` already short-circuits on `seconds <= 0`. Any fix must keep that early return, and an arm-on-drain timer must skip arming entirely when `seconds <= 0` — arming then declining to fire is how the previous `--idle 0` regression happened (`docs/reviews/2026-11-27-final-review.md` C7).
