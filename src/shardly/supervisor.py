"""Hold the client port and unload the model when it goes unused.

`mlx_lm.server` has no idle eviction: it loads at startup and holds the weights
until killed, so a 12 GiB model sits resident all day even if no editor ever calls
it. There is also no unload endpoint — the only routes are POST completions plus
`GET /health` and `GET /v1/models`, so nothing can be asked to release memory.

So the eviction lives here. The supervisor owns the port clients talk to, starts
the real server on a private port on first use, forwards traffic to it, and kills
it after `idle` seconds without a request. The next request starts it again,
paying the cold load (5-18s measured) only when somebody is actually working.

Design constraints, each of which shaped the code:

- **One model, one port.** Clients keep pointing at the same address forever; the
  server's lifecycle is invisible to them. That is what makes this safe to put
  behind an editor's provider config.
- **Idle means no request in flight**, not merely no recent start. A long
  completion must not be killed mid-stream, so the timer only runs between
  requests.
- **A cold start must not lose the request.** The client has already sent its body
  by the time we know the server is down, so the body is read first and replayed
  once the server answers. Without this the first request after every idle period
  would fail.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field, replace

from . import api, control
from .config import CLUSTER_DEFAULT, Cluster, SUPERVISED_LOG
from .shell import Shell, log

#: Bytes to read at a time when forwarding a response body.
CHUNK = 64 * 1024

#: How long to wait for a cold server to answer /health before giving up. A cold
#: load measured 5-18s here; the margin covers a large model on a busy machine.
STARTUP_TIMEOUT = 300.0

#: Worst-case wall clock for one lifecycle verb, derived from the waits it can
#: sit behind — the budgets `agent._supervisor_verb` hands `agentclient.command`.
#: A control caller that gives up sooner misdiagnoses a LIVE supervisor as down
#: while a sharded start is still forming a ring.
#:
#: start: `_await_listener` (STARTUP_TIMEOUT) + `remote_detached(timeout=60)` +
#:        `_await_health` (STARTUP_TIMEOUT).
#: stop:  `pair.stop` -> `Shell.local` pkill (default 120) + `peer_kill`
#:        (30) + `time.sleep(1)` + `terminate/wait(20)` + possible `kill/wait(10)`.
START_BUDGET = 2 * STARTUP_TIMEOUT + 60.0

#: How long after `start()` reports healthy the repair is still suppressed.
#:
#: `/health` answers 200 before the weights are ready to produce a token, so the
#: instant `start()` returns is the LEAST safe moment to probe: a one-token
#: completion times out, `_pair_usable` reads that as hung, and the repair kills
#: a load that was still warming. A minute is above the warmup this pair showed
#: once health answered, and well below the wedge the repair exists for.
LOAD_SETTLE = 60.0

#: stop: `pair.stop` -> `Shell.local` pkill (default 120) + `peer_kill`.
#:
#: `peer_kill` is NOT one 30 s ssh call any more: it sends the kill, then asks
#: the peer's agent up to TEN times, then falls back to ssh SIGKILL and one more
#: probe. Each of those twelve calls carries its own protocol budget, and a
#: `processes` question is `Shell.PROBE_BUDGETS["processes"]` (30 s) — not the
#: 0.5 s sleep between them, which is only the pause. Counting the sleeps alone
#: undercounted the worst case by four minutes.
PEER_KILL_BUDGET = 30.0 + 10 * (30.0 + 0.5) + 30.0 + 30.0
STOP_BUDGET = 120.0 + PEER_KILL_BUDGET + 1.0 + 20.0 + 10.0

#: What launchd's `ExitTimeOut` must be for this job. Derived from `STOP_BUDGET`
#: plus a minute of margin, because launchd SIGKILLs the job when it expires: the
#: default 20 s cuts off a teardown that can legitimately take 181 s, and killing
#: the supervisor mid-cleanup is what orphaned the model in the first place.
EXIT_TIMEOUT = int(STOP_BUDGET) + 60

#: Largest request body this proxy will accept, derived from what the pair can
#: legitimately be asked to serve rather than guessed.
#:
#: The biggest legitimate body is a long prompt. The pair advertises a 48,000-token
#: servable window (`omp` is told that number, and `SHARD_PREFILL_CEILING` proves
#: 32,000); a model's trained window can reach 262,144. A token in a JSON string
#: is a few bytes, and JSON escaping inflates each byte to at most `\u00XX` (6
#: bytes), so 16 bytes/token is a generous worst case:
#:
#:     262,144 tokens x 16 B/token = 4 MiB
#:
#: The bound is 32 MiB, and the extra 24 is for MULTIMODAL, which text math
#: alone would have refused:
#:
#:   a 4.5 MB image is ~6 MiB as base64, and a vision turn may carry a few
#:   (a screenshot plus a reference), so 8 MiB could refuse a legitimate request
#:   the moment an `image_url` part is added — a ceiling that is latent now and
#:   would be a silent 413 later.
#:
#: 32 MiB is still four orders of magnitude below the 2^63 `Content-Length` that
#: made this proxy allocate until the machine died, and text requests use ~768 KiB
#: of it. Only the REQUEST is bounded: the response is whatever the model
#: produced, capped upstream by its own `--max-tokens`, not by this constant.
MAX_BODY_BYTES = 32 * 1024 * 1024

#: How long one liveness probe may take before the pair is called hung.
#:
#: A healthy pair answers a one-token completion in well under a second (measured
#: 0.55-0.83 s TTFT through omp). This is deliberately short: a hung pair is
#: unservable for the whole timeout, and the probe runs on the idle loop, so the
#: cost of a false "hung" is a needless restart of a pair that was merely slow.
#: 10 s is ~12x the measured fast case and still well under any real agent turn,
#: which the `in_flight` check already excludes.
REPAIR_PROBE_TIMEOUT = 10.0


@dataclass
class Idle:
    """Bookkeeping for the eviction timer."""

    seconds: float
    #: Monotonic time of the last completed or started request.
    last_activity: float = field(default_factory=time.monotonic)
    #: Requests currently being served; eviction is impossible while this is > 0.
    in_flight: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        with self.lock:
            self.last_activity = time.monotonic()

    def begin(self) -> None:
        with self.lock:
            self.in_flight += 1
            self.last_activity = time.monotonic()

    def end(self) -> None:
        with self.lock:
            self.in_flight -= 1
            self.last_activity = time.monotonic()

    def should_evict(self, now: float | None = None) -> bool:
        with self.lock:
            if self.in_flight or self.seconds <= 0:
                # `seconds <= 0` is the documented "never unload": `run` used to
                # translate 0 into `None`, and `serve_forever` then fell back to
                # the constructor's 300 s default, so `--idle 0` evicted the model
                # every five minutes instead of never.
                return False
            return (now or time.monotonic()) - self.last_activity >= self.seconds


def _signal_model(process: subprocess.Popen, sig: int, *, pgid: int | None = None) -> None:
    """Send one signal to the model's process GROUP, falling back to the child.

    `Shell.spawn` starts the model with `start_new_session=True`, so it leads its
    own group and `Popen.terminate()` reaches only the direct child: a
    `server_shim` wrapping the real server would leave the server alive. A
    process already gone, or one this user may not signal, degrades to the
    `Popen` verb rather than raising. This deliberately never touches the ssh
    child holding rank 1 — that lives in the SUPERVISOR's group on purpose (see
    `Shell.remote_detached`) and is removed by `pair.stop`'s shard path.

    A test double without a `pid` uses the `Popen` verb, which is the whole of
    what a double can model.
    """
    # `pgid` is passed in by `_stop_process` when it captured one before the
    # first signal, so the SIGKILL escalation still reaches a grandchild whose
    # leader has already been reaped (`getpgid` on a reaped pid raises).
    if pgid is None:
        pid = getattr(process, "pid", None)
        if pid is not None:
            try:
                pgid = os.getpgid(pid)
            except (ProcessLookupError, PermissionError):
                pgid = None
    if pgid is not None:
        try:
            os.killpg(pgid, sig)
            return
        except (ProcessLookupError, PermissionError):
            pass
    if sig == signal.SIGTERM:
        process.terminate()
    else:
        process.kill()


def _stop_process(process: subprocess.Popen) -> None:
    """SIGTERM the model's group, wait a bounded time, then SIGKILL it.

    Never raises. This runs from `stop()`, which is the last thing
    `serve_forever`'s `finally` does, so an exception here would replace the
    process exit status during shutdown and turn a clean stop into a crash. A
    model wedged in an uninterruptible state is exactly when a second
    `TimeoutExpired` would escape, which is exactly when shutdown matters.

    The group id is captured BEFORE the first signal: once the direct child is
    reaped, `os.getpgid` raises `ProcessLookupError` and the SIGKILL escalation
    could no longer reach a surviving grandchild.
    """
    pid = getattr(process, "pid", None)
    pgid = None
    if pid is not None:
        try:
            pgid = os.getpgid(pid)
        except (ProcessLookupError, PermissionError):
            pgid = None
    _signal_model(process, signal.SIGTERM, pgid=pgid)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        _signal_model(process, signal.SIGKILL, pgid=pgid)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # The model will not die. Say so and let the caller continue: a
            # supervisor that cannot unload is bad, one that cannot exit is worse.
            return


class Supervisor:
    """Owns the client-facing port; starts and evicts the model on demand."""

    def __init__(
        self,
        cluster: Cluster = CLUSTER_DEFAULT,
        *,
        idle_seconds: float = 300.0,
        upstream_port: int | None = None,
    ) -> None:
        self.cluster = cluster
        self.idle = Idle(idle_seconds)
        self.upstream = upstream_port or (cluster.api_port + 1)
        self._process: subprocess.Popen | None = None
        #: The Shell holding rank 1's ssh session, when a sharded model is up.
        #: Kept on the instance because the ssh child must stay alive for as long
        #: as rank 1 runs (see Shell.remote_detached) — and because stopping the
        #: supervisor has to be able to kill the peer's rank too.
        self._shell: Shell | None = None
        self._mode = "single"
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._evictions = 0
        self._starts = 0
        self._repairs = 0
        #: True for the whole duration of `start()`, waits included.
        self._loading = threading.Event()
        #: When the last successful `start()` returned. 0.0 when never.
        self._started_at = 0.0

    # -- model lifecycle ---------------------------------------------------

    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> bool:
        """Start the real server on the private port and wait for /health.

        A sharded model needs BOTH ranks, and rank 1 must be launched the same way
        `pair.start` does it: inside an ssh session this process holds open,
        after rank 0 is listening. Without that the supervisor only ever started
        rank 0, so an autostarted sharded model could not form a ring at all —
        `shardly ps` showed "rank 1 is down" forever, and nothing could bring it
        up because the supervisor owned the port.

        Ordered exactly like `pair.start`: spawn rank 0, wait for the ring
        listener, then launch rank 1. A rank 1 started alongside rank 0 loses
        MLX's five connection attempts and dies with `Couldn't connect
        (error: 60)`.
        """
        from .pair import _await_listener, _server_env

        with self._lock:
            if self.running():
                return True
            path = _resident_path()
            mode = _resident_mode(path)
            if mode == "shard" and not self.cluster.peer_configured:
                # Refuse before spawning: rank 0 alone would bind the port, hold
                # the weights, and never serve, which reads as a broken model
                # rather than a missing setting.
                raise RuntimeError(
                    "the resident model does not fit this Mac and no peer is "
                    "configured to shard it across: set SHARDLY_PEER to the second "
                    "Mac's ssh target, or pick a model that fits here"
                )
            self._mode = mode
            path_for_omp = path
            shell = Shell(self.cluster)
            self._shell = shell
            log_path = SUPERVISED_LOG

            argv = _supervised_argv(self.cluster, path, self.upstream, mode=mode)
            self._loading.set()
            try:
                self._process = shell.spawn(
                    argv, log_path=log_path, env=_server_env(self.cluster, mode)
                )
            except Exception:
                self._loading.clear()
                raise
            self._starts += 1

        # ONE `try` for the whole post-spawn sequence, not just the health wait.
        # `_loading` is what tells the idle thread a load is warming; leaked, it
        # disarms the repair for that model permanently, so the flag must be
        # cleared on every exit — including the shard paths, which raise before
        # the health wait is ever reached.
        try:
            if mode == "shard":
                from .pair import rank1_command

                # A single-rank server binds the private port before its weights
                # are ready, so ranking on /health alone would launch rank 1 too
                # late. The ring listener is the right signal — and it must never
                # be probed with a connect (see pair.start).
                if not _await_listener(
                    self.cluster.ring_port, deadline=time.time() + STARTUP_TIMEOUT
                ):
                    self._kill()
                    raise RuntimeError(
                        f"rank 0 never listened on {self.cluster.ring_port}; "
                        f"rank 1 was not launched — see {log_path}"
                    )
                shell.remote_detached(rank1_command(self.cluster, path, mode=mode), timeout=60)

            if not _await_health(self.upstream, STARTUP_TIMEOUT, self._stopping):
                self._kill()
                raise RuntimeError(
                    f"model did not become healthy within {STARTUP_TIMEOUT:.0f}s; see {log_path}"
                )
        except Exception:
            # A half-started model is unservable: leaving rank 0 alive would keep
            # `running()` True with `_loading` now cleared, so the NEXT tick would
            # probe it as a wedge and kill it — right answer, wrong reason, and
            # only after the settle window. Kill it here instead.
            self._kill()
            raise
        finally:
            self._loading.clear()
        self._started_at = time.monotonic()
        self._refresh_omp_window(path_for_omp)
        return True

    def _kill(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            shell, self._shell = self._shell, None
            mode, self._mode = self._mode, "single"
        # The peer's rank FIRST, and unconditionally: an evicted sharded model
        # must not leave rank 1 holding the ring on the peer, or the next start
        # finds the peer busy and the pair never re-forms. `pair.stop` is the one
        # definition of "kill both ranks", so it is what runs here.
        if mode == "shard" or shell is not None:
            from .pair import stop as stop_pair

            try:
                outcome = stop_pair(shell or Shell(self.cluster))
            except Exception:  # noqa: BLE001 - a dead peer must not block teardown
                pass
            else:
                if outcome.unknown:
                    # Teardown proceeds regardless (a dead peer must not block
                    # it), but the log must not imply the peer was cleaned: the
                    # next start's own `stop` is what refuses in this state.
                    log(f"warning: eviction could not confirm rank 1 stopped: {outcome.detail}")
        if process is None:
            return
        _stop_process(process)

    def evict(self) -> None:
        """Unload the model. Safe to call when nothing is running."""
        if self.running():
            self._kill()
            self._evictions += 1

    def stop(self) -> None:
        self._stopping.set()
        self._kill()

    def idle_loop(self, interval: float = 5.0) -> None:
        """Evict on a timer, and repair a collapsed model.

        Two jobs, both on the same slow tick: the model is unloaded after the
        idle period, and a live-but-unusable model is restarted — in single-Mac
        mode as well as sharded, because a frozen single-Mac model is just as
        unservable and nothing else would restart it.

        For a sharded pair the repair exists because a detached rank 1 does NOT
        rejoin a ring — measured: after killing rank 1 on a healthy pair,
        launching it again with `nohup` left the pair at "rank 1 is down"
        indefinitely, while a full restart reformed it in 13 s. The peer's NECP
        policy denies the connect from a process with no controlling session
        (`Shell.remote_detached`), so the only repair that works is tearing both
        ranks down and starting again.

        Restarting is gated on `running()`: a stopped model is supposed to be
        stopped, and only a model that is alive but unhealthy is a collapse.
        """
        while not self._stopping.wait(interval):
            # A load in progress is a user waiting for a model, so it is the
            # least idle thing this process can be doing. Without this, a
            # `/control start` that outlives the idle period is evicted midway:
            # `control._start` only `idle.touch()`es AFTER `start()` returns, so
            # the whole load counted as idle time and `evict()` killed it.
            if not self._loading.is_set() and self.idle.should_evict():
                self.evict()
                continue
            self._repair_if_collapsed()

    def _probe_cluster(self) -> Cluster:
        """The cluster the liveness probe must dial: the worker, not this proxy.

        `self.cluster.api_base` is this supervisor's own listener. A probe there
        is served by `handle_connection`, which wraps it in `idle.begin()` /
        `idle.end()`, so every 5 s tick re-armed the 300 s idle clock and a
        sharded model was never evicted. `api_port` is the one field `api_base`
        derives from, so re-targeting it needs no second HTTP helper and no
        signature change.
        """
        return replace(self.cluster, api_port=self.upstream)

    def _pair_usable(self) -> bool:
        """One liveness check against the upstream: healthy AND producing a token.

        The probe-and-decide seam of the repair, extracted so `_repair_if_collapsed`
        keeps its budget. It never touches `idle`, which is what makes a probe
        unable to keep the model alive.
        """
        from .pair import is_wedged

        return _healthy_once(self.upstream) and not is_wedged(
            self._probe_cluster(), probe_timeout=REPAIR_PROBE_TIMEOUT, expect_idle=True
        )

    def _refresh_omp_window(self, path: str) -> None:
        """Re-advertise omp's window for the model that just came up.

        `models.yml` is written by `use`, so a window derived from the prefill
        step was a SNAPSHOT: change `SHARDLY_PREFILL_STEP`, restart, and omp kept
        planning turns against the old ceiling while `ps` reported the new one.
        The supervisor is the component that actually started the model, so it is
        the one that knows the live step — refreshing here makes every start
        re-derive rather than trusting a file from a previous configuration.

        Never raises: a supervisor that died because omp's config was read-only
        would be a worse outcome than a stale window, and `write_omp_entry`
        already reports failure with a value.
        """
        from pathlib import Path

        from . import omp
        from .registry import load_registry

        try:
            entry = load_registry().get(Path(path).name)
            if entry is None:
                return
            if omp.write_omp_entry(entry, mode=self._mode):
                log(f"omp: window re-advertised for {entry.name} ({self._mode})")
        except Exception as exc:  # noqa: BLE001 - a stale window must not stop serving
            log(f"warning: could not re-advertise the omp window: {exc}")

    def _settling(self) -> bool:
        """Whether a load is still warming, making the liveness probe a lie.

        Two windows, because a load has two halves in this process:

        * `_loading` — `start()` is inside its waits. A `/control start` runs
          here with `in_flight` at 0, so the repair saw a live process, probed
          a completion the server could not answer yet, called it hung, and
          killed the load. On a model that takes longer than the 5 s idle tick
          to load, that restarted forever and never finished.
        * `LOAD_SETTLE` after `start()` returned — `/health` answers 200 before
          the weights can produce a token, so the instant a start succeeds is
          the worst moment to probe.

        This is not a mode gate: it protects single-Mac and sharded loads alike,
        and it expires. Past it, a model that still cannot produce a token is
        the wedge the repair exists for.
        """
        if self._loading.is_set():
            return True
        return bool(self._started_at) and time.monotonic() - self._started_at < LOAD_SETTLE

    def _repair_if_collapsed(self) -> None:
        """Restart a live-but-unusable model, in ANY mode. Never raises.

        Two failure shapes, and only the second is visible to `/health`:

        * **Collapsed** — rank 0 down or unhealthy. `_healthy_once` is False.
        * **Hung** — `/health` still answers 200 but no token can be produced,
          because rank 1 died or froze inside the generation collective. Rank 0
          is fine; it simply never returns. Measured on this pair: rank 1
          SIGSTOPped leaves `/health` at 200 while every completion hangs 30 s
          and returns nothing, and **nothing in the supervisor noticed** — the
          old check asked only `/health`, saw 200, and left the pair wedged
          until something else happened to restart it.

        The liveness probe is a one-token completion against `self.upstream`,
        which is the only honest question to ask a generation server.
        `expect_idle` is what makes it conclusive: `in_flight` is already
        checked below, so a probe that times out with no request in flight is
        hung, not queued.

        The lock is released across the probe (up to 10 s) so arriving client
        requests are not stalled behind it, then re-taken for the decision and
        held across the `in_flight` re-read AND the kill. A request that started
        during the probe is seen by the re-read and spared; one that starts
        afterwards blocks on `begin()` until the kill finishes, then replays
        through `start()` on the existing `handle_connection` contract.

        **The old `self._mode != "shard"` gate is gone.** It was introduced with
        the first repair for the sharded failure only, and it protected nothing:
        a wedged single-Mac model is exactly as unservable as a wedged pair, and
        the safety it might have stood in for is already in this body — `running()`
        keeps a deliberately-stopped model stopped, `in_flight` (twice) keeps a
        busy one alive, and `_pair_usable` probes the model itself, so a healthy
        single-Mac pair is spared by the same `expect_idle` probe that spares a
        healthy sharded one. Excluding single mode meant a single-Mac model that
        froze mid-generation stayed wedged until something else restarted it.
        """
        if self._settling():
            return
        if not self.running():
            # Three different facts hide behind `running()` being False, and only
            # one of them means "leave it alone":
            #
            #   * deliberately unloaded — `_kill` cleared `_process`
            #   * never started — same
            #   * CRASHED — the child exited on its own, so `_process` is still
            #     here and `poll()` returns a code
            #
            # The last is MLXS-6: a sharded pair that dies mid-prefill (ring
            # socket EBADF, then a Metal OOM) left rank 0 alive-but-exited, and
            # this early return treated that as a deliberate stop, so nothing
            # restarted it until an idle eviction happened to. Restarting is the
            # repair's whole job, so a crash is now repaired here; a crash loop
            # is bounded by `_settling`, which the next `start()` re-arms.
            if self._process is None:
                return
            if self._process.poll() is None:
                return  # alive after all; `running()` raced with the reaper
            log(f"supervisor: the model exited (code {self._process.poll()}); restarting")
            try:
                self._kill()
                self.start()
                self._repairs += 1
            except Exception:  # noqa: BLE001 - a repair must not kill the supervisor
                pass
            return
        with self.idle.lock:
            if self.idle.in_flight:
                return
        if self._pair_usable():
            return
        with self.idle.lock:
            if self.idle.in_flight:
                return
            try:
                self._kill()
            except Exception:  # noqa: BLE001 - a repair must not kill the supervisor
                pass
        try:
            self.start()
            self._repairs += 1
        except Exception:  # noqa: BLE001 - a repair must not kill the supervisor
            pass


def _resident_path() -> str:
    """Weights the supervisor should serve, in the order the user chose them.

    Three sources, most explicit first, because "whichever verified entry sorts
    first" was the old behaviour and it silently served the wrong model after an
    idle eviction — the registry is written name-sorted, so that was alphabetical,
    not the model `use` had just started.

    1. `defaults.json`'s `llm` entry, written by `use`.
    2. The omp provider block, for a `use` that predates the default being
       recorded.
    3. The only verified LLM on disk, when there is exactly one.
    """
    from . import kinds
    from .config import weights_dir
    from .registry import load_registry

    models = load_registry()
    chosen = kinds.default_name(kinds.DEFAULT_KIND)
    if chosen and chosen in models:
        return str(weights_dir(models[chosen].path or chosen))

    # 2. The omp provider block. This source is promised by the docstring above
    #    and was MISSING, which is how a stale `defaults.json` broke a working
    #    pair: a value written by an older release (`Qwen3-8B`, not in this
    #    registry) failed the `chosen in models` test above, the block was never
    #    consulted, and the failure surfaced as "no default recorded" — a
    #    sentence that sends the operator looking for a missing setting when the
    #    real state is "your default names a model you no longer have".
    from_provider = _model_named_in_omp()
    if from_provider and from_provider in models:
        return str(weights_dir(models[from_provider].path or from_provider))

    verified = [
        m for m in models.values() if m.verified and kinds.normalize(m.kind) == kinds.DEFAULT_KIND
    ]
    if len(verified) == 1:
        return str(weights_dir(verified[0].path or verified[0].name))
    if not verified:
        raise RuntimeError("no verified model — run: shardly test <name>")
    if chosen:
        raise RuntimeError(
            f"the recorded default {chosen!r} is not in the registry — run: shardly use <name>"
        )
    raise RuntimeError("several verified models and no default recorded — run: shardly use <name>")


def _model_named_in_omp() -> str:
    """The model omp's provider block names, when it names one of ours.

    `use` writes both `defaults.json` and this block. If only the block survives
    — a defaults file from an older release, a hand-edited registry — the block
    is still evidence of what the user chose, and is the docstring's source 2.
    """
    from .config import OMP_MODELS
    from .omp import _unquote_name

    try:
        text = OMP_MODELS.read_text(encoding="utf-8")
    except OSError:
        return ""
    if "name:" not in text:
        return ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("name:"):
            # `name: GLM-4.7-Flash-MLX-4bit (2 Macs, sharded)` -> the registry name.
            # Unquote BEFORE splitting the mode label: the writer quotes the whole
            # composed scalar when it is outside the plain whitelist, so splitting
            # first yields `"Foo:` and never matches — which made `_resident_path`
            # mis-resolve what to serve after an eviction.
            # No `.strip()` after the split: the label always begins with " (",
            # so everything before it IS the registry name.
            value = _unquote_name(stripped[len("name:") :].strip())
            return value.split(" (")[0]
    return ""


def _supervised_argv(
    cluster: Cluster, model_path: str, port: int, *, mode: str = "single"
) -> list[str]:
    """The server argv, re-pointed at the private port the supervisor forwards to.

    Built from `pair.rank0_command` so every serving decision — KV bits, prefill
    step, cache cap, template args, model path — stays in one place. Only the
    port differs... and the bind address, which is ALWAYS loopback here.

    `--host` is pinned rather than inherited for a security reason: the argv it
    is built from emits `config.API_HOST`, which an operator can export as
    `0.0.0.0` for a non-supervised LAN launch. The supervisor only ever forwards
    to `127.0.0.1:<port>` — it is the authenticated-in-nothing client port, not
    the model — so a supervised upstream has no reason to be reachable off this
    Mac. Without the pin, `SHARDLY_API_HOST=0.0.0.0` left over from an old setup would
    silently publish the unauthenticated `mlx_lm.server` on every interface.
    A non-supervised `shardly use` still honours `SHARDLY_API_HOST`; that is the
    user's explicit choice and is documented in `config.API_HOST`.

    A packed LookAtMyQuant checkpoint is not `mlx_lm.server` at all: it decodes in
    its own interpreter, so `pair.start`'s dispatch is mirrored here. Without this
    the proxy started `mlx_lm.server` over `.npz` weights, which survives as a
    hundred 503s with the real error buried in the supervised log. `serve_argv`
    takes the port directly, but not the host, so both are rewritten below.
    """
    from . import packed
    from .pair import rank0_command

    if packed.is_packed(model_path):
        argv = packed.serve_argv(cluster, model_path, port=port)
    else:
        argv = list(rank0_command(cluster, model_path, mode=mode))
    argv[argv.index("--port") + 1] = str(port)
    argv[argv.index("--host") + 1] = "127.0.0.1"
    return argv


def _resident_mode(path: str) -> str:
    """The serving mode the supervisor should start for `path`.

    Asked of `pair._serving_mode` rather than guessed, so the supervisor picks the
    same mode `use`/`serve` would for the same model — an autostarted pair that
    chose differently from a hand-started one would be a second policy. What it
    was NOT given is the decision `use` made: it resolved from the path alone, so
    `use --context 40000` (which makes a fitting model shard) still loaded single.
    The mode and window `use` recorded are the request now.

    Packed weights answer "single" outright: there is no peer ring to form, and a
    "shard" answer here would make `start` launch a rank 1 the runtime cannot
    join.
    """
    from . import kinds, packed
    from .pair import _serving_mode

    if packed.is_packed(path):
        return "single"
    mode, context = kinds.default_choice(kinds.DEFAULT_KIND)
    return _serving_mode(path, mode, context_tokens=context)


def _healthy_once(port: int, timeout: float = 5.0) -> bool:
    """One health probe, for the repair check (not the startup wait).

    Catches `api.TRANSPORT_ERRORS` rather than a hand-written tuple: this is
    reached from `_pair_usable` and `idle_loop`'s `_repair_if_collapsed`, neither
    of which wraps it, so a `BadStatusLine` from a malformed `/health` used to
    kill the repair thread outright.
    """
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as response:
            return response.status == 200
    except api.TRANSPORT_ERRORS:
        return False


def _await_health(port: int, timeout: float, stop: threading.Event) -> bool:
    """Poll the private port until the server reports healthy or time expires.

    The same catch set as `_healthy_once`; a malformed `/health` during `start()`
    must read as "did not become healthy", not raise out of the caller.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop.is_set():
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return True
        except api.TRANSPORT_ERRORS:
            pass
        time.sleep(0.5)
    return False


#: Methods that carry a body and therefore must say how long it is. Anything
#: else (GET, HEAD, DELETE without a payload) is read with no body at all.
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})

#: Hop-by-hop headers that must not be forwarded either way.
HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def forward(
    method: str, path: str, headers: dict[str, str], body: bytes, port: int, timeout: float = 3600.0
) -> tuple[int, list[tuple[str, str]], bytes]:
    """One request to the real server, read fully.

    Reading the response fully rather than streaming keeps this small and correct
    for both the JSON and the SSE paths: `mlx_lm.server` sends no Content-Length on
    SSE, so the body ends at EOF, which `http.client` already handles.

    Deliberately NOT wrapped in `api.TRANSPORT_ERRORS`: its only caller,
    `handle_connection`, already catches every exception and turns it into a
    well-formed 503 carrying `str(exc)`, so the cause is not lost. A second
    wrapper here would convert an infrastructure fault into an upstream-failure
    tuple at a layer nothing observes.
    """
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    send = {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}
    try:
        connection.request(method, path, body=body or None, headers=send)
        response = connection.getresponse()
        payload = response.read()
        response_headers = [
            (k, v) for k, v in response.getheaders() if k.lower() not in HOP_HEADERS
        ]
        return response.status, response_headers, payload
    finally:
        connection.close()


class RequestError(Exception):
    """A request this proxy refuses before it reaches the model.

    Carries the status to answer with, so `handle_connection` can say WHY in a
    well-formed JSON body instead of dropping the socket — an operator staring at
    a closed connection cannot tell an oversized body from a downed server.
    """

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def handle_connection(conn: socket.socket, supervisor: Supervisor) -> None:
    """Serve one client connection.

    The body is read in full before the server is started, because the client has
    already sent it: a cold start would otherwise drop the first request after
    every idle period, which is precisely the request a user is waiting for.

    The control path is checked FIRST, on the path alone, and returns — so no
    `/control` request of any method falls through to the proxy branch and is
    forwarded to the model; a non-POST answers 405. The control verb itself lives
    in `control.py`, which keeps this file's seam at proxy-vs-control rather than
    growing it with a second concern.

    `/health` is answered WITHOUT starting the model. This port is unauthenticated
    (`auth: none` in the client's provider block) and is polled by every liveness
    check, so a health read that loaded 15.7 GiB turned a monitor into a trigger:
    `shardly ps`, `doctor`, `api.healthy` and the repair probe each cold-started
    the model. The contract clients already rely on is:
    * child running — the upstream's own answer is passed through (200 healthy,
      its 503 otherwise), so a sharded pair with a dead rank 1 still reads 503;
    * nothing loaded — 503 with `{"error": {"message": ...}}` naming the state and
      the fix. A connection REFUSED means the supervisor is down; a 503 means it
      is up and holding no model, which is the idle state, not a fault.
    Health is also deliberately NOT wrapped in `idle.begin()/end()`: a poll is not
    use, and counting one would let a 5 s monitor keep the model resident forever.
    """
    try:
        request = _read_request(conn)
    except RequestError as exc:
        _write_response(
            conn,
            exc.status,
            [("Content-Type", "application/json")],
            json.dumps({"error": {"message": exc.message}}).encode("utf-8"),
        )
        return
    except OSError:
        return
    if request is None:
        return
    method, path, headers, body = request

    if control.is_control_request(path):
        try:
            status, payload = control.answer(supervisor, method, headers, body)
        except Exception as exc:  # noqa: BLE001 - a request must always get bytes
            status, payload = 503, {"error": str(exc)}
        _write_response(
            conn,
            status,
            [("Content-Type", "application/json")],
            json.dumps(payload).encode("utf-8"),
        )
        return

    if _is_metadata_request(path):
        _answer_metadata(conn, supervisor, method, path, headers, body)
        return

    supervisor.idle.begin()
    try:
        if not supervisor.running():
            supervisor.start()
        status, response_headers, payload = forward(
            method, path, headers, body, supervisor.upstream
        )
    except Exception as exc:  # noqa: BLE001 - a proxy must answer, not crash
        status, response_headers = 503, [("Content-Type", "application/json")]
        payload = (
            b'{"error": {"message": "model unavailable: '
            + str(exc).replace('"', "'").encode()[:200]
            + b'"}}'
        )
    finally:
        supervisor.idle.end()

    _write_response(conn, status, response_headers, payload)


#: Read-only metadata paths that must not load the model to answer.
#:
#: `/health` is polled by every liveness check, and `/v1/models` is asked by
#: `cli._served_model_name`, which `ps` reaches whenever ANY process is alive —
#: including the live-but-unhealthy state `ps` exists to diagnose. Exempting only
#: `/health` left that path cold-starting a 15.7 GiB load and then reporting
#: "unknown" after its 5 s timeout, which is the same bug the health exemption
#: fixed, one URL over. The finding named both paths.
_RESIDENT_METADATA_PATHS = ("/health", "/v1/models")


def _is_metadata_request(path: str) -> bool:
    """Whether this request addresses a path that must not load the model.

    Same shape as `control.is_control_request`: the query string is not part of
    the path, and a trailing slash still names the same resource.
    """
    return path.split("?", 1)[0].rstrip("/") in _RESIDENT_METADATA_PATHS


def _answer_metadata(
    conn: socket.socket,
    supervisor: Supervisor,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes,
) -> None:
    """Answer a read-only metadata path without ever starting the model.

    When a child is running its own answer is forwarded, because that is the only
    honest readiness signal: a sharded pair whose rank 1 died still has a live
    rank 0, and the upstream reports that as 503 — and `ps` needs the real model
    list, not an empty one. When nothing is loaded this answers 503 itself —
    never `start()`.

    The idle answer is a 503 rather than an empty 200 list because "no model is
    loaded" is the same fact for both paths, and a client that reads an empty
    model list cannot tell it from a broken server.
    """
    if supervisor.running():
        try:
            status, response_headers, payload = forward(
                method, path, headers, body, supervisor.upstream
            )
        except Exception as exc:  # noqa: BLE001 - a proxy must answer, not crash
            status, response_headers = 503, [("Content-Type", "application/json")]
            payload = json.dumps({"error": {"message": f"model unavailable: {exc}"}}).encode()
        _write_response(conn, status, response_headers, payload)
        return
    payload = json.dumps(
        {
            "error": {
                "message": "supervisor is up but no model is loaded; send a "
                "completion request to load it, or run: shardly use <name>"
            }
        }
    ).encode("utf-8")
    _write_response(conn, 503, [("Content-Type", "application/json")], payload)


def _read_request(conn: socket.socket):
    """Parse one HTTP/1.x request. Returns (method, path, headers, body) or None.

    Refuses an oversized or unparseable body with `RequestError` (413/400) BEFORE
    reading it, because this listener is unauthenticated: a `Content-Length` of
    2^63 with no bound made the supervisor read — and `body += chunk` re-copy —
    until the machine ran out of memory. `MAX_BODY_BYTES` is the bound and its
    derivation lives beside it.
    """
    conn.settimeout(30)
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(CHUNK)
        if not chunk:
            return None
        data += chunk
        if len(data) > 10 * 1024 * 1024:
            return None
    head, _, rest = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    if not lines or len(lines[0].split()) < 2:
        return None
    method, path = lines[0].split()[0], lines[0].split()[1]
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            key, _, value = line.partition(":")
            headers[key.strip()] = value.strip()

    raw_length = headers.get("Content-Length")
    if raw_length is None:
        if method.upper() in _BODY_METHODS:
            # No length and no chunked support: reading nothing would forward a
            # truncated body to the model as if it were complete, and reading
            # "until EOF" is precisely the unbounded read this bound forbids.
            raise RequestError(400, f"{method} requires a Content-Length header")
        length = 0
    else:
        try:
            length = int(raw_length)
        except ValueError:
            # A malformed length is a client bug, not a proxy bug: returning the
            # partially read request would forward a truncated body as complete.
            raise RequestError(400, f"malformed Content-Length: {raw_length!r}") from None
        if length < 0:
            raise RequestError(400, f"malformed Content-Length: {raw_length!r}")
    if length > MAX_BODY_BYTES:
        raise RequestError(
            413,
            f"request body is {length} bytes, over the {MAX_BODY_BYTES}-byte limit",
        )
    # A bytearray, extended in place: `body += chunk` reallocated and copied the
    # whole prefix per chunk, so a large legitimate prompt (and any body up to the
    # bound) cost O(n^2) bytes of copying at the exact moment the machine is busy.
    body = bytearray(rest[:length])
    while len(body) < length:
        chunk = conn.recv(min(CHUNK, length - len(body)))
        if not chunk:
            break
        body.extend(chunk)
    return method, path, headers, bytes(body)


def _write_response(
    conn: socket.socket, status: int, headers: list[tuple[str, str]], payload: bytes
) -> None:
    reason = {
        200: "OK",
        400: "Bad Request",
        401: "Unauthorized",
        403: "Forbidden",
        404: "Not Found",
        405: "Method Not Allowed",
        413: "Payload Too Large",
        500: "Internal Server Error",
        503: "Service Unavailable",
    }.get(status, "OK")
    lines = [f"HTTP/1.1 {status} {reason}"]
    for key, value in headers:
        lines.append(f"{key}: {value}")
    lines.append(f"Content-Length: {len(payload)}")
    lines.append("Connection: close")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    try:
        conn.sendall(head + payload)
    except OSError:
        pass


def _install_sigterm(supervisor: Supervisor) -> object | None:
    """Catch SIGTERM so launchd's stop runs the cleanup, not an abrupt exit.

    The handler does the minimum a signal handler may: set the event. That is
    enough here because the accept loop wakes every second (`settimeout(1.0)`),
    sees `_stopping`, and falls through to its `finally: supervisor.stop()`,
    which tears the model down. Python's default SIGTERM action exits without
    running `finally`, and `Shell.spawn`'s `start_new_session=True` puts the
    model outside launchd's process-group sweep, so the model was orphaned.

    Returns the handler it replaced, or None when nothing was installed: a
    `signal.signal` call is only legal on the main thread, and tests run
    `serve_forever` on a worker thread, where installing is neither possible nor
    needed (the caller sets `_stopping` itself).
    """
    if threading.current_thread() is not threading.main_thread():
        return None

    def _on_sigterm(_signum, _frame) -> None:
        supervisor._stopping.set()

    return signal.signal(signal.SIGTERM, _on_sigterm)


def serve_forever(
    supervisor: Supervisor,
    *,
    idle_seconds: float | None = None,
    host: str = "127.0.0.1",
) -> int:
    """Listen on the client port until interrupted, evicting on idle.

    A connection-per-thread server keeps a slow completion from blocking the
    eviction timer or a second editor's request. Requests are serialised by the
    model anyway; this only stops one client from starving the others of *liveness*.

    `host` is the CLIENT port's bind address, loopback by default. This endpoint
    carries no authentication (`auth: none` in a client's provider block), so a
    non-loopback value publishes the pair to every machine that can route to it:
    they can spend its GPU and read which model is resident. It is an explicit
    opt-in for that reason, and it does NOT move the supervised UPSTREAM, which
    stays pinned to loopback (`_supervised_argv`) because the supervisor is the
    only thing that should reach the raw server.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    port = supervisor.cluster.api_port
    listener.bind((host, port))
    listener.listen(64)
    listener.settimeout(1.0)

    if idle_seconds is not None:
        supervisor.idle.seconds = idle_seconds
    previous_sigterm = _install_sigterm(supervisor)
    threading.Thread(target=supervisor.idle_loop, daemon=True).start()
    shown = "[::1]" if ":" in host else host
    print(
        f"supervisor on http://{shown}:{port}/v1 "
        f"(model on :{supervisor.upstream}, unloads after "
        f"{supervisor.idle.seconds:.0f}s idle)",
        flush=True,
    )
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"warning: bound to {host} with NO authentication — any machine "
            f"that can reach this port can use the model",
            flush=True,
        )
    try:
        while not supervisor._stopping.is_set():
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle_connection, args=(conn, supervisor), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        listener.close()
        supervisor.stop()
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


def run(idle: float = 300.0, host: str = "127.0.0.1") -> int:
    """Serve until killed. `idle` of 0 or less means never unload."""
    return serve_forever(Supervisor(), idle_seconds=idle, host=host)


def main(argv: list[str] | None = None) -> int:
    """Entry point for `python -m shardly.supervisor`.

    Kept as a module entry point because launchd starts this as a long-lived
    daemon with a ProgramArguments list; routing it through the `shardly`
    console script would make the plist depend on PATH resolution, and a job
    that fails to launch is a silent autostart failure.

    Argument parsing is delegated to the shared App so there is one definition
    of the flag, not two.
    """
    from .cli import main as cli_main

    return cli_main(["supervisor"] + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
