"""Starting and stopping the two-rank pair.

Hard-won invariants, each from a failure this pair actually produced:

1. Both ranks get a **byte-identical** `--model`. `mlx_lm.server` compares only
   world size, so two different paths would serve two different sets of weights
   with HTTP 200 and no error anywhere.
2. Exactly one model is resident. Reloading in place needs the sum of both
   models' weights at once and OOMs the 16 GiB peer even after
   `mx.clear_cache()`.
3. Readiness means "a real completion came back", not "the port is open":
   `/health` is created before the model thread loads the weights.
4. Both ranks are started with the same ring hostfile, and rank 1 is launched
   **immediately** after rank 0 -- never after a wait for rank 0's port. In a
   2-rank ring rank 1 connects before it accepts (rank 0 does the reverse), and
   `mx.distributed.init` runs before the weights load, so rank 0 binds within
   seconds; a rank 1 that starts late burns its 5 connect attempts
   (`CONN_ATTEMPTS`, 1 s exponential) and reports ETIMEDOUT as if the cable
   were faulty. `MLX_RING_SOURCE_IPS` (libmlx's own name) pins the egress address
on both ranks;
   without it the kernel picks by route lookup and the SYN can leave on Wi-Fi.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


from . import api, config
from .config import (
    API_HOST,
    LAMQ_PY,
    ModePolicy,
    Cluster,
    CLUSTER_DEFAULT,
    HOME,
    RANK0_LOG,
    RANK1_LOG,
    SERVER_PATTERN,
    SRC_ROOT,
    TEMPLATE_ARGS,
    VENV_PY,
    capabilities,
    model_dir,
    model_type_of,
)
from .shell import (
    SHARDLY_WORKING_SET_PROBE,
    PROBE_BUDGETS,
    Shell,
    last_integer_line,
    log,
    run_shell_local,
    transport_answer,
)

#: Swap in use above which a load should be expected to fail on memory pressure
#: rather than on model size. Measured: an OOM at prefill with 93% of swap used,
#: on a model that then passed every gate once the swap was reclaimed.
SWAP_DANGER = 0.80

#: How the idle-eviction supervisor appears in `ps`. The pattern is matched
#: against argv, so it must name the module invocation, and both launchers use
#: one: the LaunchAgent runs `python -m shardly.supervisor --idle N`, the CLI
#: subcommand runs `python -m shardly.cli supervisor`. The dots are escaped so a
#: path cannot match -- unescaped, `.` is a wildcard and `vim
#: src/shardly/supervisor.py` read as a live supervisor, which made
#: `supervisor_running()` return True and silently turn `use`/`serve` into no-ops.
#:
#: The console script (`.venv/bin/shardly supervisor`) carries no `-m`, so the
#: second arm covers it. That arm REQUIRES a slash before `shardly`, because a
#: bare two-token match (`rg shardly supervisor`, `man shardly supervisor`)
#: would read as a live supervisor, and `find_leaks` treats a running server
#: beside one as an orphan that `kill_leaks` then kills. A PATH lookup always
#: yields a pathed argv0, so requiring the slash loses no real invocation.
SUPERVISOR_PATTERN = (
    r"(^|[ /])-m +(shardly\.supervisor|shardly\.cli +supervisor)( |$)"
    r"|(^|[ /])[^ ]*/shardly +supervisor( |$)"
)

#: KV-cache quantization, passed to the server shim. 8-bit roughly halves KV
#: memory and leaves attention quality effectively unchanged in practice; 4-bit
#: doubles it again but is not yet measured for quality on these models.
KV_BITS = 8

#: Start quantizing at the first token. Upstream defaults to 5000, which lets the
#: cache grow in fp32 first -- the allocation that actually overflows. 0 spends the
#: saving from the beginning.
QUANTIZED_KV_START = 0


#: Fraction of this machine's Metal working set a model may occupy when served
#: on one Mac. Measured: a 7.74 GiB model at 44% of the 24 GiB Pro's working set
#: decoded at 11.3 tok/s, so this leaves real KV headroom rather than scraping by.
SINGLE_RANK_BUDGET = 0.75

#: Fraction of a rank's working set the sharded half may occupy. Measured: a
#: 15.7 GiB model at 7.85 GiB/rank loaded and then died on its first generation
#: with a Metal `Insufficient Memory` command-buffer failure, while a 7.7 GiB
#: model at 3.87 GiB/rank ran fine. This was a bare 0.55 inside
#: `models._gate_memory`; it lives here because `discover` needs the same number
#: to decide whether a split is feasible at all.
SHARD_RANK_BUDGET = 0.55

#: How long a shard start may take before it is called a failure, in seconds.
#: Measured cold load for a 15.7 GiB model on this pair is ~60 s, so this is
#: several times the observed figure rather than a tight bound.
READY_TIMEOUT = 420.0

#: Upstream defaults `--max-tokens` to 512, which truncates a coding turn
#: mid-edit and shows up as `finish_reason: "length"`. In distributed mode the
#: batch trimming path never runs, so `--prompt-cache-size` (entry count) is the
#: only cache control that applies.
#:
#: Four entries, not one. A resident prefix is worth 140x: measured on
#: Qwen3-4B-OBL-262k, a 15k-token prompt costs 37.9 s cold and 0.27 s warm. With
#: a single slot, a second omp session (or any `mlx run`) evicts the conversation
#: already in progress, and the user pays the whole prefill again. The byte cap
#: below remains the real memory budget, so entries are evicted by size.
MAX_TOKENS = "8192"
PROMPT_CACHE_ENTRIES = "4"

#: Hard cap on total prompt-cache bytes. The entry count alone is not a memory
#: budget: four 26k-token caches at 8-bit KV is ~5.6 GiB, which exceeds the 5.3 GiB
#: of headroom this Mac has after the weights, and Metal then fails mid-prefill
#: with "Insufficient Memory". 3 GiB leaves room for activations.
PROMPT_CACHE_BYTES = str(3 * 1024**3)

#: Tokens per prefill step. Upstream defaults to 2048, and with it the same 52k
#: prompt OOM'd at exactly 26,624 tokens (13 x 2048) whether the KV cache was fp16
#: or 8-bit — so the binding constraint was transient attention memory per step,
#: not the cache. Measured ceiling on this Mac for that prompt: 26,624 at 2048,
#: >34,816 at 512, and 52,190 (the whole thing, zero OOM) at 256.
#:
#: Sharded, 256 is still not enough on the 16 GiB peer: every death lands on a
#: multiple of the step — 30,208 (118 x 256), 32,512 (127 x 256), 20,224
#: (79 x 256) — which is the same signature, one step larger. Halving it raises
#: the ceiling measurably: the 40,030-token prompt that OOM'd at every 256 setting
#: completed at 128 with zero OOM. It does not remove the wall — 46,026 still OOM'd,
#: at 36,992 (289 x 128) — so 128 is a larger window, not an unbounded one.
#: Overridable because the right value depends on the model and the pair:
#:   SHARDLY_PREFILL_STEP=128 shardly serve MODEL
PREFILL_STEP_SIZE = config._env("PREFILL_STEP", "256").strip() or "256"


@dataclass
class StartResult:
    """Outcome of a start attempt, with enough detail to explain a failure."""

    ok: bool
    detail: str = ""
    seconds: float = 0.0


@dataclass(frozen=True)
class KillResult:
    """What `peer_kill` could establish about the peer's rank 1.

    Three outcomes, because two conflate the interesting one: `Shell.peer_running`
    is False both when nothing matches AND when the peer's agent cannot answer,
    so a bare bool cannot tell "gone" from "I could not ask". `unknown` is that
    third state, and it is never success — reporting an unreachable agent as a
    kill leaves a live rank 1 behind and the next start binds a second ring.
    """

    #: The process is confirmed gone afterwards (killed, or already absent).
    gone: bool
    detail: str = ""
    #: True when the peer's agent never answered; `gone` is then False.
    unknown: bool = False


def stop(shell: Shell | None = None) -> KillResult:
    """Kill both ranks; report what could be confirmed about the peer's rank 1.

    Idempotent: a stopped pair is not an error, so no peer configured, nothing
    running and a confirmed kill all yield `gone=True`.

    The peer half is `peer_kill`, not a bare `shell.peer_kill()`: the transport
    call returns None without verifying anything, so a stop against an
    unreachable peer's agent used to report "done" while a live rank 1 kept
    holding the ring. `KillResult.unknown` is what a caller acts on — `start`
    refuses, `cmd_stop` says so.
    """
    shell = shell or Shell()
    shell.local(["pkill", "-9", "-f", SERVER_PATTERN])
    result = peer_kill(shell)
    time.sleep(1.0)
    return result


def _stop_refusal(stopped: KillResult, mode: str, cluster: Cluster) -> str:
    """Why this start must not proceed over `stopped`, or "" when it may.

    Two ways a peer rank 1 blocks a start, and only one was ever checked. The
    other is worse, because it is not a gap in knowledge but a fact:

    * **Unconfirmed** (`unknown`) — the agent never answered. A survivor is
      possible, so a start that joins the ring refuses rather than binding a
      second one.
    * **Confirmed live** (`gone` False, `unknown` False) — the peer answered and
      its rank 1 survived SIGKILL. Starting now binds a second ring against a
      process we know is there; the ring-port check cannot see it, because that
      port is on this Mac.

    Both only matter to `_may_hold_a_ring` modes. A single-Mac start launches no
    peer process and joins no ring, so neither can conflict with it.
    """
    if stopped.gone or not _may_hold_a_ring(mode):
        return ""
    if stopped.unknown:
        return _unconfirmed_stop_detail(stopped, cluster)
    return _surviving_rank1_detail(stopped, cluster)


def _unconfirmed_stop_detail(result: KillResult, cluster: Cluster | None = None) -> str:
    """The refusal a caller returns when it could not confirm rank 1 is gone.

    Naming the fix matters: "could not stop the peer" on its own reads as a
    broken cable, and the two real causes (no agent token on the peer, an agent
    that is down) both have a one-line check.

    `cluster` is taken rather than read from `CLUSTER_DEFAULT`, so the message
    names the peer the caller is actually using — it used to name the default
    one even when the start was against another cluster.
    """
    peer = (cluster or CLUSTER_DEFAULT).peer or "<peer>"
    return (
        f"could not confirm rank 1 stopped: {result.detail}. Starting now could "
        f"bind a second ring. Check the peer with `ssh {peer} "
        f"pgrep -fl mlx_lm.server`, or make the peer agent answer "
        f"(`shardly agent status`)."
    )


def _surviving_rank1_detail(result: KillResult, cluster: Cluster | None = None) -> str:
    """The refusal for a peer rank 1 CONFIRMED to have outlived SIGKILL.

    Distinct from `_unconfirmed_stop_detail` on purpose: there is nothing to
    check. The peer answered, so "make the agent answer" is not the fix — the
    process has to go, by hand.
    """
    peer = (cluster or CLUSTER_DEFAULT).peer or "<peer>"
    return (
        f"rank 1 is still running on the peer ({result.detail}). Starting now "
        f"would bind a second ring against a live rank 1. Kill it first with "
        f"`ssh {peer} pkill -9 -f mlx_lm.server`, then retry."
    )


#: How rank 1 is asked about itself: one command, two places it runs.
#:
#: This used to be ssh-only, on the argument that four questions did not justify
#: a daemon. That argument was superseded for the READ path (see
#: docs/plans/2026-11-29-node-agent-plan.md): the peer answers through its agent,
#: and `Shell.probe` is the transport. The same command text runs locally, so a
#: process on either Mac reports state the same way, and `peer_state` never
#: ssh-es back to rank 0.
#:
#: What the original note got right is unchanged: the missing piece was
#: SUPERVISION, not an interface. Nothing restarted a dead rank 1 because
#: `pair.start` held it in an ssh session whose exit leaves an orphan NECP then
#: blocks (see `Shell.remote_detached`), and the mutating verbs
#: (`peer_kill`, `peer_start`) still go over ssh for that reason.
def _state_command(pid: str) -> str:
    """The shell text that reports what the server `pid` is doing here.

    One string, not two: the local probe and the peer's agent must describe the
    same process the same way, or `local_state` and `peer_state` disagree about
    the same Mac.

    The pid is chosen by the caller (`_local_server_pids`, the comm-filtered
    probe), not by this command. It used to hold `pgrep -f SERVER_PATTERN | head
    -1`, which selected the ssh child that holds rank 1 open — its argv carries
    the remote `mlx_lm.server` — and reported that ssh client as this Mac's
    server, with the peer's `--model`.
    """
    return (
        'echo "running=yes"; '
        f"echo {shlex.quote(f'pid={pid}')}; "
        f'echo "model=$(ps -o args= -p {shlex.quote(pid)} | tr " " "\\n" '
        '| grep -A1 -- "--model" | tail -1)"'
    )


def _parse_state(out: str) -> dict:
    """`running=/pid=/model=` lines to the state dict every caller expects."""
    state: dict = {"running": False, "pid": "", "model": ""}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        if key == "running":
            state["running"] = value == "yes"
        elif key in ("pid", "model"):
            state[key] = value
    return state


def local_state(shell: Shell | None = None) -> dict:
    """This machine's rank 1: running, pid, model.

    The same shape `peer_state` gets from the peer's agent, run here. Before
    this, every probe in the package was remote-only, so code running *on* the
    peer had no way to ask about itself without ssh-ing back to rank 0.

    The pid comes from `_local_server_pids`, the one comm-filtered probe: a bare
    `pgrep` here reported the ssh holder as a server (A12). No python process
    means an idle machine, reported as absence rather than an error.
    """
    shell = shell or Shell()
    pids = _local_server_pids(shell, stamps=False)
    if not pids:
        return _parse_state("running=no")
    result = run_shell_local(shell, _state_command(str(pids[0][0])), timeout=PROBE_BUDGETS["state"])
    return _parse_state(result.stdout or "")


def peer_state(shell: Shell | None = None) -> dict:
    """The peer's rank 1 as it reports itself: running, pid, model.

    One request, because every caller wants all of it at once. The read path is
    the agent and only the agent: no ssh fallback, because a silent fallback
    would keep the very transport this seam exists to retire. An agent that
    cannot answer yields the "nothing running" shape, which is the safe reading
    of an unanswerable question — the same value an idle peer reports.
    """
    answer = transport_answer(shell or Shell(), "state")
    if answer is None:
        return _parse_state("")
    return {
        "running": bool(answer.get("running", False)),
        "pid": str(answer.get("pid", "")),
        "model": str(answer.get("model", "")),
    }


def _peer_rank1_running(shell: object) -> bool | None:
    """Whether the peer has a matching process, or None when it cannot be asked.

    The tri-state form of `Shell.peer_running`, which collapses "nothing there"
    and "the agent did not answer" into False (a deliberate choice for the READ
    callers; see its docstring). A caller asking "did I kill it" needs the third
    state, so it asks the same `processes` question and keeps the None.

    A shell with no `probe` at all has no agent transport; such a double can
    only answer yes/no, so its `peer_running` is used as-is. Every real shell has
    `probe`, so the tri-state is what production gets.
    """
    if getattr(shell, "probe", None) is None:
        running = getattr(shell, "peer_running", None)
        return None if running is None else bool(running())
    answer = transport_answer(shell, "processes", pattern=SERVER_PATTERN)
    if answer is None:
        return None
    return bool(answer.get("running", False))


def peer_kill(shell: Shell | None = None) -> KillResult:
    """Kill rank 1 on the peer; report gone, still-running, or undeterminable.

    Verified rather than assumed: `pkill` exits 0 for "matched and signalled",
    which is not the same as "dead", and a rank 0 restart against a surviving
    rank 1 binds a second ring.

    An agent that cannot answer is **not** reported as success. `peer_running`
    is False there too, so trusting it made an unreachable peer look killed in
    the same instant the kill was sent — while its rank 1, if it had one, kept
    holding a ring socket. `KillResult.unknown` carries that outcome so the
    caller can retry over ssh or refuse to start, instead of racing a live peer.
    """
    shell = shell or Shell()
    cluster = getattr(shell, "cluster", None)
    if cluster is not None and not getattr(cluster, "peer_configured", False):
        return KillResult(True, "no peer configured: nothing to kill")

    shell.peer_kill()
    for _ in range(10):
        running = _peer_rank1_running(shell)
        if running is None:
            return KillResult(
                False,
                "peer agent did not answer: cannot confirm rank 1 is gone",
                unknown=True,
            )
        if not running:
            return KillResult(True, "rank 1 is gone")
        time.sleep(0.5)
    shell.remote(f"pkill -9 -f {shlex.quote(SERVER_PATTERN)} 2>/dev/null || true", timeout=30)
    running = _peer_rank1_running(shell)
    if running is None:
        return KillResult(
            False, "peer agent did not answer after SIGKILL: state unknown", unknown=True
        )
    if running:
        return KillResult(False, "rank 1 still running after SIGKILL")
    return KillResult(True, "rank 1 is gone")


def _may_hold_a_ring(mode: str) -> bool:
    """Whether an unconfirmed peer could be holding the ring this start needs.

    `KillResult.unknown` means "the peer's agent did not answer", which is only a
    reason to refuse a start when the peer could be holding a rank 1.

    Only `mode == "shard"` makes the peer's rank 1 matter: that is the one mode
    where this process launches rank 1 and forms a ring, so a survivor would meet
    the new one there and bind a second ring. A single-Mac start never launches a
    peer process and never joins a ring, so an unreachable peer cannot conflict
    with it — and refusing there made a supported install (`SHARDLY_PEER` set, agent
    never adopted) unable to start any model at all. A stale local holder is
    still caught by the ring-port check that follows.
    """
    return mode == "shard"


def peer_start(
    shell: Shell | None = None, *, model_path: str = "", mode: str = "shard"
) -> StartResult:
    """Start rank 1 on the peer as a detached process, and confirm it is alive.

    Ownership is the difference from `start`: `start` holds rank 1 inside an ssh
    session this process keeps open, which is right for a foreground `serve` and
    wrong for a supervisor whose own lifetime is unrelated to the pair's.

    That ssh session is not a convenience. `Shell.remote_detached` documents the
    measurement: a rank 1 orphaned (ppid 1, no controlling session) has every
    connect denied by the peer's NECP policy engine, `errno=65 EHOSTUNREACH`, and
    the pair never forms. So a detached rank 1 is expected NOT to join a ring —
    this verb exists for the cases that do not need a ring (restarting rank 1 so
    its process exists after an eviction, `peer_kill`, diagnostics), and the ring
    case still goes through `start`.

    `StartResult` matches `start`, so callers have one shape.
    """
    shell = shell or Shell()
    started = time.time()
    if not model_path:
        return StartResult(False, "peer_start needs a model path", 0.0)
    if shell.peer_running():
        return StartResult(True, "rank 1 already running", 0.0)

    command = rank1_command(shell.cluster, model_path, mode=mode)
    launched = shell.remote(
        f"mkdir -p $(dirname {shlex.quote(RANK1_LOG)}); "
        f"nohup {command} > {shlex.quote(RANK1_LOG)} 2>&1 & echo started",
        timeout=60,
    )
    if launched.returncode != 0:
        return StartResult(
            False,
            f"could not launch rank 1 on the peer: "
            f"{(launched.stderr or launched.stdout or '').strip()[:200]}",
            time.time() - started,
        )
    # "Started" is not "joined": the process can exit within a second on a bad
    # path or a missing model, and reporting that as success is the failure this
    # whole verb exists to avoid.
    for _ in range(30):
        if shell.peer_running():
            return StartResult(True, "rank 1 running", time.time() - started)
        time.sleep(1.0)
    return StartResult(
        False,
        "rank 1 exited immediately; its output is in the ssh session's log, not "
        "on the peer — see the peer's own process list with `shardly ps`",
        time.time() - started,
    )


def local_working_set() -> int:
    """This machine's Metal ceiling in bytes, or 0 when MLX is unavailable.

    Two paths, because the CLI no longer necessarily runs on an MLX interpreter.
    Installed as a `uv tool`, the CLI lives in an isolated env with no `mlx` at
    all, so the in-process import fails and this used to return 0 silently. A
    zero ceiling makes `_gate_memory` reject *every* model as too large, which
    looks like a model problem rather than a packaging one.

    The in-process import is still tried first: when the CLI happens to run on
    venv312 (as tests and the old launcher did) it is exact and free. Otherwise
    the probe is re-run under the interpreter that will actually serve the model,
    which is the same interpreter `rank0_command` launches.

    The interpreter is read from config rather than passed in: it must be the
    one `rank0_command` launches, and a parameter would let a caller silently
    probe a different environment than the one that serves.
    """
    try:
        import mlx.core as mx

        return int(mx.device_info()["max_recommended_working_set_size"])
    except Exception:  # noqa: BLE001 - a probe must not crash the CLI
        pass

    if not VENV_PY.is_file():
        return 0
    # The one probe text and the one parser, shared with `models.peer_working_set`:
    # both sides of the pair must measure the ceiling the same way.
    result = run_shell_local(
        Shell(),
        f"{shlex.quote(str(VENV_PY))} -",
        timeout=PROBE_BUDGETS["memory"],
        stdin=SHARDLY_WORKING_SET_PROBE,
    )
    return last_integer_line(result.stdout)


#: Units `vm.swapusage` may report in. A ratio is unit-free, so parsing the unit
#: matters only for correctness of the conversion, not for the answer.
_SWAP_UNIT_BYTES = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}


def _swap_bytes(raw: str) -> tuple[float, str | None] | None:
    """`'6897.00M'` -> (bytes, "M"); a bare number -> (bytes, None).

    The unit is returned as well as applied because a ratio is only meaningful
    when BOTH fields use the same one. Multiplying a bare number through as bytes
    beside a mebibyte field yielded ~1e-7, and every consumer reads that as
    "idle" -- C15's exact failure reintroduced by the parser meant to fix it.

    `float()` accepts exponent notation (`1.5032e+10`), and the pattern must too:
    a truncated mantissa beside an untruncated one silently produced ~1e-11.

    Thousands separators are stripped before parsing, not ignored. A digit-and-dot
    pattern stops at the comma, so `4,000.00M` captured as `4` -- beside
    `2,000.00M` captured as `2` that is a ratio of 0.5 for a machine at 0.5
    genuinely, but `2,048.00M` / `1,700.00M` (truth 0.83) also read 0.5: every
    digit group truncated to its first digit, which turns a dangerous machine
    into an idle one.
    """
    match = re.fullmatch(
        r"\s*([\d.]+(?:[eE][+-]?\d+)?)\s*([KMGT])?\s*",
        raw.replace(",", ""),
    )
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if not math.isfinite(value):
        # `1e400` overflows to inf, and `inf / 100` reads 0.0 while `inf / inf`
        # reads nan -- both under the danger line, i.e. fail-open. No real
        # `vm.swapusage` field is non-finite, so this is unreadable.
        return None
    unit = match.group(2)
    return value * _SWAP_UNIT_BYTES[unit] if unit else value, unit


def swap_used_fraction() -> float | None:
    """Fraction of this machine's swap in use, or None when it cannot be parsed.

    A load that would fit Metal's working set can still fail when the machine is
    already deep in swap: Metal then reports "Insufficient Memory" from a command
    buffer at prefill, which looks exactly like a model too large to run. It is
    not - it is other processes' memory having been paged out and never released.
    Observed here: a 140k-token prefill OOM'd at 47k while swap sat at 14.3 of
    15.4 GB; the same model loaded and passed every gate after the swap was
    reclaimed.

    0.0 means MEASURED AND IDLE. The two used to be the same value, which is how
    a unit change in `vm.swapusage` (`M` today, `G` or bare bytes after a macOS
    update) made an unreadable machine look safe: every consumer reads 0.0 as
    "no pressure", so the whole swap-safety policy was silently disabled. A
    division can never produce None, so that is the honest failure channel.

    A `sysctl` that cannot run at all still answers 0.0: the probe is an
    optimisation, and a machine without sysctl is not a machine in swap danger.
    Only "real output that parsed to nothing" is ambiguous.
    """
    try:
        out = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return 0.0
    # `[\d,.]+` so a grouped number arrives whole; `_swap_bytes` strips the
    # separators. A pattern that stopped at the comma truncated every number to
    # its leading digit, which read a dangerous machine as idle.
    raw = re.findall(r"(?:total|used)\s*=\s*([\d,.]+(?:[eE][+-]?\d+)?\s*[KMGT]?)", out)
    if len(raw) < 2:
        return None
    first, second = _swap_bytes(raw[0]), _swap_bytes(raw[1])
    if first is None or second is None:
        return None
    (total, total_unit), (used, used_unit) = first, second
    # Units must be commensurable. One bare beside one suffixed means the field
    # is missing, not that it is bytes: dividing those gives a number near zero,
    # which reads as "no pressure" and disables the policy (C15 itself).
    if total_unit != used_unit:
        return None
    if total <= 0:
        # A Mac with no swapfile yet -- every machine until `dynamic_pager`
        # creates its first one after boot -- reports exactly
        # `total = 0.00M used = 0.00M free = 0.00M`. That is the measured-and-idle
        # state, not an unreadable one: answering unmeasurable here would halve
        # the advertised window and warn on every load for the first minutes after
        # every reboot. Zero total with something used is impossible arithmetic,
        # so that case is the unmeasurable one.
        return 0.0 if used <= 0 else None
    return used / total


def swap_pressure() -> float:
    """`swap_used_fraction` for the policy comparisons: unparseable reads at the line.

    AT the line, not over it: every consumer tests `>= SWAP_DANGER`, so this
    halves the advertised window and warns before a load, but no gate refuses to
    start. A format nobody has seen degrades to "conservative and loud", never to
    "shardly will not run".
    """
    measured = swap_used_fraction()
    return SWAP_DANGER if measured is None else measured


def swap_text(measured: float | None) -> str:
    """A reading for a message, or the word for one that could not be read."""
    return "unmeasurable" if measured is None else f"{measured:.0%}"


def _warn_swap(measured: float | None) -> None:
    """Say so when a load is about to run under swap pressure.

    Takes the READING, not the pressure: an unparseable probe must still be
    loud (`swap_pressure` puts it at the line), but rendering that fallback as a
    percentage would print "80% of swap in use" for a machine nobody measured.
    """
    if measured is not None and measured < SWAP_DANGER:
        return
    log(
        f"warning: swap in use: {swap_text(measured)} — a load may fail with "
        f"'Insufficient Memory' for reasons unrelated to model size. "
        f"Free memory first (close apps, then: sudo purge)."
    )


def sum_weight_bytes(
    model_path: str | os.PathLike,
    *,
    suffixes: tuple[str, ...] = (".safetensors",),
    names: tuple[str, ...] = (),
    recursive: bool = True,
) -> int:
    """Total size of the files under `model_path` matching a weight rule.

    The one walk behind both weight probes: `weights_bytes` (recursive
    `*.safetensors`) and `packed.weights_bytes` (a flat `.npz`/extra-globs scan).
    Two rules, one error policy.

    A per-entry `OSError` skips THAT entry and keeps the rest of the total. It
    used to zero the whole sum, so a dangling symlink or one unreadable file made
    a 12 GB checkpoint report 0 bytes — which the serving-mode decision reads as
    "fits trivially" and plans onto one Mac. Skipped entries are counted and
    warned about, because the number returned is then a lower bound, and the
    operator is the only one who can act on that. A root that cannot be walked
    at all sums nothing and returns 0: "there are no weights here", not an error.
    """
    root = Path(model_path)
    total = 0
    skipped = 0
    try:
        entries = root.rglob("*") if recursive else root.iterdir()
        for entry in entries:
            if entry.suffix not in suffixes and entry.name not in names:
                continue
            try:
                total += entry.stat().st_size
            except OSError:
                skipped += 1
    except OSError:
        pass
    if skipped:
        log(
            f"warning: {skipped} unreadable weight file(s) under {root} skipped; "
            f"its size is a lower bound ({total} bytes readable)"
        )
    return total


def weights_bytes(model_path: str) -> int:
    """Total size of a model's weights, or 0 when unreadable.

    Recursive on purpose. Three layouts put weights below the top level:
    `transformer/0.safetensors` in an mflux image pack, `mlx-4bit/` in a tiered
    repo, and `steering.safetensors` beside `.npz` members in a packed
    checkpoint. A top-level scan reports all three as 0 bytes, which inverts
    "does not fit" into "fits trivially" and silently corrupts the serving-mode
    decision.

    Packed checkpoints are asked separately because their real weights are
    `.npz`, which no safetensors glob sees. Both go through `sum_weight_bytes`,
    so neither can zero the total over one bad entry.
    """
    from . import packed

    if packed.is_packed(model_path):
        return packed.weights_bytes(model_path)

    return sum_weight_bytes(model_path)


def fits_one_mac(model_path: str) -> bool:
    """Can this machine hold the whole model with room for KV cache?

    Sharding is not free: measured 9.75 tok/s across both Macs against 11.3 on
    this one alone, because every rank waits on the other per token. So shard
    only when a model genuinely does not fit here.
    """
    return bool(fit_report(model_path)["fits"])


def fit_report(model_path: str, *, working_set: int | None = None) -> dict:
    """The single/shard decision, with the numbers behind it.

    `fits_one_mac` answers yes/no; this answers "and how close?". The budget is
    `working_set * SINGLE_RANK_BUDGET`, and every caller that computed it inline
    (a quantisation task, a catalog classifier) could disagree with this one
    after a constant change. One helper, so they cannot.

    `working_set` lets a caller that classifies many models hoist the probe: it
    is one subprocess, and `list` would otherwise pay for it per model.
    """
    weights = weights_bytes(model_path)
    working_set = working_set if working_set is not None else local_working_set()
    budget = int(working_set * SINGLE_RANK_BUDGET) if working_set else 0
    return {
        "weights_gib": weights / 2**30,
        "budget_gib": budget / 2**30,
        "fits": bool(weights and budget and weights <= budget),
        "headroom_gib": (budget - weights) / 2**30 if budget else 0.0,
    }


#: How a model would actually be served. One vocabulary for `list`'s PLAN column,
#: `ps`'s observed column, and the launcher's `--pipeline` decision, so the three
#: cannot describe the same model three different ways.
#:
#: `single` is one Mac (fastest measured: 11.3 tok/s against 9.75 sharded).
#: `pipeline` and `tensor` are both sharded; pipeline is the difference between
#: 45.3 and 12.1 tok/s on this pair, and only 9 of 125 architectures implement it.
#: `unsupported` means the model does not fit here and the architecture cannot be
#: split at all, so no command would serve it.
#: `no-peer` means it would shard fine but no second Mac is configured, so the
#: plan is one environment variable away rather than impossible.
SERVE_SINGLE = "single"
SERVE_PIPELINE = "pipeline"
SERVE_TENSOR = "tensor"
SERVE_UNSUPPORTED = "unsupported"
SERVE_NO_PEER = "no-peer"

#: The three spellings that mean "this model is split across ranks".
#:
#: `serve_plan`/`_serving_mode` return the pipeline or tensor variant, while
#: `"shard"` is the older request spelling they normalize from. One member set so
#: the launcher, the budget and the gate cannot disagree about what is sharded.
SHARDED_MODES = frozenset({"shard", SERVE_PIPELINE, SERVE_TENSOR})


def is_sharded(mode: str) -> bool:
    """Whether `mode` splits the model across ranks.

    Three spellings: `serve_plan`/`_serving_mode` return the pipeline or tensor
    variant, while `"shard"` is the older request spelling they normalize from.
    """
    return mode in SHARDED_MODES


def _pipeline_override() -> bool | None:
    """`SHARDLY_FORCE_PIPELINE=0|1` as an explicit answer, else None.

    Only `task bench:pipeline` sets it: that comparison must run both arms on one
    model, including the arm the architecture check would refuse.
    """
    forced = config._env("FORCE_PIPELINE").strip()
    return (forced == "1") if forced in ("0", "1") else None


def plan_from_facts(facts: dict, *, fits: bool, peer: bool = True) -> str:
    """The serve plan from an architecture's capability facts and the fit answer.

    Pure, so `list` classifies a whole table from ONE capability probe instead of
    forking one per model. `facts` is a `config.capabilities` row (`found`,
    `shard_owner`, `has_pipeline`).

    `fits` means "this Mac can hold the whole model", which is `fit_report`. It
    is checked first because one Mac is always the fastest configuration and the
    architecture's capabilities are then irrelevant.

    `peer` is whether a second Mac is configured. A model that does not fit here
    and would shard fine is `no-peer`, not `unsupported`: one of those is fixed
    by setting `SHARDLY_PEER`, and reporting them the same way would tell a
    single-Mac user their model is impossible when it is not.
    """
    if fits:
        return SERVE_SINGLE
    if not facts.get("found"):
        return SERVE_UNSUPPORTED
    forced = _pipeline_override()
    has_pipeline = forced if forced is not None else bool(facts.get("has_pipeline"))
    if not (has_pipeline or facts.get("shard_owner")):
        return SERVE_UNSUPPORTED
    if not peer:
        return SERVE_NO_PEER
    return SERVE_PIPELINE if has_pipeline else SERVE_TENSOR


def serve_plan(
    model_path: str,
    *,
    mode: str = "",
    context_tokens: int | None = None,
    facts: dict | None = None,
    peer: bool | None = None,
) -> str:
    """How `use`/`serve` would serve this model, given an optional forced mode.

    The single source of truth for `list`'s PLAN column and the expected half of
    `ps`: both ask "what would starting this do?", and the launcher answers it
    with the same two inputs — `_serving_mode`, then whether the architecture
    implements `pipeline()` (via `plan_from_facts`, which also owns the
    `SHARDLY_FORCE_PIPELINE` override).

    `facts` lets a caller that already holds a `capability_table` row skip the
    probe; `list` passes one per model from a single bulk probe. `peer` defaults
    to the configured cluster, and is a parameter so a test can ask the question
    without a machine.
    """
    resolved = _serving_mode(model_path, mode, context_tokens=context_tokens)
    if resolved == "single":
        # No probe needed: one Mac is one Mac whatever the architecture can do.
        return SERVE_SINGLE
    if facts is None:
        facts = capabilities(model_type_of(model_path), VENV_PY)
    if peer is None:
        peer = CLUSTER_DEFAULT.peer_configured
    return plan_from_facts(facts, fits=False, peer=peer)


def serve_plans(entries: dict) -> dict[str, str]:
    """Serve plan for each registry entry, from ONE capability probe.

    `serve_plan` per entry would fork twice each (the capability probe and the
    Metal ceiling), so both machine constants are read once and handed to the pure
    `plan_from_facts`. `list` is the caller; the decision itself stays in this
    module so the table, `ps` and the launcher share one answer.

    Paths come from `config.entry_path`, not `model_dir(name)`: a model pulled
    into an external store has no weights under its derived directory, and every
    such model would otherwise report "single" for the wrong reason.
    """
    from .config import capability_table, entry_path, model_type_of

    try:
        table = capability_table(VENV_PY)
    except Exception:  # noqa: BLE001 - a missing interpreter is `doctor`'s job
        table = {}
    working_set = local_working_set()
    peer = CLUSTER_DEFAULT.peer_configured
    plans: dict[str, str] = {}
    for name, entry in entries.items():
        path = entry_path(entry)
        fits = bool(fit_report(path, working_set=working_set)["fits"])
        type_name = model_type_of(path)
        facts = table.get(type_name, {"found": False}) if type_name else {"found": False}
        plans[name] = plan_from_facts(facts, fits=fits, peer=peer)
    return plans


def supports_pipelining(model_path: str) -> bool:
    """Whether this architecture implements `pipeline()` in mlx-lm.

    `--pipeline` is not universal: 9 of 125 model modules implement it, and
    `mlx_lm.sharded_load` raises `The model does not support pipelining but a
    pipeline_group was provided` for the rest. Passing it unconditionally left
    rank 1 dead while rank 0 answered HTTP 503 repeatedly — measured on
    Qwen3-14B, whose `qwen3` module supports tensor `shard()` but has no
    `pipeline`.

    Detection mirrors `sharded_load`, which hasattr-checks `model.model.pipeline`:
    some class in the module must define it. The class name varies (`pipeline`
    sits on `Qwen3_5TextModel`, not `Model` or `TextModel`), so every class the
    module defines is checked rather than guessing one name.

    This is `plan_from_facts(...) == SERVE_PIPELINE` for a model that does not
    fit, so the launcher and the PLAN column cannot disagree about whether a
    model gets `--pipeline`.
    """
    forced = _pipeline_override()
    if forced is not None:
        return forced
    model_type = model_type_of(model_path)
    if not model_type:
        return False
    return bool(capabilities(model_type, VENV_PY).get("has_pipeline"))


def rank0_command(cluster: Cluster, model_path: str, *, mode: str = "single") -> list[str]:
    """The rank 0 argv. Also asserted by tests: paths must not diverge.

    Runs upstream `mlx_lm.server` directly: as of mlx-lm 0.32.2 it has native
    `--kv-bits`, `--kv-group-size` and `--quantized-kv-start`, which is exactly
    what `shardly.server_shim` patched in by hand on 0.31.3.

    KV quantization is skipped for MLA architectures. `glm4_moe_lite`'s attention
    calls `.swapaxes` on what `cache.update_and_fetch` returns, but
    `QuantizedKVCache` returns a pair of 3-tuples instead of a tensor, so a
    quantized cache raises `AttributeError: 'list' object has no attribute
    'swapaxes'` on the first token. GLM must run fp16.
    """
    argv = [
        str(cluster.venv_py),
        "-m",
        "mlx_lm.server",
        "--model",
        model_path,
        "--host",
        API_HOST,
        "--port",
        str(cluster.api_port),
        "--max-tokens",
        MAX_TOKENS,
        "--prompt-cache-size",
        PROMPT_CACHE_ENTRIES,
        "--prompt-cache-bytes",
        PROMPT_CACHE_BYTES,
        "--prefill-step-size",
        PREFILL_STEP_SIZE,
        "--log-level",
        "INFO",
    ]
    if mode == "shard" and supports_pipelining(model_path):
        # Pipeline parallelism, not tensor parallelism. Measured on this pair,
        # same model and prompt: tensor parallel 12.1 tok/s, pipeline 45.3.
        # `--pipeline` is store_true upstream, so without it mlx_lm splits every
        # layer across the ranks and all 48 pay a Thunderbolt round trip per
        # token instead of only the stage boundary.
        #
        # Only where the architecture implements pipeline(): passing it to one
        # that does not makes sharded_load raise on rank 1 while rank 0 serves
        # HTTP 503 forever. Those models fall back to tensor parallelism.
        argv += ["--pipeline"]
    kv = kv_bits_for(model_path, mode=mode)
    if mode == "single" and kv:
        argv += ["--kv-bits", str(KV_BITS), "--quantized-kv-start", str(QUANTIZED_KV_START)]
    template_args = template_args_for(model_path)
    if template_args:
        argv += ["--chat-template-args", template_args]
    return argv


#: Model types whose attention is incompatible with a quantized KV cache.
#:
#: Two distinct causes, both fatal at load rather than degrades:
#:
#: * **MLA** caches a latent plus a rope key and reads them back as tensors; the
#:   quantized cache returns a tuple-of-tuples instead, so the first token raises
#:   `AttributeError: 'list' object has no attribute 'swapaxes'`.
#: * **Sliding-window** models get a `RotatingKVCache`, and mlx-lm does not
#:   implement quantisation for it at all: `NotImplementedError: RotatingKVCache
#:   Quantization NYI`. Measured on gpt-oss-20b — it is the only model here that
#:   hits this path, and the failure arrives after the weights have loaded.
MLA_MODEL_TYPES = frozenset(
    {
        "glm4_moe_lite",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "kimi_k25",
        # Rotating (sliding-window) cache: no quantizer.
        "gpt_oss",
    }
)


def template_args_for(model_path: str) -> str:
    """Chat-template arguments for this model, or "" when none are needed."""
    return TEMPLATE_ARGS.get(model_type_of(model_path), "")


def kv_bits_for(model_path: str, *, mode: str = "single") -> int:
    """KV quantization bits for this model in this mode; 0 means fp16 cache.

    Always 0 when sharding. Measured on this pair: the same 3bit
    Qwen3-Coder-30B sharded across two ranks answers coherently with an fp16
    cache ("```python\\nreversed_string = lambda s: s[::-1]\\n```") but returns
    incoherent token soup with `--kv-bits 8`, while a single Mac is coherent
    either way. The quantized cache's dtype takes part in the attention
    collectives, so the two ranks disagree numerically as soon as it is on.
    """
    if is_sharded(mode):
        return 0
    model_type = model_type_of(model_path)
    if not model_type:
        return KV_BITS  # unknown config: keep the documented default
    return 0 if model_type in MLA_MODEL_TYPES else KV_BITS


def rank1_flags(model_path: str, *, mode: str = "shard") -> list[str]:
    """Rank 1's argv tail: model, caches, parallelism, KV, template args.

    ONE source for both launch paths, which quote differently: `rank1_command`
    joins this with `shlex.join` for an ssh shell, and the launchd daemon passes
    the list straight to `ProgramArguments`. Duplicating the flags instead
    would let the two ranks' `--pipeline` and `--kv-bits` drift, and a rank
    running different collectives fails the whole pair rather than one process.
    """
    kv = kv_bits_for(model_path, mode=mode)
    template_args = template_args_for(model_path)
    flags = [
        "--model",
        model_path,
        "--max-tokens",
        str(MAX_TOKENS),
        "--prompt-cache-size",
        str(PROMPT_CACHE_ENTRIES),
        "--prompt-cache-bytes",
        str(PROMPT_CACHE_BYTES),
        "--prefill-step-size",
        str(PREFILL_STEP_SIZE),
    ]
    if mode == "shard" and supports_pipelining(model_path):
        # Same parallelism strategy as rank 0, or the pair cannot split layers.
        # Both ranks must agree: one with `--pipeline` and one without form
        # different groups and the load fails.
        flags.append("--pipeline")
    if kv:
        flags += ["--kv-bits", str(kv), "--quantized-kv-start", str(QUANTIZED_KV_START)]
    if template_args:
        flags += ["--chat-template-args", template_args]
    return flags


def rank1_command(cluster: Cluster, model_path: str, *, mode: str = "shard") -> str:
    """The rank 1 shell command. Same flags as rank 0, by contract.

    KV quantization belongs on both ranks or neither: the ranks run identical
    collectives, and a cache of a different dtype changes which collective the
    attention issues. `kv_bits_for` already returns 0 for architectures that cannot
    be quantized, so one call keeps the two in step.
    """
    # $HOME-relative, not absolute: the peer may have a different home path,
    # and rank 0 must not bake its own path into rank 1's command. Derived from
    # cluster.hostfile so a non-default hostfile is still honoured, rather than
    # hardcoding ~/shardly-cluster/hosts.json and silently ignoring the cluster.
    hostfile = "$HOME/" + str(cluster.hostfile).replace(str(HOME) + "/", "", 1)

    # A plain `env VAR=... python ...` command, deliberately: remote_detached
    # runs it as `nohup {cmd} &`, and nohup takes a command, not a compound
    # statement. A retry loop here needs `sh -c`, which wraps the whole script
    # in single quotes and stops $HOME and $(seq ...) expanding -- rank 1 then
    # dies with "No such file or directory: $HOME/..." on every attempt. It also
    # cannot help: rank 1 must join before rank 0 binds, so a retry that starts
    # late fails the same way. This form is the one that served the pair.
    return (
        # PYTHONUNBUFFERED: rank 1's stdout is a pipe (ssh relays it into
        # rank1.log), and a block-buffered pipe loses whatever was still in the
        # buffer when the process is killed. A death during prefill is exactly
        # that case, so its last words are the ones that matter. Same flags as
        # rank 0 by contract, but rank 0 writes to a file and this writes to a
        # pipe, so only this side needs it.
        # `tee` as well as the pipe: stdout here reaches rank1.log only through
        # the local ssh child, so a crash that kills the channel before it
        # flushes loses exactly the lines that explain the crash. A copy on the
        # PEER survives the channel — measured 2026-11-29: after a Metal OOM the
        # peer's own rank1.log was 0 bytes, so nothing was there to read.
        # `mkdir -p` FIRST: `tee` cannot create its target's directory, and the
        # peer's logs dir may not exist on a fresh checkout.
        f'mkdir -p "$HOME/{_peer_log_relative(cluster, logs_only=True)}"; '
        f"env PYTHONUNBUFFERED=1 MLX_HOSTFILE={hostfile} MLX_RANK=1 "
        f"MLX_RING_SOURCE_IPS={_ring_source_ip(cluster, rank=1)} "
        f"{cluster.peer_python()} "
        f"-m mlx_lm.server "
        + shlex.join(rank1_flags(model_path, mode=mode))
        # The path must be the PEER's, spelled so the peer's own shell resolves
        # it: `RANK1_LOG` is absolute on THIS Mac, and an ssh command carrying it
        # would either fail or (worse) write into a same-named local file. The
        # peer's root is `~`-relative, so it goes through `$HOME` — a quoted `~`
        # is a literal directory named `~`. `mkdir` runs FIRST because `tee`
        # cannot create its target's directory.
        + ' 2>&1 | tee -a "$HOME'
        + f"/{_peer_log_relative(cluster)}"
        + '"'
    )


def _peer_log_relative(cluster: Cluster, *, logs_only: bool = False) -> str:
    """`logs/rank1.log` (or `logs`), relative to the peer's own root.

    The peer expands `$HOME` itself, so this never carries an absolute path from
    this Mac — the two machines need not agree on where home is.
    """
    root = cluster.peer_root.rstrip("/")
    if root.startswith("~/"):
        root = root[2:]
    elif root == "~":
        root = ""
    suffix = "logs" if logs_only else "logs/rank1.log"
    return f"{root}/{suffix}" if root else suffix


def write_hostfile(cluster: Cluster, shell: Shell) -> str:
    """Write the ring hostfile from the machines' *live* addresses.

    A stale hostfile is the most misleading failure this setup has: MLX tries to
    bind an address the machine no longer has and reports `Couldn't bind socket
    (error: 49)`, which reads like a missing Thunderbolt link. The addresses are
    link-local and change when the cable moves or the machines reboot, so they
    are discovered here rather than cached.
    """
    mine = _interface_address(cluster.local_iface)
    if not mine:
        raise RuntimeError(
            f"no Thunderbolt address on this Mac: check the cable and that "
            f"{cluster.local_iface} has an address"
        )
    if not cluster.peer_configured:
        raise RuntimeError("no peer configured: set SHARDLY_PEER to the second Mac's ssh target")
    theirs = _peer_address(cluster)
    if not theirs:
        raise RuntimeError(
            f"no Thunderbolt address on the peer: it is configured as "
            f"{cluster.peer} but {cluster.local_iface}'s subnet has no address "
            f"there — check the cable and the peer's ssh reachability"
        )
    content = json.dumps([f"{mine}:{cluster.ring_port}", f"{theirs}:{cluster.ring_port}"])
    cluster.hostfile.write_text(content + "\n")
    # The peer copy must be verified, not assumed. A failed ssh here leaves a
    # stale hostfile on rank 1 while rank 0 has a fresh one -- both ranks then
    # bind/connect to different addresses and MLX reports the error-60 timeout.
    # Shell.local turns a timeout into returncode 124 rather than raising, and
    # subprocess.TimeoutExpired is not an OSError, so a bare try/except cannot
    # catch this; the returncode has to be checked.
    written = shell.remote(
        f"printf %s {shlex.quote(content)} > {shlex.quote(str(cluster.hostfile))}",
        timeout=30,
    )
    if written.returncode != 0:
        raise RuntimeError(
            f"could not write the hostfile on the peer (rc={written.returncode}): "
            f"{(written.stderr or '').strip()[:200]}"
        )
    return content


def _ipv4_lines(text: str) -> list[str]:
    """Every `inet` address in `ifconfig` output, in order."""
    found: list[str] = []
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "inet":
            found.append(parts[1])
    return found


def _interface_address(iface: str) -> str:
    """IPv4 address of a local interface, or ''."""
    result = subprocess.run(
        ["ifconfig", iface],
        capture_output=True,
        text=True,
        timeout=10,
    )
    addresses = _ipv4_lines(result.stdout)
    return addresses[0] if addresses else ""


def local_addresses(shell: Shell | None = None) -> list[str]:
    """Every IPv4 address on THIS machine, as `ifconfig` lists them.

    The local half of `_peer_address`: the peer is on the same Thunderbolt
    subnet as this Mac, so the answer is whichever of these shares that subnet.
    """
    result = run_shell_local(shell or Shell(), "ifconfig", timeout=PROBE_BUDGETS["address"])
    return _ipv4_lines(result.stdout)


def _peer_address(cluster: Cluster, shell: Shell | None = None) -> str:
    """The peer's address on the same Thunderbolt subnet as this machine.

    Read through the agent and nothing else: this is the read path, and it has
    no ssh branch. An unanswerable probe yields "", which every caller already
    treats as "no address yet".
    """
    local = _interface_address(cluster.local_iface)
    subnet = local.rsplit(".", 1)[0] if local.count(".") == 3 else ""
    if not subnet:
        return ""
    answer = transport_answer(shell or Shell(cluster), "address")
    if answer is None:
        return ""
    addresses = answer.get("addresses")
    if not isinstance(addresses, list):
        return ""
    for address in addresses:
        if isinstance(address, str) and address.startswith(subnet + "."):
            return address
    return ""


def _ring_source_ip(cluster: Cluster, *, rank: int) -> str:
    """The Thunderbolt address a rank should connect from, for MLX_RING_SOURCE_IPS.

    MLX binds this before `connect()` (PR #4757). Without it the kernel picks
    the egress interface by route lookup, which on a Mac whose Wi-Fi holds a
    link-local route can send the ring's SYN out the wrong interface -- the
    socket sits in SYN_SENT and the rank dies with `Couldn't connect (error:
    60)` while `ping` and a plain `nc` to the same endpoint still work.

    Rank 0 is this Mac, rank 1 the peer, matching the hostfile order.
    """
    return _interface_address(cluster.local_iface) if rank == 0 else _peer_address(cluster)


def start(
    cluster: Cluster,
    model_path: str,
    *,
    shell: Shell | None = None,
    ready_timeout: float = READY_TIMEOUT,
    mode: str = "",
    context_tokens: int | None = None,
) -> StartResult:
    """Serve one model and prove it can generate.

    A packed LookAtMyQuant checkpoint takes a different path entirely: different
    interpreter, different module, and no ranks at all. It is dispatched before
    anything below so no mlx-lm assumption is applied to it.

    `mode` is "single" (this Mac only), "shard" (both Macs), or "" to decide.
    Deciding uses `ModePolicy`: by default it shards once the expected prompt
    exceeds ~750 tokens (measured crossover 690-760, cache defeated), because
    sharding loses on short prompts -- every token crosses Thunderbolt -- and
    wins once prefill dominates: 1.77s vs 1.70s at 950 tokens, 6.79s vs 5.45s
    at 3.5k. A model too large for one Mac always shards. `SHARDLY_MODE_BY=fit`
    restores the older size-only rule.
    """
    shell = shell or Shell(cluster)
    started = time.time()

    if not os.path.exists(model_path):
        return StartResult(False, f"model path missing on this machine: {model_path}")

    from . import packed

    if packed.is_packed(model_path):
        if mode == "shard":
            return StartResult(
                False,
                "packed LookAtMyQuant checkpoints decode on one Mac; there is no shard() to split",
                0.0,
            )
        return _start_packed(cluster, model_path, shell, started, ready_timeout)

    mode = _serving_mode(model_path, mode, context_tokens=context_tokens)

    # Preflight BEFORE `stop`: every refusal it can return is a configuration or
    # capability problem, and none of them is improved by having killed a model
    # that was serving happily. It used to run after the stop, so `serve` on a
    # doomed configuration took down the working server and then declined to
    # replace it.
    if mode == "shard":
        refusal = _shard_preflight(cluster, model_path, shell, started)
        if refusal is not None:
            return refusal

    # Swap pressure fails a load with Metal's "Insufficient Memory", which reads
    # as a model too large to run. It is not: the same model loads once the
    # paged-out memory is released. Say so instead of letting the user chase a
    # model-size problem that does not exist.
    _warn_swap(swap_used_fraction())

    stopped = stop(shell)
    refusal = _stop_refusal(stopped, mode, cluster)
    if refusal:
        return StartResult(False, refusal, time.time() - started)
    if not stopped.gone:
        # Not refused (a single-Mac start), but not silent either: a peer rank 1
        # that outlived a kill would surprise the next SHARDED start, and that
        # is the start which refuses.
        log(
            f"peer rank 1 not confirmed stopped ({stopped.detail}); starting anyway. "
            "A sharded start will refuse until it is gone"
        )

    # A previous run's rank 0 can survive a kill long enough to keep 5555 bound;
    # MLX then fails with `Couldn't bind socket (error: 49)` and the message
    # reads like a missing Thunderbolt address rather than a stuck port.
    if not _port_free(cluster.ring_port):
        return StartResult(
            False,
            f"ring port {cluster.ring_port} is still in use — "
            f"another rank 0 is running; retry, or run: lsof -nP -iTCP:{cluster.ring_port}",
            time.time() - started,
        )

    env = _server_env(cluster, mode)
    log(f"{'single Mac' if mode == 'single' else 'rank 0'}: loading {model_path}")
    shell.spawn(rank0_command(cluster, model_path, mode=mode), log_path=RANK0_LOG, env=env)

    # In a 2-rank ring rank 1 connects *before* it accepts (rank 0 does the
    # reverse), and MLX gives it only CONN_ATTEMPTS=5 at 1s/2s/4s/8s -- about
    # 15 s. Rank 0 takes ~4 s to bind (measured), so the first attempts land
    # inside that window and are lost; a rank 1 started with rank 0 then dies
    # with `[ring] Couldn't connect (error: 60)` and rank 0 is left in
    # accept_connections forever. Measured on this pair: waiting for the
    # listener and then launching rank 1 produced `Rank 1 connecting to 0` ->
    # `Rank 1 accepting` and a serving pair.
    #
    # The wait only reads the socket table. It must never connect: MLX accepts
    # once per address and closes the listener afterwards, so a probe would be
    # consumed as the peer's handshake.
    if mode == "shard":
        if not _await_listener(cluster.ring_port, deadline=started + ready_timeout):
            stopped = stop(shell)
            detail = (
                f"rank 0 never listened on {cluster.ring_port}; no peer was "
                f"launched, see {RANK0_LOG}"
            )
            if not stopped.gone:
                # Already a failure, but say the ranks may not be clean: the
                # next start's stop is the one that has to refuse. `unknown` and
                # a confirmed survivor both mean an unclean peer.
                detail += f" (and {_stop_refusal(stopped, mode, cluster)})"
            return StartResult(False, detail, time.time() - started)
        log("rank 1: joining")
        shell.remote_detached(rank1_command(cluster, model_path, mode=mode), timeout=60)

    ready = _await_generation(cluster, shell, model_path, ready_timeout)
    elapsed = time.time() - started
    if not ready:
        # The held ssh exiting means rank 1 died, which is a different failure
        # from a slow load and needs its own message.
        died = shell.rank1_failed() if mode == "shard" else ""
        if died:
            return StartResult(False, died, elapsed)
        return StartResult(
            False,
            f"pair did not generate within {ready_timeout:.0f}s; "
            f"see {RANK0_LOG} and peer {RANK1_LOG}",
            elapsed,
        )
    if mode == "shard" and not shell.peer_running():
        return StartResult(False, f"rank 1 exited during startup; see peer {RANK1_LOG}", elapsed)
    where = "1 Mac" if mode == "single" else "2 ranks"
    log(f"ready in {elapsed:.0f}s ({where})")
    return StartResult(True, f"ready ({where})", elapsed)


def _start_packed(
    cluster: Cluster, model_path: str, shell: Shell, started: float, ready_timeout: float
) -> StartResult:
    """Start `lamq serve` on a packed checkpoint and prove it generates.

    Single process, no ring, no peer: the runtime decodes on this Mac and has no
    distributed path. Readiness is still a real completion, because `/health`
    answers before the 12.7 GB of packed weights finish loading — measured cold
    load here is ~14 s, so the same `_await_generation` probe applies.
    """
    from . import packed

    if not packed.python_available():
        return StartResult(
            False,
            f"no packed-model runtime at {LAMQ_PY}; install it with: "
            f"python3 -m venv {LAMQ_PY.parent.parent} && "
            f"{LAMQ_PY.parent}/pip install "
            f"git+https://github.com/ShinMegamiBoson/lookatmyquant.git",
            time.time() - started,
        )

    _warn_swap(swap_used_fraction())

    stopped = stop(shell)
    refusal = _stop_refusal(stopped, "single", cluster)
    if refusal:
        return StartResult(False, refusal, time.time() - started)

    argv = packed.serve_argv(cluster, model_path, drafter=packed.drafter_for(model_path))
    log(f"this Mac: loading {model_path}")
    shell.spawn(argv, log_path=RANK0_LOG, env=_server_env(cluster, "single"))

    if not _await_generation(cluster, shell, model_path, ready_timeout):
        return StartResult(
            False,
            f"packed model did not generate within {ready_timeout:.0f}s; see {RANK0_LOG}",
            time.time() - started,
        )
    log(f"ready in {time.time() - started:.0f}s (1 Mac)")
    return StartResult(True, "ready (1 Mac)", time.time() - started)


def _server_env(cluster: Cluster, mode: str) -> dict[str, str]:
    """Environment for rank 0, with this repo importable and the rank set.

    PYTHONPATH is set explicitly rather than inherited: the server runs
    `python -m shardly.server_shim`, and a launch from another directory
    would otherwise fail with ModuleNotFoundError *after* the model had already
    been unloaded.

    The rank variables are the difference between the two modes. In single mode
    they must be absent, not empty: with a rank set, `mlx_lm.server` tries to
    form a ring, waits ~12s for a peer, then refuses to serve.
    """
    env = os.environ.copy()
    src_root = str(SRC_ROOT)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_root if not existing else f"{src_root}{os.pathsep}{existing}"
    if mode == "shard":
        env.update(
            {
                "MLX_HOSTFILE": str(cluster.hostfile),
                "MLX_RANK": "0",
                # Pin the source address the ring connects from. Without it MLX
                # calls connect() with no source bound and the kernel picks the
                # egress interface by route lookup -- and on this pair Wi-Fi owns
                # the default route, so the SYN can leave on en1 and never reach
                # the peer (mlx PR #4757, shipped in v0.32.5, which is installed).
                # It must match the rank being launched: rank 0 binds this Mac's
                # address on `local_iface`.
                "MLX_RING_SOURCE_IPS": _ring_source_ip(cluster, rank=0),
            }
        )
    else:
        env.pop("MLX_HOSTFILE", None)
        env.pop("MLX_RANK", None)
        env.pop("MLX_RING_SOURCE_IPS", None)
    return env


def _serving_mode(
    model_path: str,
    mode: str,
    *,
    context_tokens: int | None = None,
    policy: ModePolicy | None = None,
) -> str:
    """Resolve the serving mode, deciding when the caller did not.

    An explicit "single" or "shard" is honoured as given -- the user asked for
    it, including when they asked for the option that costs decode speed. Any
    other value, including "", means decide.

    The default policy decides on context length, because that is what the
    measurements show: sharding loses on short prompts (every token crosses
    Thunderbolt) and wins once prefill dominates. `by="fit"` restores the older
    rule of sharding only when the model is too big for one Mac. A model that
    does not fit is always sharded whatever the context is.
    """
    if mode in ("single", "shard"):
        return mode
    policy = policy or ModePolicy.from_env()
    if not fits_one_mac(model_path):
        return "shard"
    if policy.by == "context" and context_tokens is not None:
        if context_tokens >= policy.min_context_tokens:
            return "shard"
    return "single"


def _shard_preflight(
    cluster: Cluster, model_path: str, shell: Shell, started: float
) -> StartResult | None:
    """Everything that must be true before either rank launches.

    Returns a refusal, or None to proceed. All three checks must happen before
    the first spawn: an unshardable model otherwise costs a full cold load on
    both machines before failing with a tensor-group error that reads like a link
    problem. This used to be repeated three times in `start`, which is what made
    the function read as a maze of `mode == "shard"` branches.

    Order matters: "this architecture cannot shard on any number of Macs" is a
    better answer than "no peer is configured", because configuring one would not
    help.
    """
    from .models import supports_sharding

    ok, reason = supports_sharding(model_path)
    if not ok:
        return StartResult(
            False,
            f"cannot shard: {reason}. Serve it on one Mac instead (drop --mode shard).",
            0.0,
        )

    if not cluster.peer_configured:
        return StartResult(
            False,
            "cannot shard: no peer is configured, and this model does not fit "
            "this Mac alone. Set SHARDLY_PEER to the second Mac's ssh target "
            "(e.g. SHARDLY_PEER=me@10.0.0.2) and copy the weights there with "
            "`shardly sync mirror`, or pick a model that fits one Mac.",
            time.time() - started,
        )

    if not _peer_has_model(model_path, shell):
        name = Path(model_path).name
        return StartResult(
            False,
            f"the peer does not have {name}. Sync it first: shardly sync mirror "
            f"(shardly sync status lists what is missing).",
            time.time() - started,
        )

    try:
        write_hostfile(cluster, shell)
    except (RuntimeError, OSError) as exc:
        return StartResult(False, str(exc), time.time() - started)
    return None


def _peer_has_model(model_path: str, shell: Shell) -> bool:
    """Whether the peer has this model's config, defaulting to True.

    True whenever the probe cannot run — an agent that does not answer, or a
    caller whose Shell implements no `probe` at all. Refusing a launch on an
    unanswerable question would block starts that work: the launch itself still
    fails loudly if the peer genuinely cannot load. Only a definitive "absent"
    refuses.

    Compared by directory name under the shared models root, which is identical
    on both machines by design.
    """
    name = Path(model_path).name
    if not name:
        return True
    answer = transport_answer(shell, "has", name=name)
    if answer is None:
        return True
    return bool(answer.get("present", True))


def local_has_model(name: str) -> bool:
    """Whether THIS machine has the model's config, under the same root.

    The local half of `_peer_has_model`, and what the peer's own agent answers
    `GET /has` with. Config presence, not directory presence — `_peer_has_model`
    tests `config.json` remotely, so the two halves cannot disagree about what
    "has" means. An escaped name is absent, not an exception: a probe answers.
    """
    if not name:
        return False
    try:
        return (model_dir(name) / "config.json").is_file()
    except ValueError:
        return False


def local_pids(pattern: str) -> list[str]:
    """Matching pids on THIS machine, via `shell.local_pgrep`'s one policy."""
    from .shell import local_pgrep as _pgrep

    return _pgrep(Shell(), pattern)


def _await_generation(cluster: Cluster, shell: Shell, model_path: str, budget: float) -> bool:
    """Wait for the first successful completion, sampling until the budget ends.

    The completion itself performs the sharded load, so this both waits and
    verifies: if the ranks disagree about weights the collective shapes differ
    and the request never returns text.
    """
    deadline = time.time() + budget
    attempts = 0
    while time.time() < deadline:
        attempts += 1
        reply = api.chat(
            cluster,
            messages=[{"role": "user", "content": "Say OK."}],
            # Enough budget that a reasoning model can finish thinking and
            # still emit an answer; 8 tokens is entirely consumed by reasoning.
            max_tokens=64,
            timeout=min(120.0, budget),
        )
        # `completed`, not `ok`: a choice came back, so both ranks ran the same
        # collectives. Whether it said words is not a readiness question.
        if reply.completed:
            return True
        if attempts % 5 == 0:
            log(f"  still loading ({reply.error[:80]})")
        time.sleep(2.0)
    return False


def is_wedged(
    cluster: Cluster = CLUSTER_DEFAULT,
    *,
    probe_timeout: float = 15.0,
    expect_idle: bool = False,
) -> bool | None:
    """True when wedged, False when generating, None when busy.

    The server handles one request at a time, so a probe against a pair that is
    mid-generation simply queues behind it and times out. That is "busy", not
    "wedged", and conflating them would restart a healthy pair during a real
    agent turn.

    **`expect_idle` is the difference between a hung pair and a slow turn**, and
    only the caller can supply it. The supervisor knows whether any request is
    in flight (`Idle.in_flight`); when it is zero, a probe that times out cannot
    be queued behind anything, so the timeout IS the fault. Without this, a rank
    1 frozen mid-collective looks exactly like a long generation — forever:
    measured on this pair, a SIGSTOPped rank 1 kept `/health` at 200 while every
    completion hung 30 s and returned nothing, and `is_wedged` answered `None`
    (busy) on every poll. A permanent `None` is indistinguishable from a healthy
    busy pair, which is why the supervisor's `_healthy_once` check — which only
    looks at `/health` — never repaired it.
    """
    if not api.healthy(cluster):
        return False
    reply = api.chat(
        cluster,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1,
        timeout=probe_timeout,
    )
    if reply.completed:
        return False
    if not reply.error.startswith("HTTP"):
        # Timed out. Queued behind real work when the caller says work may be
        # running; a hard hang when the caller knows the pipe is empty. A server
        # that has taken a request and produced no token in `probe_timeout` with
        # nothing else in flight is not going to produce one.
        return True if expect_idle else None
    return True  # the server answered and refused: genuinely wedged


def restart(
    cluster: Cluster = CLUSTER_DEFAULT, *, shell: Shell | None = None, model_path: str = ""
) -> StartResult:
    """Stop a wedged pair and start it again on the same weights.

    The stop is `start`'s own: it runs `stop` first and decides from the outcome
    via `_stop_refusal`, which needs the serving mode that only `start` resolves.
    A second stop-and-refuse here had the same bug this ticket fixed
    (unconditionally refusing a single-Mac start) and could disagree with it, so
    there is one decision rather than two.
    """
    return start(cluster, model_path, shell=shell)


def status(cluster: Cluster = CLUSTER_DEFAULT, shell: Shell | None = None) -> tuple[bool, bool]:
    """(serving, peer participating).

    In single-Mac mode the peer is legitimately absent, so "serving and no peer"
    means one Mac, not a broken pair. Callers distinguish the two with
    `fits_one_mac` rather than treating a missing peer as a fault.

    Note this is HTTP health, not liveness. A sharded pair whose rank 1 has died
    still has a live rank 0, but health answers 503 -- so `serving` is False for
    a process that exists. `live_ranks` is the pair to that question.
    """
    shell = shell or Shell(cluster)
    return api.healthy(cluster), shell.peer_running()


def live_ranks(cluster: Cluster = CLUSTER_DEFAULT, shell: Shell | None = None) -> tuple[bool, bool]:
    """(this Mac has a server process, the peer has one).

    Deliberately separate from `status`: health says whether the pair can serve,
    liveness says whether anything is running at all. Reporting the first as if
    it were the second is how "rank 1 died" reads as "no model running".

    The local half is `_local_server_pids`, not a bare `local_running`: the ssh
    child that holds rank 1 open carries the remote `mlx_lm.server` command in
    its argv, so `pgrep -f` alone counted an ssh client as a server on this Mac.
    Consumers act on this answer (`sync.prune_peer` refuses, `media` claims
    memory is held), so counting a wrapper produced wrong decisions with no
    weights resident.
    """
    shell = shell or Shell(cluster)
    return bool(_local_server_pids(shell, stamps=False)), shell.peer_running()


def _await_listener(port: int, *, deadline: float, interval: float = 0.5) -> bool:
    """Block until something LISTENs on `port`, or the deadline passes.

    Polls the socket table via `_listening_pids`; never connects. See that
    function for why a connect probe would be harmful.
    """
    while time.time() < deadline:
        if _listening_pids(port):
            return True
        time.sleep(interval)
    return bool(_listening_pids(port))


def _listening_pids(port: int) -> list[str]:
    """PIDs with a LISTEN socket on `port`, on any local address.

    Uses lsof rather than a connect probe for two reasons. A listener bound to
    a specific address (rank 0 binds its Thunderbolt address, not loopback) is
    invisible to `connect_ex(("127.0.0.1", port))` -- measured: a socket bound to
    a non-loopback address reported "free". And a connect is actively harmful
    here: MLX's ring accepts exactly one connection, so probing a live rank 0
    consumes its accept and wedges it with `[ring] Couldn't connect (error: 60)`.
    """
    out = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def _port_free(port: int, host: str = "") -> bool:
    """True when nothing is listening on a local TCP port.

    `host` is accepted for call compatibility and ignored: the question is
    always "is this port taken on this machine", and a listener may be bound to
    any address. Checking only loopback missed the ring listener entirely.
    """
    return not _listening_pids(port)


# --------------------------------------------------------------------------
# Leaked servers: the failure that wedges the next start
# --------------------------------------------------------------------------


@dataclass
class Leak:
    """A process that should not outlive its command."""

    pid: int
    where: str  # "this Mac" or "peer"
    #: Seconds the process has been alive, when it could be measured.
    age: float = 0.0
    #: Absolute start stamp (`ps -o lstart=`), when it could be measured. `age`
    #: is relative and cannot tell a reused pid from the original process; this
    #: can, which is what makes compare-and-kill safe (see `kill_leaks`).
    lstart: str = ""
    detail: str = ""


#: A server alive longer than this without answering its API is a leak, not a
#: load in progress: a cold load measured 5-6s, so minutes of silence is stuck.
LEAK_AGE_SECONDS = 600.0


def _supervisor_pids() -> set[int]:
    """PIDs of live supervisors, the one place `pgrep` is asked.

    `--` guards a live trap: `pgrep` parses a pattern that BEGINS with a dash as
    an option. Any future edit that makes the pattern's first byte `-` (the
    earlier `-m ...` form did) then dies with
    `pgrep: unrecognized option '-m'` (exit 2, no output) and every caller sees
    "no supervisor". The constant as written starts with `(`, so it happens to
    work without the separator, which is exactly why the guard is kept and
    pinned rather than left to the pattern's current shape.
    """
    out = subprocess.run(
        ["pgrep", "-f", "--", SUPERVISOR_PATTERN],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return {int(token) for token in out.split()}


def supervisor_running() -> bool:
    """True when the idle-eviction supervisor owns the client port.

    Matched on both module invocations: the CLI entry (`python -m shardly.cli
    supervisor`) and the module path used by the LaunchAgent, which is the form
    the plist writes. Matching only `shardly.supervisor` missed every supervisor
    started through the CLI -- measured here 2026-11-29, a supervisor running for
    9+ minutes returned False, which made `find_leaks` treat a supervised pair as
    unsupervised.
    """
    return bool(_supervisor_pids())


def _supervisor_children() -> set[int]:
    """Server PIDs whose parent is the supervisor, i.e. the servers it owns.

    Used to tell a healthy supervised rank 0 from a rank 0 orphaned by a restart:
    both are serving processes, and only the parentage distinguishes them.
    """
    supervisors = _supervisor_pids()
    if not supervisors:
        return set()
    parents = subprocess.run(
        ["ps", "-Ao", "pid=,ppid="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    owned: set[int] = set()
    for line in parents.splitlines():
        parts = line.split()
        if len(parts) == 2 and int(parts[1]) in supervisors:
            owned.add(int(parts[0]))
    return owned


def _local_server_pids(
    shell: object | None = None, *, stamps: bool = True
) -> list[tuple[int, float, str]]:
    """PIDs, ages and start stamps of local model-serving processes.

    `pgrep -f` matches any command line containing the pattern, and the peer
    launcher's `ssh ... export PATH=... mlx_lm.server` matches it while being an
    ssh client rather than a server. Measured here 2026-11-29: the list held two
    ssh processes beside the real server. Only python processes count.

    The start stamp is captured because `age` is relative: only an absolute stamp
    can prove, at kill time, that a pid still names the process it named here.
    `stamps=False` skips that extra `ps`, for the callers (`local_state`,
    `live_ranks`) that only ask whether a server exists.

    `shell`, when given, is the one machine-touching seam (`Shell.local`), the
    same path `local_state` already used. Without it the commands run directly,
    which is what the leak scanner already did.
    """

    def run(argv: list[str]) -> str:
        if shell is not None and hasattr(shell, "local"):
            return shell.local(argv, timeout=30).stdout or ""
        return subprocess.run(argv, capture_output=True, text=True, check=False).stdout

    out = run(["pgrep", "-f", SERVER_PATTERN])
    pids: list[tuple[int, float, str]] = []
    for token in out.split():
        pid = int(token)
        comm = run(["ps", "-o", "comm=", "-p", str(pid)]).strip()
        if "python" not in comm.lower():
            continue
        age = run(["ps", "-o", "etime=", "-p", str(pid)]).strip()
        stamp = run(["ps", "-o", "lstart=", "-p", str(pid)]).strip() if stamps else ""
        pids.append((pid, _parse_etime(age), stamp))
    return pids


def _parse_etime(text: str) -> float:
    """Seconds from ps's `etime` (`[[dd-]hh:]mm:ss`), or 0.0 if unparseable."""
    text = text.strip()
    if not text:
        return 0.0
    days = 0.0
    if "-" in text:
        head, text = text.split("-", 1)
        days = float(head)
    parts = [float(p) for p in text.split(":") if p]
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours, minutes, seconds = 0.0, parts[0], parts[1]
    else:
        return 0.0
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _process_lstart(pid: int) -> str:
    """`ps -o lstart=` for `pid`: the absolute start stamp, or "" if unreadable.

    `age` is relative, so it cannot tell the original process from an unrelated
    one that inherited its pid. This stamp can, which is what makes
    `kill_leaks`' compare-and-kill safe: a changed (or unreadable) stamp means
    "not the process we found" and no signal is sent.
    """
    return subprocess.run(
        ["ps", "-o", "lstart=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def find_leaks(cluster: Cluster = CLUSTER_DEFAULT, *, shell: Shell | None = None) -> list[Leak]:
    """Servers running where nothing should be serving.

    A wedged rank 0 keeps port 5555 bound, and the next start then fails with
    `Couldn't bind socket (error: 49)`, which reads like a missing Thunderbolt
    address. The same thing happens to the peer: a detached rank 1 outlives the
    CLI that spawned it and holds its ring socket until killed by hand.

    A server that is *serving* (its API answers) is not a leak, however long it
    has run — only orphans are reported.

    The supervisor is explicitly not a leak. It holds the client port with no model
    loaded, which is its entire purpose: an unloaded model cannot answer /health, so
    treating "listening but not healthy" as an orphan would report the idle state as
    a fault on every quiet morning.

    A supervisor being up does NOT make its servers reachable, so the early return
    this used to take is wrong: a restart leaves the previous rank 0 orphaned
    (ppid=1) while the supervisor's own rank 0 answers /health, and every later
    check saw "supervisor running" and stopped looking. Measured 2026-11-29: two
    rank-0 rings established to the peer, 9.7 + 8.8 GiB resident on a 24 GiB Mac,
    swap at 92% — which is what halved the advertised window to 24,000. The
    supervisor's own child is not a leak; a second server is, and only the count
    can tell them apart.
    """
    shell = shell or Shell(cluster)
    leaks: list[Leak] = []
    supervised = supervisor_running()
    if supervised:
        # One server belongs to the supervisor; any beyond that lost their client.
        # Matched by ppid rather than by position in `pgrep` output, which is not
        # ordered by age.
        #
        # This used to return early unless `api.healthy` — but an idle supervisor
        # with no model loaded IS unhealthy (it answers 503 by design), so every
        # quiet morning hid the orphans this function exists to find. The
        # supervisor's own child is identified by parentage, not by health, so
        # health is not needed to exclude it.
        own = _supervisor_children()
        for pid, age, lstart in _local_server_pids():
            if pid in own:
                continue
            leaks.append(
                Leak(
                    pid=pid,
                    where="this Mac",
                    age=age,
                    lstart=lstart,
                    detail="orphaned beside a live supervisor",
                )
            )
        # A ring port held by someone OTHER than the supervisor's own rank 0
        # still breaks the next start, so it is reported here too. It must be
        # the holder that decides, not the port: a supervised SHARDED pair
        # legitimately holds 5555, and reporting the port alone would flag every
        # healthy pair.
        # `_listening_pids` answers with lsof's text, `_supervisor_children`
        # with ints from `ps`; compare as text so the two agree.
        holders = {str(pid) for pid in _listening_pids(cluster.ring_port)}
        stray = holders - {str(pid) for pid in own}
        if stray:
            leaks.append(
                Leak(
                    pid=0,
                    where=f"port {cluster.ring_port}",
                    detail=f"ring port held by pid(s) {', '.join(sorted(stray))}, not the supervisor's rank 0",
                )
            )
        return leaks

    serving = api.healthy(cluster)
    if not serving:
        for pid, age, lstart in _local_server_pids():
            leaks.append(
                Leak(
                    pid=pid,
                    where="this Mac",
                    age=age,
                    lstart=lstart,
                    detail="not answering on its API",
                )
            )
        if shell.peer_running():
            leaks.append(Leak(pid=0, where="peer", detail="peer worker still running"))

    # A bound ring port with nothing serving means a rank 0 that lost its client.
    if not serving and not _port_free(cluster.ring_port):
        leaks.append(
            Leak(
                pid=0,
                where=f"port {cluster.ring_port}",
                detail="ring port held while nothing serves",
            )
        )

    return leaks


def _kill_leaked_process(pid: int, lstart: str, *, grace: float = 5.0) -> None:
    """SIGTERM then SIGKILL the process group of one leaked pid, if identity holds.

    Compare-and-kill: `lstart` was captured when the leak was identified. A
    different, or now unreadable, start stamp means the pid has been reused by an
    unrelated process, so nothing is signalled.

    The ladder is SIGTERM, wait `grace`, then SIGKILL, matching `_stop_process` in
    supervisor.py and systemd's KillSignal/FinalKillSignal pair. A leaked server
    gets the chance to release the ring port and flush its log before it is
    hard-killed; only a server that ignores the term escalates. Measured
    behaviour of `mlx_lm.server` is to exit on SIGTERM in well under a second.

    The GROUP is signalled, not just the pid, because a leaked `server_shim` can
    hold the real server as a child; killing the parent alone would leave the
    child holding the ring port. A server that lost its own session would share
    the supervisor's group, though, and signalling that group is suicide, so that
    case signals the one pid instead.
    """
    if not lstart or _process_lstart(pid) != lstart:
        return
    try:
        pgid = os.getpgid(pid)
        own_group = pgid == os.getpgrp()

        def send(sig: int) -> None:
            if own_group:
                os.kill(pid, sig)
            else:
                os.killpg(pgid, sig)

        send(signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            time.sleep(0.1)
            if _process_lstart(pid) != lstart:
                return  # gone, or replaced; either way the leak is not there
        send(signal.SIGKILL)
    except ProcessLookupError:
        # Gone between the start-time check and the signal: the outcome the
        # caller wanted, so it is not an error.
        return


def kill_leaks(cluster: Cluster = CLUSTER_DEFAULT, *, shell: Shell | None = None) -> list[Leak]:
    """Kill the leaked servers `find_leaks` found, returning what was found.

    Exactly the LOCAL pids, by number, never a blanket `pkill -f`: the pattern
    also matches a live, healthy server, and an unrelated process whose command
    line merely contains it. A peer leak (`pid=0`) and a ring-port leak
    (`pid=0`) are reported in the return value and never auto-killed — the peer
    is a different machine the owner did not cede to this command.
    """
    shell = shell or Shell(cluster)
    leaks = find_leaks(cluster, shell=shell)
    for leak in leaks:
        if leak.pid > 0:
            _kill_leaked_process(leak.pid, leak.lstart)
    return leaks


def _port_holder(port: int) -> str:
    """Process holding a local TCP port, for a diagnostic message."""
    out = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    lines = [line for line in out.splitlines()[1:] if line.strip()]
    return lines[0].split()[0] if lines else ""
