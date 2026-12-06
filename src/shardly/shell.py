"""Process and ssh plumbing. The only module that touches the machines.

Two transport directions, deliberately different:

* **reads** (state, memory, models, free, address, has) go through `probe`, an
  HTTP call to the peer's agent. There is no ssh branch: an agent that cannot
  answer returns None and every caller has a conservative default for it.
* **writes/mutations** (kill, start, the detached rank 1, the hostfile) still go
  over ssh. They are rare, privileged and a separate decision; `remote_detached`
  documents why the held session is load-bearing for the ring.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import agentclient, config
from .config import Cluster, CLUSTER_DEFAULT, RANK1_LOG, SERVER_PATTERN

#: Where rank 1's output goes. `LOG_DIR` is created on write; the path itself is
#: defined once in `config` so `pair` and `Taskfile.yml` cannot drift from it.


#: Exit code for "there is no peer to run this on", distinct from ssh's 255 so a
#: caller can tell a missing configuration from an unreachable machine.
NO_PEER_RC = 254


#: Per-question budgets, one definition per question.
#:
#: The local half and the agent half of every probe must use the SAME bound: a
#: `du` listing of the peer that is allowed 120 s while the identical listing
#: here is allowed 60 is two answers to one question, and raising one leaves the
#: other behind. A single short bound is wrong for the other reason: `models`
#: walks every model directory with `du`, which legitimately takes minutes over
#: hundreds of gigabytes, and `du` on a sleeping volume stalls. 5 s there would
#: report an empty peer and make `sync` believe everything needs mirroring.
PROBE_BUDGETS: dict[str, float] = {
    "state": 30.0,
    "memory": 60.0,
    "models": 120.0,
    "free": 60.0,
    "address": 30.0,
    "has": 60.0,
    "processes": 30.0,
    # The lifecycle verbs are NOT probes: they wait behind a cold model load
    # (`start`) or a full teardown of both ranks (`stop`). Their budgets are the
    # supervisor's own worst-case arithmetic, read from `supervisor` rather than
    # re-typed here, so there is one derivation. Without these entries they fell
    # to `DEFAULT_PROBE_BUDGET` (5 s): `shardly agent start` gave up after five
    # seconds while the model came up thirty to six hundred seconds later, and
    # printed "unreachable" — the exact misdiagnosis the relay budgets prevent,
    # reintroduced on the CLI leg.
}

#: The budget for a question with no entry in `PROBE_BUDGETS`: long enough for a
#: loaded Mac to answer a cheap question, short enough that a sleeping one
#: cannot stall a CLI. This is the read path's only transport.
DEFAULT_PROBE_BUDGET = 5.0


def probe_budget(kind: str) -> float:
    """The budget for one question: its own figure, or the short default.

    `start`/`stop` are answered from `supervisor` lazily: `supervisor` imports
    this module at module level, so a module-level import here would be a cycle.
    The constants live beside the waits they are derived from (`STARTUP_TIMEOUT`,
    `pair.stop`'s timeouts) rather than in `config`, which `supervisor` imports —
    putting them there would separate the derivation from the code it describes
    and make `config` re-encode supervisor internals.
    """
    if kind in ("start", "stop"):
        from . import supervisor

        return supervisor.START_BUDGET if kind == "start" else supervisor.STOP_BUDGET
    return PROBE_BUDGETS.get(kind, DEFAULT_PROBE_BUDGET)


def log(msg: str) -> None:
    """Progress to stderr, so command output stays pipeable."""
    print(msg, file=sys.stderr, flush=True)


#: The interpreter probe every working-set question sends, on stdin.
#:
#: One definition for both machines and both sides of the pair: this machine's
#: ceiling and the peer's must be measured by the identical expression, or the
#: memory gate compares two numbers it obtained two different ways.
SHARDLY_WORKING_SET_PROBE = (
    "import mlx.core as mx\nprint(int(mx.device_info()['max_recommended_working_set_size']))\n"
)


def last_integer_line(text: str) -> int:
    """The last line of `text` that is a bare integer, or 0.

    The working-set probes print one number, but a serving venv may emit warnings
    on stderr or, when merged, on stdout; the real answer is the last number.
    """
    for line in reversed((text or "").splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    return 0


def local_pgrep(shell: object, pattern: str) -> list[str]:
    """Matching pids on THIS machine, from `pgrep -f` with argv, never a shell.

    ONE definition of "ask pgrep locally": the argv policy (the pattern is data,
    never code — interpolating it into `sh -c` would let a pattern carrying `;`
    or `$(...)` run as code) and the NUL guard (execve raises ValueError for a
    NUL, and a probe must answer, not raise) live here, so `local_running` and
    the agent's `/processes` cannot disagree about either.
    """
    if "\x00" in pattern:
        return []
    local = getattr(shell, "local", None)
    if local is None:
        return []
    result = local(["pgrep", "-f", pattern], timeout=30)
    if result.returncode != 0:
        return []
    return [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]


def local_running(shell: object, pattern: str) -> bool:
    """True when THIS machine has a process matching `pattern` (a regex).

    The boolean form of `local_pgrep`, which owns the argv and NUL policy.
    """
    return bool(local_pgrep(shell, pattern))


def transport_answer(shell: object, kind: str, **params) -> dict | None:
    """A transport answer from `shell`, or None when it has none.

    One place decides what "this Shell cannot answer that question" means, so
    `pair`, `sync` and `models` cannot each grow their own opinion. Callers keep
    their existing defaults for None: {} models, 0 bytes, present=True.
    """
    probe = getattr(shell, "probe", None)
    if probe is None:
        return None
    answer = probe(kind, **params)
    return answer if isinstance(answer, dict) else None


def int_field(answer: dict, key: str, default: int) -> int:
    """`answer[key]` as an int, or `default` when it is absent or not an int.

    One definition of "this answer carries a valid byte count", because
    working-set and free-space disagreeing about that is the exact drift the
    transport seam exists to prevent. `bool` is excluded deliberately: `True`
    is an `int` in Python, and a payload with `{"bytes": true}` is malformed,
    not a one-byte answer.
    """
    value = answer.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def run_shell_local(
    shell: object, command: str, *, timeout: float = 30, stdin: str | None = None
) -> subprocess.CompletedProcess:
    """Run one shell command string on THIS machine through the Shell seam.

    The local half of every probe. It goes through `Shell.local` rather than a
    second `subprocess.run` so the one module allowed to touch a machine stays
    the one module that does; a caller with no local runner (a test double, a
    bare object) gets the same failure shape as an unreachable peer instead of
    an AttributeError.
    """
    local = getattr(shell, "local", None)
    if local is None:
        return subprocess.CompletedProcess(
            ["/bin/sh", "-c", command],
            NO_PEER_RC,
            "",
            "no local runner on this shell",
        )
    return local(["/bin/sh", "-c", command], timeout=timeout, stdin=stdin)


def _open_log(path: str):
    """Open a log for a child's stdout in APPEND mode, creating its directory.

    Append, not truncate. Truncating destroyed the only evidence of every crash
    that mattered: a rank that dies mid-prefill is restarted, the restart wipes
    the file, and the failure that killed it is gone before anyone reads it. That
    is why a 40k-token prefill death left no traceback to look at — only a server
    that had stopped answering.

    One opener for both detached children, because the two had their own
    `open(path, "wb")` inline. The directory now exists (`~/shardly-cluster/logs`),
    which also means a fixed-name file under `/tmp` can no longer be pre-created
    as a symlink by another local user before we open it.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return open(path, "ab")


class Shell:
    """Local plus peer command execution, bound to one Cluster."""

    def __init__(self, cluster: Cluster = CLUSTER_DEFAULT) -> None:
        self.cluster = cluster
        #: The ssh child holding rank 1 open; see remote_detached.
        self._rank1: subprocess.Popen | None = None

    def local(
        self, cmd: Sequence[str], *, timeout: float = 120, stdin: str | None = None
    ) -> subprocess.CompletedProcess:
        """Run a local command, capturing output. Never raises on exit code."""
        try:
            return subprocess.run(
                list(cmd),
                capture_output=True,
                text=True,
                timeout=timeout,
                input=stdin,
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(list(cmd), 124, "", f"timeout: {exc}")

    def remote(
        self, cmd: str, *, timeout: float = 120, stdin: str | None = None
    ) -> subprocess.CompletedProcess:
        """Run a shell command on the peer with a usable PATH.

        No peer configured is not an ssh failure: there is nobody to ask. It
        returns the same shape as a failed remote command — rc `NO_PEER_RC`, a
        message naming the missing setting — so every caller's existing "the
        probe did not run" path handles it without a second special case.
        """
        if not self.cluster.peer_configured:
            return subprocess.CompletedProcess(
                ["ssh"],
                NO_PEER_RC,
                "",
                "no peer configured: set SHARDLY_PEER to an ssh target",
            )
        full = f"export PATH={self.cluster.remote_path}; {cmd}"
        return self.local(
            ["ssh", "-o", "BatchMode=yes", self.cluster.peer, full],
            timeout=timeout,
            stdin=stdin,
        )

    def spawn(
        self, cmd: Sequence[str], *, log_path: str, env: dict[str, str] | None = None
    ) -> subprocess.Popen:
        """Start a detached long-lived process whose output goes to a file."""
        handle = _open_log(log_path)
        try:
            return subprocess.Popen(
                list(cmd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        finally:
            handle.close()  # the child keeps its own descriptor

    def remote_detached(self, cmd: str, *, timeout: float = 60) -> None:
        """Start rank 1 on the peer inside an ssh session this process holds open.

        Deliberately NOT `nohup {cmd} &` followed by an ssh exit. Measured on
        this pair: a rank 1 orphaned that way (ppid=1, no controlling session)
        has its every connect denied by the peer's NECP policy engine before a
        SYN reaches the wire -- `errno=65 EHOSTUNREACH` in 0.000 s, a
        `reason: NECP` kernel entry, and `TCP NECP not allowed` incremented once
        per attempt. Rank 1 then reports a stale `errno 60` from MLX's retry
        loop and the pair never forms.

        Holding the ssh child alive keeps rank 1 attributed to a real session
        for as long as it runs, which the measured A/B (3/3 each way) showed is
        what makes the ring connect. The `Popen` is retained on the instance so
        it is not garbage collected, which would close the channel and orphan
        the peer again.

        Re-measured 2026-11-29, because "session attribution" invites the
        obvious retry: a launchd job is a real session, so it ought to work.
        It does not, and a launchd *agent* is the wrong test of the question --
        Apple's TN3179 exempts launchd *daemons* (system domain, root) and
        ssh/Terminal children, and explicitly EXCLUDES launchd agents. A
        `gui/$UID` agent running rank 1 reproduced the failure in a different
        shape than the paragraph above predicts: no NECP kernel entry and no
        instant EHOSTUNREACH, just the peer's TCP stuck in SYN_SENT until MLX
        timed out (`ring Couldn't connect (error: 60)`), while `nc` to the same
        10.99.0.1:5555 from an ssh shell on the same peer connected instantly.
        So the denial is real, but it presents as silence rather than a refusal
        -- which is why a timeout here is not evidence of an ordering bug.

        The untested routes out are a system LaunchDaemon (needs root on the
        peer) or the machine-wide `AllowedEthernetLocalNetworkAddresses` override
        for 10.99.0.0/24. Neither is tried here: both need sudo on the peer, and
        the held ssh session is one line that already works.
        """
        if not self.cluster.peer_configured:
            raise RuntimeError("no peer configured: set SHARDLY_PEER to an ssh target to shard")
        full = f"export PATH={self.cluster.remote_path}; exec {cmd}"
        handle = _open_log(RANK1_LOG)
        try:
            self._rank1 = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", self.cluster.peer, full],
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        finally:
            handle.close()  # the child keeps its own descriptor

    def rank1_failed(self) -> str:
        """'' while rank 1's ssh session is alive, else why it ended.

        A rank 1 that died at launch leaves the ssh child exited; without this
        the pair would look like a slow load rather than a failed peer.
        """
        if self._rank1 is None:
            return "rank 1 was never started"
        code = self._rank1.poll()
        if code is None:
            return ""
        return f"rank 1 exited with {code}; see peer {RANK1_LOG}"

    def probe(self, kind: str, *, timeout: float | None = None, **params) -> dict | None:
        """Ask the peer's agent one read-only question; None when it cannot answer.

        The seam group B completes. Every read-only peer probe now has one
        question ("state", "memory", "models", "free", "address", "has",
        "processes") and one answer shape, and each caller decides what a
        missing answer means. It never raises: `Shell.remote`'s NO_PEER_RC
        contract already taught every caller to depend on a value rather than
        an exception, and this keeps that property so the transport can change
        without touching them.

        Gated on the token file because that file is created by the agent's
        installer and by nothing else. Without it there is no agent to ask, and
        attempting a TCP connect anyway would add a connect timeout to every
        probe on every install that has not adopted the agent yet — a slow
        regression in place of the ssh call it is meant to replace.

        A peer the client cannot honestly dial (`SHARDLY_PEER` an ssh alias, a
        non-literal name, a URL) is reported on stderr before the None: the
        alternative is a silently empty peer, which is how a misconfigured
        `MLX_PEER` used to look like a healthy pair with no Thunderbolt address.
        """
        cluster = getattr(self, "cluster", None)
        if cluster is None or not cluster.peer_configured:
            return None
        if not agentclient.installed():
            return None
        host = config.peer_agent_host(cluster.peer)
        problem = agentclient.target_problem(host)
        if problem:
            log(f"agent: {problem}")
            return None
        return agentclient.probe(kind, host=host, timeout=timeout, **params)

    def peer_running(self, pattern: str = SERVER_PATTERN) -> bool:
        """True when the peer has a matching process.

        A READ, so it goes through the agent like the rest of the read path, via
        the general `processes` question rather than `/state` (which is fixed to
        SERVER_PATTERN and could not answer leak detection's other patterns).

        No answer means **False**, and that direction is chosen, not incidental.
        Both answers have a bad case:

        * False on a genuinely running peer hides a leak (a false negative).
          `doctor` checks health independently, so a real leak still surfaces.
        * True on an unreachable peer makes `peer_start` report "rank 1 already
          running" and skip a launch the pair needs, leaving it silently unformed.

        The second failure is worse and invisible, so an unanswerable question is
        False. Do not "fix" this to True.
        """
        answer = transport_answer(self, "processes", pattern=pattern)
        if answer is None:
            return False
        return bool(answer.get("running", False))

    def peer_kill(self, pattern: str = SERVER_PATTERN) -> None:
        """Kill matching peer processes, ignoring a missing one."""
        self.remote(f"pkill -9 -f '{pattern}' 2>/dev/null || true", timeout=30)
