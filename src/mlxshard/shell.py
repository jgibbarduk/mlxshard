"""Process and ssh plumbing. The only module that touches the machines."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import Cluster, CLUSTER_DEFAULT, RANK1_LOG, SERVER_PATTERN

#: Where rank 1's output goes. `LOG_DIR` is created on write; the path itself is
#: defined once in `config` so `pair` and `Taskfile.yml` cannot drift from it.


#: Exit code for "there is no peer to run this on", distinct from ssh's 255 so a
#: caller can tell a missing configuration from an unreachable machine.
NO_PEER_RC = 254


def log(msg: str) -> None:
    """Progress to stderr, so command output stays pipeable."""
    print(msg, file=sys.stderr, flush=True)


def _open_log(path: str):
    """Open a log for a child's stdout in APPEND mode, creating its directory.

    Append, not truncate. Truncating destroyed the only evidence of every crash
    that mattered: a rank that dies mid-prefill is restarted, the restart wipes
    the file, and the failure that killed it is gone before anyone reads it. That
    is why a 40k-token prefill death left no traceback to look at — only a server
    that had stopped answering.

    One opener for both detached children, because the two had their own
    `open(path, "wb")` inline. The directory now exists (`~/mlx-cluster/logs`),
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

    def local(self, cmd: Sequence[str], *, timeout: float = 120,
              stdin: str | None = None) -> subprocess.CompletedProcess:
        """Run a local command, capturing output. Never raises on exit code."""
        try:
            return subprocess.run(
                list(cmd), capture_output=True, text=True,
                timeout=timeout, input=stdin,
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(list(cmd), 124, "", f"timeout: {exc}")

    def remote(self, cmd: str, *, timeout: float = 120,
               stdin: str | None = None) -> subprocess.CompletedProcess:
        """Run a shell command on the peer with a usable PATH.

        No peer configured is not an ssh failure: there is nobody to ask. It
        returns the same shape as a failed remote command — rc `NO_PEER_RC`, a
        message naming the missing setting — so every caller's existing "the
        probe did not run" path handles it without a second special case.
        """
        if not self.cluster.peer_configured:
            return subprocess.CompletedProcess(
                ["ssh"], NO_PEER_RC,
                "", "no peer configured: set MLX_PEER to an ssh target",
            )
        full = f"export PATH={self.cluster.remote_path}; {cmd}"
        return self.local(
            ["ssh", "-o", "BatchMode=yes", self.cluster.peer, full],
            timeout=timeout, stdin=stdin,
        )

    def spawn(self, cmd: Sequence[str], *, log_path: str,
              env: dict[str, str] | None = None) -> subprocess.Popen:
        """Start a detached long-lived process whose output goes to a file."""
        handle = _open_log(log_path)
        try:
            return subprocess.Popen(
                list(cmd), env=env, stdout=handle, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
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
        """
        if not self.cluster.peer_configured:
            raise RuntimeError(
                "no peer configured: set MLX_PEER to an ssh target to shard"
            )
        full = f"export PATH={self.cluster.remote_path}; exec {cmd}"
        handle = _open_log(RANK1_LOG)
        try:
            self._rank1 = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", self.cluster.peer, full],
                stdout=handle, stderr=subprocess.STDOUT,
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

    def peer_running(self, pattern: str = SERVER_PATTERN) -> bool:
        """True when the peer has a matching process."""
        res = self.remote(f"pgrep -f '{pattern}' >/dev/null && echo up", timeout=30)
        return "up" in (res.stdout or "")

    def peer_kill(self, pattern: str = SERVER_PATTERN) -> None:
        """Kill matching peer processes, ignoring a missing one."""
        self.remote(f"pkill -9 -f '{pattern}' 2>/dev/null || true", timeout=30)
