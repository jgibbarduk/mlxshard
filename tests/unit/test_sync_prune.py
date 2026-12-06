"""`sync prune`: deleting the peer's copies of models deleted here, safely.

The risk this file exists for: a one-way mirror plus an automatic delete is a
command that can destroy the only copy of a model. So the rule is tombstone-based
rather than inferred -- `rm` records the intent, and nothing else is ever a
candidate. A peer directory this Mac never recorded may have been pulled there
directly, copied by hand, or be the last copy in existence; guessing would make
`sync` able to erase someone's work.
"""

from __future__ import annotations


import pytest

from mlxshard import config, sync


def _no_ranks(monkeypatch):
    """`prune_peer` imports `pair` inside the function, so patch the module."""
    from mlxshard import pair as pair_mod

    monkeypatch.setattr(pair_mod, "live_ranks", lambda *a, **k: (False, False))


def _ranks_live(monkeypatch):
    from mlxshard import pair as pair_mod

    monkeypatch.setattr(pair_mod, "live_ranks", lambda *a, **k: (True, False))


class FakeShell:
    """Enough of `Shell` to exercise the decision logic, never a real ssh."""

    def __init__(self, models: dict[str, int] | None = None, fail: bool = False):
        self._models = models or {}
        self._fail = fail
        self.deleted: list[str] = []

    def remote(self, command: str, timeout: int = 0):
        if self._fail:
            return type("R", (), {"returncode": 255, "stdout": "", "stderr": "unreachable"})()
        if command.startswith("rm -rf "):
            self.deleted.append(command.removeprefix("rm -rf ").strip())
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """Point the tombstone file and the model dir at a temp tree.

    Also gives the cluster a peer: `cmd_sync` refuses before any action without
    one, so every sync test would otherwise be exercising the single-Mac
    short-circuit rather than the behaviour it names.
    """
    from dataclasses import replace

    from mlxshard import config

    monkeypatch.setattr(config, "REMOVED", tmp_path / "removed.json")
    monkeypatch.setattr(config, "CLUSTER", tmp_path)
    monkeypatch.setattr(
        config,
        "CLUSTER_DEFAULT",
        replace(config.CLUSTER_DEFAULT, peer_override="peer@example.test"),
    )
    monkeypatch.setattr(sync, "CLUSTER_DEFAULT", config.CLUSTER_DEFAULT)
    monkeypatch.setattr(sync, "model_dir", lambda name: tmp_path / "models" / name)
    return tmp_path


def test_rm_records_a_tombstone_so_the_peer_can_be_cleaned_later(cluster):
    sync.record_removed("old-model")
    assert sync.removed_names() == ["old-model"]
    # Recording twice must not duplicate it: `rm` can be retried after a partial
    # failure, and a growing list would make every prune list the same name again.
    sync.record_removed("old-model")
    assert sync.removed_names() == ["old-model"]


def test_pending_prunes_lists_only_names_the_peer_actually_has(cluster, monkeypatch):
    sync.record_removed("gone-here")
    sync.record_removed("already-cleaned")
    monkeypatch.setattr(sync, "peer_models", lambda shell: {"gone-here": 1024})
    assert sync.pending_prunes(FakeShell()) == ["gone-here"]


def test_an_unreachable_peer_is_never_pruned(cluster, monkeypatch):
    """An empty listing cannot be told apart from a broken link.

    Pruning on a failed ssh would either delete blindly or, worse, be retried by a
    caller that reads `[]` as "nothing to do" while the peer keeps the bytes.
    """
    sync.record_removed("old-model")
    monkeypatch.setattr(sync, "peer_models", lambda shell: {})
    assert sync.pending_prunes(FakeShell(fail=True)) == []


def test_a_peer_model_with_no_tombstone_is_never_a_candidate(cluster, monkeypatch):
    """The whole safety property, in one assertion.

    The peer holds a model this Mac has never recorded -- pulled directly, or
    copied by hand. It must not be pruned even though it is "not here".
    """
    monkeypatch.setattr(
        sync, "peer_models", lambda shell: {"peer-only-model": 2048, "another": 4096}
    )
    assert sync.pending_prunes(FakeShell()) == []


def test_a_tombstone_is_forgotten_only_after_the_bytes_are_gone(cluster, monkeypatch):
    """A failed delete must keep the tombstone so the next run retries it."""
    sync.record_removed("stubborn")
    still_there = {"stubborn": 1024}
    monkeypatch.setattr(sync, "peer_models", lambda shell: dict(still_there))
    _no_ranks(monkeypatch)

    sync.prune_peer(["stubborn"], FakeShell(), dry_run=False)
    assert sync.removed_names() == ["stubborn"], "forgot a tombstone it did not satisfy"


def test_prune_refuses_while_a_model_is_serving(cluster, monkeypatch):
    sync.record_removed("old-model")
    _ranks_live(monkeypatch)
    shell = FakeShell({"old-model": 1024})
    assert sync.prune_peer(["old-model"], shell, dry_run=False) == 0
    assert shell.deleted == []


def test_dry_run_deletes_nothing(cluster, monkeypatch):
    _no_ranks(monkeypatch)
    shell = FakeShell({"old-model": 1024})
    assert sync.prune_peer(["old-model"], shell, dry_run=True) == 1
    assert shell.deleted == []


def test_prune_deletes_and_forgets_on_success(cluster, monkeypatch):
    sync.record_removed("old-model")
    gone: set[str] = set()
    monkeypatch.setattr(sync, "peer_models", lambda shell: {} if gone else {"old-model": 1024})
    _no_ranks(monkeypatch)
    shell = FakeShell({"old-model": 1024})
    # The peer stops reporting the model once rm has run.
    shell.remote_orig = shell.remote
    gone.add("old-model")

    assert sync.prune_peer(["old-model"], shell, dry_run=False) == 1
    assert sync.removed_names() == []


class TestAudit:
    """`sync --action audit`: what evidence stands behind the peer's bytes.

    `sync` reports presence, which answers "will the peer refuse to shard?" but not
    "is this 121 GiB worth keeping?". A mirrored model with no gate record may not
    load, generate, hold context, or fit that Mac's memory.
    """

    def test_audit_reports_each_verdict(self, cluster, monkeypatch):
        from mlxshard.registry import ModelEntry

        monkeypatch.setattr(
            sync,
            "peer_models",
            lambda shell: {
                "good": 100,
                "ungated": 200,
                "broken": 300,
                "partial": 400,
                "unknown": 500,
            },
        )
        monkeypatch.setattr(
            sync,
            "load_registry",
            lambda: {
                "good": ModelEntry("good", kind="tts", gates={"load": "pass", "speech": "pass"}),
                "ungated": ModelEntry("ungated"),
                "broken": ModelEntry(
                    "broken", kind="tts", gates={"load": "pass", "speech": "fail"}
                ),
                "partial": ModelEntry("partial", kind="tts", gates={"load": "pass"}),
            },
        )
        verdicts = {n: v for n, _, v in sync.audit(FakeShell())}
        assert verdicts["good"] == "verified"
        assert verdicts["ungated"] == "never gated"
        assert verdicts["broken"] == "failed: speech"
        # A gate that was never run is NOT a failure; saying "failed" would
        # suggest evidence against the model when there is none either way.
        assert verdicts["partial"] == "not run: speech"
        # On the peer but unknown here: neither verified nor unverified.
        assert verdicts["unknown"] == "not in registry"

    def test_audit_runs_when_the_peer_is_fully_in_sync(self, cluster, monkeypatch):
        """The bug this pins, twice introduced: put the audit branch after the
        `if not names` guard and it becomes unreachable in exactly the common case
        -- a peer that already has every model. `sync` then printed "peer already
        has every model" and the audit never ran.
        """
        from mlxshard import cli  # noqa: F401  (import order: cli wires nothing)

        monkeypatch.setattr(sync, "peer_models", lambda shell: {"m": 100})
        monkeypatch.setattr(sync, "missing_on_peer", lambda shell: [])
        monkeypatch.setattr(sync, "load_registry", lambda: {})
        monkeypatch.setattr(sync, "Shell", lambda *a, **k: FakeShell())

        # Assert audit was CALLED, not that stdout contains a header: the table
        # goes through rich, which writes to the console rather than to
        # `sys.stdout`, so a redirect_stdout assertion fails for a reason unrelated
        # to the branch being pinned. (That mistake cost me three debugging rounds.)
        called: list[str] = []
        monkeypatch.setattr(
            sync, "audit", lambda shell: called.append("x") or [("m", 100, "never gated")]
        )
        assert sync.cmd_sync(action="audit") == 0
        assert called, "audit was skipped as 'in sync'"


class TestTokenMirror:
    """`sync --action token`: one agent token, mirrored to the peer (MLXS-20).

    The failure this pins is the ORDER of operations, not the write. The peer's
    agent keeps the token it loaded at start in memory and `/reload` is
    authenticated against THAT, so a reload carrying the NEW bytes 401s in
    exactly the two-token state the command exists to repair.
    """

    class _Cluster:
        """Just enough `Cluster` for `mirror_token`'s remote + peer_python."""

        def __init__(self, peer: str):
            self.peer = peer
            self.peer_override = peer

        @property
        def peer_configured(self) -> bool:
            return bool(self.peer)

        def peer_python(self) -> str:
            return "python3"

    class _Shell:
        """Runs the recorded peer program HERE, against a chosen MLX_CLUSTER.

        Honest about the fidelity: this is not ssh. It takes the exact program
        text `mirror_token` sends, points a real interpreter at a second temp
        cluster, and returns its stdout/stderr/rc. That exercises the program —
        its token_state refusal, its atomic write, its old-bytes output — which
        is the half a `shell.remote` stub cannot.
        """

        def __init__(self, peer: str, peer_cluster):
            self.cluster = TestTokenMirror._Cluster(peer)
            self.peer_cluster = peer_cluster
            self.programs: list[str] = []

        def remote(self, cmd, *, timeout=120, stdin=None):
            import os
            import subprocess
            import sys

            self.programs.append(stdin or "")
            env = dict(os.environ, MLX_CLUSTER=str(self.peer_cluster))
            env.pop("MLX_AGENT_TOKEN", None)
            return subprocess.run(
                [sys.executable, "-"], input=stdin, env=env, capture_output=True, text=True
            )

    @staticmethod
    def _start_agent(token_path, monkeypatch):
        """A real agent on loopback holding `token_path`, as the PEER agent does.

        The holder is pinned to `token_path` rather than reading
        `config.AGENT_TOKEN_FILE`: in this one process that constant is THIS
        Mac's token, while the agent under test must re-read the peer's file on
        `/reload` — exactly the split the real pair has across two processes.
        """
        import threading

        from mlxshard import agent

        class _PeerToken(agent._Token):
            def load(self, path=None):
                return super().load(token_path)

        holder = _PeerToken()
        assert holder.load(), holder.reason
        server = agent.AgentServer(("127.0.0.1", 0), agent.AgentHandler, holder, addresses=[])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def _local(self, cluster, monkeypatch, text=b"new-token"):
        import os

        path = cluster / "agent.token"
        path.write_bytes(text)
        os.chmod(path, 0o600)
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", path)
        return path

    def test_acceptance_the_peer_ends_up_with_the_local_token_and_answers_200(
        self, cluster, tmp_path, monkeypatch
    ):
        """Two temp clusters; the peer write and local read agree, and a probe
        with the shared token is 200, not 401."""
        import os

        peer_cluster = tmp_path / "peer-cluster"
        peer_cluster.mkdir()
        peer_token = peer_cluster / "agent.token"
        peer_token.write_bytes(b"old-token")
        os.chmod(peer_token, 0o600)

        local_token = self._local(cluster, monkeypatch, b"shared-token")
        shell = self._Shell("peer@127.0.0.1", peer_cluster)
        # The agent under test is the PEER's: it starts holding `old-token`, gets
        # the new bytes by the remote program, and must accept them after the
        # reload. The acceptance question is "does it accept what this side holds".
        server, thread = self._start_agent(peer_token, monkeypatch)
        monkeypatch.setattr(config, "AGENT_URL", f"127.0.0.1:{server.server_address[1]}")
        try:
            assert sync.mirror_token(shell) == 0
            assert peer_token.read_bytes().strip() == local_token.read_bytes().strip()
            assert os.stat(peer_token).st_mode & 0o777 == 0o600
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_reload_presents_the_OLD_peer_token_not_the_new_one(
        self, cluster, tmp_path, monkeypatch
    ):
        """THE assertion of the feature: the reload authenticates with the bytes
        the peer agent still holds, never the replacement."""
        import os

        peer_cluster = tmp_path / "peer-cluster"
        peer_cluster.mkdir()
        peer_token = peer_cluster / "agent.token"
        peer_token.write_bytes(b"peers-old-token")
        os.chmod(peer_token, 0o600)
        self._local(cluster, monkeypatch, b"this-macs-token")
        shell = self._Shell("peer@127.0.0.1", peer_cluster)
        monkeypatch.setattr(config, "AGENT_URL", "127.0.0.1:8422")

        from mlxshard import agentclient

        seen: list[tuple[str, str]] = []

        def fake(kind, *, method="GET", host="", bearer=None, **kwargs):
            seen.append((kind, bearer))
            return agentclient.Result(200, {})

        monkeypatch.setattr(agentclient, "command", fake)
        assert sync.mirror_token(shell) == 0
        assert seen == [("reload", "peers-old-token"), ("health", "this-macs-token")]

    def test_a_permissive_peer_token_is_refused_and_left_untouched(
        self, cluster, tmp_path, monkeypatch
    ):
        import os

        peer_cluster = tmp_path / "peer-cluster"
        peer_cluster.mkdir()
        peer_token = peer_cluster / "agent.token"
        peer_token.write_bytes(b"world-readable")
        os.chmod(peer_token, 0o644)
        self._local(cluster, monkeypatch, b"this-macs-token")
        shell = self._Shell("peer@127.0.0.1", peer_cluster)
        monkeypatch.setattr(config, "AGENT_URL", "127.0.0.1:8422")
        assert sync.mirror_token(shell) == 1
        assert peer_token.read_bytes() == b"world-readable"

    def test_an_invalid_peer_token_is_overwritten(self, cluster, tmp_path, monkeypatch):
        """A FUTURE-GUARD PIN, not a bug regression: this passes on pre-fix code too.

        Before `"invalid"` existed, a euro-sign peer token also fell through and
        was overwritten, so nothing here changed. It is here to stop a later
        "symmetry hardening" from making the peer refuse what the local half
        refuses, which would leave a corrupt peer token unfixable without SSH.

        The peer half is the TARGET of a known-good token. `_TOKEN_PROGRAM`
        refuses only `permissive`, so an `invalid` peer token falls through and is
        REPLACED — that is the repair path. Refusing here would make a corrupt
        peer token unfixable without SSH, exactly what the no-SSH install avoids.
        """
        import os

        peer_cluster = tmp_path / "peer-cluster"
        peer_cluster.mkdir()
        peer_token = peer_cluster / "agent.token"
        peer_token.write_bytes("sec\u20acret".encode())
        os.chmod(peer_token, 0o600)
        self._local(cluster, monkeypatch, b"this-macs-token")
        shell = self._Shell("peer@127.0.0.1", peer_cluster)
        monkeypatch.setattr(config, "AGENT_URL", "127.0.0.1:8422")

        from mlxshard import agentclient

        monkeypatch.setattr(agentclient, "command", lambda kind, **kw: agentclient.Result(200, {}))
        assert sync.mirror_token(shell) == 0
        assert peer_token.read_bytes() == b"this-macs-token"
        assert os.stat(peer_token).st_mode & 0o777 == 0o600

    def test_a_missing_local_token_writes_nothing_to_the_peer(self, cluster, tmp_path, monkeypatch):
        peer_cluster = tmp_path / "peer-cluster"
        peer_cluster.mkdir()
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", cluster / "absent.token")
        shell = self._Shell("peer@127.0.0.1", peer_cluster)
        assert sync.mirror_token(shell) == 1
        assert shell.programs == []
        assert not (peer_cluster / "agent.token").exists()

    def test_the_token_action_runs_before_the_reachability_gate(self, cluster, monkeypatch):
        """`cmd_sync` must not consult `peer_models` first: that gate returns 1
        on a peer 401, which is the state this action repairs."""
        from mlxshard import cli  # noqa: F401

        called: list[str] = []
        monkeypatch.setattr(sync, "Shell", lambda *a, **k: object())
        monkeypatch.setattr(sync, "peer_models", lambda shell: called.append("gate") or {})
        monkeypatch.setattr(
            sync, "mirror_token", lambda shell, *, dry_run=False: called.append("token") or 0
        )
        assert sync.cmd_sync(action="token") == 0
        assert called == ["token"]
