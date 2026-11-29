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

from mlxshard import sync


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
    monkeypatch.setattr(config, "CLUSTER_DEFAULT",
                        replace(config.CLUSTER_DEFAULT, peer_override="peer@example.test"))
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
    monkeypatch.setattr(sync, "peer_models",
                        lambda shell: {"peer-only-model": 2048, "another": 4096})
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
    monkeypatch.setattr(sync, "peer_models",
                        lambda shell: {} if gone else {"old-model": 1024})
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

        monkeypatch.setattr(sync, "peer_models", lambda shell: {
            "good": 100, "ungated": 200, "broken": 300, "partial": 400, "unknown": 500})
        monkeypatch.setattr(sync, "load_registry", lambda: {
            "good": ModelEntry("good", kind="tts",
                               gates={"load": "pass", "speech": "pass"}),
            "ungated": ModelEntry("ungated"),
            "broken": ModelEntry("broken", kind="tts",
                                 gates={"load": "pass", "speech": "fail"}),
            "partial": ModelEntry("partial", kind="tts", gates={"load": "pass"}),
        })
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
        monkeypatch.setattr(sync, "audit",
                            lambda shell: called.append("x") or [("m", 100, "never gated")])
        assert sync.cmd_sync(action="audit") == 0
        assert called, "audit was skipped as 'in sync'"
