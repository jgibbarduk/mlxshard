"""One delete authority: `config.is_deletable` and the five sites that ask it.

The risk this file exists for: `model_dir` guards a *name*, but a delete can
arrive with a path that never went through a join -- `entry.path` out of
`registry.json`, a tombstone read from `removed.json`, or the `sync prune`
argument. Measured before the change: `prune_peer([''])` sent
`rm -rf <peer models root>`, and `prune_peer(['.'])` raised an uncaught
`ValueError` out of the function instead of reporting one bad entry.

`is_deletable` is the single definition of "never delete the root". It is
inode-based because APFS is case-insensitive and `Path.resolve()` does not
canonicalise case: `.../Models` has the root's `st_dev`/`st_ino` while
`resolve() ==` is False.

**24 of these 27 tests fail against the pre-change tree; 3 pass there and are
supposed to.** They are the no-regression pins -- a normal subdirectory, a
symlinked external store, and a normal drafter must all still delete -- and they
exist to catch the guard misfiring in the *safe* direction, not to catch the
holes. The `is_deletable` unit tests fail at HEAD only as `AttributeError`,
because the function is new. Read the 24/3 split as "the holes are covered, and
the safe path is still safe", not "3 tests test nothing".
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mlxshard import config


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A temp models root wired into `config.MODELS` for the predicate."""
    root = tmp_path / "cluster" / "models"
    root.mkdir(parents=True)
    monkeypatch.setattr(config, "MODELS", root)
    return root


# --------------------------------------------------------------------------
# The predicate, measured per case
# --------------------------------------------------------------------------


class TestIsDeletable:
    def test_the_models_root_is_not_deletable(self, models):
        assert config.is_deletable(models) is False

    def test_a_trailing_dot_spelling_of_the_root_is_not_deletable(self, models):
        """`models/.` is the root by identity even though the text differs."""
        assert config.is_deletable(models / ".") is False

    def test_a_symlink_to_the_root_is_not_deletable(self, models, tmp_path):
        link = tmp_path / "alias"
        link.symlink_to(models)
        assert config.is_deletable(link) is False

    def test_a_differently_cased_spelling_of_the_root_is_not_deletable(self, models):
        """The measured hole a resolve-equality predicate leaves open.

        APFS is case-insensitive, so `.../Models` exists and is the root, while
        `Path('.../Models').resolve() == root.resolve()` is False. Skip only
        where the volume is case-sensitive, where the spelling does not exist.
        """
        variant = Path(str(models).upper())
        try:
            same = os.stat(variant).st_ino == os.stat(models).st_ino
        except OSError:
            pytest.skip("case-sensitive volume: the case variant is a different path")
        if not same:
            pytest.skip("case-sensitive volume: the case variant is a different path")
        assert config.is_deletable(variant) is False

    def test_a_symlink_loop_is_not_deletable(self, models, tmp_path):
        """Must not name `RuntimeError`: 3.12 raises it, 3.14 returns the loop path."""
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        assert config.is_deletable(loop) is False

    def test_a_real_subdirectory_is_deletable(self, models):
        child = models / "m"
        child.mkdir()
        assert config.is_deletable(child) is True

    def test_a_missing_subdirectory_is_deletable(self, models):
        """Deleting nothing is harmless; only the root and unknown identity refuse."""
        assert config.is_deletable(models / "absent") is True

    def test_a_missing_tail_that_still_names_the_root_is_not_deletable(self, models):
        assert config.is_deletable(models / "absent" / "..") is False

    def test_a_root_that_does_not_exist_leaves_a_real_path_deletable(self, tmp_path, monkeypatch):
        """An install with no `models/` yet must still be able to delete a store."""
        monkeypatch.setattr(config, "MODELS", tmp_path / "no-such-models")
        real = tmp_path / "store" / "m"
        real.mkdir(parents=True)
        assert config.is_deletable(real) is True


# --------------------------------------------------------------------------
# H3: `_delete_here` and the two smaller local sites
# --------------------------------------------------------------------------


@pytest.fixture
def cli_modules(models):
    from mlxshard import cli

    return cli


class TestDeleteHere:
    def test_the_models_root_frees_nothing(self, cli_modules, models):
        (models / "m").mkdir()
        (models / "m" / "w.safetensors").write_bytes(b"\0" * 64)
        assert cli_modules._delete_here(models) == 0
        assert (models / "m").exists(), "a refused delete must not touch any model"

    def test_a_symlink_resolving_to_the_root_frees_nothing(self, cli_modules, models, tmp_path):
        """The hole a target-only guard leaves: the link is not the root, `real` is."""
        link = tmp_path / "entry-link"
        link.symlink_to(models)
        assert cli_modules._delete_here(link) == 0
        assert link.is_symlink(), "the link must survive its own refusal"
        (models / "kept").mkdir()
        assert (models / "kept").is_dir()

    def test_a_symlink_loop_frees_nothing_and_does_not_raise(self, cli_modules, tmp_path, models):
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        assert cli_modules._delete_here(loop) == 0

    def test_a_normal_subdirectory_still_deletes_and_frees_its_bytes(self, cli_modules, models):
        child = models / "m"
        child.mkdir()
        (child / "w.safetensors").write_bytes(b"\0" * 4096)
        assert cli_modules._delete_here(child) == 4096
        assert not child.exists()

    def test_a_symlinked_external_store_still_deletes(self, cli_modules, models, tmp_path):
        real = tmp_path / "store" / "m"
        real.mkdir(parents=True)
        (real / "w.safetensors").write_bytes(b"\0" * 2048)
        link = models / "m"
        link.symlink_to(real)
        assert cli_modules._delete_here(link) == 2048
        assert not real.exists() and not link.is_symlink()


class TestDeleteOnPeerAndDrafter:
    def test_delete_on_peer_refuses_the_root_and_sends_nothing(self, cli_modules, models):
        sent: list[str] = []

        class Shell:
            def remote(self, command, timeout=0):
                sent.append(command)
                return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        assert cli_modules._delete_on_peer(Shell(), models) is False
        assert sent == [], "a refused peer delete must not run rm"

    def test_delete_on_peer_refuses_a_symlink_to_the_root(self, cli_modules, models, tmp_path):
        link = tmp_path / "alias"
        link.symlink_to(models)
        sent: list[str] = []

        class Shell:
            def remote(self, command, timeout=0):
                sent.append(command)
                return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        assert cli_modules._delete_on_peer(Shell(), link) is False
        assert sent == []

    def test_delete_here_refuses_a_drafter_that_is_the_root(self, cli_modules, models):
        (models / "kept").mkdir()
        assert cli_modules._delete_drafter(str(models)) == 0
        assert (models / "kept").exists()

    def test_a_normal_drafter_still_deletes(self, cli_modules, models):
        drafter = models / "m-drafter"
        drafter.mkdir()
        (drafter / "w").write_bytes(b"\0" * 128)
        assert cli_modules._delete_drafter(str(drafter)) == 128
        assert not drafter.exists()


# --------------------------------------------------------------------------
# H3, second layer: `cmd_rm` refuses before `drafter_for` scans
# --------------------------------------------------------------------------


def test_cmd_rm_refuses_the_root_before_scans_for_a_drafter(models, tmp_path, monkeypatch):
    """`drafter_for` iterates `resolved.parent`; a root target scans the cluster."""
    from mlxshard import cli, packed
    from mlxshard.registry import ModelEntry

    scanned: list[object] = []
    monkeypatch.setattr(packed, "drafter_for", lambda target: scanned.append(target) or None)
    monkeypatch.setattr(cli, "load_registry", lambda: {"m": ModelEntry(name="m", path=str(models))})
    monkeypatch.setattr(cli, "_stop_if_running", lambda name, shell: None)
    monkeypatch.setattr(cli, "Shell", lambda *a, **k: object())

    assert cli.cmd_rm("m") != 0
    assert scanned == [], "drafter_for ran against a root-sized parent"


def test_cmd_rm_refuses_a_symlink_entry_that_resolves_to_the_root(models, tmp_path, monkeypatch):
    from mlxshard import cli
    from mlxshard.registry import ModelEntry

    link = tmp_path / "entry-link"
    link.symlink_to(models)
    monkeypatch.setattr(cli, "load_registry", lambda: {"m": ModelEntry(name="m", path=str(link))})
    monkeypatch.setattr(cli, "_stop_if_running", lambda name, shell: None)
    monkeypatch.setattr(cli, "Shell", lambda *a, **k: object())
    (models / "kept").mkdir()

    assert cli.cmd_rm("m") != 0
    assert (models / "kept").exists()


# --------------------------------------------------------------------------
# H1/H2: `prune_peer` validates every name before sending anything
# --------------------------------------------------------------------------


class _PeerShell:
    """Records the exact commands `prune_peer` would send; never dials."""

    def __init__(self, models: dict[str, int] | None = None):
        self._models = models or {}
        self.deleted: list[str] = []

    def remote(self, command: str, timeout: int = 0):
        if command.startswith("rm -rf "):
            self.deleted.append(command.removeprefix("rm -rf ").strip())
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()


@pytest.fixture
def prune_env(tmp_path, monkeypatch):
    """Temp models root, temp tombstone file, and a peer that is not serving."""
    from dataclasses import replace

    from mlxshard import pair as pair_mod
    from mlxshard import sync

    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(config, "MODELS", root)
    monkeypatch.setattr(config, "REMOVED", tmp_path / "removed.json")
    monkeypatch.setattr(
        config,
        "CLUSTER_DEFAULT",
        replace(config.CLUSTER_DEFAULT, peer_override="peer@example.test"),
    )
    monkeypatch.setattr(sync, "CLUSTER_DEFAULT", config.CLUSTER_DEFAULT)
    monkeypatch.setattr(pair_mod, "live_ranks", lambda *a, **k: (False, False))
    # `peer_models` after an rm: the peer stops reporting the name.
    monkeypatch.setattr(sync, "peer_models", lambda shell: {})
    return sync, root


def test_prune_retains_the_tombstone_when_only_LOCAL_state_blocks_it(prune_env, tmp_path):
    """A self-symlink is repairable; the peer may still hold a real copy.

    `is_deletable` refuses because of the local filesystem, not because the name
    is permanently unusable. Forgetting here would lose the only record of a peer
    copy that still needs pruning, and nothing re-creates it. Fix the symlink and
    `pending_prunes` offers the name again.
    """
    sync, root = prune_env
    # A self-referential symlink at models/<name> resolves to itself, so
    # `model_dir(name)` succeeds but `is_deletable` refuses.
    (root / "blocked").symlink_to(root / "blocked")
    sync.record_removed("blocked")
    shell = _PeerShell()

    assert sync.prune_peer(["blocked"], shell, dry_run=False) == 0
    assert shell.deleted == [], "a locally-blocked name must not reach a peer rm"
    assert sync.removed_names() == ["blocked"], (
        "the tombstone must survive until the state is fixed"
    )


@pytest.mark.parametrize("name", ["", ".", "..", "/etc"])
def test_prune_refuses_an_unusable_name_and_forgets_the_tombstone(prune_env, name):
    """Measured at HEAD: `""` sent `rm -rf <peer models root>`; `"."` raised."""
    sync, _root = prune_env
    sync.record_removed(name)
    shell = _PeerShell()

    assert sync.prune_peer([name], shell, dry_run=False) == 0
    assert shell.deleted == [], f"{name!r} must not reach a peer rm"
    assert sync.removed_names() == [], "a refused name is forgotten, not retained"


def test_prune_refuses_the_bad_name_and_still_prunes_the_good_one(prune_env):
    sync, root = prune_env
    sync.record_removed(".")
    sync.record_removed("ok")
    shell = _PeerShell()

    assert sync.prune_peer([".", "ok"], shell, dry_run=False) == 1
    assert shell.deleted == [str(root / "ok")]
    # The refused name is forgotten, and so is the pruned one: nothing lists
    # tombstones, so a retained unusable name would be invisible residue.
    assert sync.removed_names() == []


def test_prune_dry_run_reports_a_refusal_without_sending_anything(prune_env):
    sync, _root = prune_env
    sync.record_removed("")
    shell = _PeerShell()
    assert sync.prune_peer([""], shell, dry_run=True) == 0
    assert shell.deleted == []
    assert sync.removed_names() == []


class TestPeerPullUsesTheChosenFiles:
    """C3: the peer downloaded the whole allowlist, not the plan's file set.

    `plan_pull` prices and selects an exact list; the peer used to be sent the
    glob allowlist unconditionally, so for a repo carrying several
    quantisations it fetched more than the model needs and different bytes from
    this Mac.
    """

    def _run(self, monkeypatch, files):
        from mlxshard import cli
        from mlxshard.models import PullPlan

        sent: dict[str, str] = {}

        class Shell:
            def remote(self, command, timeout=0, stdin=None):
                sent["program"] = stdin or ""
                return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        monkeypatch.setattr(cli, "Shell", Shell)
        plan = PullPlan(
            repo="me/Foo",
            name="Foo",
            revision="abc",
            total_bytes=0,
            free_bytes=0,
            files=files,
        )
        assert cli._pull_peer(plan) is True
        return sent["program"]

    def test_the_peers_download_is_the_chosen_files_not_the_glob_allowlist(self, monkeypatch):
        program = self._run(monkeypatch, ("config.json", "model-00001.safetensors"))
        assert "allow_patterns=['config.json', 'model-00001.safetensors']" in program
        # The glob fallback must not appear when an exact list exists.
        assert "*.safetensors" not in program
        assert "*.npz" not in program

    def test_an_unplanned_pull_still_falls_back_to_the_allowlist(self, monkeypatch):
        program = self._run(monkeypatch, ())
        assert "*.safetensors" in program
