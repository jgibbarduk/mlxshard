"""One seam: `flag -> omp write -> process start -> omp read`.

Each test pins a place the pipe used to lose the user's decision, or invent one:

* **C8** — `cmd_use` resolved the mode without the `--context` it then started
  with, so mode (chosen by context length) disagreed exactly when the flag
  mattered, and omp was told the single-Mac window for a sharded pair.
* **C13** — the supervisor discarded both the mode and the window, resolving its
  own from the weights path with no context at all.
* **C16** — `write_omp_entry` wrote whatever it was handed, including `0` and
  negatives, while `_reject_bad_context` guarded only the CLI.
"""

from __future__ import annotations

import json

import pytest

from mlxshard import cli, kinds, pair
from mlxshard import supervisor as sup
from mlxshard.config import GATES
from mlxshard.registry import ModelEntry


def _llm(name: str = "m", path: str = "/tmp/m") -> ModelEntry:
    return ModelEntry(name=name, path=path, gates=dict.fromkeys(GATES, "pass"), verified_at=1.0)


@pytest.fixture()
def defaults_file(tmp_path, monkeypatch):
    """`defaults.json` in the temp tree, so no test writes the developer's file."""
    import mlxshard.config as config

    target = tmp_path / "defaults.json"
    monkeypatch.setattr(config, "DEFAULTS", target)
    return target


class TestUseResolvesTheModeOnce:
    """`_serving_mode` answered `single` while `pair.start` answered `shard`.

    Measured on Qwen3-14B-4bit (fits one Mac):
    `_serving_mode(p, "")` = single but `_serving_mode(p, "", context_tokens=
    40000)` = shard. `cmd_use` asked the first, started with the second, and
    `_record_and_point_omp` then wrote a single-Mac window and label for a
    sharded pair.
    """

    def _run(self, monkeypatch, *, context, packed=False):
        writes: list[dict] = []
        started: list[dict] = []
        warnings: list[str] = []

        class Ok:
            ok = True
            detail = ""

        def serving_mode(path, mode, *, context_tokens=None, **kw):
            # The real rule, reduced: a context at or past the crossover shards.
            if context_tokens is not None and context_tokens >= 750:
                return "shard"
            return "single"

        monkeypatch.setattr(cli, "with_disk", lambda: {"m": _llm()})
        monkeypatch.setattr(cli.pair, "_serving_mode", serving_mode)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 48000)
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: writes.append(k) or True)
        monkeypatch.setattr(cli.kinds, "set_default", lambda k, n, **kw: True)
        monkeypatch.setattr(
            cli, "_warn_if_window_short", lambda name, entry, mode: warnings.append(mode)
        )
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: started.append(k) or Ok())
        monkeypatch.setattr("mlxshard.packed.is_packed", lambda p: packed)

        assert cli.cmd_use("m", context=context) == cli.EXIT_OK
        return writes, started, warnings

    def test_use_resolves_the_mode_with_the_context_it_was_given(self, monkeypatch):
        writes, started, _ = self._run(monkeypatch, context=40000)
        assert writes[0]["mode"] == "shard", "omp was told the single-Mac window"
        assert started[0]["mode"] == "shard", "started a mode `use` did not advertise"

    def test_the_warning_describes_the_mode_that_will_run(self, monkeypatch):
        _, _, warnings = self._run(monkeypatch, context=40000)
        assert warnings == ["shard"], "warned about a mode that will not run"

    def test_packed_weights_keep_the_users_mode(self, monkeypatch):
        """A GUARD for the regression the plan's fix would have introduced.

        `_serving_mode` decides by context length, which assumes sharding is
        available; a packed checkpoint has no `shard()` at all, and `pair.start`
        hard-refuses `mode == "shard"` for packed weights. Feeding it the resolved
        "shard" would refuse a model that serves today.
        """
        writes, started, _ = self._run(monkeypatch, context=40000, packed=True)
        assert writes[0]["mode"] == ""
        assert started[0]["mode"] == "", "the user's flag, not a meaningless resolution"


class TestTheSupervisorIsToldTheDecision:
    """`_hand_to_supervisor` recorded only the name; the supervisor resolved the rest."""

    def test_a_direct_start_records_the_decision_too(self, monkeypatch, defaults_file):
        """Found in review: only the supervised path recorded mode/window.

        `_record_and_point_omp` wrote a bare default, so a LATER supervisor-owned
        load of the same model (the launchd daemon, or `serve` after it starts)
        re-resolved the mode from the path with no context and loaded single while
        omp still advertised this run's sharded window -- C13's lie, one path over.
        """
        monkeypatch.setattr(cli, "write_omp_entry", lambda *a, **k: True)

        assert (
            cli._record_and_point_omp(_llm(), "shard", started=True, context=40000) == cli.EXIT_OK
        )

        blob = json.loads(defaults_file.read_text())
        assert blob["llm"] == "m", "the name key must stay a plain string"
        assert kinds.default_choice(kinds.DEFAULT_KIND) == ("shard", 40000)

    def test_the_supervisor_is_told_the_mode_and_window(self, monkeypatch, defaults_file):
        monkeypatch.setattr(cli.pair, "stop", lambda *a, **k: cli.pair.KillResult(True))

        assert cli._hand_to_supervisor(_llm(), mode="shard", context=40000) == cli.EXIT_OK

        blob = json.loads(defaults_file.read_text())
        assert blob["llm"] == "m", "the name key must stay a plain string"
        assert blob["llm_mode"] == "shard"
        assert blob["llm_context"] == 40000
        assert kinds.default_choice(kinds.DEFAULT_KIND) == ("shard", 40000)

        seen: list = []
        monkeypatch.setattr(pair, "_serving_mode", lambda p, m, **k: seen.append((m, k)) or "shard")
        monkeypatch.setattr("mlxshard.packed.is_packed", lambda p: False)
        assert sup._resident_mode("/tmp/m") == "shard"
        assert seen == [("shard", {"context_tokens": 40000})]

    def test_a_default_without_a_recorded_mode_still_loads(self, monkeypatch, defaults_file):
        """A GUARD: a file written before this existed must behave as it always did."""
        defaults_file.write_text(json.dumps({"llm": "m"}))
        assert kinds.default_choice(kinds.DEFAULT_KIND) == ("", None)
        assert kinds.default_name(kinds.DEFAULT_KIND) == "m", "default_name must not change"

        seen: list = []
        monkeypatch.setattr(
            pair, "_serving_mode", lambda p, m, **k: seen.append((m, k)) or "single"
        )
        monkeypatch.setattr("mlxshard.packed.is_packed", lambda p: False)
        assert sup._resident_mode("/tmp/m") == "single"
        assert seen == [("", {"context_tokens": None})]

    def test_a_packed_resident_never_asks_for_a_shard(self, monkeypatch, defaults_file):
        """Packed weights answer `single` outright; no ring exists to join."""
        defaults_file.write_text(json.dumps({"llm": "m", "llm_mode": "shard"}))

        def boom(*a, **k):
            raise AssertionError("packed weights must not consult the shard policy")

        monkeypatch.setattr(pair, "_serving_mode", boom)
        monkeypatch.setattr("mlxshard.packed.is_packed", lambda p: True)
        assert sup._resident_mode("/tmp/packed") == "single"


class TestTheWriterRefusesNonsense:
    """`write_omp_entry(context=-5)` wrote `contextWindow: -5`; `0` wrote `0`."""

    def _writer(self, tmp_path, monkeypatch):
        from mlxshard import omp

        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        return omp, target

    def test_a_zero_context_is_refused_by_the_writer(self, tmp_path, monkeypatch):
        omp, target = self._writer(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="not 0"):
            omp.write_omp_entry(_llm(), context=0)
        assert target.read_text() == "providers:\n    mlx-shard:\n        baseUrl: x\n", (
            "a refused write must not touch the user's file"
        )

    def test_a_negative_context_is_refused_by_the_writer(self, tmp_path, monkeypatch):
        omp, target = self._writer(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="not -5"):
            omp.write_omp_entry(_llm(), context=-5)
        assert "contextWindow" not in target.read_text()

    def test_the_message_names_the_value(self):
        from mlxshard import omp

        with pytest.raises(ValueError, match=r"context must be positive, not -5"):
            omp._advertised_window(_llm(), context=-5)


class TestTheModeIsResolvedByTheLauncherOnlyForMlxLm:
    """`_start_mode` answers "" for packed weights so `pair.start` decides.

    `pair.start` dispatches packed BEFORE it resolves the mode and hard-refuses
    `mode == "shard"`, so a resolution that ignores that would refuse a working
    model.
    """

    def test_mlx_lm_weights_are_resolved_with_the_context(self, monkeypatch):
        seen: list = []
        monkeypatch.setattr(
            pair, "_serving_mode", lambda p, m, **k: seen.append((p, m, k)) or "shard"
        )
        monkeypatch.setattr("mlxshard.packed.is_packed", lambda p: False)
        assert cli._start_mode("/tmp/m", "", 40000) == "shard"
        assert seen == [("/tmp/m", "", {"context_tokens": 40000})]

    def test_packed_weights_are_left_to_pair_start(self, monkeypatch):
        monkeypatch.setattr(
            pair, "_serving_mode", lambda *a, **k: pytest.fail("no policy for packed")
        )
        monkeypatch.setattr("mlxshard.packed.is_packed", lambda p: True)
        assert cli._start_mode("/tmp/packed", "", 40000) == ""
