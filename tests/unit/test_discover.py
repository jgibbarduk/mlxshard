"""`config.capabilities` and `discover`: the capability probe and its bulk form.

Two contracts are pinned here, both of which were live faults:

* A capability probe that finds mlx-lm must not be defeated by a library printing
  on stdout while it imports. `mlx_lm.models.olmo` prints a pip hint and then
  exits, which used to make `capabilities("olmo")` answer `found: False` for an
  architecture mlx-lm can load.
* Classification of a Hub catalog row is table-driven and pure, so it needs no
  network and no Metal — the size and architecture verdicts are the only things
  `discover` decides, and they are decidable in isolation.

The tests that actually run the serving interpreter are skipped when it is
absent, like the rest of the suite: `shardly` is a `uv tool` install and has no
mlx-lm of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from shardly import config, discover
from shardly.config import VENV_PY
from shardly.proc import parse_result

needs_runtime = pytest.mark.skipif(
    not VENV_PY.is_file(), reason=f"needs the serving interpreter at {VENV_PY}"
)


class TestAPollutedProbeStillClassifies:
    """The `olmo` regression, at the level the bug was observed."""

    def test_a_junk_line_before_the_payload_is_ignored(self, monkeypatch):
        """A child that prints an import banner, then its JSON, still answers.

        `json.loads(stdout.strip())` raised on the banner, and the except clause
        returned `found: False` — so a loadable architecture was reported as
        unsupported. The stub reproduces that stdout exactly.
        """
        banner = "To run olmo install ai2-olmo: pip install ai2-olmo\n"
        payload = {"olmo": {"found": True, "shard_owner": "", "has_pipeline": False}}

        def fake_run(argv, **kwargs):
            assert kwargs["capture_output"] is True
            assert kwargs["check"] is False
            return subprocess.CompletedProcess(
                argv, 0, banner + "SHARDLY_RESULT " + json.dumps(payload) + "\n", ""
            )

        monkeypatch.setattr(config.subprocess, "run", fake_run)
        assert config.capabilities("olmo", VENV_PY) == payload["olmo"]

    def test_the_probe_prints_the_shared_sentinel(self):
        """The child source carries `proc.RESULT_PREFIX`, not a second literal."""
        assert "RESULT_PREFIX = 'SHARDLY_RESULT '" in config._CAPABILITIES_PROBE

    def test_a_failed_child_is_still_reported_as_missing(self, monkeypatch):
        """The return code still gates: a crash is not a classification."""

        def fake_run(argv, **kwargs):
            return subprocess.CompletedProcess(
                argv, 1, "SHARDLY_RESULT " + json.dumps({"olmo": {"found": True}}), ""
            )

        monkeypatch.setattr(config.subprocess, "run", fake_run)
        assert config.capabilities("olmo", VENV_PY) == {"found": False}

    def test_an_absent_interpreter_answers_missing_not_raising(self, tmp_path):
        """A tool install has no mlx-lm; the answer is "no facts", never a raise."""
        assert config.capabilities("olmo", tmp_path / "no-python") == {"found": False}

    def test_the_real_probe_script_survives_a_module_that_prints(self, tmp_path):
        """End to end, against a module shaped like `mlx_lm.models.olmo`.

        The stub child above proves the caller; this proves the script. The fake
        mlx-lm writes its banner to `sys.__stdout__` — the one stream
        `redirect_stdout` cannot suppress — so the pollution really does reach
        the child's stdout, and the sentinel is the only reason the payload is
        still findable.
        """
        fake = tmp_path / "mlx_lm"
        (fake / "models").mkdir(parents=True)
        (fake / "utils.py").write_text("MODEL_REMAPPING = {}\n")
        (fake / "models" / "__init__.py").write_text("")
        (fake / "models" / "noisy.py").write_text(
            "import sys\n"
            "print('To run noisy install something: pip install noisy', file=sys.__stdout__)\n"
            "class Model:\n"
            "    def shard(self):\n"
            "        pass\n"
            "class NoisyTextModel:\n"
            "    def pipeline(self):\n"
            "        pass\n"
        )
        # `-S` and a cleared PYTHONPATH: without `-S` the interpreter puts
        # site-packages ahead of the fake, so a REAL installed mlx-lm answers the
        # `mlx_lm.utils` import and the fake's `models/noisy.py` is then "missing"
        # -- the test failed on any machine that had mlx-lm installed, for a
        # reason that had nothing to do with what it checks.
        completed = subprocess.run(
            [sys.executable, "-S", "-c", config._CAPABILITIES_PROBE, "noisy"],
            capture_output=True,
            text=True,
            check=False,
            env={
                **{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                "PYTHONPATH": str(tmp_path),
            },
        )
        assert completed.returncode == 0
        # Two independent facts, both required: the stdout really is polluted,
        # and the sentinel payload is still what comes back.
        assert completed.stdout.splitlines()[0].startswith("To run noisy")
        assert parse_result(completed.returncode, completed.stdout) == {
            "noisy": {"found": True, "shard_owner": "mlx_lm.models.noisy", "has_pipeline": True},
        }


@needs_runtime
class TestTheServingInterpreterAnswers:
    """These run the real probe against the real mlx-lm."""

    def test_olmo_resolves_despite_its_import_banner(self):
        """`hf_olmo` is absent, so importing the module prints and exits.

        The architecture is nonetheless one mlx-lm *can* load when `hf_olmo` is
        installed, and the point of the pin is narrower: the failure must be a
        classified `found: False` with the module named, never a parse failure
        that hides which architecture was asked about.
        """
        facts = config.capabilities("olmo")
        assert facts.get("found") is False
        assert facts.get("module") == "olmo"
        assert facts.get("error") == "SystemExit"

    def test_a_remapped_type_resolves_through_its_module(self):
        """`mistral` is served by models/llama; the alias must carry its facts."""
        facts = config.capabilities("mistral")
        assert facts.get("found") is True
        assert facts.get("shard_owner", "").endswith(".llama")

    def test_pipeline_is_found_on_a_non_model_class(self):
        """`qwen3_5` puts `pipeline` on `Qwen3_5TextModel`, not on `Model`.

        A scan of `Model.__mro__` alone reported it as unpipelinable, which is
        the narrower scan this table exists to replace.
        """
        assert config.capabilities("qwen3_5").get("has_pipeline") is True

    def test_the_bulk_table_costs_one_process_and_covers_the_aliases(self):
        """136 modules plus their remapped aliases, from one child (~1.2 s)."""
        table = config.capability_table()
        assert len(table) > 100
        assert table["mistral"]["found"] is True
        assert "olmo" in table, "a module that will not import must still be listed"

    def test_the_bulk_table_agrees_with_the_single_call(self):
        """Bulk is a faster form of the same answer, not a second opinion."""
        bulk = config.capability_table().get("qwen3_5_moe")
        single = config.capabilities("qwen3_5_moe")
        assert bulk["found"] == single["found"]
        assert bulk["shard_owner"] == single["shard_owner"]
        assert bulk["has_pipeline"] == single["has_pipeline"]


class TestArchitectureTable:
    """`discover`'s vocabulary over `config`'s facts."""

    def test_it_renames_the_facts_without_recomputing_them(self, monkeypatch):
        monkeypatch.setattr(
            discover,
            "capability_table",
            lambda python: {
                "qwen3_5": {
                    "found": True,
                    "shard_owner": "mlx_lm.models.qwen3_5",
                    "has_pipeline": True,
                },
                "olmo": {"found": False, "module": "olmo", "error": "SystemExit"},
            },
        )
        table = discover.architecture_table()
        assert table["qwen3_5"] == {"found": True, "pipeline": True, "shard": True}
        assert table["olmo"] == {"found": False, "pipeline": False, "shard": False}


class TestClassify:
    """Pure, table-driven, exhaustive: no Hub, no model, no Metal."""

    #: 17.76 GiB * 0.75 = 13.32 GiB is the single-Mac ceiling.
    TABLE = {
        "qwen3_5": {"found": True, "pipeline": True, "shard": True},
        "qwen3": {"found": True, "pipeline": False, "shard": True},
        "olmo": {"found": False, "pipeline": False, "shard": False},
        "qwen3_next": {"found": True, "pipeline": True, "shard": False},
    }

    @staticmethod
    def row(model_type: str, size_gb: float) -> dict:
        return {"model_type": model_type, "size_gb": size_gb}

    def test_a_small_model_that_fits_one_mac_is_single(self):
        assert discover.classify(self.row("qwen3", 8.0), self.TABLE) == "single"

    def test_a_model_that_just_fits_is_single(self):
        """13.32 GiB is the boundary; one byte under it still fits."""
        assert discover.classify(self.row("qwen3", 13.32), self.TABLE) == "single"

    def test_a_model_just_over_the_budget_falls_to_the_architecture(self):
        assert discover.classify(self.row("qwen3_5", 13.33), self.TABLE) == "pipeline"

    def test_too_large_without_pipeline_is_too_big(self):
        """Tensor sharding would load it, at 12.1 tok/s against pipeline's 45.3."""
        assert discover.classify(self.row("qwen3", 30.0), self.TABLE) == "too-big"

    def test_a_split_that_fits_both_ranks_is_pipeline(self):
        """19 GB splits to ~8.85 GiB/rank, under the 9.77 GiB shard budget.

        Chosen deliberately over a round number: 30 GB was the old assertion and
        is NOT feasible (13.97 GiB/rank), which is exactly the error the
        not-feasible verdict exists to catch.
        """
        assert discover.classify(self.row("qwen3_5", 19.0), self.TABLE) == "pipeline"

    def test_thirty_gigabytes_does_not_fit_two_ranks_either(self):
        assert discover.classify(self.row("qwen3_5", 30.0), self.TABLE) == "not-feasible"

    def test_pipeline_is_not_feasible_when_a_half_exceeds_one_rank(self):
        """Kimi-K2.5 is 657 GB: `pipeline()` is true and irrelevant.

        A split puts ~half the weights on each rank, and a rank can take 0.55 of
        its 17.76 GiB working set (~9.77 GiB). Reporting "pipeline" for a model
        whose half is 329 GB answered the architecture question and ignored the
        one that matters. Pinned because the earlier verdict was wrong.
        """
        assert discover.classify(self.row("qwen3_5", 657.0), self.TABLE) == "not-feasible"
        assert discover.classify(self.row("qwen3_next", 84.7), self.TABLE) == "not-feasible"

    def test_an_architecture_mlx_lm_lacks_is_unknown_at_any_size(self):
        assert discover.classify(self.row("olmo", 1.0), self.TABLE) == "unknown"
        assert discover.classify(self.row("olmo", 100.0), self.TABLE) == "unknown"

    def test_a_missing_architecture_is_unknown_not_guessed(self):
        """Never inferred from the repo name; `packed.py` abandoned name-matching."""
        assert discover.classify(self.row("", 4.0), self.TABLE) == "unknown"

    def test_a_missing_size_is_unknown(self):
        """A repo whose size the Hub did not report must not be called small."""
        assert discover.classify(self.row("qwen3", 0.0), self.TABLE) == "unknown"

    def test_the_working_set_is_a_parameter(self):
        """A 24 GiB Mac classifies a model this 17.76 GiB one cannot hold."""
        row = self.row("qwen3", 18.0)
        assert discover.classify(row, self.TABLE) == "too-big"
        assert discover.classify(row, self.TABLE, working_set_gib=24.0) == "single"


class TestCatalogRow:
    """The two Hub facts a row needs, from one `model_info` call."""

    @staticmethod
    def info(**overrides):
        base = {
            "id": "mlx-community/Qwen3-8B-4bit",
            "downloads": 34781,
            "last_modified": None,
            "config": {"model_type": "qwen3"},
            "siblings": [
                type("S", (), {"rfilename": "config.json", "size": 1024})(),
                type("S", (), {"rfilename": "model.safetensors", "size": 2**30})(),
            ],
        }
        base.update(overrides)
        return type("I", (), base)()

    def test_sizes_are_summed_from_the_file_listing(self):
        info = self.info()
        row = discover._catalog_row(_StubHub(info), info, {"qwen3": {"found": True}})
        assert row["size_gb"] == round((2**30 + 1024) / 2**30, 2)

    def test_the_architecture_comes_from_the_config_not_the_name(self):
        info = self.info(id="someone/not-qwen3-actually")
        row = discover._catalog_row(_StubHub(info), info, {"qwen3": {"found": True}})
        assert row["model_type"] == "qwen3"

    @staticmethod
    def tiered(**overrides):
        """A repo publishing three complete quant sets, with no root config."""
        return TestCatalogRow.info(
            id="Ransom/Qwen3.8-27B-BusinessRewriter-v1.5",
            config=None,
            siblings=[
                type("S", (), {"rfilename": "mlx-4bit/config.json", "size": 900})(),
                type("S", (), {"rfilename": "mlx-4bit/model.safetensors", "size": 15 * 2**30})(),
                type("S", (), {"rfilename": "mlx-8bit/config.json", "size": 900})(),
                type("S", (), {"rfilename": "mlx-8bit/model.safetensors", "size": 28 * 2**30})(),
                type("S", (), {"rfilename": "bf16/config.json", "size": 900})(),
                type("S", (), {"rfilename": "bf16/model.safetensors", "size": 54 * 2**30})(),
            ],
            **overrides,
        )

    def test_a_missing_root_config_reads_the_quant_tier(self, monkeypatch):
        """A tiered repo has no root config; `mlx-4bit/config.json` is the answer."""
        monkeypatch.setattr(
            discover,
            "_remote_config",
            lambda repo, path: {"model_type": "qwen3_5"} if "config.json" in path else {},
        )
        info = self.tiered()
        row = discover._catalog_row(_StubHub(info), info, {"qwen3_5": {"found": True}})
        assert row["model_type"] == "qwen3_5"

    def test_only_the_selected_tier_is_measured(self, monkeypatch):
        """Summing all three sets would report 97 GiB for a 15 GiB download.

        Same duplicate-set fault `models.select_files` fixes for pulls.
        """
        monkeypatch.setattr(
            discover, "_remote_config", lambda repo, path: {"model_type": "qwen3_5"}
        )
        info = self.tiered()
        facts = {"qwen3_5": {"found": True, "pipeline": True, "shard": True}}
        row = discover._catalog_row(_StubHub(info), info, facts)
        assert row["size_gb"] == round((15 * 2**30 + 900) / 2**30, 2)
        assert row["verdict"] == "pipeline", (
            "15 GiB is over the 13.32 GiB single-Mac budget, so the measured tier "
            "size must reach classify rather than the three sets summed"
        )

    def test_no_tier_is_fetched_when_the_listing_shows_none(self, monkeypatch):
        """Most repos publish no tiers; a blind five-request fan-out per repo is
        what this avoids."""
        calls: list[str] = []
        monkeypatch.setattr(discover, "_remote_config", lambda repo, path: calls.append(path) or {})
        info = self.info(config=None)
        row = discover._catalog_row(_StubHub(info), info, {})
        assert calls == []
        assert row["model_type"] == ""
        assert row["verdict"] == "unknown"

    def test_an_unreadable_tier_is_unknown_not_guessed(self, monkeypatch):
        monkeypatch.setattr(discover, "_remote_config", lambda repo, path: {})
        info = self.tiered()
        row = discover._catalog_row(_StubHub(info), info, {})
        assert row["model_type"] == ""
        assert row["verdict"] == "unknown"

    def test_the_row_carries_the_verdict_and_the_facts(self):
        info = self.info()
        row = discover._catalog_row(
            _StubHub(info), info, {"qwen3": {"found": True, "pipeline": False, "shard": True}}
        )
        assert row["verdict"] == "single"
        assert row["pipeline"] is False and row["shard"] is True

    def test_a_missing_timestamp_is_empty_not_today(self):
        """`--since` must not treat an unreported date as recent."""
        info = self.info()
        row = discover._catalog_row(_StubHub(info), info, {})
        assert row["last_modified"] == ""

    def test_a_datetime_timestamp_becomes_a_date(self):
        import datetime

        stamp = datetime.datetime(2026, 11, 27, 7, 51, tzinfo=datetime.UTC)
        info = self.info(last_modified=stamp)
        row = discover._catalog_row(_StubHub(info), info, {})
        assert row["last_modified"] == "2026-11-27"


class _StubHub:
    """`HfApi` stand-in that answers the one per-repo call a row makes."""

    def __init__(self, info) -> None:
        self.info = info

    def model_info(self, repo_id, **kwargs):
        assert kwargs["files_metadata"] is True, "sizes need files_metadata"
        assert repo_id == self.info.id
        return self.info


class TestCatalogTable:
    """Pipeline rows first: they are the answer worth reading."""

    @staticmethod
    def row(name, verdict, downloads=0):
        return {
            "id": name,
            "downloads": downloads,
            "last_modified": "2026-01-01",
            "size_gb": 1.0,
            "model_type": "qwen3",
            "pipeline": verdict == "pipeline",
            "shard": True,
            "verdict": verdict,
        }

    def test_pipeline_rows_come_first_then_single_then_the_rest(self):
        out = discover.catalog_table(
            [
                self.row("d/unknown", "unknown"),
                self.row("a/single", "single"),
                self.row("c/too-big", "too-big"),
                self.row("b/pipeline", "pipeline"),
            ]
        )
        order = [line.split()[0] for line in out.splitlines()[1:]]
        assert order == ["b/pipeline", "a/single", "c/too-big", "d/unknown"]

    def test_the_header_names_the_four_decisions(self):
        out = discover.catalog_table([self.row("a/single", "single")])
        assert out.splitlines()[0].split() == [
            "MODEL",
            "SIZE",
            "ARCH",
            "PIPELINE",
            "VERDICT",
        ]

    def test_an_empty_catalog_is_a_header_not_a_crash(self):
        assert discover.catalog_table([]).splitlines()[0].startswith("MODEL")

    def test_unfeasible_models_are_hidden_but_too_big_are_kept(self):
        """The distinction that matters for the quant workflow.

        `not-feasible` cannot run here at any quantization (Kimi-K2.5: 657 GB),
        so listing it wastes attention. `too-big` is exactly what
        `task quant:convert` rescues, so it must stay visible.
        """
        rows = [
            self.row("kimi", "not-feasible", downloads=500),
            self.row("kat", "too-big", downloads=100),
            self.row("fits", "single", downloads=50),
        ]
        out = discover.catalog_table(rows)
        assert "kimi" not in out
        assert "kat" in out and "fits" in out

    def test_show_unfeasible_brings_them_back(self):
        rows = [self.row("kimi", "not-feasible", downloads=500)]
        assert "kimi" in discover.catalog_table(rows, show_unfeasible=True)

    def test_equal_verdicts_rank_by_downloads(self):
        out = discover.catalog_table(
            [
                self.row("a/low", "pipeline", downloads=1),
                self.row("b/high", "pipeline", downloads=99),
            ]
        )
        assert out.splitlines()[1].startswith("b/high")


class TestFetchCatalogRefusesToLie:
    """A Hub failure must surface; [] would read as "nothing new"."""

    def test_an_unknown_sort_is_a_value_error(self):
        with pytest.raises(ValueError, match="unknown sort"):
            discover.fetch_catalog(sort="trending")

    def test_a_hub_failure_propagates(self, monkeypatch):
        class Broken:
            def list_models(self, **kwargs):
                raise OSError("connection reset")

        monkeypatch.setattr(discover, "architecture_table", lambda python: {})
        monkeypatch.setattr("huggingface_hub.HfApi", lambda: Broken())
        with pytest.raises(OSError, match="connection reset"):
            discover.fetch_catalog()

    def test_since_drops_older_rows_before_any_per_repo_call(self, monkeypatch):
        """Filtering uses the listed date, so no size call is paid for a row that
        will be dropped — and an unreported date never counts as recent."""
        import datetime

        class Listed:
            id = "a/recent"
            downloads = 1
            last_modified = datetime.datetime(2026, 11, 20, tzinfo=datetime.UTC)

        class Old:
            id = "b/old"
            downloads = 1
            last_modified = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)

        calls: list[str] = []

        class Hub:
            def list_models(self, **kwargs):
                return [Listed(), Old()]

            def model_info(self, repo_id, **kwargs):
                calls.append(repo_id)
                return type(
                    "I",
                    (),
                    {
                        "id": repo_id,
                        "downloads": 1,
                        "last_modified": None,
                        "config": {"model_type": "qwen3"},
                        "siblings": [],
                    },
                )()

        monkeypatch.setattr(discover, "architecture_table", lambda python: {})
        monkeypatch.setattr("huggingface_hub.HfApi", lambda: Hub())
        rows = discover.fetch_catalog(since="2026-11-01")
        assert [row["id"] for row in rows] == ["a/recent"]
        assert calls == ["a/recent"]
