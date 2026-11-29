"""The facts `task ls` shows: architecture, layers, size, and whether it shards.

Kept in models.py rather than duplicated in the benchmark, so the table and the
benchmark cannot disagree about what a model is.
"""

import json

from mlxshard import models as model_ops


def _write(tmp_path, config: dict, weights_gib: float = 1.0, name="m"):
    path = tmp_path / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    # A sparse file of the right size; contents never parsed.
    with open(path / "model.safetensors", "wb") as f:
        f.truncate(int(weights_gib * 2**30))
    return path


class TestFacts:
    def test_dense_model(self, tmp_path):
        p = _write(tmp_path, {"model_type": "qwen3", "num_hidden_layers": 40}, 7.7)
        f = model_ops.model_facts(p)
        assert f.arch == "qwen3"
        assert f.kind == "dense"
        assert f.layers == 40
        assert round(f.gib, 1) == 7.7

    def test_moe_model_is_labelled(self, tmp_path):
        """A 30B-A3B MoE must not read as a dense model: its active-parameter
        count changes what sharding costs, which is the whole matrix finding."""
        p = _write(
            tmp_path, {"model_type": "qwen3_moe", "num_hidden_layers": 48, "num_experts": 128}, 12.4
        )
        assert model_ops.model_facts(p).kind == "MoE"

    def test_moe_detected_from_moe_intermediate_size(self, tmp_path):
        """Some converters drop num_experts but keep moe_intermediate_size."""
        p = _write(
            tmp_path,
            {"model_type": "glm4_moe_lite", "num_hidden_layers": 47, "moe_intermediate_size": 768},
            15.7,
        )
        assert model_ops.model_facts(p).kind == "MoE"

    def test_multimodal_wrapper_reads_the_text_block(self, tmp_path):
        """A vision/MTP wrapper nests the facts one level down."""
        p = _write(
            tmp_path,
            {
                "model_type": "inkling",
                "text_config": {"model_type": "qwen3", "num_hidden_layers": 32},
            },
            12.8,
        )
        f = model_ops.model_facts(p)
        assert f.arch == "qwen3"
        assert f.layers == 32

    def test_unreadable_config_returns_none(self, tmp_path):
        path = tmp_path / "broken"
        path.mkdir()
        (path / "config.json").write_text("{not json")
        assert model_ops.model_facts(path) is None

    def test_missing_config_returns_none(self, tmp_path):
        assert model_ops.model_facts(tmp_path / "absent") is None

    def test_layers_default_to_zero_when_absent(self, tmp_path):
        p = _write(tmp_path, {"model_type": "qwen3"}, 1.0)
        assert model_ops.model_facts(p).layers == 0


class TestListTable:
    def test_table_columns(self, tmp_path, monkeypatch):
        """Name, arch, dense/MoE, layers, size, verified — one line per model."""
        from mlxshard import models as m

        monkeypatch.setattr(m, "model_dir", lambda name: tmp_path / name)
        monkeypatch.setattr(m, "_models_root", lambda: tmp_path, raising=False)
        for name, cfg, gib in (
            ("dense-7b", {"model_type": "qwen3", "num_hidden_layers": 40}, 7.7),
            (
                "moe-30b",
                {"model_type": "qwen3_moe", "num_hidden_layers": 48, "num_experts": 128},
                12.4,
            ),
        ):
            _write(tmp_path, cfg, gib, name=name)

        rows = m.list_rows()
        by_name = {r["name"]: r for r in rows}
        assert set(by_name) == {"dense-7b", "moe-30b"}
        assert by_name["dense-7b"]["kind"] == "dense"
        assert by_name["moe-30b"]["kind"] == "MoE"
        assert by_name["moe-30b"]["layers"] == 48

    def test_broken_model_is_reported_not_hidden(self, tmp_path, monkeypatch):
        """A directory with no readable config still appears, marked unknown."""
        from mlxshard import models as m

        monkeypatch.setattr(m, "model_dir", lambda name: tmp_path / name)
        monkeypatch.setattr(m, "_models_root", lambda: tmp_path, raising=False)
        bad = tmp_path / "broken"
        bad.mkdir()
        (bad / "config.json").write_text("{not json")

        rows = m.list_rows()
        assert [r["name"] for r in rows] == ["broken"]
        assert rows[0]["kind"] == "unknown"
