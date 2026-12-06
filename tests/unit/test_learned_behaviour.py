"""Regression tests for faults found while bringing up the pair.

Each test names a failure that actually happened on this hardware, so a future
change that reintroduces it fails here instead of at 2 a.m. The comments are the
evidence: they record the measurement, not a guess.
"""

from __future__ import annotations

import json
import re
import signal
import sys
import time
from pathlib import Path

import pytest

from shardly import api, models as model_ops, omp, pair  # noqa: E402
from shardly.config import Cluster, model_dir  # noqa: E402
from shardly.registry import ModelEntry, context_window  # noqa: E402

#: Some of these tests read the weights actually installed in the cluster
#: directory: they assert what the real Qwen3-Coder and GLM configs declare, not
#: what a fixture says. A machine without the weights — CI, or a fresh clone —
#: cannot answer that question, so it skips rather than asserting a fact about a
#: missing file.
needs_weights = pytest.mark.skipif(
    not (model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit") / "config.json").is_file(),
    reason="needs the real model weights installed in the cluster directory",
)


# --------------------------------------------------------------------------
# Gate ordering: a memory failure must stop before a load is attempted
# --------------------------------------------------------------------------


class TestGateShortCircuit:
    """A definite memory failure stopped at the memory gate.

    Loading a model that cannot fit OOM-kills a rank and leaves the peer holding
    a ring socket, which then has to be cleared by hand. So `test_model` must
    return before `pair.start` when memory is already known to be insufficient.
    """

    def test_memory_failure_never_attempts_a_load(self, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("pair.start must not run after a memory failure")

        monkeypatch.setattr(model_ops, "_gate_memory", lambda *a, **k: False)
        monkeypatch.setattr(model_ops.pair, "start", boom)

        results = model_ops.test_model(Cluster(), ModelEntry(name="m"))

        assert results == {"memory": False}

    def test_a_failed_load_never_reaches_generation(self, monkeypatch):
        monkeypatch.setattr(model_ops, "_gate_memory", lambda *a, **k: True)
        monkeypatch.setattr(
            model_ops.pair,
            "start",
            lambda *a, **k: pair.StartResult(ok=False, detail="rank 1 never joined"),
        )

        def no_chat(*args, **kwargs):
            raise AssertionError("must not chat when the load failed")

        monkeypatch.setattr(model_ops.api, "chat", no_chat)

        results = model_ops.test_model(Cluster(), ModelEntry(name="m"))

        assert results["load"] is False
        assert "generate" not in results


# --------------------------------------------------------------------------
# The tool gate: a parsed call is the pass condition, not any text
# --------------------------------------------------------------------------


class TestToolGate:
    def test_gate_passes_only_on_a_parsed_tool_call(self, monkeypatch):
        replies = [
            api.Reply(ok=True, completed=True, text="", tool_calls=[{"name": "get_time"}]),
            # A model that answers in prose without calling is a failure: an
            # agent cannot act on prose.
            api.Reply(ok=True, completed=True, text="It is noon in Paris.", tool_calls=None),
        ]
        calls = []

        def fake_chat(cluster, *, messages, tools=None, **kwargs):
            calls.append(tools)
            return replies[len(calls) - 1]

        monkeypatch.setattr(model_ops.api, "chat", fake_chat)

        assert model_ops._gate_tools(Cluster()) is True
        assert model_ops._gate_tools(Cluster()) is False
        # The tool schema must actually be sent, or a model cannot call anything.
        assert all(t and t[0]["function"]["name"] == "get_time" for t in calls)


# --------------------------------------------------------------------------
# Generation budget: a reasoning model needs room to think
# --------------------------------------------------------------------------


def test_generate_gate_allows_for_a_think_block(monkeypatch):
    """16 tokens is entirely consumed by a reasoning model's think block.

    That returns finish_reason="length" with empty content, which read as a
    generation failure for a completely healthy model. So the generate gate must
    ask for room to think and still answer.
    """
    seen = {}

    def fake_chat(cluster, *, messages, tools=None, **kwargs):
        seen["max_tokens"] = kwargs.get("max_tokens", 64)
        return api.Reply(ok=True, completed=True, text="OK")

    monkeypatch.setattr(model_ops, "_gate_memory", lambda *a, **k: True)
    monkeypatch.setattr(
        model_ops.pair, "start", lambda *a, **k: pair.StartResult(ok=True, detail="")
    )
    monkeypatch.setattr(model_ops.api, "chat", fake_chat)
    monkeypatch.setattr(model_ops, "_gate_tools", lambda cluster, path="": True)
    monkeypatch.setattr(model_ops, "_gate_context", lambda cluster, name, **kw: True)

    results = model_ops.test_model(Cluster(), ModelEntry(name="m"))

    assert results["generate"] is True
    assert seen["max_tokens"] >= 256


# --------------------------------------------------------------------------
# Sharding is opt-in: the peer is slower than one Mac
# --------------------------------------------------------------------------


def test_sharding_is_chosen_by_size_not_by_preference(monkeypatch, tmp_path):
    """Sharded decode measured 9.75 tok/s against 11.3 tok/s on one Mac.

    Sharding is therefore never the default: it is chosen only when the weights
    genuinely do not fit here.
    """
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 4096)

    monkeypatch.setattr(pair, "local_working_set", lambda: 19_000_000_000)
    monkeypatch.setattr(pair, "weights_bytes", lambda p: 10_000_000_000)
    assert pair.fits_one_mac(str(tmp_path)) is True

    monkeypatch.setattr(pair, "weights_bytes", lambda p: 40_000_000_000)
    assert pair.fits_one_mac(str(tmp_path)) is False


# --------------------------------------------------------------------------
# The omp provider entry: only one model can be resident
# --------------------------------------------------------------------------


class TestOmpEntry:
    """`mlx_lm.server` treats any model id but `default_model` as a path.

    Sending a different id reloads the model and destroys the resident one, so
    the entry must always use `default_model` and always be rewritten in place
    rather than appended.
    """

    def test_entry_uses_default_model_id_only(self, monkeypatch, tmp_path):
        target = tmp_path / "models.yml"
        target.write_text(
            "providers:\n    other:\n        baseUrl: http://x\n    "
            "mlx-shard:\n        baseUrl: http://old\n"
        )
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")

        assert omp.write_omp_entry(ModelEntry(name="Qwen3-Coder-30B-A3B-Instruct-3bit"))

        text = target.read_text()
        assert text.count("mlx-shard:") == 1
        assert "id: default_model" in text
        assert "baseUrl: http://old" not in text
        # Other providers must survive untouched.
        assert "other:" in text and "http://x" in text

    def test_name_states_where_the_model_runs(self, monkeypatch, tmp_path):
        """The name said "2x Mac, sharded" even when serving on one Mac."""
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: http://old\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)

        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        omp.write_omp_entry(ModelEntry(name="m"))
        assert "name: m (this Mac)" in target.read_text()

    def test_missing_provider_block_is_reported_not_silently_appended(self, monkeypatch, tmp_path):
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    other:\n        baseUrl: http://x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)

        assert omp.write_omp_entry(ModelEntry(name="m")) is False
        assert target.read_text() == "providers:\n    other:\n        baseUrl: http://x\n"


# --------------------------------------------------------------------------
# The provider block's extent and its name scalar (hunt C1, C2, C10)
# --------------------------------------------------------------------------


def _yaml():
    """`yaml.safe_load` itself, or a skip: PyYAML is not a runtime dependency.

    These tests are the only place in the repo that wants a real parser. Using
    the parser under test instead of asserting on the emitted text is the point:
    `"name: Foo # bar" in text` passes happily while YAML reads back `Foo`.
    """
    return pytest.importorskip("yaml")


def _providers(text: str) -> dict:
    """`text` parsed, or the parse error — the assertion these tests care about."""
    return _yaml().safe_load(text)["providers"]


class TestProviderBlockSpan:
    """The block ended at a hardcoded 4-space indent, not at the block's own.

    Measured 2026-12-06 across file indents 2-9: at 2 the provider was overwritten
    and `mlx-shard` disappeared with NO error; 3 and 5-9 raised ParserError; 4 was
    the only layout that worked, because 4 is what the old literal emitted.
    """

    @staticmethod
    def _file(indent: int) -> str:
        base = " " * indent
        return (
            "providers:\n"
            f"{base}other:\n{base}    baseUrl: http://x\n"
            f"{base}mlx-shard:\n{base}    baseUrl: http://old\n"
            f"{base}    models:\n"
            f"{base}        - contextWindow: 1111\n"
            f"{base}          id: default_model\n"
            f"{base}          name: old\n"
            f"{base}zen:\n{base}    baseUrl: http://z\n"
        )

    @pytest.mark.parametrize("indent", range(2, 10))
    def test_every_indent_parses_and_keeps_every_provider(self, indent, monkeypatch, tmp_path):
        target = tmp_path / "models.yml"
        target.write_text(self._file(indent))
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        assert omp.write_omp_entry(ModelEntry(name="GLM"), mode="single") is True

        providers = _providers(target.read_text())
        assert set(providers) == {"other", "mlx-shard", "zen"}
        assert providers["mlx-shard"]["models"][0]["contextWindow"] == 20000

    def test_the_block_is_written_at_the_files_own_indent(self, monkeypatch, tmp_path):
        """Not merely parseable: the provider sits where it sat before."""
        target = tmp_path / "models.yml"
        target.write_text(self._file(6))
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        omp.write_omp_entry(ModelEntry(name="GLM"))
        text = target.read_text()
        assert "\n      mlx-shard:\n          baseUrl:" in text
        assert "\n      zen:\n" in text

    def test_the_canonical_4_space_block_is_byte_identical(self, monkeypatch, tmp_path):
        """No key reordering, no whitespace churn: the old literal, verbatim."""
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: http://old\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        omp.write_omp_entry(ModelEntry(name="m"))
        assert target.read_text() == (
            "providers:\n"
            "    mlx-shard:\n"
            "        baseUrl: http://127.0.0.1:8420/v1\n"
            "        api: openai-completions\n"
            "        auth: none\n"
            "        models:\n"
            "            - contextWindow: 20000\n"
            "              id: default_model\n"
            "              name: m (this Mac)\n"
            "              maxTokens: 8192\n"
            "              reasoning: true\n"
        )

    def test_the_config_is_replaced_atomically_and_stays_world_readable(
        self, monkeypatch, tmp_path
    ):
        """A crash mid-write must not truncate the user's whole models.yml.

        C1 and C2 exist to protect this file; a non-atomic `write_text` was the
        one way left to lose it. The house writer is `store.write_bytes_atomic`,
        which also takes the `_locked` flock, so two concurrent `shardly use`
        runs cannot read-modify-write over each other.
        """
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: OLD\n")
        target.chmod(0o644)
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        omp.write_omp_entry(ModelEntry(name="m"))

        # 0644, not the token writer's 0600: a models.yml is not a secret.
        assert target.stat().st_mode & 0o777 == 0o644
        assert "contextWindow: 20000" in target.read_text()
        # Atomic means a temp file is renamed over the target, so no partial
        # temp file survives the write. The `.lock` sibling is `_locked`'s own
        # file and is expected; anything else would be a leaked temp.
        leaked = [
            p.name for p in tmp_path.iterdir() if p.name not in ("models.yml", "models.yml.lock")
        ]
        assert leaked == []

    def test_a_blank_line_inside_the_block_does_not_end_it(self, monkeypatch, tmp_path):
        """A blank line cannot dedent, so it must not close the span."""
        target = tmp_path / "models.yml"
        target.write_text(
            "providers:\n"
            "    mlx-shard:\n"
            "        baseUrl: http://old\n"
            "\n"
            "        models:\n"
            "            - contextWindow: 1111\n"
            "              id: default_model\n"
            "              name: old\n"
        )
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        assert omp.write_omp_entry(ModelEntry(name="m")) is True
        text = target.read_text()
        assert text.count("mlx-shard:") == 1
        assert "name: old" not in text
        assert _providers(text)["mlx-shard"]["models"][0]["contextWindow"] == 20000

    def test_a_sibling_after_a_blank_line_survives_byte_for_byte(self, monkeypatch, tmp_path):
        """The sharper shape: blank, then a sibling at base indent.

        The blank-only pin above still passes if someone "simplifies" the rule
        into skipping every line it does not understand, which would swallow the
        sibling provider. This asserts the sibling's bytes.
        """
        sibling = "    zen:\n        baseUrl: http://z\n        api: openai\n"
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: http://old\n\n" + sibling)
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        assert omp.write_omp_entry(ModelEntry(name="m")) is True
        assert target.read_text().endswith("\n" + sibling)

    def test_an_absent_provider_is_still_reported_not_appended(self, monkeypatch, tmp_path):
        target = tmp_path / "models.yml"
        original = "providers:\n    other:\n        baseUrl: http://x\n"
        target.write_text(original)
        monkeypatch.setattr(omp, "OMP_MODELS", target)

        assert omp.write_omp_entry(ModelEntry(name="m")) is False
        assert target.read_text() == original


class TestNameScalar:
    """The name was interpolated raw, so YAML read back something else.

    Measured 2026-12-06: `Foo # bar` parsed as `Foo` (silently truncated),
    `  lead` parsed as `lead`, an empty name parsed as the bare mode label, and
    `Foo: bar` / `- Foo` did not parse at all. The findings doc blamed `*`/`[`;
    measured, those parse fine.

    The scalar is the COMPOSED name+label. Quoting only the name emits
    `name: "Foo: bar" (2 Macs, sharded)`, itself a ScannerError.
    """

    #: Every name the whitelist must NOT trust, plus the benign set it should.
    NAMES = [
        "[Foo]",
        "{Foo}",
        "%Foo",
        "!Foo",
        ",Foo",
        "]Foo",
        "}Foo",
        "Foo:",
        "Foo\nbar",
        "Foo\x01bar",
        "  lead",
        "",
        "Foo # bar",
        "Foo: bar",
        "- Foo",
        "m",
        "Foo\\back",
        "Qwen3-Coder-30B-A3B-Instruct-3bit",
        "Ternary-Bonsai-27B-mlx-2bit",
    ]

    LABELS = [" (this Mac)", " (2 Macs, sharded)"]

    @pytest.mark.parametrize("name", NAMES)
    @pytest.mark.parametrize("label", LABELS)
    def test_every_name_round_trips_through_yaml_unchanged(
        self, name, label, monkeypatch, tmp_path
    ):
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, _l=label, **k: _l)
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        assert omp.write_omp_entry(ModelEntry(name=name), mode="single") is True

        loaded = _providers(target.read_text())["mlx-shard"]["models"][0]["name"]
        assert loaded == f"{name}{label}"
        # And the reader half agrees: one unquote, then the label split.
        assert omp.advertised_window(name) == 20000

    def test_the_plain_case_is_not_quoted(self):
        """`m (this Mac)` must stay byte-identical: it is the common case."""
        assert omp._name_scalar("m", " (this Mac)") == "m (this Mac)"
        assert omp._name_scalar("GLM-4.7-Flash-MLX-4bit", " (this Mac)") == (
            "GLM-4.7-Flash-MLX-4bit (this Mac)"
        )

    def test_the_sharded_label_is_quoted_because_of_its_comma(self):
        """Over-quoting, not a defect: `,` is outside the whitelist.

        The whitelist is `[A-Za-z][A-Za-z0-9 ._()+/-]*`, so the composed
        ` (2 Macs, sharded)` label falls outside it and the whole scalar is
        quoted. YAML reads it back identically and both readers unquote, so this
        is the harmless direction. Narrowing the rule to keep the label plain
        would mean trusting a comma in a name, which is not worth it.
        """
        assert omp._name_scalar("Qwen3-Coder-30B-A3B-Instruct-3bit", " (2 Macs, sharded)") == (
            '"Qwen3-Coder-30B-A3B-Instruct-3bit (2 Macs, sharded)"'
        )

    def test_an_unsafe_name_quotes_the_composed_scalar(self):
        assert omp._name_scalar("Foo: bar", " (2 Macs, sharded)") == (
            '"Foo: bar (2 Macs, sharded)"'
        )
        # `Foo:` alone is dangerous only because the label supplies the space.
        assert omp._name_scalar("Foo:", " (this Mac)") == '"Foo: (this Mac)"'


class TestAdvertisedWindowIsPerEntry:
    """One `window`/`names_this` pair for the whole block donated a window.

    Measured 2026-12-06: a block whose first entry names GLM with
    `contextWindow: 20000` and whose trailing entry is nameless with 111111
    returned 111111 for GLM — `ps` and `show` reported a number omp was never
    planning against.
    """

    def _file(self, tmp_path):
        target = tmp_path / "models.yml"
        target.write_text(
            "providers:\n"
            "    mlx-shard:\n"
            "        baseUrl: x\n"
            "        models:\n"
            "            - contextWindow: 20000\n"
            "              id: default_model\n"
            "              name: GLM-4.7-Flash-MLX-4bit\n"
            "            - contextWindow: 111111\n"
            "              id: other\n"
        )
        return target

    def test_a_nameless_trailing_entry_donates_nothing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(omp, "OMP_MODELS", self._file(tmp_path))
        assert omp.advertised_window("GLM-4.7-Flash-MLX-4bit") == 20000
        # A nameless entry is nobody's entry, not everybody's.
        assert omp.advertised_window("other") == 0

    def test_a_nameless_leading_entry_donates_nothing_either(self, monkeypatch, tmp_path):
        target = tmp_path / "models.yml"
        target.write_text(
            "providers:\n"
            "    mlx-shard:\n"
            "        models:\n"
            "            - contextWindow: 111111\n"
            "              id: other\n"
            "            - contextWindow: 20000\n"
            "              name: GLM\n"
            "            - contextWindow: 333\n"
            "              name: Other\n"
        )
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        assert omp.advertised_window("GLM") == 20000
        assert omp.advertised_window("Other") == 333

    def test_the_window_belongs_to_the_entry_that_names_the_model(self, monkeypatch, tmp_path):
        """Last-wins is per entry, matching YAML mapping semantics within one."""
        target = tmp_path / "models.yml"
        target.write_text(
            "providers:\n"
            "    mlx-shard:\n"
            "        models:\n"
            "            - contextWindow: 1000\n"
            "              name: A\n"
            "            - contextWindow: 2000\n"
            "              name: B\n"
        )
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        assert omp.advertised_window("A") == 1000
        assert omp.advertised_window("B") == 2000

    def test_a_quoted_name_is_read_by_both_readers_alike(self, monkeypatch, tmp_path):
        """Writer quotes -> two readers must agree, or `_resident_path` misresolves.

        Only `advertised_window` was fixed here first; `supervisor._model_named_in_omp`
        does the same split and saw `"Foo:` instead of `Foo: bar`.
        """
        from shardly import config
        from shardly import supervisor as sup

        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(config, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (2 Macs, sharded)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 20000)

        assert omp.write_omp_entry(ModelEntry(name="Foo: bar"), mode="shard") is True

        assert omp.advertised_window("Foo: bar") == 20000
        assert sup._model_named_in_omp() == "Foo: bar"

    @pytest.mark.parametrize("value", ['"Foo: bar"', "Foo: bar", '"unterminated', '""'])
    def test_unquote_is_the_inverse_of_the_writer(self, value):
        assert omp._unquote_name(value) in (value, value.strip('"'))


# --------------------------------------------------------------------------
# Context window: unknown is not a default
# --------------------------------------------------------------------------


class TestContextWindow:
    def test_reads_the_models_own_config(self, monkeypatch, tmp_path):
        monkeypatch.setattr("shardly.config.model_dir", lambda name: tmp_path)
        (tmp_path / "config.json").write_text('{"max_position_embeddings": 262144}')
        assert context_window("m") == 262144

    def test_unreadable_config_is_zero_not_a_default(self, monkeypatch, tmp_path):
        """0 lets a caller choose a fallback; a fake 4096 hides a real model."""
        monkeypatch.setattr("shardly.config.model_dir", lambda name: tmp_path)
        assert context_window("m") == 0
        (tmp_path / "config.json").write_text("not json")
        assert context_window("m") == 0


# --------------------------------------------------------------------------
# `--context` has a hard ceiling: the model's window, not the machine's
# --------------------------------------------------------------------------


class TestExplicitContextIsClampedByTheModelNotTheMachine:
    """`omp.py` wrote whatever `--context` said, even past the model's window.

    Measured 2026-12-05: Qwen3-14B (trained 40,960) accepted `--context 100000`
    and round-tripped `contextWindow: 100000` into `models.yml`, so omp planned
    turns the server must refuse. The old line also treated `0` as "not given"
    (falling back to the derived window) and wrote a negative verbatim.

    The ceiling comes from `registry.context_window`, which already knows a packed
    checkpoint enforces its started `--context` and everything else has a trained
    window. It deliberately is NOT `context_budget`: that folds in live swap, and
    clamping by it would make the flag inert again — the bug `514b2ab` fixed.
    """

    @staticmethod
    def _model(root, trained: int) -> ModelEntry:
        """A weights dir: `trained` in config.json, or a packed checkpoint at 0."""
        root.mkdir()
        (root / "config.json").write_text(json.dumps({"max_position_embeddings": trained}))
        return ModelEntry(name="m", path=str(root))

    @staticmethod
    def _packed(root) -> ModelEntry:
        root.mkdir()
        (root / "manifest.json").write_text(json.dumps({"format": "inkling2-packed-v1"}))
        return ModelEntry(name="m", path=str(root))

    @staticmethod
    def _unknown(root) -> ModelEntry:
        root.mkdir()
        return ModelEntry(name="m", path=str(root))

    def test_the_ceiling_is_the_model_window_or_none_at_all(self, tmp_path, monkeypatch):
        from shardly import omp
        from shardly.config import LAMQ_CONTEXT

        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 24000)
        cases = [
            # (entry, explicit, expected, why)
            (self._model(tmp_path / "trained", 40960), 32000, 32000, "under the ceiling"),
            (self._model(tmp_path / "trained2", 40960), 40960, 40960, "exactly the ceiling"),
            (self._model(tmp_path / "trained3", 40960), 100000, 40960, "over the ceiling"),
            (self._packed(tmp_path / "packed"), 100000, LAMQ_CONTEXT, "packed server floor"),
            (self._packed(tmp_path / "packed2"), 16000, 16000, "under the packed floor"),
            (self._unknown(tmp_path / "unknown"), 100000, 100000, "0 means unknown: no clamp"),
            (self._model(tmp_path / "trained4", 40960), None, 24000, "unset derives one"),
        ]
        for entry, explicit, expected, why in cases:
            assert omp._advertised_window(entry, context=explicit) == expected, why

    def test_zero_ceiling_never_writes_zero(self, tmp_path):
        """`0` is the documented "unknown" answer; `min(context, 0)` would write it."""
        from shardly import omp

        entry = self._unknown(tmp_path / "unknown")
        assert omp._advertised_window(entry, context=100000) == 100000

    def test_the_written_entry_round_trips_the_clamped_window(self, tmp_path, monkeypatch):
        from shardly import omp

        entry = self._model(tmp_path / "trained", 40960)
        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: http://old\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")

        assert omp.write_omp_entry(entry, mode="single", context=100000) is True
        assert "contextWindow: 40960" in target.read_text()
        assert omp.advertised_window(entry.name) == 40960

    def test_unset_still_derives_the_serving_mode_window(self, tmp_path, monkeypatch):
        """The clamp must not quietly reinstate the pre-514b2ab recompute."""
        from shardly import omp

        entry = self._model(tmp_path / "trained", 40960)
        monkeypatch.setattr(
            omp, "omp_context_window", lambda entry, mode="": 48000 if mode == "shard" else 20679
        )
        assert omp._advertised_window(entry, mode="shard", context=None) == 48000

    def test_an_explicit_window_is_clamped_by_the_shard_prefill_ceiling(
        self, tmp_path, monkeypatch
    ):
        """Measured on Qwen3-14B-4bit: trained 40,960, pair dies past 32,000.

        `--context 40000` on a sharded pair was written verbatim, so omp planned
        8,000 tokens that die at prefill — `SHARD_PREFILL_CEILING` records a
        40,028-token prompt OOM'ing rank 1 at 20,224 tokens of prefill.
        """
        from shardly import models as model_ops, omp

        monkeypatch.setattr(model_ops, "_effective_prefill_step", lambda _c: 256)
        entry = self._model(tmp_path / "trained", 40960)
        assert omp._advertised_window(entry, mode="shard", context=40000) == 32000
        assert omp._advertised_window(entry, mode="shard", context=40000) == (
            model_ops.SHARD_PREFILL_CEILING
        )

    def test_an_explicit_window_is_not_clamped_by_swap(self, tmp_path, monkeypatch):
        """A GUARD, and it passes at base: the flag must stay not-inert.

        `514b2ab` made `--context` the user's decision instead of a re-derivation
        of live swap. Pinning swap far above the danger line must NOT halve an
        explicit 30,000 down to 15,000 — that is the regression the flag exists to
        escape, and `_hard_ceiling` must only apply the pair's PREFILL wall.
        """
        from shardly import models as model_ops, omp

        monkeypatch.setattr(model_ops, "_effective_prefill_step", lambda _c: 256)
        monkeypatch.setattr(model_ops, "_swap_pressure", lambda: 0.99)
        entry = self._model(tmp_path / "trained", 40960)
        assert omp._advertised_window(entry, mode="shard", context=30000) == 30000

    def test_a_packed_server_clamps_to_its_enforced_context(self, tmp_path, monkeypatch):
        """A GUARD (passes at base): packed weights never shard, so the pair wall
        must not cut their own enforced `--context` — 32,768 is not overridden by
        the 32,000 shard figure even if a stray mode says "shard"."""
        from shardly import packed
        from shardly.config import LAMQ_CONTEXT

        monkeypatch.setattr(packed, "is_packed", lambda path: True)
        entry = self._packed(tmp_path / "packed")
        assert omp._advertised_window(entry, mode="shard", context=100000) == LAMQ_CONTEXT

    def test_a_hand_edited_window_is_not_reported_as_servable(self, tmp_path, monkeypatch):
        """A stale `contextWindow: 100000` flowed into `ps`/`list`/`show` verbatim.

        The file is an honest mirror of what was configured, but every consumer
        must read a window that can actually be served: 40,960 trained and 32,000
        at the pinned step means 100,000 reports 32,000.
        """
        from shardly import cli, models as model_ops, omp

        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (2 Macs, sharded)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 24000)
        monkeypatch.setattr(model_ops, "_effective_prefill_step", lambda _c: 256)
        entry = self._model(tmp_path / "trained", 40960)
        assert omp.write_omp_entry(entry, mode="shard", context=40000) is True
        assert "contextWindow: 32000" in target.read_text()

        # Hand-edit past both ceilings, then read it back the way `ps`/`list` do.
        target.write_text(
            target.read_text().replace("contextWindow: 32000", "contextWindow: 100000")
        )
        assert omp.advertised_window(entry.name) == 100000, "the file is read verbatim"
        assert cli.servable_context(entry, mode="shard") == 32000

    def test_a_hand_edited_negative_window_falls_back_to_the_derived_one(
        self, tmp_path, monkeypatch
    ):
        """Found in review: the read guard tested truthiness, so `-5` passed.

        `min(-5, 32000)` is `-5`, so a hand-edited negative reached `ps`, `list`
        and `show` verbatim — printing a window of minus five tokens and
        "(-5) trim agent prompt". The writer refuses a negative; the reader was
        only checking that the value was non-zero.
        """
        from shardly import cli, models as model_ops, omp

        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (2 Macs, sharded)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 24000)
        monkeypatch.setattr(model_ops, "_effective_prefill_step", lambda _c: 256)
        entry = self._model(tmp_path / "trained", 40960)
        assert omp.write_omp_entry(entry, mode="shard", context=40000) is True

        target.write_text(target.read_text().replace("contextWindow: 32000", "contextWindow: -5"))
        assert omp.advertised_window(entry.name) == -5, "the file is read verbatim"
        served = cli.servable_context(entry, mode="shard")
        assert served > 0, "a negative never reaches ps/list/show"
        assert served != -5

    def test_a_single_mode_read_with_an_unreadable_config_reports_no_zero(
        self, tmp_path, monkeypatch
    ):
        """The read path's `if ceiling` guard, and it passes at base.

        In single mode with an unreadable config `_hard_ceiling` is 0 (unknown);
        `min(advertised, 0)` would report a 0-token window for a machine that
        works. This is why the guard is not defensive noise.
        """
        from shardly import cli, omp

        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(omp, "_mode_label", lambda path, **k: " (this Mac)")
        monkeypatch.setattr(omp, "omp_context_window", lambda entry, mode="": 24000)
        entry = self._unknown(tmp_path / "unknown")
        assert omp.write_omp_entry(entry, mode="single", context=20000) is True

        assert cli.servable_context(entry, mode="single") == 20000


# --------------------------------------------------------------------------
# Swap pressure: the OOM that looked like a too-large model
# --------------------------------------------------------------------------


class TestSwapPressure:
    """An OOM at prefill looked like a model too large to run. It was not.

    A 140k-token prefill failed with Metal's "Insufficient Memory" at 47k tokens
    while swap sat at 14.3 of 15.4 GB. The same model then loaded and passed
    every gate once the swap was reclaimed, so model size was never the problem.
    """

    def test_parses_used_over_total(self, monkeypatch):
        monkeypatch.setattr(
            pair.subprocess,
            "run",
            lambda *a, **k: type(
                "R",
                (),
                {
                    "stdout": "vm.swapusage: total = 15360.00M  used = 14310.56M  "
                    "free = 1049.44M  (encrypted)"
                },
            )(),
        )
        assert pair.swap_used_fraction() == pytest.approx(0.9316, abs=0.001)

    def test_unparseable_swap_output_is_none_not_safe(self, monkeypatch):
        """0.0 means MEASURED AND IDLE. Real output that parses to nothing is
        not safe — it is unknown, and every consumer reads 0.0 as no pressure,
        which is how a unit change in `vm.swapusage` disabled the whole policy."""
        monkeypatch.setattr(
            pair.subprocess,
            "run",
            lambda *a, **k: type("R", (), {"stdout": ""})(),
        )
        assert pair.swap_used_fraction() is None

    @pytest.mark.parametrize(
        "sample",
        [
            "vm.swapusage: total = 17920.00M  used = 14336.00M  free = 3584.00M",
            "vm.swapusage: total = 17.50G  used = 14.00G  free = 3.50G",
            "vm.swapusage: total = 18350080K  used = 14680064K  free = 3670016K",
            "vm.swapusage: total = 0.0170898T  used = 0.0136719T  free = 0.0034180T",
            "vm.swapusage: total = 18790481920  used = 15032385536  free = 3758096384",
        ],
    )
    def test_every_unit_parses_to_the_same_ratio(self, monkeypatch, sample):
        """A ratio is unit-free. The `M` was a literal in the old pattern, so a
        macOS update printing G, K, T or bare bytes answered 0.0 — "safe" — and
        silently disabled the swap-safety policy."""
        monkeypatch.setattr(
            pair.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": sample})()
        )
        assert pair.swap_used_fraction() == pytest.approx(0.80, abs=0.001)

    @pytest.mark.parametrize(
        "sample",
        [
            "total = 7168M used = 6897",
            "total = 7.00G used = 6897",
        ],
    )
    def test_a_bare_number_beside_a_suffixed_one_is_unmeasurable(self, monkeypatch, sample):
        """Found in review, and it was a regression in the parser itself.

        A bare number was read as bytes; beside a mebibyte field that gives a
        ratio near 1e-7, which every consumer reads as "idle" — C15's exact
        failure, reintroduced by the code meant to fix it. A missing unit means
        the field is unreadable, not that it is bytes.
        """
        monkeypatch.setattr(
            pair.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": sample})()
        )
        assert pair.swap_used_fraction() is None

    def test_exponent_notation_parses(self, monkeypatch):
        """sysctl may print `1.5032e+10`. The first pattern stopped at the `e`,
        so one side truncated and the other did not: ~1e-11, read as idle."""
        monkeypatch.setattr(
            pair.subprocess,
            "run",
            lambda *a, **k: type(
                "R", (), {"stdout": "total = 1.879048192e+10 used = 1.5032385536e+10"}
            )(),
        )
        assert pair.swap_used_fraction() == pytest.approx(0.80, abs=0.001)

    def test_a_zero_total_with_something_used_is_unmeasurable(self, monkeypatch):
        """Zero total WITH used is impossible arithmetic, so it is a parse fault.

        Distinguished from the zero-zero case below: treating both as unmeasurable
        would halve the window and warn on every load for the first minutes after
        a reboot.
        """
        monkeypatch.setattr(
            pair.subprocess,
            "run",
            lambda *a, **k: type("R", (), {"stdout": "total = 0M used = 5M"})(),
        )
        assert pair.swap_used_fraction() is None

    def test_a_freshly_booted_mac_with_no_swapfile_reads_idle(self, monkeypatch):
        """Every Mac reports `total = 0.00M used = 0.00M` until `dynamic_pager`
        creates the first swapfile. That is measured-and-idle, not unmeasurable:
        answering None here sets pressure to SWAP_DANGER, which halves the
        advertised window and warns before a load on a machine with no swap at
        all -- for the first minutes after every reboot."""
        monkeypatch.setattr(
            pair.subprocess,
            "run",
            lambda *a, **k: type(
                "R", (), {"stdout": "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"}
            )(),
        )
        assert pair.swap_used_fraction() == 0.0
        assert pair.swap_pressure() == 0.0

    @pytest.mark.parametrize(
        "sample",
        ["total = 1e400M used = 100M", "total = 1e400M used = 5e399M"],
    )
    def test_a_non_finite_field_is_unmeasurable(self, monkeypatch, sample):
        """`1e400` overflows to inf. `inf / 100` is 0.0 and `inf / inf` is nan;
        both compare below the danger line, so both would read as idle."""
        monkeypatch.setattr(
            pair.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": sample})()
        )
        assert pair.swap_used_fraction() is None

    @pytest.mark.parametrize(
        "sample,expected",
        [
            ("total = 4,000.00M used = 2,000.00M", 0.5),
            # Truth 0.8301. A pattern that stopped at the comma truncated every
            # number to its leading digit and read this machine as 0.5 -- idle.
            ("total = 2,048.00M used = 1,700.00M", 0.8301),
            ("total = 7,168.00M used = 6,897.00M", 0.9622),
        ],
    )
    def test_grouped_thousands_are_read_whole(self, monkeypatch, sample, expected):
        """Found in final review: comma separators silently truncated the field.

        Every digit group became its first digit, so a machine at 0.83 read 0.5 --
        under the danger line, and the policy stood down. Fail-loud for 4,000/2,000
        by coincidence, fail-idle for 2,048/1,700.
        """
        monkeypatch.setattr(
            pair.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": sample})()
        )
        assert pair.swap_used_fraction() == pytest.approx(expected, abs=0.001)

    def test_a_measured_idle_machine_still_reads_zero(self, monkeypatch):
        """The None fallback must not replace a real zero: nothing used is a
        measurement, and it means no pressure."""
        monkeypatch.setattr(
            pair.subprocess,
            "run",
            lambda *a, **k: type(
                "R", (), {"stdout": "total = 7.00G  used = 0.00G  free = 7.00G"}
            )(),
        )
        assert pair.swap_used_fraction() == 0.0

    def test_a_missing_sysctl_is_not_a_swap_problem(self, monkeypatch):
        """The probe is an optimisation: a machine where `sysctl` cannot run at
        all is not a machine in swap danger. Only parsed-nothing-from-real-output
        is ambiguous."""

        def boom(*args, **kwargs):
            raise OSError("no such file")

        monkeypatch.setattr(pair.subprocess, "run", boom)
        assert pair.swap_used_fraction() == 0.0

    def test_unmeasurable_pressure_reads_at_the_line(self, monkeypatch):
        """The policy comparison must go conservative without refusing to run:
        AT `SWAP_DANGER`, so every `>=` consumer trips."""
        monkeypatch.setattr(pair, "swap_used_fraction", lambda: None)
        assert pair.swap_pressure() == pair.SWAP_DANGER

    def test_an_unmeasurable_reading_is_never_rendered_as_a_percentage(self):
        """Printing the `SWAP_DANGER` fallback as "80%" would fabricate a
        reading in the one command whose job is honest readings."""
        assert pair.swap_text(None) == "unmeasurable"
        assert pair.swap_text(0.9316) == "93%"

    def test_warns_before_a_load_that_pressure_will_fail(self, monkeypatch, tmp_path):
        """The warning is the whole point: it redirects the user from "model too
        big" to "free memory", which is what actually fixed it here."""
        logged: list[str] = []
        monkeypatch.setattr(pair, "swap_used_fraction", lambda: 0.93)
        monkeypatch.setattr(pair, "log", lambda message: logged.append(message))
        monkeypatch.setattr(pair, "stop", lambda *a, **k: pair.KillResult(True))
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: True)
        monkeypatch.setattr(pair, "fits_one_mac", lambda path: True)

        class Abort(Exception):
            pass

        def stop_here(self, *args, **kwargs):
            raise Abort

        model = tmp_path / "m"
        model.mkdir()
        shell = type(
            "S",
            (),
            {
                "local": lambda self, *a: type("P", (), {"returncode": 1, "stdout": ""})(),
                "peer": lambda self, *a: type("P", (), {"returncode": 1, "stdout": ""})(),
                "peer_kill": lambda self: None,
                "spawn": stop_here,
            },
        )()

        with pytest.raises(Abort):
            pair.start(Cluster(), str(model), shell=shell)

        assert any("swap" in message for message in logged), logged


# --------------------------------------------------------------------------
# Leaked servers: an orphan rank holds the ring port and wedges the next start
# --------------------------------------------------------------------------


class TestLeakGuard:
    """A wedged rank 0 keeps port 5555 bound, and the next start then fails with
    `Couldn't bind socket (error: 49)`, which reads like a missing Thunderbolt
    address rather than a stuck process."""

    def test_a_serving_process_is_never_a_leak(self, monkeypatch):
        """A long-lived server that answers its API is the intended state."""
        monkeypatch.setattr(pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: True)
        monkeypatch.setattr(
            pair, "_local_server_pids", lambda: [(123, 99999.0, "Mon Jan 1 00:00:00 2024")]
        )
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: True)
        assert pair.find_leaks(Cluster(), shell=_QuietShell()) == []

    def test_an_orphan_that_does_not_answer_is_a_leak(self, monkeypatch):
        monkeypatch.setattr(pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: False)
        monkeypatch.setattr(
            pair, "_local_server_pids", lambda: [(123, 30.0, "Mon Jan 1 00:00:00 2024")]
        )
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: True)
        leaks = pair.find_leaks(Cluster(), shell=_QuietShell())
        assert [leak.pid for leak in leaks] == [123]
        assert leaks[0].age == 30.0

    def test_find_leaks_carries_the_start_stamp_for_compare_and_kill(self, monkeypatch):
        """`age` is relative and cannot prove a pid was not reused; the stamp can."""
        monkeypatch.setattr(pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: False)
        monkeypatch.setattr(
            pair,
            "_local_server_pids",
            lambda: [(123, 30.0, "Mon Jan  1 00:00:00 2024")],
        )
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: True)
        leaks = pair.find_leaks(Cluster(), shell=_QuietShell())
        assert leaks[0].lstart == "Mon Jan  1 00:00:00 2024"

    def test_a_held_ring_port_is_reported_even_with_no_local_pid(self, monkeypatch):
        """The port is the symptom that actually breaks the next start."""
        monkeypatch.setattr(pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: False)
        monkeypatch.setattr(pair, "_local_server_pids", lambda: [])
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: False)
        leaks = pair.find_leaks(Cluster(), shell=_QuietShell())
        assert any("port" in leak.where for leak in leaks)

    def test_a_running_peer_is_a_leak_when_nothing_serves(self, monkeypatch):
        monkeypatch.setattr(pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: False)
        monkeypatch.setattr(pair, "_local_server_pids", lambda: [])
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: True)
        leaks = pair.find_leaks(Cluster(), shell=_PeerUpShell())
        assert any(leak.where == "peer" for leak in leaks)

    def test_an_idle_supervisor_does_not_hide_an_orphan(self, monkeypatch):
        """An idle supervisor answers 503 by design, so it is NOT healthy.

        `find_leaks` used to return `[]` whenever `api.healthy` was False, which
        is every quiet morning once a supervisor exists. A rank 0 orphaned by a
        restart then sat beside the idle supervisor, invisible, holding a ring
        socket until the next start failed with "Couldn't bind socket (error: 49)".
        Health cannot identify the supervisor's own child; parentage can.
        """
        monkeypatch.setattr(pair, "supervisor_running", lambda: True)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: False)
        monkeypatch.setattr(pair, "_supervisor_children", lambda: set())
        monkeypatch.setattr(
            pair, "_local_server_pids", lambda: [(123, 30.0, "Mon Jan  1 00:00:00 2024")]
        )
        monkeypatch.setattr(pair, "_listening_pids", lambda port: [])
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: True)

        leaks = pair.find_leaks(Cluster(), shell=_QuietShell())
        assert [leak.pid for leak in leaks] == [123]
        assert "beside a live supervisor" in leaks[0].detail

    def test_a_healthy_sharded_pair_is_not_flagged_for_holding_its_ring(self, monkeypatch):
        """A supervised sharded rank 0 legitimately holds 5555.

        Reporting a held ring port without asking WHO holds it flagged every
        healthy pair, which is the false positive that made the port check
        conditional on health in the first place.
        """
        monkeypatch.setattr(pair, "supervisor_running", lambda: True)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: True)
        monkeypatch.setattr(pair, "_supervisor_children", lambda: {5555})
        monkeypatch.setattr(
            pair, "_local_server_pids", lambda: [(5555, 30.0, "Mon Jan  1 00:00:00 2024")]
        )
        monkeypatch.setattr(pair, "_listening_pids", lambda port: ["5555"])
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: False)

        assert pair.find_leaks(Cluster(), shell=_QuietShell()) == []

    def test_a_stray_ring_holder_beside_a_healthy_pair_is_a_leak(self, monkeypatch):
        """The port must be judged by its holder, not by health."""
        monkeypatch.setattr(pair, "supervisor_running", lambda: True)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: True)
        monkeypatch.setattr(pair, "_supervisor_children", lambda: {5555})
        monkeypatch.setattr(
            pair, "_local_server_pids", lambda: [(5555, 30.0, "Mon Jan  1 00:00:00 2024")]
        )
        monkeypatch.setattr(pair, "_listening_pids", lambda port: ["5555", "7777"])
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: False)

        leaks = pair.find_leaks(Cluster(), shell=_QuietShell())
        assert any("7777" in leak.detail for leak in leaks)

    def test_the_idle_supervisor_is_not_a_leak(self, monkeypatch):
        """It holds the client port with no model loaded — that is its purpose.

        An unloaded model cannot answer /health, so treating "listening but not
        healthy" as an orphan reported the idle state as a fault every quiet morning.
        """
        monkeypatch.setattr(pair, "supervisor_running", lambda: True)
        monkeypatch.setattr(pair.api, "healthy", lambda cluster: False)
        monkeypatch.setattr(pair, "_local_server_pids", lambda: [])
        monkeypatch.setattr(pair, "_port_free", lambda *a, **k: False)
        assert pair.find_leaks(Cluster(), shell=_PeerUpShell()) == []

    def test_killing_leaks_is_idempotent(self, monkeypatch):
        killed: list[str] = []
        monkeypatch.setattr(pair, "find_leaks", lambda *a, **k: [])
        assert pair.kill_leaks(Cluster(), shell=_QuietShell()) == []
        assert killed == []


class TestKillLeaksTargetsOnlyWhatItFound:
    """`kill_leaks` used a blanket `pkill -9 -f SERVER_PATTERN` plus an
    unconditional peer kill, discarding the exact pids `find_leaks` computed.

    The pattern also matches a live, healthy server and any unrelated process
    whose command line merely contains it, so the blanket kill could take down a
    working pair. Pitchfork #877 is the real incident: a stale pid was reassigned
    to an unrelated agent and force-killed.
    """

    def _record(self, monkeypatch):
        signalled: list[tuple[int, str]] = []
        monkeypatch.setattr(
            pair,
            "_kill_leaked_process",
            lambda pid, lstart, **k: signalled.append((pid, lstart)),
        )
        return signalled

    def test_only_the_local_pids_are_signalled_and_the_peer_is_not(self, monkeypatch):
        signalled = self._record(monkeypatch)
        leaked = [
            pair.Leak(pid=101, where="this Mac", lstart="Mon Jan 1 00:00:00 2024"),
            pair.Leak(pid=202, where="this Mac", lstart="Tue Jan 2 00:00:00 2024"),
            pair.Leak(pid=0, where="peer", detail="peer worker still running"),
            pair.Leak(pid=0, where="port 5555", detail="ring port held"),
        ]
        monkeypatch.setattr(pair, "find_leaks", lambda *a, **k: leaked)
        shell = _RecordingShell()
        assert pair.kill_leaks(Cluster(), shell=shell) == leaked
        assert signalled == [
            (101, "Mon Jan 1 00:00:00 2024"),
            (202, "Tue Jan 2 00:00:00 2024"),
        ], "a pid 0 peer/ring-port leak must never be signalled"
        assert shell.commands == [], "a blanket pkill/peer_kill must never run"

    def test_a_server_not_found_is_never_signalled(self, monkeypatch):
        """A healthy server is not a leak, so it never reaches the kill path."""
        signalled = self._record(monkeypatch)
        monkeypatch.setattr(pair, "find_leaks", lambda *a, **k: [])
        assert pair.kill_leaks(Cluster(), shell=_QuietShell()) == []
        assert signalled == []

    def test_a_found_server_is_signalled(self, monkeypatch):
        """Regression pin: the old code found pids and ignored them entirely."""
        signalled = self._record(monkeypatch)
        monkeypatch.setattr(
            pair,
            "find_leaks",
            lambda *a, **k: [
                pair.Leak(pid=101, where="this Mac", lstart="Mon Jan 1 00:00:00 2024")
            ],
        )
        pair.kill_leaks(Cluster(), shell=_QuietShell())
        assert signalled == [(101, "Mon Jan 1 00:00:00 2024")]


def _ladder(monkeypatch, stamp_after: str | None):
    """Record the signals one `_kill_leaked_process` sends, without real waits."""
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(pair.os, "getpgid", lambda pid: 4242)
    monkeypatch.setattr(pair.os, "getpgrp", lambda: 1)
    monkeypatch.setattr(pair.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    monkeypatch.setattr(pair.time, "sleep", lambda seconds: None)
    clock = {"t": 0.0}

    def monotonic():
        clock["t"] += 1.0
        return clock["t"]

    monkeypatch.setattr(pair.time, "monotonic", monotonic)
    reads = {"n": 0}

    def lstart(pid):
        reads["n"] += 1
        # First read is the identity check, later reads are the wait loop's polls.
        return "stamp" if read_ok(reads["n"]) else stamp_after

    def read_ok(n: int) -> bool:
        return stamp_after is None or n == 1

    monkeypatch.setattr(pair, "_process_lstart", lstart)
    pair._kill_leaked_process(101, "stamp", grace=3.0)
    return sent


def test_the_kill_ladder_terms_then_hard_kills(monkeypatch):
    """A leaked server gets SIGTERM and a bounded grace before SIGKILL."""
    sent = _ladder(monkeypatch, stamp_after=None)
    assert sent[0] == (4242, signal.SIGTERM)
    assert sent[-1] == (4242, signal.SIGKILL)
    assert sent.count((4242, signal.SIGKILL)) == 1


def test_the_ladder_stops_once_the_process_is_gone(monkeypatch):
    """If the pid changes identity (or vanishes) during the grace, no SIGKILL."""
    sent = _ladder(monkeypatch, stamp_after="reused")
    assert sent == [(4242, signal.SIGTERM)]


def test_a_reused_pid_never_receives_a_signal(monkeypatch):
    """Compare-and-kill: a changed start stamp means "not our process"."""
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(pair, "_process_lstart", lambda pid: "Tue Jan 2 00:00:00 2024")
    monkeypatch.setattr(pair.os, "getpgid", lambda pid: 4242)
    monkeypatch.setattr(pair.os, "getpgrp", lambda: 1)
    monkeypatch.setattr(pair.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    pair._kill_leaked_process(101, "Mon Jan 1 00:00:00 2024")
    assert sent == []


def test_an_unmeasurable_start_stamp_means_no_kill(monkeypatch):
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(pair.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    pair._kill_leaked_process(101, "")
    assert sent == []


def test_the_group_is_signalled_so_a_shim_child_dies_too(monkeypatch):
    """A leaked `server_shim` can hold the real server as a child; only the group
    reaches the child that holds the ring port."""
    sent = _ladder(monkeypatch, stamp_after=None)
    assert {pgid for pgid, _ in sent} == {4242}


def test_a_leak_inside_the_supervisors_own_group_kills_only_the_pid(monkeypatch):
    """Signalling the supervisor's own group would kill the supervisor."""
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(pair, "_process_lstart", lambda pid: "stamp")
    monkeypatch.setattr(pair.os, "getpgid", lambda pid: 77)
    monkeypatch.setattr(pair.os, "getpgrp", lambda: 77)
    monkeypatch.setattr(pair.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(pair.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        pair.os, "killpg", lambda pgid, sig: pytest.fail("never signal our own group")
    )
    pair._kill_leaked_process(101, "stamp", grace=0.0)
    assert killed == [(101, signal.SIGTERM), (101, signal.SIGKILL)]


def test_a_process_that_vanished_before_the_signal_is_not_an_error(monkeypatch):
    monkeypatch.setattr(pair, "_process_lstart", lambda pid: "stamp")
    monkeypatch.setattr(pair.os, "getpgid", lambda pid: 4242)
    monkeypatch.setattr(pair.os, "getpgrp", lambda: 1)

    def gone(pgid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(pair.os, "killpg", gone)
    pair._kill_leaked_process(101, "stamp", grace=0.0)


class _QuietShell:
    def local(self, *a, **k):
        return type("P", (), {"returncode": 0, "stdout": ""})()

    def peer_running(self, *a, **k):
        return False

    def peer_kill(self, *a, **k):
        return None


class _PeerUpShell(_QuietShell):
    def peer_running(self, *a, **k):
        return True


class _RecordingShell(_QuietShell):
    def __init__(self):
        self.commands: list = []

    def local(self, cmd, **k):
        self.commands.append(list(cmd))
        return type("P", (), {"returncode": 0, "stdout": ""})()

    def peer_kill(self, *a, **k):
        self.commands.append(["peer_kill"])


class _RefusingShell(_QuietShell):
    """Shell that fails any command, so a launch would be visible as a failure."""

    def remote(self, *a, **k):
        raise AssertionError("shard precheck must not contact the peer")

    def spawn(self, *a, **k):
        raise AssertionError("shard precheck must not launch a rank")


@pytest.mark.parametrize(
    ("ps_calls", "expected"),
    [
        (
            {"comm": "python3.12", "etime": "00:42", "lstart": "Mon Jan  1 00:00:00 2024"},
            [(7, 42.0, "Mon Jan  1 00:00:00 2024")],
        ),
        (
            # Not a python process: the ssh holder matches the pattern too.
            {"comm": "ssh", "etime": "00:42", "lstart": "Mon Jan  1 00:00:00 2024"},
            [],
        ),
    ],
)
def test_local_server_pids_capture_the_start_stamp(monkeypatch, ps_calls, expected):
    """The stamp is the identity a compare-and-kill needs; `etime` is relative."""

    def fake_run(argv, **kwargs):
        if argv[0] == "pgrep":
            out = "7"
        elif "comm=" in argv:
            out = ps_calls["comm"]
        elif "etime=" in argv:
            out = ps_calls["etime"]
        else:
            out = ps_calls["lstart"]
        return type("R", (), {"stdout": out + "\n", "returncode": 0})()

    monkeypatch.setattr(pair.subprocess, "run", fake_run)
    assert pair._local_server_pids() == expected


def test_etime_parsing_covers_every_ps_shape():
    """ps prints [[dd-]hh:]mm:ss; a wrong parse showed a 7s process as 20783 days."""
    assert pair._parse_etime("01:26") == 86
    assert pair._parse_etime("1-17:55:14") == 150914
    assert pair._parse_etime("2-16:11:35") == 231095
    assert pair._parse_etime("") == 0.0


def test_duration_is_not_confused_with_a_timestamp():
    """`human_age` takes a timestamp; passing a duration claimed 20783 days.

    The leak message showed a process alive for seconds as 'up 20783 days ago',
    so durations need their own formatter.
    """
    from shardly.formatting import human_duration

    assert human_duration(7) == "7 seconds"
    assert human_duration(90) == "1 minute"
    assert human_duration(7200) == "2 hours"
    assert "days" in human_duration(200000)


# --------------------------------------------------------------------------
# Sharding capability: most architectures cannot be split
# --------------------------------------------------------------------------


_FIND_UNSHARDED = r"""
import contextlib, importlib, io, pathlib
import mlx_lm

base = pathlib.Path(mlx_lm.__file__).parent / "models"
for path in sorted(base.glob("*.py")):
    name = path.stem
    if name.startswith("_"):
        continue
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            arch = importlib.import_module("mlx_lm.models." + name)
    except BaseException:
        continue
    model_cls = getattr(arch, "Model", None)
    if model_cls is None:
        continue
    if not any("shard" in c.__dict__ for c in model_cls.__mro__):
        print(name)
        break
"""


def _unsharded_model_type() -> str:
    """An mlx-lm architecture whose Model really has no shard(), found by class.

    Resolving by MRO rather than by source text is the point: a subclass can
    inherit `shard()` while its own file never contains `def shard`.

    Discovered in the *serving* interpreter, not this process. The suite must run
    anywhere (`uv run --with pytest pytest`), and mlx-lm is deliberately absent
    from the tool environment -- a bare in-process import made four tests depend
    on the checkout happening to be run from the mlx venv. Asking the interpreter
    that actually serves models is both honest and the production path.
    """
    import subprocess

    from shardly.config import VENV_PY

    out = subprocess.run(
        [str(VENV_PY), "-c", _FIND_UNSHARDED],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""


class TestShardCapability:
    """97 of 125 mlx-lm model modules implement no `shard()`.

    Starting a sharded server on the others costs a full cold load on both
    machines before failing with "The model does not support tensor parallelism
    but a tensor_group was provided", which reads like a link fault. The coder
    model actually in use (qwen3_moe) is one of the unsupported ones.
    """

    @needs_weights
    def test_a_model_that_can_shard_is_accepted(self):
        """qwen3_moe gained shard() in mlx-lm 0.32.2 (it had none in 0.31.3).

        So the coder can now be split across both Macs, which it could not when
        this was first measured.
        """
        from shardly.config import model_dir

        ok, reason = model_ops.supports_sharding(
            str(model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit"))
        )
        assert ok is True, reason

    def test_a_model_without_shard_is_rejected_with_a_reason(self, tmp_path):
        """Most architectures still implement no shard(); the check must name it.

        Only 24 of 137 modules in 0.32.2 (17 of 119 in 0.31.3) can be split, so an
        unsupported model must be refused with the reason rather than after a cold
        load on both machines.
        """
        model = tmp_path / "m"
        model.mkdir()
        # Pick a type genuinely lacking shard() by resolving its class, not its
        # module text: a subclass inherits shard() without containing `def shard`,
        # and the text check this replaced reported such models as unshardable.
        unsupported = _unsharded_model_type()
        assert unsupported, "no known-unshardable module to test against"
        (model / "config.json").write_text(json.dumps({"model_type": unsupported}))

        ok, reason = model_ops.supports_sharding(str(model))
        assert ok is False
        assert unsupported in reason and "shard" in reason

    def test_a_subclass_inherits_shard_without_declaring_it(self, tmp_path):
        """`qwen3_5_moe` has no `def shard` of its own; it extends `qwen3_5`.

        The old text check refused it, which refused `Ornith-1.5-35B-A3B` and any
        other MoE built on that base — a model this pair can actually split.
        """
        from shardly.config import capabilities

        # The claim under test is about mlx-lm's class hierarchy, which lives in
        # the serving interpreter. capabilities() reports the MRO-resolved owner,
        # so a non-empty owner IS the proof that a subclass inherited shard().
        facts = capabilities("qwen3_5_moe")
        assert facts.get("found") is True
        assert facts.get("shard_owner"), facts

        model = tmp_path / "m"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
        ok, reason = model_ops.supports_sharding(str(model))
        assert ok is True, reason

    def test_unreadable_config_is_rejected_not_assumed_supported(self, tmp_path):
        ok, reason = model_ops.supports_sharding(str(tmp_path))
        assert ok is False
        assert "config" in reason

    def test_start_refuses_a_doomed_shard_before_launching_ranks(self, monkeypatch, tmp_path):
        """The refusal must happen before any process starts.

        qwen3_moe became shardable in 0.32.2, so this uses an architecture that is
        still genuinely unsupported rather than assuming the coder cannot split.
        """
        unsupported = _unsharded_model_type()
        assert unsupported, "no known-unshardable module to test against"
        model = tmp_path / "m"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": unsupported}))

        def boom(*args, **kwargs):
            raise AssertionError("no rank may be launched for an unshardable model")

        monkeypatch.setattr(pair, "spawn", boom, raising=False)
        monkeypatch.setattr(pair, "swap_used_fraction", lambda: 0.0)

        result = pair.start(
            Cluster(peer_override="peer@example.test"),
            str(model),
            mode="shard",
            shell=_RefusingShell(),
        )
        assert result.ok is False
        assert "cannot shard" in result.detail


def test_a_failed_shard_probe_does_not_erase_serving_gates(monkeypatch, tmp_path):
    """A forced shard run is a probe, not the serving configuration.

    This actually happened: a shard-mode `load` failure on an unshardable arch
    overwrote a genuine single-Mac pass, and the model dropped out of `use` even
    though it serves fine on one Mac.
    """
    from shardly import cli

    serving = ModelEntry(
        name="m",
        gates={
            "load": "pass",
            "generate": "pass",
            "tools": "pass",
            "context": "pass",
            "memory": "pass",
        },
    )
    saved: dict = {}

    monkeypatch.setattr(cli, "with_disk", lambda: {"m": serving})
    monkeypatch.setattr(cli, "save_registry", lambda models, **kwargs: saved.update(models))
    # `cmd_test` now resolves through `_registry_including_disk`, which also
    # persisting newly-found disk models is by design. Stub it so this test is
    # about the gate contract, not about what happens to be in ~/shardly-cluster.
    monkeypatch.setattr(cli, "with_disk", lambda: {"m": serving})
    from shardly import models as model_ops

    monkeypatch.setattr(model_ops, "test_model", lambda *a, **k: {"memory": True, "load": False})

    code = cli.cmd_test("m", mode="shard")

    assert code != 0
    # The contract: a failed FORCED probe must not record gates. Asserting on
    # what was written to `m` specifically, not on the whole registry being
    # untouched -- discovery legitimately adds other entries.
    assert not (saved.get("m") and saved["m"].gates), (
        "a failed probe must not be written to the registry"
    )


# --------------------------------------------------------------------------
# Quantized KV cache: the only lever that materially raises usable context
# --------------------------------------------------------------------------


class TestKvQuantization:
    """KV quantization raised usable context from ~23.6k to ~52k tokens.

    On mlx-lm 0.31.3 this needed a local shim because the server never passed
    kv_bits to stream_generate. 0.32.2 added native flags, so what remains worth
    testing is that the launcher still asks for the quantization and for it to
    start at token zero.
    """

    def test_quantization_starts_at_the_first_token(self):
        """Upstream defaults to 5000, which lets the fp32 cache grow first.

        That growth is the allocation that actually overflows, so the saving has
        to apply from the beginning rather than after the damage.
        """
        assert pair.QUANTIZED_KV_START == 0

    def test_the_installed_server_supports_the_flags_we_pass(self):
        """A downgrade would otherwise fail at launch with argparse rejecting them.

        Checked against the real parser in the venv that serves, not a mock.
        """
        import subprocess

        out = subprocess.run(
            [
                str(pair.CLUSTER_DEFAULT.venv_py)
                if hasattr(pair, "CLUSTER_DEFAULT")
                else sys.executable,
                "-m",
                "mlx_lm.server",
                "--help",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        help_text = out.stdout + out.stderr
        for flag in (
            "--kv-bits",
            "--quantized-kv-start",
            "--prefill-step-size",
            "--prompt-cache-bytes",
        ):
            assert flag in help_text, (
                f"{flag} missing from mlx_lm.server --help: {help_text[-300:]}"
            )


def test_the_server_is_launched_with_kv_quantization():
    """The requirement is that the KV cache is quantized; how it is achieved is not.

    On mlx-lm 0.31.3 that needed a local shim. From 0.32.2 upstream has native
    `--kv-bits`, so the shim is gone and the flag is passed directly. This asserts
    the requirement, not the mechanism, so either implementation satisfies it.
    """
    from shardly.config import Cluster

    argv = pair.rank0_command(Cluster(), "/models/x")
    assert "--kv-bits" in argv, argv
    assert argv[argv.index("--kv-bits") + 1] == str(pair.KV_BITS)
    # Quantize from the first token: upstream's 5000 default lets the fp32 cache
    # grow first, which is the allocation that overflows.
    assert "--quantized-kv-start" in argv
    assert argv[argv.index("--quantized-kv-start") + 1] == "0"


def test_the_process_pattern_matches_both_launch_modules():
    """`stop` matched only `mlx_lm.server`, so launching through the shim made
    stop a no-op: the real server kept running, a restart bound a second one, and
    the stale unpatched server carried on answering. Hours went into debugging
    code that was never loaded."""
    import re

    from shardly.config import SERVER_PATTERN

    pattern = re.compile(SERVER_PATTERN)
    assert pattern.search("/venv/bin/python -m shardly.server_shim --model /models/x")
    assert pattern.search("/venv/bin/python -m mlx_lm.server --model /models/x")
    # and must not match this test runner or an editor buffer mentioning it
    assert not pattern.search("/venv/bin/python -m pytest tests/unit")


def test_prefill_step_size_is_configurable_and_passed_through():
    """Prefill step size, not KV size, was the binding constraint on context.

    The same 52k-token prompt OOM'd at exactly 26,624 tokens (13 x 2048) with
    either an fp16 or an 8-bit KV cache, so quantization was not the limit.
    Dropping --prefill-step-size to 512 moved the ceiling to at least 34,816,
    because each step's transient attention buffers scale with step size.
    """
    from shardly.config import Cluster

    argv = pair.rank0_command(Cluster(), "/models/x")
    assert "--prefill-step-size" in argv
    value = int(argv[argv.index("--prefill-step-size") + 1])
    # 2048 is upstream's default and is what failed here.
    assert value < 2048, value


# --------------------------------------------------------------------------
# Long-context harness: grading must test the code, not count answers
# --------------------------------------------------------------------------


def test_a_plausible_but_incomplete_repair_scores_zero(tmp_path):
    """Real failure: the model found both bugs but returned only two functions,
    dropping the dataclass the module defines. Applying it raised NameError at
    import, so the suite errored out.

    An answer-counting grader would have called that a success. Grading writes the
    reply back and runs the real tests, so it does not.
    """
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "tests" / "smoke" / "long_context")
    )
    import plant_bugs
    from generate import build

    project, _ = build(tmp_path)
    plant_bugs.plant(project)
    ok, detail = plant_bugs.check_planted(project)
    assert ok, detail

    # A logically-correct but incomplete fragment: right fixes, missing dataclass.
    fragment = (
        "```python\n"
        "def index_helper_0(values):\n"
        "    return sum(v.weight for v in values) / len(values)\n"
        "```\n"
    )
    code = re.search(r"```(?:python)?\n(.*?)```", fragment, re.DOTALL).group(1)

    from run import grade

    passed, output = grade(project, fragment)
    assert passed is False
    assert "Index0" in output or "NameError" in output


def test_rm_handles_symlinked_weights_and_reports_real_bytes(tmp_path, monkeypatch):
    """`mlx rm` reported success while freeing nothing.

    Three models were symlinks into an external store. `shutil.rmtree`
    raises on a symlink and the old code caught that as FileNotFoundError and
    passed, so the command printed "deleted" having removed nothing.
    """
    from shardly import cli

    real = tmp_path / "external-store" / "m"
    real.mkdir(parents=True)
    (real / "config.json").write_text("{}")
    (real / "weights.safetensors").write_bytes(b"\0" * 2048)

    link = tmp_path / "models" / "m"
    link.parent.mkdir()
    link.symlink_to(real)

    monkeypatch.setattr(cli, "model_dir", lambda name: link)
    # `entry_path` falls back to `config.model_dir` for an entry with no recorded
    # path, so both bindings name the same temp link.
    monkeypatch.setattr("shardly.config.model_dir", lambda name: link)
    monkeypatch.setattr(cli, "load_registry", lambda: {"m": ModelEntry(name="m")})
    monkeypatch.setattr(cli, "save_registry", lambda models, **kwargs: None)
    monkeypatch.setattr(cli.Shell, "peer_running", lambda self, *a, **k: False)
    monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: False)
    # A real Shell.remote returns a completed result; returning None made the
    # peer-delete check crash instead of being exercised.
    monkeypatch.setattr(
        cli.Shell,
        "remote",
        lambda self, *a, **k: type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})(),
    )

    assert cli.cmd_rm("m") == 0
    assert not real.exists(), "the real bytes must be gone, not just the link"
    assert not link.is_symlink(), "a dangling symlink must not be left behind"


def test_rm_deletes_the_entrys_recorded_path_not_a_derived_one(tmp_path, monkeypatch):
    """An external-store entry deletes ITS directory, and nothing under MODELS.

    `rm` used `model_dir(entry.name)` for the local target, so an entry pulled
    into another store deleted a registry-derived directory that was not its
    weights -- freeing nothing here while claiming success.
    """
    from shardly import cli

    models_root = tmp_path / "cluster" / "models"
    weights = tmp_path / "external-store" / "m"
    derived = models_root / "m"
    for directory in (weights, derived):
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}")
        (directory / "weights.safetensors").write_bytes(b"\0" * 128)

    entry = ModelEntry(name="m", path=str(weights))
    monkeypatch.setattr(cli, "model_dir", lambda name: models_root / name)
    monkeypatch.setattr("shardly.config.model_dir", lambda name: models_root / name)
    monkeypatch.setattr(cli, "load_registry", lambda: {"m": entry})
    monkeypatch.setattr(cli, "save_registry", lambda models, **kwargs: None)
    monkeypatch.setattr(cli.Shell, "peer_running", lambda self, *a, **k: False)
    monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: False)
    monkeypatch.setattr(
        cli.Shell,
        "remote",
        lambda self, *a, **k: type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})(),
    )

    assert cli.cmd_rm("m") == 0
    assert not weights.exists(), "the entry's own weights directory must be gone"
    assert derived.exists(), "a directory derived from the name was never its weights"


# --------------------------------------------------------------------------
# Discovery must not register a cache alias alongside the model it mirrors
# --------------------------------------------------------------------------


def test_discovery_skips_hf_cache_style_directory_names(tmp_path):
    """`mlx-community--Foo-4bit` is an exo/HF cache directory name.

    Registering it alongside the real `Foo-4bit` symlink gave `use` a 0-byte alias
    to pick instead of the weights.
    """
    from shardly.registry import discover

    real = tmp_path / "Foo-4bit"
    real.mkdir()
    (real / "config.json").write_text("{}")

    alias = tmp_path / "mlx-community--Foo-4bit"
    alias.mkdir()
    (alias / "config.json").write_text("{}")

    found = {e.name for e in discover(tmp_path, {})}
    assert found == {"Foo-4bit"}, found


def test_the_single_mac_budget_is_not_a_loadability_test():
    """GLM is 88.4% of the working set, above the 75% rule, and still serves.

    It loaded and answered "OK" in 16s on one Mac, so the rule is a KV-headroom
    budget rather than a statement that a model cannot run. Recording the
    distinction stops the next reader treating `fits_one_mac` as authoritative.
    """
    assert pair.SINGLE_RANK_BUDGET == 0.75
    # 15.70 / 17.76 = 88.4%, which fails the rule yet loads. The numbers are in
    # tests/smoke/compare/README.md with the measurement.


@needs_weights
def test_sharded_ranks_use_pipeline_parallelism():
    """Tensor parallelism costs 3.5x on a 2-Mac pair; --pipeline is store_true.

    Measured on Qwen3-Coder-30B 3bit, same prompt and 200 tokens: tensor
    parallel 12.1 tok/s, pipeline 42.5. Upstream defaults `--pipeline` off, so
    every layer is split across the ranks and all 48 pay a Thunderbolt round
    trip per token instead of only the stage boundary. Both ranks must agree on
    the strategy or the layers cannot be split at all.
    """
    from shardly.config import Cluster

    path = str(model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit"))
    for mode in ("single", "shard"):
        rank0 = pair.rank0_command(Cluster(), path, mode=mode)
        rank1 = pair.rank1_command(Cluster(), path, mode=mode)
        assert ("--pipeline" in rank0) == (mode == "shard"), mode
        assert ("--pipeline" in rank1) == (mode == "shard"), mode


def test_sharded_ranks_use_an_fp16_cache_and_single_mode_quantizes():
    """A quantized KV cache makes a sharded pair emit incoherent tokens.

    Measured on this pair with Qwen3-Coder-30B 3bit: sharded, the reply is
    "```python\nreversed_string = lambda s: s[::-1]\n```" with an fp16 cache
    and token soup with `--kv-bits 8`; a single Mac is coherent either way. So
    the flags must be absent in shard mode on BOTH ranks, and present in single
    mode -- the ranks still agree, which is what keeps the collectives in step.
    """
    from shardly.config import Cluster

    path = str(model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit"))
    for mode in ("single", "shard"):
        rank0 = pair.rank0_command(Cluster(), path, mode=mode)
        rank1 = pair.rank1_command(Cluster(), path, mode=mode)
        assert ("--kv-bits" in rank0) == ("--kv-bits" in rank1), mode
        assert ("--kv-bits" in rank0) == (mode == "single"), mode


@needs_weights
def test_mla_models_get_an_fp16_cache():
    """Quantized KV is incompatible with GLM's MLA attention.

    `glm4_moe_lite` calls `.swapaxes` on the cache's return value, but
    `QuantizedKVCache.update_and_fetch` returns a pair of 3-tuples rather than a
    tensor, so `--kv-bits 8` fails on the first token with
    `AttributeError: 'list' object has no attribute 'swapaxes'`.
    """
    # The installed GLM. The mlx-community 4-bit build of the same model was
    # deleted after the lmstudio quantization proved better on graded tasks and
    # passed the context gate; the architecture is identical, so this assertion
    # is about `glm4_moe_lite`, not about which quantization is on disk.
    assert pair.kv_bits_for(str(model_dir("GLM-4.7-Flash-MLX-4bit"))) == 0
    assert pair.kv_bits_for(str(model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit"))) == pair.KV_BITS


def test_an_unreadable_config_keeps_the_default_rather_than_disabling(tmp_path):
    """Guessing "unquantized" would silently give up half the context budget."""
    assert pair.kv_bits_for(str(tmp_path)) == pair.KV_BITS


def test_a_symlinked_model_reports_its_registered_name(tmp_path, monkeypatch):
    """The server reports the resolved path, which is the symlink's target.

    Three models are symlinks into an external store, so `mlx ps` displayed
    `mlx-community--GLM-4.7-Flash-4bit` at 0 B instead of `GLM-4.7-Flash-4bit` at
    23.8 GB -- the alias matched no registry entry.
    """
    from shardly import cli

    real = tmp_path / "external" / "mlx-community--Foo-4bit"
    real.mkdir(parents=True)
    link = tmp_path / "models" / "Foo-4bit"
    link.parent.mkdir()
    link.symlink_to(real)

    monkeypatch.setattr(cli, "load_registry", lambda: {"Foo-4bit": ModelEntry(name="Foo-4bit")})
    monkeypatch.setattr(cli, "model_dir", lambda name: link)

    assert cli._registered_name_for(real) == "Foo-4bit"


def test_an_unknown_served_path_falls_back_to_its_directory_name(tmp_path):
    from shardly import cli

    monkeypatch_free = tmp_path / "NotRegistered-4bit"
    monkeypatch_free.mkdir()
    assert cli._registered_name_for(monkeypatch_free) == "NotRegistered-4bit"


# --------------------------------------------------------------------------
# Idle eviction: mlx_lm.server has no unload path, so the supervisor must own it
# --------------------------------------------------------------------------


class TestIdleEviction:
    """`mlx_lm.server` loads at startup and holds weights until killed.

    There is no unload endpoint — the only routes are POST completions plus
    `GET /health` and `GET /v1/models` — so an idle timer has to live outside it.
    """

    def test_stays_up_while_a_request_is_in_flight(self):
        """A long completion must never be killed mid-stream."""
        from shardly.supervisor import Idle

        idle = Idle(seconds=0.01)
        idle.begin()
        time.sleep(0.05)
        assert idle.should_evict() is False
        idle.end()
        time.sleep(0.05)
        assert idle.should_evict() is True

    def test_evicts_only_after_the_full_idle_period(self):
        from shardly.supervisor import Idle

        idle = Idle(seconds=60)
        assert idle.should_evict() is False
        assert idle.should_evict(now=idle.last_activity + 59) is False
        assert idle.should_evict(now=idle.last_activity + 61) is True

    def test_activity_resets_the_timer(self):
        from shardly.supervisor import Idle

        idle = Idle(seconds=60)
        start = idle.last_activity
        idle.touch()
        assert idle.last_activity >= start
        assert idle.should_evict(now=idle.last_activity + 59) is False

    def test_a_second_request_during_a_long_one_does_not_claim_idle(self):
        """Counting in-flight work, not boolean flag, is what makes nesting safe."""
        from shardly.supervisor import Idle

        idle = Idle(seconds=0.01)
        idle.begin()
        idle.begin()
        idle.end()
        time.sleep(0.05)
        assert idle.should_evict() is False, "one request still running"
        idle.end()
        time.sleep(0.05)
        assert idle.should_evict() is True


def test_supervised_argv_only_moves_the_port_and_pins_the_host():
    """Every serving decision must stay in pair.rank0_command.

    The supervisor re-points the server at a private port; if it also rewrote KV
    bits or prefill steps, the two would drift and `mlx doctor` would report one
    thing while the model ran with another. `--host` is the one other rewrite,
    and it is a security invariant (see the next test), not a serving choice.
    """
    from shardly import pair
    from shardly.config import API_PORT, Cluster, model_dir
    from shardly.supervisor import _supervised_argv

    path = str(model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit"))
    original = pair.rank0_command(Cluster(), path)
    moved = _supervised_argv(Cluster(), path, 9999)

    assert moved != original
    other = [(i, orig, new) for i, (orig, new) in enumerate(zip(original, moved)) if orig != new]
    # The port moves to the private upstream, and --host is pinned loopback. With
    # API_HOST at its default these collide on 127.0.0.1 and only the port differs.
    assert [(orig, new) for _, orig, new in other] == [(str(API_PORT), "9999")], other
    assert moved[moved.index("--host") + 1] == "127.0.0.1"


@pytest.mark.parametrize("mode", ["single", "shard"])
def test_the_supervised_server_never_inherits_a_lan_bind(monkeypatch, mode):
    """MLX_API_HOST governs an UNSERVED launch; the supervisor must not inherit it.

    An operator who exported `MLX_API_HOST=0.0.0.0` for the old LAN setup and
    then installs autostart would otherwise publish the UNAUTHENTICATED model
    server (prompts and completions) on every interface at the upstream port.
    The supervisor forwards only to 127.0.0.1, so nothing it starts needs a
    wider bind. This is the assertion the port test could not make.

    The argv SOURCES are pinned to 0.0.0.0 here rather than by reloading `config`
    (which would leave the module repointed for every later test): `API_HOST` is
    a module-level constant in `pair` and `packed`, so both are patched where
    they are read.
    """
    from shardly import config, packed, pair, supervisor
    from shardly.config import Cluster, model_dir

    path = str(model_dir("Qwen3-Coder-30B-A3B-Instruct-3bit"))
    monkeypatch.setattr(pair, "API_HOST", "0.0.0.0")
    monkeypatch.setattr(packed, "API_HOST", "0.0.0.0")
    monkeypatch.setattr(config, "API_HOST", "0.0.0.0")

    original = pair.rank0_command(Cluster(), path, mode=mode)
    assert original[original.index("--host") + 1] == "0.0.0.0"

    argv = supervisor._supervised_argv(Cluster(), path, 8421, mode=mode)
    assert argv[argv.index("--host") + 1] == "127.0.0.1"


def test_the_supervised_packed_branch_is_pinned_and_port_rewritten(tmp_path, monkeypatch):
    """The packed early return skipped BOTH rewrites; both are now applied.

    `packed.serve_argv` takes the port directly but reads its host from
    `API_HOST`, which the old early return never even reached past.
    """
    import json

    from shardly import packed, supervisor
    from shardly.config import Cluster

    model = tmp_path / "packed"
    model.mkdir()
    (model / "manifest.json").write_text(json.dumps({"format": "inkling2-packed-v1"}))
    monkeypatch.setattr(packed, "API_HOST", "0.0.0.0")
    argv = supervisor._supervised_argv(Cluster(), str(model), 9999, mode="single")
    assert argv[argv.index("--port") + 1] == "9999"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"


# --------------------------------------------------------------------------
# `mlx ps` status ladder: tri-state wedged must outrank the rank count
# --------------------------------------------------------------------------


class TestPsStatus:
    """The ladder is pure, but its ordering encodes a real failure.

    `is_wedged` returns True (weights held, will not generate), None (a
    request is in flight, so silence is expected) or False (nobody asked).
    Reporting "2 ranks up" over None would call a busy cluster healthy;
    reporting a fault over a busy one would have you restart a working server.
    """

    def test_an_in_flight_request_reads_as_busy_not_as_a_fault(self):
        pytest.importorskip("shardly.cli")
        from shardly import cli

        assert cli._ps_status(True, True, None) == "busy (a request is in flight)"

    def test_a_wedged_server_says_how_to_restart_it(self):
        pytest.importorskip("shardly.cli")
        from shardly import cli

        assert "restart with: shardly serve" in cli._ps_status(True, True, True)

    def test_both_ranks_up_when_nothing_was_checked(self):
        pytest.importorskip("shardly.cli")
        from shardly import cli

        assert cli._ps_status(True, True, False) == "2 ranks up"

    def test_one_rank_and_rank_one_only_are_distinguished(self):
        pytest.importorskip("shardly.cli")
        from shardly import cli

        assert cli._ps_status(True, False, False) == "1 Mac up"
        assert cli._ps_status(False, True, False) == "rank 1 only"


# --------------------------------------------------------------------------
# Naming the resident model from the server's own /v1/models
# --------------------------------------------------------------------------


class TestServedModelName:
    """The server lists the resolved --model path, not the registered alias.

    Three models are symlinks into an external store, so the path it reports is
    the symlink's target. Matching that back through the registry is what made
    `mlx ps` show a real name and size instead of `mlx-community--Foo-4bit` at 0 B.
    """

    @staticmethod
    def _reply(monkeypatch, payload):
        """Stub urlopen so the test never touches a live server."""
        import io
        import json as _json

        from shardly import cli

        body = _json.dumps(payload).encode()

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *a, **k: _Resp(body))

    def test_a_path_style_id_is_mapped_back_through_the_registry(self, monkeypatch):
        from shardly import cli

        self._reply(monkeypatch, {"data": [{"id": "/models/external/Foo-4bit"}]})
        monkeypatch.setattr(cli, "_registered_name_for", lambda path: f"registered:{path.name}")
        assert cli._served_model_name() == "registered:Foo-4bit"

    def test_a_home_relative_id_is_also_a_path(self, monkeypatch):
        """`~` never appears in a real model id, but the server may emit one."""
        from shardly import cli

        self._reply(monkeypatch, {"data": [{"id": "~/models/Foo-4bit"}]})
        monkeypatch.setattr(cli, "_registered_name_for", lambda path: f"registered:{path.name}")
        assert cli._served_model_name() == "registered:Foo-4bit"

    def test_a_plain_id_is_returned_as_is(self, monkeypatch):
        """Non-path ids are already names; the registry lookup must not run."""
        from shardly import cli

        self._reply(monkeypatch, {"data": [{"id": "default_model"}]})

        def boom(path):
            raise AssertionError("a plain id must not be resolved as a path")

        monkeypatch.setattr(cli, "_registered_name_for", boom)
        assert cli._served_model_name() == "default_model"

    def test_an_unreachable_server_says_unknown_rather_than_raising(self, monkeypatch):
        """`mlx ps` must still print when the pair is down."""
        import urllib.error

        from shardly import cli

        def refuse(*a, **k):
            raise urllib.error.URLError("connection refused")

        monkeypatch.setattr(cli.urllib.request, "urlopen", refuse)
        assert cli._served_model_name() == "unknown"

    def test_an_empty_list_says_unknown(self, monkeypatch):
        from shardly import cli

        self._reply(monkeypatch, {"data": []})
        assert cli._served_model_name() == "unknown"


class TestOneConfigReader:
    """`model_type` was parsed in four places with slightly different fallbacks.

    Each copy did `config.get("model_type") or config.get("text_config", {}).get(...)`,
    so a config nesting the type under `text_config` only (every multimodal
    wrapper: Qwen3.5, Gemma-4, Inkling) was handled four different ways. One
    reader keeps them in step, and is the place the mlx-lm remap belongs.
    """

    def test_reads_the_top_level_type(self, tmp_path):
        from shardly.config import model_type_of

        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        assert model_type_of(str(tmp_path)) == "qwen3"

    def test_falls_back_to_text_config(self, tmp_path):
        """A multimodal wrapper nests the language model's type one level down."""
        from shardly.config import model_type_of

        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling2_loop",
                    "text_config": {"model_type": "inkling2_loop_text"},
                }
            )
        )
        assert model_type_of(str(tmp_path)) == "inkling2_loop"

    def test_reads_text_config_when_there_is_no_top_level_type(self, tmp_path):
        from shardly.config import model_type_of

        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "text_config": {"model_type": "qwen3_5_moe_text"},
                }
            )
        )
        assert model_type_of(str(tmp_path)) == "qwen3_5_moe_text"

    def test_an_unreadable_config_yields_empty_not_an_exception(self, tmp_path):
        from shardly.config import model_type_of

        assert model_type_of(str(tmp_path)) == ""
        (tmp_path / "config.json").write_text("{not json")
        assert model_type_of(str(tmp_path)) == ""

    def test_a_config_with_no_type_yields_empty(self, tmp_path):
        from shardly.config import model_type_of

        (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 8}))
        assert model_type_of(str(tmp_path)) == ""

    def test_the_module_resolves_through_the_mlx_lm_remap(self):
        """mlx-lm serves `mistral` through models/llama. Resolving the module by
        the raw type reports "no module for 'mistral'" and refuses a model that
        loads fine — measured on Mistral-7B-v0.3-OBLITERATED."""
        from shardly.config import capabilities

        facts = capabilities("mistral")
        assert facts.get("found") is True, "mistral must resolve to a module"
        assert facts.get("shard_owner", "").endswith(".llama"), facts

    def test_an_unknown_architecture_is_reported_not_found(self):
        """The serving interpreter is the only source of facts now.

        The in-process module resolver was deleted with this change: it only
        worked when the CLI happened to run on an MLX interpreter, which a
        `uv tool` install never does, and keeping it alongside the subprocess
        probe was two detection paths that could disagree.
        """
        from shardly.config import capabilities

        facts = capabilities("not_a_real_architecture")
        assert facts.get("found") is False
        assert facts.get("module") == "not_a_real_architecture"

    def test_every_caller_agrees_on_a_nested_config(self, tmp_path):
        """The four old copies must now give one answer, not four."""
        import json as _json

        from shardly import models, pair
        from shardly.config import model_type_of

        (tmp_path / "config.json").write_text(
            _json.dumps(
                {
                    "text_config": {"model_type": "qwen3_5"},
                }
            )
        )
        seen = model_type_of(str(tmp_path))
        assert seen == "qwen3_5"
        # and the two capability probes agree that this is a real architecture
        ok, _ = models.supports_sharding(str(tmp_path))
        assert ok is True
        assert pair.supports_pipelining(str(tmp_path)) is True


class TestOmpAdvertisesTheServableWindow:
    """omp must be told what the machine can serve, not what the model trained on.

    Measured: this Mac reports 17.76 GiB of Metal working set. A 7.49 GiB model
    leaves ~9 GiB for KV, which at 41 KiB/token is ~48k tokens. The config
    advertises 262,144 because that is the *training* window. Advertising the
    trained figure makes omp plan 200k-token turns the server cannot hold — the
    same overclaim that made `mlx ps` report 1,048,576 for a 32k packed server.
    """

    def _entry(self, tmp_path, **cfg):
        import json

        from shardly.registry import ModelEntry

        (tmp_path / "config.json").write_text(json.dumps(cfg))
        return ModelEntry(name=tmp_path.name, path=str(tmp_path))

    def test_a_window_larger_than_the_machine_supports_is_capped(self, tmp_path, monkeypatch):
        from shardly import models, omp, pair

        # Idle machine: this is the arithmetic ceiling, deliberately unpinned from
        # whatever swap the test machine happens to be in. The pressure case has
        # its own test in test_core.
        monkeypatch.setattr(models, "_swap_pressure", lambda: 0.0)
        monkeypatch.setattr(pair, "local_working_set", lambda: int(17.76 * 2**30))
        entry = self._entry(tmp_path, model_type="qwen3", max_position_embeddings=262144)
        # 7.49 GiB of weights on disk, so the KV budget is real but small.
        monkeypatch.setattr(pair, "weights_bytes", lambda p: int(7.49 * 2**30))
        advertised = omp.omp_context_window(entry)
        assert advertised < 262144
        assert advertised >= 32768, "must not be so timid as to be useless"

    def test_a_window_the_machine_can_hold_is_not_inflated(self, tmp_path, monkeypatch):
        """Qwen3-14B advertises 40,960 and an idle Mac can serve all of it."""
        from shardly import models, omp, pair

        monkeypatch.setattr(models, "_swap_pressure", lambda: 0.0)
        monkeypatch.setattr(pair, "local_working_set", lambda: int(17.76 * 2**30))
        monkeypatch.setattr(pair, "weights_bytes", lambda p: int(7.74 * 2**30))
        entry = self._entry(tmp_path, model_type="qwen3", max_position_embeddings=40960)
        assert omp.omp_context_window(entry) == 40960

    def test_an_unknown_window_falls_back_to_a_conservative_default(self, tmp_path, monkeypatch):
        from shardly import omp, pair

        monkeypatch.setattr(pair, "local_working_set", lambda: 0)
        monkeypatch.setattr(pair, "weights_bytes", lambda p: 0)
        entry = self._entry(tmp_path, model_type="qwen3")
        assert omp.omp_context_window(entry) == 32768

    def test_an_unknown_window_is_still_capped_by_the_pair_wall(self, tmp_path, monkeypatch):
        """An unreadable config does not make the PAIR's limit unknown (C20).

        The flat 32768 this falls back to sat 768 tokens past the proven step-256
        ceiling of 32,000 for a sharded model: not catastrophic, because the
        failure is loud, but a window the pair cannot hold.
        """
        from shardly import models, omp, pair

        monkeypatch.setattr(pair, "local_working_set", lambda: 0)
        monkeypatch.setattr(pair, "weights_bytes", lambda p: 0)
        monkeypatch.setattr(models, "prefill_ceiling", lambda mode: 24000)
        entry = self._entry(tmp_path, model_type="qwen3")
        assert omp.omp_context_window(entry, mode="shard") == 24000

    def test_single_mode_keeps_the_conservative_default(self, tmp_path, monkeypatch):
        """`prefill_ceiling` answers 0 for single mode — no pair term applies."""
        from shardly import models, omp, pair

        monkeypatch.setattr(pair, "local_working_set", lambda: 0)
        monkeypatch.setattr(pair, "weights_bytes", lambda p: 0)
        monkeypatch.setattr(models, "prefill_ceiling", lambda mode: 0)
        entry = self._entry(tmp_path, model_type="qwen3")
        assert omp.omp_context_window(entry, mode="single") == 32768

    def test_an_entry_with_a_custom_path_uses_that_path(self, tmp_path):
        """`mlx pull --name` and hand-placed models record `entry.path`, which
        need not be the registry-derived directory. Reading the config from the
        wrong place silently reports the default window."""
        import json

        from shardly import omp
        from shardly.registry import ModelEntry

        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "max_position_embeddings": 40960})
        )
        entry = ModelEntry(name="not-the-dir-name", path=str(tmp_path))
        # weights_bytes is called with the entry's path, so it must see real data
        assert omp.omp_context_window(entry) == 40960

    def test_ps_and_omp_report_the_same_window(self, tmp_path, monkeypatch):
        """`mlx ps` showed 262144 while omp was told 48000 — two answers to one
        question. Both must come from the servable figure."""
        import json

        from shardly import cli, omp, pair
        from shardly.registry import ModelEntry

        monkeypatch.setattr(pair, "local_working_set", lambda: int(17.76 * 2**30))
        monkeypatch.setattr(pair, "weights_bytes", lambda p: int(7.49 * 2**30))
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "max_position_embeddings": 262144})
        )
        entry = ModelEntry(name="m", path=str(tmp_path))
        assert cli.servable_context(entry) == omp.omp_context_window(entry)
        assert cli.servable_context(entry) < 262144

    def test_ps_uses_the_servable_window_for_the_running_model(self, monkeypatch, capsys):
        """The displayed figure must match what omp was told, not the config."""
        from shardly import cli, pair
        from shardly.registry import ModelEntry

        entry = ModelEntry(
            name="Qwen3-4B-OBL-262k",
            path="/Users/you/mlx-cluster/models/Qwen3-4B-OBL-262k",  # allow-private-domain: placeholder
        )
        monkeypatch.setattr(pair, "status", lambda *a, **k: (True, False))
        monkeypatch.setattr(cli, "_served_model_name", lambda: entry.name)
        monkeypatch.setattr(cli, "load_registry", lambda: {entry.name: entry})
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 48000)

        class Args:
            check = False

        cli.cmd_ps(Args())
        assert "48000" in capsys.readouterr().out

    def test_show_reports_the_servable_window_too(self, monkeypatch, capsys):
        """`show` is where a user checks a model's limits before using it."""
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name="m", path="/tmp/m")
        monkeypatch.setattr(cli, "with_disk", lambda: {"m": entry})
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 48000)
        monkeypatch.setattr(cli, "context_window", lambda t: 262144)

        cli.cmd_show("m")
        out = capsys.readouterr().out
        assert "48000" in out and "262144" not in out
