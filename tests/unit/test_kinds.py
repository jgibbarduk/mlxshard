"""Kinds, per-kind gates, and the three one-shot runtimes.

Each test pins a measured failure from the review rather than a shape:

* `to_json`/`from_json` enumerate fields explicitly, so a `kind` that is only a
  dataclass field is dropped on reload and a pulled image model reverts to `llm`,
  where it routes to `pair.start` and crashes.
* `record_gates` folding one global gate tuple made an image entry unverifiable
  forever, so `use` refused it.
* Two resolutions in one process peak at 18.69 GiB, so the gate must spawn twice.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shardly import cli, image, kinds, media, models as models_ops, pair, tts, video
from shardly.config import GATES
from shardly.formatting import (
    column_start,
    kind_label,
    kind_table,
    list_table,
    list_widths,
)
from shardly import registry
from shardly.registry import (
    ModelEntry,
    load_registry,
    record_gates,
    save_registry,
)


# --------------------------------------------------------------------------
# G2a — `kind` persists
# --------------------------------------------------------------------------


class TestKindRoundTrips:
    def test_an_image_entry_survives_a_save_and_load(self, tmp_path):
        """A dataclass field alone is silently dropped: both `to_json` and
        `from_json` enumerate fields, so `kind` has to be in each."""
        path = tmp_path / "registry.json"
        save_registry({"img": ModelEntry(name="img", kind="image")}, path)
        assert load_registry(path)["img"].kind == "image"

    @pytest.mark.parametrize("kind", ["llm", "image", "tts", "video"])
    def test_every_kind_round_trips(self, kind):
        blob = ModelEntry(name="m", kind=kind).to_json()
        assert ModelEntry.from_json("m", blob).kind == kind

    def test_a_missing_kind_loads_as_an_llm(self):
        """This IS the migration: every entry written before the field existed was
        an LLM, and there was nothing else it could have been."""
        assert ModelEntry.from_json("m", {"gates": {}}).kind == "llm"

    def test_an_unknown_kind_loads_as_an_llm_rather_than_crashing(self):
        assert ModelEntry.from_json("m", {"kind": "embedding"}).kind == "llm"

    def test_a_pre_kind_entry_is_re_derived_from_its_weights(self, tmp_path):
        """An image pack pulled before `kind` existed has no kind in the registry
        but does have `model_index.json` on disk; reading the artifact is what
        keeps `use` from routing it to `pair.start`."""
        pack = tmp_path / "pack"
        _write_image_pack(pack)
        blob = {"path": str(pack), "gates": {}}
        assert ModelEntry.from_json("pack", blob).kind == "image"


# --------------------------------------------------------------------------
# G2b — gates are per kind
# --------------------------------------------------------------------------


class TestGatesByKind:
    def test_the_llm_tuple_is_the_one_that_already_existed(self):
        assert GATES == ("load", "generate", "tools", "context", "memory")
        assert kinds.gates_for("llm") == GATES

    def test_the_image_gates_are_its_resolutions(self):
        """The gate names *are* the sizes, so `show` records which ones were
        proven and `list` prints them with no second field."""
        assert kinds.gates_for("image") == ("512", "1024")
        assert kinds.gates_for("image") == tuple(str(s) for s in image.SIZES)

    @pytest.mark.parametrize(
        "kind,expected",
        [
            ("tts", ("load", "speech")),
            ("video", ("load", "clip")),
            ("nonsense", GATES),
        ],
    )
    def test_other_kinds_have_their_own_gates(self, kind, expected):
        assert kinds.gates_for(kind) == expected

    def test_an_image_entry_verifies_when_both_resolutions_pass(self):
        entry = record_gates(ModelEntry("img", kind="image"), {"512": True, "1024": True})
        assert entry.verified
        assert entry.verified_at > 0

    def test_an_image_entry_with_one_resolution_is_not_verified(self):
        entry = record_gates(ModelEntry("img", kind="image"), {"512": True})
        assert not entry.verified
        assert entry.failed_gates() == ["1024"]

    def test_an_llm_gate_is_not_folded_into_an_image_entry(self):
        """Folding the wrong kind's gates is what made an image model read as
        unverified: `load` was recorded and `512`/`1024` never were."""
        entry = record_gates(
            ModelEntry("img", kind="image"), {"load": True, "512": True, "1024": True}
        )
        assert "load" not in entry.gates
        assert entry.verified

    def test_a_tts_entry_verifies_on_load_and_speech(self):
        entry = record_gates(ModelEntry("v", kind="tts"), {"load": True, "speech": True})
        assert entry.verified


# --------------------------------------------------------------------------
# G2d — a separate table per kind
# --------------------------------------------------------------------------


class TestKindTables:
    def _sizes(self):
        return {"llm-a": 1000, "img": 2000, "vox": 3000}

    def _models(self):
        return {
            "llm-a": ModelEntry("llm-a"),
            "img": ModelEntry("img", kind="image"),
            "vox": ModelEntry("vox", kind="tts"),
        }

    def test_llms_are_excluded_from_the_kind_tables(self):
        rows = kinds.table_rows(self._models(), self._sizes())
        assert "llm" not in rows
        assert set(rows) == {"image", "tts"}

    def test_a_kind_table_names_its_runtime(self):
        rows = kinds.table_rows(self._models(), self._sizes())
        assert rows["image"][0][2] == "mflux"
        assert rows["tts"][0][2] == "libra"

    def test_resolutions_come_from_the_gate_names(self):
        assert kinds.resolutions(ModelEntry("img", kind="image")) == "512, 1024"

    def test_a_kind_with_no_resolution_gates_shows_a_dash(self):
        assert kinds.resolutions(ModelEntry("vox", kind="tts")) == "-"
        assert kinds.resolutions(ModelEntry("mov", kind="video")) == "-"

    def test_a_kind_with_no_models_is_absent_so_list_omits_it(self):
        rows = kinds.table_rows({"llm-a": ModelEntry("llm-a")}, {"llm-a": 1000})
        assert rows == {}

    def test_the_header_is_the_locked_one(self):
        out = kind_table([("img", "9.3 GB", "mflux", "512, 1024", "yes", "1 hour ago")])
        assert out.splitlines()[0].split() == [
            "NAME",
            "SIZE",
            "RUNTIME",
            "RESOLUTIONS",
            "VERIFIED",
            "MODIFIED",
        ]

    def test_column_start_agrees_with_the_rendered_table(self):
        """`column_start` must describe where the renderer actually puts a column.

        This is the invariant that matters, and the one a self-consistent test
        misses: if `table` joined with a different gap than `column_start`
        assumed, both callers would still agree with each other while every
        aligned column landed a character or two off. So compare the arithmetic
        against `table`'s real output rather than against itself.
        """
        rows = [
            ("name", "9.3 GB", "qwen3_5_text", "dense", "64", "pipeline", "48000", "yes", "3h ago")
        ]
        widths = list_widths(rows)
        rendered = list_table(rows).splitlines()[0]
        for index, header in enumerate(
            ("NAME", "SIZE", "ARCH", "KIND", "LAYERS", "PLAN", "CONTEXT", "VERIFIED", "MODIFIED")
        ):
            assert rendered.index(header) == column_start(widths, index), header

    def test_a_kind_table_puts_verified_where_the_llm_table_does(self):
        """`list` prints four tables; VERIFIED must sit at one x across all of them.

        Measured before the fix: the LLM table's VERIFIED sat at x=84 and every
        kind table put it at x=57, so the verdicts and timestamps of the same
        report never lined up.
        """
        llm_rows = [
            (
                "long-model-name-here",
                "16.9 GB",
                "qwen3_5_text",
                "dense",
                "64",
                "pipeline",
                "48000",
                "yes",
                "3 hours ago",
            ),
        ]
        want = list_table(llm_rows).splitlines()[0].index("VERIFIED")

        kind_out = kind_table(
            [("img", "9.3 GB", "mflux", "512, 1024", "yes", "1 hour ago")],
            align_left=column_start(list_widths(llm_rows), 7),
        )
        assert kind_out.splitlines()[0].index("VERIFIED") == want
        assert kind_out.splitlines()[1].index("yes") == want

    @pytest.mark.parametrize(
        "kind,label", [("image", "Image"), ("tts", "Speech"), ("video", "Video")]
    )
    def test_each_kind_has_a_readable_heading(self, kind, label):
        assert kind_label(kind) == label


def test_list_prints_a_text_table_and_an_image_table(monkeypatch, capsys):
    """The locked decision: separate tables, image below the text one."""
    entries = {
        "Qwen3-8B": ModelEntry("Qwen3-8B", gates={g: "pass" for g in GATES}, verified_at=1.0),
        "qwen-image": ModelEntry(
            "qwen-image", kind="image", gates={"512": "pass", "1024": "pass"}, verified_at=1.0
        ),
    }
    monkeypatch.setattr(cli, "load_registry", lambda: dict(entries))
    monkeypatch.setattr(registry, "discover", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(cli, "save_registry", lambda *a, **k: None)
    monkeypatch.setattr("shardly.config.model_dir", lambda name: Path("/nonexistent") / name)
    monkeypatch.setattr(cli, "with_disk", lambda: dict(entries))
    monkeypatch.setattr(models_ops, "model_facts", lambda path: None)

    assert cli.cmd_list() == 0
    out = capsys.readouterr().out
    assert "ARCH" in out and "LAYERS" in out, "the text table keeps its columns"
    assert "Image" in out
    image_table = out.split("Image", 1)[1]
    assert "RUNTIME" in image_table and "RESOLUTIONS" in image_table
    assert "mflux" in image_table
    assert "512, 1024" in image_table


def test_list_renders_one_bad_entry_as_unknown_instead_of_aborting(tmp_path, monkeypatch, capsys):
    """A legacy `'.'` registry entry must not take the whole table down.

    `pull --name .` could register a `'.'` entry. The name guard now refuses it,
    so its size and plan cannot be derived; the row renders unknown and every
    other model still prints.
    """
    entries = {
        "Qwen3-8B": ModelEntry("Qwen3-8B"),
        ".": ModelEntry(".", kind="image", path=str(tmp_path)),
    }
    monkeypatch.setattr(cli, "with_disk", lambda: dict(entries))
    # Patch the root, not the function: `_entry_dir` must consult the real guard,
    # and `(".").resolve()` has to be the models root for it to fire.
    monkeypatch.setattr("shardly.config.MODELS", tmp_path / "models")
    monkeypatch.setattr(models_ops, "model_facts", lambda path: None)
    monkeypatch.setattr(cli.pair, "serve_plans", lambda *a, **k: {})

    assert cli.cmd_list() == 0
    out = capsys.readouterr().out
    assert "Qwen3-8B" in out
    assert "." in out and "unknown" in out


def test_list_omits_the_image_table_when_there_is_no_image_model(monkeypatch, capsys):
    entries = {"Qwen3-8B": ModelEntry("Qwen3-8B")}
    monkeypatch.setattr(cli, "with_disk", lambda: dict(entries))
    monkeypatch.setattr("shardly.config.model_dir", lambda name: Path("/nonexistent") / name)
    monkeypatch.setattr(models_ops, "model_facts", lambda path: None)

    cli.cmd_list()
    assert "Image" not in capsys.readouterr().out


# --------------------------------------------------------------------------
# G2c — the image test spawns once per resolution
# --------------------------------------------------------------------------


class TestImageGate:
    def test_each_resolution_is_its_own_process(self, monkeypatch, tmp_path):
        """Two sizes in ONE process peak at 18.69 GiB instead of 5.52, because
        the transformer stays resident between generations."""
        calls = []

        def fake_generate(python, model_path, *, prompt, out, width, height, steps, seed):
            calls.append((width, height))
            _write_png(Path(out))
            return {"path": str(out), "width": width, "height": height}

        monkeypatch.setattr(image, "generate", fake_generate)
        results = image.test_gates(tmp_path / "pack", "/py", directory=tmp_path)

        assert calls == [(512, 512), (1024, 1024)]
        assert results == {"512": True, "1024": True}

    def test_a_failed_resolution_is_recorded_not_raised(self, monkeypatch, tmp_path):
        def fake_generate(python, model_path, *, prompt, out, width, height, steps, seed):
            if width == 1024:
                raise image.GenerationFailed(1, "RuntimeError: boom")
            _write_png(Path(out))
            return {}

        monkeypatch.setattr(image, "generate", fake_generate)
        results = image.test_gates(tmp_path / "p", "/py", directory=tmp_path)
        assert results == {"512": True, "1024": False}

    def test_a_child_that_writes_no_png_fails_its_gate(self, monkeypatch, tmp_path):
        """The parent checks the signature because PIL exists only in the child."""
        monkeypatch.setattr(image, "generate", lambda *a, **k: {"path": "x", "width": 512})
        results = image.test_gates(tmp_path / "p", "/py", directory=tmp_path)
        assert results == {"512": False, "1024": False}


class TestTTSSGate:
    def test_load_and_speech_come_from_one_child(self, monkeypatch, tmp_path):
        calls = []

        def fake_synth(python, model_path, *, text, voice, out, seed):
            calls.append(voice)
            _write_wav(Path(out))
            return {}

        monkeypatch.setattr(tts, "synthesize", fake_synth)
        results = tts.test_gates(tmp_path / "v", "/py", directory=tmp_path)
        assert len(calls) == 1, "one load, not two"
        assert results == {"load": True, "speech": True}

    def test_a_failed_synthesis_fails_both_gates(self, monkeypatch, tmp_path):
        def boom(*a, **k):
            raise tts.SynthesisFailed(1, "ImportError: no mlx")

        monkeypatch.setattr(tts, "synthesize", boom)
        results = tts.test_gates(tmp_path / "v", "/py", directory=tmp_path)
        assert results == {"load": False, "speech": False}


class TestVideoGate:
    def test_one_clip_proves_load_and_render(self, monkeypatch, tmp_path):
        monkeypatch.setattr(video, "clip", lambda *a, **k: _write_mp4(Path(k["out"])) or {})
        results = video.test_gates(tmp_path / "m", "/py", directory=tmp_path)
        assert results == {"load": True, "clip": True}


# --------------------------------------------------------------------------
# `test` / `use` route by kind
# --------------------------------------------------------------------------


def test_test_on_an_image_model_records_both_resolutions(monkeypatch, capsys):
    entry = ModelEntry("img", kind="image")
    saved: dict = {}
    monkeypatch.setattr(cli, "with_disk", lambda: {"img": entry})
    monkeypatch.setattr(cli, "save_registry", lambda models, **kwargs: saved.update(models))
    monkeypatch.setattr(models_ops, "test_model", lambda *a, **k: {"512": True, "1024": True})

    assert cli.cmd_test("img") == 0
    assert saved["img"].gates == {"512": "pass", "1024": "pass"}
    assert saved["img"].verified
    assert "verified" in capsys.readouterr().out


def test_test_refuses_a_serving_mode_for_a_one_shot_kind(monkeypatch):
    """`--mode` describes the two-rank ring an image model has no part in."""
    monkeypatch.setattr(cli, "with_disk", lambda: {"img": ModelEntry("img", kind="image")})
    assert cli.cmd_test("img", mode="shard") == cli.EXIT_USAGE


def test_use_on_an_image_model_never_starts_the_llm_pair(monkeypatch, capsys):
    """`pair.start` has no path that loads mflux; falling through would launch
    `mlx_lm.server` over a diffusion checkpoint."""
    entry = ModelEntry("img", kind="image", gates={"512": "pass", "1024": "pass"}, verified_at=1.0)
    stopped, default = [], {}

    monkeypatch.setattr(cli, "with_disk", lambda: {"img": entry})
    # A live rank 0 that is not *serving* (health 404/503) is the case that made a
    # health probe miss a resident model holding 12 GiB.
    monkeypatch.setattr(pair, "live_ranks", lambda *a, **k: (True, False))
    monkeypatch.setattr(
        cli.pair, "stop", lambda *a, **k: stopped.append(True) or cli.pair.KillResult(True)
    )
    monkeypatch.setattr(
        kinds, "set_default", lambda kind, name, **kw: default.update({kind: name}) or True
    )
    monkeypatch.setattr(cli.pair, "start", lambda *a, **k: pytest.fail("no rank may be launched"))

    assert cli.cmd_use("img") == 0
    assert stopped, "the resident LLM must be stopped: the two do not co-fit"
    assert default == {"image": "img"}
    out = capsys.readouterr().out
    assert 'shardly image "<prompt>"' in out


def test_refuse_while_serving_sees_a_live_but_unhealthy_server(monkeypatch):
    """`/v1/health` answers 404 on a live server and 503 on a sharded pair with a
    dead peer. A one-shot run that trusted either would OOM against 12 GiB of
    resident weights."""
    monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: False)
    monkeypatch.setattr(pair, "live_ranks", lambda *a, **k: (True, False))
    assert media._refuse_while_serving("image") is True

    monkeypatch.setattr(pair, "live_ranks", lambda *a, **k: (False, False))
    assert media._refuse_while_serving("image") is False


def test_use_on_an_llm_model_still_starts_the_pair(monkeypatch):
    """The kind branch must not swallow the path that already works."""
    entry = ModelEntry("Qwen3-8B", gates={g: "pass" for g in GATES}, verified_at=1.0)
    started: list = []

    class Ok:
        ok = True
        detail = ""

    monkeypatch.setattr(cli, "with_disk", lambda: {"Qwen3-8B": entry})
    monkeypatch.setattr(cli, "_repo_kind", lambda *a, **k: "")
    monkeypatch.setattr(cli.pair, "start", lambda *a, **k: started.append(k) or Ok())
    monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: True)
    monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
    # `cmd_use` records the default so the supervisor reloads THIS model. Unstubbed,
    # that write lands in the developer's real `~/shardly-cluster/defaults.json` --
    # measured: reaching this line rewrote it to Qwen3-8B and the supervisor then
    # could not reload the GLM that had been serving.
    monkeypatch.setattr(cli.kinds, "set_default", lambda kind, name, **kw: True)
    # This test is about the launch path, not supervisor handoff. Without the
    # patch it read the real machine: a supervisor running on the developer's Mac
    # (correctly detected since `SUPERVISOR_PATTERN` was fixed) took the handoff
    # branch, and `pair.start` was never called.
    monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)

    assert cli.cmd_use("Qwen3-8B") == 0
    assert started, "an LLM `use` is still a launch"


def test_show_reports_the_gates_its_kind_has(monkeypatch, capsys):
    entry = ModelEntry("img", kind="image", gates={"512": "pass"})
    monkeypatch.setattr(cli, "with_disk", lambda: {"img": entry})
    monkeypatch.setattr("shardly.config.model_dir", lambda name: Path("/nonexistent") / name)

    cli.cmd_show("img")
    out = capsys.readouterr().out
    assert "  512 " in out and "  1024 " in out
    assert "context" not in out, "a diffusion checkpoint has no served window"
    assert "mflux" in out


# --------------------------------------------------------------------------
# G2e — pull fetches the whole pack and skips the peer
# --------------------------------------------------------------------------


def test_the_allowlist_matches_a_nested_mflux_pack():
    """Measured: `model*.safetensors` matched 0.01 GB of this pack's 9.28."""
    from fnmatch import fnmatchcase

    from shardly.config import SHARDLY_ALLOW_PATTERNS

    for path in (
        "transformer/0.safetensors",
        "transformer/1.safetensors",
        "text_encoder/0.safetensors",
        "vae/0.safetensors",
    ):
        assert any(fnmatchcase(path, p) for p in SHARDLY_ALLOW_PATTERNS), path


def test_a_voice_pack_keeps_its_frontend_lexicon():
    """The pack loads and then fails on the first sentence without it."""
    from fnmatch import fnmatchcase

    from shardly.config import SHARDLY_ALLOW_PATTERNS

    assert any(fnmatchcase("frontend/en_lexicon.tsv", p) for p in SHARDLY_ALLOW_PATTERNS)


class TestRepoKind:
    PACK = [
        "model_index.json",
        "transformer/0.safetensors",
        "text_encoder/0.safetensors",
        "vae/0.safetensors",
    ]

    def test_an_mflux_pack_is_recognised_from_its_tree(self):
        assert cli._repo_kind("x/y", "sha", self.PACK) == "image"

    def test_a_video_pack_is_recognised_from_its_tree(self):
        assert cli._repo_kind("x/y", "sha", ["split_model.json"]) == "video"

    def test_plain_mlx_lm_weights_stay_empty(self, monkeypatch):
        """No manifest, no pack layout: an ordinary mlx-lm repo must not be
        mistaken for a one-shot runtime."""
        import huggingface_hub

        def no_file(*a, **k):
            raise OSError("no such file")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_file)
        assert cli._repo_kind("x/y", "sha", ["config.json", "model.safetensors"]) == ""


def test_pull_skips_the_peer_for_a_one_shot_pack(tmp_path, monkeypatch, capsys):
    """An image pack has no `mx.distributed`; the peer would hold 9 GB it can
    never load."""
    plan = models_ops.PullPlan(
        repo="mflux-community/qwen",
        name="qwen",
        revision="abc",
        total_bytes=1000,
        free_bytes=100 * 1000**3,
    )
    monkeypatch.setattr(models_ops, "plan_pull", lambda *a, **k: plan)
    monkeypatch.setattr(models_ops, "download", lambda *a, **k: "abc123")
    # `pull` now runs the offline completeness check after the download; this test
    # is about the peer decision, not about bytes that were never fetched.
    monkeypatch.setattr(models_ops, "verify_complete", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_repo_kind", lambda *a, **k: "image")
    monkeypatch.setattr(cli, "_pull_peer", lambda *a, **k: pytest.fail("no peer copy"))
    monkeypatch.setattr(cli, "load_registry", lambda: {})
    monkeypatch.setattr(cli, "save_registry", lambda models, **kwargs: None)
    monkeypatch.setattr("shardly.config.model_dir", lambda name: tmp_path / name)

    assert cli.cmd_pull("mflux-community/qwen") == 0
    assert "skipping peer" in capsys.readouterr().err


# --------------------------------------------------------------------------
# G3 — the tts and video runtimes
# --------------------------------------------------------------------------


def _write_image_pack(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "model_index.json").write_text(json.dumps({"_class_name": "QwenImage21Pipeline"}))
    for part in ("transformer", "text_encoder", "vae"):
        (path / part).mkdir(exist_ok=True)
        (path / part / "0.safetensors").write_bytes(b"x" * 10)
    return path


def _write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + b"\0" * 4 + b"WAVE" + b"\0" * 64)


def _write_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0\0\0\x20ftypisom" + b"\0" * 64)


def _write_tts_pack(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "libra-tts"}))
    (path / "model.safetensors").write_bytes(b"x" * 10)
    (path / "codec.safetensors").write_bytes(b"x" * 10)
    return path


def _write_video_pack(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "split_model.json").write_text(json.dumps({"components": []}))
    return path


class TestTTSRuntime:
    def test_the_pack_is_recognised_by_its_model_type(self, tmp_path):
        assert tts.is_tts(_write_tts_pack(tmp_path / "v")) is True

    def test_an_mlx_lm_checkpoint_is_not_a_voice_pack(self, tmp_path):
        """Every mlx-lm checkpoint has a `config.json` too, so the filename
        alone cannot be the signal."""
        model = tmp_path / "llm"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3"}')
        assert tts.is_tts(model) is False

    def test_a_missing_directory_is_not_a_voice_pack(self, tmp_path):
        assert tts.is_tts(tmp_path / "nope") is False

    def test_the_payload_carries_the_text_and_the_voice(self):
        argv = tts.synthesize_argv(
            "/py", "/v", text='He said "hi" — twice', voice="nina", out="/a.wav", seed=3
        )
        assert argv[:2] == ["/py", "-c"]
        payload = json.loads(argv[3])
        assert payload == {
            "model_path": "/v",
            "text": 'He said "hi" — twice',
            "voice": "nina",
            "out": "/a.wav",
            "seed": 3,
        }

    def test_the_text_never_appears_in_the_child_source(self):
        """An apostrophe in an f-string raises SyntaxError before the pack loads."""
        argv = tts.synthesize_argv("/py", "/v", text="it's", voice="nina", out="/a.wav", seed=0)
        assert "it's" not in argv[2]

    def test_the_output_is_a_wav_named_for_the_text(self, tmp_path):
        out = tts.default_output("A Red Cup!", directory=tmp_path)
        assert out == tmp_path / "a-red-cup.wav"

    def test_the_child_compiles(self):
        compile(tts._CHILD, "<tts child>", "exec")

    def test_the_child_reads_the_file_back(self):
        """soundfile wrote it; a header-only file must not read as success."""
        assert "sf.info" in tts._CHILD


class TestVideoRuntime:
    def test_a_split_pack_is_recognised(self, tmp_path):
        assert video.is_video(_write_video_pack(tmp_path / "m")) is True

    def test_the_dgrauet_layout_is_also_recognised(self, tmp_path):
        model = tmp_path / "ltx"
        model.mkdir()
        (model / "transformer-distilled.safetensors").write_bytes(b"x")
        (model / "connector.safetensors").write_bytes(b"x")
        assert video.is_video(model) is True

    def test_half_a_pack_is_not_a_video_model(self, tmp_path):
        model = tmp_path / "ltx"
        model.mkdir()
        (model / "transformer-distilled.safetensors").write_bytes(b"x")
        assert video.is_video(model) is False

    def test_the_payload_names_the_mode_and_the_text_encoder(self, tmp_path):
        argv = video.clip_argv(
            "/py",
            _write_video_pack(tmp_path / "m") and tmp_path / "m",
            prompt="a door creaks",
            out="/a.mp4",
            width=768,
            height=448,
            frames=0,
            frame_rate=24,
            seed=5,
            low_ram=False,
        )
        payload = json.loads(argv[3])
        assert payload["mode"] == "distilled"
        assert payload["frames"] == 0, "0 means the DurationHead picks the length"
        # The payload carries a RESOLVED encoder path, not a list of filenames.
        # DistilledPipeline's gemma_model_id takes a repo id or directory; the
        # earlier version checked for two files inside model_dir, which the
        # runtime never reads -- so a correct pack was refused and a wrong one
        # was accepted.
        assert "gemma" in payload
        assert "text_encoder_files" not in payload

    def test_frames_of_zero_is_auto_duration_not_a_one_frame_clip(self):
        """`-f` omitted auto-predicts on a 2.5 pack; passing 0 as a frame count
        would render a single-frame video instead."""
        argv = video.clip_argv(
            "/py",
            "/m",
            prompt="p",
            out="/a.mp4",
            width=768,
            height=448,
            frames=0,
            frame_rate=24,
            seed=1,
            low_ram=False,
        )
        assert json.loads(argv[3])["frames"] == 0
        assert "AutoDuration()" in video._CHILD

    def test_the_default_canvas_is_the_one_a_24gb_mac_renders(self):
        assert (video.GATE_WIDTH, video.GATE_HEIGHT) == (768, 448)

    def test_a_pack_without_its_gemma4_tower_is_refused_in_the_child(self):
        """The Gemma-3 fallback "loads, but reads prompts wrongly" per the card,
        so it must fail loudly instead of rendering a wrong clip."""
        assert 'payload["gemma"]' in video._CHILD
        assert "raise FileNotFoundError" in video._CHILD

    def test_the_encoder_is_selected_by_pack_layout_not_by_version(self):
        """`select_text_encoder` keys off FILE PRESENCE, not a version string.

        Measured on the installed runtime: a pack whose root holds
        `text_encoder.safetensors` + `text_encoder_config.json` is routed to
        `Gemma4TextEncoder`, which mx.loads those weights itself and never
        imports mlx_lm. A pack that keeps the encoder in a sibling directory
        instead falls through to the Gemma-3 `mlx_lm.load()` branch, and
        mlx-lm's gemma4 wrapper rejects the quantized tower.

        So the fix is the pack layout, not an mlx-lm upgrade -- this test pins
        the two filenames that decide it, because moving the encoder back out of
        the pack silently re-enters the broken branch.
        """
        assert video._TEXT_ENCODER_FILES == ("text_encoder.safetensors", "text_encoder_config.json")
        # The child receives the resolved encoder path in its payload; the
        # resolver itself runs in the parent, so the filenames live on the module
        # and not in the child source.
        assert "gemma" in video._CHILD
        # The broken branch is only reachable through mlx_lm; the child must not
        # invoke it at all.
        assert "mlx_lm" not in video._CHILD

    def test_a_sibling_encoder_directory_is_not_a_substitute(self, tmp_path):
        """Only the encoder files INSIDE the pack are accepted.

        This used to prefer a sibling directory, because that is how one pack was
        downloaded. It is the wrong behaviour: `select_text_encoder` keys off files
        in the pack root, so a pack without them is routed to the Gemma-3 branch no
        matter how many encoders sit beside it -- and mlx-lm then rejects the
        quantized tower with "Received 1324 parameters not in model". Accepting the
        sibling made the render look configured while guaranteeing it could not
        load, so the resolver now refuses and the child says why.
        """
        pack = tmp_path / "ltx-2.5-mlx-q4"
        pack.mkdir()
        enc = tmp_path / "gemma4-12b-ltx25-q4"
        enc.mkdir()
        (enc / "config.json").write_text('{"model_type": "gemma4_unified"}')
        assert video.resolve_gemma(str(pack)) == ""

    def test_a_pack_that_bundles_its_encoder_is_accepted(self, tmp_path):
        pack = tmp_path / "ltx-2.5-mlx-q4"
        pack.mkdir()
        for name in video._TEXT_ENCODER_FILES:
            (pack / name).write_text("{}")
        assert video.resolve_gemma(str(pack)) == str(pack)

    def test_resolve_gemma_returns_empty_when_no_encoder_is_present(self, tmp_path):
        """Empty, not a default repo id: a default is how Gemma 3 sneaks in."""
        pack = tmp_path / "ltx-2.5-mlx-q4"
        pack.mkdir()
        assert video.resolve_gemma(str(pack)) == ""

    def test_the_child_compiles(self):
        compile(video._CHILD, "<video child>", "exec")


class TestArtifactChecks:
    def test_a_png_is_recognised_by_its_signature(self, tmp_path):
        _write_png(tmp_path / "a.png")
        assert kinds.is_png(tmp_path / "a.png") is True
        (tmp_path / "b.png").write_bytes(b"not a png")
        assert kinds.is_png(tmp_path / "b.png") is False
        assert kinds.is_png(tmp_path / "absent.png") is False

    def test_a_wav_needs_a_payload_past_its_header(self, tmp_path):
        _write_wav(tmp_path / "a.wav")
        assert kinds.is_wav(tmp_path / "a.wav") is True
        (tmp_path / "empty.wav").write_bytes(b"RIFF\0\0\0\0WAVE")
        assert kinds.is_wav(tmp_path / "empty.wav") is False

    def test_an_mp4_is_recognised_by_its_ftyp_box(self, tmp_path):
        _write_mp4(tmp_path / "a.mp4")
        assert kinds.is_mp4(tmp_path / "a.mp4") is True


class TestSlugIsShared:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("A Red Ceramic Cup!", "a-red-ceramic-cup"),
            ("cup --- of   tea", "cup-of-tea"),
            ("!!!", "image"),
            ("", "image"),
        ],
    )
    def test_runs_of_punctuation_collapse(self, text, expected):
        assert kinds.slug(text, fallback="image") == expected

    def test_the_image_and_speech_names_agree_on_the_stem(self, tmp_path):
        assert (
            image.default_output("Hello There", 1, directory=tmp_path).name == "hello-there-1.png"
        )
        assert tts.default_output("Hello There", directory=tmp_path).name == "hello-there.wav"


class TestPick:
    def test_a_named_model_wins(self):
        models = {"a": ModelEntry("a", kind="image"), "b": ModelEntry("b", kind="image")}
        assert kinds.pick(models, "image", "b").name == "b"

    def test_a_named_model_of_the_wrong_kind_is_not_returned(self):
        models = {"a": ModelEntry("a", kind="llm")}
        assert kinds.pick(models, "image", "a") is None

    def test_the_only_model_of_the_kind_is_chosen(self):
        models = {"a": ModelEntry("a", kind="image")}
        assert kinds.pick(models, "image").name == "a"

    def test_two_unqualified_models_refuse_to_guess(self):
        models = {"a": ModelEntry("a", kind="image"), "b": ModelEntry("b", kind="image")}
        assert kinds.pick(models, "image") is None

    def test_a_default_of_another_kind_is_not_served_as_this_one(self, monkeypatch):
        """Fails at HEAD. Measured: `defaults.json` naming an image entry made
        `pick(models, "llm")` return `ModelEntry(name='Pic', kind='image')`, so a
        hand-edited defaults file could have a diffusion checkpoint served as an
        LLM."""
        monkeypatch.setattr(kinds, "default_name", lambda kind: "Pic")
        models = {"Pic": ModelEntry("Pic", kind="image"), "LLM": ModelEntry("LLM")}
        assert kinds.pick(models, "llm").name == "LLM"

    def test_a_default_of_another_kind_with_nothing_else_refuses(self, monkeypatch):
        """Fails at HEAD: the old default branch returned the image entry."""
        monkeypatch.setattr(kinds, "default_name", lambda kind: "Pic")
        models = {"Pic": ModelEntry("Pic", kind="image")}
        assert kinds.pick(models, "llm") is None

    def test_a_stale_default_falls_through_to_the_only_model(self, monkeypatch):
        """Fails at HEAD only in the sense that HEAD returned None here: the
        guard is what makes `verified=True` reachable after an old default."""
        monkeypatch.setattr(kinds, "default_name", lambda kind: "Gone")
        models = {"A": ModelEntry("A", gates=dict.fromkeys(GATES, "pass"))}
        assert kinds.pick(models, "llm", verified=True).name == "A"

    def test_verified_skips_an_unverified_default(self, monkeypatch):
        """Fails at HEAD: `pick` had no `verified` filter, so it returned the
        unverified default while `cmd_serve` required a verified one."""
        monkeypatch.setattr(kinds, "default_name", lambda kind: "Dubious")
        models = {
            "Dubious": ModelEntry("Dubious"),
            "Proven": ModelEntry("Proven", gates=dict.fromkeys(GATES, "pass")),
        }
        assert kinds.pick(models, "llm", verified=True).name == "Proven"

    def test_verified_still_honours_a_verified_default(self, monkeypatch):
        monkeypatch.setattr(kinds, "default_name", lambda kind: "B")
        models = {
            "A": ModelEntry("A", gates=dict.fromkeys(GATES, "pass")),
            "B": ModelEntry("B", gates=dict.fromkeys(GATES, "pass")),
        }
        assert kinds.pick(models, "llm", verified=True).name == "B"

    def test_verified_does_not_touch_the_named_branch(self):
        """`serve <name>` is an explicit choice; the caller keeps the kind gate
        and prints the run hint, so an unverified name still resolves here."""
        models = {"a": ModelEntry("a", kind="image")}
        assert kinds.pick(models, "image", "a", verified=True).name == "a"

    def test_verified_refuses_when_no_model_is_proven(self):
        models = {"a": ModelEntry("a"), "b": ModelEntry("b")}
        assert kinds.pick(models, "llm", verified=True) is None


class TestSizeParsing:
    @pytest.mark.parametrize(
        "size,expected",
        [
            ("512x512", (512, 512)),
            ("768X448", (768, 448)),
            (" 1024 x 1024 ", (1024, 1024)),
            ("", (1024, 1024)),
            ("huge", (1024, 1024)),
        ],
    )
    def test_whx_parses_and_a_malformed_value_falls_back(self, size, expected):
        assert media.parse_size(size, default=(1024, 1024)) == expected


def test_the_tool_env_still_imports_none_of_the_runtimes():
    """`shardly --help` must work on a bare interpreter: mflux, MLX, PIL,
    libra_tts and ltx_pipelines_mlx are all absent from `uv tool` installs."""
    import subprocess
    import sys

    code = (
        "import sys; import shardly.cli, shardly.kinds, shardly.tts, "
        "shardly.video; "
        "bad = [m for m in ('mflux', 'mlx', 'PIL', 'libra_tts', "
        "'ltx_pipelines_mlx', 'numpy') if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
