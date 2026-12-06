"""mflux text-to-image: the subprocess seam, and the failures it prevents.

Each test here pins a measured failure rather than a shape. The argv tests assert
the *payload*, because the prompt cannot be interpolated into the child source at
all (an f-string raises `SyntaxError: unterminated string literal` on the first
apostrophe). The parsing tests assert that a failed exit never reports success.
The child tests run the real script against real mflux and are skipped when the
serving runtime or the checkpoint is absent, since the tool env has neither.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mlxshard import image, pair, proc
from mlxshard.config import VENV_PY

#: Resolved once: the checkpoint is 9.4 GB and mflux is not in the tool env.
CHECKPOINT = Path.home() / "mlx-cluster" / "models" / "qwen-image-2.1-turbo-q4"


def write_pack(
    path: Path, *, transformer: int = 700, encoder: int = 200, vae: int = 100, nested: bool = True
) -> Path:
    """An mflux-save layout: model_index.json plus three component directories."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "QwenImage21Pipeline",
                "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
            }
        )
    )
    for part, size in (("transformer", transformer), ("text_encoder", encoder), ("vae", vae)):
        target = path / part if nested else path
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{part}.safetensors").write_bytes(b"x" * size)
    return path


class TestDetectionIsByArtifact:
    """A named repo cannot be trusted; the files on disk can."""

    def test_an_mflux_pack_is_recognised(self, tmp_path):
        assert image.is_image(write_pack(tmp_path / "m")) is True

    def test_repo_name_alone_does_not_make_it_an_image_model(self, tmp_path):
        """Detection must not match on "qwen-image": a half-pulled pack has the
        name and none of the files, and mflux would fail on a missing component."""
        model = tmp_path / "qwen-image-2.1-turbo-q4"
        model.mkdir()
        (model / "README.md").write_text("weights coming soon")
        assert image.is_image(model) is False

    def test_a_plain_mlx_lm_model_is_not_an_image_model(self, tmp_path):
        model = tmp_path / "llm"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3_moe"}')
        (model / "model.safetensors").write_bytes(b"x" * 10)
        assert image.is_image(model) is False

    def test_a_missing_directory_is_not_an_image_model(self, tmp_path):
        assert image.is_image(tmp_path / "nope") is False

    def test_all_three_component_directories_are_required(self, tmp_path):
        model = write_pack(tmp_path / "m")
        (model / "vae").rename(model / "vae_aside")
        assert image.is_image(model) is False


class TestWeightBytesSeeNestedWeights:
    """A top-level `*.safetensors` scan reads 0 for a 9.4 GB checkpoint."""

    def test_nested_weights_are_summed(self, tmp_path):
        model = write_pack(tmp_path / "m", transformer=700, encoder=200, vae=100)
        assert pair.weights_bytes(model) == 1000

    def test_a_flat_layout_also_counts(self, tmp_path):
        model = write_pack(tmp_path / "m", nested=False)
        assert pair.weights_bytes(model) == 1000

    def test_a_missing_directory_is_zero_not_an_exception(self, tmp_path):
        assert pair.weights_bytes(tmp_path / "nope") == 0

    def test_one_unreadable_entry_does_not_zero_the_total(self, tmp_path):
        """A10: one bad entry used to make a 9.4 GB checkpoint weigh nothing.

        The old walk wrapped the whole `rglob` in a single `except OSError:
        return 0`, so a dangling `.safetensors` symlink beside real weights
        reported 0 bytes — which `fits_one_mac`/`resident_weights` read as "fits
        trivially" and plan onto one Mac. The readable files must still sum.
        """
        model = write_pack(tmp_path / "m", transformer=700, encoder=200, vae=100)
        (model / "dangling.safetensors").symlink_to(tmp_path / "nowhere")

        assert pair.weights_bytes(model) == 1000

    def test_the_skipped_entry_is_reported_as_a_lower_bound(self, tmp_path, capsys):
        """The operator has to know a size is a lower bound, not the size."""
        model = write_pack(tmp_path / "m", transformer=700, encoder=200, vae=100)
        (model / "dangling.safetensors").symlink_to(tmp_path / "nowhere")

        pair.weights_bytes(model)

        err = capsys.readouterr().err
        assert "unreadable weight file(s)" in err
        assert "lower bound" in err
        assert "dangling.safetensors" not in err


class TestGenerateArgv:
    """The child is a string constant; only the JSON payload varies."""

    @staticmethod
    def _argv(**overrides):
        kwargs = {
            "prompt": "a red ceramic cup",
            "out": "/tmp/out.png",
            "width": 512,
            "height": 512,
            "steps": 8,
            "seed": 7,
        }
        kwargs.update(overrides)
        return image.generate_argv("/py", "/model", **kwargs)

    def test_the_shape_is_python_dash_c_then_the_payload(self):
        argv = self._argv()
        assert argv[:2] == ["/py", "-c"]
        assert argv[2] == image._CHILD
        assert len(argv) == 4

    def test_paths_are_stringified_for_exec(self):
        argv = self._argv(out=Path("/tmp/out.png"))
        assert all(isinstance(arg, str) for arg in argv)
        assert json.loads(argv[3])["out"] == "/tmp/out.png"

    @pytest.mark.parametrize(
        "prompt",
        [
            'she said "hi" and it\'s over',
            "an em—dash, a tab\there, and a line\nbreak",
            "日本語のプロンプト 🎨",
            r"a back\slash and a C:\path",
            '"""triple""" \\"""',
        ],
    )
    def test_awkward_prompts_survive_the_round_trip(self, prompt):
        """Interpolating the prompt into the source raises SyntaxError for the
        first of these; the payload form handles every one."""
        payload = json.loads(self._argv(prompt=prompt)[3])
        assert payload["prompt"] == prompt

    def test_the_prompt_never_appears_in_the_child_source(self):
        """A prompt in the source is a prompt that can break the parse."""
        argv = self._argv(prompt="UNIQUE_PROMPT_TOKEN")
        assert "UNIQUE_PROMPT_TOKEN" not in argv[2]

    def test_the_payload_carries_every_generation_parameter(self):
        payload = json.loads(self._argv(width=1024, height=768, steps=4, seed=42)[3])
        assert payload == {
            "model_path": "/model",
            "prompt": "a red ceramic cup",
            "out": "/tmp/out.png",
            "width": 1024,
            "height": 768,
            "steps": 4,
            "seed": 42,
        }


class TestDefaultOutput:
    """The seed in the filename is what makes `overwrite=True` safe."""

    def test_a_prompt_becomes_a_dashed_slug_with_the_seed(self, tmp_path):
        assert (
            image.default_output("A Red Ceramic Cup!", 42, directory=tmp_path)
            == tmp_path / "a-red-ceramic-cup-42.png"
        )

    def test_runs_of_punctuation_collapse_to_one_dash(self, tmp_path):
        assert (
            image.default_output("cup --- of   tea", 1, directory=tmp_path).name
            == "cup-of-tea-1.png"
        )

    def test_a_punctuation_only_prompt_falls_back_to_image(self, tmp_path):
        assert image.default_output("!!! ???", 5, directory=tmp_path).name == "image-5.png"

    def test_an_empty_prompt_falls_back_to_image(self, tmp_path):
        assert image.default_output("", 5, directory=tmp_path).name == "image-5.png"

    def test_a_long_prompt_is_truncated_without_a_trailing_dash(self, tmp_path):
        name = image.default_output("word " * 40, 9, directory=tmp_path).name
        stem = name.removesuffix("-9.png")
        assert len(stem) <= 40
        assert not stem.endswith("-")

    def test_non_ascii_is_folded_out_rather_than_kept(self, tmp_path):
        """A filename that needs NFC normalising on one Mac and not the other is
        a filename `list` cannot match back to the registry."""
        name = image.default_output("café 日本", 3, directory=tmp_path).name
        assert name == "caf-3.png"


class TestGenerateSurfacesTheRealCause:
    """`subprocess.run` reporting only "exit 1" discards the traceback."""

    @staticmethod
    def _stub(monkeypatch, *, returncode, stdout="", stderr=""):
        def fake_run(argv, **kwargs):
            # capture_output is what the real call uses; asserting the split
            # PIPE form would pin an implementation detail ruff just removed.
            assert kwargs["capture_output"] is True
            assert kwargs["text"] is True
            return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

        monkeypatch.setattr(image.subprocess, "run", fake_run)

    def test_a_good_run_returns_the_payload(self, monkeypatch):
        payload = {"path": "/a.png", "width": 512, "height": 512, "seconds": 1.0, "peak_gib": 1.0}
        self._stub(
            monkeypatch, returncode=0, stdout=proc.RESULT_PREFIX + json.dumps(payload) + "\n"
        )
        assert (
            image.generate(
                "/py", "/m", prompt="p", out="/a.png", width=512, height=512, steps=8, seed=1
            )
            == payload
        )

    def test_a_failed_run_raises_with_the_last_lines_of_stderr(self, monkeypatch):
        stderr = "\n".join(f"line {i}" for i in range(100))
        self._stub(monkeypatch, returncode=1, stderr=stderr)
        with pytest.raises(image.GenerationFailed) as excinfo:
            image.generate(
                "/py", "/m", prompt="p", out="/a.png", width=512, height=512, steps=8, seed=1
            )
        assert excinfo.value.returncode == 1
        assert "line 99" in str(excinfo.value)
        assert "line 50" not in str(excinfo.value), "only the tail is kept"

    def test_a_turbo_schedule_assertion_is_reported_not_swallowed(self, monkeypatch):
        """The is_turbo assert is the guard against a silently wrong image; if it
        fires, the caller must see the assertion, not a bare exit code."""
        self._stub(
            monkeypatch,
            returncode=1,
            stderr="AssertionError: refusing to run turbo weights on a base schedule",
        )
        with pytest.raises(image.GenerationFailed, match="refusing to run turbo"):
            image.generate(
                "/py", "/m", prompt="p", out="/a.png", width=512, height=512, steps=8, seed=1
            )

    def test_exit_zero_without_a_result_line_is_still_a_failure(self, monkeypatch):
        self._stub(monkeypatch, returncode=0, stdout="done\n", stderr="")
        with pytest.raises(image.GenerationFailed, match="no MLXSHARD_RESULT line"):
            image.generate(
                "/py", "/m", prompt="p", out="/a.png", width=512, height=512, steps=8, seed=1
            )


class TestTheChildScriptIsWellFormed:
    """Cheap static checks; the real run is the class below."""

    def test_it_compiles(self):
        compile(image._CHILD, "<image child>", "exec")

    def test_it_declares_the_turbo_config_and_asserts_the_schedule(self):
        """Without an explicit ModelConfig the turbo weights run on the base
        40-step schedule and silently render the wrong picture."""
        assert "ModelConfig.qwen_image_21_turbo()" in image._CHILD
        assert "Qwen21TurboScheduler.is_turbo(config)" in image._CHILD

    def test_it_saves_with_overwrite(self):
        """mflux appends `_1` without it, so the reported path is the old file."""
        assert "overwrite=True" in image._CHILD

    def test_it_prints_the_result_to_stderr_free_stdout(self):
        assert "print(RESULT_PREFIX + json.dumps" in image._CHILD
        assert "sys.stderr" not in image._CHILD, "tqdm owns stderr; stdout carries the payload"


requires_runtime = pytest.mark.skipif(
    not (VENV_PY.is_file() and CHECKPOINT.is_dir() and image.is_image(CHECKPOINT)),
    reason=f"needs the serving runtime at {VENV_PY} and an mflux checkpoint at {CHECKPOINT}",
)


@requires_runtime
class TestTheRealRuntimeProducesAnImage:
    """The one gate that needs the hardware: 512², 8 steps, ~26 s."""

    def test_a_512_generation_writes_a_512_png(self, tmp_path):
        out = tmp_path / "cup.png"
        result = image.generate(
            VENV_PY,
            CHECKPOINT,
            prompt='a red ceramic cup, "studio" — lit',
            out=out,
            width=512,
            height=512,
            steps=8,
            seed=7,
        )
        assert result["path"] == str(out.resolve())
        assert (result["width"], result["height"]) == (512, 512)
        assert out.stat().st_size > 10_000
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert result["seconds"] > 0
        assert 0 < result["peak_gib"] < 24

    def test_the_real_checkpoint_reports_its_weights(self):
        assert pair.weights_bytes(CHECKPOINT) > 9e9


@requires_runtime
def test_the_child_source_compiles_in_the_serving_interpreter(tmp_path):
    """mflux's imports resolve only there; a typo in the child is otherwise
    discovered 26 seconds into a load, as a traceback about a missing name."""
    completed = subprocess.run(
        [str(VENV_PY), "-c", "import sys; compile(sys.stdin.read(), '<c>', 'exec')"],
        input=image._CHILD,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_the_tool_env_still_does_not_import_mflux():
    """The module-level import list is the reason `mlxshard --help` works in a
    tool env that has no mflux, no PIL and no mlx."""
    code = (
        "import sys; import mlxshard.image; "
        "bad = [m for m in ('mflux', 'mlx', 'PIL') if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
