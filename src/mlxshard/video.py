"""LTX-2.5 video: text (or a still) in, an mp4 with sound out.

Same shape as `image.py` and `tts.py`: an artifact predicate, a pure argv builder,
and a sentinel-parsed subprocess. Two differences physics forces, both stated as
tradeoffs rather than hidden:

* **A clip is minutes, not seconds.** 480p on an M4 Pro 24 GB is ~3m50s per
  5-second clip (measured by the pack's publisher over 36k renders). So the gate
  renders one clip and says so in the progress line, and the default canvas is the
  one that fits this class of machine.
* **The pack is 19.3 GB plus a 6.7 GB text encoder.** Both must be in the model
  directory for `ltx_pipelines_mlx` to find them: `select_text_encoder` keys off
  FILE PRESENCE, not a version string, so a pack holding
  `text_encoder.safetensors` + `text_encoder_config.json` is routed to
  `Gemma4TextEncoder`, which `mx.load`s them itself. A pack that keeps the same
  encoder in a *sibling* directory instead falls through to the Gemma-3
  `mlx_lm.load()` branch, where mlx-lm's `gemma4` wrapper rejects a quantized
  tower ("Received 1324 parameters not in model"). Measured on both layouts.
* **The pack must be distilled-only.** `TI2VidOneStagePipeline` asserts
  `_dev_transformer is not None` and raised
  `FileNotFoundError: transformer-dev.safetensors` on a pack that ships only
  `transformer-distilled.safetensors`; `DistilledPipeline` is the class that
  matches those files.

Converting a sibling encoder into the pack layout works but needs three steps,
each measured: copy `text_encoder_config.json`, rewrite the weights under the
`text_encoder.model.` prefix, and add a `quantization.components.text_encoder`
entry to `quantize_config.json` -- plus `embed_tokens` dequantized to bf16,
which the tower does not quantize. A pack that already bundles the encoder
(e.g. `dgrauet/ltx-2.5-mlx-q4`) needs none of that.

The invocation is the runtime's documented Python API, not its CLI: the CLI lives
in a separate source checkout, while the library is what a serving interpreter
installs. `DistilledPipeline` is the 2.5 default the card benchmarks.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from . import kinds, pair
from .proc import RESULT_PREFIX, parse_result, with_sentinel

#: Registry discriminator and `ModelEntry.kind` value.
VIDEO_KIND = "video"

#: 480p, the canvas the pack's benchmark table pairs with a 24 GB Mac. 768x448 is
#: what "480p" means for this model (a 16:9.33 latent grid, not 854x480).
GATE_WIDTH = 768
GATE_HEIGHT = 448

DEFAULT_FRAME_RATE = 24

#: `--distilled` renders 8 + 3 steps; the pack ships the distilled transformer.
_MODE = "distilled"

#: Files a 2.5 pack must carry for the runtime to pick the RIGHT text encoder.
_TEXT_ENCODER_FILES = ("text_encoder.safetensors", "text_encoder_config.json")


#: What `pull` prints after a video pack lands. A pack must carry the encoder
#: ITSELF -- two files in the pack root -- because that is the only layout
#: `select_text_encoder` routes to `Gemma4TextEncoder`. A pack that omits them
#: falls through to the Gemma-3 `mlx_lm.load()` branch, which mlx-lm 0.32.2
#: cannot load (measured: "Received 1324 parameters not in model"). So the advice
#: is "get a pack that bundles it", not "download an encoder and copy it in".
COMPANION_HINT = (
    "this pack must bundle its text encoder (text_encoder.safetensors + "
    "text_encoder_config.json in the pack directory); "
    "prefer a pack that ships one, e.g. dgrauet/ltx-2.5-mlx-q4"
)

#: stderr lines carried by `ClipFailed`: enough for a real traceback.
_STDERR_TAIL = 40

_CHILD_BODY = r"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from ltx_pipelines_mlx import DistilledPipeline
from ltx_pipelines_mlx.utils.types import AutoDuration

def main() -> None:
    # argv[1], never source text: an apostrophe or an em-dash in the prompt would
    # mangle an f-string literal.
    payload = json.loads(sys.argv[1])
    model_dir = payload["model_path"]

    # gemma_model_id MUST be passed. The pipeline's default is
    # "mlx-community/gemma-3-12b-it-4bit", and the pack's card is explicit that
    # LTX-2.5 with a Gemma-3 encoder "loads, but reads prompts wrongly" -- so
    # omitting it produces a correctly-shaped clip of the wrong content with no
    # error anywhere. Measured against the installed wheel: the parameter is
    # `gemma_model_id`, a repo id or local dir, NOT a pair of files inside
    # model_dir, which is what an earlier version of this guard wrongly checked.
    if not payload["gemma"]:
        raise FileNotFoundError(
            "no Gemma-4 text encoder resolved for this pack. LTX-2.5 with the "
            "Gemma-3 default encodes prompts wrongly, so a clip would have the "
            "right shape and the wrong content.\n"
            f"  {COMPANION_HINT}"
        )

    # DistilledPipeline, not TI2VidOneStagePipeline: this pack ships only
    # `transformer-distilled.safetensors` (plus a LoRA), and the one-stage class
    # asserts `_dev_transformer is not None` -- a dev transformer for CFG guidance
    # that a distilled pack does not have. Measured: the one-stage class raised
    # `FileNotFoundError: Dev transformer not found: transformer-dev.safetensors`.
    pipe = DistilledPipeline(
        model_dir=model_dir,
        gemma_model_id=payload["gemma"],
        low_memory=True,
        low_ram_streaming=payload["low_ram"],
    )
    kwargs = {
        "prompt": payload["prompt"],
        "output_path": payload["out"],
        "height": payload["height"],
        "width": payload["width"],
        "frame_rate": payload["frame_rate"],
        "seed": payload["seed"],
    }
    if payload["frames"] > 0:
        kwargs["num_frames"] = payload["frames"]
    else:
        kwargs["num_frames"] = AutoDuration()

    started = time.perf_counter()
    pipe.generate_and_save(**kwargs)
    seconds = time.perf_counter() - started

    out = Path(payload["out"])
    # A zero-byte mp4 means the muxer failed after the render succeeded, which is
    # the failure mode that reads as "it worked" if only the return code is checked.
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"no video written to {out}")

    peak_gib = mx.get_peak_memory() / 2**30
    print(RESULT_PREFIX + json.dumps({
        "path": str(out.resolve()),
        "bytes": out.stat().st_size,
        "width": payload["width"],
        "height": payload["height"],
        "frames": payload["frames"] or "auto",
        "frame_rate": payload["frame_rate"],
        "seconds": round(seconds, 2),
        "peak_gib": round(peak_gib, 2),
    }), flush=True)


main()
"""

_CHILD = with_sentinel(_CHILD_BODY)


class ClipFailed(RuntimeError):
    """The child exited without a usable result line.

    Carries the tail of stderr: an LTX failure is usually a Metal watchdog kill or
    a missing weight file, and both are described in the traceback rather than in
    the exit code.
    """

    def __init__(self, returncode: int, stderr: str) -> None:
        lines = (stderr or "").strip().splitlines()[-_STDERR_TAIL:]
        self.returncode = returncode
        self.stderr_tail = "\n".join(lines)
        if returncode != 0:
            reason = f"exit {returncode}"
        else:
            reason = "exit 0 with no " + RESULT_PREFIX.strip() + " line on stdout"
        super().__init__(f"video generation failed ({reason}):\n{self.stderr_tail}")


def resolve_gemma(model_path: str) -> str:
    """The Gemma-4 encoder to hand `DistilledPipeline`, or "" when absent.

    The runtime's own default is `mlx-community/gemma-3-12b-it-4bit`, and the
    pack's card says LTX-2.5 with a Gemma-3 encoder "loads, but reads prompts
    wrongly". So this must return a real Gemma-4 location or nothing -- an empty
    string makes the child refuse instead of silently rendering the wrong clip.

    Only a pack that carries the encoder files itself is accepted. A sibling
    directory is NOT a substitute: `select_text_encoder` keys off files in the
    pack root, so a pack without them is routed to the Gemma-3 branch however
    many encoders sit beside it, and mlx-lm then rejects the quantized tower.
    Returning "" makes the child refuse rather than render the wrong clip.
    """
    root = Path(model_path)
    if all((root / f).exists() for f in _TEXT_ENCODER_FILES):
        return str(root)
    return ""


def is_video(model_path: str | os.PathLike) -> bool:
    """True when this directory holds an LTX video pack.

    Two artifacts, either of which is conclusive: `split_model.json` (the
    Phosphene quantisation layout) or the distilled transformer beside its
    connector (the dgrauet layout). Neither name exists in an mlx-lm checkpoint,
    and neither does in an mflux pack, which is why this cannot be confused with
    the two runtimes above it.
    """
    root = Path(model_path)
    if (root / "split_model.json").is_file():
        return True
    return (root / "transformer-distilled.safetensors").is_file() and (
        root / "connector.safetensors"
    ).is_file()


def is_video_files(paths) -> bool:
    """`is_video` over a Hub tree listing, for `pull`'s peer decision."""
    names = {str(p) for p in paths}
    return "split_model.json" in names or (
        "transformer-distilled.safetensors" in names and "connector.safetensors" in names
    )


def needs_low_ram(model_path: str | os.PathLike) -> bool:
    """True when the pack exceeds what this Mac can hold resident.

    The runtime's `--low-ram` streams transformer blocks from disk; it is slower
    and it is the difference between a 16 GB Mac rendering and being killed. The
    parent decides so the child never has to guess, and so `list`-time code paths
    can ask the same question.
    """
    weights = pair.weights_bytes(str(model_path))
    working_set = pair.local_working_set() or 0
    if not weights or not working_set:
        return False
    return weights > working_set * pair.SINGLE_RANK_BUDGET


def clip_argv(
    python: str | os.PathLike,
    model_path: str | os.PathLike,
    *,
    prompt: str,
    out: str | os.PathLike,
    width: int,
    height: int,
    frames: int,
    frame_rate: int,
    seed: int,
    low_ram: bool | None = None,
    gemma: str = "",
) -> list[str]:
    """The `python -c` argv that renders one clip in a fresh process.

    Pure when `low_ram` is passed, so the payload is inspectable without loading
    19 GB of weights. `frames=0` means "let the pack's DurationHead choose", which
    is what `-f` omitted does on the CLI.
    """
    payload = {
        "model_path": str(model_path),
        "prompt": prompt,
        "out": str(out),
        "width": width,
        "height": height,
        "frames": frames,
        "frame_rate": frame_rate,
        "seed": seed,
        "mode": _MODE,
        "low_ram": needs_low_ram(model_path) if low_ram is None else low_ram,
        # Required, not optional: see the gemma_model_id comment in the child.
        # Resolving here keeps the child dumb and makes the choice inspectable.
        "gemma": str(gemma or resolve_gemma(str(model_path))),
    }
    return [str(python), "-c", _CHILD, json.dumps(payload)]


def default_output(prompt: str, seed: int, *, directory: str | os.PathLike | None = None) -> Path:
    """`<directory>/<slug>-<seed>.mp4`, `~/Movies/mlxshard/` by default.

    The seed is in the name because a clip is minutes of GPU time and a re-run
    must not silently replace the last render, which is also what makes two seeds
    of one prompt comparable.
    """
    from .config import VIDEOS

    folder = Path(directory) if directory is not None else VIDEOS
    return folder / f"{kinds.slug(prompt, fallback='clip')}-{seed}.mp4"


def clip(
    python: str | os.PathLike,
    model_path: str | os.PathLike,
    *,
    prompt: str,
    out: str | os.PathLike,
    width: int,
    height: int,
    frames: int,
    frame_rate: int,
    seed: int,
    low_ram: bool | None = None,
) -> dict:
    """Render one clip and return the child's payload."""
    argv = clip_argv(
        python,
        model_path,
        prompt=prompt,
        out=out,
        width=width,
        height=height,
        frames=frames,
        frame_rate=frame_rate,
        seed=seed,
        low_ram=low_ram,
    )
    completed = subprocess.run(argv, capture_output=True, text=True)
    result = parse_result(completed.returncode, completed.stdout)
    if result is None:
        raise ClipFailed(completed.returncode, completed.stderr)
    return result


def test_gates(
    model_path: str | os.PathLike, python: str | os.PathLike, *, directory: str | os.PathLike
) -> dict[str, bool]:
    """Prove the runtime loads the pack and renders one clip.

    Both gates come from ONE child: a clip is minutes, so proving `load`
    separately would double the cost to learn something the single run already
    distinguishes — an import or weight failure fails both, a render failure
    leaves `load` true.
    """
    from .shell import log

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    out = target / f"{Path(str(model_path)).name}.mp4"
    out.unlink(missing_ok=True)
    log("  one 480p clip, ~4 minutes on this class of Mac")
    try:
        clip(
            python,
            model_path,
            prompt=kinds.GATE_PROMPT,
            out=out,
            width=GATE_WIDTH,
            height=GATE_HEIGHT,
            frames=0,
            frame_rate=DEFAULT_FRAME_RATE,
            seed=kinds.GATE_SEED,
        )
    except ClipFailed as exc:
        log(f"  clip failed: {exc}")
        return {"load": False, "clip": False}
    return {"load": True, "clip": kinds.is_mp4(out)}
