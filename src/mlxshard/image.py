"""mflux text-to-image: a third runtime behind the same command surface.

`packed.py` is the precedent — a non-`mlx_lm` runtime selected by a predicate
rather than by caller-side branching, launched as a subprocess, with argv built
here and executed by the caller. Image generation follows it exactly, with two
differences physics forces:

* **No sharding.** mflux contains no `mx.distributed`; an image model runs on one
  Mac. There is no ring, no rank 1, and `pair.start` is never reached.
* **No resident server.** One prompt per process, because mflux's `--low-ram`
  memory saver deletes the text encoder after prompt encoding ("The text encoder
  was released by the memory saver; reload the model for a new prompt"), and
  because two resolutions in one process peak at 18.69 GiB instead of 5.52 GiB —
  the resident transformer survives between generations.

Nothing here imports mflux or PIL at module level: the tool env has neither. The
child interpreter (`~/mlxshard/.venv/bin/python`) has both, so every check that
needs them happens inside the subprocess.

Three failures this module exists to prevent, each measured:

* `QwenImage21(model_path=...)` **without** `model_config` loads the Turbo weights
  on the **base** schedule — `is_turbo=False`, `sigma_shift=True`, 40 steps. It
  does not crash; it silently produces the wrong image.
* A top-level `*.safetensors` probe reads **0 bytes** for this checkpoint, because
  the weights are nested one level down in `text_encoder/`, `transformer/`, `vae/`.
* `GeneratedImage.save()` appends `_1` instead of overwriting unless
  `overwrite=True`, so a re-run reports the *previous* file.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from . import kinds
from .proc import RESULT_PREFIX, parse_result, with_sentinel

#: Registry discriminator for this runtime. G2 persists it; nothing reads it yet.
IMAGE_KIND = "image"

#: Resolutions the `test` gate proves, smallest first. 512² costs 26.5 s and
#: 1024² costs 105.2 s; both peak at 5.52 GiB, so no memory gate is needed.
SIZES = (512, 1024)

#: Directories an mflux-saved pack always has. Detection is by artifact, never by
#: repo name: `packed.py` abandoned name-matching because a rename silently sent a
#: model to a runtime that could not load it.
_PACK_PARTS = ("transformer", "text_encoder", "vae")

#: The pipeline declaration those directories are described by.
_MANIFEST = "model_index.json"

#: Steps of stderr carried by `GenerationFailed`, enough for a real traceback.
_STDERR_TAIL = 40

#: Denoising steps. The Turbo weights are distilled for 8; a bigger number is the
#: base schedule's 40 and renders the wrong picture, which is why the child also
#: asserts the scheduler config rather than trusting this alone.
DEFAULT_STEPS = 8

_CHILD_BODY = r"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from mflux.callbacks.callback_manager import CallbackManager
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

def main() -> None:
    # The prompt arrives as argv[1], never as source text: an f-string embedding
    # raises SyntaxError on the first apostrophe and mangles em-dashes, tabs and
    # backslashes. json round-trips all of them.
    payload = json.loads(sys.argv[1])

    # ModelConfig must be resolved and passed explicitly. The default is the BASE
    # config, which runs these Turbo weights on a 40-step shifted schedule and
    # silently renders the wrong image instead of failing.
    config = ModelConfig.qwen_image_21_turbo()
    assert Qwen21TurboScheduler.is_turbo(config), "refusing to run turbo weights on a base schedule"
    model = QwenImage21(model_path=payload["model_path"], model_config=config)

    # mflux's own Namespace: `output` is read only by the canny/depth savers,
    # which stay off, and low_ram is what installs the 1 GB cache limit.
    args = argparse.Namespace(
        low_ram=True,
        output=None,
        stepwise_image_output_dir=None,
        battery_percentage_stop_limit=payload.get("battery_percentage_stop_limit", 10),
    )
    CallbackManager.register_callbacks(
        args=args, model=model, latent_creator=Qwen21LatentCreator
    )

    started = time.perf_counter()
    image = model.generate_image(
        seed=payload["seed"],
        prompt=payload["prompt"],
        num_inference_steps=payload["steps"],
        width=payload["width"],
        height=payload["height"],
        guidance=1.0,
    )
    seconds = time.perf_counter() - started

    # overwrite=True, or resolve_output_path renames the target to _1 and this
    # reports a stale file's size.
    image.save(payload["out"], overwrite=True)

    # Reopen the file that landed on disk. `GeneratedImage.save()` resolves its
    # own output path (appending `_1` unless overwrite=True), so the in-memory
    # object is not proof of what is on disk; PIL lives only in this interpreter,
    # which is why the size check has to happen here rather than in the tool env.
    from PIL import Image as PILImage
    with PILImage.open(payload["out"]) as written:
        written.load()
        written_size = written.size

    # Read AFTER save: decoding and encoding both allocate.
    peak_gib = mx.get_peak_memory() / 2**30
    print(RESULT_PREFIX + json.dumps({
        "path": str(Path(payload["out"]).resolve()),
        "width": image.image.width,
        "height": image.image.height,
        "disk_width": written_size[0],
        "disk_height": written_size[1],
        "bytes": Path(payload["out"]).stat().st_size,
        "seconds": round(seconds, 2),
        "peak_gib": round(peak_gib, 2),
    }), flush=True)


main()
"""

#: The child script. Its `RESULT_PREFIX` comes from `proc`, never a second copy:
#: tqdm owns stderr, so stdout carries this sentinel and the payload.
_CHILD = with_sentinel(_CHILD_BODY)


class GenerationFailed(RuntimeError):
    """The child exited without a usable result line.

    Carries the tail of its stderr, because the interesting part of an mflux
    failure is a traceback and a `subprocess.run` that only reports "1" throws it
    away.
    """

    def __init__(self, returncode: int, stderr: str) -> None:
        lines = (stderr or "").strip().splitlines()[-_STDERR_TAIL:]
        self.returncode = returncode
        self.stderr_tail = "\n".join(lines)
        if returncode != 0:
            reason = f"exit {returncode}"
        else:
            reason = "exit 0 with no " + RESULT_PREFIX.strip() + " line on stdout"
        super().__init__(f"image generation failed ({reason}):\n{self.stderr_tail}")


def is_image(model_path: str | os.PathLike) -> bool:
    """True when this directory holds an mflux image checkpoint.

    Decided by artifact — `model_index.json` plus the three component directories
    an mflux save writes — and not by repo name, which is what `packed.py` had to
    abandon: a renamed or re-uploaded model then goes to a runtime that cannot
    load it, and the error describes a format rather than the real problem.
    """
    root = Path(model_path)
    if not (root / _MANIFEST).is_file():
        return False
    return all((root / part).is_dir() for part in _PACK_PARTS)


def is_image_files(paths) -> bool:
    """`is_image` over a Hub tree listing, so `pull` can skip the peer copy.

    Same manifest and same component directories as the on-disk check, only
    tested against names instead of a filesystem: the decision has to be made
    before 9 GB lands on a machine that cannot serve it.
    """
    names = {str(p) for p in paths}
    if _MANIFEST not in names:
        return False
    return all(any(n.startswith(part + "/") for n in names) for part in _PACK_PARTS)


def generate_argv(
    python: str | os.PathLike,
    model_path: str | os.PathLike,
    *,
    prompt: str,
    out: str | os.PathLike,
    width: int,
    height: int,
    steps: int,
    seed: int,
) -> list[str]:
    """The `python -c` argv that generates one image in a fresh process.

    Pure, so the payload can be inspected without launching 9.4 GB of weights.
    One process per image is the contract, not an optimisation: mflux's low-RAM
    saver drops the text encoder after encoding, so a second prompt in the same
    process raises, and holding two resolutions peaks at 18.69 GiB.
    """
    payload = {
        "model_path": str(model_path),
        "prompt": prompt,
        "out": str(out),
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
    }
    return [str(python), "-c", _CHILD, json.dumps(payload)]


def _slug(prompt: str) -> str:
    """A filename-safe stem: ASCII lowercase, runs of other characters as `-`."""
    return kinds.slug(prompt, fallback="image")


def default_output(prompt: str, seed: int, *, directory: str | os.PathLike) -> Path:
    """`<directory>/<slug>-<seed>.png`.

    The seed is in the name so a re-run does not collide with the last one, which
    is also why the caller can afford `overwrite=True` inside the child.
    """
    return Path(directory) / f"{_slug(prompt)}-{seed}.png"


def generate(
    python: str | os.PathLike,
    model_path: str | os.PathLike,
    *,
    prompt: str,
    out: str | os.PathLike,
    width: int,
    height: int,
    steps: int,
    seed: int,
) -> dict:
    """Generate one image and return `{path, width, height, seconds, peak_gib}`.

    stderr is captured rather than streamed in this layer; a caller that wants
    mflux's step progress can read it from the raised exception, and stdout stays
    reserved for the result payload.
    """
    argv = generate_argv(
        python,
        model_path,
        prompt=prompt,
        out=out,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
    )
    completed = subprocess.run(argv, capture_output=True, text=True)
    result = parse_result(completed.returncode, completed.stdout)
    if result is None:
        raise GenerationFailed(completed.returncode, completed.stderr)
    return result


def test_gates(
    model_path: str | os.PathLike, python: str | os.PathLike, *, directory: str | os.PathLike
) -> dict[str, bool]:
    """Prove generation at every gate resolution, one child process each.

    Two resolutions in ONE process peak at 18.69 GiB against 5.52 GiB for a single
    one, because the resident transformer survives between generations. So each
    size is its own subprocess, and a failure at the second is a recorded result
    rather than an exception that discards the first size's verdict.
    """
    from .shell import log

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    results: dict[str, bool] = {}
    for size in SIZES:
        out = target / f"{Path(str(model_path)).name}-{size}.png"
        out.unlink(missing_ok=True)
        try:
            generate(
                python,
                model_path,
                prompt=kinds.GATE_PROMPT,
                out=out,
                width=size,
                height=size,
                steps=DEFAULT_STEPS,
                seed=kinds.GATE_SEED,
            )
        except GenerationFailed as exc:
            log(f"  {size}x{size} failed: {exc}")
            results[str(size)] = False
            continue
        results[str(size)] = kinds.is_png(out)
    return results
