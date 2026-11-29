"""The one-shot runtimes' command bodies: image, speech, video.

All three share one contract — pick a verified model of the kind, refuse while an
LLM is resident, run one child in the serving interpreter, print the path (or the
child's JSON with `--json`). Only the argv builder and the artifact check differ,
and those live in `image.py` / `tts.py` / `video.py`.

Separate from `cli.py` because that file is the dispatch surface and was already
past the point where a new command family belongs beside it: these four commands
plus five helpers added ~175 lines to a 1,300-line module in one change.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import kinds, pair
from .config import CLUSTER_DEFAULT, PICTURES, SPEECH, VENV_PY, entry_path
from .exits import FAIL, OK, USAGE
from .formatting import human_size
from .registry import ModelEntry, with_disk
from .shell import Shell, log


def image(
    prompt: str,
    out: str = "",
    size: str = "",
    seed: int = -1,
    steps: int = 0,
    model: str = "",
    json_output: bool = False,
) -> int:
    """Generate one image with mflux. Refuses while an LLM is resident."""
    from . import image as runtime

    if seed < 0:
        seed = _random_seed()
    width, height = parse_size(size, default=(1024, 1024))
    entry = _one_shot_entry("image", model)
    if entry is None:
        return FAIL
    if _refuse_while_serving("image"):
        return FAIL
    target = Path(out) if out else runtime.default_output(prompt, seed, directory=PICTURES)
    target.parent.mkdir(parents=True, exist_ok=True)
    log(
        f"{width}x{height}, {steps or runtime.DEFAULT_STEPS} steps — one process, "
        f"~26 s at 512 and ~105 s at 1024"
    )
    try:
        result = runtime.generate(
            VENV_PY,
            entry_path(entry),
            prompt=prompt,
            out=target,
            width=width,
            height=height,
            steps=steps or runtime.DEFAULT_STEPS,
            seed=seed,
        )
    except runtime.GenerationFailed as exc:
        log(str(exc))
        return FAIL
    return _report_result(result, json_output=json_output)


def say(
    text: str,
    out: str = "",
    voice: str = "",
    seed: int = 0,
    model: str = "",
    json_output: bool = False,
) -> int:
    """Read one text with Libra-TTS."""
    from . import tts

    voice = voice or tts.DEFAULT_VOICE
    if voice not in tts.VOICES:
        log(f"unknown voice {voice!r}; choose from {', '.join(tts.VOICES)}")
        return USAGE
    entry = _one_shot_entry("tts", model)
    if entry is None:
        return FAIL
    if _refuse_while_serving("speech"):
        return FAIL
    target = Path(out) if out else tts.default_output(text, directory=SPEECH)
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"reading {len(text)} characters as {voice}")
    try:
        result = tts.synthesize(
            VENV_PY, entry_path(entry), text=text, voice=voice, out=target, seed=seed
        )
    except tts.SynthesisFailed as exc:
        log(str(exc))
        return FAIL
    return _report_result(result, json_output=json_output)


def video(
    prompt: str,
    out: str = "",
    size: str = "",
    frames: int = 0,
    seed: int = -1,
    model: str = "",
    json_output: bool = False,
) -> int:
    """Render one clip with LTX-2.5. Minutes, not seconds."""
    from . import video as runtime

    if seed < 0:
        seed = _random_seed()
    width, height = parse_size(size, default=(runtime.GATE_WIDTH, runtime.GATE_HEIGHT))
    entry = _one_shot_entry("video", model)
    if entry is None:
        return FAIL
    if _refuse_while_serving("video"):
        return FAIL

    target = Path(out) if out else runtime.default_output(prompt, seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    log(
        f"{width}x{height}, {'auto duration' if frames <= 0 else f'{frames} frames'} "
        f"— a 480p clip is ~4 minutes on this class of Mac"
    )
    try:
        result = runtime.clip(
            VENV_PY,
            entry_path(entry),
            prompt=prompt,
            out=target,
            width=width,
            height=height,
            frames=max(0, frames),
            frame_rate=runtime.DEFAULT_FRAME_RATE,
            seed=seed,
        )
    except runtime.ClipFailed as exc:
        log(str(exc))
        return FAIL
    return _report_result(result, json_output=json_output)


def _one_shot_entry(kind: str, name: str) -> ModelEntry | None:
    """The model a one-shot command should run: named, else its kind's default.

    Refusing rather than guessing is the point: with two image models pulled, a
    command that picks one silently renders with weights the user did not choose,
    and the only symptom is a picture they did not ask for.
    """
    entry = kinds.pick(with_disk(), kind, name)
    if entry is None:
        named = f"no {kind} model named {name}" if name else f"no {kind} model chosen"
        log(f"{named} — run: mlxshard use <{kind}-model>")
        return None
    if not entry.verified:
        log(
            f"{entry.name} is not verified (failed: "
            f"{', '.join(entry.failed_gates())}) — run: mlxshard test {entry.name}"
        )
        return None
    return entry


def _refuse_while_serving(what: str) -> bool:
    """True when an LLM is resident, which a one-shot run cannot co-fit with.

    This refuses rather than stopping the server: an `image` call is one prompt,
    and killing a resident model under a working session is the failure the
    `use`-time auto-stop exists to avoid. Measured: a 5.52 GiB image peak plus a
    resident 12+ GiB LLM does not fit a 24 GB Mac, though each fits alone.

    Liveness is `live_ranks`, not a health probe: the endpoint answers 404 on a
    server that is up, and 503 on a sharded pair whose peer is down, so a health
    check sees "not serving" on a machine holding 12 GiB of resident weights.

    The wording distinguishes the two states, because they need different actions.
    A health-503 pair is *not* serving -- nothing answers -- but its rank 0 still
    holds gigabytes in Metal (measured: 8.7 GiB physical footprint on an idle
    half-pair), which is exactly the memory the one-shot run needs. Saying "a model
    is serving" there sends the caller looking for a server that is not running.
    """
    shell = Shell()
    local, peer = pair.live_ranks(CLUSTER_DEFAULT, shell=shell)
    if not (local or peer):
        return False
    if pair.status(CLUSTER_DEFAULT, shell=shell)[0]:
        log(f"a model is serving; stop it first ({what} does not co-fit with it): mlxshard stop")
    else:
        log(f"a stopped pair still holds memory ({what} does not co-fit with it): mlxshard stop")
    return True


def _report_result(result: dict, *, json_output: bool) -> int:
    """Print the child's payload, or one line naming what it wrote."""
    if json_output:
        print(json.dumps(result))
        return OK
    size = human_size(int(result.get("bytes") or 0))
    seconds = result.get("seconds")
    print(f"{result.get('path')}  ({size}" + (f", {seconds}s" if seconds else "") + ")")
    return OK


def parse_size(size: str, *, default: tuple[int, int]) -> tuple[int, int]:
    """`WxH` to a pair; a malformed value falls back to the kind's default.

    Falling back rather than raising because the size is a preference, and the
    child's own grid check is what refuses a canvas the model cannot render.
    """
    match = re.fullmatch(r"\s*(?P<w>\d{2,5})\s*[xX]\s*(?P<h>\d{2,5})\s*", size or "")
    if not match:
        return default
    return int(match["w"]), int(match["h"])


def _random_seed() -> int:
    """A seed the user can reproduce by reading the printed path."""
    import secrets

    return secrets.randbelow(2**31)
