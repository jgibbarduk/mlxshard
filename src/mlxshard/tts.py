"""Libra-TTS: text in, 24 kHz speech out, as a fourth runtime.

Same shape as `image.py` — a predicate on the artifacts, an argv builder that is
pure, and a sentinel-parsed subprocess — because the same two facts hold:

* **The tool env has none of it.** `libra_tts` needs MLX, numpy, soundfile and
  tokenizers; `mlxshard --help` must keep working on a bare interpreter, so every
  import of it happens inside the child.
* **One process per request.** Loading the 0.3B talker plus its codec decoder
  costs ~2.0 GB and a few seconds; there is no resident server to keep it warm,
  and a one-shot `say` is the whole interface.

The pack is `Ekam/Libra-TTS` (~1 GB: `model.safetensors` + `codec.safetensors` +
`config.json` + `tokenizer.json` + `frontend/*`). Detection reads `config.json`'s
`model_type`, which the pack sets to `libra-tts` — the file name alone is not
enough, because an mlx-lm checkpoint has a `config.json` too.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from . import kinds
from .proc import RESULT_PREFIX, parse_result, with_sentinel

#: Registry discriminator and `ModelEntry.kind` value.
TTS_KIND = "tts"

#: The pack's own `model_type`, which is what `is_tts` keys off.
_MODEL_TYPE = "libra-tts"

#: The eight voices the pack ships. Named here so `--voice` can refuse a typo
#: in the tool env, before a 2 GB load, with the list in the message.
VOICES = ("nina", "sofia", "aliya", "maya", "omar", "jon", "bob", "sam")

DEFAULT_VOICE = "nina"

#: stderr lines carried by `SynthesisFailed`: enough for a real traceback.
_STDERR_TAIL = 40

_CHILD_BODY = r"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from libra_tts import LibraTTS

def main() -> None:
    # argv[1], never source text: an apostrophe in the prompt would end an
    # f-string literal and json round-trips tabs, quotes and em-dashes.
    payload = json.loads(sys.argv[1])

    started = time.perf_counter()
    tts = LibraTTS(model=payload["model_path"], backend="mlx")
    loaded = time.perf_counter()
    audio = tts.synthesize(
        payload["text"], voice=payload["voice"], seed=payload["seed"],
    )
    tts.save(payload["out"], audio)
    seconds = time.perf_counter() - started

    # Read the file back rather than trusting the call: `soundfile` is the same
    # library that wrote it, so a header-only or truncated file is caught here
    # instead of being reported as success by the parent, which cannot decode it.
    import soundfile as sf
    info = sf.info(payload["out"])
    peak_gib = mx.get_peak_memory() / 2**30
    print(RESULT_PREFIX + json.dumps({
        "path": str(Path(payload["out"]).resolve()),
        "bytes": Path(payload["out"]).stat().st_size,
        "frames": int(info.frames),
        "sample_rate": int(info.samplerate),
        "audio_seconds": round(info.frames / info.samplerate, 2),
        "load_seconds": round(loaded - started, 2),
        "seconds": round(seconds, 2),
        "peak_gib": round(peak_gib, 2),
    }), flush=True)


main()
"""

_CHILD = with_sentinel(_CHILD_BODY)


class SynthesisFailed(RuntimeError):
    """The child exited without a usable result line.

    Carries the tail of stderr: the interesting part of a Libra failure is a
    traceback about a missing frontend file or an MLX dtype, and a bare exit code
    throws all of it away.
    """

    def __init__(self, returncode: int, stderr: str) -> None:
        lines = (stderr or "").strip().splitlines()[-_STDERR_TAIL:]
        self.returncode = returncode
        self.stderr_tail = "\n".join(lines)
        if returncode != 0:
            reason = f"exit {returncode}"
        else:
            reason = "exit 0 with no " + RESULT_PREFIX.strip() + " line on stdout"
        super().__init__(f"speech synthesis failed ({reason}):\n{self.stderr_tail}")


def is_tts(model_path: str | os.PathLike) -> bool:
    """True when this directory holds a Libra-TTS pack.

    Decided by the pack's own `model_type`, not by the directory name and not by
    the presence of `config.json` — every mlx-lm checkpoint has one of those.
    """
    try:
        blob = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(blob, dict) and str(blob.get("model_type") or "") == _MODEL_TYPE


def is_tts_files(paths, blob: object = None) -> bool:
    """`is_tts` for a repo that has not been downloaded yet.

    `pull` needs the decision before bytes move, and the tree listing carries no
    file contents; the caller passes the small `config.json` payload it already
    fetched for `_repo_kind`. The weight filenames are the fallback signal, since
    `model.safetensors` + `codec.safetensors` + `frontend/` is this pack's layout.
    """
    names = {str(p) for p in paths}
    if isinstance(blob, dict) and str(blob.get("model_type") or "") == _MODEL_TYPE:
        return True
    return "codec.safetensors" in names and any(n.startswith("frontend/") for n in names)


def synthesize_argv(
    python: str | os.PathLike,
    model_path: str | os.PathLike,
    *,
    text: str,
    voice: str,
    out: str | os.PathLike,
    seed: int,
) -> list[str]:
    """The `python -c` argv that reads one text in a fresh process.

    Pure, so the payload can be inspected without loading the pack.
    """
    payload = {
        "model_path": str(model_path),
        "text": text,
        "voice": voice,
        "out": str(out),
        "seed": seed,
    }
    return [str(python), "-c", _CHILD, json.dumps(payload)]


def default_output(text: str, *, directory: str | os.PathLike) -> Path:
    """`<directory>/<slug>.wav`.

    No seed in the name: a re-read of the same sentence replaces the last one,
    which is what a user expects from `say`. Voice is in the name instead, so two
    voices of one line can coexist and a comparison is a diff of two files.
    """
    stem = kinds.slug(text, fallback="speech")
    return Path(directory) / f"{stem}.wav"


def synthesize(
    python: str | os.PathLike,
    model_path: str | os.PathLike,
    *,
    text: str,
    voice: str,
    out: str | os.PathLike,
    seed: int,
) -> dict:
    """Speak one text and return the child's payload."""
    argv = synthesize_argv(python, model_path, text=text, voice=voice, out=out, seed=seed)
    completed = subprocess.run(argv, capture_output=True, text=True)
    result = parse_result(completed.returncode, completed.stdout)
    if result is None:
        raise SynthesisFailed(completed.returncode, completed.stderr)
    return result


def test_gates(
    model_path: str | os.PathLike, python: str | os.PathLike, *, directory: str | os.PathLike
) -> dict[str, bool]:
    """Prove the runtime loads and speaks.

    `load` and `speech` come from ONE child on purpose: separating them would load
    the pack twice to prove something the two gates already distinguish — a child
    that cannot construct `LibraTTS` fails both, and one that loads but produces an
    empty file fails only `speech`.
    """
    from .shell import log

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    out = target / f"{Path(str(model_path)).name}.wav"
    out.unlink(missing_ok=True)
    try:
        synthesize(
            python,
            model_path,
            text=kinds.GATE_SPEECH,
            voice=DEFAULT_VOICE,
            out=out,
            seed=kinds.GATE_SEED,
        )
    except SynthesisFailed as exc:
        log(f"  speech failed: {exc}")
        return {"load": False, "speech": False}
    return {"load": True, "speech": kinds.is_wav(out)}
