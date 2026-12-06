"""What kind of model this is, and which gates prove it works.

`ModelEntry.kind` is one of `llm`, `image`, `tts`, `video`. It is persisted rather
than inferred at read time because three decisions key off it:

* **which gates prove it** — an image model is proven by generating at two
  resolutions, an LLM by loading, generating, calling a tool, holding a realistic
  prompt and fitting the memory budget. One module-level gate tuple made an image
  entry unverifiable forever: `record_gates` folded only the LLM names, so `512` /
  `1024` were dropped on write and `use` refused the model.
* **which table `list` prints it in** — the text table's ARCH / LAYERS columns are
  meaningless for a diffusion checkpoint.
* **what `use` / `test` do** — `pair.start` is an LLM launcher with no path that
  loads mflux, Libra or LTX, so a non-LLM `use` records a default and prints the
  command that actually runs it.

This module is a leaf: it imports nothing from the package at module scope except
`formatting`, because `config` imports it for `GATES_BY_KIND`. The runtime
predicates are imported inside `kind_of_path`, the only function that needs them.
"""

from __future__ import annotations

import re
from pathlib import Path

from .formatting import human_age, size_text

#: Every value `ModelEntry.kind` may hold, in the order `list` prints sections.
KINDS = ("llm", "image", "tts", "video")

#: A missing or unrecognised kind is an LLM. That default *is* the migration for
#: entries written before the field existed — there was nothing else then.
DEFAULT_KIND = "llm"

#: Gates per kind, keyed by the failure each one caught.
#:
#: The image names are resolutions, so `show` records *which* sizes were proven and
#: `list` prints them without a second field. A test pins them equal to
#: `image.SIZES` rather than importing that module here.
GATES_BY_KIND: dict[str, tuple[str, ...]] = {
    "llm": ("load", "generate", "tools", "context", "memory"),
    "image": ("512", "1024"),
    "tts": ("load", "speech"),
    "video": ("load", "clip"),
}

#: Human name of each runtime, as the `list` column shows it.
RUNTIME_BY_KIND = {"llm": "mlx-lm", "image": "mflux", "tts": "libra", "video": "ltx"}

#: What to run instead, printed by `use` for a kind that has no server.
RUN_HINT = {
    "image": 'mlxshard image "<prompt>"',
    "tts": 'mlxshard say "<text>"',
    "video": 'mlxshard video "<prompt>"',
}

#: Fixed inputs for the one-shot gates: results stay comparable between runs.
GATE_PROMPT = "a red ceramic cup on a wooden table"
GATE_SPEECH = "The quick brown fox jumps over the lazy dog."
GATE_SEED = 7

#: Filename slug length. Long prompts are common; a 300-character filename is not.
SLUG_MAX = 40


def gates_for(kind: str) -> tuple[str, ...]:
    """The gates a model of this kind must pass. Unknown kinds are LLMs."""
    return GATES_BY_KIND.get(normalize(kind), GATES_BY_KIND[DEFAULT_KIND])


def normalize(kind: object) -> str:
    """A stored kind as one of `KINDS`; anything else reads as an LLM."""
    cleaned = str(kind or "").strip().lower()
    return cleaned if cleaned in GATES_BY_KIND else DEFAULT_KIND


def runtime_for(kind: str) -> str:
    """The runtime that loads this kind, as `list` names it."""
    return RUNTIME_BY_KIND[normalize(kind)]


def run_hint(kind: str) -> str:
    """The command that actually runs this kind, for `use` to print."""
    return RUN_HINT.get(normalize(kind), RUN_HINT["image"])


def resolutions(entry) -> str:
    """Proven resolutions from the gate names, `-` when the kind has none.

    Image gates *are* their resolutions, so the column costs no storage. A voice
    or video model's gates (`load`, `speech`, `clip`) say nothing about a canvas,
    and inventing one would claim something no gate checked.
    """
    sizes = [gate for gate in gates_for(entry.kind) if gate.isdigit()]
    return ", ".join(sizes) if sizes else "-"


def table_rows(models: dict, sizes: dict[str, int | None]) -> dict[str, list[tuple[str, ...]]]:
    """Rows for the per-kind tables, grouped by kind, LLMs excluded.

    Columns are NAME SIZE RUNTIME RESOLUTIONS VERIFIED MODIFIED. A kind with no
    models is absent from the result, so `list` omits its table entirely. A size
    of None (the entry's name resolves nowhere) prints as "unknown" instead of
    aborting the whole table.
    """
    grouped: dict[str, list[tuple[str, ...]]] = {}
    for entry in models.values():
        kind = normalize(entry.kind)
        if kind == DEFAULT_KIND:
            continue
        grouped.setdefault(kind, []).append(
            (
                entry.name,
                size_text(sizes.get(entry.name)),
                runtime_for(kind),
                resolutions(entry),
                "yes" if entry.verified else "no",
                human_age(entry.verified_at) if entry.verified else "Never",
            )
        )
    return grouped


def kind_of_path(path: str | Path) -> str:
    """The runtime kind that owns this directory, decided by its artifacts.

    Ordered so the fallback is the LLM: each of the other three runtimes writes a
    file an mlx-lm checkpoint does not have. Detection is by artifact and never by
    name — `packed.py` abandoned name-matching because a rename silently sent a
    model to a runtime that could not load it.
    """
    from . import image, tts, video

    if image.is_image(path):
        return "image"
    if tts.is_tts(path):
        return "tts"
    if video.is_video(path):
        return "video"
    return DEFAULT_KIND


def runtime(kind: str):
    """The module that loads this kind, or None for an LLM.

    One lookup keyed by the kind, so `test`, `use` and `list` cannot disagree
    about which runtime a `tts` entry belongs to.
    """
    from . import image, tts, video

    return {"image": image, "tts": tts, "video": video}.get(normalize(kind))


def test_entry(entry, *, python: str, directory: str | Path) -> dict[str, bool]:
    """Run a non-LLM model's own gates. Returns gate -> passed.

    Raises ValueError for an LLM entry: its gates are the five in `models.py`,
    and silently returning an empty dict there would read as "all not run".
    """
    module = runtime(entry.kind)
    if module is None:
        raise ValueError("LLM entries are proven by models.test_model, not here")
    return module.test_gates(_weights(entry), python, directory=directory)


def gate_dir() -> Path:
    """Where gate artifacts land, so a failure leaves its evidence on disk."""
    from .config import PICTURES

    return PICTURES / "gates"


def _weights(entry) -> str:
    """Weights directory for an entry, its recorded path first."""
    from .config import entry_path

    return entry_path(entry)


def is_model_dir(path: str | Path) -> bool:
    """True when this directory is a model of any kind, not debris.

    An mlx-lm checkpoint always has a `config.json`; an mflux pack has
    `model_index.json` and an LTX pack `split_model.json` instead.
    """
    return (Path(path) / "config.json").is_file() or kind_of_path(path) != DEFAULT_KIND


def pick(models: dict, kind: str, name: str = "", *, verified: bool = False) -> object | None:
    """The entry to run: named, else the kind's default, else the only one.

    Returning None rather than raising keeps the caller's message about *how* to
    choose, which is the part a user needs.

    The default branch checks the entry's KIND. Measured: with `defaults.json`
    naming an image entry, `pick(models, "llm")` returned it — `defaults.json` is
    hand-editable, so that was a real path to serving a diffusion checkpoint as
    an LLM. A default of another kind (or one that no longer exists) falls
    through to the only-one rule instead of being served.

    `verified` is opt-in because the two callers ask different questions. `serve`
    starts a long-lived server, so an unverified default must lose to the one
    verified model (the supervisor learned this after an idle eviction served the
    alphabetical model). The one-shot runtimes already had their own post-pick
    message — `media._one_shot_entry` says "X is not verified (failed: …)", which
    is more specific than the "no {kind} model chosen" that filtering here would
    leave — so they pass the default `False`. The named branch ignores the flag:
    naming a model is an explicit choice, and its caller keeps the kind check.
    """
    wanted = normalize(kind)
    if name:
        entry = models.get(name)
        return entry if entry is not None and normalize(entry.kind) == wanted else None

    def usable(entry) -> bool:
        return normalize(entry.kind) == wanted and (not verified or entry.verified)

    default = default_name(wanted)
    if default and default in models and usable(models[default]):
        return models[default]
    same = [m for m in models.values() if usable(m)]
    return same[0] if len(same) == 1 else None


def slug(text: str, *, fallback: str) -> str:
    """A filename-safe stem: ASCII lowercase, runs of other characters as `-`.

    Shared by all three one-shot runtimes so a `say` and an `image` of the same
    prompt produce the same stem, instead of two slightly different slug rules
    drifting apart in separate files.
    """
    folded = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return folded[:SLUG_MAX].strip("-") or fallback


def default_name(kind: str) -> str:
    """Registry-wide default model of one kind, or "".

    Read from `defaults.json` next to the registry. `use` writes it, and the
    one-shot commands read it, so `mlxshard image "x"` keeps using the model the
    user chose instead of guessing again on every invocation.
    """
    from .config import DEFAULTS
    from .store import read_json

    blob = read_json(DEFAULTS, {})
    if not isinstance(blob, dict):
        return ""
    return str(blob.get(normalize(kind)) or "")


def default_choice(kind: str) -> tuple[str, int | None]:
    """The recorded `(mode, context)` for one kind, or `("", None)` when absent.

    Read from the SIBLING keys `set_default` writes (`llm_mode`, `llm_context`).
    They are siblings, not a nested object, because `defaults.json` is a flat
    `{kind: name}` map and `default_name` does `str(blob.get(kind))` — an object
    there renders as `"{'name': 'Foo', ...}"` and every reader of the default
    breaks. Keys are per-kind rather than global so a vision model's window can
    never apply to the LLM.

    `("", None)` is the honest answer for a file written before this existed: the
    supervisor then resolves the mode and the window exactly as it did before.
    """
    from .config import DEFAULTS
    from .store import read_json

    blob = read_json(DEFAULTS, {})
    if not isinstance(blob, dict):
        return ("", None)
    key = normalize(kind)
    mode = str(blob.get(f"{key}_mode") or "")
    try:
        context = int(blob[f"{key}_context"])
    except (KeyError, TypeError, ValueError):
        context = None
    return (mode, context if context is not None and context > 0 else None)


def set_default(kind: str, name: str, *, mode: str = "", context: int | None = None) -> bool:
    """Persist the default model of one kind. False when the file cannot be read.

    A damaged defaults file is repaired rather than fatal: it holds preferences,
    not evidence, and refusing to record one leaves `use` unable to say what it
    just made the default.

    `mode` and `context` are the decision `use` made about HOW to serve it, and
    they are recorded alongside the name as sibling keys so the supervisor —
    which reads this file for *which* model to load — can honour them instead of
    discarding them. Both default to empty, so every existing caller is unchanged
    and an old file keeps reading as `("", None)`. The name key stays a plain
    string: `default_name` depends on that.
    """
    from .config import DEFAULTS
    from .store import update_json

    def set_kind(current):
        blob = current if isinstance(current, dict) else {}
        key = normalize(kind)
        blob[key] = name
        # Sibling keys, never an object under `key`: see `default_choice`.
        if mode:
            blob[f"{key}_mode"] = mode
        else:
            blob.pop(f"{key}_mode", None)
        if context:
            blob[f"{key}_context"] = context
        else:
            blob.pop(f"{key}_context", None)
        return blob

    try:
        DEFAULTS.parent.mkdir(parents=True, exist_ok=True)
        update_json(DEFAULTS, set_kind, default={})
    except OSError:
        return False
    return True


# --------------------------------------------------------------------------
# Artifacts the tool env can check without the serving interpreter's libraries
# --------------------------------------------------------------------------


def is_png(path: str | Path) -> bool:
    """An 8-byte PNG signature. The child also opens it with PIL and checks the
    size, because PIL exists only in the serving interpreter; this is the cheap
    check the tool env can make on the file that came back."""
    try:
        return Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    except OSError:
        return False


def is_wav(path: str | Path) -> bool:
    """A RIFF/WAVE header with a payload past the 44-byte header."""
    try:
        blob = Path(path).read_bytes()
    except OSError:
        return False
    return len(blob) > 44 and blob[:4] == b"RIFF" and blob[8:12] == b"WAVE"


def is_mp4(path: str | Path) -> bool:
    """An ISO base-media `ftyp` box, which is what an mp4 starts with."""
    try:
        blob = Path(path).read_bytes()[:12]
    except OSError:
        return False
    return len(blob) == 12 and blob[4:8] == b"ftyp"
