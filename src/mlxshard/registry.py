"""The model registry: what has been pulled, and whether it is proven usable."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .config import REGISTRY, weights_dir
from .kinds import gates_for, is_model_dir, kind_of_path, normalize
from .store import read_json, update_json


@dataclass
class ModelEntry:
    """One model known to the cluster."""

    name: str
    repo: str = ""
    #: Commit sha. Required for a real offline completeness check: with a branch
    #: name, `snapshot_download(local_files_only=True)` skips verification and
    #: returns any non-empty directory.
    revision: str = ""
    path: str = ""
    #: Which runtime owns this model: `llm`, `image`, `tts` or `video`. Decided by
    #: the artifacts on disk, never by the repo name. A missing value loads as
    #: `llm`, which is the whole migration for entries written before it existed.
    kind: str = "llm"
    gates: dict[str, str] = field(default_factory=dict)
    verified_at: float = 0.0

    @property
    def verified(self) -> bool:
        """True only when every gate *this kind* has passes."""
        return all(self.gates.get(g) == "pass" for g in gates_for(self.kind))

    def failed_gates(self) -> list[str]:
        return [g for g in gates_for(self.kind) if self.gates.get(g) != "pass"]

    def to_json(self) -> dict[str, object]:
        # `kind` must be listed here AND in `from_json`: the pair enumerates
        # fields explicitly, so a dataclass field alone is dropped on reload and a
        # pulled image model silently reverts to an LLM and routes to `pair.start`.
        return {
            "repo": self.repo,
            "revision": self.revision,
            "path": self.path,
            "kind": self.kind,
            "gates": self.gates,
            "verified_at": self.verified_at,
        }

    @classmethod
    def from_json(cls, name: str, blob: object) -> ModelEntry | None:
        if not isinstance(blob, dict):
            return None
        try:
            verified_at = float(blob.get("verified_at") or 0.0)
        except (TypeError, ValueError):
            verified_at = 0.0
        gates = blob.get("gates")
        path = str(blob.get("path") or "")
        kind = normalize(blob.get("kind"))
        if kind == "llm" and not blob.get("kind") and path:
            # Registry entries written before `kind` existed: the weights on disk
            # are the evidence, and re-deriving costs one directory probe.
            kind = kind_of_path(path)
        return cls(
            name=name,
            repo=str(blob.get("repo") or ""),
            revision=str(blob.get("revision") or ""),
            path=path,
            kind=kind,
            gates={k: str(v) for k, v in gates.items()} if isinstance(gates, dict) else {},
            verified_at=verified_at,
        )


def load_registry(path: Path = REGISTRY) -> dict[str, ModelEntry]:
    """Read the registry, tolerating a missing or damaged file.

    A corrupt registry must not block `list`/`ps`: the weights are still on disk.
    """
    raw = read_json(path, {})
    if not isinstance(raw, dict):
        return {}
    out: dict[str, ModelEntry] = {}
    for name, blob in raw.items():
        entry = ModelEntry.from_json(str(name), blob)
        if entry is not None:
            out[entry.name] = entry
    return out


def save_registry(models: dict[str, ModelEntry], path: Path = REGISTRY, *,
                  removed: Iterable[str] = ()) -> None:
    """Write the registry, merging what another process recorded meanwhile.

    Atomic replace keeps a crash from truncating the file, but it is not enough on
    its own: every writer does read-modify-write, so two concurrent `mlxshard`
    commands both load the same snapshot and the slower one's save silently reverts
    the faster one's work. Measured: two `test` runs finishing while a `pull` held
    an older snapshot left three fully-verified models recorded as "Never".

    Two merges, both because a save must not be able to undo unrelated work:

    * **Gates**, by recency rather than by writer, because "mine wins" is exactly
      the bug: the writer holding an *older* snapshot would still overwrite a newer
      pass. Each entry takes the gate map belonging to its most recent
      `verified_at`, plus gates this writer recorded that the disk copy lacks.
    * **Names**. A save used to emit only the entries it was handed, so the one
      caller that saves a *subset* (`_registry_including_disk`, persisting newly
      discovered directories) erased every model it did not discover. Names are
      therefore unioned with the disk copy, and a genuine delete says so through
      `removed`.

    Fields the caller owns (repo, revision, path, kind) are written as given --
    they are not mergeable the way a gate is.
    """
    dropped = set(removed)

    def merged(on_disk: dict[str, object]) -> dict[str, object]:
        existing = {
            name: ModelEntry.from_json(name, blob)
            for name, blob in (on_disk or {}).items()
        }
        for name, mine in models.items():
            theirs = existing.get(name)
            if theirs is None or not theirs.gates:
                continue
            if theirs.verified_at > mine.verified_at:
                # The disk copy is the more recent verdict; take it wholesale.
                mine.gates = dict(theirs.gates)
                mine.verified_at = theirs.verified_at
            else:
                # This writer is newer: keep its gates, but do not drop a gate
                # another process recorded that this snapshot predates.
                combined = dict(theirs.gates)
                combined.update(mine.gates)
                mine.gates = combined
        payload = dict(existing)
        payload.update(models)
        for name in dropped:
            payload.pop(name, None)
        return {name: entry.to_json() for name, entry in sorted(payload.items())}

    update_json(path, merged, default={})


def record_gates(entry: ModelEntry, results: dict[str, bool]) -> ModelEntry:
    """Fold gate results into an entry, refreshing `verified_at` on full pass.

    Only gates this entry's kind declares are folded. That is the fix for the
    image verdict: folding against one global tuple dropped `512`/`1024` on write,
    so an image entry could never satisfy `verified` and `use` refused it forever.
    """
    gates = dict(entry.gates)
    for gate in gates_for(entry.kind):
        if gate in results:
            gates[gate] = "pass" if results[gate] else "fail"
    entry.gates = gates
    if entry.verified:
        entry.verified_at = time.time()
    return entry


def context_window(target) -> int:
    """Window a request is actually served within, in tokens.

    `target` is a registered model name or a weights path; both are accepted
    because an entry's `path` need not be the registry-derived directory
    (`mlx pull --name`, or a model placed by hand). Reading the config from the
    wrong place silently reports the default window.

    Returns 0 when unreadable so callers can distinguish "unknown" from a real
    value rather than silently claiming a default.

    A packed LookAtMyQuant checkpoint declares a 1,048,576-token *trained* window,
    but its server refuses anything past the `--context` it was started with. The
    served number is the one clients must budget against, so that is what is
    reported; advertising the trained window makes a client plan turns the server
    rejects outright.
    """

    from . import packed

    path = weights_dir(target)
    if packed.is_packed(path):
        return packed.context_window()
    try:
        blob = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return 0
    if not isinstance(blob, dict):
        return 0
    text = blob.get("text_config")
    candidates = [
        blob.get("max_position_embeddings"),
        text.get("max_position_embeddings") if isinstance(text, dict) else None,
        text.get("model_max_length") if isinstance(text, dict) else None,
    ]
    for value in candidates:
        try:
            if value:
                return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def discover(models_dir: Path, known: dict[str, ModelEntry]) -> list[ModelEntry]:
    """Registered entries for weight directories that `known` does not cover.

    Weights pulled before the registry existed are otherwise invisible: they sit
    on disk, usable, while `list` omits them and `use` refuses them for having no
    gates.

    The repo id cannot be recovered from the directory, so it is left empty. That
    costs the offline completeness check (`verify_complete` needs a commit sha) but
    nothing else, and a later `mlx pull` of the same repo fills it in.
    """
    found: list[ModelEntry] = []
    if not models_dir.is_dir():
        return found
    for path in sorted(models_dir.iterdir()):
        if not path.is_dir() or path.name in known:
            continue
        # A model directory of any kind has at least one runtime's manifest; a
        # bare `config.json` is the mlx-lm one. Anything else is debris.
        if not is_model_dir(path):
            continue
        # HF cache naming (`mlx-community--Foo-4bit`) duplicates a real entry when a
        # symlink and its target are both present. Registering both lets `use` pick
        # the 0-byte alias.
        if "--" in path.name:
            continue
        # A DSpark drafter is published as its own repo and sits beside the model
        # it accelerates. It has a config.json like any model but cannot be
        # served, so registering it would offer `use` a model that cannot start.
        if _is_drafter(path):
            continue
        found.append(ModelEntry(name=path.name, path=str(path),
                                kind=kind_of_path(path)))
    return found


def _is_drafter(path: Path) -> bool:
    """True when this directory's manifest declares a speculative drafter."""

    try:
        manifest = json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return str(manifest.get("format", "")).startswith("inkling2-dspark")


def with_disk(models_dir: Path | None = None) -> dict[str, ModelEntry]:
    """The registry, plus any weights on disk it does not yet mention.

    Weights pulled before the registry existed were invisible: present and usable,
    but absent from `list` and refused by `use` for having no gates. Discovered
    entries are persisted, so this self-heals rather than reporting the same gap
    every time.

    Lives here rather than in `cli` because four commands plus the media commands
    each called it, and `cli` is a dispatch surface, not a place for registry
    policy.
    """
    from .config import MODELS

    known = load_registry()
    found = discover(models_dir or MODELS, known)
    if found:
        # Persist the discovered entries. A save cannot erase a name it was not
        # given -- `save_registry` unions with the disk copy -- so this stays a
        # subset write without touching anyone else's verdicts.
        save_registry({entry.name: entry for entry in found})
        for entry in found:
            known[entry.name] = entry
    return known
