"""Finding models that newly work on this pair.

`mlxshard list` answers "what is on disk"; nothing answered "what exists that
this pair could serve now". That question needs three facts per candidate, and
each is cheap only if asked the right way:

* **size** — from the Hub's own file listing. A repo that publishes quant tiers
  has no root `config.json`, so the architecture lives in `<tier>/config.json`.
* **architecture** — mlx-lm's module list, so a name the Hub reports as
  `text-generation` can still be one mlx-lm cannot load.
* **fitness** — whether the architecture implements `pipeline()` (45.3 tok/s
  measured) or has to fit on one Mac (11.3 tok/s), against the 17.76 GiB ceiling.

The HuggingFace API is queried on **every run**: the whole point is to see repos
that did not exist at the last run, so a cached answer is the one thing that
would defeat it. A Hub failure propagates — an empty list would read as "nothing
new", which is exactly the wrong conclusion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import VENV_PY, capability_table, model_type_in
from .formatting import filled, human_size
from .pair import SHARD_RANK_BUDGET, SINGLE_RANK_BUDGET

#: This Mac's Metal ceiling in GiB, measured, and the reference `classify` sizes
#: models against when the caller knows nothing better.
DEFAULT_WORKING_SET_GIB = 17.76

#: Quant tiers a repo may publish instead of a root `config.json`. Ordered by
#: what this pair actually runs: 4-bit first, then the larger variants.
TIERS = ("mlx-4bit", "mlx-8bit", "bf16", "4bit", "8bit")

#: CLI sort name -> Hub `sort` value. `recent` is `lastModified`, which is what
#: makes "what appeared since yesterday" work at all.
SORTS = {"downloads": "downloads", "recent": "lastModified"}

#: Verdict order for display: what this pair can pipeline is the interesting
#: answer, so it comes first.
VERDICT_ORDER = ("pipeline", "single", "not-feasible", "too-big", "unknown")

_BYTES_PER_GIB = 2**30


def architecture_table(python: Path | str = VENV_PY) -> dict[str, dict]:
    """Every mlx-lm architecture's `{found, pipeline, shard}`, in ONE child.

    `config.capability_table` owns the detection: both MRO walks are there, so
    there is no second implementation to drift. This only renames its fields into
    the vocabulary a catalog row uses.

    The whole table costs one subprocess (1.2 s for 136 architectures). Asking
    per model would cost 1.17 s each, which is why a 40-row catalog was not
    affordable before.
    """
    return {
        name: {
            "found": bool(facts.get("found")),
            "pipeline": bool(facts.get("has_pipeline")),
            "shard": bool(facts.get("shard_owner")),
        }
        for name, facts in capability_table(Path(python)).items()
    }


def classify(
    catalog_row: dict, table: dict[str, dict], working_set_gib: float = DEFAULT_WORKING_SET_GIB
) -> str:
    """Which serving mode a catalog row is good for, from table facts alone.

    Pure and table-driven, so it is unit-tested without a Hub call or a model:

    * ``unknown`` — mlx-lm has no module for the architecture, or the repo
      publishes no readable config. Never guessed from the repo name; a name
      lookup is what `packed.py` had to abandon.
    * ``single`` — the weights fit this Mac with KV headroom, which is the
      fastest configuration measured (11.3 tok/s here against 9.75 sharded).
    * ``pipeline`` — too large for one Mac, but the architecture implements
      `pipeline()` (45.3 tok/s measured against 12.1 for tensor parallelism).
    * ``too-big`` — too large for one Mac and no `pipeline()`. Tensor sharding
      may still load it, but at 12.1 tok/s it is not a configuration this pair
      serves, so it is reported as unusable rather than recommended.
    """
    facts = table.get(catalog_row.get("model_type") or "", {})
    if not facts.get("found"):
        return "unknown"
    size_gib = float(catalog_row.get("size_gb") or 0.0)
    if size_gib <= 0:
        return "unknown"
    if size_gib <= working_set_gib * SINGLE_RANK_BUDGET:
        return "single"
    if not facts.get("pipeline"):
        return "too-big"
    # A pipeline split puts roughly half the weights on each rank, and the
    # measured per-rank capacity is 0.55 of the working set. Above that the
    # model cannot run here at any rank count this pair provides -- Kimi-K2.5
    # is 657 GB, so `pipeline()` is true and irrelevant.
    if size_gib / 2 <= working_set_gib * SHARD_RANK_BUDGET:
        return "pipeline"
    return "not-feasible"


def fetch_catalog(
    *,
    sort: str = "downloads",
    limit: int = 40,
    since: str | None = None,
    pipeline_tag: str = "text-generation",
) -> list[dict]:
    """Live MLX catalog from the Hub, newest answer every call.

    Returns `{id, downloads, last_modified, size_gb, model_type, pipeline,
    shard, verdict}` per repo, most-downloaded first unless `sort` says
    otherwise. `since` (YYYY-MM-DD) drops repos last modified earlier, which is
    how "what appeared since yesterday" is answered without a stored baseline.

    A Hub error propagates: returning [] on failure would report "nothing new".
    """
    from huggingface_hub import HfApi

    hub_sort = SORTS.get(sort)
    if hub_sort is None:
        raise ValueError(f"unknown sort {sort!r}; expected one of {sorted(SORTS)}")
    hub = HfApi()
    listed = hub.list_models(
        filter="mlx",
        pipeline_tag=pipeline_tag,
        sort=hub_sort,
        limit=limit,
        expand=["lastModified", "downloads"],
    )
    wanted = [info for info in listed if not since or _iso_date(info.last_modified) >= since]
    facts = architecture_table(VENV_PY)
    # One Hub call per row (the batch endpoint omits file sizes), so a 40-row
    # catalog is ~5 s of silence. Report progress on stderr, matching log(), so
    # stdout stays pipeable and --json is unaffected.
    rows: list[dict] = []
    total = len(wanted)
    for index, info in enumerate(wanted, start=1):
        _progress(index, total, info.id)
        rows.append(_catalog_row(hub, info, facts))
    _clear_progress()
    return rows


def _progress(index: int, total: int, label: str) -> None:
    """A one-line counter on stderr, overwritten in place.

    Carriage return only when stderr is a terminal: piped or redirected this
    would write one long line, so there it emits nothing (the table is the
    output) rather than control characters.

    `\\x1b[K` clears to end of line, so a shorter label cannot leave trailing
    characters from a longer previous one.
    """
    if not sys.stderr.isatty():
        return
    width = len(str(total))
    print(
        f"\r  [{index:>{width}}/{total}] {label[:60]:<60}\x1b[K",
        end="",
        file=sys.stderr,
        flush=True,
    )


def _clear_progress() -> None:
    """Erase the progress line once the work is done.

    The counter is transient state, not output: leaving `[40/40] done` above the
    table makes it look like a result, and it scrolls into any log that captured
    the run.
    """
    if sys.stderr.isatty():
        print("\r\x1b[K", end="", file=sys.stderr, flush=True)


def _catalog_row(hub, listed, facts: dict[str, dict]) -> dict:
    """One catalog row: the listed entry plus the size and config it lacks.

    `list_models` cannot return file sizes (the Hub omits `siblings[].size` from
    that endpoint), so the per-repo call `files_metadata=True` is unavoidable.
    It also carries `config`, which saves a second request for the common case.
    """
    info = hub.model_info(listed.id, files_metadata=True)
    model_type, tier = _resolve_architecture(info)
    row = {
        "id": info.id,
        "downloads": int(info.downloads or 0),
        "last_modified": _iso_date(info.last_modified),
        "size_gb": _size_gib(info, tier),
        "model_type": model_type,
        "pipeline": bool(facts.get(model_type, {}).get("pipeline")),
        "shard": bool(facts.get(model_type, {}).get("shard")),
    }
    row["verdict"] = classify(row, facts)
    return row


def _size_gib(info, tier: str = "") -> float:
    """Bytes as GiB, so it compares with `working_set_gib`.

    A tiered repo holds several complete weight sets (`bf16/`, `mlx-4bit/`,
    `mlx-8bit/`), and summing all of them reports 3x the real cost — the same
    duplicate-set fault `models.select_files` fixes for pulls. So when a tier was
    selected, only that subtree is counted.
    """
    prefix = f"{tier}/" if tier else ""
    files = [
        s for s in (info.siblings or ()) if str(getattr(s, "rfilename", "")).startswith(prefix)
    ]
    total = sum(int(getattr(s, "size", 0) or 0) for s in files)
    # A repo with no tier and multiple quant formats (GGUF + several
    # safetensors shard-sets) sums every variant into one meaningless number --
    # 239 GB for a 27B model. Flag it, so the verdict is not read as a real size.
    formats = {str(getattr(s, "rfilename", "")).rsplit(".", 1)[-1].lower() for s in files}
    if not tier and {"gguf", "safetensors"} <= formats:
        return 0.0
    return round(total / _BYTES_PER_GIB, 2)


def _iso_date(stamp) -> str:
    """`YYYY-MM-DD` from a Hub timestamp, or "" when it reports none.

    The Hub omitted `lastModified` for the most-downloaded MLX repos until
    `expand=["lastModified"]` was passed, so an empty value is a real state; it
    sorts below every `--since` date rather than claiming to be recent.
    """
    if stamp is None:
        return ""
    return stamp.date().isoformat() if hasattr(stamp, "date") else str(stamp)[:10]


def _resolve_architecture(info) -> tuple[str, str]:
    """`(model_type, tier)` for a repo, `("", "")` when no config is readable.

    The root config is authoritative. Only when it is absent is a quant tier
    tried, and only tiers whose `config.json` the Hub's own file listing shows —
    a blind five-request fan-out would pay a round trip per absent tier for every
    repo that publishes no tiers at all, which is most of them.

    Never guessed from the repo name: a name lookup is what `packed.py` had to
    abandon after a rename sent a model to a runtime that could not load it.
    """
    root = model_type_in(info.config or {})
    if root:
        return root, ""
    present = {str(getattr(sibling, "rfilename", "")) for sibling in (info.siblings or ())}
    for tier in TIERS:
        path = f"{tier}/config.json"
        if path in present:
            model_type = model_type_in(_remote_config(info.id, path))
            if model_type:
                return model_type, tier
    return "", ""


def _remote_config(repo: str, path: str) -> dict:
    """One JSON file from a Hub repo, or {} when it is not there.

    The absence of a tier is the normal case, so a missing file is an empty
    answer rather than an error. Every other failure — auth, network, a file that
    is not JSON — propagates: those are what must not be mistaken for "no model".
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        local = hf_hub_download(repo, path)
        blob = json.loads(Path(local).read_text())
    except EntryNotFoundError:
        return {}
    return blob if isinstance(blob, dict) else {}


def render(rows: list[dict], *, style: str = "table") -> str:
    """The catalog as the user reads it: a table, or the raw rows as JSON.

    Takes a style name rather than a boolean mode: `--json` is a CLI spelling of
    one choice among several that could exist (a `csv` would slot in here), and a
    bool argument would have to be renamed at the first second format.
    """
    if style == "json":
        return json.dumps(rows, indent=2)
    if style != "table":
        raise ValueError(f"unknown style {style!r}; expected 'table' or 'json'")
    return catalog_table(rows)


def catalog_table(rows: list[dict], *, show_unfeasible: bool = False) -> str:
    """MODEL / SIZE / ARCH / PIPELINE / VERDICT, pipelinable models first.

    `not-feasible` rows are dropped by default: they cannot run on this pair at
    any quantization, so listing them is noise. `too-big` rows stay, because
    they are the ones `task quant:convert` can rescue.
    """
    if not show_unfeasible:
        rows = [row for row in rows if row["verdict"] != "not-feasible"]
    ordered = sorted(rows, key=lambda row: (VERDICT_ORDER.index(row["verdict"]), -row["downloads"]))
    body = [
        (
            row["id"],
            # 0 means "unknown", not "empty": a repo with several quant formats has
            # no single size, and "0 B" would read like a broken upload.
            human_size(int(row["size_gb"] * _BYTES_PER_GIB)) if row["size_gb"] else "multiple",
            row["model_type"] or "?",
            "yes" if row["pipeline"] else "-",
            row["verdict"],
        )
        for row in ordered
    ]
    return filled(("MODEL", "SIZE", "ARCH", "PIPELINE", "VERDICT"), body)
