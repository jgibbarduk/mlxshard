"""`mlx` — the command surface.

Mirrors ollama's basic usage (`pull`, `list`, `rm`, `run`, `ps`, `show`,
`serve`, `stop`) and adds the two things this cluster needs that ollama does
not: `test`, which proves a model works across both machines, and `use`, which
makes a proven model the one omp talks to.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from pathlib import Path
from typing import Annotated, Literal

from cyclopts import App, Parameter

from . import api, kinds, launchd, media, models as models_ops, pair
from .agentcli import ACTIONS as AGENT_ACTIONS
from .config import (
    SERVER_PATTERN,
    AGENT_PROMPT_FLOOR_TOKENS,
    CLUSTER_DEFAULT,
    DEFAULT_MODEL_ID,
    PROVIDER,
    entry_path,
    is_deletable,
    model_dir,
)
from .exits import FAIL as EXIT_FAIL, OK as EXIT_OK, USAGE as EXIT_USAGE
from .formatting import (
    column_widths,
    fill_growth,
    filled,
    human_age,
    human_duration,
    human_size,
    kind_label,
    model_report,
    ps_table,
    size_text,
    terminal_width,
)
from .omp import _hard_ceiling, omp_context_window, write_omp_entry
from .registry import (
    ModelEntry,
    context_window,
    load_registry,
    record_gates,
    save_registry,
    with_disk,
)
from .shell import Shell, log


def _cmd() -> str:
    """The name this process was invoked as: `shardly` or `mlxshard`.

    Both are one `main` under two console scripts, and every hint string below
    tells the reader what to type next. Hardcoding one name means half the users
    are told to run a command they do not have on PATH.
    """
    name = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""
    return name if name in ("shardly", "mlxshard") else "shardly"


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_pull(repo: str, name: str = "") -> int:
    """Download an MLX model here, and to the peer when one is configured."""
    from . import models as model_ops

    try:
        plan = model_ops.plan_pull(repo, name=name or "")
    except Exception as exc:  # noqa: BLE001 - any Hub failure is a user-facing error
        log(f"cannot resolve {repo}: {exc}")
        return EXIT_FAIL

    kind = _repo_kind(plan.repo, plan.revision, plan.files)

    print(f"{plan.name}  {human_size(plan.total_bytes)} to download")
    if not plan.fits:
        print(
            f"refusing: {human_size(plan.total_bytes)} needed, "
            f"{human_size(plan.free_bytes)} free (keep {human_size(model_ops.DISK_HEADROOM_BYTES)} spare)"
        )
        return EXIT_FAIL

    log("downloading to this machine")
    try:
        revision = model_ops.download(plan)
        # Offline, from the local tree: proves the bytes the pull just claimed to
        # fetch are all present, before the registry records a revision that
        # implies they are. `verify_complete` existed for this and had no caller.
        model_ops.verify_complete(
            plan.name, revision, repo=plan.repo, local_dir=model_dir(plan.name)
        )
    except Exception as exc:  # noqa: BLE001
        log(f"download failed: {exc}")
        return EXIT_FAIL

    if kind in ("packed", "drafter", "image", "tts", "video"):
        # None of these can run on the peer. A packed checkpoint has no shard()
        # and its runtime is installed here only; a drafter is a 179 MB
        # accelerator for this Mac; and the three one-shot runtimes (mflux, Libra,
        # LTX) are single-machine by construction — an image pack has no
        # `mx.distributed` anywhere, and the peer would hold 9-19 GB it can never
        # load. Downloading there would waste disk and imply a fallback that does
        # not exist.
        log(f"skipping peer: {kind} models run on this Mac only")
    elif not CLUSTER_DEFAULT.peer_configured:
        # One Mac is a complete install. Nothing about `pull` needs a second
        # machine, so a model that fits here must not fail its download because
        # a peer the user never configured is absent.
        log("skipping peer: no peer configured (set MLX_PEER to mirror weights)")
    else:
        log("downloading to peer")
        if not _pull_peer(plan):
            log("peer download failed; the model cannot be sharded until both machines have it")
            return EXIT_FAIL

    if kind == "drafter":
        # A drafter is not servable: registering it would offer `use` a model that
        # cannot start. It is discovered from its manifest by the runtime instead.
        print(f"pulled {plan.name} ({revision[:12]})")
        print(f"drafter for: {_cmd()} use <model>  (looks for {plan.name})")
        return EXIT_OK

    models = load_registry()
    entry = models.get(plan.name) or ModelEntry(name=plan.name)
    entry.repo = plan.repo
    entry.revision = revision
    entry.path = str(model_dir(plan.name))
    if kind in ("llm", "image", "tts", "video"):
        # `_repo_kind` answers "" for plain mlx-lm weights, and packed/drafter are
        # not served by `use`. Anything left is one of the four kinds.
        entry.kind = kind if kind else "llm"
    models[plan.name] = entry
    save_registry(models)
    print(f"pulled {plan.name} ({revision[:12]})")
    print(f"next: {_cmd()} test {plan.name}")
    if kind == "video":
        from . import video

        # The runtime picks Gemma 4 only from files inside the model dir, and a
        # pack without them is routed to a branch mlx-lm cannot load. Checked
        # rather than assumed: a pack that bundles its encoder needs no advice.
        if not video.resolve_gemma(str(model_dir(plan.name))):
            print(f"warning: {video.COMPANION_HINT}")
    return EXIT_OK


def _repo_kind(repo: str, revision: str, files=()) -> str:
    """What a Hub repo holds: "packed", "drafter", "image", "tts", "video", or "".

    Read from the repo's own files rather than inferred from its name: the packed
    and drafter formats declare themselves in `manifest.json`, an mflux pack in
    `model_index.json` + three component directories, a voice pack in
    `codec.safetensors` + `frontend/`, a video pack in `split_model.json`. A name
    is a convention a publisher is free to ignore, and the first two kinds already
    had to stop trusting it.

    `files` is the pull plan's tree listing, so the three cheap answers cost no
    network at all — only the packed/drafter discrimination needs a file body,
    because both formats declare themselves in the same manifest.
    """
    from . import image, tts, video

    if image.is_image_files(files):
        return "image"
    if video.is_video_files(files):
        return "video"

    fmt = _declared_format(repo, revision)
    if fmt.startswith("inkling2-dspark"):
        return "drafter"
    if fmt.startswith("inkling2-packed"):
        return "packed"
    if tts.is_tts_files(files, _repo_config(repo, revision)):
        return "tts"
    return ""


def _repo_json(repo: str, filename: str, revision: str) -> dict | None:
    """One JSON file from the Hub repo, or None when it is absent or unreadable.

    A missing file is the common case — most repos have no `manifest.json` — so it
    is an ordinary answer rather than an error. `hf_hub_download` is imported here
    rather than at module scope: it is the only Hub-touching code in this module,
    and the import costs ~200 ms.
    """
    from huggingface_hub import hf_hub_download

    try:
        return json.loads(
            Path(hf_hub_download(repo, filename, revision=revision or None)).read_text()
        )
    except Exception:  # noqa: BLE001 - a missing or malformed file is the common case
        return None


def _declared_format(repo: str, revision: str) -> str:
    """The `format` string a packed checkpoint declares in its manifest, or "".

    Both packed and drafter formats declare themselves here, which is why this one
    file body is the only network read the kind discrimination needs.
    """
    manifest = _repo_json(repo, "manifest.json", revision)
    return str(manifest.get("format") or "") if isinstance(manifest, dict) else ""


def _repo_config(repo: str, revision: str) -> dict | None:
    """The repo's `config.json`, for the voice-pack discriminator."""
    return _repo_json(repo, "config.json", revision)


def _pull_peer(plan) -> bool:
    """Download the same repo to the peer's identical path.

    The peer is a separate machine that may not have this package installed, so
    the download is expressed as an inline program rather than `-m mlxshard`.
    It uses the same allowlist as the local pull, keeping one definition of what
    a model needs.

    The program arrives on stdin (`python -`), never as an argument: it embeds a
    repo id and a path taken straight from `registry.json`, and any quoting that
    survives `json.dumps` is still unquoted once the peer's shell expands the
    command. A repo id containing `$(...)` would otherwise run on the peer. Stdin
    has no shell for it to be interpreted by, which is the same seam `image.py`
    and `tts.py` already use for their child programs.
    """
    # `plan.files` is the EXACT file list the local pull priced and chose; the
    # glob allowlist is only its fallback for when the tree listing failed. This
    # used to send the allowlist unconditionally, so the peer downloaded every
    # `*.safetensors` / `*.npz` in the repo while this Mac downloaded the subset
    # `select_files` picked -- different bytes on each machine, and for a repo
    # carrying several quantisations, more than the model needs. C3.
    from .config import MLX_ALLOW_PATTERNS

    if plan.files:
        selection = "allow_patterns=" + repr(list(plan.files))
    else:
        patterns = ", ".join(repr(pat) for pat in MLX_ALLOW_PATTERNS)
        selection = f"allow_patterns=[{patterns}]"
    program = (
        "from huggingface_hub import snapshot_download\n"
        f"snapshot_download({plan.repo!r}, revision={plan.revision or None!r},\n"
        f"                local_dir={str(model_dir(plan.name))!r},\n"
        f"                {selection})\n"
    )
    res = Shell().remote(
        f"{CLUSTER_DEFAULT.peer_python()} -",
        timeout=7200,
        stdin=program,
    )
    if res.returncode != 0:
        log(f"peer pull failed: {(res.stderr or res.stdout or '').strip()[-300:]}")
    return res.returncode == 0


def cmd_list() -> int:
    """Every known model: architecture, dense or MoE, size, whether proven, and plan.

    The architecture columns are here because dense vs MoE decides what sharding
    costs -- a 30B-A3B MoE activates ~3B parameters per token, so it keeps only
    ~0.70-0.79x of its decode when split, while a dense model is at parity.

    PLAN is what `use` would do here: one Mac, pipeline, tensor sharding, or
    unsupported. It comes from `pair.serve_plan`, the same function the launcher
    and `ps` use, so the table cannot promise a configuration the server would
    not pick. One bulk capability probe and one working-set probe serve the whole
    table; classifying per model would fork ~1.2 s per row.

    Non-LLM models get their own table instead of a row of dashes in this one:
    ARCH, LAYERS and PLAN answer "how will this shard?", which a diffusion
    checkpoint, a voice pack and a video pack never do. The kinds are printed in
    `KINDS` order, and a kind with no models prints nothing at all.
    """
    models = with_disk()
    paths = {name: _entry_dir(entry) for name, entry in models.items()}
    sizes = {name: _size_of(path) for name, path in paths.items()}
    llms = {name: m for name, m in models.items() if kinds.normalize(m.kind) == kinds.DEFAULT_KIND}
    facts = {
        name: models_ops.model_facts(paths[name]) if paths[name] is not None else None
        for name in llms
    }
    # A legacy registry entry whose name `model_dir` now refuses (a `'.'` left by
    # `pull --name .`) has no directory to plan for; leave it out of the probe so
    # one bad row cannot abort the table.
    plans = pair.serve_plans({name: m for name, m in llms.items() if paths[name] is not None})
    # One probe for the whole table. `_context_cell` reaches `context_budget` →
    # `_effective_prefill_step` → `_server_argv` once per row, and two `lsof` per
    # row would fight this function's own "one bulk probe serves the whole table"
    # rule. The scope is closed in `finally` because it must never outlive the
    # table: a frozen answer in `serve` would describe the server it replaced.
    global _PROBE_SCOPE_OPEN
    _PROBE_SCOPE.clear()
    _PROBE_SCOPE_OPEN = True
    try:
        rows = _llm_rows(llms, paths, sizes, facts, plans)
    finally:
        _PROBE_SCOPE_OPEN = False
        _PROBE_SCOPE.clear()
    grouped = kinds.table_rows(models, sizes)
    print(
        model_report(
            rows,
            [(kind_label(kind), grouped[kind]) for kind in kinds.KINDS if grouped.get(kind)],
            width=terminal_width(),
        )
    )
    return EXIT_OK


def _llm_rows(
    llms: dict[str, ModelEntry],
    paths: dict[str, Path | None],
    sizes: dict[str, int | None],
    facts: dict,
    plans: dict[str, str],
) -> list[tuple[str, ...]]:
    """One row per LLM, with SIZE and CONTEXT unknown for an unmeasurable entry."""
    return [
        (
            m.name,
            size_text(sizes.get(m.name)),
            (facts[m.name].arch if facts[m.name] else "?"),
            (facts[m.name].kind if facts[m.name] else "unknown"),
            (str(facts[m.name].layers) if facts[m.name] and facts[m.name].layers else "-"),
            plans.get(m.name, "?"),
            _context_cell(m, plans.get(m.name, "")) if paths[m.name] is not None else "-",
            "yes" if m.verified else "no",
            human_age(m.verified_at) if m.verified else "Never",
        )
        for m in llms.values()
    ]


def _context_cell(entry: ModelEntry, mode: str = "") -> str:
    """The servable window, marked when it needs a trimmed agent prompt.

    A bare number answers "how much context?" but not "will my agent fit?". The
    suffix answers the second without claiming a verdict: at ~18.1k an agent with
    its MCP servers trimmed fits a 20,679 window, and at ~31.5k it does not, so
    the honest label is about the client's configuration rather than the model.
    """
    window = servable_context(entry, mode=mode) or 0
    if not window:
        return "-"
    if window < AGENT_PROMPT_FLOOR_TOKENS:
        return f"{window} (trim agent prompt)"
    return str(window)


def cmd_discover(
    sort: str = "downloads", limit: int = 40, since: str | None = None, style: str = "table"
) -> int:
    """Models on the Hub this pair could serve now, refreshed every run.

    READ-ONLY by construction: it never writes the registry, so a candidate is a
    suggestion rather than a claim about what works. `pull` plus `test` is still
    what makes a model servable, and `discover` only says which ones are worth
    that cost.

    The Hub is queried on each invocation. A cached catalog would answer "what
    existed last time", which is the opposite of the question.
    """
    from . import discover

    try:
        rows = discover.fetch_catalog(sort=sort, limit=limit, since=since)
    except Exception as exc:  # noqa: BLE001 - a Hub failure is a user-facing error
        log(f"cannot read the HuggingFace catalog: {type(exc).__name__}: {exc}")
        return EXIT_FAIL
    print(discover.render(rows, style=style))
    return EXIT_OK


def cmd_history(db: str = "", model: str | None = None, limit: int = 40) -> int:
    """Benchmark history: per-model single-vs-shard ratios, newest run wins."""
    from . import bench_history
    from .config import BENCH_HISTORY

    path = Path(db) if db else BENCH_HISTORY
    rows = bench_history.summary(path, model=model)
    if rows:
        _print_ratio_history(rows)
        return EXIT_OK
    rows = bench_history.query(path, model=model, limit=limit)
    if not rows:
        print(f"no measurements in {path} — run: task bench:matrix")
        return EXIT_OK
    _print_run_history(rows)
    return EXIT_OK


def _print_ratio_history(rows: list[dict]) -> None:
    """Per-model single-versus-shard ratios, one row per model."""
    print(
        filled(
            ("MODEL", "KIND", "DECODE single", "DECODE shard", "ratio", "PREFILL ratio"),
            [
                (
                    r["model"],
                    r["kind"],
                    f"{r['single_decode']:.1f}" if r["single_decode"] else "-",
                    f"{r['shard_decode']:.1f}" if r["shard_decode"] else "-",
                    f"{r['decode_ratio']:.2f}x" if r["decode_ratio"] else "-",
                    f"{r['prefill_ratio']:.2f}x" if r["prefill_ratio"] else "-",
                )
                for r in rows
            ],
        )
    )
    print("\nratio > 1 favours sharding. MoE models keep ~0.7-0.8x decode.")


def _print_run_history(rows: list[dict]) -> None:
    """Raw runs, newest first, for a model with no summary yet."""
    print(
        filled(
            ("MODEL", "MODE", "CTX", "PREFILL", "DECODE", "WHEN"),
            [
                (
                    r["model"],
                    r["mode"],
                    str(r["ctx"]),
                    f"{r['prefill_s']:.2f}s" if r["prefill_s"] else "-",
                    f"{r['decode_tps']:.1f}" if r["decode_tps"] else "-",
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(r["measured_at"])),
                )
                for r in rows
            ],
        )
    )


def _served_mode(rank1_up: bool) -> str:
    """How the running server was actually started, from its own argv.

    Observed, never inferred from configuration: the whole point of the column is
    to catch a server that is NOT in the mode the plan expects (an explicit
    `--mode single` on a model that shards, or an old process predating a change).

    `MLX_RANK`/`MLX_HOSTFILE` would name the mode unambiguously but are
    environment, and macOS `ps` does not show another process's environment. The
    argv does carry the markers that matter: `--pipeline` is passed only in
    sharded mode and only for an architecture that implements it, so its presence
    is proof of pipeline. Without it, a live rank 1 distinguishes tensor sharding
    from single-Mac.

    `rank1_up` is passed in rather than probed again: `cmd_ps` already asked, and
    a second ssh to the same peer is a whole extra round trip (30 s if it is
    asleep) for an answer we hold.
    """
    argv = _server_argv()
    if not argv:
        return ""
    if "--pipeline" in argv:
        return pair.SERVE_PIPELINE
    return pair.SERVE_TENSOR if rank1_up else pair.SERVE_SINGLE


#: Column order `ps` renders, kept here because `ps_table` takes rows positionally
#: and `cmd_ps` builds them in a different module. One tuple, so the growth vector
#: and the printed table cannot disagree about a widening.
PS_COLUMNS = ("NAME", "SIZE", "CONTEXT", "SERVING", "PLAN", "STATUS")


def cmd_ps(check: bool = False) -> int:
    """What is actually running right now.

    Three states, and the middle one is the reason this is not a single table
    build: nothing running, a live process that cannot serve, and a serving pair.
    Each prints its own row, so the state is chosen once here and the row is built
    in `_ps_row`.
    """
    shell = Shell()
    rank0_up, rank1_up = pair.status(CLUSTER_DEFAULT, shell)
    # `rank0_up` is HTTP health, and a sharded pair reports 503 while rank 1 is
    # absent -- MLX answers health from rank 0 but cannot serve alone. So a live
    # rank 0 with a dead rank 1 used to print "no model running", which reads as
    # "you never started one" when the truth is "it half-collapsed". A live
    # process is the thing to report, not the health endpoint's opinion.
    alive = pair.live_ranks(CLUSTER_DEFAULT, shell)
    if not rank0_up and not rank1_up and not any(alive):
        print(ps_table([]))
        return EXIT_OK
    if not rank0_up:
        row = _ps_row(rank0_up, rank1_up, alive, check=False)
        print(ps_table([row], growth=_ps_growth([row])))
        return EXIT_OK
    row = _ps_row(rank0_up, rank1_up, alive, check=check)
    print(ps_table([row], growth=_ps_growth([row])))
    _note_plan_mismatch(row[3] if row[3] != "-" else "", row[4] if row[4] != "-" else "")
    return EXIT_OK


def _ps_row(
    rank0_up: bool, rank1_up: bool, alive: tuple[bool, bool], *, check: bool
) -> tuple[str, str, str, str, str, str]:
    """One NAME/SIZE/CONTEXT/SERVING/PLAN/STATUS row for the current pair state.

    `rank0_up`/`rank1_up` are passed in rather than re-probed: `cmd_ps` already
    asked, and a second `pair.status` is a whole extra ssh round trip to the peer
    (30 s if it is asleep) for an answer already held. `alive` is
    `(this Mac has a server, the peer has one)` from `pair.live_ranks`, and its
    second element is what makes the degraded row say whether rank 1 is also gone.
    `check` asks the one-token liveness probe, which costs a request and so is only
    asked when the caller wants it and rank 0 is healthy.
    """
    name = _served_model_name() or "(unknown)"
    if not rank0_up:
        return (
            name,
            "-",
            "-",
            "-",
            "-",
            "rank 0 alive but not serving (health 503)" + ("" if alive[1] else "; rank 1 is down"),
        )
    wedged = pair.is_wedged(CLUSTER_DEFAULT) if check else False
    entry = load_registry().get(name)
    served_mode = _served_mode(rank1_up)
    path = _entry_dir(entry, name)
    usable = entry if entry is not None and path is not None else None
    context = (
        servable_context(entry, mode=served_mode or "shard") if usable else _served_window(name)
    )
    expected = pair.serve_plan(entry_path(entry)) if usable else ""
    return (
        name,
        size_text(_size_of(path)),
        str(context),
        served_mode or "-",
        expected or "-",
        _ps_status(rank0_up, rank1_up, wedged),
    )


def _ps_growth(rows: list[tuple[str, ...]]) -> list[int] | None:
    """Growth vector that spreads `ps` across the terminal, or None when piped."""
    width = terminal_width()
    if not width or not rows:
        return None
    return fill_growth(column_widths([PS_COLUMNS, *rows]), width)


def _note_plan_mismatch(served: str, expected: str) -> None:
    """Say so when the running server is not in the mode the plan expects.

    A silent mismatch is the failure this column exists for: `use` picks a mode,
    and an older process (or an explicit `--mode`) can be serving something else
    while every other indicator reads healthy. Pipeline-versus-tensor on the same
    model is 45.3 against 12.1 tok/s, so it is worth one line of output.
    """
    if not served or not expected or served == expected:
        return
    log(
        f"note: serving {served} but planning {expected} for this model "
        f"— restart with: mlxshard serve"
    )


def _ps_status(rank0_up: bool, rank1_up: bool, wedged: bool | None) -> str:
    """One line describing cluster state, most specific condition first.

    `wedged` is tri-state: True means the server holds weights but will not
    generate, None means a request is in flight (so silence is expected), and
    False means nobody asked. An in-flight request must win over the rank
    count, otherwise a working busy cluster reads as a fault.
    """
    if wedged:
        return "not generating - restart with: mlxshard serve"
    if wedged is None:
        return "busy (a request is in flight)"
    if rank0_up and rank1_up:
        return "2 ranks up"
    if rank0_up:
        return "1 Mac up"
    return "rank 1 only"


def _served_model_name() -> str:
    """The model the server says it is holding, from its own /v1/models.

    The server appends the resolved `--model` path to that list, so this names
    what is actually resident rather than guessing from the registry. That path is
    the symlink's *target*, so `mlx-community--GLM-4.7-Flash-4bit` was displayed for
    a model registered as `GLM-4.7-Flash-4bit` — and with size 0, because the alias
    matches no registry entry. The path is mapped back through the registry.
    """
    try:
        with urllib.request.urlopen(f"{CLUSTER_DEFAULT.api_base}/v1/models", timeout=5) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return "unknown"
    entries = payload.get("data") or []
    for entry in entries:
        model_id = str(entry.get("id") or "")
        if model_id.startswith(("/", "~")):
            return _registered_name_for(Path(model_id))
    return str(entries[0].get("id") or "unknown") if entries else "unknown"


def _registered_name_for(served_path: Path) -> str:
    """Registered model name whose weights are at `served_path`."""
    try:
        resolved = served_path.resolve()
    except OSError:
        resolved = served_path
    for name in load_registry():
        try:
            if model_dir(name).resolve() == resolved:
                return name
        except (OSError, ValueError, RuntimeError):
            continue
    return served_path.name


def servable_context(entry: ModelEntry, *, mode: str = "") -> int:
    """The prompt window this machine advertises for `entry`.

    One answer, shared with omp: `mlxshard ps` previously printed the config's
    trained window (262,144) while `mlxshard use` told omp the servable one (48,000),
    so the two commands disagreed about the same running model.

    `mode` is where the window is measured: a sharded model holds only its share
    of the weights on this Mac, so its KV headroom is much larger than the
    whole-model figure. Passing the plan's mode is what stops `list` from
    claiming the biggest model has the smallest window.

    The value written to omp's provider entry wins when it exists. Recomputing
    here is how the two drifted apart again: `use --context 40000` writes 40000,
    but this function derived 24000 from live swap, so `ps` printed 24000 for a
    pair omp had been told to plan 40000 turns against. An explicit window is a
    recorded decision, not something to re-derive behind the user's back.

    The recorded number is bounded by the same hard ceiling the writer uses,
    because it is a number a user can hand-edit and a model can outgrow: a stale
    `contextWindow: 100000` in omp's file would otherwise flow into `ps`, `list`,
    `show` and `_warn_if_window_short` as if it were servable. The `if ceiling`
    guard matters as much here as on the write path: in single mode with an
    unreadable config the ceiling is 0 (unknown), and `min(advertised, 0)` would
    report a window of **0 tokens** for a machine that works.

    `_served_window` is deliberately NOT bounded the same way: it answers for a
    model that is serving but not in the registry, so there is no entry to price
    and no known mode — any ceiling there would be invented.
    """
    from .omp import advertised_window

    advertised = advertised_window(entry.name)
    # `> 0`, not truthiness: a hand-edited `contextWindow: -5` is truthy, and
    # `min(-5, 32000)` is `-5`, so `ps`, `list` and `show` printed a negative
    # window. The writer refuses negatives; the reader must too, and treating one
    # as absent falls back to the derived figure, which is the honest answer.
    if advertised > 0:
        ceiling = _hard_ceiling(entry, mode=mode)
        return min(advertised, ceiling) if ceiling else advertised
    return omp_context_window(entry, mode=mode)


def cmd_show(name: str) -> int:
    """Everything known about one model."""
    # Disk-aware: `list` shows hand-placed weights, so
    # a NAME command that cannot find them disagrees with it.
    models = with_disk()
    entry = models.get(name)
    if entry is None:
        log(f"no such model: {name}")
        return EXIT_FAIL
    print(f"name      {entry.name}")
    print(f"kind      {entry.kind}")
    print(f"runtime   {kinds.runtime_for(entry.kind)}")
    print(f"repo      {entry.repo or '-'}")
    print(f"revision  {entry.revision[:12] or '-'}")
    path = _entry_dir(entry)
    print(f"path      {path if path is not None else 'unknown'}")
    print(f"size      {size_text(_size_of(path))}")
    if kinds.normalize(entry.kind) == kinds.DEFAULT_KIND:
        # A one-shot runtime has no served window: asking for one reads a
        # transformer config as if it were a language model's and reports a
        # number no server ever enforces. An entry with no resolvable weights
        # (a legacy `'.'` name) has no window either -- derive nothing from it.
        # Price the mode the pair would actually serve, the way `ps` does. With no
        # mode this printed the whole-checkpoint figure for a sharded model, so
        # `show` and `ps` disagreed by thousands of tokens for one model. The plan
        # is mapped explicitly rather than `plan or "shard"` because `serve_plan`
        # also answers "unsupported": there no mode is the honest answer — it is
        # what this command priced before, and not a served configuration to claim.
        plan = pair.serve_plan(str(path)) if path is not None else pair.SERVE_UNSUPPORTED
        if path is None:
            served = 0
        elif plan == pair.SERVE_UNSUPPORTED:
            served = servable_context(entry)
        else:
            served = servable_context(entry, mode=plan)
        print(f"context   {served or '-'}")
    else:
        print(f"runs      {kinds.run_hint(entry.kind)}")
    print(f"verified  {'yes, ' + human_age(entry.verified_at) if entry.verified else 'no'}")
    for gate in kinds.gates_for(entry.kind):
        print(f"  {gate:<9} {entry.gates.get(gate, 'not run')}")
    return EXIT_OK


def cmd_test(name: str, mode: str = "", context: int | None = None) -> int:
    """Prove a model works on both machines. This is what unlocks `use`."""
    # Disk-aware: `list` shows hand-placed weights, so
    # a NAME command that cannot find them disagrees with it.
    models = with_disk()
    entry = models.get(name)
    if entry is None:
        log(f"no such model: {name} — run: {_cmd()} pull <hf-repo>")
        return EXIT_FAIL

    if kinds.normalize(entry.kind) != kinds.DEFAULT_KIND and mode:
        log(f"{entry.kind} models run on one Mac; --mode does not apply")
        return EXIT_USAGE

    # `--context` reaches this command but `models_ops.test_model` has no window
    # parameter: the gates prove a model loads and generates, and the window is
    # derived at `use` time. Accepting the flag and dropping it is the silent
    # no-op class, so say so instead. (Hunt finding C9.)
    if context is not None:
        log("--context does not apply to `test`: the gates prove loading, not a window")
        return EXIT_USAGE

    if mode:
        log(f"forcing {'sharded' if mode == 'shard' else 'single-Mac'} mode")
    results = models_ops.test_model(CLUSTER_DEFAULT, entry, mode=mode)
    if mode == "shard" and not all(results.values()):
        # A forced shard run is a probe, not the serving configuration. Recording
        # its failure would erase a genuine single-Mac pass -- which is exactly
        # what happened once: an unshardable arch failed `load` here and the
        # model dropped out of `use` even though it serves fine on one Mac.
        print(f"  shard probe failed: {results}")
        log(
            "not recorded; the model's serving gates are unchanged. "
            "Use `mlxshard test <name>` for the configuration you actually serve."
        )
        return EXIT_FAIL
    models[name] = record_gates(entry, results)
    save_registry(models)

    for gate in kinds.gates_for(entry.kind):
        state = results.get(gate)
        label = "pass" if state else ("fail" if state is False else "not run")
        print(f"  {gate:<9} {label}")

    if models[name].verified:
        print(f"{name} verified — run: {_cmd()} use {name}")
        return EXIT_OK
    log(f"{name} failed: {', '.join(models[name].failed_gates())}")
    return EXIT_FAIL


def _reject_bad_context(context: int | None) -> int | None:
    """Report a nonsensical `--context` and return the exit code, or None.

    One definition for every command that takes the flag (`use`, `serve`), so
    `serve --context 0` cannot behave differently from `use --context 0`.

    `None` means "derive one" and is valid. `0` and negatives are a usage error,
    not a window: `write_omp_entry` treats a falsy value as "not given", so `0`
    would silently fall back to the derived window, and a negative was written
    verbatim as `contextWindow: -5`. Checked here rather than in
    `write_omp_entry` because that returns `bool` for write failures (`False`
    maps to `EXIT_FAIL`), and a bad flag must not look like a failed write.
    """
    if context is None or context > 0:
        return None
    log(f"--context must be a positive token count, not {context}")
    return EXIT_USAGE


def cmd_use(name: str, mode: str = "", context: int | None = None) -> int:
    """Make a verified model the resident one, and point omp at it.

    A non-LLM model is *not* a server: mflux, Libra and LTX are one-shot
    subprocess runtimes with no rank 1 and no HTTP surface. So the branch stops
    whatever LLM is running — measured: a 5.52 GiB image peak plus a resident 12+
    GiB LLM does not fit 24 GB, even though each fits alone — records the kind's
    default, and prints the command that actually runs it. Falling through to
    `pair.start` would launch `mlx_lm.server` over a diffusion checkpoint.
    """
    bad = _reject_bad_context(context)
    if bad is not None:
        return bad
    # Disk-aware: `list` shows hand-placed weights, so
    # a NAME command that cannot find them disagrees with it.
    models = with_disk()
    entry = models.get(name)
    if entry is None:
        log(f"no such model: {name}")
        return EXIT_FAIL
    if not entry.verified:
        log(f"{name} is not verified (failed: {', '.join(entry.failed_gates())})")
        log(f"run: {_cmd()} test {name}")
        return EXIT_FAIL

    if kinds.normalize(entry.kind) != kinds.DEFAULT_KIND:
        return _use_one_shot(entry)

    # The window is resolved before the warning because it depends on the mode: a
    # sharded model holds only its own stage and serves much more KV than the
    # whole-model figure. Measuring it single-Mac here warned about a 20,679
    # window on a pair that actually serves 48,000.
    #
    # Resolved ONCE, with the same `context_tokens` `pair.start` will use: mode is
    # chosen by context length, so asking without it and then starting with it
    # answered differently exactly when the flag mattered — measured,
    # `_serving_mode(p, "")` = single but `_serving_mode(p, "", context_tokens=
    # 40000)` = shard, and omp was told the single-Mac window for a sharded pair.
    path = _weights_path(entry)
    packed_model = _is_packed(path)
    serving_mode = _start_mode(path, mode, context)
    _warn_if_window_short(name, entry, serving_mode)
    _report_and_clear_leaks()
    if pair.supervisor_running():
        # The supervisor already owns the client port and loads the model on
        # demand from the recorded default. Starting rank 0 here binds the same
        # port and dies with "Address already in use", which reads as a 420 s
        # "pair did not generate". Hand the choice to the supervisor instead.
        if not write_omp_entry(entry, mode=serving_mode, context=context):
            log("omp config could not be updated")
            return EXIT_FAIL
        # The user's flag, not the resolved mode, when packed: `_start_mode`
        # answers "" for a packed checkpoint because `pair.start` owns that
        # decision, but the supervisor needs to know an explicit `--mode shard`
        # was REFUSED, not silently dropped. Passing "" would lose it.
        recorded_mode = mode if packed_model else serving_mode
        return _hand_to_supervisor(entry, mode=recorded_mode, context=context)
    # `serving_mode` is passed, not the flag: `pair.start` recomputes
    # `_serving_mode` from it, and an explicit "single"/"shard" short-circuits
    # that recomputation, so the two cannot disagree (`_start_mode` answers "" for
    # packed weights, where the user's flag is the authority).
    started = pair.start(
        CLUSTER_DEFAULT,
        path,
        mode=serving_mode if not packed_model else mode,
        context_tokens=context,
    )
    if not started.ok:
        log(f"could not start: {started.detail}")
        return EXIT_FAIL
    return _record_and_point_omp(entry, serving_mode, started=True, context=context)


def _warn_if_window_short(name: str, entry: ModelEntry, serving_mode: str) -> None:
    """Warn when the served window is under what a coding agent needs.

    A warning rather than a refusal. Measured on this machine: omp's first request
    is ~31.5k tokens with its default MCP servers, ~18.1k with MCP trimmed to four,
    and 138 with `--no-tools`. So the window requirement is a function of the
    CLIENT's config, which this command cannot see and must not try to infer — GLM
    at 20,679 both fails (31.5k prompt) and works (18.1k prompt) depending on it.

    Refusing was wrong for exactly that reason: it blocked a working setup. The
    consequence of being over the window is severe enough to warn about, though:
    `mlx_lm.server` kills its generation thread on an over-window prompt and then
    answers 404 "generation thread died" until the pair restarts.
    """
    servable = servable_context(entry, mode=serving_mode) or 0
    if not servable or servable >= AGENT_PROMPT_FLOOR_TOKENS:
        return
    log(
        f"warning: {name} serves a {servable}-token window. omp needs "
        f"~31.5k by default and ~18.1k with its MCP servers trimmed; over the "
        f"window the server dies and answers 404 until restarted."
    )
    log("  trim first: put the unused servers in mcp.json's disabledServers")
    log("  or run with fewer tools: omp -p --no-tools --tools bash,read,write,edit,glob,grep")


def _record_and_point_omp(
    entry: ModelEntry, serving_mode: str, *, started: bool, context: int | None = None
) -> int:
    """Record the default and point omp at it, after the model is live.

    Shared by both paths that leave a model resident: a direct start and handing
    the choice to the supervisor. The default is recorded because the supervisor's
    idle eviction restarts THIS model; without it the restart picked the
    alphabetically first verified registry entry, which after `use Qwen3...` was a
    different model entirely.
    """
    # The decision, not just the name. A bare default means a later
    # supervisor-owned load (the launchd daemon, or `serve` after it starts)
    # re-resolves the mode from the path with no context and loads single while
    # omp still advertises this run's sharded window -- the same lie C13 closed
    # on the supervised path, one path over. For packed weights `serving_mode` is
    # "" and the supervisor short-circuits to single regardless, so that path is
    # unaffected.
    if started and not kinds.set_default(
        entry.kind, entry.name, mode=serving_mode, context=context
    ):
        log("serving, but the default could not be recorded next to the registry")
    if not write_omp_entry(entry, mode=serving_mode, context=context):
        log("pair is running but omp config could not be updated")
        return EXIT_FAIL
    print(f"serving {entry.name} — omp provider '{PROVIDER}' now points at it")
    return EXIT_OK


def _use_one_shot(entry: ModelEntry) -> int:
    """Select a verified non-LLM model: stop the LLM, record it, say what to run.

    The LLM is stopped rather than left resident because the two do not co-fit on
    a 24 GB Mac. It is recorded in `defaults.json` rather than in omp's provider
    block because omp cannot use a one-shot runtime — pointing it at one would
    advertise a server that will never answer.

    "Is anything running" is `pair.live_ranks`, not `api.healthy`: a sharded pair
    answers 503 while its peer is down, and /v1/health answers 404 on a server
    that is up but not ready. Both read as "nothing running" to a health probe
    while 12 GiB of weights sits in Metal.
    """
    shell = Shell()
    if any(pair.live_ranks(CLUSTER_DEFAULT, shell=shell)):
        log(f"stopping the resident LLM: {entry.kind} generation does not co-fit with it")
        stopped = pair.stop(shell)
        if stopped.unknown:
            # Not fatal: this path records a one-shot default, it does not start
            # an LLM. Say the peer may still hold memory rather than implying a
            # clean stop.
            log(f"warning: {stopped.detail}")
    if not kinds.set_default(entry.kind, entry.name):
        log(f"could not record {entry.kind} default next to the registry")
        return EXIT_FAIL
    print(f"{entry.name} is the default {entry.kind} model")
    print(f"run: {kinds.run_hint(entry.kind)}")
    return EXIT_OK


def cmd_serve(name: str = "", mode: str = "", context: int | None = None) -> int:
    """Start the pair on whatever `use` last verified, without rewriting omp."""
    bad = _reject_bad_context(context)
    if bad is not None:
        return bad
    # Disk-aware: `list` shows hand-placed weights, so
    # a NAME command that cannot find them disagrees with it.
    models = with_disk()
    # `pick` is the same rule the supervisor applies on a reload: the recorded
    # default first, never "whichever verified entry sorts first". The registry
    # is written name-sorted, so the old inline `next(...)` here served the
    # alphabetically first model after `use` had chosen another -- the same
    # defect supervisor._resident_path was fixed for.
    entry = (
        models.get(name) if name else kinds.pick(models, kinds.DEFAULT_KIND, name, verified=True)
    )
    if entry is None:
        stale = kinds.default_name(kinds.DEFAULT_KIND)
        # Three different states reach here, and "no verified model" is only true
        # of one of them. Naming the actual state is the difference between an
        # operator fixing `defaults.json` and an operator re-pulling weights that
        # are already on disk and already passing.
        recorded = models.get(stale) if stale else None
        if not name and stale and recorded is None:
            # Mirror supervisor.py:439-445: a default naming a model this registry
            # does not have sends the operator hunting for a missing setting.
            log(f"the recorded default {stale!r} is not in the registry — run: {_cmd()} use <name>")
        elif (
            not name
            and recorded is not None
            and kinds.normalize(recorded.kind) != kinds.DEFAULT_KIND
        ):
            # It exists, it is just not this command's kind. Measured: an image
            # default printed "no verified model", which is false.
            log(
                f"the recorded default {stale!r} is a {recorded.kind} model: {kinds.run_hint(recorded.kind)}"
            )
        else:
            log(f"no verified model — run: {_cmd()} pull <repo> && {_cmd()} test <name>")
        return EXIT_FAIL
    # Kept on purpose: `pick`'s named branch returns None on a kind mismatch, so
    # without this gate `mlxshard serve SomeImageModel` would print "no verified
    # model" instead of the run hint. It also catches a hand-edited
    # `defaults.json` naming a non-LLM, which the default branch now filters but
    # the NAMED branch deliberately does not (naming is an explicit choice).
    if kinds.normalize(entry.kind) != kinds.DEFAULT_KIND:
        log(f"{entry.name} is a {entry.kind} model: {kinds.run_hint(entry.kind)}")
        return EXIT_FAIL
    path = _weights_path(entry)
    _report_and_clear_leaks()
    if pair.supervisor_running():
        # Same port conflict as `use`: one owner for the client port. The
        # resolved mode and the window travel with the handoff for the same
        # reason as in `use` — the supervisor would otherwise resolve its own.
        return _hand_to_supervisor(entry, mode=_start_mode(path, mode, context), context=context)
    started = pair.start(CLUSTER_DEFAULT, path, mode=mode, context_tokens=context)
    if not started.ok:
        log(started.detail)
        return EXIT_FAIL
    print(f"serving {entry.name} on http://127.0.0.1:{CLUSTER_DEFAULT.api_port}/v1")
    return EXIT_OK


def _hand_to_supervisor(entry: ModelEntry, *, mode: str = "", context: int | None = None) -> int:
    """Make `entry` the model the supervisor loads, without starting a second rank 0.

    The supervisor binds the client port for its whole life and starts the real
    server on the private port from the recorded default. A direct `pair.start`
    here would bind the client port too and fail with "Address already in use",
    which surfaced as a 420 s "pair did not generate" rather than as a port
    conflict. Killing the child it holds makes the next request reload; recording
    the default makes that reload this model.

    `mode` and `context` are the decision `use` made and would otherwise be
    discarded here: the supervisor resolved its own mode from the weights path
    with no context at all, so `use --context 40000` advertised sharded-sized
    windows while the supervisor loaded the model single-Mac, and `--mode shard`
    vanished. They are recorded in `defaults.json` beside the name, because that
    is the one file both processes already agree on and it survives a supervisor
    restart. A recorded mode that no longer fits is a *request*: the supervisor
    passes it as `mode=` to `_serving_mode`, which honours it only when valid.
    """
    stopped = pair.stop()
    if stopped.unknown:
        log(f"warning: {stopped.detail}")
    if not kinds.set_default(entry.kind, entry.name, mode=mode, context=context):
        log("could not record the default next to the registry")
        return EXIT_FAIL
    print(f"{entry.name} is the default — the supervisor loads it on the next request")
    return EXIT_OK


def _is_packed(path: str) -> bool:
    """True for a LookAtMyQuant checkpoint, which has no `shard()` at all."""
    from . import packed

    return packed.is_packed(path)


def _start_mode(path: str, mode: str, context: int | None) -> str:
    """The mode `use` will actually start, resolved once from the inputs used to start it.

    `_serving_mode` decides by context length, which assumes sharding is
    available. A packed checkpoint has none — it decodes on one Mac — so its
    answer ("shard" for any context past the crossover) is meaningless there and
    would make `pair.start` refuse a model that serves fine today. The empty
    string is what `pair.start` expects to make its own decision, which for packed
    weights is always single and always refuses a genuine `--mode shard` itself.
    """
    if _is_packed(path):
        return ""
    return pair._serving_mode(path, mode, context_tokens=context)


def _weights_path(entry: ModelEntry) -> str:
    """Where an entry's weights actually live.

    `entry.path` is set when a model was pulled into an external store; models
    that were symlinked in never had it recorded, so fall back to the model
    directory the registry derives from the name. One rule for this lives in
    `config.entry_path`, shared with the gates, `omp` and the supervisor.
    """
    from .config import entry_path

    return entry_path(entry)


def cmd_stop() -> int:
    """Stop both ranks, including any that outlived an earlier command.

    Three peer outcomes, three reports. `gone` is "stopped"; `unknown` (no
    answer) still exits 0, because the local half DID stop and a second `stop`
    cannot do better; `gone=False, unknown=False` (the peer answered and rank 1
    survived SIGKILL) exits non-zero, because the pair the user asked to stop is
    demonstrably still holding the ring and a `stop && serve` must not proceed.
    """
    leaked = pair.kill_leaks(CLUSTER_DEFAULT, shell=Shell())
    result = pair.stop(Shell())
    # Only claim "stopped" when the peer side is settled too. A leaked local
    # process says nothing about the peer, so the two facts are reported
    # separately rather than one replacing the other.
    if leaked:
        print(f"cleared {len(leaked)} leaked server process(es) first")
    if result.gone:
        print("stopped")
    if result.unknown:
        print(f"unconfirmed: {result.detail}")
        print(
            "  the peer may still hold the ring; check it with: ssh <peer> pgrep -fl mlx_lm.server"
        )
    elif not result.gone:
        # The third outcome, and the loudest one: the kill was sent, the peer
        # answered, and its rank 1 survived SIGKILL. Printing nothing here said
        # "stopped" to a user whose peer is demonstrably still holding the ring.
        print(f"FAILED: {result.detail}")
        print("  rank 1 is still alive on the peer; a start now would bind a second ring")
        return EXIT_FAIL
    return EXIT_OK


def _probe_server_argv(api_port: int) -> tuple[str, ...]:
    """argv of the model server LISTENING for `api_port`'s cluster, or ().

    Two ports, because the mode decides which one the model owns. Under the
    supervisor, the supervisor binds `api_port` in its OWN process and starts the
    model on `api_port + 1` (config.API_PORT's comment). In single mode the model
    binds `api_port` itself. Asking both covers both modes without a mode probe.

    The listener list is then intersected with `SERVER_PATTERN` on the process
    ARGV, not on `comm`. Measured on this machine: the supervisor's `comm`
    contains `python` (so a `comm` filter lets it win) while its argv is
    `-m mlxshard.supervisor --idle 300`, which matches none of the four launch
    forms; the real server's argv is `-m mlx_lm.server … --port 8421`, which does.
    Picking the supervisor would silently drop `--prefill-step-size` and hand
    `models._effective_prefill_step` the configured value — the stale-config
    failure C11 exists to prevent.

    `pgrep -f SERVER_PATTERN | head -1` was the old probe and it returned three
    PIDs on this machine while `lsof` showed one listener: the ssh child holding
    rank 1 carries the remote command (so it matches), and an "Address already in
    use" loser is still alive and still matches. Order meant nothing.

    NOT process-cached. A first attempt used `functools.cache` on the port pair,
    reasoning that a CLI process is one command. That was wrong, and measurably:
    `serve` probes here through `_warn_if_window_short` BEFORE `pair.start` calls
    `pair.stop` (pair.py:936) and launches the replacement, so every later read in
    that same command returned the PREVIOUS server's argv — including the window
    `write_omp_entry` then wrote to omp. The advertised window would be derived
    from a prefill step that is no longer running, which is the stale-config
    failure C11 exists to prevent, manufactured by the cache.

    The per-row cost is real but belongs to `cmd_list` alone, so `cmd_list` asks
    once and passes the answer down (`_context_cell(argv=...)`). One probe per
    table, and a restart inside any other command is observed.

    `_server_pids` / `_is_server_process` are deliberately NOT unified with this:
    they answer `_check_duplicate_servers`'s different question — "how many
    candidate server processes exist", where the ssh holder must count as a
    possible duplicate. This function answers "which single listener is serving".

    Consequence of dropping the pgrep fallback: a server started under a
    different `MLX_API_PORT` is no longer discoverable here. That is the trade
    the finding asks for — a wrong argv is worse than none, and all three
    consumers already handle ().
    """
    pids = pair._listening_pids(api_port) + pair._listening_pids(api_port + 1)
    for pid in dict.fromkeys(pids):  # a pid can hold both ports; ask ps once
        out = subprocess.run(
            ["ps", "-o", "args=", "-p", pid], capture_output=True, text=True, check=False
        ).stdout
        argv = out.split()
        if argv and re.search(SERVER_PATTERN, " ".join(argv)):
            return tuple(argv)
    return ()


#: True only while `cmd_list` is building one table.
_PROBE_SCOPE_OPEN = False

#: Answers already probed by the command currently running, keyed by port.
#: `cmd_list` fills this for the length of one table; every other command leaves
#: it alone and pays one probe. Deliberately NOT a process-lifetime memo: `serve`
#: probes before it restarts the server, so a frozen answer would describe the
#: previous process (see `_probe_server_argv`).
_PROBE_SCOPE: dict[int, list[str]] = {}


def _server_argv(api_port: int | None = None) -> list[str]:
    """argv of the running model server, or [] when none is listening.

    `api_port` is injectable so a test passes fake ports instead of reading this
    machine's real 8420/8421 — both have listeners on a developer's Mac.

    Within a `_PROBE_SCOPE` (only `cmd_list` opens one) a port answers once, so a
    table does not run two `lsof` per row. Outside one — every other command — it
    probes live, because a command that restarts the server must see the new one.
    """
    port = CLUSTER_DEFAULT.api_port if api_port is None else api_port
    if port in _PROBE_SCOPE:
        return _PROBE_SCOPE[port]
    answer = list(_probe_server_argv(port))
    # Fill only when a command opened a scope. Outside one the answer is not
    # kept, so a later call in the same process (after `pair.start` restarted
    # the server) probes again and sees the new process.
    if _PROBE_SCOPE_OPEN:
        _PROBE_SCOPE[port] = answer
    return answer


def cmd_autostart(action: str = "status", idle: int = launchd.DEFAULT_IDLE_SECONDS) -> int:
    """Install, remove or report the boot-time supervisor."""
    from . import agentcli, launchd

    service = agentcli.supervisor_service(idle)
    if action == "install":
        installed = launchd.install(service)
        if (
            agentcli.install_result(installed, "supervisor", "mlxshard autostart install")
            != EXIT_OK
        ):
            return EXIT_FAIL
        print(f"installed {installed.plist}")
        print(f"supervisor starts at login, unloads the model after {idle}s idle")
        return EXIT_OK
    if action == "remove":
        launchd.uninstall(service)
        print("autostart removed")
        return EXIT_OK

    loaded, state = launchd.status(service)
    print(f"autostart: {'loaded' if loaded else 'not loaded'} ({state})")
    return EXIT_OK if loaded else EXIT_FAIL


def cmd_editors(action: str = "status") -> int:
    """Point installed editors at the running model."""
    from . import editors

    if action == "zed":
        if not editors.ZED_SETTINGS.exists():
            log(f"{editors.ZED_SETTINGS} not found — is Zed installed?")
            return EXIT_FAIL
        if not editors.write_zed():
            log("could not parse Zed's settings.json (comments are not JSON)")
            return EXIT_FAIL
        print(f"Zed: provider 'mlx' added, model id {DEFAULT_MODEL_ID!r}")
        return EXIT_OK
    print(f"Zed settings: {editors.ZED_SETTINGS}")
    return EXIT_OK


def cmd_doctor() -> int:
    """Report leaked servers, swap pressure and port state."""
    problems = (
        _check_leaks()
        + _check_swap()
        + _check_autostart()
        + _check_agent()
        + _report_serving_flags()
        + _check_duplicate_servers()
        + _check_can_generate()
        + _report_ring_port()
    )
    return EXIT_OK if problems == 0 else EXIT_FAIL


def cmd_install(*, dry_run: bool = False, idle: int = launchd.DEFAULT_IDLE_SECONDS) -> int:
    """Set this Mac up end to end: serving venv, agent, autostart, then `doctor`.

    A thin orchestrator, not a second implementation. Steps 2 and 3 CALL the
    existing verbs rather than repeating their bodies, so `install` cannot drift
    from `agent install` / `autostart install` -- including the write-then-load
    policy those two share through `agentcli.install_result`.

    The venv is the only step with no prior home. It is deliberately NOT in the
    checkout (see config.VENV_PY) and takes minutes on a cold machine, so it is
    skipped when the interpreter already answers. `--dry-run` reports the plan
    and writes nothing -- which is why it cannot just call the verbs.
    """
    from . import agentcli, config

    py = CLUSTER_DEFAULT.venv_py
    lock = config.SRC_ROOT / "runtime-requirements.lock"

    print(f"mac: {sys.platform} · cluster {config.CLUSTER}")

    # 1. Serving interpreter. Existence is the test, not a version pin: the venv
    #    is 400+ MB and rebuilding it on every `install` would make the command
    #    unusable. A stale one is `doctor`'s business, not this step's.
    if py.exists():
        print(f"serving venv: {py} (present)")
    elif dry_run:
        print(f"would create serving venv {py} from {lock.name}")
    else:
        print(f"creating serving venv {py} (this takes a few minutes)")
        if not _build_venv(py, lock):
            log(f"venv build failed; fix the error above and re-run `{_cmd()} install`")
            return EXIT_FAIL
        print(f"created {py}")

    if dry_run:
        print(f"would install the node agent ({_cmd()} agent install)")
        print(f"would install autostart, idle {idle}s ({_cmd()} autostart install)")
        print(f"dry run: nothing written; `{_cmd()} doctor` would run here")
        return EXIT_OK

    # 2 and 3: the real verbs. Each already prints its own result and returns
    # the shared install_result code, so there is nothing to re-check here.
    for step, code in (
        ("node agent", agentcli.cmd_agent("install")),
        ("autostart", cmd_autostart(action="install", idle=idle)),
    ):
        if code != EXIT_OK:
            log(f"{step} install failed; fix the error above and re-run `{_cmd()} install`")
            return code

    # 4. Verify with the command that already knows what "healthy" means.
    print("\nverifying:")
    return cmd_doctor()


def _build_venv(py: Path, lock: Path) -> bool:
    """Create the serving venv and install the pinned runtime deps.

    Two subprocesses rather than one shell line, so a failure names the step.
    `--python 3.12` is not incidental: the pinned wheels are built for it, and
    this is the executable form of the recipe documented at config.VENV_PY.
    """
    import subprocess

    for argv in (
        ["uv", "venv", "--python", "3.12", str(py.parent.parent)],
        ["uv", "pip", "install", "--python", str(py), "-r", str(lock)],
    ):
        try:
            done = subprocess.run(argv)
        except FileNotFoundError:
            log(f"`{argv[0]}` not on PATH; install it from https://docs.astral.sh/uv/")
            return False
        if done.returncode != 0:
            log(f"failed: {' '.join(argv)}")
            return False
    return True


def _check_leaks() -> int:
    """Leaked servers hold the port a fresh start needs."""
    leaks = pair.find_leaks(CLUSTER_DEFAULT, shell=Shell())
    if not leaks:
        print("servers: none leaked")
        return 0
    for leak in leaks:
        age = f" up {human_duration(leak.age)}" if leak.age else ""
        who = f"pid {leak.pid} " if leak.pid else ""
        print(f"leak: {who}on {leak.where}{age} — {leak.detail}")
    print(f"  fix: {_cmd()} stop")
    return len(leaks)


def _check_swap() -> int:
    """Swap pressure predicts an OOM during prefill, not a sizing mistake.

    A reading that could not be parsed is reported as unmeasurable and does NOT
    fail the check: the gate that matters (`context_budget`) has already gone
    conservative, and a diagnostic must still diagnose. Printing the
    `SWAP_DANGER` fallback as a percentage here would fabricate a reading.
    """
    measured = pair.swap_used_fraction()
    danger = measured is not None and measured >= pair.SWAP_DANGER
    note = " — a load may OOM at prefill for reasons unrelated to model size" if danger else ""
    print(f"memory: swap {pair.swap_text(measured)} allocated{note}")
    return 1 if danger else 0


def _check_autostart() -> int:
    """Without the LaunchAgent the model is gone after a reboot."""
    from . import agentcli, launchd

    loaded, state = launchd.status(agentcli.supervisor_service())
    if loaded:
        print(f"autostart: loaded ({state})")
        return 0
    print(
        f"autostart: not loaded ({state}) — the model will not be up after "
        f"a reboot or crash; fix: mlxshard autostart install"
    )
    return 1


def _check_agent() -> int:
    """Doctor's one line about the node agent; a problem count."""
    from .agentcli import agent_check

    return agent_check()


def _report_serving_flags() -> int:
    """Print the tuning flags the running server was started with.

    Informational only: these are what the process chose, not a fault.
    """
    argv = _server_argv()
    if not argv:
        return 0

    def flag(name: str) -> str:
        if name in argv:
            at = argv.index(name) + 1
            if at < len(argv):
                return argv[at]
        return "-"

    def as_int(name: str) -> int:
        """`flag` yields "-" when absent, which `int()` rejects."""
        try:
            return int(flag(name))
        except ValueError:
            return 0

    cache_gib = as_int("--prompt-cache-bytes") / 2**30
    if "--drafter" in argv or "lamq" in " ".join(argv[:2]) or "runtime_mlx" in argv:
        # The packed runtime has no KV-quantisation or prefill-step flags; report
        # the knobs it does have so `doctor` is not blank for a packed model.
        print(
            f"serving: packed runtime, context {flag('--context')} tokens, "
            f"max tokens {flag('--max-tokens')}, "
            f"drafter {flag('--drafter')}"
        )
        return 0
    # `--kv-bits` is absent whenever the server runs its default, and sharding
    # never passes it at all (`pair.kv_bits_for` returns 0 when sharded: a
    # quantized cache takes part in the attention collectives and the two ranks
    # disagree). Interpolating the raw flag therefore printed "KV --bit" - a
    # mangled word, visible in the demo recording - instead of the truth.
    kv = flag("--kv-bits")
    kv_label = "fp16" if kv in ("-", "0") else f"{kv}-bit"
    print(
        f"serving: KV {kv_label}, "
        f"prefill {flag('--prefill-step-size')} tokens/step, "
        f"cache cap {cache_gib:.0f} GiB"
    )
    return 0


def _check_duplicate_servers() -> int:
    """Extra servers hold memory and answer on stale code.

    Counts real server processes, not everything that mentions one. `pgrep -f
    SERVER_PATTERN` matched the ssh child that holds rank 1 open, because its
    command line contains the remote command it is running — so a healthy sharded
    pair counted as two servers on this Mac and every `doctor` reported a
    duplicate that did not exist. `mlxshard ps` never agreed with it, and the
    printed fix (`mlxshard stop`) would have taken down a working pair.

    A sharded pair legitimately runs one server HERE; rank 1 is the peer's.
    """
    serving = [pid for pid in _server_pids() if _is_server_process(pid)]
    if len(serving) <= 1:
        return 0
    print(
        f"servers: {len(serving)} model servers running — a single-Mac setup "
        f"expects one; extras hold memory and answer on stale code"
    )
    print(f"  fix: {_cmd()} stop")
    return 1


def _server_pids() -> list[str]:
    """Pids whose command line matches SERVER_PATTERN, including the ssh holders."""
    import subprocess

    out = subprocess.run(
        ["pgrep", "-f", SERVER_PATTERN], capture_output=True, text=True, check=False
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def _is_server_process(pid: str) -> bool:
    """Whether `pid` is the server itself rather than a shell carrying its name.

    `pgrep -f` matches the whole command line, and the ssh child that holds rank 1
    open carries the remote command it runs — so it matches `mlx_lm.server` while
    being `ssh`. Its argv[0] is what tells them apart.
    """
    import subprocess

    out = subprocess.run(
        ["ps", "-o", "args=", "-p", pid], capture_output=True, text=True, check=False
    ).stdout
    argv = out.split()
    if not argv:
        return False
    return not Path(argv[0]).name.startswith("ssh")


def _check_can_generate() -> int:
    """Ask the pair to produce one token: `/health` cannot.

    Every other check here asks whether a PROCESS exists or whether a PORT
    answers, and a wedged pair satisfies all of them. Measured on this pair: with
    rank 1 SIGSTOPped, `/health` returned 200, `/v1/models` returned 200, the ssh
    child holding rank 1 was alive, and every completion hung 30 s and returned
    nothing — `doctor` printed six green lines. A generation server is only
    healthy if it generates, so ask it for a single token.

    Only run when something is already serving: a stopped model is supposed to
    be stopped, and a cold load is not a fault. `expect_idle=True` because a
    human running `doctor` is not mid-turn; that turns a hang into a verdict
    instead of an ambiguous "busy".
    """
    if not api.healthy(CLUSTER_DEFAULT):
        print("generate: skipped — nothing serving")
        return 0
    wedged = pair.is_wedged(CLUSTER_DEFAULT, probe_timeout=10.0, expect_idle=True)
    if wedged is None:
        print("generate: busy — another request is in flight")
        return 0
    if wedged:
        print(
            "generate: the pair accepts HTTP but produced no token in 10s — "
            "rank 1 has died or frozen; fix: mlxshard stop && mlxshard serve"
        )
        return 1
    print("generate: one token in reply")
    return 0


def _report_ring_port() -> int:
    """A held ring port is expected in cluster mode, so report, don't fail."""
    port = CLUSTER_DEFAULT.ring_port
    if pair._port_free(port) and not _ring_established(port):
        print(f"ring port {port}: free")
    else:
        holders = pair._port_holder(port) or _ring_established(port)
        print(f"ring port {port}: held by {holders or 'unknown'}")
    return 0


def _ring_established(port: int) -> str:
    """PIDs with an ESTABLISHED socket on the ring port, or "".

    `_port_free` asks `-sTCP:LISTEN`, which is the right question BEFORE a pair
    forms and the wrong one after: MLX accepts exactly one connection and closes
    the listener, so a live pair shows two ESTABLISHED sockets and no LISTEN.
    Doctor then said "ring port 5555: free" while `ps` said "2 ranks up" -- a
    reading that would send someone hunting for a port conflict that is really a
    working pair. Measured on this machine, 2026-11-29.
    """
    out = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:ESTABLISHED", "-t"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return ",".join(line.strip() for line in out.splitlines() if line.strip())


def _report_and_clear_leaks() -> None:
    """Clear leaked servers before a start, which would otherwise fail on the port."""
    leaks = pair.kill_leaks(CLUSTER_DEFAULT, shell=Shell())
    if leaks:
        log(f"cleared {len(leaks)} leaked server process(es) before starting")


def cmd_run(prompt: str, max_tokens: int = 1024) -> int:
    """One-shot completion, like `ollama run` but without the REPL."""
    reply = api.chat(
        CLUSTER_DEFAULT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        timeout=900.0,
    )
    if not reply.ok:
        log(reply.error)
        return EXIT_FAIL
    print(reply.text)
    return EXIT_OK


def cmd_rm(name: str) -> int:
    """Delete a model here, and on the peer when one is configured.

    Refuses while it is running. Weights may be a real directory or a symlink
    into another tool's store. `shutil.rmtree` raises on a symlink, which the old
    code swallowed as FileNotFoundError -- so `mlx rm` reported success while
    freeing nothing. Both layouts are handled explicitly and a failure is
    reported rather than hidden.
    """
    models = load_registry()
    entry = models.get(name)
    if entry is None:
        log(f"no such model: {name}")
        return EXIT_FAIL

    shell = Shell()
    _stop_if_running(name, shell)

    # LOCAL target: where this entry's weights actually live; the PEER target must
    # stay the registry-derived directory, because the registry is mirrored at
    # identical paths there and a local path string would delete nothing.
    paths = _rm_paths(entry)
    if paths is None:
        return EXIT_FAIL
    target, peer_target = paths
    if not is_deletable(target):
        # Before `drafter_for`: it iterates `resolved.parent`, so a target that is
        # the models root turns a `*-drafter` lookup into a scan of the cluster
        # root. `_rm_paths` already refused; this is the belt for a future caller.
        log(f"refusing to delete {name!r}: {target} is the models directory")
        return EXIT_FAIL
    # Resolve the drafter first: it is found through the model's manifest, which
    # this function is about to delete.
    from . import packed

    drafter = packed.drafter_for(target)
    freed = 0
    try:
        freed = _delete_here(target)
    except OSError as exc:
        log(f"could not delete {target}: {exc}")
        return EXIT_FAIL

    peer_failed = _delete_on_peer(shell, peer_target)

    if drafter:
        freed += _delete_drafter(drafter)

    _forget_entry(models, entry, peer_failed)
    print(f"deleted '{entry.name}'" + (f" ({human_size(freed)} here)" if freed else ""))
    return EXIT_OK


def _forget_entry(models: dict, entry: ModelEntry, peer_failed: bool) -> None:
    """Drop the entry from the registry and record a peer tombstone if needed.

    The tombstone lets `sync prune` finish on a peer that was unreachable just
    now. Without it the peer's copy is indistinguishable from one pulled there
    directly, and nothing may delete that. Nothing is recorded when no peer
    exists: a tombstone for a machine that will never be configured is noise.
    """
    models.pop(entry.name, None)
    save_registry(models, removed=[entry.name])
    if peer_failed:
        from . import sync

        sync.record_removed(entry.name)


def _delete_here(target: Path) -> int:
    """Remove the weights on this Mac, returning the bytes freed.

    Weights are either a real directory or a symlink into another tool's store.
    `shutil.rmtree` raises on a symlink, which the old code swallowed as
    FileNotFoundError -- so `mlx rm` reported success while freeing nothing. Both
    layouts are handled explicitly, and a symlink is dereferenced because the user
    asked for the bytes to go and a dangling link would still show in `list`.
    """
    if target.is_symlink():
        # Both, not just the target: `target` is a link under the models tree and
        # `real` is what `rmtree` actually walks. A link recorded as pointing at
        # the models root passes a target-only check and deletes every model.
        # `target` first, because `resolve()` on a loop raises on 3.12 and returns
        # the loop path on 3.14; `is_deletable` fails closed on both.
        if not is_deletable(target):
            log(f"refusing to delete {target}: it resolves to the models directory")
            return 0
        real = target.resolve()
        if not is_deletable(real):
            log(f"refusing to delete {target}: it resolves to the models directory")
            return 0
        freed = _dir_bytes(real)
        shutil.rmtree(real)
        target.unlink()
        print(f"deleted symlinked weights at {real} ({human_size(freed)})")
        return freed
    if target.exists():
        if not is_deletable(target):
            log(f"refusing to delete {target}: it is the models directory")
            return 0
        freed = _dir_bytes(target)
        shutil.rmtree(target)
        return freed
    log(f"{target} does not exist; removing the registry entry only")
    return 0


def _delete_on_peer(shell: Shell, target: Path) -> bool:
    """Remove the peer's copy, returning True when it is still there.

    The failure is reported rather than swallowed. This used to be
    fire-and-forget, so a peer that was asleep or out of reach left its copy in
    place while `rm` printed "deleted" -- and `sync status` then said nothing was
    missing, because the peer's copy has no counterpart here to compare against.
    """
    if not is_deletable(target):
        # The peer runs `rm -rf` unguarded, and this side computed the path. The
        # registry-derived target is a join of `entry.name`, but a mirrored
        # registry can carry anything, so the refusal happens here too. False, not
        # True: a tombstone for this name would be residue nothing can ever
        # satisfy, and `_rm_paths` refuses such an entry before we get here.
        log(f"refusing to delete {target} on the peer: it is the models directory")
        return False
    peer = shell.remote(f"rm -rf {shlex.quote(str(target))}", timeout=120)
    if peer.returncode == 0 or not CLUSTER_DEFAULT.peer_configured:
        return False
    log(
        f"deleted here, but the peer still has its copy: "
        f"{(peer.stderr or peer.stdout or '').strip()[-200:] or f'exit {peer.returncode}'}"
    )
    return True


def _delete_drafter(drafter: str) -> int:
    """Remove a packed checkpoint's drafter, returning the bytes freed.

    A drafter lives beside its model and is useless without it; `rmtree` on the
    model alone would leave 179 MB that `list` never shows.
    """
    if not Path(drafter).is_dir():
        return 0
    if not is_deletable(Path(drafter)):
        log(f"refusing to delete the drafter at {drafter}: it is the models directory")
        return 0
    try:
        freed = _dir_bytes(Path(drafter))
        shutil.rmtree(drafter)
        print(f"deleted its drafter at {drafter}")
        return freed
    except OSError as exc:
        log(f"could not delete the drafter at {drafter}: {exc}")
        return 0


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _stop_if_running(name: str, shell: Shell) -> None:
    """Stop both ranks when this model may still be serving."""
    if shell.peer_running() or api.healthy(CLUSTER_DEFAULT):
        log(f"{name} may be running; stopping both ranks first")
        stopped = pair.stop(shell)
        if stopped.unknown:
            log(f"warning: {stopped.detail}")


def _rm_paths(entry: ModelEntry) -> tuple[Path, Path] | None:
    """The local and peer delete targets for an entry, or None with the reason logged.

    The local target is where the weights actually live (`entry.path` for a model
    pulled into an external store), via `config.entry_path`. The peer target is the
    registry-derived directory: the registry is mirrored there at identical paths,
    and sending it a local path string would delete nothing.
    """
    local = _entry_dir(entry)
    if local is None:
        log(f"cannot resolve a weights directory for {entry.name!r}: not a usable model name")
        return None
    if not is_deletable(local):
        # `entry.path` comes straight out of `registry.json` and never meets
        # `model_dir`; a recorded models root is refused here, before any delete
        # call, so the message names the entry rather than a generic rmtree error.
        log(f"refusing to delete {entry.name!r}: {local} is the models directory")
        return None
    try:
        return local, model_dir(entry.name)
    except (ValueError, RuntimeError) as exc:
        log(f"cannot delete {entry.name!r} on the peer: {exc}")
        return None


def _served_window(name: str) -> int | str:
    """Window read from an unregistered served model's own config, or "-".

    A served model may be absent from the registry (`ps` still shows it). Its name
    goes through the same join as everything else, so a refused name renders a dash
    rather than raising out of `ps`.
    """
    try:
        return context_window(name) or "-"
    except (ValueError, RuntimeError):
        return "-"


def _entry_dir(entry: ModelEntry | None, name: str = "") -> Path | None:
    """Where an entry's weights live on this Mac, or None when it has no usable path.

    One resolver for every read site: `config.entry_path` already prefers the
    entry's recorded `path` and falls back to the registry-derived directory. It
    returns None instead of raising for a legacy registry name `model_dir` now
    refuses (a `'.'` left by `pull --name .`), so one such entry renders as
    unknown rather than aborting `list`. The name is passed through `model_dir`
    first because that is where the guard lives; a legacy entry's recorded `path`
    can itself be the models root, and `entry_path` alone would return it.

    `name` covers `ps`, which has a served model name that may not be registered.
    """
    key = str(getattr(entry, "name", "")) if entry is not None else name
    try:
        derived = model_dir(key)
    except (ValueError, RuntimeError):
        return None
    return Path(entry_path(entry)) if entry is not None else derived


def _size_of(path: Path | None) -> int | None:
    """Bytes under a resolved weights path, or None when there is no path."""
    return None if path is None else _dir_bytes(path)


def _dir_bytes(path: Path) -> int:
    """Total size of a model directory, following a symlinked model dir.

    Models may be symlinks into an external store, so the directory itself can
    be a link: resolve it before walking, or every size reads 0 B.
    """
    try:
        root = path.resolve() if path.is_symlink() else path
        return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    except (OSError, RuntimeError):
        return 0


app = App(
    name="mlxshard",
    help="Run one MLX model on your Mac, or pipeline-sharded across two.",
    # `return_value` keeps main() a plain function returning an int, which is what
    # [project.scripts] and the existing tests expect. The default would sys.exit.
    result_action="return_value",
)

# `mlxshard --install-completion`, generated from the same typed signatures that
# declare the commands. argparse had no equivalent. There is no
# `--show-completion`: cyclopts 5.5.3 registers only the install side.
app.register_install_completion_command()


@app.command(name="pull")
def _pull(repo: str, name: str = "") -> int:
    """Download an MLX model from Hugging Face, to the peer too when one is set."""
    return cmd_pull(repo, name=name)


@app.command(name="list", alias="ls")
def _list() -> int:
    """Models known to the cluster, with architecture and proof state."""
    return cmd_list()


@app.command(name="ps")
def _ps(check: bool = False) -> int:
    """What is running now.

    Parameters
    ----------
    check
        Also confirm the server can generate. Slow, and a request already in
        flight makes it look like a failure, so it is opt-in.
    """
    return cmd_ps(check=check)


@app.command(name="show")
def _show(name: str) -> int:
    """Details and gate results for one model."""
    return cmd_show(name)


@app.command(name="test")
def _test(
    name: str, mode: Literal["single", "shard"] | None = None, context: int | None = None
) -> int:
    """Verify a model before use: gates run on whichever machines will serve it.

    Parameters
    ----------
    mode
        Force a serving mode instead of deciding by context length.
    context
        Expected prompt tokens; sharding is chosen above MLX_MODE_MIN_CONTEXT.
    """
    return cmd_test(name, mode=mode or "", context=context)


@app.command(name="use")
def _use(
    name: str, mode: Literal["single", "shard"] | None = None, context: int | None = None
) -> int:
    """Serve a verified model and point omp at it.

    Parameters
    ----------
    mode
        Force a serving mode instead of deciding by context length.
    context
        Expected prompt tokens; sharding is chosen above MLX_MODE_MIN_CONTEXT.
    """
    return cmd_use(name, mode=mode or "", context=context)


@app.command(name="discover")
def _discover(
    sort: Literal["downloads", "recent"] = "downloads",
    limit: int = 40,
    since: str | None = None,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
) -> int:
    """MLX models on the Hub this pair could serve, refreshed every run.

    Parameters
    ----------
    sort
        downloads ranks by popularity; recent lists what changed most recently.
    limit
        How many Hub entries to examine.
    since
        YYYY-MM-DD; drop repos last modified earlier.
    json_output
        Emit the raw rows instead of a table.
    """
    return cmd_discover(
        sort=sort, limit=limit, since=since, style="json" if json_output else "table"
    )


@app.command(name="history")
def _history(db: str = "", model: str | None = None, limit: int = 40) -> int:
    """Benchmark history and single-vs-shard mode ratios."""
    return cmd_history(db=db, model=model, limit=limit)


@app.command(name="serve")
def _serve(
    name: str = "", mode: Literal["single", "shard"] | None = None, context: int | None = None
) -> int:
    """Start the pair without touching omp."""
    return cmd_serve(name, mode=mode or "", context=context)


@app.command(name="stop")
def _stop() -> int:
    """Stop both ranks and clear leaked servers."""
    return cmd_stop()


@app.command(name="autostart")
def _autostart(
    action: Literal["install", "remove", "status"] = "status",
    idle: int = launchd.DEFAULT_IDLE_SECONDS,
) -> int:
    """Start the supervisor at login, unload the model when idle.

    Parameters
    ----------
    idle
        Seconds without a request before unloading.
    """
    return cmd_autostart(action=action, idle=idle)


@app.command(name="editors")
def _editors(action: Literal["status", "zed"] = "status") -> int:
    """Point installed editors at the running model."""
    return cmd_editors(action=action)


@app.command(name="doctor")
def _doctor() -> int:
    """Report leaked servers, swap pressure, port state and autostart."""
    return cmd_doctor()


@app.command(name="peer")
def _peer(
    action: Literal["bootstrap"] = "bootstrap",
    source: str = "",
    dry_run: bool = False,
) -> int:
    """Copy this Mac's code from another Mac, to set this one up as a peer.

    Run this ON the second Mac. It needs only `rsync` and `ssh`, so it works
    before anything is installed here.

    Rank 1 itself is not installed as a service: launchd cannot run it usefully
    (as root it has no Metal GPU; as a LaunchAgent Local Network Privacy refuses
    it). The other Mac launches rank 1 inside an ssh session, which runs as you.

    Parameters
    ----------
    source
        The other Mac, as an ssh target, e.g. ``jamesgibbard@10.99.0.1``.
    dry_run
        Report what would be copied without writing anything.
    """
    from .sync import cmd_peer

    return cmd_peer(action, source=source, dry_run=dry_run)


@app.command(name="install")
def _install(
    dry_run: bool = False,
    idle: int = launchd.DEFAULT_IDLE_SECONDS,
) -> int:
    """Set this Mac up end to end, then verify with `doctor`.

    Parameters
    ----------
    dry_run
        Report what would be created without writing anything.
    idle
        Seconds without a request before the boot-time supervisor unloads.
    """
    return cmd_install(dry_run=dry_run, idle=idle)


@app.command(name="agent")
def _agent(action: Literal[*AGENT_ACTIONS] = "status") -> int:
    """Install, inspect or control this Mac's node agent.

    Parameters
    ----------
    action
        install writes the LaunchAgent, mints the token and loads the job;
        uninstall unloads it and keeps the token; status distinguishes not
        installed from installed-but-not-loaded from loaded-and-answering;
        reload re-reads the token and peer config; shutdown stops the agent
        LOCALLY ONLY (the agent requires a loopback caller, so there is no
        --peer target and cannot be); token reports the token file's path,
        mode and the daemon's verdict, never the bytes.
    """
    from .agentcli import cmd_agent

    return cmd_agent(action)


@app.command(name="run")
def _run(prompt: str, max_tokens: int = 1024) -> int:
    """One prompt against the running model."""
    return cmd_run(prompt, max_tokens=max_tokens)


@app.command(name="image")
def _image(
    prompt: str,
    output: Annotated[str, Parameter(name=["--output", "-o"])] = "",
    size: str = "",
    seed: int = -1,
    steps: int = 0,
    model: str = "",
    json_output: Annotated[bool, Parameter(name="--json")] = False,
) -> int:
    """Generate one image with mflux and print where it went.

    Parameters
    ----------
    prompt
        What to draw.
    output
        Destination PNG. Default: ~/Pictures/mlxshard/<slug>-<seed>.png
    size
        WxH. Default 1024x1024; 512x512 is ~4x faster.
    seed
        -1 picks one and puts it in the filename, so a result is reproducible.
    steps
        Denoising steps. Default 8, which is what the Turbo weights are distilled for.
    model
        Registered image model. Default: the one `use` selected.
    json_output
        Emit the child's payload instead of one line.
    """
    return media.image(
        prompt, out=output, size=size, seed=seed, steps=steps, model=model, json_output=json_output
    )


@app.command(name="say", alias="speak")
def _say(
    text: str,
    output: Annotated[str, Parameter(name=["--output", "-o"])] = "",
    voice: str = "",
    seed: int = 0,
    model: str = "",
    json_output: Annotated[bool, Parameter(name="--json")] = False,
) -> int:
    """Read one text aloud with Libra-TTS and write a 24 kHz WAV.

    Parameters
    ----------
    text
        What to read.
    output
        Destination WAV. Default: ~/Music/mlxshard/<slug>.wav
    voice
        nina (default), sofia, aliya, maya, omar, jon, bob or sam.
    seed
        Same text and seed produce the same audio.
    model
        Registered speech model. Default: the one `use` selected.
    json_output
        Emit the child's payload instead of one line.
    """
    return media.say(text, out=output, voice=voice, seed=seed, model=model, json_output=json_output)


@app.command(name="video")
def _video(
    prompt: str,
    output: Annotated[str, Parameter(name=["--output", "-o"])] = "",
    size: str = "",
    frames: int = 0,
    seed: int = -1,
    model: str = "",
    json_output: Annotated[bool, Parameter(name="--json")] = False,
) -> int:
    """Render one LTX-2.5 clip with sound, and print where it went.

    Parameters
    ----------
    prompt
        What to render.
    output
        Destination mp4. Default: ~/Movies/mlxshard/<slug>-<seed>.mp4
    size
        WxH. Default 768x448 (480p), which is what fits a 24 GB Mac.
    frames
        0 lets the pack's DurationHead choose the length from the prompt.
    seed
        -1 picks one and puts it in the filename, so a result is reproducible.
    model
        Registered video model. Default: the one `use` selected.
    json_output
        Emit the child's payload instead of one line.
    """
    return media.video(
        prompt,
        out=output,
        size=size,
        frames=frames,
        seed=seed,
        model=model,
        json_output=json_output,
    )


@app.command(name="rm")
def _rm(name: str) -> int:
    """Delete a model, and the peer's copy when one is configured. Refuses while it is running."""
    return cmd_rm(name)


@app.command(name="sync")
def _sync(
    action: Literal["status", "pull", "mirror", "prune", "audit", "token"] = "status",
    models: list[str] | None = None,
    dry_run: bool = False,
) -> int:
    """Copy this Mac's models to the peer, or report what the peer lacks.

    Parameters
    ----------
    action
        status reports; pull re-downloads on the peer; mirror rsyncs the bytes;
        token gives the pair one agent token (copies it to the peer, reloads
        there, and verifies).
    models
        Names to act on. Default is every model the peer is missing.
    dry_run
        Show what mirror would transfer, or what token would write, without
        changing anything.
    """
    from .sync import cmd_sync

    return cmd_sync(action=action, models=models or (), dry_run=dry_run)


@app.command(name="supervisor")
def _supervisor(idle: float = 300.0, host: str = "127.0.0.1") -> int:
    """Serve and unload the model after `idle` seconds unused.

    Started by launchd as `python -m mlxshard.supervisor`; exposed here so the
    flag has one definition rather than a second argparse parser.

    Parameters
    ----------
    idle
        Seconds without a request before unloading. 0 never unloads.
    host
        Bind address for the CLIENT port. Defaults to loopback. The endpoint has
        no authentication, so any other value lets every machine that can reach
        this Mac use the model — set it deliberately.
    """
    from .supervisor import run

    return run(idle=idle, host=host)


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns an exit code; never raises for user error.

    No `KeyboardInterrupt` handler: cyclopts' `suppress_keyboard_interrupt`
    defaults to True and turns SIGINT into `sys.exit(130)` itself, so a local
    `except KeyboardInterrupt` here was unreachable and never set the code it
    claimed to.
    """
    try:
        result = app(argv if argv is not None else sys.argv[1:])
        # result_action="return_value" yields the command's int; --help short-
        # circuits before any command runs and leaves it None.
        return EXIT_OK if result is None else int(result)
    except SystemExit as exc:  # usage/parse errors, and SIGINT's 130
        return EXIT_OK if exc.code is None else int(exc.code)
    except Exception as exc:  # noqa: BLE001 - a CLI must not traceback at users
        log(f"{type(exc).__name__}: {exc}")
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
