"""Downloading models and proving they work before omp may use them.

Two jobs, both of which have to be honest:

* `pull` fetches MLX weights to a path that is identical on both machines, and
  refuses rather than filling a disk — the library's own disk check only warns.
* `test` runs the gates that each caught a real failure here: ranks holding
  different weights, weights that load but cannot generate, a template that
  cannot express tool calls, a long prompt that OOMs the peer, and weights that
  leave no KV headroom.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import api, pair
from .pair import SHARD_RANK_BUDGET
from .config import (
    CLUSTER_DEFAULT,
    SHARDLY_ALLOW_PATTERNS,
    VENV_PY,
    Cluster,
    entry_path,
    model_dir,
    weights_dir,
)
from .registry import ModelEntry
from .shell import (
    SHARDLY_WORKING_SET_PROBE,
    PROBE_BUDGETS,
    Shell,
    int_field,
    last_integer_line,
    log,
    run_shell_local,
    transport_answer,
)

#: Free space that must remain on each machine after a pull.
DISK_HEADROOM_BYTES = 8 * 1000**3

#: The `context` gate must prove a prompt the size of a real agent turn works,
#: not the model's advertised maximum. Sizing it as a fraction of the window is
#: wrong for a large-context model: 75% of a 262k window is a 140k-token prompt
#: whose KV cache alone exceeds what a 24 GiB Mac can hold, so the gate failed a
#: model that serves 32k turns perfectly well.
#:
#: Instead the gate uses a fixed, realistic turn size and then refuses to ask for
#: more KV than the machine can afford. Since the server now serves an 8-bit KV
#: cache, 48k tokens is comfortably inside the measured ceiling on this Mac.
CONTEXT_TARGET_TOKENS = 48_000

#: KV-cache bytes per token, measured rather than derived.
#:
#: The formula 2 * layers * kv_heads * head_dim * 2 (fp16) gives 96 KiB/token for
#: this model family, but the cache is actually allocated in float32, so the real
#: figure is 192 KiB/token at fp16. Measured over 48 KVCaches at 4k and 8k tokens
#: (192.0 and 190.0 KiB/token, so it is linear, not padding).
#:
#: These are post-quantization figures, which is what serving now uses.
KV_BYTES_PER_TOKEN_FP16 = 192 * 1024
KV_BYTES_PER_TOKEN = 54 * 1024  # 8-bit, measured
KV_BYTES_PER_TOKEN_4BIT = 30 * 1024


def kv_bytes_per_token(model_path: str) -> int:
    """FP16 KV-cache bytes per token for this model, from its attention geometry.

    The measured constants above describe full-attention families. A model with a
    mixture of full and sliding-window layers holds far less: gpt-oss-20b has 12
    of 24 layers full-attention with a 128-token sliding window, so its true
    figure is ~48 KiB/token against the 192 KiB measured on a 48-layer
    full-attention model. Charging it 192 KiB would cut a window that is correct
    today by 28% (measured: 48,000 -> 34,674 on this machine).

    `2 (K and V) * full_attention_layers * kv_heads * head_dim * element_size`,
    where the element size comes from the checkpoint's declared dtype: MLX grows
    the cache in the activation dtype, so bf16 and fp16 take 2 bytes and only a
    float32 checkpoint takes 4. Measured on mlx 0.32.5 with Qwen3-14B's geometry:
    160 KiB/token in bf16, 320 in fp32. `KV_BYTES_PER_TOKEN_FP16` is the fp32
    figure for the reference family (the constants' comment records that the
    2-byte formula gives 96 KiB where 192 was measured), so charging 4 bytes to
    every checkpoint would price every bf16 model 2x too high.

    `layer_types` absence prices every layer as full-attention. That overstates
    a mixed model rather than understating it, which is the safe direction: a
    higher price yields a smaller window. Layers that carry no KV cache at all
    (a `linear_attention` layer uses `ArraysCache`) are likewise over-counted,
    which is the same safe direction.

    Only full-attention layers are priced. A sliding-window layer holds
    `min(sequence, sliding_window)` tokens, so past the window its marginal cost
    per token does NOT fall to zero — it amortises to
    `2 * kv_heads * head_dim * 4 * sliding_window / sequence`. No sequence length
    is available here, so those layers are omitted rather than guessed at, and the
    error is bounded: for gpt-oss-20b (12 sliding layers, window 128, 8 KV heads,
    head_dim 64) the whole sliding remainder is 6 MiB at 48,000 tokens — 128
    tokens' worth of a full layer, 0.17% of the window. Omitting it makes the
    computed *affordable* larger, which is the direction that can overstate a
    window, so it is only acceptable because that bound is this small.

    `gpt_oss` IS priced at fp16 by this function: it is in `pair.MLA_MODEL_TYPES`
    only to keep a quantized cache off it, and `pair.kv_bits_for` answers 0 for it,
    so this is exactly the mixed-attention model the geometry above describes.

    MLA caches are not this geometry — they hold a compressed latent plus a rope
    key — so a config carrying `kv_lora_rank` falls back to the measured constant
    rather than a formula that describes a different cache.

    Falls back to `KV_BYTES_PER_TOKEN_FP16` whenever the geometry cannot be read,
    so an unreadable model keeps today's conservative figure.
    """
    try:
        with open(os.path.join(model_path, "config.json")) as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return KV_BYTES_PER_TOKEN_FP16
    inner = config.get("text_config") or {}

    def get(key: str) -> object:
        return inner.get(key, config.get(key))

    if get("kv_lora_rank"):
        return KV_BYTES_PER_TOKEN_FP16
    kv_heads = get("num_key_value_heads") or get("num_attention_heads")
    head_dim = get("head_dim")
    if not isinstance(head_dim, int) or head_dim <= 0:
        hidden = get("hidden_size")
        heads = get("num_attention_heads")
        head_dim = (
            hidden // heads if isinstance(hidden, int) and isinstance(heads, int) and heads else 0
        )
    layer_types = get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        layers = sum(1 for kind in layer_types if str(kind) in ("full_attention", "full"))
    else:
        layers = get("num_hidden_layers") or get("n_layers")
    if not all(isinstance(v, int) and v > 0 for v in (layers, kv_heads, head_dim)):
        return KV_BYTES_PER_TOKEN_FP16
    # Element size from the checkpoint's own dtype. `2 * layers * kv_heads *
    # head_dim * 2` is 96 KiB for the reference 48-layer family, which is what
    # MLX allocates for bf16/fp16 weights (`KVCache` grows with `keys.dtype`);
    # measured directly on mlx 0.32.5: Qwen3-14B geometry (40 layers, 8 KV heads,
    # head_dim 128) takes 160 KiB/token in bf16 and 320 KiB in fp32. The
    # KV_BYTES_PER_TOKEN_FP16 constant is the fp32 figure for that family, so
    # assuming 4 bytes for a bf16 checkpoint prices it exactly 2x too high and
    # advertises half the window the machine can hold.
    element = (
        4
        if str(get("torch_dtype") or get("dtype") or "").lower()
        in (
            "float32",
            "fp32",
        )
        else 2
    )
    return 2 * layers * kv_heads * head_dim * element


#: Memory kept free for activations, prefill buffers and the tokenizer. A gate that
#: asks for the last byte of headroom fails on a machine that is otherwise fine.
ACTIVATION_RESERVE_BYTES = 1_073_741_824

#: Largest prompt that prefilled 3 times out of 3 on this pair.
#:
#: The peer is the 16 GiB half (11.84 GiB of Metal working set against this Mac's
#: 17.76) and holds most of the layers, so IT is the rank that runs out, and
#: `context_budget`'s local headroom arithmetic cannot see that.
#:
#: Measured with append-mode logs so every crash left a traceback. Every failure is
#: `[METAL] Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` on
#: rank 1, at `mx.eval` of the prompt cache:
#:
#:   25,031 OK   32,033 OK (3/3, swap 0.51-0.60)   33,033 OK   34,030 OK
#:   37,033 OK (once, not reproducible)           36,027 OOM x2 at 30,208
#:   37,026 OOM at 32,512                          40,028 OOM at 20,224
#:
#: Swap is NOT the bound: the 36k deaths happened at 51% swap. It only widens the
#: spread (32k failed twice at 67% and passed 3/3 at 51-60%). 32,000 is the largest
#: size with a clean 3/3, which is why the cap is that and not the 48,000 the
#: arithmetic claims.
SHARD_PREFILL_CEILING = 32_000

#: Ceiling when `SHARDLY_PREFILL_STEP` is lowered, which raises the wall by shrinking
#: transient attention memory per step. Measured at step 128: a 40,030-token prompt
#: completed with zero OOM against failures at every step-256 setting, and 46,026
#: still OOM'd at 36,992. 40,000 is the largest size actually proven at 128.
SHARD_PREFILL_CEILING_SMALL_STEP = 40_000

#: Fraction of the Metal working set a KV cache may occupy. The rest is weights,
#: activations and the OS.
KV_BUDGET_FRACTION = 0.35


@dataclass
class PullPlan:
    """What a pull will cost, decided before bytes move."""

    repo: str
    name: str
    revision: str
    total_bytes: int
    free_bytes: int
    #: Exact files to fetch. Empty means "fall back to the glob allowlist", which
    #: only happens when the tree listing failed.
    files: tuple[str, ...] = ()

    @property
    def fits(self) -> bool:
        return self.free_bytes - self.total_bytes >= DISK_HEADROOM_BYTES


def default_name(repo: str) -> str:
    """'mlx-community/Qwen3-8B-4bit' -> 'Qwen3-8B-4bit' (the last path segment)."""
    return repo.rstrip("/").rstrip("@").rsplit("/", 1)[-1]


#: `model-00001-of-00028.safetensors` -> ("model-", 1, 28).
_SHARD = re.compile(r"^(?P<stem>.*-)0*(?P<idx>\d+)-of-0*(?P<total>\d+)\.safetensors$")


def _shard_sets(paths: list[str]) -> dict[int, list[str]]:
    """Sharded safetensors grouped by the set size in their filename.

    A repo can publish several complete sets side by side (OBLITERATUS ships both
    an 18-file and a 28-file set). They are alternatives, not components: a glob
    allowlist downloads every one of them, which for that repo is 102 GiB where
    the model's own index asks for 52.
    """
    groups: dict[int, list[str]] = {}
    for path in paths:
        match = _SHARD.match(path)
        if match:
            groups.setdefault(int(match["total"]), []).append(path)
    return groups


def _index_shards(blob: object) -> set[str]:
    """Shard files named by a `model.safetensors.index.json` payload.

    `weight_map` is authoritative: it names exactly the files that hold this
    model's tensors, so anything else in the repo is a duplicate or a leftover.
    """
    if not isinstance(blob, dict):
        return set()
    weight_map = blob.get("weight_map")
    if not isinstance(weight_map, dict):
        return set()
    return {str(v) for v in weight_map.values() if str(v).endswith(".safetensors")}


def _hub_index(repo: str, revision: str) -> set[str]:
    """The repo's shard list, or an empty set when it has no index."""
    import json

    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo, "model.safetensors.index.json", revision=revision or None)
        return _index_shards(json.loads(Path(path).read_text()))
    except Exception:  # noqa: BLE001 - absent or unreadable index: decide without it
        return set()


def select_files(paths: list[str], indexed: set[str]) -> tuple[list[str], str]:
    """Choose the files one model needs. Returns (files, refusal).

    Order of authority:

    1. **The index.** If `model.safetensors.index.json` names its shards, those
       are the weights; every other safetensors file is a duplicate set or debris.
    2. **A single shard set.** Without an index, one set size in the filenames is
       unambiguous.
    3. **Refusal.** Several complete sets and no index is genuinely ambiguous —
       picking one would silently serve different weights from what the repo
       documents, so this refuses and names the sets instead.
    """
    wanted = [p for p in paths if _wanted(p)]
    sets = _shard_sets(wanted)

    if indexed:
        missing = indexed - set(wanted)
        if missing:
            return [], (
                f"the index names {len(missing)} shard(s) the allowlist would "
                f"not fetch, e.g. {sorted(missing)[0]}"
            )
        keep = [p for p in wanted if not _SHARD.match(p) or p in indexed]
        return keep, ""

    if len(sets) > 1:
        detail = ", ".join(f"{n} files (of-{n})" for n in sorted(sets))
        return [], (
            f"repo publishes {len(sets)} overlapping safetensors sets: {detail}, and "
            f"no model.safetensors.index.json to say which is current. Pass a "
            f"revision that has one, or delete the extra set from the repo."
        )

    return wanted, ""


def plan_pull(repo: str, *, name: str = "", revision: str = "") -> PullPlan:
    """Ask the Hub what a pull would download. Network call, no bytes moved."""
    from huggingface_hub import HfApi

    hub = HfApi()
    info = hub.model_info(repo, revision=revision or None)
    commit = info.sha or ""
    try:
        files = list(
            hub.list_repo_tree(
                repo,
                revision=commit or None,
                recursive=True,
            )
        )
    except Exception as exc:  # noqa: BLE001 - a size we cannot read is a refusal
        # The disk check below is the only thing standing between a 100 GiB repo
        # and a full disk. Falling through with an empty listing made
        # `total_bytes` 0, so the plan "fit" trivially and `pull` printed
        # "0 B to download". Refuse instead: the caller already reports the
        # exception as a user-facing error.
        raise ValueError(
            f"{repo}: cannot size the repository ({type(exc).__name__}: {exc}); "
            f"refusing to pull without knowing what it costs"
        ) from exc
    sizes = {str(getattr(item, "path", "")): int(getattr(item, "size", 0) or 0) for item in files}
    chosen, refusal = select_files(list(sizes), _hub_index(repo, commit))
    if refusal:
        raise ValueError(f"{repo}: {refusal}")
    total = sum(sizes.get(p, 0) for p in chosen)
    return PullPlan(
        repo=repo,
        name=name or default_name(repo),
        revision=commit,
        total_bytes=total,
        free_bytes=shutil.disk_usage(model_dir(name or default_name(repo)).parent).free,
        files=tuple(chosen),
    )


def _wanted(path: str) -> bool:
    """True when MLX's allowlist would download this file."""
    from fnmatch import fnmatchcase

    return any(fnmatchcase(path, pattern) for pattern in SHARDLY_ALLOW_PATTERNS)


def _patterns(plan: PullPlan) -> list[str]:
    """Exact filenames to fetch, or the glob allowlist when nothing was resolved."""
    return list(plan.files) or list(SHARDLY_ALLOW_PATTERNS)


def download(plan: PullPlan, *, local_dir=None) -> str:
    """Fetch the plan's files into the shared model directory. Returns the commit."""
    from huggingface_hub import snapshot_download

    target = local_dir or model_dir(plan.name)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        plan.repo,
        revision=plan.revision or None,
        local_dir=str(target),
        allow_patterns=_patterns(plan),
    )
    return plan.revision


def _local_index_shards(directory: Path) -> set[str]:
    """Shards named by a local snapshot's index, or empty when it has none."""
    import json

    try:
        blob = json.loads((directory / "model.safetensors.index.json").read_text())
    except (OSError, ValueError):
        return set()
    return _index_shards(blob)


def verify_complete(name: str, revision: str, *, repo: str = "", local_dir=None) -> None:
    """Raise unless the local snapshot is provably complete, without a network.

    The commit sha matters: with a branch name the library skips the check and
    returns any non-empty directory as if it were whole. `repo` is required for
    the same reason — `snapshot_download` cannot be called without it, so the
    earlier signature (which omitted it) raised `TypeError` on every call and the
    function was never wired into `pull`.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import IncompleteSnapshotError

    if not repo:
        raise ValueError(f"{name}: no repo id recorded, so completeness cannot be verified")
    if not revision:
        raise ValueError(
            f"{name}: no commit recorded, so completeness cannot be verified "
            f"offline; pull again to record one"
        )
    target = local_dir or model_dir(name)
    indexed = _local_index_shards(target)
    patterns = sorted(indexed) if indexed else list(SHARDLY_ALLOW_PATTERNS)
    try:
        snapshot_download(
            repo,
            revision=revision,
            local_dir=str(target),
            allow_patterns=patterns,
            local_files_only=True,
        )
    except IncompleteSnapshotError as exc:
        raise ValueError(f"{name}: incomplete snapshot at {exc.snapshot_path}") from exc


def test_model(
    cluster: Cluster, entry: ModelEntry, *, shell: Shell | None = None, mode: str = ""
) -> dict[str, bool]:
    """Run every gate this model's kind has. Returns gate -> passed.

    `mode` forces "single" or "shard"; empty decides by whether the weights fit
    this Mac. Sharding is otherwise never chosen by preference: it costs ~14% of
    decode speed and only earns that for a model which does not fit here.

    A non-LLM kind is delegated to its own runtime module: an image model is
    proven by two subprocess generations, not by `pair.start`, and calling the
    LLM gates on one would launch an mlx-lm server over mflux weights.
    """
    from . import kinds

    if kinds.normalize(entry.kind) != kinds.DEFAULT_KIND:
        # The one-shot runtimes live in the serving interpreter, exactly like the
        # LLM ones: the tool env has neither mflux nor Libra nor LTX.
        return kinds.test_entry(entry, python=str(VENV_PY), directory=kinds.gate_dir())

    shell = shell or Shell(cluster)
    path = entry_path(entry)
    results: dict[str, bool] = {}

    from . import packed

    if packed.is_packed(path):
        # A packed checkpoint has one runtime and one machine. The load, generate
        # and tools gates are identical; the memory and context gates are not, so
        # they use the checkpoint's own numbers instead of the mlx-lm estimates.
        results["memory"] = _gate_memory_packed(path)
        if not results["memory"]:
            return results
        log("gate load: starting the packed runtime")
        started = pair.start(cluster, path, shell=shell, mode="single")
        results["load"] = started.ok
        if not results["load"]:
            log(f"  load failed: {started.detail}")
            return results
        log("gate generate: one real completion")
        reply = api.chat(cluster, messages=[{"role": "user", "content": "Say OK."}], max_tokens=256)
        results["generate"] = reply.ok
        if not reply.ok:
            log(f"  generate failed: {reply.error}")
        log("gate tools: one tool call must parse")
        results["tools"] = _gate_tools(cluster, path)
        log("gate context: an agent-sized prompt must complete")
        results["context"] = _gate_context_packed(cluster, path)
        return results

    log(f"gate memory: checking per-rank fit for {path}")
    # Resolve the mode once, exactly as `pair.start` will, so the gate and the
    # server cannot disagree: with no explicit --mode this used to always assume
    # "shard", refusing a model that fits one Mac but not a clean two-way split.
    serving_mode = pair._serving_mode(path, mode)
    results["memory"] = _gate_memory(path, shell, mode=serving_mode)
    if not results["memory"]:
        # Everything after this needs the pair to survive a load, so a definite
        # memory failure stops here rather than OOM-killing a rank.
        return results

    log("gate load: starting both ranks")
    started = pair.start(cluster, path, shell=shell, mode=serving_mode)
    # In single-Mac mode the peer is legitimately absent, so requiring it would
    # fail every model that fits on one machine. `started.ok` already includes
    # the peer check when the pair is actually sharded.
    results["load"] = started.ok
    if not results["load"]:
        log(f"  load failed: {started.detail}")
        return results

    log("gate generate: one real completion")
    # 16 tokens is entirely consumed by a reasoning model's think block, which
    # reports finish_reason="length" with empty content. Give it room to finish
    # thinking and still answer.
    reply = api.chat(cluster, messages=[{"role": "user", "content": "Say OK."}], max_tokens=256)
    results["generate"] = reply.ok
    if not reply.ok:
        log(f"  generate failed: {reply.error}")

    log("gate tools: one tool call must parse")
    results["tools"] = _gate_tools(cluster, path)

    log("gate context: a realistic agent-sized prompt must complete")
    # The served path, not the entry's name: a model pulled to a non-default
    # directory has no weights under its derived one, which silently turned the
    # KV ceiling off for exactly the models it exists for.
    results["context"] = _gate_context(cluster, path, mode=serving_mode)

    return results


def _gate_memory(path: str, shell: Shell | None = None, *, mode: str = "shard") -> bool:
    """Weights per rank, plus KV allowance, under the serving budget.

    In `shard` mode the two ranks divide the layers, and the binding constraint
    is how many layers each can afford: the weights are per-layer, so a rank's
    capacity is `working_set * 0.55 / gib_per_layer`. The ranks need only cover
    the model *between* them. In `single` mode the whole model must fit this
    Mac, so a model too large for one Mac fails here rather than later.

    Dividing the weights evenly instead (what this gate used to require) rejects
    models the pair can serve: GLM-4.7-Flash is 15.70 GiB over 47 layers, 0.334
    GiB/layer. This Mac's 17.76 GiB takes 29 layers and the peer's 11.84 GiB
    takes 19 -- 48 for 47, so it fits -- but an even split asks the peer for
    7.85 GiB when it can afford 6.51.

    The 0.55 factor is measured, not assumed: a 15.7 GiB model at 7.85 GiB/rank
    loaded and then died on its first generation with a Metal
    `Insufficient Memory` command-buffer failure, while a 7.7 GiB model at
    3.87 GiB/rank ran fine.
    """
    weights = _weights_bytes(path)
    if not weights:
        return False
    if mode == "single":
        # Reuse the rule `fits_one_mac` already applies rather than inventing a
        # second one that could disagree with the serving decision.
        return pair.fits_one_mac(path)
    peer_ws = peer_working_set(shell)
    local_ws = pair.local_working_set()
    cluster = getattr(shell, "cluster", CLUSTER_DEFAULT)
    if local_ws <= 0:
        log("  memory: this Mac's Metal working set could not be read")
        return False
    if peer_ws <= 0:
        # Distinguish "no peer" from "peer unreachable": the fix differs, and a
        # bare `memory fail` sends the user looking for a model-size problem.
        log(
            "  memory: the peer's Metal working set could not be read — "
            + (
                "no peer is configured, so serve this model with --mode single"
                if not cluster.peer_configured
                else f"is the agent on {cluster.peer} answering?"
            )
        )
        return False

    # The ranks need only cover the model between them, but each must be able
    # to take a whole number of layers, so the usable total is the sum of the
    # two per-layer capacities rounded down.
    layers = _layer_count(path)
    if layers <= 0:
        # Without a layer count the per-layer capacity cannot be computed, so
        # fall back to the conservative even-split rule.
        return (weights / 2) <= peer_ws * SHARD_RANK_BUDGET

    per_layer = weights / layers
    usable = per_layer * (int(local_ws * 0.55 / per_layer) + int(peer_ws * 0.55 / per_layer))
    return usable >= weights


def _layer_count(path: str) -> int:
    """Layers in this model, from its config; 0 when it cannot be read."""
    try:
        with open(os.path.join(path, "config.json")) as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return 0
    for key in ("num_hidden_layers", "n_layers"):
        value = config.get(key) or config.get("text_config", {}).get(key)
        if isinstance(value, int) and value > 0:
            return value
    return 0


def _weights_bytes(path: str) -> int:
    """Bytes of weights, via the one recursive implementation.

    This used to sum only top-level `*.safetensors`, which reads 0 for every
    nested layout (an mflux pack, a tiered repo, a packed checkpoint). Two
    implementations of "how big are the weights" is how the memory gate and the
    pull refusal came to disagree, so this is now a delegate.
    """
    return pair.weights_bytes(path)


def local_working_set_of(python: str, shell: Shell | None = None) -> int:
    """The Metal ceiling of the interpreter `python`, run on THIS machine.

    The local half of `peer_working_set`. A process on a node can report its own
    ceiling with this, without ssh-ing back to rank 0. The budget is the one
    `peer_working_set` is given, so both halves time out together.
    """
    result = run_shell_local(
        shell or Shell(),
        f"{shlex.quote(python)} -",
        timeout=PROBE_BUDGETS["memory"],
        stdin=SHARDLY_WORKING_SET_PROBE,
    )
    return last_integer_line(result.stdout)


def peer_working_set(shell: Shell | None = None) -> int:
    """The peer's Metal ceiling in bytes.

    Asks the peer's agent, because the peer (16 GiB) is the binding constraint
    and its ceiling differs from this machine's. Returns 0 when the agent cannot
    answer — "unmeasurable" — which is the contract the memory gate already
    handles; the read path has no ssh branch.
    """
    answer = transport_answer(shell or Shell(), "memory")
    if answer is None:
        return 0
    return int_field(answer, "bytes", 0)


#: Architectures whose tool-call format mlx-lm cannot parse, so the `tools` gate
#: fails for a reason that is the RUNTIME's, not the model's.
#:
#: gpt-oss emits OpenAI's harmony format as raw text —
#: `<|channel|>commentary to=functions.get_time <|constrain|>json<|message|>{...}`
#: — and `mlx_lm.tool_parsers` ships no parser for it (0.32.2 has 16, none of
#: them harmony). The call is CORRECT; the server just never turns it into
#: `tool_calls`, and `_infer_tool_parser` has no harmony branch, so
#: `tool_parser` stays None. Measured: finish_reason "stop" with the raw
#: envelope in `content`.
UNPARSEABLE_TOOL_FORMATS = {"gpt_oss": "mlx-lm has no harmony tool parser"}


def _gate_tools(cluster: Cluster, path: str = "") -> bool:
    """A single trivial tool, and the model must return a parsed call."""
    tool = {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Return the current time in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    reply = api.chat(
        cluster,
        messages=[{"role": "user", "content": "What time is it in Paris? Use the get_time tool."}],
        tools=[tool],
        max_tokens=256,
    )
    if reply.tool_calls:
        return True
    # Distinguish "this model cannot call tools" from "this runtime cannot read
    # its tool format". Both fail the gate; only the first is about the model.
    from .config import model_type_of

    why = UNPARSEABLE_TOOL_FORMATS.get(model_type_of(path) if path else "")
    if why:
        log(
            f"  {why}; the call was emitted but stayed as text. This model "
            f"works for chat, not as an agent, until mlx-lm parses it."
        )
    return False


def resident_weights(path: str, mode: str = "") -> int:
    """Bytes of weights THIS Mac holds when serving `path` in `mode`.

    Not the same as the model's size. A pipelined model is split by layer, so
    each rank holds roughly its share; measured on GLM-4.7-Flash (15.70 GiB over
    47 layers) across this pair: rank 0 4.17 GiB and rank 1 4.53 GiB, not 15.70
    on either. Charging the full model to one Mac therefore understates the KV
    headroom of every sharded model by the other rank's share — and because the
    sharded models are the ones that did not fit in the first place, they lost
    the most: GLM's window was reported as 20,679 when the split leaves room for
    far more.

    Single-Mac serving holds the whole model, so it returns the full size.

    `mode` may be either vocabulary: the launcher's `shard`/`single`, or the
    plan's `pipeline`/`tensor`/`single`. Both mean "two ranks" for the two sharded
    spellings, and reading only `shard` silently charged the whole model to this
    Mac for exactly the models that are split — which is how `list` came to
    report the largest model as having the smallest window.
    """
    sharded = mode in ("shard", pair.SERVE_PIPELINE, pair.SERVE_TENSOR)
    total = pair.weights_bytes(path)
    if not sharded:
        return total
    layers = _layer_count(path)
    if layers <= 0:
        # Without a layer count the split cannot be sized; charge the whole model
        # rather than inventing half of it.
        return total
    # The pipeline split is contiguous layers, and mlx-lm gives each stage the
    # share its own memory can take. Use the same 0.55 per-rank budget the memory
    # gate uses, capped at the layer count so the two ranks together still cover
    # the model.
    working_set = pair.local_working_set() or 0
    per_layer = total / layers
    if not working_set:
        return total
    affordable = int((working_set * pair.SHARD_RANK_BUDGET) // per_layer) if per_layer else 0
    return int(min(layers, max(1, affordable)) * per_layer)


def prefill_ceiling(mode: str) -> int:
    """The largest prompt this pair can prefill in `mode`, or 0 when not sharded.

    0 is the whole "does not apply" answer: an unsharded (or unknown) mode has no
    pair term, so every caller guards with `if ceiling` and one comparison covers
    both "not sharded" and "unknown". Returning a number for single mode would
    silently cap a machine that has no peer at all.

    The peer is the 16 GiB half (11.84 GiB of Metal working set against this Mac's
    17.76) and holds most of the layers, so IT is the rank that runs out, and
    `context_budget`'s local headroom arithmetic cannot see that. Measured with
    append-mode logs so every crash left a traceback: a 40,028-token prompt killed
    rank 1 with
      [METAL] Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)
    at 20,224 tokens of prefill, while 37,033 had completed minutes earlier on the
    same pair. So cap at the last window actually proven here rather than at what
    this Mac's headroom suggests.

    The step is resolved HERE, never supplied: two callers able to pass different
    steps is the hazard `_effective_prefill_step` exists to close — a server
    started before the export runs at 256 while the configured value says 128, and
    trusting the configured one advertises the 40k wall for a server that dies at
    32k.
    """
    if not pair.is_sharded(mode):
        return 0
    from .pair import PREFILL_STEP_SIZE

    return (
        SHARD_PREFILL_CEILING_SMALL_STEP
        if _effective_prefill_step(PREFILL_STEP_SIZE) <= 128
        else SHARD_PREFILL_CEILING
    )


def context_budget(name: str, *, kv_bits: int | None = None, mode: str = "") -> int:
    """Prompt size the `context` gate should use, in tokens.

    `name` is a registry name or a weights path; both spellings reach this from
    `omp` and from the gate. Sizing has to use the directory the server will
    actually load, because a model pulled to a non-default `path` has no weights
    under its derived directory — reading 0 there skips the KV ceiling entirely
    for exactly the models that need it.

    `mode` matters: a sharded model holds only its share of the weights on this
    Mac, so charging the whole model to one machine understates the KV headroom
    of exactly the models that were too big to fit. See `resident_weights`.

    `kv_bits` is the cache width the run actually uses, as `pair.kv_bits_for`
    reports it — not the weights quantization. `None` means "not told", which
    prices at the documented 8-bit default; `0` means fp16 and must not be
    conflated with "unset" (the old `bits or 8` idiom did exactly that, pricing
    every fp16 run at 8 bits). The fp16 tier is derived from the model's own
    attention geometry by `kv_bytes_per_token`, because one constant describes
    only full-attention families and a mixed-attention model holds far less. An
    unknown width prices at 8-bit: that is the tier serving uses by default, and
    erring towards the more expensive price only ever shrinks the advertised
    window, never widens it past what the machine can hold.

    Two ceilings, both real: the model's own window, and what the KV cache can
    occupy once the weights are resident. The second is computed from actual
    headroom (`working_set - weights`), not from a flat fraction of the working
    set — a fraction ignores how large the model is, which is the whole question.

    A third, and the one this got wrong: swap already in use. The arithmetic above
    describes what the weights and cache would need on an otherwise-idle machine,
    and it is confident about windows that a loaded one cannot serve. Measured
    here: GLM-4.7-Flash advertised 48,000, prefill was fine at 28,032 tokens and
    killed the peer at 34,028 — with swap at 92% of 14 GiB from an unrelated Xcode
    build. The same model is documented to OOM at 47k during a 140k prefill while
    swap sat at 14.3 of 15.4 GB, and to pass once swap was reclaimed. So the
    pressure is not a footnote to the arithmetic, it decides whether the window is
    real. Advertising the full figure makes a loaded machine fail a turn the user
    was told would fit; halving it keeps ordinary agent turns working, and the
    caller can still raise it with `--context` after freeing memory.
    """
    window = _context_window(name)
    directory = str(weights_dir(name))
    working_set = pair.local_working_set() or 0
    weights = resident_weights(directory, mode) or 0
    if not working_set or not weights:
        return max(1024, min(CONTEXT_TARGET_TOKENS, window))

    if kv_bits is None:
        # Not told: ask the one authority for what this mode actually runs,
        # exactly as `pair.rank0_command` does when it decides whether to pass
        # `--kv-bits`. Defaulting to 8 here priced every fp16 run as quantized —
        # the whole of C5 — and it silently applied to `omp.omp_context_window`
        # (omp.py:300), which is THE advertise path: that caller passes no width,
        # so the fix would otherwise have reached only the `context` gate. An
        # unreadable config still answers KV_BITS (8) from `kv_bits_for`.
        kv_bits = pair.kv_bits_for(directory, mode=mode or pair.SERVE_SINGLE)
    if kv_bits == 0:
        # Derived from this model's attention geometry: one constant describes
        # only full-attention families, and a mixed-attention model holds far less.
        per_token = kv_bytes_per_token(directory)
    else:
        per_token = {
            4: KV_BYTES_PER_TOKEN_4BIT,
            8: KV_BYTES_PER_TOKEN,
        }.get(kv_bits, KV_BYTES_PER_TOKEN)

    headroom = max(0, working_set - weights - ACTIVATION_RESERVE_BYTES)
    affordable = int(headroom / per_token)
    budget = min(CONTEXT_TARGET_TOKENS, window, affordable)

    ceiling = prefill_ceiling(mode)
    if ceiling:
        # The arithmetic above describes this Mac. On a sharded load the peer is a
        # 16 GiB machine holding most of the layers, and it is the rank that dies;
        # see `prefill_ceiling` for the measurements. 0 means "not sharded", so
        # one guard covers both that and "unknown" — and `min(budget, 0)` would
        # collapse the window to the 1024 floor.
        budget = min(budget, ceiling)

    if _swap_pressure() >= pair.SWAP_DANGER:
        # Not scaled by how far over the line the machine is: a prefill that dies
        # takes the whole server with it, and the failure arrives minutes later as
        # a dropped connection. Under pressure, advertise a window that a
        # contended machine can still hold.
        budget = min(budget, CONTEXT_TARGET_TOKENS // 2)
    return max(1024, budget)


def _effective_prefill_step(configured: str) -> int:
    """The prefill step the model server is ACTUALLY running with.

    The ceiling is a function of this number, and the configured value is not it:
    `SHARDLY_PREFILL_STEP` is read at import, so a server started before the export
    (or by a different shell) runs at 256 while every later `context_budget` call
    in this process believes 128. That direction is the dangerous one — it
    advertises the 40k step-128 ceiling for a server whose measured wall is 32k,
    which is exactly the "omp planned a turn the server refused" failure.

    So ask the running server first and fall back to the configured value when
    nothing is up (a gate or a registration before `serve` has no server to ask).
    Indirected through a function so a test can pin it without a Mac.
    """
    try:
        from .cli import _server_argv
    except ImportError:  # pragma: no cover - only if cli grows a cycle
        return int(configured)
    argv = _server_argv()
    if "--prefill-step-size" in argv:
        at = argv.index("--prefill-step-size") + 1
        if at < len(argv):
            try:
                return int(argv[at])
            except ValueError:
                pass
    try:
        return int(configured)
    except ValueError:
        return 256


def _swap_pressure() -> float:
    """`pair.swap_pressure` — the swap reading a policy comparison can use.

    Unparseable output reads AT the line (`SWAP_DANGER`), not 0.0: that falls
    through `>=` below to halve the advertised window, which is the conservative
    answer for a machine nothing measured. Indirected through a function so the
    tests can pin the policy without a Mac.
    """
    return pair.swap_pressure()


def _gate_context(cluster: Cluster, name: str, *, mode: str = "") -> bool:
    """A realistic agent-sized prompt must complete with room for KV cache.

    `mode` is the mode the pair was actually started in, and both it and the
    cache width come from the same authority the server used, so the gate asks
    for a window this pair can hold rather than the whole-model figure.
    """
    kv = pair.kv_bits_for(str(weights_dir(name)), mode=mode or "single")
    target_tokens = context_budget(name, kv_bits=kv, mode=mode)
    log(f"  target {target_tokens} tokens")
    target_words = max(64, int(target_tokens / 1.4))
    filler = " ".join(["token"] * target_words)
    reply = api.chat(
        cluster,
        messages=[{"role": "user", "content": f"Reply with the single word DONE.\n\n{filler}"}],
        max_tokens=256,
        timeout=900.0,
    )
    return reply.ok


def _gate_context_packed(cluster: Cluster, path: str) -> bool:
    """An agent-sized prompt must complete on the packed runtime.

    The target is a fraction of the window `lamq serve` enforces, not of the
    checkpoint's advertised 1M-token training window: a request past `--context`
    is refused outright, so asking for more would fail a healthy server.
    """
    from . import packed

    budget = packed.context_window()
    target_tokens = max(1024, min(CONTEXT_TARGET_TOKENS, budget // 2))
    log(f"  target {target_tokens} tokens (served window {budget})")
    target_words = max(64, int(target_tokens / 1.4))
    filler = " ".join(["token"] * target_words)
    reply = api.chat(
        cluster,
        messages=[{"role": "user", "content": f"Reply with the single word DONE.\n\n{filler}"}],
        max_tokens=256,
        timeout=900.0,
    )
    return reply.ok


def _gate_memory_packed(path: str) -> bool:
    """Packed weights plus KV must fit this Mac's Metal working set.

    `fits_one_mac` applies the same budget (75% of the working set) that decides
    single-Mac serving for mlx-lm models. A packed checkpoint has no shard path,
    so failing here is the whole verdict rather than a reason to split.
    """
    weights = pair.weights_bytes(path)
    working_set = pair.local_working_set()
    if not weights:
        log("  no packed weights found (.npz / steering.safetensors)")
        return False
    if not working_set:
        return False
    fits = weights <= working_set * pair.SINGLE_RANK_BUDGET
    if not fits:
        log(
            f"  {human_gib(weights)} of packed weights exceeds the "
            f"{human_gib(int(working_set * pair.SINGLE_RANK_BUDGET))} "
            f"this Mac can serve"
        )
    return fits


def human_gib(nbytes: int) -> str:
    """Bytes as GiB with one decimal, for messages about memory gates."""
    return f"{nbytes / (1 << 30):.2f} GiB"


def _context_window(name: str) -> int:
    """Context length from the model's own config; 8192 when unreadable.

    Delegates to the registry's probe, which reads `text_config` as well as the
    top level. A multimodal wrapper (Bonsai nests 262144 tokens under
    `text_config`; Inkling nests 1048576) otherwise reports the fallback, and the
    `context` gate then verifies an 8k prompt against a 262k window.
    """
    from .registry import context_window

    return context_window(name) or 8192


def _models_root():
    """The models directory, resolved per call so tests can redirect it."""
    from .config import MODELS

    return MODELS


def list_rows() -> list[dict]:
    """One row per model directory, for `task ls`.

    A model whose config cannot be read is still listed, marked "unknown": a
    directory that exists but does not load is exactly what a user needs to see,
    and silently omitting it hides the problem.
    """
    rows: list[dict] = []
    root = _models_root()
    if not root.is_dir():
        return rows
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        facts = model_facts(path)
        if facts is None:
            rows.append(
                {
                    "name": path.name,
                    "arch": "?",
                    "kind": "unknown",
                    "layers": 0,
                    "gib": _weight_gib(path),
                }
            )
        else:
            rows.append(
                {
                    "name": path.name,
                    "arch": facts.arch,
                    "kind": facts.kind,
                    "layers": facts.layers,
                    "gib": facts.gib,
                }
            )
    return rows


@dataclass(frozen=True)
class ModelFacts:
    """What `task ls` shows about a model, and what the benchmark needs."""

    arch: str
    kind: str  # "MoE" or "dense"
    layers: int
    gib: float


#: Config keys that only appear on Mixture-of-Experts models. Converters are not
#: consistent: some drop `num_experts` and keep `moe_intermediate_size`.
_MOE_KEYS = ("num_experts", "n_routed_experts", "num_local_experts", "moe_intermediate_size")


def model_facts(path) -> ModelFacts | None:
    """Architecture, dense/MoE, layer count and weight size for a model.

    Dense vs MoE is called out because it decides what sharding costs: a
    30B-A3B MoE activates ~3B parameters per token, so its decode is already
    cheap per layer and splitting it adds a Thunderbolt round trip per stage
    without removing much work. A dense model does full work per layer, so
    halving the layer count removes real work. Measured on this pair: MoE keeps
    ~0.70-0.79x of its decode sharded, dense is at parity.

    Returns None when the config cannot be read, so a caller can skip a broken
    directory instead of reporting invented facts.

    A non-LLM pack (mflux image, LTX video, a TTS pack) has no `config.json` at
    all, so this returned None and `list` showed it as `kind=unknown` even though
    `kinds.kind_of_path` could name its runtime from its own artifacts. Those
    packs are reported with their runtime as the arch and no layer count, which
    is the truth: they are not transformer stacks and have nothing to shard.
    """

    path = Path(path)
    try:
        config = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        from . import kinds as kinds_module

        kind = kinds_module.kind_of_path(path)
        if kind == kinds_module.DEFAULT_KIND:
            return None
        return ModelFacts(arch=f"{kind} pack", kind="dense", layers=0, gib=_weight_gib(path))

    # Deliberately the opposite preference to `config.model_type_of`, which takes
    # the wrapper type first because that is what selects the mlx-lm module.
    # Here the *text* type describes the model being benchmarked: Inkling's
    # wrapper is `inkling2_loop` (vision + MTP) while its language model, which
    # is what runs, is `inkling2_loop_text`.
    text = config.get("text_config")
    if not isinstance(text, dict):
        text = {}

    arch = text.get("model_type") or config.get("model_type") or "?"
    layers = (
        config.get("num_hidden_layers")
        or config.get("n_layers")
        or text.get("num_hidden_layers")
        or text.get("n_layers")
        or 0
    )
    moe = any(key in config or key in text for key in _MOE_KEYS)
    return ModelFacts(
        arch=arch, kind="MoE" if moe else "dense", layers=layers, gib=_weight_gib(path)
    )


def _weight_gib(path: Path) -> float:
    """Total weight size under `path`, in GiB; 0 when it cannot be read.

    Delegates to `pair.sum_weight_bytes`, which is the one walk in the codebase:
    recursive (an mflux pack keeps its weights in `transformer/`, `text_encoder/`
    and `vae/`, so a top-level glob reads a 9.4 GB pack as 0 B) and tolerant of a
    single unreadable entry. A second copy here is how the two drift.
    """
    from .pair import sum_weight_bytes

    return sum_weight_bytes(path) / 2**30


def supports_sharding(path: str) -> tuple[bool, str]:
    """Whether this model's architecture implements `shard()` in mlx-lm.

    Only 24 of 137 model modules implement tensor parallelism. Starting a sharded
    server on one that does not costs a full cold load on both machines before
    failing with `The model does not support tensor parallelism but a
    tensor_group was provided`, which reads like a link problem.

    Ownership is resolved by **class inheritance**, not by text search: a module
    that subclasses a shardable model (`qwen3_5_moe.Model` extends
    `qwen3_5.Model`) inherits `shard()` and can be split, but the module's own
    source contains no `def shard`. A text check reported `qwen3_5_moe` as
    unshardable and refused a model the pair can serve.

    Returns (supported, reason).
    """
    from .config import capabilities, model_type_of

    model_type = model_type_of(path)
    if not model_type:
        return False, "config.json declares no model_type"

    facts = capabilities(model_type, VENV_PY)
    if not facts.get("found"):
        return False, (
            f"mlx-lm has no module for '{model_type}'; it is not an "
            f"architecture this runtime can load"
        )

    if not facts.get("shard_owner"):
        return False, (
            f"'{model_type}' implements no shard() in mlx-lm, so it cannot be split across ranks"
        )
    return True, ""
