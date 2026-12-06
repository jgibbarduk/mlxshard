"""Packed LookAtMyQuant checkpoints: a second runtime behind the same command surface.

A packed checkpoint is not safetensors and `mlx_lm` cannot load it at all: the
weights are per-layer `.npz` members in a trellis format that only the
LookAtMyQuant runtime decodes, plus `steering.safetensors` for the tensors it
keeps at native precision. `lamq serve` exposes the same OpenAI surface
(`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/health`,
`/v1/models`), so everything above the launch — gates, omp entry, `run`, `ps` —
works unchanged.

Two things genuinely differ and are handled here rather than by branching in the
caller:

* **No sharding.** The runtime decodes on one machine; there is no ring, no
  rank 1, and no `shard()`. A packed model is always served on this Mac.
* **Weight size is not in safetensors.** Any probe that sums `*.safetensors`
  reads 0 bytes for a packed model, which reads as "does not fit" and fails the
  memory gate on a model that loads fine.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import (
    API_HOST,
    CLUSTER_DEFAULT,
    LAMQ_CONTEXT,
    LAMQ_PY,
    PACKED_FORMAT_PREFIX,
    Cluster,
)

#: Weights a packed checkpoint stores outside `.npz`.
EXTRA_WEIGHT_GLOBS = ("steering.safetensors",)


def is_packed(model_path: str | os.PathLike) -> bool:
    """True when this directory holds a packed-runtime checkpoint.

    Decided by `manifest.json`, not by name or by the absence of safetensors: a
    half-downloaded normal model has no safetensors either, and sending that to a
    runtime that cannot load it produces a confusing error instead of a clear one.
    """
    try:
        manifest = json.loads((Path(model_path) / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    fmt = manifest.get("format")
    return isinstance(fmt, str) and fmt.startswith(PACKED_FORMAT_PREFIX)


def weights_bytes(model_path: str | os.PathLike) -> int:
    """Bytes of packed weights, or 0 when there are none.

    A flat scan (the members sit directly in the checkpoint), through the same
    per-entry error policy as `pair.sum_weight_bytes`: one unreadable member
    must not zero a 12.7 GB total and send the model to a single-Mac plan.
    """
    from .pair import sum_weight_bytes

    return sum_weight_bytes(
        model_path, suffixes=(".npz",), names=EXTRA_WEIGHT_GLOBS, recursive=False
    )


def python_available() -> bool:
    """True when the packed runtime's interpreter exists."""
    return LAMQ_PY.is_file()


def serve_argv(
    cluster: Cluster = CLUSTER_DEFAULT,
    model_path: str = "",
    *,
    drafter: str = "",
    port: int | None = None,
) -> list[str]:
    """The `lamq serve` argv for a packed checkpoint.

    `--no-verify` is deliberately NOT passed: the runtime checks packed checksums
    at load, and a silently corrupted 12.7 GB download is exactly the failure a
    verification gate exists to catch.
    """
    argv = [
        str(LAMQ_PY),
        "-m",
        "runtime_mlx",
        "serve",
        model_path,
        "--host",
        API_HOST,
        "--port",
        str(port or cluster.api_port),
        "--context",
        str(LAMQ_CONTEXT),
        "--max-tokens",
        "8192",
    ]
    if drafter:
        argv += ["--drafter", drafter]
    return argv


def context_window() -> int:
    """Prompt + completion limit the packed server enforces.

    The checkpoint's config advertises a 1,048,576-token trained window, but the
    served limit is what a request is actually refused past, and that is the
    number clients must budget against.
    """
    return LAMQ_CONTEXT


def drafter_for(model_path: str | os.PathLike) -> str:
    """A DSpark drafter for this checkpoint, or "".

    Found by convention, because the drafters are published as their own repo and
    `mlx pull` names a pulled repo after its last path segment — so a drafter for
    `Foo-12.8GB` arrives as `Foo-drafter`, not `Foo-12.8GB-drafter`. Accepted
    layouts, most specific first: `<model>/drafter`, `<model>-drafter`, and any
    sibling `*-drafter` whose stem prefixes the model's name (longest stem wins,
    so `Foo-8.9GB-drafter` is preferred over `Foo-drafter` if both exist).

    The manifest format is the test in every case, so an unrelated directory of
    weights is not mistaken for one. A missing drafter is not an error: serial
    decoding is correct, just slower.
    """
    root = Path(model_path)
    candidates = [root / "drafter", root.parent / f"{root.name}-drafter"]

    # Resolve before listing siblings: a model directory may be a symlink into
    # an external store, so the drafter sits beside the *target*, not beside the
    # link in ~/shardly-cluster/models. Scanning the unresolved parent finds nothing
    # and silently drops to serial decoding.
    try:
        resolved = root.resolve()
    except OSError:
        resolved = root
    candidates.append(resolved.parent / f"{resolved.name}-drafter")
    try:
        siblings = list(resolved.parent.iterdir())
    except OSError:
        siblings = []
    prefixed = sorted(
        (
            p
            for p in siblings
            if p.is_dir()
            and p.name.endswith("-drafter")
            and resolved.name.startswith(p.name[: -len("-drafter")])
        ),
        key=lambda p: len(p.name),
        reverse=True,
    )
    candidates += prefixed

    for candidate in candidates:
        try:
            manifest = json.loads((candidate / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if not str(manifest.get("format", "")).startswith("inkling2-dspark"):
            continue
        weights = manifest.get("weights")
        if isinstance(weights, str) and (candidate / weights).is_file():
            return str(candidate)
    return ""
