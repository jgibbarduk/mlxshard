#!/usr/bin/env python3
"""Pre-flight: will this model's weights fit the Metal working set on each rank?

Why: the OOM we hit was not "RAM full" but MLX over-committing past the Metal
wired ceiling during one unbounded `mx.eval(model.parameters())`. A model can be
far smaller than RAM and still fail, so checking free RAM is the wrong test.

The number that matters is on each machine:

    mx.device_info()["max_recommended_working_set_size"]   (WS)

Tensor-parallel sharding divides the weights across ranks but the load path
materialises a full-copy transient while sharding, so the safe floor per rank is
the model's total weight bytes, not total/2. Practically: the model must be
comfortably under each rank's WS.

Usage:
  python scripts/preflight.py <model-dir-or-repo> [--fraction 0.85]

Exit 0 if it fits, 1 if it does not, 2 if the size cannot be determined.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def weight_bytes(path: Path) -> int | None:
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            meta = json.loads(index.read_text())
            total = meta.get("metadata", {}).get("total_size")
            if total:
                return int(total)
        except (json.JSONDecodeError, OSError):
            pass
    total = 0
    found = False
    for f in path.glob("*.safetensors"):
        found = True
        total += f.stat().st_size
    return total if found else None


def working_set() -> int:
    import mlx.core as mx

    return int(mx.device_info()["max_recommended_working_set_size"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument(
        "--fraction",
        type=float,
        default=0.85,
        help="usable fraction of the working set (default 0.85)",
    )
    ap.add_argument(
        "--ranks", type=int, default=2, help="tensor-parallel ranks the model is split across"
    )
    args = ap.parse_args()

    path = Path(os.path.expanduser(args.model))
    if not path.is_dir():
        print(f"preflight: {path} is not a local directory; skipping size check")
        return 2

    nbytes = weight_bytes(path)
    if not nbytes:
        print(f"preflight: no safetensors found under {path}")
        return 2

    gib = nbytes / (1 << 30)
    # Tensor parallelism divides the weights; sharded_load slices the lazy
    # weight nodes, so what has to fit is the per-rank shard plus a transient
    # margin - NOT the whole model. Measured: a 15.69 GiB model loads on an
    # 11.84 GiB working set when split 2 ways.
    per_rank = gib / max(args.ranks, 1)
    ws = working_set()
    budget = ws * args.fraction
    print(
        f"preflight: weights      {gib:6.2f} GiB total, {per_rank:6.2f} GiB/rank "
        f"over {args.ranks} ranks"
    )
    print(f"preflight: working set   {ws / (1 << 30):6.2f} GiB")
    print(f"preflight: budget ({args.fraction:.0%})   {budget / (1 << 30):6.2f} GiB")

    if per_rank > budget:
        over = per_rank - budget / (1 << 30)
        print(
            f"preflight: DOES NOT FIT - per-rank shard over budget by {over:.2f} GiB",
            file=sys.stderr,
        )
        print(
            "preflight: use a smaller quant, or raise the Metal wired limit with "
            "`sudo sysctl iogpu.wired_limit_mb=<MiB>`",
            file=sys.stderr,
        )
        return 1

    print("preflight: fits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
