"""Which cached models this pair can shard, and by which strategy.

Reports from the live model directories rather than a hardcoded list: an
earlier version read a table of Hugging Face repo ids, several of which are no
longer on disk, so it described models nobody had.

Shardability is asked of the real check (`supports_sharding`), which resolves
ownership by class inheritance in mlx-lm. Only 24 of 137 model modules
implement `shard()`, so starting a sharded server on one that does not costs a
full cold load on both Macs before failing in a way that reads like a link
fault.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlxshard.config import model_dir  # noqa: E402
from mlxshard.models import list_rows, supports_sharding  # noqa: E402


def main() -> int:
    rows = list_rows()
    if not rows:
        print("no models cached — run: task pull REPO=<hf-repo>")
        return 0
    print(f"{'MODEL':<36}{'KIND':<7}{'LAYERS':>7}  SHARDING")
    for row in rows:
        name = row["name"]
        ok, why = supports_sharding(model_dir(name))
        verdict = "pipeline (--pipeline)" if ok else f"no — {why}"
        print(f"{name:<36}{row['kind']:<7}{row['layers']:>7}  {verdict}")
    print()
    print("Sharded serving uses --pipeline; tensor parallel costs 3.5x on this pair.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
