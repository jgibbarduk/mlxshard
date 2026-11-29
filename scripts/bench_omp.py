"""Run `omp bench` against the serving pair and record it in the history.

`tests/smoke/mode_bench/*` measures the server with its own raw HTTP probes,
which is what you want when judging the *server*. This measures the same pair
through the *client an agent actually uses*, which answers a different
question: how fast a turn feels, including omp's own overhead, its prompt, and
TTFT from the caller's side.

omp reports per-run TTFT, duration and tok/s with p50/p95, and `--json` makes
that machine-readable. Recording those numbers in the same `benchmarks.db`
`task bench:matrix` writes keeps one history: `mlxshard history` then compares
a client-measured run against a raw-probe run without knowing which wrote it.

The profile decides which omp statistic maps to `decode_tps`. omp's
`tokensPerSecond` is wall-clock over the whole response (so it includes TTFT);
`generationTps` is the decode rate proper. `bench_history.decode_tps` means
decode, so `generationTps` is the honest mapping and `prefill_s` is TTFT.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlxshard import bench_history, models  # noqa: E402
from mlxshard.cli import _served_model_name, servable_context  # noqa: E402
from mlxshard.config import BENCH_HISTORY, model_dir  # noqa: E402


#: Where the model actually runs, for the history's `mode` column. Asked of the
#: fit answer rather than a flag, so a row cannot claim "shard" for a model that
#: was served alone on this Mac.
def _serving_mode(name: str) -> str:
    from mlxshard.pair import fits_one_mac

    return "single" if fits_one_mac(str(model_dir(name))) else "shard"


def _context(name: str, mode: str) -> int:
    """The window the pair is serving, not the model's trained window.

    The history's `ctx` column is what the measurement was taken at, and omp
    caps its prefill workload by the advertised window, so this is the ceiling
    the benchmark actually respected. Same function that fills omp's
    `contextWindow`, so the two cannot drift apart again.
    """
    from mlxshard.registry import with_disk

    entry = with_disk().get(name)
    return servable_context(entry, mode=mode) if entry else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="", help="registered model name; default: whatever is serving"
    )
    parser.add_argument(
        "--profile", default="chat", choices=("chat", "prefill", "generation", "mix")
    )
    parser.add_argument(
        "--runs", type=int, default=3, help="requests per model (omp default: 10 chat)"
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--history", type=Path, default=BENCH_HISTORY)
    parser.add_argument(
        "--dry-run", action="store_true", help="print omp's output but record nothing"
    )
    args = parser.parse_args(argv)

    name = args.model or _served_model_name()
    if not name:
        print("no model is serving — start one with: mlxshard use MODEL", file=sys.stderr)
        return 2

    cmd = [
        "omp",
        "bench",
        "mlx-shard/default_model",
        "--profile",
        args.profile,
        "--runs",
        str(args.runs),
        "--max-tokens",
        str(args.max_tokens),
        "--json",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    except FileNotFoundError:
        print("omp is not on PATH — install it, or run this where it is", file=sys.stderr)
        return 2
    if proc.returncode != 0:
        # omp exits non-zero when every run failed. Print its reason rather than
        # a bare exit code: the usual cause is a dead generation thread (404),
        # which the operator fixes by restarting the pair, not by retrying.
        print(proc.stderr.strip() or proc.stdout.strip(), file=sys.stderr)
        return proc.returncode

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        print(f"omp did not emit JSON:\n{proc.stdout[:2000]}", file=sys.stderr)
        return 2

    result = (payload.get("models") or [{}])[0]
    stats = result.get("stats")
    if not stats:
        errors = [r.get("error") for r in result.get("results") or [] if r.get("error")]
        print(f"no measurements for {name}: {'; '.join(errors) or 'no runs'}", file=sys.stderr)
        return 2

    ttft_ms = (stats.get("ttftMs") or {}).get("p50")
    decode = (stats.get("generationTps") or {}).get("p50")
    wall = (stats.get("tokensPerSecond") or {}).get("p50")
    facts = models.model_facts(model_dir(name))

    print(
        f"{name} [{args.profile}] "
        f"TTFT {ttft_ms:.0f}ms  decode {decode:.1f} tok/s  "
        f"wall {wall:.1f} tok/s  runs {args.runs}"
    )

    if args.dry_run:
        print("(dry run — nothing recorded)")
        return 0

    mode = _serving_mode(name)
    bench_history.record(
        args.history,
        {
            "model": name,
            "arch": facts.arch if facts else "",
            "kind": facts.kind if facts else "",
            "layers": facts.layers if facts else 0,
            "gib": facts.gib if facts else 0.0,
            "mode": mode,
            "ctx": _context(name, mode),
            "prefill_s": (ttft_ms / 1000) if ttft_ms else None,
            "decode_tps": decode,
            "repeat": args.runs,
        },
    )
    print(f"recorded in {args.history}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
