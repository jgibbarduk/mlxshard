"""Measure decode and prefill speed in one serving mode, or compare both.

The serving-mode rule needs a measured basis, not a guess from weights on disk.
A model that merely loads is not the same as one that leaves room to run: a
12.44 GiB model at 70% of the Metal working set decoded at 0.92 tok/s because
the kernel paged it, while the same model sharded ran at 9.95 tok/s.

Usage (from the repo root):

    python tests/smoke/mode_bench/run.py --model GLM-4.7-Flash-MLX-4bit --mode single
    python tests/smoke/mode_bench/run.py --model GLM-4.7-Flash-MLX-4bit --mode shard
    python tests/smoke/mode_bench/run.py --model GLM-4.7-Flash-MLX-4bit --compare

`--compare` restarts the pair in each mode and prints a table, so one command
answers "which mode is faster for this model on this hardware".

The prompts are fixed and the seed-free output is irrelevant: only timings are
compared, so runs are repeatable as long as the machine is comparably idle.
`--repeat` runs each prompt more than once and reports the spread, because a
single sample cannot distinguish "slow" from "paging that time".
"""

from __future__ import annotations

import argparse
import json
import os as _os
import statistics
import importlib.util
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from mlxshard.config import CLUSTER_DEFAULT, model_dir  # noqa: E402

API = f"{CLUSTER_DEFAULT.api_base}/v1/chat/completions"
HEALTH = f"{CLUSTER_DEFAULT.api_base}/health"
MODEL_ID = "default_model"

#: Fixed prompts, chosen for what they stress rather than what they ask.
#: `short` measures per-token latency with no prefill work; `long` measures
#: prompt processing, which is where a sharded pair can stall if the ranks
#: disagree; `code` is the realistic coding turn.
#:
#: `short` asks for 64 tokens, not 3: a 3-token reply is dominated by request
#: overhead and reported 0.14 tok/s cold, which says nothing about decode.
PROMPTS = {
    "short": ("Count from 1 to 40, one number per line.", 64),
    "code": ("Write a Python function that reverses a string.", 120),
    "long": (
        "Module:\n\n" + "\n".join(
            f"def fn{i}(a, b):\n    return a * {i} + b\n" for i in range(300)
        ) + "\n\nIn one short sentence, how many functions are defined?",
        40,
    ),
}


def ask(prompt: str, max_tokens: int, timeout: float = 300.0) -> dict:
    """One completion. Returns timings, or an error record; never raises."""
    payload = json.dumps({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }).encode()
    request = urllib.request.Request(
        API, data=payload, headers={"Content-Type": "application/json"}
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "seconds": time.time() - started}
    elapsed = time.time() - started
    usage = body.get("usage") or {}
    return {
        "seconds": elapsed,
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": usage.get("completion_tokens") or 0,
    }


def warm_up(name: str, prompt: str, max_tokens: int) -> None:
    """Discard one completion of the SAME SHAPE as the run being measured.

    mlx compiles a graph per prompt/output shape, so warming with `max_tokens=8`
    leaves the 64- and 120-token shape cold. Measured on GLM: the first 80-token
    run took 15.6 s (5.1 tok/s) and the next took 1.6 s (49.7 tok/s) -- a 10x
    swing with nothing changed but the graph. Warming per shape makes the
    reported number the steady state rather than the compile.
    """
    ask(f"# warm {time.time_ns()}\n\n{prompt}", max_tokens)


def measure(repeat: int) -> dict[str, list[dict]]:
    """Run every prompt `repeat` times against whatever is now serving.

    Each run gets a unique prefix. `mlx_lm.server` caches prompt prefixes, so
    repeating an identical prompt measured the cache, not the model: 4954
    tokens "processed" in 0.5 s is 4672 tok/s, which is a lookup, not a prefill.
    Changing the first line defeats the cache for the whole prompt.
    """
    results: dict[str, list[dict]] = {}
    for name, (prompt, max_tokens) in PROMPTS.items():
        warm_up(name, prompt, max_tokens)
        runs = [ask(f"# run {time.time_ns()}\n\n{prompt}", max_tokens)
                for _ in range(repeat)]
        results[name] = runs
        spreads = ", ".join(f"{r['seconds']:.1f}s" for r in runs)
        if any("error" in r for r in runs):
            errors = next(r["error"] for r in runs if "error" in r)
            print(f"  {name:<6} FAILED  {spreads}  {errors[:60]}")
        else:
            rate = median_rate(name, runs)
            unit = "prefill" if name == "long" else "decode"
            print(f"  {name:<6} {spreads}  {unit} {rate:.2f} tok/s")
    return results


def median_rate(name: str, runs: list[dict]) -> float:
    """Tokens per second from the median run, not the first.

    A single sample cannot tell "this mode is slow" from "the pager interfered
    that once", which is how a cold-start figure of 0.14 tok/s got compared
    against a warm 50 tok/s run in the first version of this benchmark.
    """
    key = "prompt_tokens" if name == "long" else "completion_tokens"
    rates = [r[key] / r["seconds"] for r in runs if r["seconds"] > 0 and r[key]]
    return statistics.median(rates) if rates else 0.0


def wait_ready(budget: float = 300.0) -> bool:
    """Block until the endpoint answers /health, or the budget ends."""
    deadline = time.time() + budget
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH, timeout=5) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2.0)
    return False


def serve(model: str, mode: str, *, pipeline: bool | None = None) -> bool:
    """Restart the pair in `mode` via the CLI (single source of truth).

    `pipeline` overrides the capability check, which exists only to compare
    pipelined sharding against tensor-parallel on the same model.
    """
    subprocess.run([sys.executable, "-m", "mlxshard.cli", "stop"], cwd=ROOT,
                   capture_output=True, text=True, check=False)
    env = None
    if pipeline is not None:
        env = {**_os.environ, "MLX_FORCE_PIPELINE": "1" if pipeline else "0"}
    subprocess.Popen(
        [sys.executable, "-m", "mlxshard.cli", "serve", model, "--mode", mode],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, start_new_session=True,
    )
    return wait_ready()


def pipeline_ab(model: str, repeat: int, path: Path) -> int:
    """Compare pipelined vs tensor-parallel sharding on the same model.

    Exists because the capability check that decides `--pipeline` has to be
    right in both directions: refusing it to an architecture that does not
    implement `pipeline()` is correct, but the flag is also worth more than the
    check suggests on architectures that *do*. One command, `repeat` runs per
    prompt, medians and half-spread printed, written to a report.

    Run it with `task bench:pipeline MODEL=<name>`.
    """
    print(f"== {model}: pipelined vs tensor-parallel sharding", file=sys.stderr)
    if not serve(model, "shard", pipeline=False):
        print("tensor-parallel arm did not become healthy", file=sys.stderr)
        return 1
    tensor = measure(repeat)
    print_comparison({"single": tensor, "shard": None})

    # A model with no pipeline() cannot serve this arm at all: rank 1 raises
    # "The model does not support pipelining but a pipeline_group was provided"
    # and rank 0 then answers 503 forever. That is the finding, not a failure of
    # the harness — report it and keep the tensor-parallel numbers.
    piped: dict | None = None
    if serve(model, "shard", pipeline=True):
        piped = measure(repeat)
    else:
        print("pipelined arm did not become healthy: this architecture has no "
              "pipeline(), so --pipeline cannot be used with it", file=sys.stderr)

    lines = [
        f"# Pipeline vs tensor-parallel sharding: {model}",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} with "
        f"`task bench:pipeline --repeat {repeat}`.",
        "",
        "| prompt | tensor-parallel | pipelined | pipeline / tensor |",
        "|---|---|---|---|",
    ]
    for name in PROMPTS:
        def rate(arm: dict | None, key: str = name) -> float | None:
            if not arm:
                return None
            runs = (arm.get(key) or [])
            if not runs or "error" in runs[0]:
                return None
            return median_rate(key, runs)

        t, p = rate(tensor), rate(piped)
        fmt = lambda v: f"{v:.2f} tok/s" if v else "unsupported"
        ratio = f"{p/t:.2f}x" if t and p else "—"
        lines.append(f"| {name} | {fmt(t)} | {fmt(p)} | {ratio} |")
    if piped is None:
        lines += [
            "",
            f"**`{model}` implements no `pipeline()`, so the `--pipeline` arm "
            "cannot start.** Rank 1 raises `The model does not support pipelining "
            "but a pipeline_group was provided` and rank 0 then answers HTTP 503 "
            "indefinitely. `mlx` therefore gates the flag on capability and serves "
            "this model tensor-parallel.",
        ]
    lines += ["", "## Raw timings", ""]
    for label, arm in (("tensor-parallel", tensor), ("pipelined", piped)):
        if not arm:
            lines.append(f"- **{label}**: not supported by this architecture")
            continue
        for name, runs in arm.items():
            times = ", ".join(f"{r['seconds']:.2f}s" for r in runs)
            lines.append(f"- **{label}** / {name}: {times}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"\nreport: {path}")
    return 0


def machine_state() -> dict:
    """Host and memory facts that make a timing reproducible or explainable."""
    import platform
    import shutil

    state = {
        "host": platform.node(),
        "chip": "",
        "memory_gib": 0.0,
        "free_percent": None,
        "swap_used_gib": None,
    }
    try:
        state["chip"] = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, check=False, timeout=5).stdout.strip()
        size = subprocess.run(["sysctl", "-n", "hw.memsize"],
                              capture_output=True, text=True, check=False,
                              timeout=5).stdout.strip()
        if size.isdigit():
            state["memory_gib"] = int(size) / 2**30
    except OSError:
        pass
    if shutil.which("memory_pressure"):
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True,
                             check=False, timeout=10).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                state["free_percent"] = line.rsplit(":", 1)[-1].strip()
    try:
        swap = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                              capture_output=True, text=True, check=False,
                              timeout=5).stdout
        if "used =" in swap:
            used = swap.split("used =", 1)[1].split("M", 1)[0].strip()
            state["swap_used_gib"] = float(used) / 1024
    except (OSError, ValueError):
        pass
    return state


def write_report(model: str, collected: dict, repeat: int,
                 path: Path) -> Path:
    """Write the comparison as markdown, with the numbers and their caveats.

    A benchmark that lives only in a terminal scrollback cannot be cited later,
    which is how a stale README claim about a deadlock survived long enough to
    steer `fits_one_mac`. The date, host, memory state and spread all go in.
    """
    state = machine_state()
    lines = [
        f"# Serving-mode benchmark: {model}",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by "
        f"`task bench:compare MODEL={model}`.",
        "",
        "## Machine",
        "",
        "| | |",
        "|---|---|",
        f"| Host | `{state['host']}` |",
        f"| Chip | {state['chip'] or 'unknown'} |",
        f"| Memory | {state['memory_gib']:.0f} GiB |" if state['memory_gib']
        else "| Memory | unknown |",
        f"| Free at start | {state['free_percent'] or 'unknown'} |",
        "| Swap used | "
        + (f"{state['swap_used_gib']:.1f} GiB"
           if state["swap_used_gib"] is not None else "unknown")
        + " |",
        f"| Runs per prompt | {repeat} |",
        "",
        "## Results",
        "",
        "| Prompt | Single Mac | Sharded | Ratio |",
        "|---|---|---|---|",
    ]
    for name in PROMPTS:
        cells, ratio = [], ""
        for mode in ("single", "shard"):
            runs = (collected.get(mode) or {}).get(name)
            if not runs or "error" in runs[0]:
                cells.append("failed")
                continue
            rate = median_rate(name, runs)
            unit = "prefill" if name == "long" else "decode"
            cells.append(f"{rate:.2f} tok/s {unit}")
        if len(cells) == 2 and all("tok/s" in c for c in cells):
            a, b = (float(c.split()[0]) for c in cells)
            if a > 0:
                ratio = f"{b/a:.2f}x"
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {ratio} |")

    lines += [
        "",
        "## Raw timings",
        "",
    ]
    for mode in ("single", "shard"):
        runs_by_prompt = collected.get(mode)
        if not runs_by_prompt:
            lines.append(f"- **{mode}**: did not serve")
            continue
        for name, runs in runs_by_prompt.items():
            times = ", ".join(f"{r['seconds']:.1f}s" for r in runs)
            errored = next((r["error"] for r in runs if "error" in r), "")
            suffix = f" — {errored}" if errored else ""
            lines.append(f"- **{mode}** / {name}: {times}{suffix}")

    lines += [
        "",
        "## How to read this",
        "",
        "- Decode (`short`, `code`) is per-token latency; prefill (`long`) is "
        "prompt processing, where a sharded pair can stall if ranks disagree.",
        "- A model that loads is not necessarily a model that runs: weights at "
        "70% of the Metal working set decoded at 0.92 tok/s on the 24 GiB Pro "
        "while the same model sharded ran at 9.95 tok/s.",
        "- Timing varies with what else the machine is doing. The free-memory "
        "figure above is the context for these numbers; a run at 7% free is "
        "measuring the pager, not the model.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="registered model name")
    parser.add_argument("--mode", choices=("single", "shard"),
                        help="measure the pair as it is already serving")
    parser.add_argument("--compare", action="store_true",
                        help="restart in each mode and print a comparison")
    parser.add_argument("--pipeline-ab", action="store_true",
                        help="compare pipelined vs tensor-parallel sharding on "
                             "this model (both arms forced, same prompts)")
    parser.add_argument("--repeat", type=int, default=1,
                        help="runs per prompt; >1 reports the spread")
    parser.add_argument("--report", type=Path, default=None,
                        help="write a markdown report here "
                             "(default: docs/benchmarks/<model>-<date>.md)")
    args = parser.parse_args()

    if not importlib.util.find_spec("mlxshard"):
        print(f"mlxshard not importable from {ROOT / 'src'}", file=sys.stderr)
        return 2
    if not model_dir(args.model).exists():
        print(f"model not on disk: {model_dir(args.model)}", file=sys.stderr)
        return 2

    if args.pipeline_ab:
        destination = args.report or (
            ROOT / "docs" / "benchmarks"
            / f"pipeline-ab-{args.model}-{time.strftime('%Y-%m-%d')}.md")
        return pipeline_ab(args.model, args.repeat, destination)

    if args.compare:
        collected = {}
        for mode in ("single", "shard"):
            print(f"== starting {args.model} in {mode} mode")
            if not serve(args.model, mode):
                print(f"  {mode}: did not become healthy", file=sys.stderr)
                collected[mode] = None
                continue
            collected[mode] = measure(args.repeat)
        print_comparison(collected)
        destination = args.report or (
            ROOT / "docs" / "benchmarks"
            / f"{args.model}-{time.strftime('%Y-%m-%d')}.md")
        written = write_report(args.model, collected, args.repeat, destination)
        print(f"\n== report: {written.relative_to(ROOT)}")
        return 0

    if not wait_ready(budget=10.0):
        print(f"nothing serving on {HEALTH}", file=sys.stderr)
        return 2
    print(f"== {args.model} as served now")
    measure(args.repeat)
    return 0


def print_comparison(collected: dict[str, dict[str, list[dict]] | None]) -> None:
    """Table of decode/prefill for each mode, for the prompts both completed."""
    print("\n== comparison")
    print(f"  {'prompt':<6} {'single':>18} {'shard':>18}   note")
    for name in PROMPTS:
        cells, note = [], ""
        for mode in ("single", "shard"):
            runs = (collected.get(mode) or {}).get(name)
            if not runs or "error" in runs[0]:
                cells.append("failed")
                continue
            rate = median_rate(name, runs)
            cells.append(f"{rate:.2f} tok/s")
        if len(cells) == 2 and all("tok/s" in c for c in cells):
            a = float(cells[0].split()[0])
            b = float(cells[1].split()[0])
            if a > 0 and b > 0:
                note = f"shard {b/a:.2f}x"
        print(f"  {name:<6} {cells[0]:>18} {cells[1]:>18}   {note}")


if __name__ == "__main__":
    raise SystemExit(main())
