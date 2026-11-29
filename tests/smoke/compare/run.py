"""Compare two models on identical coding tasks, graded by execution.

Not a benchmark: a small, honest head-to-head on the kind of task actually wanted
here — write a function, get it right, don't loop. Each reply is executed; an
answer that merely looks plausible scores zero.

Usage:
    python tests/smoke/compare/run.py --a <model-name> --b <model-name>

Each model is served in turn with `mlx use`, so this stops and starts the pair
between candidates and needs both to be verified.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from mlxshard import api, pair  # noqa: E402
from mlxshard.config import CLUSTER_DEFAULT  # noqa: E402

TASKS = [
    (
        "parse_duration",
        """Write a Python function `parse_duration(text)` that converts strings like
"1h30m", "45s", "2d4h" into total seconds. Support d, h, m, s. Raise ValueError
on garbage. Reply with code only.""",
        [
            ("1h30m", 5400),
            ("45s", 45),
            ("2d4h", 187200),
            ("1d", 86400),
        ],
    ),
    (
        "merge_intervals",
        """Write a Python function `merge_intervals(pairs)` that merges overlapping
closed intervals given as a list of (start, end) tuples, returning a sorted list.
Reply with code only.""",
        [
            ([(1, 3), (2, 6), (8, 10), (15, 18)], [(1, 6), (8, 10), (15, 18)]),
            ([(1, 4), (4, 5)], [(1, 5)]),
            ([], []),
        ],
    ),
]


def serve(name: str, mode: str = "") -> bool:
    """Make `name` the resident model, using the real CLI path.

    `mode` is forced rather than decided, so the two candidates are compared
    under identical conditions rather than under whatever the policy picks.
    """
    started = pair.start(CLUSTER_DEFAULT, str(_path_for(name)), mode=mode)
    return started.ok


def _path_for(name: str) -> Path:
    from mlxshard.config import model_dir

    return model_dir(name)


def extract(reply: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, re.DOTALL)
    return max(blocks, key=len) if blocks else reply


def grade(name: str, prompt: str, cases: list, timeout: float = 1200) -> dict:
    """Ask, then execute the answer against every case."""
    started = time.time()
    reply = api.chat(
        CLUSTER_DEFAULT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,
        timeout=timeout,
    )
    elapsed = time.time() - started
    source = extract(reply.text)
    result = {
        "model": name,
        "secs": round(elapsed, 1),
        "words": len(reply.text.split()),
        "finish": reply.finish_reason,
        # A reply that never terminates is a failure mode worth naming, not hiding.
        "degenerate": _loops(reply.text),
        "ok": False,
        "detail": "",
    }
    if not reply.ok:
        result["detail"] = f"request failed: {reply.error or reply.finish_reason}"
        return result

    harness = (
        source
        + "\n\n"
        + "\n".join(
            f"assert {name}({args!r}) == {want!r}, f'{{{name}({args!r})!r}} != {want!r}'"
            for args, want in cases
        )
    )
    proc = subprocess.run(
        [sys.executable, "-c", harness], capture_output=True, text=True, timeout=120
    )
    result["ok"] = proc.returncode == 0
    result["detail"] = (proc.stdout + proc.stderr).strip()[-200:]
    return result


def _loops(text: str, repeat: int = 8) -> bool:
    """True when the reply repeats a short chunk far more than prose would."""
    return bool(re.search(rf"(\w{{2,4}})\1{{{repeat - 1},}}", text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    args = parser.parse_args()

    rows = []
    for model in (args.a, args.b):
        # Forced single: both candidates fit one Mac, so the comparison measures
        # the quantizations rather than the transport. Sharding works for these
        # models -- measured on this pair -- but would add a per-token
        # Thunderbolt cost that differs by architecture.
        if not serve(model, mode="single"):
            print(f"cannot serve {model}", file=sys.stderr)
            return 2
        for func, prompt, cases in TASKS:
            row = grade(func, prompt, cases)
            row["model"] = model
            row["task"] = func
            rows.append(row)
            print(
                f"  {model:<34} {func:<16} "
                f"{'PASS' if row['ok'] else 'FAIL':<5} {row['secs']:>6.1f}s "
                f"{row['words']:>5} words"
                f"{'  DEGENERATE' if row['degenerate'] else ''}",
                flush=True,
            )

    print()
    for model in (args.a, args.b):
        mine = [r for r in rows if r["model"] == model]
        passed = sum(1 for r in mine if r["ok"])
        total = sum(r["secs"] for r in mine)
        print(
            f"{model}: {passed}/{len(mine)} tasks passed, {total:.0f}s total"
            f"{', looping' if any(r['degenerate'] for r in mine) else ''}"
        )
    pair.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
