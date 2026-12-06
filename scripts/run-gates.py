#!/usr/bin/env python3
"""Run the launchd gate suite under an interpreter that has pytest.

Why this exists rather than `python3 -m pytest` in the hook: the hook runs under
whatever `python3` PATH resolves to (here, Homebrew 3.15), which has no pytest.
The project's interpreter is the serving venv at `~/mlxshard/.venv`, and a
pre-commit hook must not assume it exists — a fresh clone, or a machine that has
not run `shardly install` yet, would then be unable to commit anything.

So: find a working interpreter, or skip loudly. A hook that blocks every commit
on a missing optional dependency is a hook everyone learns to `--no-verify`, and
then it guards nothing.

Exit: 0 when the gates pass OR cannot be run; 1 only when a gate actually fails.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

#: Candidate interpreters, most correct first. `MLXSHARD_PYTEST_PY` overrides.
CANDIDATES = [
    os.environ.get("MLXSHARD_PYTEST_PY", ""),
    str(Path.home() / "mlxshard" / ".venv" / "bin" / "python"),
    sys.executable,
]

GATES = ["tests/unit/test_launchd.py"]


def has_pytest(python: str) -> bool:
    if not python or not Path(python).exists():
        return False
    probe = subprocess.run(
        [python, "-c", "import pytest"], capture_output=True, check=False
    )
    return probe.returncode == 0


def main() -> int:
    for python in CANDIDATES:
        if not has_pytest(python):
            continue
        result = subprocess.run([python, "-m", "pytest", *GATES, "-q"], check=False)
        return result.returncode
    sys.stderr.write(
        "pytest-gates: no interpreter with pytest found; skipping the gate suite.\n"
        "  Install it in the serving venv (`shardly install`) or set MLXSHARD_PYTEST_PY.\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
