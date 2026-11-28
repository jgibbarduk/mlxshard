"""Make the in-tree package importable for tests without installing it.

The package lives at src/mlxshard/. Every test and smoke harness used to do
`sys.path.insert(0, repo_root)` by hand -- 12 call sites, two of which hardcoded
an absolute checkout path and broke on any other machine. This module
replaces all of them: pytest imports conftest.py before collecting, so `uv run
pytest` works from a clean checkout with nothing installed.

Deliberately minimal: `pythonpath` in pyproject.toml's [tool.pytest.ini_options]
would do the same job in one line, but it is ignored by other runners (and by
`python -m pytest` from odd cwds), whereas this file works everywhere pytest does.

It also points the REGISTRY at a temp file, because the suite and the tool share
one. Tests that exercised `list` or `discover` persisted entries named after their
fixtures -- `m`, then `img` -- into the real `~/mlx-cluster/registry.json`, so
`mlxshard ls` showed phantom models with an empty path and 0 B.

Only the registry is redirected, not the whole cluster: several tests read the
real model directory (a transformer config, a checkpoint's layer count), so
relocating weights would fail them for a reason that has nothing to do with the
code under test.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

#: Also exported, not just inserted: two tests spawn `sys.executable -c "import
#: mlxshard..."` in a *child* process, which does not inherit sys.path. They
#: passed in a checkout where the package happened to be installed and failed in
#: a clean clone — the one environment a contributor starts from.
if SRC.is_dir():
    existing = os.environ.get("PYTHONPATH", "")
    if str(SRC) not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            str(SRC) if not existing else f"{SRC}{os.pathsep}{existing}"
        )

#: Set before mlxshard is imported, so `config.REGISTRY` is built from it.
_REGISTRY = Path(tempfile.mkdtemp(prefix="mlxshard-tests-")) / "registry.json"
os.environ.setdefault("MLX_REGISTRY", str(_REGISTRY))
