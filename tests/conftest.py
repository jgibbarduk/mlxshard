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
        os.environ["PYTHONPATH"] = str(SRC) if not existing else f"{SRC}{os.pathsep}{existing}"

#: Set before mlxshard is imported, so `config.REGISTRY` is built from it.
_REGISTRY = Path(tempfile.mkdtemp(prefix="mlxshard-tests-")) / "registry.json"
os.environ.setdefault("MLX_REGISTRY", str(_REGISTRY))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_live_server_in_unit_tests(request, monkeypatch):
    """The running model server must not decide a test's answer.

    `models.context_budget` asks the LIVE argv for `--prefill-step-size` (a server
    started before the export runs at a stale step, so the live value is the
    honest one in production). In tests it is poison: four assertions about the
    32k-vs-40k ceiling started answering from whatever was serving on the
    developer's Mac - green on an idle machine, red the moment a pair was up at
    step 128, with a failure that read exactly like a code regression.

    Pinned for the whole suite, not per test: the next assertion to compute a
    budget would otherwise inherit the same machine dependence. A test that is
    ABOUT the live value opts out with `@pytest.mark.live_prefill_step`.
    """
    if request.node.get_closest_marker("live_prefill_step"):
        return
    from mlxshard import models

    def _configured(configured):
        try:
            return int(str(configured))
        except ValueError:
            return 256

    monkeypatch.setattr(models, "_effective_prefill_step", _configured)


@pytest.fixture(autouse=True)
def _no_real_ring_port_in_unit_tests(request, monkeypatch):
    """The machine's real ring port must not decide a test's answer.

    `Cluster.ring_port` defaults to `config.RING_PORT` (5555 unless
    `MLX_RING_PORT` says otherwise), and `pair.start` refuses to spawn when
    `_port_free` finds a listener on it. In tests `_port_free` is poison: it asks
    `lsof` about the machine's ACTUAL 5555, so anything else serving there — a
    real pair, a leftover rank 0, an unrelated listener — decides the result.
    Four assertions about other things started answering from that machine:

    * `test_rank1_launches_only_after_rank0_listens` — "rank 1 must still launch"
    * `test_start_fails_clearly_when_rank0_never_listens` — "never listened"
    * `test_single_mac_command_has_no_ring_environment` — start refused before
      the environment was even built
    * `test_start_accepts_a_context_estimate_and_applies_the_policy` — "a long
      context must shard"

    Each failure named the real port and read exactly like a `pair.start` or
    mode-policy regression, which is how a port collision hides a genuine bug.

    Pinned for the whole suite, not per test: the next assertion to touch the
    port would otherwise inherit the same machine dependence. `pair.start` keeps
    calling the real `_port_free`; only tests see this stub. A test that is ABOUT
    the refusal opts out with `@pytest.mark.live_ring_port`.
    """
    if request.node.get_closest_marker("live_ring_port"):
        return
    from mlxshard import pair

    monkeypatch.setattr(pair, "_port_free", lambda port, host="": True)
