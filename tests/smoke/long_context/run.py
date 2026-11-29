"""A real coding task at long context, graded and repeatable.

Pastes ~32k tokens of a generated project into one prompt, with the two failing
tests, and asks for the corrected module. The bugs sit mid-context, so passing
means retrieving across distance.

Grading is not "did it answer": the reply's code block is written back over the
module and the real test suite is run. A repair that looks plausible but does not
pass scores zero.

Usage:
    mlx use <name>                      # serve a verified model
    python tests/smoke/long_context/run.py [--tokens N] [--keep]

Exit code is 0 only when the suite goes green after applying the reply.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from mlxshard import api  # noqa: E402
from mlxshard.config import CLUSTER_DEFAULT  # noqa: E402

DEFAULT_ROOT = Path("/tmp/mlx-longctx")

PROMPT = """Here is a Python project. It has 2 failing tests.

{corpus}

### FILE: test_target.py
{tests}

### Failing test output
$ pytest test_target.py -q
{output}

Find the bugs and reply with the COMPLETE corrected contents of
pkg/store/index.py inside a single ```python block. The whole file, including
every dataclass it already defines — not just the functions you change."""


def build_corpus(root: Path) -> tuple[str, str, str]:
    """Generate, plant and confirm the corpus. Returns (corpus, tests, output)."""
    from generate import build
    from plant_bugs import check_planted, plant

    if root.exists():
        shutil.rmtree(root)
    project, modules = build(root)
    plant(project)

    ok, detail = check_planted(project)
    if not ok:
        raise SystemExit(f"corpus is not failing as expected: {detail}")

    files = sorted(p for p in project.rglob("*.py") if "test_" not in p.name)
    corpus = "\n\n".join(f"### FILE: {p.relative_to(project)}\n{p.read_text()}" for p in files)
    output = subprocess.run(
        [sys.executable, "-m", "pytest", "test_target.py", "-q"],
        cwd=project,
        capture_output=True,
        text=True,
    )
    print(
        f"corpus: {modules} modules, {len(corpus):,} chars "
        f"(~{len(corpus) // 35 / 100:.1f}k tokens), {detail}",
        flush=True,
    )
    return corpus, (project / "test_target.py").read_text(), output.stdout + output.stderr


def extract_code(reply: str) -> str:
    """The python block from a reply, or the whole reply if there is no fence."""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, re.DOTALL)
    return max(blocks, key=len) if blocks else reply


def grade(root: Path, reply: str) -> tuple[bool, str]:
    """Apply the reply to the module and run the real tests."""
    from plant_bugs import TARGET

    module = root / TARGET
    module.write_text(extract_code(reply))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "test_target.py", "-q"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0, (result.stdout + result.stderr).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true", help="keep the corpus for inspection")
    parser.add_argument("--max-tokens", type=int, default=3000)
    args = parser.parse_args()

    health = api.healthy(CLUSTER_DEFAULT)
    if not health:
        print(
            f"no server on :{CLUSTER_DEFAULT.api_port} — run `mlx use <name>` first",
            file=sys.stderr,
        )
        return 2

    corpus, tests, output = build_corpus(DEFAULT_ROOT)
    prompt = PROMPT.format(corpus=corpus, tests=tests, output=output[-1500:])

    started = time.time()
    reply = api.chat(
        CLUSTER_DEFAULT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=args.max_tokens,
        timeout=3000,
    )
    elapsed = time.time() - started
    if not reply.ok:
        print(f"request failed after {elapsed:.0f}s: {reply.error}", file=sys.stderr)
        return 1

    print(f"reply in {elapsed:.0f}s, {len(reply.text):,} chars", flush=True)
    passed, detail = grade(DEFAULT_ROOT, reply.text)
    print(detail[-1200:] if not passed else detail.splitlines()[-1])

    if not args.keep:
        shutil.rmtree(DEFAULT_ROOT, ignore_errors=True)

    if passed:
        print(f"PASS — long-context repair succeeded in {elapsed:.0f}s")
        return 0
    print(f"FAIL — the reply did not make the suite pass ({elapsed:.0f}s)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
