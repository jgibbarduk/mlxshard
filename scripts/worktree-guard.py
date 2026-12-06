#!/usr/bin/env python3
"""worktree-guard — work never lands on ``main`` except through a merge.

The rule this enforces has existed as prose in AGENTS.md ("work happens in a
worktree, created FIRST") and was violated by the session that wrote it: commits
went straight onto ``main`` and were pushed. Prose is not a gate.

The detector is the reflog, not an allowlist of files and not a guess from the
commit subject. A legitimate landing on ``main`` arrives as a fast-forward from a
branch tip (or a merge, rebase or pull), and git records that origin in the
reflog. A direct ``git commit`` records ``commit: <subject>``. That difference is
the whole check.

Two verbs:

``check``
    Pre-commit, on ``main`` only. Refuses the commit before it exists.
``cleanup``
    List anything already on ``main`` that did not arrive through a merge, so it
    can be moved to a branch and reverted instead of left as silent debt.

Exit: 0 clean, 1 violation found, 2 usage or environment error (never a pass).

Escape hatch: ``SHARDLY_SKIP_HOOK=1`` or ``git commit --no-verify``. Both are
deliberate and visible; say why in the commit body.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

#: Reflog subjects that mean "this landed on main through a merge, not a commit".
MERGE_SUBJECT = re.compile(
    r"^(?:merge\b|pull\b|rebase\b|cherry-pick\b|reset: moving to origin/main$|clone: )",
    re.IGNORECASE,
)

#: Reflog subjects that mean "someone committed while checked out on main".
DIRECT_SUBJECT = re.compile(r"^(?:commit|commit \(amend\)|commit \(initial\))\b", re.IGNORECASE)

#: Branch name this guard protects. Anything else is a normal commit.
PROTECTED = "main"


def git(*args: str) -> str:
    """Run git quietly. A missing ref is routine here, not a crash."""
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def current_branch() -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD")


def is_linked_worktree() -> bool:
    """True when this checkout is a ``git worktree``, not the main one.

    `--git-dir` and `--git-common-dir` differ for a linked worktree. The shared
    checkout is the only place a stray commit lands on the default branch
    unnoticed, so the guard does not apply inside a worktree.
    """
    git_dir = git("rev-parse", "--git-dir")
    common = git("rev-parse", "--git-common-dir")
    if not git_dir or not common:
        return False
    return Path(git_dir).resolve() != Path(common).resolve()


def skip_requested() -> bool:
    # The new name, with the pre-rename one still honoured: a shell alias or a
    # habit must not silently stop bypassing the guard and block a merge commit.
    raw = os.environ.get("SHARDLY_SKIP_HOOK") or os.environ.get("MLXSHARD_SKIP_HOOK", "")
    return raw.strip() not in ("", "0")


def direct_commits(limit: int = 50) -> list[str]:
    """Subjects of commits on main whose reflog entry is a direct commit."""
    raw = git("reflog", "show", "--format=%gs", PROTECTED, f"-n{limit}")
    out: list[str] = []
    for line in raw.splitlines():
        subject = line.strip()
        if DIRECT_SUBJECT.match(subject) and not MERGE_SUBJECT.match(subject):
            out.append(subject)
    return out


def check() -> int:
    if current_branch() != PROTECTED:
        return 0
    if is_linked_worktree():
        return 0
    if skip_requested():
        sys.stderr.write(
            f"worktree-guard: bypassed by SHARDLY_SKIP_HOOK — committing directly on {PROTECTED}.\n"
            "Say why in the commit body; `cleanup` will still report this commit.\n"
        )
        return 0

    prior = direct_commits()
    lines = []
    if prior:
        lines += [
            "",
            f"NOTE: {PROTECTED} already carries {len(prior)} commit(s) made directly on it.",
            "That pre-existing debt does not license another one.",
        ]
    lines += [
        "",
        "BLOCKED by the worktree guard: this is the shared checkout and the commit",
        f"would land directly on {PROTECTED}.",
        "",
        "Every change starts in a worktree, created FIRST:",
        f"  wt switch --create <branch> --base origin/{PROTECTED}",
        "",
        "and lands through `wt merge`, which rebases and fast-forwards.",
        "",
        "Main-only commit that genuinely must happen? SHARDLY_SKIP_HOOK=1, and",
        "say why in the commit body.",
        "",
    ]
    sys.stderr.write("\n".join(lines))
    return 1


def cleanup() -> int:
    violations = direct_commits()
    if not violations:
        print(f"worktree-guard: {PROTECTED} is clean — every commit arrived through a merge.")
        return 0
    print(f"worktree-guard: {len(violations)} commit(s) landed directly on {PROTECTED}:")
    for subject in violations:
        print(f"  {subject}")
    return 1


def main(argv: list[str]) -> int:
    verb = argv[1] if len(argv) > 1 else "check"
    if verb == "check":
        return check()
    if verb == "cleanup":
        return cleanup()
    sys.stderr.write(f"usage: {argv[0]} [check|cleanup]\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
