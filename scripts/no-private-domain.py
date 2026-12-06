#!/usr/bin/env python3
"""Refuse a commit that names a private or internal domain.

This repository is public. A home domain, an internal hostname, or a personal
filesystem path in a committed file is a leak, and review has missed it before:
two launchd service labels shipped under a private ``net.<home>.*`` domain for
weeks, and the site documented them as if they were public names.

The check is deliberately narrow. It looks for the specific shapes that have
leaked or plausibly could — a private TLD, a ``net.``/``local.`` reverse-DNS
label, an internal hostname in a URL, and absolute home paths — not for
"anything that looks like a domain", which would drown a reader in false
positives and get the hook deleted.

Exit: 0 clean, 1 a leak was found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

#: File types worth scanning. A binary or a lockfile is noise, and a lockfile's
#: hashes trip every regex ever written for this.
EXTENSIONS = {
    ".py", ".md", ".mdx", ".toml", ".yml", ".yaml", ".json", ".jsonc",
    ".sh", ".bash", ".zsh", ".tape", ".txt", ".cfg", ".ini", ".mjs", ".js",
    ".ts", ".astro", ".css", ".html", ".plist",
}

#: Paths that legitimately contain a hostname or a home path: the guard's own
#: definition, this allowlist, and test fixtures that assert the detector works.
SKIP_PATHS = {
    "scripts/no-private-domain.py",
    "scripts/worktree-guard.py",
    ".pre-commit-config.yaml",
}

LEAKS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "private reverse-DNS label",
        # A launchd label or bundle id under net./local. that is not a domain the
        # project owns. `local.` is not a registrable TLD at all.
        re.compile(r"\b(?:net|local)\.[a-z0-9-]+\.[a-z0-9-]+", re.IGNORECASE),
        "use a label in a domain the project owns (dev.shardly.*)",
    ),
    (
        "internal hostname",
        # A hostname, not an attribute. `threading.local`, `self.local` and
        # `Shell.local` are Python; `mac-mini.local` and `host.local:8422` are
        # hosts. The discriminator is context: a scheme, a port, a path, an ssh
        # target, or an explicit `ssh`/`http` word on the line.
        #
        # A regex cannot tell those apart on the token alone, so this only fires
        # when the line also looks like it is talking about a network endpoint.
        re.compile(
            r"(?:https?://|ssh\s|\w+@|:\d{2,5}[/\s]|scp\s)\S*?"
            r"\b([a-z0-9][a-z0-9-]*\.(?:local|internal|lan)\b)"
        ),
        "internal hostnames do not resolve for anyone else",
    ),
    (
        "absolute home path",
        # `/Users/<name>` or `/home/<name>` in shipped text. Fine in a comment
        # about a measurement; not fine in anything a reader is told to run.
        re.compile(r"/(?:Users|home)/[A-Za-z][A-Za-z0-9_.-]+/[A-Za-z]"),
        "use ~ or a path the reader can resolve",
    ),
]

#: Lines allowed to contain a leak shape: the rule that defines it, and prose
#: that quotes one to explain the migration.
ALLOW_LINE = re.compile(r"noqa: private-domain|allow-private-domain")


def staged_or_tracked() -> list[Path]:
    """Files to scan: staged when there is an index, else everything tracked.

    A pre-commit hook sees staged paths in argv, but this check must also run on
    ``--all-files``, so it asks git rather than trusting one calling convention.
    """
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True, text=True, check=False,
    )
    names = [n for n in out.stdout.splitlines() if n.strip()] if out.returncode == 0 else []
    if not names:
        out = subprocess.run(
            ["git", "ls-files"], capture_output=True, text=True, check=False
        )
        names = out.stdout.splitlines() if out.returncode == 0 else []
    return [Path(n) for n in names if Path(n).suffix.lower() in EXTENSIONS]


def scan() -> int:
    findings: list[str] = []
    for path in staged_or_tracked():
        if str(path) in SKIP_PATHS or not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if ALLOW_LINE.search(line):
                continue
            for name, pattern, advice in LEAKS:
                match = pattern.search(line)
                if match:
                    findings.append(
                        f"  {path}:{number}  {name}: {match.group(0)}\n"
                        f"      {advice}"
                    )
    if findings:
        sys.stderr.write(
            "\nBLOCKED: this repository is public and these lines name something private.\n\n"
            + "\n".join(findings)
            + "\n\nIf a line must quote one (a migration note, a test fixture), add\n"
            "`allow-private-domain` on that line with a reason.\n\n"
        )
        return 1
    print("no-private-domain: clean")
    return 0


if __name__ == "__main__":
    sys.exit(scan())
