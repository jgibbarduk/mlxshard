"""Detecting a live supervisor from `pgrep -f`, and the two traps in doing it.

Two defects are pinned here, both invisible to a pattern-only assertion:

1. `SUPERVISOR_PATTERN` is matched against a command line, so an unescaped `.`
   let `vim src/mlxshard/supervisor.py` read as a live supervisor and turned
   `use`/`serve` into silent no-ops (commit `c4eda17`).
2. The anchored pattern begins with `-m`, which `pgrep` parses as an option
   unless `--` separates it from the pattern; without the separator every call
   exits 2 with no output and detection is False unconditionally.

The table below catches (1). Only the argv pin catches (2): a table of strings
says nothing about how they reach `pgrep`.
"""

from __future__ import annotations

import re

import pytest

from mlxshard import pair

#: Real launch argv, the form the LaunchAgent and the CLI produce, plus the
#: editor command line that must not match.
COMMAND_LINES = [
    ("module invocation", "python -m mlxshard.supervisor --idle 300", True),
    ("cli subcommand with idle", "python -m mlxshard.cli supervisor --idle 0", True),
    ("cli subcommand bare", "python -m mlxshard.cli supervisor", True),
    (
        "absolute interpreter argv",
        "/opt/homebrew/opt/python@3.13/bin/python3.13 -m mlxshard.supervisor --idle 300",
        True,
    ),
    (
        "console script",
        "/Users/x/.venv/bin/mlxshard supervisor --idle 300",
        True,
    ),
    ("an editor with the file open", "vim src/mlxshard/supervisor.py", False),
    ("an editor on a backup of the file", "vim src/mlxshard/supervisor.py.bak", False),
    ("a log tail that merely contains the name", "tail -f mlx-supervisor.log", False),
    # The cross-review measured these as real false positives on the wider
    # second arm, where a false positive makes find_leaks call a HEALTHY server
    # an orphan that kill_leaks then kills. The arm now requires a path.
    ("a ripgrep over the repo", "rg mlxshard supervisor", False),
    ("a man page lookup", "man mlxshard supervisor", False),
    ("a grep with a path argument", "grep -rn mlxshard supervisor docs", False),
    ("a path argument alone", "/Volumes/Data/src/mlxshard/supervisor.py", False),
]


@pytest.mark.parametrize(
    ("_name", "command_line", "matches"),
    COMMAND_LINES,
    ids=[case[0] for case in COMMAND_LINES],
)
def test_the_pattern_reads_a_command_line(_name, command_line, matches):
    found = re.search(pair.SUPERVISOR_PATTERN, command_line) is not None
    assert found is matches


def _install_fake_pgrep(monkeypatch, command_lines: list[str]) -> list[list[str]]:
    """Stand in for `pgrep -f`, searching the real pattern over fixed commands.

    Returns the recorded argv of every `subprocess.run`, so a test can inspect
    the shape the module built rather than only its answer.
    """
    calls: list[list[str]] = []

    def run(argv, **_kwargs):
        calls.append(list(argv))
        if argv[0] != "pgrep":
            return pair.subprocess.CompletedProcess(argv, 0, "", "")
        if "--" not in argv:
            # Real `pgrep` parses a leading `-m` as an option and exits 2, which
            # is the showstopper. Mirrored here so a revert fails on behaviour,
            # not only on the argv assertion below.
            return pair.subprocess.CompletedProcess(argv, 2, "", "pgrep: unrecognized option '-m'")
        hits = [line for line in command_lines if re.search(argv[-1], line)]
        pids = "".join(f"{pid}\n" for pid in range(101, 101 + len(hits)))
        return pair.subprocess.CompletedProcess(argv, 0, pids, "")

    monkeypatch.setattr(pair.subprocess, "run", run)
    return calls


def test_pgrep_gets_the_separator_before_the_pattern(monkeypatch):
    """The pin that catches the showstopper.

    Revert the `--` and this fails, while every string-table test above still
    passes.
    """
    calls = _install_fake_pgrep(monkeypatch, ["python -m mlxshard.supervisor --idle 300"])
    assert pair.supervisor_running() is True
    pgrep_calls = [argv for argv in calls if argv[0] == "pgrep"]
    assert pgrep_calls
    for argv in pgrep_calls:
        assert argv == ["pgrep", "-f", "--", pair.SUPERVISOR_PATTERN]


def test_children_lookup_shares_the_same_invocation(monkeypatch):
    """`_supervisor_children` must not grow a second pgrep shape."""
    calls = _install_fake_pgrep(monkeypatch, ["python -m mlxshard.supervisor --idle 300"])
    pair._supervisor_children()
    pgrep_calls = [argv for argv in calls if argv[0] == "pgrep"]
    assert pgrep_calls == [["pgrep", "-f", "--", pair.SUPERVISOR_PATTERN]]


def test_an_editor_with_the_file_open_is_not_a_supervisor(monkeypatch):
    """Regression pin, end to end: the original defect's exact symptom."""
    _install_fake_pgrep(monkeypatch, ["vim src/mlxshard/supervisor.py"])
    assert pair.supervisor_running() is False
