"""Plant two real bugs in the middle of the corpus, plus the tests that catch them.

The bugs are deliberately in `pkg/store/index.py`, which sorts mid-alphabet and so
sits mid-context: far from the question at the top and far from the failing-test
output at the bottom. Passing therefore requires retrieving the right region of a
~32k-token prompt, not matching a nearby pattern.

Both bugs are the kind a reviewer misses: an off-by-one that only breaks the last
element, and a divisor that is wrong by one but still returns a plausible number.
"""

from __future__ import annotations

from pathlib import Path

#: Module the bugs live in, chosen for its position in the assembled prompt.
TARGET = Path("pkg/store/index.py")

#: The correct body of `index_helper_0`, as generated.
CORRECT_HELPER = '''def index_helper_0(values: list[Index0]) -> float:
    """Aggregate a series of index values."""
    total = 0.0
    for value in values:
        total += value.weight
    return total / len(values) if values else 0.0'''

#: Same function with an off-by-one divisor. Returns 3.0 for [1,2,3] instead of 2.0.
BUGGY_HELPER = CORRECT_HELPER.replace("/ len(values)", "/ (len(values) - 1)")

#: A binary search whose upper bound excludes the last element.
LOCATE = '''def locate(sorted_values: list[float], target: float) -> int:
    """Binary search: return the index of `target`, or -1 if absent.

    Callers depend on finding the LAST element, which is the common case when
    searching a freshly appended series.
    """
    low, high = 0, len(sorted_values) - 2
    while low <= high:
        mid = (low + high) // 2
        if sorted_values[mid] == target:
            return mid
        if sorted_values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1'''

TESTS = '''"""Tests for the two functions callers rely on."""
import pytest

from pkg.store.index import Index0, index_helper_0, locate


def test_locate_finds_the_last_element():
    """Appending to a series then searching for it is the common case."""
    series = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert locate(series, 5.0) == 4


def test_locate_finds_a_middle_element():
    assert locate([1.0, 2.0, 3.0, 4.0, 5.0], 3.0) == 2


def test_locate_returns_minus_one_when_absent():
    assert locate([1.0, 2.0, 3.0], 9.0) == -1


def test_helper_averages_all_values():
    """The mean of three values is their sum over three, not over two."""
    values = [Index0(weight=1.0), Index0(weight=2.0), Index0(weight=3.0)]
    assert index_helper_0(values) == pytest.approx(2.0)
'''


def plant(root: Path) -> Path:
    """Apply the bugs and write the test file. Returns the test path."""
    target = root / TARGET
    source = target.read_text()
    if CORRECT_HELPER not in source:
        raise RuntimeError(f"{target} does not contain the expected helper body")
    target.write_text(source.replace(CORRECT_HELPER, BUGGY_HELPER + "\n\n\n" + LOCATE))
    tests = root / "test_target.py"
    tests.write_text(TESTS)
    return tests


def check_planted(root: Path) -> tuple[bool, str]:
    """Confirm the corpus really fails before asking the model anything."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "test_target.py", "-q"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    # A collection error (missing pytest, broken import) also returns non-zero but
    # proves nothing about the corpus. Require actual test outcomes: this once
    # reported "0 failing tests" as a pass because pytest was not installed.
    if "No module named" in output or "error during collection" in output:
        return False, f"could not run the suite: {output.strip()[-200:]}"
    failures = output.count("FAILED")
    if result.returncode == 0 or failures == 0:
        return False, (
            f"corpus did not fail as expected (exit {result.returncode}, "
            f"{failures} FAILED lines): {output.strip()[-200:]}"
        )
    return True, f"{failures} failing tests"
