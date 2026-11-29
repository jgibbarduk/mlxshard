"""The shared child-result parser, and the sentinel that makes it findable.

One `RESULT_PREFIX` serves both runtimes (`image.py`, `config.py`). These tests
live here rather than in `test_image_runtime.py` because the parser is no longer
the image module's: a failure here breaks capability detection for every model,
so it belongs next to the contract rather than under one caller.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from mlxshard.proc import RESULT_PREFIX, parse_result, with_sentinel


class TestParseResultGatesOnTheReturnCode:
    """A failing run's stdout must never be read as a result."""

    def test_a_nonzero_exit_is_a_failure_even_with_a_result_line(self):
        stdout = RESULT_PREFIX + json.dumps({"path": "/a.png"})
        assert parse_result(1, stdout) is None

    def test_empty_stdout_is_none(self):
        assert parse_result(0, "") is None

    def test_success_without_the_sentinel_is_none(self):
        assert parse_result(0, "Peak MLX memory: 5.52 GB\n") is None

    def test_the_payload_is_parsed(self):
        payload = {"path": "/a.png", "width": 512, "height": 512, "seconds": 26.5, "peak_gib": 5.52}
        stdout = "step 8/8\n" + RESULT_PREFIX + json.dumps(payload) + "\n"
        assert parse_result(0, stdout) == payload

    def test_the_last_result_line_wins(self):
        """A retry or a stray earlier line must not shadow the real one."""
        stdout = (
            RESULT_PREFIX
            + json.dumps({"path": "/stale.png"})
            + "\n"
            + RESULT_PREFIX
            + json.dumps({"path": "/final.png"})
            + "\n"
        )
        assert parse_result(0, stdout)["path"] == "/final.png"

    def test_undecodable_payload_is_none_not_an_exception(self):
        assert parse_result(0, RESULT_PREFIX + "{not json") is None

    def test_a_non_object_payload_is_none(self):
        assert parse_result(0, RESULT_PREFIX + "[1, 2]") is None


class TestAPollutedStdoutIsStillReadable:
    """The live `olmo` bug: a library print before the JSON.

    `mlx_lm.models.olmo` prints "To run olmo install ai2-olmo: pip install
    ai2-olmo" on stdout while importing. `json.loads(stdout.strip())` raised on
    that line, `capabilities("olmo")` answered `found: False`, and a loadable
    architecture was reported as unsupported. The old shape is asserted first so
    the regression is pinned to the exact text that broke it.
    """

    JUNK = "To run olmo install ai2-olmo: pip install ai2-olmo"

    def test_the_bare_json_load_that_broke_it_still_fails(self):
        stdout = self.JUNK + "\n" + json.dumps({"found": True})
        with pytest.raises(ValueError):
            json.loads(stdout.strip())

    def test_the_sentinel_payload_after_the_junk_line_is_parsed(self):
        payload = {"olmo": {"found": True, "shard_owner": "", "has_pipeline": False}}
        stdout = self.JUNK + "\n" + RESULT_PREFIX + json.dumps(payload) + "\n"
        assert parse_result(0, stdout) == payload

    def test_junk_after_the_payload_does_not_hide_it(self):
        payload = {"found": True}
        stdout = RESULT_PREFIX + json.dumps(payload) + "\nSome warning\n"
        assert parse_result(0, stdout) == payload


class TestWithSentinel:
    """The child cannot import this package, so the constant is injected."""

    def test_the_injected_constant_is_this_modules(self):
        script = with_sentinel('print(RESULT_PREFIX + "{}")')
        namespace: dict = {}
        exec(compile(script, "<child>", "exec"), namespace)  # noqa: S102
        assert namespace["RESULT_PREFIX"] == RESULT_PREFIX

    def test_the_body_is_appended_unchanged(self):
        body = "x = 1\n"
        assert with_sentinel(body).endswith(body)

    def test_an_injected_child_round_trips_through_parse_result(self):
        """The two halves agree: a script built here is readable here."""
        script = with_sentinel(
            "import json\nprint(RESULT_PREFIX + json.dumps({'ok': 1}), flush=True)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        assert parse_result(completed.returncode, completed.stdout) == {"ok": 1}
