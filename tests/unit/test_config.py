"""The one safe integer reader for port/context environment variables.

`config` is imported by every command, including the peer-side and agent paths,
so a non-numeric preference used to raise `ValueError` from whichever module
imported first — every command died, and the traceback named `config.py` rather
than the variable at fault.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator

import pytest

from shardly import config


@pytest.fixture
def reloaded(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reload `config` with changed env, then restore the original constants."""
    try:
        importlib.reload(config)
        yield
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_a_non_numeric_port_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, reloaded: None
) -> None:
    monkeypatch.setenv("MLX_API_PORT", "notanumber")
    importlib.reload(config)
    assert config.API_PORT == 8420


def test_the_warning_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, reloaded: None, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SHARDLY_API_PORT", "notanumber")
    importlib.reload(config)
    err = capsys.readouterr().err
    assert "SHARDLY_API_PORT" in err
    assert "notanumber" in err


def test_the_warning_names_the_LEGACY_variable_when_that_is_what_was_set(
    monkeypatch: pytest.MonkeyPatch, reloaded: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rename must not send someone to edit the wrong line.

    `MLX_API_PORT` is still read (the old shell rc keeps working), so when that
    is the variable holding the bad value, that is the one the warning has to
    name — otherwise the user edits a `SHARDLY_` line they never wrote and the
    warning persists.
    """
    monkeypatch.delenv("SHARDLY_API_PORT", raising=False)
    monkeypatch.setenv("MLX_API_PORT", "notanumber")
    importlib.reload(config)
    err = capsys.readouterr().err
    assert "MLX_API_PORT" in err
    assert "SHARDLY_API_PORT" not in err.replace("MLX_", "")
    assert config.API_PORT == 8420


def test_a_valid_override_still_wins(monkeypatch: pytest.MonkeyPatch, reloaded: None) -> None:
    monkeypatch.setenv("MLX_API_PORT", "9999")
    importlib.reload(config)
    assert config.API_PORT == 9999


def test_an_empty_value_uses_the_default_silently(
    monkeypatch: pytest.MonkeyPatch, reloaded: None, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MLX_RING_PORT", "")
    importlib.reload(config)
    assert config.RING_PORT == 5555
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("name", "default", "attr"),
    [
        ("MLX_AGENT_PORT", 8422, "AGENT_PORT"),
        ("MLX_API_PORT", 8420, "API_PORT"),
        ("MLX_RING_PORT", 5555, "RING_PORT"),
        ("MLX_LAMQ_CONTEXT", 32768, "LAMQ_CONTEXT"),
    ],
)
def test_every_guarded_site_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    reloaded: None,
    name: str,
    default: int,
    attr: str,
) -> None:
    monkeypatch.setenv(name, "bad")
    importlib.reload(config)
    assert getattr(config, attr) == default
