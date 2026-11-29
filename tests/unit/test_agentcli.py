"""`mlxshard agent` and doctor's agent line, pinned by their output and codes.

The live probe is always injected: `test_agent.py` already owns real-server tests,
so what matters here is what the command SAYS for each answer an agent can give
— unreachable, 401, 403, 500, a healthy 200 — and that the three status states
never collapse into one line.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mlxshard import agentcli, agentclient, config, launchd
from mlxshard.exits import FAIL, OK


def _service(tmp_path: Path, *, exists: bool = True) -> launchd.Service:
    plist = tmp_path / "agent.plist"
    if exists:
        plist.write_bytes(b"plist")
    return launchd.Service(
        label="test.agent", plist=plist, log=tmp_path / "agent.log",
        keep_alive={"SuccessfulExit": False}, program=["/p"],
        working_dir=tmp_path, env={"PYTHONPATH": "/r"}, throttle_interval=10)


@pytest.fixture
def service(tmp_path, monkeypatch):
    built = _service(tmp_path)
    monkeypatch.setattr(agentcli, "agent_service", lambda: built)
    return built


def _answer(monkeypatch, result: agentclient.Result) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake(kind, *, method="GET", **kwargs):
        calls.append((kind, method))
        return result

    monkeypatch.setattr(agentclient, "command", fake)
    return calls


class TestStatusStates:
    def test_not_installed_is_its_own_line_and_not_a_problem(
            self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(agentcli, "agent_service",
                            lambda: _service(tmp_path, exists=False))
        assert agentcli.cmd_agent("status") == OK
        assert "not installed here" in capsys.readouterr().out

    def test_installed_but_not_loaded_is_not_answering(
            self, service, monkeypatch, capsys):
        monkeypatch.setattr(agentcli.launchd, "status",
                            lambda _s: (False, "not loaded"))
        _answer(monkeypatch, agentclient.Result(None, None))
        assert agentcli.cmd_agent("status") == FAIL
        out = capsys.readouterr().out
        assert "installed but not loaded" in out
        assert "answering" not in out

    def test_loaded_and_answering(self, service, monkeypatch, capsys):
        monkeypatch.setattr(agentcli.launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(
            200, {"version": "1.2.3", "uptime": 4.5}))
        assert agentcli.cmd_agent("status") == OK
        out = capsys.readouterr().out
        assert "loaded and answering" in out
        assert "1.2.3" in out

    def test_loaded_but_unreachable_is_a_failure(self, service, monkeypatch, capsys):
        monkeypatch.setattr(agentcli.launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(None, None))
        assert agentcli.cmd_agent("status") == FAIL
        assert "not answering" in capsys.readouterr().out


class TestInstall:
    def test_a_refused_bootstrap_is_not_reported_as_success(
            self, monkeypatch, capsys):
        plist = Path("/tmp/agent.plist")
        monkeypatch.setattr(agentcli.launchd, "install_agent",
                            lambda _r, _p: launchd.Installed(plist, False, "boom"))
        assert agentcli.cmd_agent("install") == FAIL
        captured = capsys.readouterr()
        assert "NOT running" in captured.err
        assert "installed" not in captured.out

    def test_a_loaded_install_reports_its_pieces(
            self, monkeypatch, capsys, tmp_path):
        plist = tmp_path / "agent.plist"
        monkeypatch.setattr(agentcli.launchd, "install_agent",
                            lambda _r, _p: launchd.Installed(plist, True))
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "agent.token")
        monkeypatch.setattr(config, "peer_config", lambda: "")
        assert agentcli.cmd_agent("install") == OK
        out = capsys.readouterr().out
        assert str(plist) in out
        assert "single-Mac mode" in out

    def test_a_permissive_token_refusal_is_a_failure(
            self, monkeypatch, capsys):
        def refuse(_r, _p):
            raise launchd.TokenRefused("chmod 600")

        monkeypatch.setattr(agentcli.launchd, "install_agent", refuse)
        assert agentcli.cmd_agent("install") == FAIL
        assert "chmod 600" in capsys.readouterr().err


class TestUninstall:
    def test_it_says_plainly_that_the_token_is_kept(
            self, service, monkeypatch, capsys):
        monkeypatch.setattr(agentcli.launchd, "uninstall", lambda _s: None)
        assert agentcli.cmd_agent("uninstall") == OK
        out = capsys.readouterr().out
        assert "token KEPT" in out
        assert "revoke" in out


class TestReload:
    def test_a_500_reads_as_a_failure(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(
            500, {"reloaded": False, "error": "token unreadable"}))
        assert agentcli.cmd_agent("reload") == FAIL
        err = capsys.readouterr().err
        assert "500 token unreadable" in err

    def test_success_reports_the_resolved_peer(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(
            200, {"reloaded": True, "peer": "10.99.0.2"}))
        assert agentcli.cmd_agent("reload") == OK
        assert "10.99.0.2" in capsys.readouterr().out

    def test_an_empty_peer_is_named_single_mac(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(200, {"reloaded": True, "peer": ""}))
        assert agentcli.cmd_agent("reload") == OK
        assert "single-Mac mode" in capsys.readouterr().out


class TestShutdown:
    def test_refused_is_a_failure(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(
            403, {"error": "/shutdown is loopback-only"}))
        assert agentcli.cmd_agent("shutdown") == FAIL
        assert "loopback-only" in capsys.readouterr().err

    def test_success_says_it_stays_stopped(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(200, {"shutting_down": True}))
        assert agentcli.cmd_agent("shutdown") == OK
        assert "stays stopped" in capsys.readouterr().out


class TestToken:
    def test_never_prints_the_bytes(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "agent.token"
        path.write_bytes(b"SECRET-TOKEN-BYTES")
        os.chmod(path, 0o600)
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", path)
        assert agentcli.cmd_agent("token") == OK
        captured = capsys.readouterr()
        assert "SECRET-TOKEN-BYTES" not in captured.out + captured.err
        assert str(path) in captured.out
        assert "0o600" in captured.out

    def test_a_permissive_token_is_a_failure(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "agent.token"
        path.write_bytes(b"x")
        os.chmod(path, 0o644)
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", path)
        assert agentcli.cmd_agent("token") == FAIL
        assert "chmod 600" in capsys.readouterr().err

    def test_a_missing_token_points_at_install(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "missing")
        assert agentcli.cmd_agent("token") == FAIL
        assert "agent install" in capsys.readouterr().err


class TestDoctorAgentCheck:
    """Six branches: no token, not loaded, unreachable, 401, 403, 200."""

    def test_no_token_is_not_a_problem(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "absent")
        assert agentcli.agent_check() == 0
        assert "not installed here" in capsys.readouterr().out

    def test_installed_but_not_loaded_names_the_fix(
            self, tmp_path, monkeypatch, capsys):
        token = tmp_path / "agent.token"
        token.write_bytes(b"x")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)
        monkeypatch.setattr(agentcli, "agent_service",
                            lambda: _service(tmp_path, exists=False))
        assert agentcli.agent_check() == 1
        assert "mlxshard agent install" in capsys.readouterr().out

    def test_loaded_unreachable_names_the_port(
            self, service, tmp_path, monkeypatch, capsys):
        token = tmp_path / "agent.token"
        token.write_bytes(b"x")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)
        monkeypatch.setattr(agentcli.launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(None, None))
        assert agentcli.agent_check() == 1
        assert f"port {config.AGENT_PORT}" in capsys.readouterr().out

    def test_401_names_the_token_file(self, service, tmp_path, monkeypatch, capsys):
        token = tmp_path / "agent.token"
        token.write_bytes(b"x")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)
        monkeypatch.setattr(agentcli.launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(401, {"error": "wrong token"}))
        assert agentcli.agent_check() == 1
        out = capsys.readouterr().out
        assert "401" in out and str(token) in out

    def test_403_carries_the_agents_message(
            self, service, tmp_path, monkeypatch, capsys):
        token = tmp_path / "agent.token"
        token.write_bytes(b"x")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)
        monkeypatch.setattr(agentcli.launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(
            403, {"error": "host 'evil.example' is not served"}))
        assert agentcli.agent_check() == 1
        assert "is not served" in capsys.readouterr().out

    def test_200_with_no_peer_says_single_mac_mode(
            self, service, tmp_path, monkeypatch, capsys):
        token = tmp_path / "agent.token"
        token.write_bytes(b"x")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)
        monkeypatch.setattr(config, "peer_config", lambda: "")
        monkeypatch.setattr(agentcli.launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(200, {"version": "1", "uptime": 1}))
        assert agentcli.agent_check() == 0
        assert "single-Mac mode" in capsys.readouterr().out
