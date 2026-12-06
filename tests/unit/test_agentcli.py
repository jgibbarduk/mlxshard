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

from mlxshard import agent, agentcli, agentclient, cli, config, launchd
from mlxshard.exits import FAIL, OK, USAGE


def _service(tmp_path: Path, *, exists: bool = True) -> launchd.Service:
    plist = tmp_path / "agent.plist"
    if exists:
        plist.write_bytes(b"plist")
    return launchd.Service(
        label="test.agent",
        plist=plist,
        log=tmp_path / "agent.log",
        keep_alive={"SuccessfulExit": False},
        program=["/p"],
        working_dir=tmp_path,
        env={"PYTHONPATH": "/r"},
        throttle_interval=10,
    )


@pytest.fixture
def service(tmp_path, monkeypatch):
    built = _service(tmp_path)
    monkeypatch.setattr(agentcli, "agent_service", lambda: built)
    return built


@pytest.fixture
def token(tmp_path, monkeypatch):
    path = tmp_path / "agent.token"
    path.write_bytes(b"test-token\n")
    os.chmod(path, 0o600)
    monkeypatch.setattr(config, "AGENT_TOKEN_FILE", path)
    return path


def _answer(monkeypatch, result: agentclient.Result) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake(kind, *, method="GET", **kwargs):
        calls.append((kind, method))
        return result

    monkeypatch.setattr(agentclient, "command", fake)
    return calls


class TestStatusStates:
    def test_not_installed_is_its_own_line_and_not_a_problem(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(agentcli, "agent_service", lambda: _service(tmp_path, exists=False))
        assert agentcli.cmd_agent("status") == OK
        assert "not installed here" in capsys.readouterr().out

    def test_installed_but_not_loaded_is_not_answering(self, service, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (False, "not loaded"))
        _answer(monkeypatch, agentclient.Result(None, None))
        assert agentcli.cmd_agent("status") == FAIL
        out = capsys.readouterr().out
        assert "installed but not loaded" in out
        assert "answering" not in out

    def test_loaded_and_answering(self, service, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(200, {"version": "1.2.3", "uptime": 4.5}))
        assert agentcli.cmd_agent("status") == OK
        out = capsys.readouterr().out
        assert "loaded and answering" in out
        assert "1.2.3" in out

    def test_a_version_less_agent_renders_cleanly(self, service, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(200, {"uptime": 9}))
        assert agentcli.cmd_agent("status") == OK
        out = capsys.readouterr().out
        assert "version ?" not in out and "up ?s" not in out
        assert "loaded and answering (up 9s)" in out

    def test_loaded_but_unreachable_is_a_failure(self, service, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(None, None))
        assert agentcli.cmd_agent("status") == FAIL
        assert "not answering" in capsys.readouterr().out


class TestActionSurface:
    def test_unknown_action_is_a_usage_error(self, capsys):
        assert agentcli.cmd_agent("explode") == USAGE
        assert "unknown agent action" in capsys.readouterr().err


class TestInstall:
    def test_a_refused_bootstrap_is_not_reported_as_success(self, monkeypatch, capsys):
        plist = Path("/tmp/agent.plist")
        monkeypatch.setattr(
            agentcli.launchd, "install_agent", lambda _r, _p: launchd.Installed(plist, "boom")
        )
        assert agentcli.cmd_agent("install") == FAIL
        captured = capsys.readouterr()
        assert "NOT running" in captured.err
        assert "installed" not in captured.out

    def test_a_loaded_install_reports_its_pieces(self, monkeypatch, capsys, tmp_path):
        plist = tmp_path / "agent.plist"
        monkeypatch.setattr(
            agentcli.launchd, "install_agent", lambda _r, _p: launchd.Installed(plist)
        )
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "agent.token")
        monkeypatch.setattr(config, "peer_config", lambda: "")
        assert agentcli.cmd_agent("install") == OK
        out = capsys.readouterr().out
        assert str(plist) in out
        assert "single-Mac mode" in out
        # No peer: nothing is shared, so no sharing warning is printed.
        assert "sync --action token" not in out

    def test_a_permissive_token_refusal_is_a_failure(self, monkeypatch, capsys):
        def refuse(_r, _p):
            raise launchd.TokenRefused("chmod 600")

        monkeypatch.setattr(agentcli.launchd, "install_agent", refuse)
        assert agentcli.cmd_agent("install") == FAIL
        assert "chmod 600" in capsys.readouterr().err

    def test_an_unwritable_plist_is_reported_not_raised(self, monkeypatch, capsys):
        def unwritable(_r, _p):
            raise PermissionError("denied")

        monkeypatch.setattr(agentcli.launchd, "install_agent", unwritable)
        assert agentcli.cmd_agent("install") == FAIL
        assert "denied" in capsys.readouterr().err


class TestUninstall:
    def test_it_says_the_token_is_kept_and_does_not_promise_a_peer_copy(
        self, service, monkeypatch, capsys
    ):
        monkeypatch.setattr(launchd, "uninstall", lambda _s: None)
        assert agentcli.cmd_agent("uninstall") == OK
        out = capsys.readouterr().out
        assert "token KEPT" in out
        # The contract now: the peer keeps its copy and `sync token` unifies the
        # two, rather than promising the peer has none.
        assert "sync --action token" in out
        assert "does NOT yet have a copy" not in out

    def test_an_absent_plist_is_described_as_already_absent(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(agentcli, "agent_service", lambda: _service(tmp_path, exists=False))
        monkeypatch.setattr(launchd, "uninstall", lambda _s: None)
        assert agentcli.cmd_agent("uninstall") == OK
        assert "already absent" in capsys.readouterr().out


class TestReload:
    def test_a_500_reads_as_a_failure(self, monkeypatch, capsys):
        _answer(
            monkeypatch, agentclient.Result(500, {"reloaded": False, "error": "token unreadable"})
        )
        assert agentcli.cmd_agent("reload") == FAIL
        assert "500 token unreadable" in capsys.readouterr().err

    def test_success_reports_the_resolved_peer(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(200, {"reloaded": True, "peer": "10.99.0.2"}))
        assert agentcli.cmd_agent("reload") == OK
        assert "10.99.0.2" in capsys.readouterr().out

    def test_an_empty_peer_is_named_single_mac(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(200, {"reloaded": True, "peer": ""}))
        assert agentcli.cmd_agent("reload") == OK
        assert "single-Mac mode" in capsys.readouterr().out


class TestShutdown:
    def test_refused_is_a_failure(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(403, {"error": "/shutdown is loopback-only"}))
        assert agentcli.cmd_agent("shutdown") == FAIL
        assert "loopback-only" in capsys.readouterr().err

    def test_success_says_it_stays_stopped(self, monkeypatch, capsys):
        _answer(monkeypatch, agentclient.Result(200, {"shutting_down": True}))
        assert agentcli.cmd_agent("shutdown") == OK
        assert "stays stopped" in capsys.readouterr().out


class TestModelLifecycle:
    """`agent start`/`stop` are the SUPERVISED path to change the model's life.

    They go through the same ACTIONS tuple that builds the CLI's `Literal`, so
    the parser and the dispatch cannot disagree about which actions exist.
    """

    def test_the_actions_include_the_lifecycle_verbs(self):
        assert "start" in agentcli.ACTIONS and "stop" in agentcli.ACTIONS
        assert set(agentcli.ACTIONS) == {
            "install",
            "uninstall",
            "status",
            "reload",
            "shutdown",
            "token",
            "start",
            "stop",
        }

    def test_start_through_the_agent_prints_running(self, monkeypatch, capsys):
        calls = _answer(monkeypatch, agentclient.Result(200, {"action": "start", "running": True}))
        assert agentcli.cmd_agent("start") == OK
        assert ("start", "POST") in calls
        assert "model running" in capsys.readouterr().out

    def test_stop_through_the_agent_prints_stopped(self, monkeypatch, capsys):
        calls = _answer(monkeypatch, agentclient.Result(200, {"action": "stop", "running": False}))
        assert agentcli.cmd_agent("stop") == OK
        assert ("stop", "POST") in calls
        assert "model stopped" in capsys.readouterr().out

    def test_an_answered_start_that_is_not_running_is_a_failure(self, monkeypatch, capsys):
        """Reporting `running: false` after a start must not read as success."""
        _answer(monkeypatch, agentclient.Result(200, {"action": "start", "running": False}))
        assert agentcli.cmd_agent("start") == FAIL
        assert "did not report it started" in capsys.readouterr().err

    def test_an_unreachable_supervisor_exits_fail_without_claiming_success(
        self, monkeypatch, capsys
    ):
        _answer(
            monkeypatch,
            agentclient.Result(
                503, {"error": "the supervisor is not running; its launchd job is KeepAlive false"}
            ),
        )
        assert agentcli.cmd_agent("stop") == FAIL
        assert "supervisor is not running" in capsys.readouterr().err
        assert capsys.readouterr().out == ""


class TestToken:
    def test_never_prints_the_bytes(self, token, capsys, monkeypatch):
        # Pinned to single-Mac: the warning text depends on whether a peer
        # exists, and reading the developer's real config would make this test
        # pass or fail on their machine, not on the code.
        monkeypatch.setattr(config, "peer_config", lambda: "")
        assert agentcli.cmd_agent("token") == OK
        captured = capsys.readouterr()
        assert "test-token" not in captured.out + captured.err
        assert str(token) in captured.out
        assert "0o600" in captured.out
        # Two states, two claims. `agent token` on a single Mac must not warn
        # about a peer that does not exist; with a peer it must name the fix
        # verb rather than assert a sharing that has not happened yet.
        assert "sync --action token" not in captured.out

    def test_a_peer_install_names_the_sync_verb(self, token, capsys, monkeypatch):
        monkeypatch.setattr(config, "peer_config", lambda: "me@10.99.0.2")
        assert agentcli.cmd_agent("token") == OK
        out = capsys.readouterr().out
        assert "mlxshard sync --action token" in out
        assert "sync --action token" in out

    def test_an_empty_0600_token_is_refused_just_as_the_daemon_does(self, token, capsys):
        """The controller's reproduction: a diagnostic verb must not certify a
        token `_Token.load` refuses."""
        token.write_bytes(b"\n")
        assert agent._Token().load(token) is False
        assert agentcli.cmd_agent("token") == FAIL
        assert "is empty" in capsys.readouterr().err

    def test_a_permissive_token_is_a_failure(self, token, capsys):
        os.chmod(token, 0o644)
        assert agentcli.cmd_agent("token") == FAIL
        assert "chmod 600" in capsys.readouterr().err

    def test_a_missing_token_points_at_install_and_status(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "missing")
        assert agentcli.cmd_agent("token") == FAIL
        err = capsys.readouterr().err
        assert "agent install" in err
        assert "agent status" in err


class TestDoctorAgentCheck:
    """No plist and no token is the single-Mac OK; everything else is a problem."""

    def test_no_plist_no_token_is_not_a_problem(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(agentcli, "agent_service", lambda: _service(tmp_path, exists=False))
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "absent")
        assert agentcli.agent_check() == 0
        assert "not installed here" in capsys.readouterr().out

    def test_a_plist_without_a_token_is_a_problem(self, tmp_path, monkeypatch, capsys):
        """The daemon exits 2 and every request 401s; doctor must not shrug."""
        monkeypatch.setattr(agentcli, "agent_service", lambda: _service(tmp_path, exists=True))
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "absent")
        assert agentcli.agent_check() == 1
        out = capsys.readouterr().out
        assert "token is missing" in out
        assert "mlxshard agent install" in out

    def test_installed_but_not_loaded_names_the_fix(self, token, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(agentcli, "agent_service", lambda: _service(tmp_path, exists=False))
        assert agentcli.agent_check() == 1
        assert "mlxshard agent install" in capsys.readouterr().out

    def test_loaded_unreachable_names_the_port(self, service, token, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(None, None))
        assert agentcli.agent_check() == 1
        assert f"port {config.AGENT_PORT}" in capsys.readouterr().out

    def test_401_names_the_token_file(self, service, token, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(401, {"error": "wrong token"}))
        assert agentcli.agent_check() == 1
        out = capsys.readouterr().out
        assert "401" in out and str(token) in out

    def test_403_carries_the_agents_message(self, service, token, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(
            monkeypatch, agentclient.Result(403, {"error": "host 'evil.example' is not served"})
        )
        assert agentcli.agent_check() == 1
        assert "is not served" in capsys.readouterr().out

    def test_200_with_no_peer_says_single_mac_mode(self, service, token, monkeypatch, capsys):
        monkeypatch.setattr(config, "peer_config", lambda: "")
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        _answer(monkeypatch, agentclient.Result(200, {"version": "1", "uptime": 1}))
        assert agentcli.agent_check() == 0
        assert "single-Mac mode" in capsys.readouterr().out

    def _local_and_peer(self, monkeypatch, peer_result):
        """Local /health answers 200; the PEER half answers `peer_result`."""

        def fake(kind, *, method="GET", host="", **kwargs):
            if host:
                return peer_result
            return agentclient.Result(200, {"version": "1", "uptime": 1})

        monkeypatch.setattr(agentclient, "command", fake)

    def test_a_peer_401_is_a_token_problem_not_an_absent_peer(
        self, service, token, monkeypatch, capsys
    ):
        """The misdiagnosis this feature exists to kill: the local agent answers,
        the peer refuses the token, and doctor must not call that "rank down".

        `return 0` here is deliberate and must stay: a fresh pair has not run
        `sync token` yet, so failing doctor would make every new pair look
        broken. Every OTHER peer fault (403, unreachable, non-OK) does fail.
        """
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        monkeypatch.setattr(config, "peer_config", lambda: "me@10.99.0.2")
        self._local_and_peer(monkeypatch, agentclient.Result(401, {"error": "unauthorized"}))
        # Not a problem for THIS Mac: a fresh pair has not run the token sync.
        assert agentcli.agent_check() == 0
        out = capsys.readouterr().out
        assert "401" in out and "its token differs" in out
        assert "sync --action token" in out

    def test_a_peer_that_refuses_the_host_fails_doctor(self, service, token, monkeypatch, capsys):
        """A Host rejection is a real misconfiguration, not the fresh-pair state:
        the local half already fails for the equivalent condition."""
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        monkeypatch.setattr(config, "peer_config", lambda: "me@10.99.0.2")
        self._local_and_peer(monkeypatch, agentclient.Result(403, {"error": "host is not served"}))
        assert agentcli.agent_check() == 1
        assert "host is not served" in capsys.readouterr().out

    def test_a_configured_peer_that_is_asleep_fails_doctor(
        self, service, token, monkeypatch, capsys
    ):
        """A peer that cannot be reached is a fault doctor must count. The reason
        stays in the sentence so a target misconfiguration does not read as
        "peer asleep"."""
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        monkeypatch.setattr(config, "peer_config", lambda: "me@10.99.0.2")
        self._local_and_peer(monkeypatch, agentclient.Result(None, None, refused=True))
        assert agentcli.agent_check() == 1
        out = capsys.readouterr().out
        assert "unreachable: connection refused" in out
        assert "agent install --peer" in out

    def test_a_peer_server_error_is_not_health(self, service, token, monkeypatch, capsys):
        """A 500 is a broken peer, not a healthy one; it must never be reported
        as answering."""
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        monkeypatch.setattr(config, "peer_config", lambda: "me@10.99.0.2")
        self._local_and_peer(monkeypatch, agentclient.Result(500, {"error": "boom"}))
        assert agentcli.agent_check() == 1
        out = capsys.readouterr().out
        assert "NOT healthy" in out and "boom" in out
        assert "answering — peer" not in out

    def test_a_peer_200_with_a_malformed_body_is_not_health(
        self, service, token, monkeypatch, capsys
    ):
        """`Result.ok` requires a dict payload; a 200 with a non-dict body is a
        server fault, and the old fall-through printed "answering" for it."""
        monkeypatch.setattr(launchd, "status", lambda _s: (True, "running"))
        monkeypatch.setattr(config, "peer_config", lambda: "me@10.99.0.2")
        self._local_and_peer(monkeypatch, agentclient.Result(200, None))
        assert agentcli.agent_check() == 1
        out = capsys.readouterr().out
        assert "NOT healthy" in out
        assert "answering — peer" not in out


class TestStartUsesTheLifecycleBudget:
    """`mlxshard agent start` no longer times out at the 5 s probe default.

    The relay leg was budgeted at the supervisor's worst case, but the CLI's own
    `command(action, method="POST")` did not pass a timeout, so it took
    `DEFAULT_PROBE_BUDGET` (5 s). A cold load takes 4-18 s and a sharded start
    worst-cases at `START_BUDGET`, so the CLI printed "unreachable" while the
    model was still coming up. This drives the REAL transport with a stubbed
    socket and asserts the budget the CLI hands it, and that no timeout answer
    is rendered as unreachable.
    """

    def _slow_but_succeeding(self, monkeypatch, *, delay: float = 0.01):
        seen: dict[str, float] = {}

        class Response:
            status = 200

            def read(self) -> bytes:
                import json

                return json.dumps({"action": "start", "running": True}).encode()

        class FakeConnection:
            def __init__(self, _target, _number, timeout=None):
                seen["timeout"] = timeout

            def request(self, *_a, **_k):
                import time

                time.sleep(delay)

            def getresponse(self):
                return Response()

            def close(self) -> None:
                pass

        monkeypatch.setattr(agentclient.http.client, "HTTPConnection", FakeConnection)
        return seen

    def test_start_does_not_fall_back_to_the_probe_default(
        self, service, token, monkeypatch, capsys
    ):
        from mlxshard import supervisor
        from mlxshard.shell import DEFAULT_PROBE_BUDGET

        seen = self._slow_but_succeeding(monkeypatch)
        assert agentcli.cmd_agent("start") == OK
        assert seen["timeout"] >= supervisor.START_BUDGET
        assert seen["timeout"] > DEFAULT_PROBE_BUDGET
        captured = capsys.readouterr()
        assert "unreachable" not in captured.out + captured.err
        assert "model running" in captured.out


class TestAutostartSharesTheInstallPolicy:
    def test_a_refused_bootstrap_is_not_reported_as_success(self, monkeypatch, capsys):
        """The branch `cmd_autostart` gained had no test: deleting it passed."""
        monkeypatch.setattr(
            launchd, "install", lambda _s: launchd.Installed(Path("/tmp/a.plist"), "no")
        )
        assert cli.cmd_autostart("install") == FAIL
        captured = capsys.readouterr()
        assert "NOT running" in captured.err
        assert "installed" not in captured.out

    def test_a_loaded_install_prints_the_path(self, monkeypatch, capsys):
        monkeypatch.setattr(launchd, "install", lambda _s: launchd.Installed(Path("/tmp/a.plist")))
        assert cli.cmd_autostart("install") == OK
        assert "/tmp/a.plist" in capsys.readouterr().out
