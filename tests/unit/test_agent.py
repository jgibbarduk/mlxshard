"""Unit tests for the node agent and the atomic byte writer.

A real `ThreadingHTTPServer` on an ephemeral port answers every request, so
the assertions are about what the WIRE saw, not what a method returned: 401
without a token, 200 with one, 403 on a bad Host, and `/processes` proving the
pattern travelled as an argv element rather than inside a shell string.

`write_bytes_atomic` is pinned here because the token file's mode IS the secret:
a writer that publishes 0644 hands the bearer token to every local user.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import threading
import urllib.parse
from pathlib import Path

import pytest

from shardly import agent, agentclient, config, store

#: The checkout's `src`, so a spawned agent child imports THIS tree rather than
#: whatever `shardly` happens to be installed. `tests/conftest.py` computes the
#: same path and exports it for exactly this reason.
_SRC_ROOT = Path(__file__).resolve().parents[2] / "src"


class _Server:
    """One agent process' server, on an ephemeral port, with a test token."""

    def __init__(self, token_file, *, bind="127.0.0.1", addresses=None):
        holder = agent._Token()
        assert holder.load(token_file), holder.reason
        self.server = agent.AgentServer((bind, 0), agent.AgentHandler, holder, addresses=addresses)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def request(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        headers: dict | None = None,
        host: str | None = None,
        body: bytes | None = None,
    ) -> http.client.HTTPResponse:
        """A raw http.client call, so the Host header is under test control."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            sent: dict = {}
            if token is not None:
                sent["Authorization"] = f"Bearer {token}"
            if host is not None:
                sent["Host"] = host
            sent.update(headers or {})
            conn.request(method, path, headers=sent, body=body)
            return conn.getresponse()
        finally:
            conn.close()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture()
def token_file(tmp_path):
    path = tmp_path / "agent.token"
    path.write_bytes(b"test-token-123\n")
    os.chmod(path, 0o600)
    return path


@pytest.fixture()
def server(token_file, monkeypatch):
    # `_Token.load` resolves the path from `config` at CALL time, so patching the
    # config constant is what a real `/reload` sees — not `agent.AGENT_TOKEN_FILE`,
    # which no longer exists and whose old patch was inert.
    monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token_file)
    # An empty cached address list: tests dial loopback, which the Host
    # allowlist admits without consulting this machine's interfaces. Passing it
    # keeps the suite from forking `ifconfig` once per server — the very cost S5
    # removed from the request path.
    started = _Server(token_file, addresses=[])
    yield started
    started.close()


# --------------------------------------------------------------------------
# auth
# --------------------------------------------------------------------------


class TestAuth:
    def test_no_token_is_401(self, server):
        assert server.request("GET", "/health").status == 401

    def test_wrong_token_is_401(self, server):
        response = server.request("GET", "/health", token="nope")
        assert response.status == 401

    def test_empty_header_is_401_not_authenticated(self, server):
        """`compare_digest(b"", b"")` is True; an empty presented header must
        never reach that comparison. 401 exactly — "not 200" would pass for a
        403 from a Host check and prove nothing about the token path."""
        response = server.request("GET", "/health", headers={"Authorization": "Bearer "})
        assert response.status == 401

    def test_the_right_token_is_200(self, server):
        response = server.request("GET", "/health", token="test-token-123")
        assert response.status == 200
        body = json.loads(response.read())
        assert body["version"] == agent._VERSION

    def test_a_missing_token_file_refuses_to_start(self, tmp_path):
        holder = agent._Token()
        assert not holder.load(tmp_path / "absent")
        assert holder.reason

    def test_an_empty_token_file_refuses_to_start(self, tmp_path):
        path = tmp_path / "agent.token"
        path.write_bytes(b"\n")
        assert not agent._Token().load(path)

    def test_an_empty_token_does_not_authenticate(self, tmp_path):
        """The startup check, end to end: an empty token file keeps the server
        down rather than authenticating everything."""
        path = tmp_path / "agent.token"
        path.write_bytes(b"")
        os.chmod(path, 0o600)
        assert not agent._Token().load(path)

    def test_a_group_readable_token_file_refuses_to_start(self, tmp_path):
        path = tmp_path / "agent.token"
        path.write_bytes(b"secret")
        os.chmod(path, 0o644)
        assert not agent._Token().load(path)


# --------------------------------------------------------------------------
# host / origin
# --------------------------------------------------------------------------


class TestHostPolicy:
    def test_an_unexpected_host_is_403(self, server):
        response = server.request(
            "GET", "/health", token="test-token-123", host="evil.example.test"
        )
        assert response.status == 403

    def test_loopback_hosts_are_allowed(self, server):
        for host in ("127.0.0.1", "localhost"):
            assert server.request("GET", "/health", token="test-token-123", host=host).status == 200

    def test_a_cross_origin_request_is_403(self, server):
        response = server.request(
            "GET",
            "/models",
            token="test-token-123",
            headers={"Origin": "https://evil.example.test"},
        )
        assert response.status == 403

    def test_a_host_that_is_not_an_address_is_403(self, server):
        response = server.request("GET", "/health", token="test-token-123", host="not an address")
        assert response.status == 403


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------


class TestEndpoints:
    def test_state_shape(self, server):
        response = server.request("GET", "/state", token="test-token-123")
        assert response.status == 200
        body = json.loads(response.read())
        assert set(body) == {"running", "pid", "model"}

    def test_addresses_returns_all(self, server):
        response = server.request("GET", "/addresses", token="test-token-123")
        assert response.status == 200
        body = json.loads(response.read())
        assert isinstance(body["addresses"], list)

    def test_free_is_a_byte_count(self, server):
        response = server.request("GET", "/free", token="test-token-123")
        body = json.loads(response.read())
        assert isinstance(body["bytes"], int)

    def test_has_answers_a_name(self, server):
        pattern = urllib.parse.quote("Qwen3 8B")
        response = server.request("GET", f"/has?name={pattern}", token="test-token-123")
        body = json.loads(response.read())
        assert set(body) == {"present"}

    def test_an_unknown_endpoint_is_404_json(self, server):
        response = server.request("GET", "/nonsense", token="test-token-123")
        assert response.status == 404
        body = json.loads(response.read())
        assert "error" in body

    def test_the_server_header_leaks_nothing(self, server):
        response = server.request("GET", "/health", token="test-token-123")
        server_header = response.getheader("Server") or ""
        assert server_header.startswith(f"shardly-agent/{agent._VERSION}")
        assert "Python" not in server_header

    def test_memory_is_cached_until_refresh(self, server, monkeypatch):
        """The working set costs a Metal init; `/memory` answers from cache and
        only `?refresh=1` re-probes."""
        import shardly.models as models

        calls: list[str] = []

        def fake_local(python: str) -> int:
            calls.append(python)
            return 1

        monkeypatch.setattr(models, "local_working_set_of", fake_local)
        agent._MEMORY._bytes = None  # a fresh cache per test
        assert server.request("GET", "/memory", token="test-token-123").status == 200
        first = len(calls)
        assert server.request("GET", "/memory", token="test-token-123").status == 200
        assert len(calls) == first  # cached, not re-probed
        assert server.request("GET", "/memory?refresh=1", token="test-token-123").status == 200
        assert len(calls) == first + 1  # refresh busts it

    def test_a_stdlib_error_carries_a_json_body(self, server):
        """`error_content_type` only relabelled the header; the body stayed the
        stdlib's HTML page. An unsupported method goes through `send_error`, so
        this pins the body an API client actually parses."""
        response = server.request("PUT", "/health", token="test-token-123")
        assert response.status in (501, 400)
        assert response.getheader("Content-Type") == "application/json"
        assert "error" in json.loads(response.read())


# --------------------------------------------------------------------------
# the seam B1: every question the client can ask maps to a served endpoint
# --------------------------------------------------------------------------


class TestQuestionEndpointSeam:
    """The test the 544-test suite lacked.

    `StubTransport` answers at the QUESTION level, so a question whose name is
    not the server's path (`address` vs `/addresses`) was untestable there and
    returned a silent 404 live. This compares the two tables directly.
    """

    def test_every_get_question_maps_to_a_served_endpoint(self):
        for question, path in agentclient._ENDPOINTS.items():
            if question == "control":
                # Served by the SUPERVISOR, not the agent: the agent's /start
                # and /stop forward here through `agentclient.command`.
                from shardly import control

                assert path == control.CONTROL_PATH
            elif question in ("reload", "shutdown", "start", "stop"):
                assert path in agent.POST_ENDPOINTS, question
            else:
                assert path in agent.GET_ENDPOINTS, (
                    f"question {question!r} maps to {path!r}, which the server does not serve"
                )

    def test_the_client_question_table_and_the_server_routes_are_equal(self):
        """STRICT equality, not "every entry maps": a question the client can
        send that is missing here used to fall through `f"/{kind}"`, so
        `agent start` worked only by string coincidence and a rename would 404
        invisibly. `start`/`stop` were exactly that — absent from `_ENDPOINTS`,
        absent from this test, present in `agentcli._lifecycle`."""
        from shardly import control

        served = set(agent.GET_ENDPOINTS) | set(agent.POST_ENDPOINTS) | {control.CONTROL_PATH}
        assert {path for path in agentclient._ENDPOINTS.values()} == served
        # Every kind the code actually sends, named so a new verb cannot be
        # added to a caller without landing in the table.
        sent = {
            "health",
            "state",
            "memory",
            "models",
            "free",
            "address",
            "has",
            "processes",
            "reload",
            "shutdown",
            "start",
            "stop",
            "control",
        }
        assert sent <= set(agentclient._ENDPOINTS)

    def test_an_unknown_question_is_a_hard_error_not_an_invented_path(self):
        """The fallback would have dialled `/explode`; the server's 404 then hid
        the client bug behind a silent no-answer."""
        result = agentclient.command("explode")
        assert result.status is None
        assert "unknown question" in result.error()

    def test_the_address_question_reaches_the_addresses_endpoint(self, server):
        """End to end through the public client: the one mapping that used to
        404. `probe('address')` returning a payload is the property the 544-test
        suite never had."""
        assert agentclient._ENDPOINTS["address"] == "/addresses"
        answer = agentclient.probe("address", host="127.0.0.1", port=server.port)
        assert answer is not None, "probe('address') got no answer from a live server"
        assert isinstance(answer["addresses"], list)


# --------------------------------------------------------------------------
# /processes: the pattern is an argv element, never shell code
# --------------------------------------------------------------------------


class TestProcesses:
    def test_the_pattern_is_passed_as_an_argv_element(self, server, monkeypatch):
        """No shell string anywhere: `pgrep -f` receives the pattern as data."""
        seen: list[list[str]] = []

        class FakeShell:
            def local(self, cmd, *, timeout=120, stdin=None):
                seen.append(list(cmd))
                return subprocess.CompletedProcess(list(cmd), 0, "42\n", "")

        import shardly.shell as shell

        monkeypatch.setattr(shell.Shell, "local", FakeShell.local)
        pattern = urllib.parse.quote(r"mlx_lm\.server|x; rm -rf /")
        response = server.request("GET", f"/processes?pattern={pattern}", token="test-token-123")
        assert response.status == 200
        assert seen == [["pgrep", "-f", r"mlx_lm\.server|x; rm -rf /"]]
        assert json.loads(response.read()) == {"running": True, "pids": ["42"]}

    def test_a_nul_in_the_pattern_refuses_rather_than_raises(self, server, monkeypatch):
        import shardly.shell as shell

        monkeypatch.setattr(
            shell.Shell, "local", lambda *a, **k: pytest.fail("a NUL must be refused before execve")
        )
        pattern = urllib.parse.quote("a\x00b")
        response = server.request("GET", f"/processes?pattern={pattern}", token="test-token-123")
        assert response.status == 200
        assert json.loads(response.read()) == {"running": False, "pids": []}


# --------------------------------------------------------------------------
# verbs
# --------------------------------------------------------------------------


class TestReload:
    """The load-bearing verb of the token lifecycle, untested until now."""

    def test_a_new_token_takes_effect_after_reload(self, server, token_file):
        token_file.write_bytes(b"second-token\n")
        os.chmod(token_file, 0o600)
        body = json.loads(server.request("POST", "/reload", token="test-token-123").read())
        assert body["reloaded"] is True
        # The OLD token is gone, the new one works — the re-read is real, not a
        # report about a frozen import-time path.
        assert server.request("GET", "/health", token="test-token-123").status == 401
        assert server.request("GET", "/health", token="second-token").status == 200

    def test_a_failed_reread_keeps_the_old_token(self, server, token_file):
        """A reload that de-authenticates a live service is worse than one that
        does nothing: an empty token file must leave the working token in force
        AND report the failure as a non-200, so a client reading `Result.ok`
        does not mistake it for a clean reload."""
        token_file.write_bytes(b"")
        response = server.request("POST", "/reload", token="test-token-123")
        assert response.status == 500
        body = json.loads(response.read())
        assert body["reloaded"] is False and body["error"]
        # Still serving under the token that worked.
        assert server.request("GET", "/health", token="test-token-123").status == 200

    def test_reload_reports_the_peer_it_resolved(self, server, monkeypatch):
        monkeypatch.setattr(config, "peer_config", lambda: "peer@10.99.0.2")
        body = json.loads(server.request("POST", "/reload", token="test-token-123").read())
        assert body["peer"] == "peer@10.99.0.2"


class TestShutdown:
    def test_the_loopback_gate_covering_every_spelling(self):
        """`::1`, `::ffff:127.0.0.1` and all of 127/8 are loopback; a LAN
        address and garbage are not. String surgery would miss the IPv6 forms."""
        assert agent._loopback(("127.0.0.1", 0))
        assert agent._loopback(("127.5.5.5", 0))
        assert agent._loopback(("::1", 0, 0, 0))
        assert agent._loopback(("::ffff:127.0.0.1", 0, 0, 0))
        assert not agent._loopback(("10.99.0.1", 0))
        assert not agent._loopback(("not-an-address", 0))

    def test_a_refused_caller_gets_403_json(self, server, monkeypatch):
        """The gate, exercised through the verb: a client that arrives from a
        LAN address is refused even with a valid token — that is the whole point
        of refusing a non-loopback caller rather than falling through.

        `_loopback` itself is patched, NOT `ipaddress.ip_address`: patching the
        global also broke `_host_ok`, so the request was refused by the Host check
        before the gate ran and the test would pass with the gate deleted. The
        refusal REASON is asserted for the same reason.
        """
        monkeypatch.setattr(agent, "_loopback", lambda _addr: False)
        response = server.request("POST", "/shutdown", token="test-token-123", host="localhost")
        assert response.status == 403
        assert json.loads(response.read()) == {"error": "/shutdown is loopback-only"}

    def test_shutdown_succeeds_from_loopback_and_stops_the_server(self, server, token_file):
        response = server.request("POST", "/shutdown", token="test-token-123")
        assert response.status == 200
        server.thread.join(timeout=5)
        assert not server.thread.is_alive()

    def test_shutdown_without_a_token_is_401(self, server):
        assert server.request("POST", "/shutdown").status == 401

    def test_a_post_body_is_drained_so_the_response_survives(self, server):
        """`command(..., body=...)` is public. Unread, a body beyond the socket
        buffer resets the connection while the client is still writing, and a
        200 turns into `Result(None, None)` = unreachable. Draining makes the
        answer arrive."""
        big = b"x" * agent.AgentHandler.MAX_BODY
        response = server.request("POST", "/reload", token="test-token-123", body=big)
        assert response.status in (200, 500)  # token loads in the fixture
        json.loads(response.read())  # a complete JSON body arrived

    def test_an_oversized_body_is_refused_with_413(self, server):
        response = server.request(
            "POST", "/reload", token="test-token-123", body=b"x" * (agent.AgentHandler.MAX_BODY + 1)
        )
        assert response.status == 413
        assert "exceeds" in json.loads(response.read())["error"]


class TestModelLifecycleVerbs:
    """`/start` and `/stop` forward to the supervisor's one `/control` path.

    The agent lends its wider, token-authenticated listener; it does not own the
    model. These tests pin both halves: the relay, and the DISTINCT answer when
    the supervisor is not listening — pretence of success is the failure mode the
    verb exists to avoid.
    """

    def test_start_relays_the_supervisors_answer(self, server, monkeypatch):
        calls: list[dict] = []

        def fake(kind, **kwargs):
            calls.append({"kind": kind, **kwargs})
            return agentclient.Result(200, {"action": "start", "running": True})

        monkeypatch.setattr(agentclient, "command", fake)
        response = server.request("POST", "/start", token="test-token-123")
        assert response.status == 200
        assert json.loads(response.read()) == {"action": "start", "running": True}
        assert calls[0]["kind"] == "control"
        assert calls[0]["method"] == "POST"
        assert calls[0]["body"] == {"action": "start"}

    def test_stop_relays_the_supervisors_answer(self, server, monkeypatch):
        monkeypatch.setattr(
            agentclient,
            "command",
            lambda kind, **kw: agentclient.Result(200, {"action": "stop", "running": False}),
        )
        response = server.request("POST", "/stop", token="test-token-123")
        assert response.status == 200
        assert json.loads(response.read()) == {"action": "stop", "running": False}

    def test_a_refused_supervisor_is_answered_distinctly(self, server, monkeypatch):
        """A refused connection is the ONE absence: name launchd, which owns it."""
        monkeypatch.setattr(
            agentclient, "command", lambda kind, **kw: agentclient.Result(None, None, refused=True)
        )
        response = server.request("POST", "/start", token="test-token-123")
        assert response.status == 503
        message = json.loads(response.read())["error"]
        assert "supervisor is not running" in message
        assert "shardly autostart install" in message
        # KeepAlive is false for the supervisor, so claiming launchd will bring
        # it back would be a promise the plist does not make.
        assert "not restarted automatically" in message
        assert "launchd owns it" not in message

    def test_a_timeout_does_not_claim_the_supervisor_is_absent(self, server, monkeypatch):
        """A live supervisor mid-start outlasts any budget; a timeout is not
        absence, and saying so would be the wrong diagnosis this verb fights."""
        monkeypatch.setattr(
            agentclient,
            "command",
            lambda kind, **kw: agentclient.Result(
                None, {"error": "no answer within 700s", "timeout": True}
            ),
        )
        response = server.request("POST", "/start", token="test-token-123")
        assert response.status == 504
        message = json.loads(response.read())["error"]
        assert "did not answer within" in message
        assert "not running" not in message
        assert "shardly ps" in message

    def test_the_relay_budget_is_the_supervisors_worst_case(self, server, monkeypatch):
        from shardly.supervisor import START_BUDGET, STOP_BUDGET

        budgets: list[float] = []

        def fake(kind, **kwargs):
            budgets.append(kwargs["timeout"])
            return agentclient.Result(200, {"action": "x", "running": True})

        monkeypatch.setattr(agentclient, "command", fake)
        server.request("POST", "/start", token="test-token-123").read()
        server.request("POST", "/stop", token="test-token-123").read()
        assert budgets == [START_BUDGET, STOP_BUDGET]
        assert START_BUDGET >= 2 * 300 and STOP_BUDGET >= 180

    def test_a_supervisor_503_is_relayed_not_swallowed(self, server, monkeypatch):
        monkeypatch.setattr(
            agentclient,
            "command",
            lambda kind, **kw: agentclient.Result(
                503, {"error": "control is unavailable: token is empty"}
            ),
        )
        response = server.request("POST", "/stop", token="test-token-123")
        assert response.status == 503
        assert "token is empty" in json.loads(response.read())["error"]

    def test_the_verbs_require_the_token(self, server):
        assert server.request("POST", "/start").status == 401
        assert server.request("POST", "/stop").status == 401

    def test_a_supervisor_refusal_keeps_its_status_and_message(self, server, monkeypatch):
        monkeypatch.setattr(
            agentclient,
            "command",
            lambda kind, **kw: agentclient.Result(400, {"error": "unknown action 'explode'"}),
        )
        response = server.request("POST", "/start", token="test-token-123")
        assert response.status == 400
        assert "unknown action" in json.loads(response.read())["error"]


class TestTheCliLegGetsTheLifecycleBudget:
    """The CLI calls `command("start")` with NO timeout; the table must supply it.

    `agent.py`'s relay leg was budgeted at the supervisor's worst case, but the
    CLI's own `agentclient.command(action, method="POST")` fell through
    `timeout_for` to `DEFAULT_PROBE_BUDGET` (5 s). A cold load takes 4-18 s and a
    sharded start worst-cases at `START_BUDGET` (~660 s), so `shardly agent
    start` timed out at five seconds and printed "unreachable" while the model
    came up a minute later. The suite missed it because every test stubbed
    `agentclient.command` and the relay-budget test pinned only the AGENT leg.
    """

    def _timeout_passed(self, monkeypatch, kind: str) -> float:
        seen: dict[str, float] = {}

        class FakeConnection:
            def __init__(self, _target, _number, timeout=None):
                seen["timeout"] = timeout

            def request(self, *_a, **_k):
                raise ConnectionRefusedError

            def close(self) -> None:
                pass

        monkeypatch.setattr(agentclient.http.client, "HTTPConnection", FakeConnection)
        agentclient.command(kind, method="POST", host="127.0.0.1", port=1)
        return seen["timeout"]

    def test_start_with_no_explicit_timeout_uses_the_supervisor_start_budget(self, monkeypatch):
        from shardly import supervisor
        from shardly.shell import DEFAULT_PROBE_BUDGET

        budget = self._timeout_passed(monkeypatch, "start")
        assert budget == supervisor.START_BUDGET
        assert budget > DEFAULT_PROBE_BUDGET, "start must not use the probe default"

    def test_stop_with_no_explicit_timeout_uses_the_supervisor_stop_budget(self, monkeypatch):
        from shardly import supervisor
        from shardly.shell import DEFAULT_PROBE_BUDGET

        budget = self._timeout_passed(monkeypatch, "stop")
        assert budget == supervisor.STOP_BUDGET
        assert budget > DEFAULT_PROBE_BUDGET


class TestShutdownExitCode:
    def test_a_deliberate_shutdown_exits_zero(self, token_file, monkeypatch):
        """`KeepAlive: {SuccessfulExit: false}` restarts on a NON-ZERO exit and
        leaves a zero exit stopped, so the stop verb must exit 0 or launchd
        relaunches it within ThrottleInterval. Run a real process: `main` is the
        only place the exit code is chosen."""
        import socket
        import sys
        import time

        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token_file)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

        env = dict(os.environ)
        env["MLX_AGENT_PORT"] = str(port)
        env["MLX_AGENT_TOKEN"] = str(token_file)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(_SRC_ROOT), env.get("PYTHONPATH", "")) if p
        )
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; from shardly.agent import main; sys.exit(main())"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.time() + 10
            while time.time() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            result = agentclient.command(
                "shutdown", method="POST", host="127.0.0.1", port=port, timeout=5
            )
            assert result.ok, result.error()
            code = child.wait(timeout=10)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
        assert code == 0


# --------------------------------------------------------------------------
# S1: the error hook lives on the SERVER, where socketserver dispatches it
# --------------------------------------------------------------------------


class TestHandlerErrors:
    def test_the_hook_is_on_the_server_not_the_handler(self):
        """socketserver calls `BaseServer.handle_error`; an override on
        `AgentHandler` was dead code that never ran."""
        assert "handle_error" not in agent.AgentHandler.__dict__
        assert "handle_error" in agent.AgentServer.__dict__

    def test_a_raising_handler_logs_one_line_not_a_traceback_wall(
        self, server, monkeypatch, capsys
    ):
        def boom(_params):
            raise ValueError("kaboom")

        monkeypatch.setattr(agent.AgentHandler, "_health", staticmethod(boom))
        with pytest.raises((http.client.RemoteDisconnected, ConnectionError)):
            server.request("GET", "/health", token="test-token-123")
        err = capsys.readouterr().err
        assert "raised ValueError: kaboom" in err
        assert "Traceback" not in err

    def test_the_thread_cap_refuses_beyond_its_ceiling(self, server):
        """`timeout` bounds duration, not count. Exhausting the semaphore must
        close the connection instead of spawning another thread."""
        import socket

        for _ in range(agent.AgentServer.MAX_WORKERS):
            assert server.server._workers.acquire(blocking=False)
        try:
            a, b = socket.socketpair()
            try:
                server.server.process_request(a, ("127.0.0.1", 0))
                a.close()
                assert b.recv(1) == b""  # closed, no handler thread started
            finally:
                b.close()
        finally:
            for _ in range(agent.AgentServer.MAX_WORKERS):
                server.server._workers.release()


# --------------------------------------------------------------------------
# the client half's Result
# --------------------------------------------------------------------------


class TestResult:
    def test_unreachable_vs_401_vs_403_vs_500(self):
        assert agentclient.Result(None, None).error() == "unreachable"
        assert agentclient.Result(401, {"error": "bad token"}).error() == "401 bad token"
        assert agentclient.Result(403, {"error": "refused"}).error() == "403 refused"
        assert agentclient.Result(500, {"error": "disk full"}).error() == "500 disk full"
        assert agentclient.Result(200, {}).error() == ""

    def test_the_agent_message_distinguishes_the_three_403s(self):
        """A wrong Origin, an unserved Host and an off-loopback `/shutdown` are
        three different 403s, which is what this class exists to separate. A bare
        "403 forbidden" made them identical."""
        messages = {
            agentclient.Result(403, {"error": "unexpected Origin"}).error(),
            agentclient.Result(403, {"error": "host 'evil' is not served"}).error(),
            agentclient.Result(403, {"error": "/shutdown is loopback-only"}).error(),
        }
        assert len(messages) == 3
        assert all(m.startswith("403 ") for m in messages)

    def test_a_null_error_field_does_not_render_none(self):
        assert agentclient.Result(500, {"error": None}).error() == "500 error"
        assert agentclient.Result(401, {"error": None}).error() == "401 unauthorized"

    def test_a_diagnosable_target_failure_is_unreachable_with_its_reason(self):
        result = agentclient.command("state", host="http://10.99.0.2:8422")
        assert result.unreachable
        assert "host[:port]" in result.error()

    def test_ok_requires_both_a_200_and_a_payload(self):
        assert not agentclient.Result(200, None).ok
        assert agentclient.Result(200, {"a": 1}).ok
        assert agentclient.Result(200, {}).unreachable is False
        assert agentclient.Result(200, {}).ok

    def test_a_500_with_no_payload_still_names_itself(self):
        assert agentclient.Result(500, None).error() == "500 error"


# --------------------------------------------------------------------------
# S7: the peer target is host[:port], and a name the allowlist would 403 is
# refused with a diagnosis rather than collapsing to a silent None
# --------------------------------------------------------------------------


class TestPeerTarget:
    def test_peer_config_reads_the_file_now_and_env_wins(self, tmp_path, monkeypatch):
        """`Cluster.peer` is now backed by `peer_config()`, so this reader is
        load-bearing rather than dead: it must see a file written after import
        and prefer the environment."""
        path = tmp_path / "config.json"
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        monkeypatch.delenv("MLX_PEER", raising=False)
        assert config.peer_config() == ""  # damaged/missing -> empty
        path.write_text(json.dumps({"peer": "me@10.99.0.2"}), encoding="utf-8")
        assert config.peer_config() == "me@10.99.0.2"
        assert config.Cluster().peer == "me@10.99.0.2"
        monkeypatch.setenv("MLX_PEER", "me@10.0.0.9")
        assert config.peer_config() == "me@10.0.0.9"  # env wins
        assert config.Cluster().peer == "me@10.0.0.9"

    def test_a_literal_host_and_port_parse(self):
        target = agentclient._parse_target("10.99.0.2:8422")
        assert (target.host, target.port, target.error) == ("10.99.0.2", 8422, "")

    def test_a_bare_literal_host_keeps_the_default_port(self):
        target = agentclient._parse_target("10.99.0.2")
        assert (target.host, target.port) == ("10.99.0.2", None)

    def test_localhost_is_accepted_because_the_allowlist_admits_it(self):
        assert agentclient._parse_target("localhost").error == ""

    def test_a_url_is_refused_with_the_right_spelling(self):
        assert "host[:port]" in agentclient._parse_target("http://10.99.0.2").error

    def test_a_non_literal_name_is_refused_with_a_diagnosis(self):
        """`MLX_PEER=mac-mini.local` resolves but the Host allowlist refuses it,
        which `probe` used to collapse into a silent empty peer."""
        error = agentclient._parse_target("mac-mini.local").error
        assert "not a literal IP" in error and "SHARDLY_AGENT_URL" in error

    def test_a_bad_port_is_refused(self):
        assert agentclient._parse_target("10.99.0.2:notaport").error

    def test_shell_probe_logs_the_problem_instead_of_a_silent_none(self, monkeypatch, capsys):
        import dataclasses

        from shardly.config import CLUSTER_DEFAULT
        from shardly.shell import Shell

        monkeypatch.setattr(agentclient, "installed", lambda: True)
        shell = Shell(
            dataclasses.replace(
                CLUSTER_DEFAULT,
                peer_override="peer@mac-mini.local",  # allow-private-domain: mDNS name, the case under test
            )
        )  # allow-private-domain: the host under test
        assert shell.probe("state") is None
        assert "not a literal IP" in capsys.readouterr().err


# --------------------------------------------------------------------------
# the token writer
# --------------------------------------------------------------------------


class TestWriteBytesAtomic:
    def test_the_mode_is_0o600(self, tmp_path):
        path = tmp_path / "agent.token"
        store.write_bytes_atomic(path, b"secret\n")
        assert (path.stat().st_mode & 0o777) == 0o600
        assert path.read_bytes() == b"secret\n"

    def test_an_explicit_mode_is_honoured(self, tmp_path):
        path = tmp_path / "other"
        store.write_bytes_atomic(path, b"x", mode=0o640)
        assert (path.stat().st_mode & 0o777) == 0o640

    def test_a_umask_cannot_loosen_the_mode(self, tmp_path, monkeypatch):
        monkeypatch.setattr(os, "umask", lambda m: 0o027)
        path = tmp_path / "agent.token"
        store.write_bytes_atomic(path, b"secret")
        assert (path.stat().st_mode & 0o777) == 0o600

    def test_content_replaces_atomically(self, tmp_path):
        path = tmp_path / "agent.token"
        path.write_bytes(b"old")
        store.write_bytes_atomic(path, b"new")
        assert path.read_bytes() == b"new"
        names = sorted(p.name for p in tmp_path.iterdir())
        # no temp file left behind; the lock file is store's own convention
        assert names == ["agent.token", "agent.token.lock"]

    def test_a_short_write_cannot_publish_a_truncated_file(self, tmp_path, monkeypatch):
        """POSIX permits `os.write` to write fewer bytes than given; the return
        value was discarded, so the rename published a TRUNCATED file with no
        error — a silent lockout for the token, silent data loss for the
        registry. The write-all loop must drain the buffer."""
        real_write = os.write
        calls: list[int] = []

        def halving(fd, data):
            # Write at most half of what was asked, which is a legal short write.
            piece = bytes(data[: max(1, len(data) // 2)])
            calls.append(len(piece))
            return real_write(fd, piece)

        monkeypatch.setattr(os, "write", halving)
        path = tmp_path / "agent.token"
        payload = b"x" * 1000
        store.write_bytes_atomic(path, payload)
        assert path.read_bytes() == payload
        assert len(calls) > 1  # it looped, rather than one short write

    def test_a_zero_write_raises_rather_than_spinning(self, tmp_path, monkeypatch):
        monkeypatch.setattr(os, "write", lambda fd, data: 0)
        with pytest.raises(OSError):
            store.write_bytes_atomic(tmp_path / "agent.token", b"payload")
        assert not (tmp_path / "agent.token").exists()


class TestTheRelayPresentsTheAdmittedBytes:
    """A token rotated on disk must not let the relay upgrade a stale holder.

    `_admit` compares against the bytes the agent loaded at start; `command`
    used to re-read the token file. Between a rotation and the next `/reload`,
    an OLD token passed admission, and the agent then presented the NEW file
    bytes to its supervisor — executing the verb for a credential the agent no
    longer accepts. Presenting `server.token.bytes` fails closed.
    """

    def test_a_rotated_file_does_not_replace_the_bytes_the_relay_presents(
        self, server, token_file, monkeypatch
    ):
        seen: list[dict] = []

        def fake(kind, **kwargs):
            seen.append(kwargs)
            return agentclient.Result(200, {"action": "start", "running": True})

        monkeypatch.setattr(agentclient, "command", fake)
        # Rotate on disk: `command`'s default would now read "second-token".
        token_file.write_bytes(b"second-token\n")
        os.chmod(token_file, 0o600)

        response = server.request("POST", "/start", token="test-token-123")
        assert response.status == 200
        assert seen[0]["bearer"] == "test-token-123"


class TestThePeerProcessesEndpointFiltersToServers:
    """MLXS-65: a wrapper must not count as a server on the PEER.

    Rank 1 is launched as `ssh <peer> ... mlx_lm.server ...`, so the ssh client
    matches the server pattern. The local half learned to keep only python
    processes; the peer's `/processes` answer did not, so `peer_kill` waited out
    all ten retries and reported "still running after SIGKILL".
    """

    def _answer(self, monkeypatch, pattern, filtered, raw):
        from shardly import agent, pair

        seen = {}

        def fake_filtered(*a, **k):
            seen["filtered"] = True
            return [(p, 0.0, "") for p in filtered]

        def fake_raw(p):
            seen["raw"] = True
            return [str(p) for p in raw]

        monkeypatch.setattr(pair, "_local_server_pids", fake_filtered)
        monkeypatch.setattr(pair, "local_pids", fake_raw)

        handler = agent.AgentHandler.__new__(agent.AgentHandler)
        handler._send = lambda code, payload: seen.update(payload=payload)
        handler._processes({"pattern": [pattern]})
        return seen

    def test_the_server_pattern_is_filtered(self, monkeypatch):
        from shardly import config

        seen = self._answer(monkeypatch, config.SERVER_PATTERN, filtered=[200], raw=[100, 200])
        assert seen["payload"]["pids"] == ["200"]
        assert "filtered" in seen

    def test_a_diagnostic_pattern_is_answered_unfiltered(self, monkeypatch):
        """`shardly doctor` asks other patterns; "nothing matches that" is the answer."""
        seen = self._answer(monkeypatch, "some-other-thing", filtered=[], raw=[7])
        assert seen["payload"]["pids"] == ["7"]
        assert "raw" in seen
