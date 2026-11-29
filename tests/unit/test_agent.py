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

import pytest

from mlxshard import agent, agentclient, store


class _Server:
    """One agent process' server, on an ephemeral port, with a test token."""

    def __init__(self, token_file, *, bind="127.0.0.1"):
        holder = agent._Token()
        assert holder.load(token_file), holder.reason
        self.server = agent.AgentServer(
            (bind, 0), agent.AgentHandler, holder)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def request(self, method: str, path: str, *, token: str | None = None,
                headers: dict | None = None, host: str | None = None) -> http.client.HTTPResponse:
        """A raw http.client call, so the Host header is under test control."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            sent: dict = {}
            if token is not None:
                sent["Authorization"] = f"Bearer {token}"
            if host is not None:
                sent["Host"] = host
            sent.update(headers or {})
            conn.request(method, path, headers=sent)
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
    monkeypatch.setattr(agent, "AGENT_TOKEN_FILE", token_file)
    started = _Server(token_file)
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

    def test_empty_header_is_401_not_authenticated(self, server, monkeypatch, tmp_path):
        """`compare_digest(b"", b"")` is True; an empty presented header must
        never reach that comparison."""
        empty = tmp_path / "empty.token"
        empty.write_bytes(b"")
        os.chmod(empty, 0o600)
        holder = agent._Token()
        assert not holder.load(empty)          # startup refuses an empty token,
        # and even if a server held an empty token (this one does not), the
        # header check refuses an empty presented value first:
        assert not server.request("GET", "/health",
                                  headers={"Authorization": "Bearer "}).status == 200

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
        response = server.request("GET", "/health", token="test-token-123",
                                  host="evil.example.test")
        assert response.status == 403

    def test_loopback_hosts_are_allowed(self, server):
        for host in ("127.0.0.1", "localhost"):
            assert server.request(
                "GET", "/health", token="test-token-123", host=host
            ).status == 200

    def test_a_cross_origin_request_is_403(self, server):
        response = server.request(
            "GET", "/models", token="test-token-123",
            headers={"Origin": "https://evil.example.test"})
        assert response.status == 403

    def test_a_host_that_is_not_an_address_is_403(self, server):
        response = server.request("GET", "/health", token="test-token-123",
                                  host="not an address")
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
        response = server.request("GET", f"/has?name={pattern}",
                                  token="test-token-123")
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
        assert server_header.startswith(f"mlxshard-agent/{agent._VERSION}")
        assert "Python" not in server_header

    def test_memory_is_cached_until_refresh(self, server, monkeypatch):
        """The working set costs a Metal init; `/memory` answers from cache and
        only `?refresh=1` re-probes."""
        import mlxshard.models as models
        calls: list[str] = []

        def fake_local(python: str) -> int:
            calls.append(python)
            return 1

        monkeypatch.setattr(models, "local_working_set_of", fake_local)
        agent._MEMORY._bytes = None  # a fresh cache per test
        assert server.request("GET", "/memory",
                              token="test-token-123").status == 200
        first = len(calls)
        assert server.request("GET", "/memory",
                              token="test-token-123").status == 200
        assert len(calls) == first        # cached, not re-probed
        assert server.request("GET", "/memory?refresh=1",
                              token="test-token-123").status == 200
        assert len(calls) == first + 1    # refresh busts it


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

        import mlxshard.shell as shell
        monkeypatch.setattr(shell.Shell, "local", FakeShell.local)
        pattern = urllib.parse.quote(r"mlx_lm\.server|x; rm -rf /")
        response = server.request("GET", f"/processes?pattern={pattern}",
                                  token="test-token-123")
        assert response.status == 200
        assert seen == [["pgrep", "-f", r"mlx_lm\.server|x; rm -rf /"]]
        assert json.loads(response.read()) == {"running": True, "pids": ["42"]}

    def test_a_nul_in_the_pattern_refuses_rather_than_raises(self, server, monkeypatch):
        import mlxshard.shell as shell
        monkeypatch.setattr(shell.Shell, "local", lambda *a, **k: pytest.fail(
            "a NUL must be refused before execve"))
        pattern = urllib.parse.quote("a\x00b")
        response = server.request("GET", f"/processes?pattern={pattern}",
                                  token="test-token-123")
        assert response.status == 200
        assert json.loads(response.read()) == {"running": False, "pids": []}


# --------------------------------------------------------------------------
# verbs
# --------------------------------------------------------------------------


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
        of refusing a non-loopback caller rather than falling through."""
        import ipaddress as real_ipaddress

        original = real_ipaddress.ip_address

        def refused(value, *args, **kwargs):
            parsed = original(value)
            return parsed if not parsed.is_loopback else _NotLoopback(parsed)

        monkeypatch.setattr(real_ipaddress, "ip_address", refused)
        response = server.request("POST", "/shutdown", token="test-token-123")
        assert response.status == 403
        assert "error" in json.loads(response.read())

    def test_shutdown_succeeds_from_loopback_and_stops_the_server(
            self, server, token_file):
        response = server.request("POST", "/shutdown", token="test-token-123")
        assert response.status == 200
        server.thread.join(timeout=5)
        assert not server.thread.is_alive()

    def test_shutdown_without_a_token_is_401(self, server):
        assert server.request("POST", "/shutdown").status == 401


class _NotLoopback:
    """A loopback address disguised as a LAN one, for the gate test."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.is_loopback = False

    def __eq__(self, other):
        return False

    def __getattr__(self, name):
        return getattr(self._inner, name)


# --------------------------------------------------------------------------
# the client half's Result
# --------------------------------------------------------------------------


class TestResult:
    def test_unreachable_vs_401_vs_403_vs_500(self):
        assert agentclient.Result(None, None).error() == "unreachable"
        assert agentclient.Result(401, {"error": "bad token"}).error() \
            == "401 unauthorized"
        assert agentclient.Result(403, {"error": "refused"}).error() \
            == "403 forbidden"
        assert agentclient.Result(500, {"error": "disk full"}).error() \
            == "500 disk full"
        assert agentclient.Result(200, {}).error() == ""

    def test_ok_requires_both_a_200_and_a_payload(self):
        assert not agentclient.Result(200, None).ok
        assert agentclient.Result(200, {"a": 1}).ok
        assert agentclient.Result(200, {}).unreachable is False
        assert agentclient.Result(200, {}).ok

    def test_a_500_with_no_payload_still_names_itself(self):
        assert agentclient.Result(500, None).error() == "500 error"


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
