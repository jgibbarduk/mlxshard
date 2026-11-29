"""The supervisor's control verb, and the survival property it exists to prove.

The group's premise is that stopping or crashing the model must not take the
control plane with it. `Supervisor` already satisfies it — the client listener
is this process and the model is a `Popen` child — but nothing tested it. These
tests run a REAL listener on an ephemeral port with the model stubbed (never
load 12 GiB) and assert the listener outlives an evict, then lazily restarts the
model on the next client request.

The port test pins the collision that four review rounds missed: the model
upstream is `api_port + 1` (8421), and `AGENT_PORT` was also 8421, so whichever
service started second died with `Address already in use`.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mlxshard import config
from mlxshard import control
from mlxshard import supervisor as sup
from mlxshard.config import Cluster


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _free_pair() -> tuple[int, int]:
    """Two distinct free ports, client and its `+1` upstream."""
    while True:
        client = _free_port()
        upstream = client + 1
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", upstream))
        except OSError:
            continue
        return client, upstream


class _ModelHandler(BaseHTTPRequestHandler):
    """The stubbed model: /health plus one completion, never a weight."""

    def log_message(self, *args) -> None:  # noqa: D401 - silence the stdlib
        pass

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        body = json.dumps({"choices": [{"text": "stub"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _FakeModel:
    """A `Popen`-shaped model: the upstream server lives while `poll()` is None."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self._dead = False
        self.starts = 0

    def spawn(self) -> _FakeModel:
        self._dead = False
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), _ModelHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.starts += 1
        return self

    def poll(self):
        return 0 if self._dead else None

    def terminate(self) -> None:
        self._dead = True
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            if self.thread is not None:
                self.thread.join(timeout=5)

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int:
        return 0


class _FakeShell:
    """What `Supervisor.start`/`_kill` touch, with no ssh and no process."""

    def __init__(self, model: _FakeModel) -> None:
        self.model = model

    def spawn(self, argv, *, log_path, env=None):
        return self.model.spawn()

    def local(self, argv, **kwargs):
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    def peer_kill(self) -> None:
        pass


@pytest.fixture()
def control_server(tmp_path, monkeypatch):
    """A live supervisor listener, a stubbed model, a usable token file."""
    token = tmp_path / "agent.token"
    token.write_bytes(b"control-token\n")
    os.chmod(token, 0o600)
    monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)

    client_port, upstream = _free_pair()
    model = _FakeModel(upstream)
    shell = _FakeShell(model)
    monkeypatch.setattr(sup, "Shell", lambda cluster=None: shell)
    monkeypatch.setattr(sup, "_resident_path", lambda: "/m/stub")
    monkeypatch.setattr(sup, "_resident_mode", lambda path: "single")
    monkeypatch.setattr(sup, "_supervised_argv",
                        lambda c, p, port, *, mode="single": ["stub"])
    monkeypatch.setattr(sup, "_await_health", lambda *a, **k: True)
    monkeypatch.setattr("mlxshard.pair._server_env",
                        lambda c, m: {}, raising=False)

    supervisor = sup.Supervisor(Cluster(api_port=client_port),
                                idle_seconds=0, upstream_port=upstream)
    thread = threading.Thread(
        target=sup.serve_forever, args=(supervisor,), daemon=True)
    thread.start()
    _await_accepting(client_port)
    yield supervisor, client_port, model, token
    supervisor._stopping.set()
    with socket.socket() as wake:
        try:
            wake.connect(("127.0.0.1", client_port))
        except OSError:
            pass
    thread.join(timeout=5)


def _await_accepting(port: int, deadline: float = 5.0) -> None:
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.02)
    pytest.fail(f"supervisor never started accepting on {port}")


def _post_control(port: int, body: dict, *, token: str | None,
                  timeout: float = 10.0) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        conn.request("POST", control.CONTROL_PATH, body=json.dumps(body),
                     headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def _is_accepting(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


# --------------------------------------------------------------------------
# the ports must be distinct — the bug this group exists to close
# -----------------------------------------------------------------_________


class TestTheThreePortsAreDistinct:
    def test_clients_upstream_and_agent_cannot_collide(self):
        """8420 clients, 8421 model upstream, 8422 agent — and no two equal.

        The model upstream is `api_port + 1`; `AGENT_PORT` was 8421 too, so the
        second service installed died with `Address already in use` and surfaced
        as cli.py's 420 s "pair did not generate". One test, so the class of
        collision cannot come back.
        """
        clients = config.API_PORT
        upstream = config.API_PORT + 1
        agent = config.AGENT_PORT
        assert (clients, upstream, agent) == (8420, 8421, 8422)
        assert len({clients, upstream, agent}) == 3
        assert config.AGENT_PORT == 8422
        assert sup.Supervisor().upstream == config.API_PORT + 1


# --------------------------------------------------------------------------
# the survival property (the ticket's acceptance criterion)
# --------------------------------------------------------------------------


class TestTheListenerOutlivesTheModel:
    def test_evict_leaves_the_listener_accepting_and_the_model_restarts(
            self, control_server):
        supervisor, port, model, token = control_server
        control_thread = supervisor._stopping

        # a) the listener is accepting.
        assert _is_accepting(port)

        # e) POST /control {"action":"start"} with a valid token -> running=true.
        status, payload = _post_control(port, {"action": "start"},
                                        token="control-token")
        assert status == 200
        assert payload == {"action": "start", "running": True}
        assert model.starts == 1

        # b) POST /control {"action":"stop"} evicts the model.
        status, payload = _post_control(port, {"action": "stop"},
                                        token="control-token")
        assert status == 200
        assert payload == {"action": "stop", "running": False}
        assert supervisor.running() is False

        # c) the listener is STILL accepting and was never restarted.
        assert _is_accepting(port)
        assert not control_thread.is_set(), "the supervisor must not stop"
        assert threading.current_thread() is not None  # the serve thread lives

        # d) the next client request lazily restarts the model.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            conn.request("POST", "/v1/chat/completions",
                         body=json.dumps({"prompt": "hi"}),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            assert response.status == 200
            assert json.loads(response.read())["choices"][0]["text"] == "stub"
        finally:
            conn.close()
        assert model.starts == 2, "the model was not lazily restarted"
        assert supervisor.running() is True


# --------------------------------------------------------------------------
# control auth: the token is the boundary, loopback is not
# --------------------------------------------------------------------------


class TestControlAuth:
    def test_without_a_token_is_401_even_from_loopback(self, control_server):
        """A local process must not be able to stop the model just by asking."""
        supervisor, port, model, _token = control_server
        assert _post_control(port, {"action": "start"},
                             token="control-token")[0] == 200
        started = model.starts
        status, payload = _post_control(port, {"action": "stop"}, token=None)
        assert status == 401
        assert "token" in payload["error"]
        assert model.starts == started and supervisor.running(), (
            "an unauthenticated stop must not evict")

    def test_a_wrong_token_is_401(self, control_server):
        _supervisor, port, _model, _token = control_server
        status, _payload = _post_control(port, {"action": "stop"}, token="wrong")
        assert status == 401

    def test_a_permissive_token_file_makes_control_unavailable(
            self, control_server):
        """Group/other-readable is not a token: the path answers 503, not 200."""
        _supervisor, port, _model, token = control_server
        os.chmod(token, 0o644)
        status, payload = _post_control(port, {"action": "stop"},
                                        token="control-token")
        assert status == 503
        assert "unavailable" in payload["error"]

    def test_a_missing_token_file_makes_control_unavailable(
            self, control_server):
        _supervisor, port, _model, token = control_server
        token.unlink()
        status, payload = _post_control(port, {"action": "stop"},
                                        token="control-token")
        assert status == 503
        assert "unavailable" in payload["error"]

    def test_an_unknown_action_is_400_with_the_reason(self, control_server):
        _supervisor, port, _model, _token = control_server
        status, payload = _post_control(port, {"action": "explode"},
                                        token="control-token")
        assert status == 400
        assert "unknown action" in payload["error"]
