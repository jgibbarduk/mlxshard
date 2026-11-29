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

    # A SMALL NON-ZERO idle, so eviction is LIVE in every control test. An
    # `idle_seconds=0` fixture disables eviction entirely and made the suite
    # green over a start that the idle loop immediately undid.
    supervisor = sup.Supervisor(Cluster(api_port=client_port),
                                idle_seconds=1, upstream_port=upstream)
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


def _get_control(port: int, *, token: str | None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        conn.request("GET", control.CONTROL_PATH, headers=headers)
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
# --------------------------------------------------------------------------


def _bench_port() -> int:
    """The smoke bench's port, loaded by path: it is not an importable package."""
    import importlib.util
    import sys as _sys
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1]
            / "smoke" / "mode_bench" / "matrix.py")
    spec = importlib.util.spec_from_file_location("_bench_matrix", path)
    module = importlib.util.module_from_spec(spec)
    # Dataclass field resolution looks the module up in `sys.modules`.
    _sys.modules["_bench_matrix"] = module
    spec.loader.exec_module(module)
    return module.BENCH_PORT


class TestThePortsAreDistinct:
    def test_every_listening_port_is_pairwise_distinct(self):
        """No two ports the pair binds may collide — pairwise, not by literal.

        The model upstream is derived (`api_port + 1`) and `AGENT_PORT` was 8421
        too, so the second service installed died with `Address already in use`
        and surfaced as cli.py's 420 s "pair did not generate". Asserting the
        distinctness FIRST means the regression fails on the collision it names,
        not on a shadowing literal.
        """
        ports = {
            "clients": config.API_PORT,
            "model upstream": sup.Supervisor().upstream,
            "agent": config.AGENT_PORT,
            "ring": config.RING_PORT,
            "bench": _bench_port(),
        }
        assert sup.Supervisor().upstream == config.API_PORT + 1
        assert len(set(ports.values())) == len(ports), (
            f"two services would bind the same port: {ports}")
        assert config.AGENT_PORT == config.API_PORT + 2, (
            "the agent must sit above the reserved model-upstream port")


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

    def test_a_lowercase_authorization_header_is_accepted(self, control_server):
        """Header names are case-insensitive. The agent hands `bearer_ok` an
        `email.message.Message` (folds case); the supervisor builds a plain dict
        with the client's original spelling, so `headers.get("Authorization")`
        missed a spec-correct `authorization:` and answered 401 while the agent
        accepted the same request."""
        supervisor, port, _model, _token = control_server
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.putrequest("POST", control.CONTROL_PATH)
            conn.putheader("authorization", "Bearer control-token")
            conn.putheader("Content-Type", "application/json")
            payload = json.dumps({"action": "start"}).encode()
            conn.putheader("Content-Length", str(len(payload)))
            conn.endheaders(payload)
            response = conn.getresponse()
            assert response.status == 200
            assert json.loads(response.read())["running"] is True
        finally:
            conn.close()

    def test_a_permissive_token_file_makes_control_unavailable(
            self, control_server):
        """Group/other-readable is not a token: the path answers 503, not 200."""
        _supervisor, port, _model, token = control_server
        os.chmod(token, 0o644)
        status, payload = _post_control(port, {"action": "stop"},
                                        token="control-token")
        assert status == 503
        assert "unusable" in payload["error"]

    def test_a_missing_token_file_makes_control_unavailable(
            self, control_server):
        _supervisor, port, _model, token = control_server
        token.unlink()
        status, payload = _post_control(port, {"action": "stop"},
                                        token="control-token")
        assert status == 503
        assert "unusable" in payload["error"]

    def test_a_raising_start_is_answered_503_with_its_text(self, control_server,
                                                           monkeypatch):
        """A handler that dies leaves the client a FIN, not an answer. The proxy
        branch answers 503 for the same class; control must too."""
        supervisor, port, _model, _token = control_server

        def boom() -> bool:
            raise RuntimeError("no verified model — run: mlxshard test <name>")

        monkeypatch.setattr(supervisor, "start", boom)
        status, payload = _post_control(port, {"action": "start"},
                                        token="control-token")
        assert status == 503
        assert payload["running"] is False
        assert "no verified model" in payload["error"]
        assert _is_accepting(port), "the handler thread must not take the listener"

    def test_a_raising_evict_is_answered_503_with_its_text(self, control_server,
                                                           monkeypatch):
        supervisor, port, _model, _token = control_server
        assert _post_control(port, {"action": "start"},
                             token="control-token")[0] == 200

        def boom() -> None:
            raise OSError("cannot kill the peer's rank 1")

        monkeypatch.setattr(supervisor, "evict", boom)
        status, payload = _post_control(port, {"action": "stop"},
                                        token="control-token")
        assert status == 503
        assert "cannot kill the peer" in payload["error"]

    def test_start_counts_as_activity_so_eviction_does_not_undo_it(
            self, control_server, monkeypatch):
        """The normal case on a long-lived supervisor: the clock is stale, start
        reports running:true, and the next tick used to unload it again.

        Deterministic, with no sleeping: eviction is gated on
        `idle.should_evict()`, so the property is that a start makes that False.
        Driving one tick afterwards must then leave the model alone.
        """
        supervisor, port, model, _token = control_server
        assert supervisor.idle.seconds > 0, "the fixture must keep eviction live"
        supervisor.idle.last_activity -= 10
        assert supervisor.idle.should_evict(), "the pre-start clock is stale"

        status, payload = _post_control(port, {"action": "start"},
                                        token="control-token")
        assert status == 200 and payload["running"] is True
        assert not supervisor.idle.should_evict(), "start must count as activity"

        # One tick exactly as `idle_loop` runs it: the gate is closed, so no
        # evict happens and the operator's model stays up.
        monkeypatch.setattr(supervisor, "evict",
                            lambda: pytest.fail("a tick evicted the model just started"))
        if supervisor.idle.should_evict():
            supervisor.evict()
        assert supervisor.running() is True
        assert model.starts == 1

        # And the gate is genuinely live: once idle elapses again, it opens.
        supervisor.idle.last_activity -= 10
        assert supervisor.idle.should_evict()

    def test_a_get_on_the_control_path_is_405_not_proxied(self, control_server):
        """Only POST is a command; anything else must not reach the model."""
        _supervisor, port, _model, _token = control_server
        status, payload = _get_control(port, token="control-token")
        assert status == 405
        assert "use POST" in payload["error"]

    def test_an_unknown_action_is_400_with_the_reason(self, control_server):
        _supervisor, port, _model, _token = control_server
        status, payload = _post_control(port, {"action": "explode"},
                                        token="control-token")
        assert status == 400
        assert "unknown action" in payload["error"]
