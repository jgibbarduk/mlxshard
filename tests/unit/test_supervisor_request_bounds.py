"""The client port is unauthenticated, so its request reader must be bounded.

Two findings live here. **A8**: `_read_request` capped HEADERS at 10 MB but read
the body by whatever `Content-Length` the client claimed, so a single connection
could make the supervisor allocate until the machine died — and it accumulated
with `body += chunk`, recopying the whole prefix per 64 KiB read. **A4**: every
request, including `/health`, went through the proxy branch, which starts the
model on demand, so a liveness poll cold-started a 15.7 GiB load.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from shardly import supervisor as sup


def _pair() -> tuple[socket.socket, socket.socket]:
    return socket.socketpair()


def _send_request(
    sock: socket.socket,
    *,
    method: str = "POST",
    path: str = "/v1/chat/completions",
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> None:
    lines = [f"{method} {path} HTTP/1.1"]
    for key, value in (headers or {}).items():
        lines.append(f"{key}: {value}")
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)


class _DeadSupervisor:
    """A supervisor that must never load the model from a health probe."""

    def __init__(self) -> None:
        self.starts = 0
        self.idle = sup.Idle(300.0)

    def running(self) -> bool:
        return False

    def start(self) -> bool:  # pragma: no cover - the test asserts it is not called
        self.starts += 1
        raise AssertionError("a /health read must not start the model")


class TestTheBodyIsBounded:
    def test_an_over_limit_content_length_is_refused_without_reading_the_body(self):
        """413 arrives from the HEADER alone: no body is ever read.

        The sender writes headers and then nothing. If the reader tried to read
        the claimed body first, this would block until the 30 s socket timeout;
        it must raise immediately instead.
        """
        client, server = _pair()
        try:
            _send_request(
                client,
                headers={"Content-Length": str(sup.MAX_BODY_BYTES + 1)},
            )
            outcome: list[object] = []

            def read() -> None:
                try:
                    outcome.append(sup._read_request(server))
                except sup.RequestError as exc:
                    outcome.append(exc)

            thread = threading.Thread(target=read, daemon=True)
            thread.start()
            thread.join(5)
            assert not thread.is_alive(), "the reader blocked waiting for a body it must refuse"
            assert isinstance(outcome[0], sup.RequestError)
            assert outcome[0].status == 413
            assert str(sup.MAX_BODY_BYTES) in outcome[0].message
        finally:
            client.close()
            server.close()

    def test_a_malformed_content_length_is_400(self):
        client, server = _pair()
        try:
            _send_request(client, headers={"Content-Length": "notanumber"})
            with pytest.raises(sup.RequestError) as caught:
                sup._read_request(server)
            assert caught.value.status == 400
        finally:
            client.close()
            server.close()

    def test_a_negative_content_length_is_400(self):
        client, server = _pair()
        try:
            _send_request(client, headers={"Content-Length": "-1"})
            with pytest.raises(sup.RequestError) as caught:
                sup._read_request(server)
            assert caught.value.status == 400
        finally:
            client.close()
            server.close()

    def test_a_post_with_no_content_length_is_400_not_an_unbounded_read(self):
        client, server = _pair()
        try:
            _send_request(client, headers={})
            with pytest.raises(sup.RequestError) as caught:
                sup._read_request(server)
            assert caught.value.status == 400
            assert "Content-Length" in caught.value.message
        finally:
            client.close()
            server.close()

    def test_the_body_arrives_intact_at_the_limit(self):
        """The bound must never reject a legitimate request that fits inside it."""
        payload = bytes(range(256)) * (sup.MAX_BODY_BYTES // 256)
        assert len(payload) == sup.MAX_BODY_BYTES
        client, server = _pair()
        try:
            writer = threading.Thread(
                target=_send_request,
                kwargs={
                    "sock": client,
                    "headers": {"Content-Length": str(len(payload))},
                    "body": payload,
                },
                daemon=True,
            )
            writer.start()
            method, path, headers, body = sup._read_request(server)
            writer.join(10)
            assert method == "POST"
            assert headers["Content-Length"] == str(len(payload))
            assert len(body) == sup.MAX_BODY_BYTES
            assert body == payload, "the accumulation lost or reordered bytes at the bound"
        finally:
            client.close()
            server.close()

    def test_the_body_arrives_intact_just_under_the_limit(self):
        payload = b"x" * (sup.MAX_BODY_BYTES - 1)
        client, server = _pair()
        try:
            writer = threading.Thread(
                target=_send_request,
                kwargs={
                    "sock": client,
                    "headers": {"Content-Length": str(len(payload))},
                    "body": payload,
                },
                daemon=True,
            )
            writer.start()
            _method, _path, _headers, body = sup._read_request(server)
            writer.join(10)
            assert body == payload
        finally:
            client.close()
            server.close()

    def test_the_reader_never_asks_for_more_than_the_body_owes(self):
        """The accumulation is linear: each read is capped at the bytes still owed.

        `body += chunk` copied the whole prefix per 64 KiB chunk, so a large
        legitimate prompt cost O(n^2) bytes of copying. The observable contract
        at the socket boundary is that `recv` is never asked for more than the
        remaining `Content-Length` once the head is parsed; base always asked for
        a full `CHUNK`.
        """
        body = b"y" * 4096
        head = f"POST /x HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode()

        class _StrictSocket:
            """Serves the head, then refuses any body read larger than what is owed."""

            def __init__(self) -> None:
                self._head: bytes | None = head
                self._body = body

            def settimeout(self, _seconds: float) -> None:
                pass

            def recv(self, size: int) -> bytes:
                if self._head is not None:
                    served, self._head = self._head[:size], self._head[size:]
                    if not self._head:
                        self._head = None
                    return served
                assert size <= len(self._body), (
                    f"asked for {size} bytes with only {len(self._body)} owed"
                )
                served, self._body = self._body[:size], self._body[size:]
                return served

        _m, _p, _h, read = sup._read_request(_StrictSocket())
        assert read == body

    def test_a_413_reaches_the_client_as_a_json_error_body(self):
        """The refusal is an HTTP answer, not a dropped socket: an operator
        staring at a closed connection cannot tell an oversized body from a
        crashed server."""
        client, server = _pair()
        try:
            _send_request(client, headers={"Content-Length": str(sup.MAX_BODY_BYTES + 1)})
            supervisor = _DeadSupervisor()
            handler = threading.Thread(
                target=sup.handle_connection, args=(server, supervisor), daemon=True
            )
            handler.start()
            client.settimeout(5)
            response = b""
            while b"\r\n\r\n" not in response:
                chunk = client.recv(65536)
                if not chunk:
                    break
                response += chunk
            handler.join(5)
            head, _, remainder = response.partition(b"\r\n\r\n")
            declared = [
                int(line.split(":", 1)[1])
                for line in head.decode("latin-1").split("\r\n")
                if line.lower().startswith("content-length:")
            ]
            assert declared == [len(remainder)]
            payload = json.loads(remainder)
            assert b"413 Payload Too Large" in head
            assert "over the" in payload["error"]["message"]
            assert supervisor.starts == 0, "an oversized body must not reach the model"
        finally:
            client.close()
            server.close()


class _Upstream(BaseHTTPRequestHandler):
    """Stands in for the loaded model: /health and one completion."""

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _one_shot(supervisor, path: str = "/health") -> bytes:
    """Run `handle_connection` against a client socket and return the raw reply."""
    client, server = _pair()
    try:
        _send_request(client, method="GET", path=path, headers={})
        handler = threading.Thread(
            target=sup.handle_connection, args=(server, supervisor), daemon=True
        )
        handler.start()
        client.settimeout(5)
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = client.recv(65536)
            if not chunk:
                break
            response += chunk
        handler.join(5)
        return response
    finally:
        client.close()
        server.close()


class TestHealthNeverLoads:
    def test_health_with_no_child_answers_503_and_does_not_start(self):
        """/health must answer, not load 15.7 GiB.

        The state is distinguishable from a dead supervisor: refused connection =
        down, 503 = up and holding no model. The body names the fix so a human is
        not left guessing.
        """
        supervisor = _DeadSupervisor()
        before = supervisor.idle.last_activity
        response = _one_shot(supervisor)
        head, _, remainder = response.partition(b"\r\n\r\n")
        assert b"503 Service Unavailable" in head
        payload = json.loads(remainder)
        assert "no model is loaded" in payload["error"]["message"]
        assert "shardly use" in payload["error"]["message"]
        assert supervisor.starts == 0
        assert supervisor.idle.last_activity == before, (
            "a health poll is not use; counting it would defeat idle eviction"
        )

    def test_models_with_no_child_answers_503_and_does_not_start(self):
        """`ps` asks `/v1/models`, and must not load 15.7 GiB to find out.

        Found in review: only `/health` was exempted, but `cli._served_model_name`
        dials `/v1/models`, which `ps` reaches whenever ANY process is alive --
        including the live-but-unhealthy state `ps` exists to diagnose. So `ps`
        cold-started the model and then reported "unknown" after its 5 s timeout.
        The finding named both paths; this is the second one.
        """
        supervisor = _DeadSupervisor()
        before = supervisor.idle.last_activity
        response = _one_shot(supervisor, path="/v1/models")
        head, _, remainder = response.partition(b"\r\n\r\n")
        assert b"503 Service Unavailable" in head
        assert "no model is loaded" in json.loads(remainder)["error"]["message"]
        assert supervisor.starts == 0, "reading the model list is not a request to load"
        assert supervisor.idle.last_activity == before

    def test_health_with_a_live_child_passes_the_upstream_answer_through(self):
        """The 200 pass-through is preserved: a sharded pair with a dead rank 1
        still reads 503, because only the upstream knows whether it can serve."""
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        class _Running:
            def __init__(self) -> None:
                self.starts = 0
                self.idle = sup.Idle(300.0)

            def running(self) -> bool:
                return True

            def start(self) -> bool:  # pragma: no cover
                self.starts += 1
                return True

        supervisor = _Running()
        supervisor_upstream = upstream.server_address[1]
        try:
            client, server = _pair()
            try:
                _send_request(client, method="GET", path="/health", headers={})
                handler = threading.Thread(
                    target=sup.handle_connection, args=(server, supervisor), daemon=True
                )
                # `forward` dials `supervisor.upstream`; a plain object attribute
                # is all it reads.
                supervisor.upstream = supervisor_upstream  # type: ignore[attr-defined]
                handler.start()
                client.settimeout(5)
                response = b""
                while b"\r\n\r\n" not in response:
                    chunk = client.recv(65536)
                    if not chunk:
                        break
                    response += chunk
                handler.join(5)
                assert b"200 OK" in response
                assert b'{"ok": true}' in response
                assert supervisor.starts == 0
            finally:
                client.close()
                server.close()
        finally:
            upstream.shutdown()
            upstream.server_close()


def test_the_bound_admits_a_multimodal_turn():
    """A vision turn must not be refused by a text-only derivation.

    A 4.5 MB image is ~6 MiB as base64; an 8 MiB bound (the text-only figure)
    would have rejected a request with a couple of them, the moment an
    `image_url` part exists. The bound is a ceiling on the absurd, not a
    budget for text.
    """
    four_and_a_half_mb_image_as_base64 = 4.5 * 1024 * 1024 * 4 / 3
    assert sup.MAX_BODY_BYTES > 3 * four_and_a_half_mb_image_as_base64


def test_the_bound_is_still_far_below_the_absurd():
    """The point of the bound: a 2^63 Content-Length must not allocate."""
    assert sup.MAX_BODY_BYTES <= 64 * 1024 * 1024
    assert sup.MAX_BODY_BYTES * 10**6 < 2**63
