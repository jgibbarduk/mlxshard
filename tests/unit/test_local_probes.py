"""Group A's local probes, the transport seam, and the agent HTTP client.

The bug this file pins: every probe in the package was a REMOTE command, so a
process running *on* the peer asked about itself by ssh-ing back to rank 0 — or
got `NO_PEER_RC` when it was rank 0 doing the asking. Each read-only question now
has a local half that runs here, and a peer half that asks the agent. There is
NO ssh in either direction of the read path: `None` from the transport is a
value ("could not ask") that every caller already has a default for.
"""

from __future__ import annotations

import http.client
import json
import subprocess

import pytest

from mlxshard import agentclient, config, models, pair, shell, sync
from mlxshard.shell import DEFAULT_PROBE_BUDGET, NO_PEER_RC, Shell


class FakeLocalShell:
    """Only the local primitive: what a probe on this machine actually needs."""

    def __init__(self, stdout: str = "", *, rc: int = 0):
        self.stdout = stdout
        self.rc = rc
        self.commands: list[str] = []

    def local(self, cmd, *, timeout=120, stdin=None):
        self.commands.append(" ".join(cmd))
        return subprocess.CompletedProcess(list(cmd), self.rc, self.stdout, "")


class NoAgentShell:
    """A Shell with no agent: the only correct read-path answer is `None`."""

    def probe(self, kind, **params):
        return None

    def remote(self, cmd, *, timeout=120, stdin=None):
        raise AssertionError("the read path must never call ssh")


# --------------------------------------------------------------------------
# local_state: the same parse as peer_state, run here
# --------------------------------------------------------------------------


class TestLocalState:
    def test_parses_the_same_lines_peer_state_does(self):
        out = "running=yes\npid=4242\nmodel=/m/GLM-4.7\n"
        assert pair._parse_state(out) == {
            "running": True,
            "pid": "4242",
            "model": "/m/GLM-4.7",
        }

    def test_an_idle_machine_reports_absence_not_an_error(self):
        state = pair.local_state(ProcessShell({}))
        assert state == {"running": False, "pid": "", "model": ""}

    def test_the_pid_comes_from_pgrep_through_shell_local(self):
        """One machine-touching seam: `Shell.local`, never a bare subprocess."""
        local = ProcessShell({"4242": ("python3.12", "", "00:05")})
        pair.local_state(local)
        assert local.commands[0] == ["pgrep", "-f", pair.SERVER_PATTERN]

    def test_the_ssh_holder_is_not_reported_as_this_macs_server(self, tmp_path, monkeypatch):
        """A12: `pgrep -f | head -1` picked the ssh child holding rank 1.

        The decoy is constructed from `ps`'s own fields, so nothing about the
        machine matters: pid 100's argv carries `mlx_lm.server --model` (as an
        `ssh host ... mlx_lm.server` wrapper does) while its comm is `ssh`, and
        pid 200 is the real server. The old command took the first pgrep hit
        unconditionally and answered pid=100 with the wrapper's `--model`.
        """
        _fake_process_tools(
            tmp_path,
            monkeypatch,
            [
                ("100", "ssh", "/fake/ONLYWRAPPER"),
                ("200", "python3.12", "/real/GLM"),
            ],
        )

        state = pair.local_state(pair.Shell())

        assert state["pid"] == "200", "the ssh wrapper must not be the reported pid"
        assert state["model"] == "/real/GLM"


class ProcessShell:
    """`Shell.local` dispatching on argv for pgrep/ps, with scripted processes."""

    def __init__(self, procs: dict[str, tuple[str, str, str]]):
        self.procs = procs
        self.commands: list[list[str]] = []

    def local(self, cmd, *, timeout=120, stdin=None):
        argv = list(cmd)
        self.commands.append(argv)
        if argv[:2] == ["pgrep", "-f"]:
            return _done(argv, "\n".join(self.procs) + ("\n" if self.procs else ""))
        if argv[:2] == ["ps", "-o"] and len(argv) >= 5:
            field, pid = argv[2], argv[4]
            comm, args, etime = self.procs.get(pid, ("", "", ""))
            value = {"comm=": comm, "args=": args, "etime=": etime, "lstart=": ""}[field]
            return _done(argv, value + "\n")
        return _done(argv, "")


def _done(argv, stdout: str, rc: int = 0):
    return subprocess.CompletedProcess(list(argv), rc, stdout, "")


#: Fake process tools, first on PATH so the WHOLE probe runs — including the
#: shell text `_state_command` builds. Each entry is `(pid, comm, model)`: comm
#: is `ps -o comm=` and model is what follows `--model` in `ps -o args=`. A
#: Python double would let a `head -1` the fix removed still "pass" against a
#: canned string; real executables cannot.
_FAKE_PGREP = """#!/bin/sh
printf '%s\\n'
"""

_FAKE_PS = """#!/bin/sh
# -o FIELD= -p PID
case "$2" in
  comm=)   case "$4" in %s esac;;
  args=)   case "$4" in %s esac;;
  etime=)  echo 00:42;;
  *)       :;;
esac
"""


def _fake_process_tools(tmp_path, monkeypatch, procs: list[tuple[str, str, str]]) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    pgrep = bin_dir / "pgrep"
    pgrep.write_text(_FAKE_PGREP % "\\n".join(pid for pid, _c, _m in procs))
    pgrep.chmod(0o755)
    comm_cases = " ".join(f'{pid}) echo "{comm}";;' for pid, comm, _m in procs)
    args_cases = " ".join(
        f'{pid}) echo "python -m mlx_lm.server --model {model}";;' for pid, _c, model in procs
    )
    ps = bin_dir / "ps"
    ps.write_text(_FAKE_PS % (comm_cases, args_cases))
    ps.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")


# --------------------------------------------------------------------------
# sync: one command and one parser per question, shared by both halves
# --------------------------------------------------------------------------


class TestLocalSyncProbes:
    def test_local_models_returns_name_to_bytes(self):
        out = "Qwen3-8B-4bit 1024\nGLM-4.7 2048\n"
        assert sync.local_models(FakeLocalShell(out)) == {
            "Qwen3-8B-4bit": 1024 * 1024,
            "GLM-4.7": 2048 * 1024,
        }

    def test_local_free_bytes_converts_kib_to_bytes(self):
        assert sync.local_free_bytes(FakeLocalShell(" 500000\n")) == 500000 * 1024

    def test_local_free_bytes_is_zero_when_the_probe_says_nothing(self):
        assert sync.local_free_bytes(FakeLocalShell("")) == 0

    def test_a_shell_without_a_local_runner_yields_no_models(self):
        """No runner is a missing answer, not an AttributeError."""
        assert sync.local_models(object()) == {}

    def test_peer_models_reads_the_agent_not_ssh(self):
        shell = type(
            "S",
            (),
            {
                "probe": lambda self, kind, **kw: {"one": 1024, "two": 2048},
                "remote": lambda *a, **k: pytest.fail("read path used ssh"),
            },
        )()
        assert sync.peer_models(shell) == {"one": 1024, "two": 2048}

    def test_peer_models_ignores_non_integer_sizes(self):
        shell = type(
            "S",
            (),
            {
                "probe": lambda self, kind, **kw: {"ok": 5, "junk": "x", "flag": True},
                "remote": lambda *a, **k: pytest.fail("read path used ssh"),
            },
        )()
        assert sync.peer_models(shell) == {"ok": 5}


# --------------------------------------------------------------------------
# models: the working-set probe, local and remote
# --------------------------------------------------------------------------


class TestWorkingSetProbe:
    def test_local_working_set_reads_the_last_number(self):
        out = "warning: shim\n19126640640\n"
        assert models.local_working_set_of("/py", FakeLocalShell(out)) == 19126640640

    def test_local_working_set_is_zero_when_the_probe_fails(self):
        assert models.local_working_set_of("/py", FakeLocalShell("")) == 0

    def test_peer_working_set_reads_the_agent(self):
        shell = type(
            "S",
            (),
            {
                "probe": lambda self, kind, **kw: {"bytes": 12484000000},
                "remote": lambda *a, **k: pytest.fail("read path used ssh"),
            },
        )()
        assert models.peer_working_set(shell) == 12484000000

    def test_peer_working_set_rejects_a_bool_size(self):
        """`True` is an int in Python; a bool is a malformed answer, not 1."""
        shell = type("S", (), {"probe": lambda self, kind, **kw: {"bytes": True}})()
        assert models.peer_working_set(shell) == 0


class TestIntField:
    """The one coercion both byte-count call sites share."""

    def test_returns_an_int(self):
        assert shell.int_field({"bytes": 7}, "bytes", 0) == 7

    def test_a_bool_is_rejected_for_the_default(self):
        assert shell.int_field({"bytes": True}, "bytes", 0) == 0
        assert shell.int_field({"bytes": False}, "bytes", 0) == 0

    def test_a_missing_key_or_non_int_is_the_default(self):
        assert shell.int_field({}, "bytes", 0) == 0
        assert shell.int_field({"bytes": "12"}, "bytes", 0) == 0

    def test_both_byte_call_sites_reject_a_bool_the_same_way(self):
        shell = type("S", (), {"probe": lambda self, kind, **kw: {"bytes": True}})()
        assert sync.peer_free_bytes(shell) == models.peer_working_set(shell) == 0


class TestProbeBudgetsAreShared:
    """The local half and the agent half must use the same number."""

    def test_the_local_halves_pass_the_table_value(self):
        seen: list[float] = []

        class Recording:
            def local(self, cmd, *, timeout=120, stdin=None):
                seen.append(timeout)
                return subprocess.CompletedProcess(list(cmd), 0, "", "")

        local = Recording()
        pair.local_state(local)
        pair.local_addresses(local)
        sync.local_models(local)
        sync.local_free_bytes(local)
        models.local_working_set_of("/py", local)
        assert seen == [
            shell.PROBE_BUDGETS["state"],
            shell.PROBE_BUDGETS["address"],
            shell.PROBE_BUDGETS["models"],
            shell.PROBE_BUDGETS["free"],
            shell.PROBE_BUDGETS["memory"],
        ]

    def test_agentclient_reads_the_same_table(self):
        for kind, budget in shell.PROBE_BUDGETS.items():
            assert agentclient.timeout_for(kind) == budget


# --------------------------------------------------------------------------
# the transport seam
# --------------------------------------------------------------------------


class StubTransport:
    """A Shell whose probe answers from a dict; the seam's own contract.

    Deliberately has no `remote`: any read that still reached for ssh would fail
    loudly here rather than silently pass.
    """

    def __init__(self, answers: dict | None):
        self.answers = answers

    def probe(self, kind, **params):
        return None if self.answers is None else self.answers.get(kind)

    def remote(self, cmd, *, timeout=120, stdin=None):
        raise AssertionError("the read path must never call ssh")


class TestTransportSeam:
    def test_peer_state_uses_a_transport_answer_when_one_arrives(self):
        shell = StubTransport({"state": {"running": True, "pid": 7, "model": "/m/x"}})
        assert pair.peer_state(shell) == {"running": True, "pid": "7", "model": "/m/x"}

    def test_a_silent_transport_reports_nothing_running(self):
        """Regression pin: `None` is a value, never an ssh fallback."""
        assert pair.peer_state(StubTransport(None)) == {"running": False, "pid": "", "model": ""}

    def test_a_shell_with_no_probe_method_asks_no_ssh(self):
        assert pair.peer_state(object()) == {"running": False, "pid": "", "model": ""}


# --------------------------------------------------------------------------
# regression pins: the transport returning None keeps every old default
# --------------------------------------------------------------------------


class TestNoneKeepsTheOldDefaults:
    def test_peer_models_with_a_silent_transport_still_yields_empty(self):
        """Fails on revert: `peer_models` must not invent models from None."""
        shell = StubTransport(None)
        assert sync.peer_models(shell) == {}

    def test_peer_free_bytes_with_a_silent_transport_still_yields_zero(self):
        assert sync.peer_free_bytes(StubTransport(None)) == 0

    def test_peer_working_set_with_a_silent_transport_still_yields_zero(self):
        assert models.peer_working_set(StubTransport(None)) == 0

    def test_peer_has_model_with_a_silent_transport_still_yields_true(self, tmp_path):
        """An unanswerable question must never refuse a launch."""
        (tmp_path / "config.json").write_text("{}")
        shell = StubTransport(None)
        assert pair._peer_has_model(str(tmp_path), shell) is True

    def test_peer_has_model_uses_the_transport_verdict_when_present(self, tmp_path):
        shell = StubTransport({"has": {"present": False}})
        assert pair._peer_has_model(str(tmp_path), shell) is False

    def test_peer_address_is_empty_when_the_agent_cannot_answer(self, monkeypatch):
        monkeypatch.setattr(pair, "_interface_address", lambda iface: "10.99.0.1")
        assert pair._peer_address(pair.CLUSTER_DEFAULT, StubTransport(None)) == ""

    def test_peer_address_uses_the_transport_answer(self, monkeypatch):
        monkeypatch.setattr(pair, "_interface_address", lambda iface: "10.99.0.1")
        shell = StubTransport({"address": {"addresses": ["192.168.1.9", "10.99.0.2"]}})
        assert pair._peer_address(pair.CLUSTER_DEFAULT, shell) == "10.99.0.2"


# --------------------------------------------------------------------------
# integration: a fake Shell returning real-looking output, end to end
# --------------------------------------------------------------------------


class ScriptedShell:
    """Answers by command shape, with output shaped like the real tools'."""

    def __init__(self, answers: dict[str, tuple[int, str]]):
        self.answers = answers
        self.commands: list[str] = []

    def local(self, cmd, *, timeout=120, stdin=None):
        text = " ".join(cmd)
        self.commands.append(text)
        for marker, (rc, out) in self.answers.items():
            if marker in text:
                return subprocess.CompletedProcess(list(cmd), rc, out, "")
        return subprocess.CompletedProcess(list(cmd), 1, "", "no answer")


class TestRealLookingOutput:
    def test_local_state_and_local_models_agree_on_real_looking_output(self, monkeypatch, tmp_path):
        """Both probes end to end: real `Shell.local` for state (fake process
        tools on PATH), scripted output for the `du` listing.

        Two shells on purpose. `local_state` drives real `pgrep`/`ps` argv, so it
        takes a real `Shell` and the fake tools on PATH; `local_models` is a
        `du` listing and takes a scripted one. The "one seam" property is pinned
        separately by `test_the_pid_comes_from_pgrep_through_shell_local`.
        """
        monkeypatch.setattr(sync, "model_dir", lambda name: tmp_path / name)
        _fake_process_tools(tmp_path, monkeypatch, [("9137", "python3.12", "/Users/x/GLM-4.7")])
        du_shell = ScriptedShell({"du -sk": (0, ("GLM-4.7 1048576\nQwen3-8B-4bit 524288\n"))})

        state = pair.local_state(pair.Shell())
        assert state == {
            "running": True,
            "pid": "9137",
            "model": "/Users/x/GLM-4.7",
        }

        listed = sync.local_models(du_shell)
        assert listed == {"GLM-4.7": 1 << 30, "Qwen3-8B-4bit": 512 << 20}
        assert len(du_shell.commands) == 1


# --------------------------------------------------------------------------
# peer_running: a READ, so it goes through the agent like every other read
# --------------------------------------------------------------------------


class TestPeerRunningUsesTheAgent:
    def test_answers_from_the_processes_probe(self):
        seen: list[dict] = []

        class Fake:
            def probe(self, kind, **params):
                seen.append({"kind": kind, **params})
                return {"running": True, "pids": ["7"]}

            def remote(self, *a, **k):
                pytest.fail("peer_running must not call ssh")

        from mlxshard.shell import Shell

        assert Shell.peer_running(Fake(), "my-pattern") is True
        assert seen == [{"kind": "processes", "pattern": "my-pattern"}]

    def test_no_answer_is_false_and_that_is_deliberate(self):
        """False on an unanswerable question, not True.

        True would make `peer_start` report "rank 1 already running" and skip a
        launch the pair needs; a leak reported as absent is the lesser failure,
        and `doctor` checks health independently so a real leak still surfaces.
        """
        from mlxshard.shell import Shell

        class Fake:
            def probe(self, kind, **params):
                return None

        assert Shell.peer_running(Fake()) is False

    def test_a_shell_with_no_probe_is_false(self):
        from mlxshard.shell import Shell

        assert Shell.peer_running(object()) is False


# --------------------------------------------------------------------------
# peer_kill: "gone" is not the same question as "could I ask"
# --------------------------------------------------------------------------


class _KillShell:
    """A peer whose `processes` probe answers a script, then repeats the last.

    Repeating matters: the "survives SIGKILL" case must keep answering
    `running=True` through all ten retries and the final check, or the second
    probe's None would read as "the agent vanished" instead of "still alive".
    """

    def __init__(self, answers: list[dict | None]):
        self.answers = list(answers)
        self.killed = 0
        self.probes = 0

    def probe(self, kind, **params):
        assert kind == "processes"
        self.probes += 1
        if not self.answers:
            return None
        if len(self.answers) > 1:
            return self.answers.pop(0)
        return self.answers[0]

    def peer_kill(self):
        self.killed += 1

    def remote(self, cmd, **k):
        self.killed += 1
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()


class TestPeerKillDistinguishesCannotAsk:
    def test_an_unreachable_agent_is_not_reported_as_killed(self, monkeypatch):
        """A11: `peer_running` is False for "agent unreachable" too.

        Trusting it reported an unreachable peer as killed in the same instant
        the kill was sent. `gone` must stay False and `unknown` must be set, so a
        caller can retry over ssh or refuse to start instead of racing a live
        rank 1.
        """
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        result = pair.peer_kill(_KillShell([]))

        assert result.gone is False
        assert result.unknown is True
        assert "did not answer" in result.detail

    def test_a_confirmed_absent_process_is_gone(self, monkeypatch):
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        result = pair.peer_kill(_KillShell([{"running": False}]))

        assert result.gone is True
        assert result.unknown is False

    def test_a_process_that_survives_sigkill_is_not_gone(self, monkeypatch):
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        result = pair.peer_kill(_KillShell([{"running": True}]))

        assert result.gone is False
        assert result.unknown is False
        assert "still running" in result.detail


# --------------------------------------------------------------------------
# live_ranks: an ssh wrapper is not "this Mac has a server"
# --------------------------------------------------------------------------


class TestLiveRanksCountsOnlyPython:
    """A13: `live_ranks` asked a bare `pgrep`, so the ssh holder counted.

    The shell keeps the real `Shell.local` (so `pgrep`/`ps` are the fake tools
    on PATH, whether the implementation runs them through the seam or directly)
    and stubs only the peer half. An earlier version of this test gave the fake
    shell no `local` at all, which made the decoy test pass at base *vacuously*:
    the bare-`pgrep` path answered "no match" for the wrong reason.
    """

    @staticmethod
    def _shell():
        return type(
            "S", (), {"local": Shell().local, "peer_running": lambda s: False}
        )()

    def test_an_ssh_wrapper_is_not_a_local_server(self, tmp_path, monkeypatch):
        _fake_process_tools(tmp_path, monkeypatch, [("100", "ssh", "/fake/WRAPPER")])

        local, _peer = pair.live_ranks(shell=self._shell())

        assert local is False

    def test_a_real_python_server_still_counts(self, tmp_path, monkeypatch):
        """Regression pin (passes at base too): the filter must not hide a server."""
        _fake_process_tools(tmp_path, monkeypatch, [("200", "python3.12", "/real")])

        local, _peer = pair.live_ranks(shell=self._shell())

        assert local is True


class TestLocalRunning:
    def test_runs_pgrep_with_the_pattern_as_an_argv_element(self):
        """argv, not a shell string: the pattern is data, never code."""
        seen: list[list[str]] = []

        class Fake:
            def local(self, cmd, *, timeout=120, stdin=None):
                seen.append(list(cmd))
                return subprocess.CompletedProcess(list(cmd), 0, "12\n13\n", "")

            #: Deliberately no `local` shell-string path to fall back through.

        from mlxshard.shell import local_running

        assert local_running(Fake(), r"mlx_lm\.server|x") is True
        assert seen == [["pgrep", "-f", r"mlx_lm\.server|x"]]

    def test_no_match_is_false(self):
        from mlxshard.shell import local_running

        class Fake:
            def local(self, cmd, *, timeout=120, stdin=None):
                return subprocess.CompletedProcess(list(cmd), 1, "", "")

        assert local_running(Fake(), "nope") is False

    def test_a_shell_without_local_is_false(self):
        from mlxshard.shell import local_running

        assert local_running(object(), "x") is False

    def test_a_nul_in_the_pattern_is_refused(self):
        """A NUL cannot be passed to execve; refusing beats an OSError."""
        from mlxshard.shell import local_running

        assert local_running(object(), "a\x00b") is False


# --------------------------------------------------------------------------
# agentclient: three independent ways the agent can be unreachable
# --------------------------------------------------------------------------


class _Conn:
    """A fake HTTPConnection; each test makes it fail one specific way."""

    def __init__(self, *, exc=None, status=200, body=b"{}", on_request=None):
        self.exc = exc
        self.status = status
        self.body = body
        self.on_request = on_request
        self.closed = False

    def request(self, method, path, headers=None, body=None):
        if self.on_request is not None:
            self.on_request(method, path, headers)

    def getresponse(self):
        if self.exc is not None:
            raise self.exc
        conn = self

        class _Response:
            status = conn.status

            def read(self):
                return conn.body

        return _Response()

    def close(self):
        self.closed = True


def _use(monkeypatch, conn: _Conn) -> None:
    monkeypatch.setattr(agentclient.http.client, "HTTPConnection", lambda *a, **k: conn)


class TestAgentClient:
    def test_remote_disconnected_is_none_not_an_exception(self, monkeypatch):
        """The reason `OSError` and not `urllib.error.URLError` is caught:
        `RemoteDisconnected` is a `ConnectionResetError`, a `BadStatusLine` was
        already a `HTTPException`, and neither is a `URLError`."""
        exc = http.client.RemoteDisconnected("closed")
        assert isinstance(exc, OSError) and isinstance(exc, http.client.HTTPException)
        _use(monkeypatch, _Conn(exc=exc))
        assert agentclient.probe("state") is None

    def test_a_timeout_is_none_not_an_exception(self, monkeypatch):
        _use(monkeypatch, _Conn(exc=TimeoutError("timed out")))
        assert agentclient.probe("state", timeout=0.01) is None

    def test_a_401_is_none_not_a_payload(self, monkeypatch):
        _use(monkeypatch, _Conn(status=401, body=b'{"error": "bad token"}'))
        assert agentclient.probe("state") is None

    def test_a_200_json_object_is_returned(self, monkeypatch):
        _use(monkeypatch, _Conn(body=json.dumps({"bytes": 42}).encode()))
        assert agentclient.probe("memory") == {"bytes": 42}

    def test_a_non_json_body_is_none(self, monkeypatch):
        _use(monkeypatch, _Conn(body=b"<html>nope</html>"))
        assert agentclient.probe("state") is None

    def test_every_call_carries_an_explicit_timeout(self, monkeypatch):
        """No probe may dial without a bound; without one a dead Mac hangs it."""
        seen: list[float] = []

        def factory(host, port, *, timeout):
            seen.append(timeout)
            return _Conn()

        monkeypatch.setattr(agentclient.http.client, "HTTPConnection", factory)
        agentclient.probe("free")
        assert seen == [shell.PROBE_BUDGETS["free"]]

    def test_each_question_gets_its_own_budget(self, monkeypatch):
        """A `du` listing and a `pgrep` must not share a bound.

        The ssh call this replaces gave `models` 120 s precisely because walking
        every model directory over hundreds of gigabytes takes minutes. Capping it
        at the general default would report an empty peer and make `sync` believe
        every model needs mirroring.
        """
        seen: list[float] = []

        def factory(host, port, *, timeout):
            seen.append(timeout)
            return _Conn()

        monkeypatch.setattr(agentclient.http.client, "HTTPConnection", factory)
        agentclient.probe("models")
        agentclient.probe("state")
        assert seen == [shell.PROBE_BUDGETS["models"], shell.PROBE_BUDGETS["state"]]
        assert seen[0] > seen[1] == shell.PROBE_BUDGETS["state"]

    def test_an_unknown_question_falls_back_to_the_short_default(self, monkeypatch):
        seen: list[float] = []

        def factory(host, port, *, timeout):
            seen.append(timeout)
            return _Conn()

        monkeypatch.setattr(agentclient.http.client, "HTTPConnection", factory)
        agentclient.probe("health")
        assert seen == [DEFAULT_PROBE_BUDGET]

    def test_an_explicit_timeout_overrides_the_budget(self, monkeypatch):
        seen: list[float] = []

        def factory(host, port, *, timeout):
            seen.append(timeout)
            return _Conn()

        monkeypatch.setattr(agentclient.http.client, "HTTPConnection", factory)
        agentclient.probe("models", timeout=0.25)
        assert seen == [0.25]

    def test_the_token_is_sent_when_one_is_installed(self, monkeypatch, tmp_path):
        token = tmp_path / "agent.token"
        token.write_text("s3cret\n")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", token)
        seen: dict = {}
        _use(monkeypatch, _Conn(on_request=lambda m, p, h: seen.update(header=h)))
        agentclient.probe("state")
        assert seen["header"] == {"Authorization": "Bearer s3cret"}

    def test_no_token_file_means_no_authorization_header(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "absent")
        seen: dict = {}
        _use(monkeypatch, _Conn(on_request=lambda m, p, h: seen.update(header=h)))
        agentclient.probe("state")
        assert seen["header"] == {}

    def test_params_are_encoded_into_the_query_string(self, monkeypatch):
        seen: dict = {}
        _use(monkeypatch, _Conn(on_request=lambda m, p, h: seen.update(path=p)))
        agentclient.probe("has", name="Qwen3 8B")
        assert seen["path"].startswith("/has?name=")
        assert "+" in seen["path"] or "%20" in seen["path"]


# --------------------------------------------------------------------------
# Shell.probe: the transport never raises and never asks when there is no peer
# --------------------------------------------------------------------------


class TestShellProbeIsSafe:
    """`peer_override` is a FALLBACK, not an override of `peer_config()`.

    `Cluster.peer` is `peer_override.strip() or peer_config()`, so `_shell("")`
    asks `peer_config()` — which reads `$MLX_PEER` and then `~/mlx-cluster/
    config.json`. These tests therefore only passed on a machine with no peer
    configured: this checkout's own live pair wrote a `config.json`, and the
    "no peer" cases started probing a real peer and answering real state.

    Pin the source instead of the shell, so the test says what it means and does
    not depend on the developer's `~/mlx-cluster`.
    """

    @pytest.fixture(autouse=True)
    def _no_configured_peer(self, monkeypatch):
        from mlxshard import config as _config

        monkeypatch.setattr(_config, "peer_config", lambda: "")
        monkeypatch.delenv("MLX_PEER", raising=False)

    def _shell(self, peer: str):
        from dataclasses import replace

        from mlxshard.config import CLUSTER_DEFAULT
        from mlxshard.shell import Shell

        return Shell(replace(CLUSTER_DEFAULT, peer_override=peer))

    def test_no_peer_configured_is_none(self):
        assert self._shell("").probe("state") is None

    def test_no_agent_installed_is_none(self, monkeypatch):
        monkeypatch.setattr(agentclient, "installed", lambda: False)
        monkeypatch.setattr(
            agentclient, "probe", lambda *a, **k: pytest.fail("must not dial the agent")
        )
        assert self._shell("peer@example.test").probe("state") is None

    def test_an_installed_agent_is_asked_with_the_ssh_host(self, monkeypatch):
        calls: list[dict] = []

        def fake(kind, **kwargs):
            calls.append({"kind": kind, **kwargs})
            return {"bytes": 1}

        monkeypatch.setattr(agentclient, "installed", lambda: True)
        monkeypatch.setattr(agentclient, "probe", fake)
        assert self._shell("james@10.99.0.2").probe("memory") == {"bytes": 1}
        assert calls[0]["host"] == "10.99.0.2"

    def test_a_missing_local_runner_is_a_value_not_an_exception(self):
        from mlxshard.shell import run_shell_local

        result = run_shell_local(object(), "true")
        assert result.returncode == NO_PEER_RC
