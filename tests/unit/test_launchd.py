"""The two launchd services, the token lifecycle, and the peer writer.

The load-bearing assertion here is the FIRST class: the supervisor's plist is
compared to a golden rendering captured from the code BEFORE `launchd` was
generalised. Two services now share one renderer, and the whole point is that
the supervisor's bytes did not move when the second policy was added.
"""

from __future__ import annotations

import json
import os
import plistlib
import stat
import subprocess
import threading
from pathlib import Path

import pytest

from mlxshard import config, launchd, store


def _run_with_timeout(work, seconds: float) -> None:
    """Run `work()` and fail rather than hang: pytest has no timeout plugin here,
    and a deadlock would otherwise burn the whole run's wall clock."""
    errors: list[BaseException] = []

    def run() -> None:
        try:
            work()
        except BaseException as exc:  # noqa: BLE001 - re-raised below, in the test thread
            errors.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"blocked for more than {seconds}s (deadlock?)"
    if errors:
        raise errors[0]


#: The supervisor plist exactly as the pre-`Service` renderer emitted it, with
#: the machine-specific log path templated out. Captured from `git show
#: HEAD:src/mlxshard/launchd.py` before the generalisation, then verified by
#: rendering both and diffing — not hand-written from memory.
_GOLDEN_SUPERVISOR = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>EnvironmentVariables</key>
\t<dict>
\t\t<key>PYTHONPATH</key>
\t\t<string>{repo}</string>
\t</dict>
\t<key>ExitTimeOut</key>
\t<integer>{exit_timeout}</integer>
\t<key>KeepAlive</key>
\t<false/>
\t<key>Label</key>
\t<string>dev.shardly.supervisor</string>
\t<key>ProgramArguments</key>
\t<array>
\t\t<string>{python}</string>
\t\t<string>-m</string>
\t\t<string>mlxshard.supervisor</string>
\t\t<string>--idle</string>
\t\t<string>300</string>
\t</array>
\t<key>RunAtLoad</key>
\t<true/>
\t<key>StandardErrorPath</key>
\t<string>{log}</string>
\t<key>StandardOutPath</key>
\t<string>{log}</string>
\t<key>WorkingDirectory</key>
\t<string>{repo}</string>
</dict>
</plist>
"""


@pytest.fixture
def no_launchctl(monkeypatch):
    """Install/uninstall must not touch the real launchd in a unit test."""
    calls: list[tuple[str, ...]] = []

    def fake(*args, capture_text=False):
        calls.append(args)

        class Done:
            returncode = 1
            stdout = ""
            stderr = ""

        return Done()

    monkeypatch.setattr(launchd, "_launchctl", fake)
    return calls


class TestSupervisorBytesUnchanged:
    def test_rendered_supervisor_is_byte_identical(self):
        from mlxshard import supervisor as sup

        rendered = launchd.render(launchd.supervisor(Path("/repo"), Path("/python"), 300)).decode()
        expected = _GOLDEN_SUPERVISOR.format(
            repo="/repo", python="/python", log=launchd.LOG, exit_timeout=sup.EXIT_TIMEOUT
        )
        assert rendered == expected

    def test_supervisor_policy_is_still_keepalive_false(self):
        assert launchd.supervisor(Path("/repo"), Path("/python")).keep_alive is False

    def test_exit_time_out_outlasts_the_longest_cleanup(self):
        """launchd SIGKILLs at ExitTimeOut (default 20 s); STOP_BUDGET is 181 s.

        A SIGKILL mid-teardown is exactly what orphaned the model, so the job
        must be allowed to finish: the plist value is STRICTLY greater than the
        worst-case stop, not equal to it.
        """
        from mlxshard import supervisor as sup

        payload = plistlib.loads(launchd.render(launchd.supervisor(Path("/r"), Path("/p"))))
        assert payload["ExitTimeOut"] > sup.STOP_BUDGET

    def test_the_agent_does_not_get_an_exit_timeout(self):
        """Only the job with a model to tear down needs the longer grace."""
        payload = plistlib.loads(launchd.render(launchd.agent(Path("/r"), Path("/p"))))
        assert "ExitTimeOut" not in payload

    def test_supervisor_omits_throttle_interval(self):
        """The key was never in the supervisor plist; adding it would move bytes."""
        payload = plistlib.loads(launchd.render(launchd.supervisor(Path("/repo"), Path("/python"))))
        assert "ThrottleInterval" not in payload


class TestAgentPlist:
    def test_keepalive_restarts_only_a_nonzero_exit(self):
        """launchd.plist(5): "restarted in the inverse condition", so a zero exit
        (a deliberate `/shutdown`) stays stopped and a crash (non-zero) restarts.
        This is the plist-side assertion that the exit-0 behaviour depends on."""
        payload = plistlib.loads(launchd.render(launchd.agent(Path("/r"), Path("/p"))))
        assert payload["KeepAlive"] == {"SuccessfulExit": False}
        assert payload["RunAtLoad"] is True
        assert payload["ThrottleInterval"] == 10

    def test_program_is_the_agent_module(self):
        payload = plistlib.loads(launchd.render(launchd.agent(Path("/r"), Path("/p"))))
        assert payload["ProgramArguments"] == ["/p", "-m", "mlxshard.agent"]

    def test_environment_carries_only_pythonpath_never_mlx_peer(self):
        """Env wins over config.json in `peer_config()`, so an embedded peer would
        silently outrank the file and break "edit config.json, no reinstall"."""
        payload = plistlib.loads(launchd.render(launchd.agent(Path("/r"), Path("/p"))))
        assert payload["EnvironmentVariables"] == {"PYTHONPATH": "/r"}
        assert "MLX_PEER" not in payload["EnvironmentVariables"]

    def test_label_comes_from_config_at_call_time(self, monkeypatch):
        monkeypatch.setattr(config, "AGENT_LABEL", "test.agent.label")
        payload = plistlib.loads(launchd.render(launchd.agent(Path("/r"), Path("/p"))))
        assert payload["Label"] == "test.agent.label"

    def test_install_writes_the_plist_at_0600(self, tmp_path, no_launchctl):
        service = launchd.Service(
            label="x",
            plist=tmp_path / "x.plist",
            log=tmp_path / "x.log",
            keep_alive=False,
            program=["/p"],
            working_dir=tmp_path,
            env={"PYTHONPATH": "/r"},
        )
        installed = launchd.install(service)
        assert installed.plist == tmp_path / "x.plist"
        assert stat.S_IMODE((tmp_path / "x.plist").stat().st_mode) == 0o600
        assert plistlib.loads((tmp_path / "x.plist").read_bytes())["Label"] == "x"
        # bootout then bootstrap: the existing behaviour is preserved, not cloned.
        assert any("bootout" in call for call in no_launchctl)
        assert any("bootstrap" in call for call in no_launchctl)


class TestTokenLifecycle:
    def test_first_install_mints_a_0600_token(self, tmp_path):
        target = launchd.ensure_token(tmp_path / "agent.token")
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert len(target.read_bytes()) >= 40  # 32 bytes -> ~43 url-safe chars

    def test_reinstall_keeps_the_bytes(self, tmp_path):
        target = tmp_path / "agent.token"
        launchd.ensure_token(target)
        first = target.read_bytes()
        launchd.ensure_token(target)
        assert target.read_bytes() == first

    def test_a_readable_pre_existing_token_is_refused(self, tmp_path):
        target = tmp_path / "agent.token"
        target.write_bytes(b"already-a-token")
        target.chmod(0o644)
        with pytest.raises(launchd.TokenRefused, match="chmod 600"):
            launchd.ensure_token(target)
        # Refused, not silently repaired: the bytes are untouched.
        assert target.read_bytes() == b"already-a-token"

    def test_an_empty_file_is_minted(self, tmp_path):
        target = tmp_path / "agent.token"
        target.write_bytes(b"")
        launchd.ensure_token(target)
        assert target.read_bytes().strip()

    def test_an_invalid_token_is_refused_and_left_byte_for_byte(self, tmp_path):
        """An "invalid" token lands on `ensure_token`'s final refusal: the local
        half is the SOURCE and must never silently replace a secret it cannot
        explain. Mirrors the permissive case above."""
        target = tmp_path / "agent.token"
        original = "sec\u20acret".encode()
        target.write_bytes(original)
        target.chmod(0o600)
        with pytest.raises(launchd.TokenRefused, match=r"above U\+00FF"):
            launchd.ensure_token(target)
        assert target.read_bytes() == original

    def test_default_path_is_resolved_at_call_time(self, tmp_path, monkeypatch):
        """A default argument would freeze the import-time path and break /reload."""
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "late.token")
        assert launchd.ensure_token() == tmp_path / "late.token"

    def test_two_concurrent_installs_mint_exactly_one_token(self, tmp_path):
        """The docstring's guarantee, tested: the check-then-write is one critical
        section, so a second installer either sees the first's token or blocks on
        the lock — it never mints a second one. Two distinct tokens would
        de-authenticate whichever agent lost the race."""
        target = tmp_path / "agent.token"
        start = threading.Barrier(2)
        seen: list[bytes] = []
        errors: list[BaseException] = []

        def install() -> None:
            try:
                start.wait(5)
                launchd.ensure_token(target)
                seen.append(target.read_bytes())
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        workers = [threading.Thread(target=install, daemon=True) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(10)

        assert not errors
        assert len(seen) == 2
        assert len(set(seen)) == 1, "two installs produced two different tokens"


class TestSetPeer:
    def test_creates_the_file_with_0600(self, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        monkeypatch.delenv("MLX_PEER", raising=False)
        config.set_peer("me@10.99.0.2")
        assert json.loads(path.read_text()) == {"peer": "me@10.99.0.2"}
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert config.peer_config() == "me@10.99.0.2"

    def test_merges_and_preserves_other_keys(self, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"other": 1, "peer": "old"}))
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        monkeypatch.delenv("MLX_PEER", raising=False)
        config.set_peer("new@10.0.0.5")
        assert json.loads(path.read_text()) == {"other": 1, "peer": "new@10.0.0.5"}

    def test_env_still_wins_over_the_file(self, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        monkeypatch.delenv("MLX_PEER", raising=False)
        config.set_peer("file@10.99.0.2")
        monkeypatch.setenv("MLX_PEER", "env@10.0.0.9")
        assert config.peer_config() == "env@10.0.0.9"
        assert config.Cluster().peer == "env@10.0.0.9"

    def test_empty_peer_removes_the_key(self, tmp_path, monkeypatch):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"other": 1, "peer": "old"}))
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        config.set_peer("")
        assert json.loads(path.read_text()) == {"other": 1}

    def test_a_corrupt_file_is_refused_not_overwritten(self, tmp_path, monkeypatch):
        """`read_json` swallows ValueError for readers; a writer must not treat
        "damaged" as "empty" and drop every key it could not parse."""
        path = tmp_path / "config.json"
        path.write_text("{not json")
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        with pytest.raises(ValueError, match="not valid JSON"):
            config.set_peer("me@10.99.0.2")
        assert path.read_text() == "{not json"

    def test_a_missing_file_is_created_not_refused(self, tmp_path, monkeypatch):
        """The refusal above must not catch the ordinary first-write case."""
        path = tmp_path / "config.json"
        monkeypatch.setattr(config, "CLUSTER_CONFIG", path)
        monkeypatch.delenv("MLX_PEER", raising=False)
        config.set_peer("me@10.99.0.2")
        assert json.loads(path.read_text()) == {"peer": "me@10.99.0.2"}


class TestStaleSweep:
    """The sweep removes what this tool installed, by content, across a rename."""

    def _plist(self, directory, label, program):
        plist = directory / f"{label}.plist"
        plist.write_bytes(
            plistlib.dumps({"Label": label, "ProgramArguments": list(program)})
        )
        return plist

    def test_sweeps_an_old_supervisor_label(self, tmp_path, monkeypatch, no_launchctl):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        old = self._plist(
            tmp_path, "dev.shardly.supervisor.old", ["/py", "-m", "mlxshard.supervisor"]
        )
        assert launchd.sweep_stale(old) is True
        assert not old.exists()
        # Idempotent: a second call finds nothing.
        assert launchd.sweep_stale(old) is False

    def test_sweeps_an_old_agent_label(self, tmp_path, monkeypatch, no_launchctl):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        old = self._plist(tmp_path, "com.example.agent", ["/py", "-m", "mlxshard.agent"])
        assert launchd.sweep_stale(old) is True
        assert not old.exists()

    def test_leaves_an_unrelated_service_alone(self, tmp_path, monkeypatch, no_launchctl):
        """Anything that does not launch this tool is not ours to delete."""
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        stranger = self._plist(tmp_path, "com.example.unrelated", ["/usr/bin/thing"])
        assert launchd.sweep_stale(stranger) is False
        assert stranger.exists()
        assert no_launchctl == []

    def test_leaves_an_unreadable_plist_alone(self, tmp_path, monkeypatch, no_launchctl):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        broken = tmp_path / "com.example.broken.plist"
        broken.write_bytes(b"not a plist")
        assert launchd.sweep_stale(broken) is False
        assert broken.exists()
        assert no_launchctl == []

    def test_never_sweeps_a_current_label(self, tmp_path, monkeypatch, no_launchctl):
        """A running supervisor must not boot itself out mid-install."""
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        live = self._plist(
            tmp_path, launchd.SUPERVISOR_LABEL, ["/py", "-m", "mlxshard.supervisor"]
        )
        assert launchd.sweep_stale(live) is False
        assert live.exists()
        assert no_launchctl == []

    def test_stale_plists_finds_only_retired_ones(self, tmp_path, monkeypatch):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        monkeypatch.setattr(config, "AGENT_LABEL", "dev.shardly.agent")
        self._plist(tmp_path, launchd.SUPERVISOR_LABEL, ["/py", "-m", "mlxshard.supervisor"])
        self._plist(tmp_path, "dev.shardly.agent", ["/py", "-m", "mlxshard.agent"])
        old = self._plist(tmp_path, "com.example.retired", ["/py", "-m", "mlxshard.agent"])
        self._plist(tmp_path, "com.example.other", ["/usr/bin/thing"])
        assert launchd.stale_plists() == [old]


class TestLabelNamespace:
    """Every label a public install writes lives in a domain the project owns.

    A label starting `net.` claims a registrable domain, and the one this project
    used to claim was a private home domain that resolves nowhere. These
    assertions make a second namespace impossible to add without noticing.
    """

    def test_labels_use_the_project_domain(self):
        assert launchd.SUPERVISOR_LABEL == "dev.shardly.supervisor"
        assert config.AGENT_LABEL == "dev.shardly.agent"

    def test_no_label_claims_a_foreign_domain(self):
        for label in (launchd.SUPERVISOR_LABEL, config.AGENT_LABEL):
            assert label.startswith("dev.shardly."), label

    def test_the_sweep_names_no_retired_label(self):
        """Identity is what a plist runs, not what it was called.

        A rename should not leave its predecessor's name in the source: the
        sweep has to keep working after a second rename, and it does that by
        reading `ProgramArguments`.
        """
        assert not hasattr(launchd, "SWEEPABLE_LABELS")
        assert launchd.OURS_ARGV


class TestInstallAgent:
    def test_install_mints_token_records_peer_and_sweeps_legacy(
        self, tmp_path, monkeypatch, no_launchctl
    ):
        """The one path `agent install` takes: sweep 6f, mint the token, record
        the peer, then load the plist — each piece landing where the plan says."""
        cluster = tmp_path / "cluster"
        cluster.mkdir()
        legacy = tmp_path / "com.example.retired-agent.plist"
        legacy.write_bytes(
            plistlib.dumps(
                {"Label": "com.example.retired-agent",
                 "ProgramArguments": ["/py", "-m", "mlxshard.agent"]}
            )
        )
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        monkeypatch.setattr(config, "CLUSTER_CONFIG", cluster / "config.json")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", cluster / "agent.token")
        monkeypatch.delenv("MLX_PEER", raising=False)
        monkeypatch.setenv("MLX_PEER", "peer@10.99.0.2")

        installed = launchd.install_agent(Path("/repo"), Path("/python"))

        assert not legacy.exists()
        assert stat.S_IMODE((cluster / "agent.token").stat().st_mode) == 0o600
        assert json.loads((cluster / "config.json").read_text()) == {"peer": "peer@10.99.0.2"}
        assert installed.plist.name == f"{config.AGENT_LABEL}.plist"
        assert plistlib.loads(installed.plist.read_bytes())["KeepAlive"] == {
            "SuccessfulExit": False
        }

    def test_a_failed_bootstrap_is_reported_not_swallowed(self, tmp_path, monkeypatch):
        """The plist is written either way; `loaded=False` is what stops
        `agent install` from printing "installed" with nothing running."""
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "agent.token")
        monkeypatch.setattr(config, "CLUSTER_CONFIG", tmp_path / "config.json")
        monkeypatch.delenv("MLX_PEER", raising=False)

        class Done:
            returncode = 1
            stdout = ""
            stderr = "Bootstrap failed: 5: Input/output error"

        monkeypatch.setattr(launchd, "_launchctl", lambda *a, **k: Done())
        installed = launchd.install_agent(Path("/repo"), Path("/python"))
        assert installed.loaded is False
        assert "Input/output error" in installed.error

    def test_a_peerless_install_creates_no_config_file(self, tmp_path, monkeypatch, no_launchctl):
        """No peer and no file: `set_peer("")` must not leave a `{}` behind, nor
        rewrite one every install (the docstring now matches the behaviour)."""
        cluster = tmp_path / "cluster"
        cluster.mkdir()
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        monkeypatch.setattr(config, "CLUSTER_CONFIG", cluster / "config.json")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", cluster / "agent.token")
        monkeypatch.delenv("MLX_PEER", raising=False)
        launchd.install_agent(Path("/repo"), Path("/python"))
        assert not (cluster / "config.json").exists()


class TestSymlinkTempAttack:
    def test_a_preplanted_temp_symlink_cannot_redirect_the_write(self, tmp_path):
        """The disclosure primitive: a local attacker pre-plants
        `<name>.<pid>.tmp` as a symlink to a file they can read, and the
        predictable-name `O_CREAT|O_TRUNC` write followed it, pouring the bearer
        token into the victim. `mkstemp`'s `O_EXCL` refuses the existing entry."""
        victim = tmp_path / "victim.txt"
        victim.write_bytes(b"IMPORTANT DATA")
        target = tmp_path / "agent.token"
        # Exactly the name the old writer would have used.
        planted = tmp_path / f"agent.token.{os.getpid()}.tmp"
        planted.symlink_to(victim)

        store.write_bytes_atomic(target, b"secret-token", 0o600)

        assert victim.read_bytes() == b"IMPORTANT DATA"  # untouched
        assert target.read_bytes() == b"secret-token"  # written via a new name
        assert planted.is_symlink()  # the plant still there

    def test_a_failed_write_leaves_no_temp_behind(self, tmp_path):
        """The old `finally` closed the fd but left the .tmp on an exception."""
        target = tmp_path / "f"

        class Boom(RuntimeError):
            pass

        with pytest.raises(Boom):
            with store._tmp_file(target, 0o600) as fd:
                os.write(fd, b"partial")
                raise Boom()
        assert list(tmp_path.glob("f.*.tmp")) == []
        assert not target.exists()


class TestLockReentrancy:
    #: A hang is not a red test: without this the deadlock waits for the runner's
    #: whole-suite timeout. Five seconds is far beyond the real work.
    TIMEOUT = 5

    def test_write_bytes_atomic_inside_locked_does_not_deadlock(self, tmp_path):
        """The token path does check-then-write in one `_locked` section and calls
        `write_bytes_atomic` inside it; a non-reentrant flock would hang."""
        target = tmp_path / "f"
        _run_with_timeout(lambda: self._nested(target), self.TIMEOUT)
        assert target.read_bytes() == b"x"

    @staticmethod
    def _nested(target: Path) -> None:
        with store._locked(target):
            store.write_bytes_atomic(target, b"x", 0o600)

    def test_a_different_path_really_locks(self, tmp_path):
        """A second `_locked(B)` must still block while another thread holds B,
        even though this thread holds A. Deduping on anything path-independent
        would let it sail through."""
        a, b = tmp_path / "a", tmp_path / "b"
        release = threading.Event()
        entered_b = threading.Event()

        def hold_b() -> None:
            with store._locked(b):
                entered_b.set()
                release.wait(5)

        worker = threading.Thread(target=hold_b, daemon=True)
        worker.start()
        assert entered_b.wait(5)

        got_b = threading.Event()

        def grab_b() -> None:
            with store._locked(b):
                got_b.set()

        grabber = threading.Thread(target=grab_b, daemon=True)
        try:
            with store._locked(a):
                grabber.start()
                # B is held by `worker`, so this must wait — joining would be a bug.
                assert not got_b.wait(0.5), "a second _locked(B) joined A's section"
        finally:
            release.set()
            worker.join(5)
        grabber.join(5)
        assert got_b.is_set()  # released once the other thread let go


class TestTokenState:
    """The ONE predicate: `agent token`, `_Token.load` and `ensure_token` agree."""

    def test_state_codes(self, tmp_path):
        missing = tmp_path / "absent"
        assert launchd.token_state(missing)[0] == "missing"

        empty = tmp_path / "empty"
        empty.write_bytes(b"\n")
        empty.chmod(0o600)
        assert launchd.token_state(empty)[0] == "empty"

        open_file = tmp_path / "open"
        open_file.write_bytes(b"secret")
        open_file.chmod(0o644)
        assert launchd.token_state(open_file)[0] == "permissive"

        good = tmp_path / "good"
        good.write_bytes(b"secret")
        good.chmod(0o600)
        assert launchd.token_state(good) == ("ok", "")

    def test_an_empty_0600_file_is_not_ok(self, tmp_path):
        """The controller's reproduction: agentcli certified exactly this file
        while `_Token.load` refused it."""
        path = tmp_path / "agent.token"
        path.write_bytes(b"")
        path.chmod(0o600)
        assert launchd.token_state(path)[0] == "empty"
        assert launchd.token_problem(path)[0] is False

    @pytest.mark.parametrize(
        ("payload", "fragment"),
        [
            (b"secret\r\nX-Injected: yes", "newline"),
            (b"sec\nret", "newline"),
            (b"\xff\xfe", "not valid UTF-8"),
            # The U+00FF rule, not merely "valid UTF-8": `http.client` encodes
            # header values as latin-1 and raises UnicodeEncodeError here.
            ("sec\u20ac".encode(), "above U+00FF"),
        ],
        ids=["crlf", "bare-lf", "non-utf8", "euro"],
    )
    def test_a_token_no_client_can_send_is_invalid(self, tmp_path, payload, fragment):
        path = tmp_path / "agent.token"
        path.write_bytes(payload)
        path.chmod(0o600)
        code, reason = launchd.token_state(path)
        assert code == "invalid"
        assert fragment in reason
        assert launchd.INVALID_TOKEN_FIX in reason

    @pytest.mark.parametrize(
        "payload",
        # Measured against the real `putheader`: these all pass. Refusing them
        # would de-authenticate a token that currently works.
        [b"sec\x00ret", b"sec\tret", "sec\u00e9".encode(), b"sec\xc3\xbf"],
        ids=["nul", "tab", "e-acute", "u00ff"],
    )
    def test_characters_http_client_accepts_stay_ok(self, tmp_path, payload):
        path = tmp_path / "agent.token"
        path.write_bytes(payload)
        path.chmod(0o600)
        assert launchd.token_state(path) == ("ok", "")

    def test_content_is_reported_before_a_bad_mode(self, tmp_path):
        """A CRLF token at 0644 is `invalid`, not `permissive`: the content fault
        is the more actionable one, and rotation replaces the file anyway."""
        path = tmp_path / "agent.token"
        path.write_bytes(b"secret\r\nX: y")
        path.chmod(0o644)
        assert launchd.token_state(path)[0] == "invalid"

    def test_the_daemon_refuses_an_invalid_token(self, tmp_path):
        from mlxshard import agent

        path = tmp_path / "agent.token"
        path.write_bytes(b"sec\nret")
        path.chmod(0o600)
        assert agent._Token().load(path) is False

    def test_an_invalid_token_makes_the_endpoint_unavailable(self, tmp_path, monkeypatch):
        """`expected=None` re-asks `token_state` every call, so `/control` closes
        rather than opening on a token file no client could present."""
        path = tmp_path / "agent.token"
        path.write_bytes(b"sec\nret")
        path.chmod(0o600)
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", path)
        status, reason = launchd.bearer_ok({"Authorization": "Bearer sec"})
        assert status == launchd.UNAVAILABLE
        assert "unusable" in reason


class TestLaunchctlAbsence:
    def test_a_missing_launchctl_is_a_returncode_not_a_traceback(self, monkeypatch):
        def absent(*a, **k):
            raise FileNotFoundError(2, "No such file or directory", "launchctl")

        monkeypatch.setattr(launchd.subprocess, "run", absent)
        result = launchd._launchctl("print", "x")
        assert result.returncode != 0
        assert "not found" in result.stderr


class TestLaunchctlTimeout:
    """A wedged launchd must not hang `doctor`, `autostart` or `agent install`.

    launchctl talks to launchd over a synchronous RPC; when that daemon wedges,
    `subprocess.run` with no `timeout=` never returns. The helper that every
    call sites shares therefore carries the bound, so a caller cannot forget it.
    """

    def test_a_hung_launchctl_is_a_returncode_naming_the_timeout(self, monkeypatch):
        def hung(*a, **k):
            raise subprocess.TimeoutExpired(cmd=["launchctl", "print"], timeout=1.0)

        monkeypatch.setattr(launchd.subprocess, "run", hung)
        result = launchd._launchctl("print", "gui/1/x")
        assert result.returncode != 0
        assert f"{launchd.LAUNCHCTL_TIMEOUT:g}s" in result.stderr
        assert "timed out" in result.stderr

    def test_the_timeout_is_actually_passed_to_subprocess(self, monkeypatch):
        """Not just the handler: a refactor that drops `timeout=` must fail here."""
        seen: dict[str, object] = {}

        def record(*a, **k):
            seen.update(k)
            return subprocess.CompletedProcess(a, 0, "", "")

        monkeypatch.setattr(launchd.subprocess, "run", record)
        launchd._launchctl("bootout", "gui/1/x")
        assert seen["timeout"] == launchd.LAUNCHCTL_TIMEOUT


class TestOneSupervisorLog:
    """One file for the supervisor's stdout, however it was started.

    The launchd service wrote `~/Library/Logs/mlx-supervisor.log` while a manual
    `mlxshard supervisor` run was pointed at `~/mlx-cluster/logs/` by hand. Both
    are defensible alone, which is why they survived: the drift only bites an
    operator who goes looking for the process that started rank0/rank1 — in the
    directory those two write to.
    """

    def test_launchd_and_config_name_the_same_file(self):
        from mlxshard import config, launchd

        assert launchd.LOG == config.SUPERVISOR_LOG

    def test_it_lives_beside_the_children_it_manages(self):
        """Not `~/Library/Logs`: rank0/rank1/supervised are all under LOGS."""
        from pathlib import Path as _Path

        from mlxshard import config

        assert config.SUPERVISOR_LOG.parent == _Path(config.LOGS)
        assert config.SUPERVISOR_LOG.name == "supervisor.log"

    def test_the_plist_points_at_it(self):
        from mlxshard import config, launchd

        service = launchd.supervisor("/repo", "/python")
        assert service.log == config.SUPERVISOR_LOG
