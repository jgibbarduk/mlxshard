"""The two launchd services, the token lifecycle, and the peer writer.

The load-bearing assertion here is the FIRST class: the supervisor's plist is
compared to a golden rendering captured from the code BEFORE `launchd` was
generalised. Two services now share one renderer, and the whole point is that
the supervisor's bytes did not move when the second policy was added.
"""

from __future__ import annotations

import json
import plistlib
import stat
from pathlib import Path

import pytest

from mlxshard import config, launchd, store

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
\t<key>KeepAlive</key>
\t<false/>
\t<key>Label</key>
\t<string>local.mlxshard.supervisor</string>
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

        return Done()

    monkeypatch.setattr(launchd, "_launchctl", fake)
    return calls


class TestSupervisorBytesUnchanged:
    def test_rendered_supervisor_is_byte_identical(self):
        rendered = launchd.render(
            launchd.supervisor(Path("/repo"), Path("/python"), 300)).decode()
        expected = _GOLDEN_SUPERVISOR.format(
            repo="/repo", python="/python", log=launchd.LOG)
        assert rendered == expected

    def test_supervisor_policy_is_still_keepalive_false(self):
        assert launchd.supervisor(Path("/repo"), Path("/python")).keep_alive is False

    def test_supervisor_omits_throttle_interval(self):
        """The key was never in the supervisor plist; adding it would move bytes."""
        payload = plistlib.loads(
            launchd.render(launchd.supervisor(Path("/repo"), Path("/python"))))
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
        assert payload["ProgramArguments"] == [
            "/p", "-m", "mlxshard.agent"]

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
            label="x", plist=tmp_path / "x.plist", log=tmp_path / "x.log",
            keep_alive=False, program=["/p"], working_dir=tmp_path,
            env={"PYTHONPATH": "/r"})
        launchd.install(service)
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

    def test_default_path_is_resolved_at_call_time(self, tmp_path, monkeypatch):
        """A default argument would freeze the import-time path and break /reload."""
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", tmp_path / "late.token")
        assert launchd.ensure_token() == tmp_path / "late.token"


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


class TestStaleSweep:
    def test_sweeps_a_legacy_label_once(self, tmp_path, monkeypatch, no_launchctl):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        legacy = tmp_path / f"{launchd.LEGACY_AGENT_LABEL}.plist"
        legacy.write_bytes(b"old")
        assert launchd.sweep_stale(launchd.LEGACY_AGENT_LABEL) is True
        assert not legacy.exists()
        # Second run: nothing to remove, still no error.
        assert launchd.sweep_stale(launchd.LEGACY_AGENT_LABEL) is False

    def test_leaves_the_current_supervisor_label_alone(self, tmp_path, monkeypatch,
                                                      no_launchctl):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        current = tmp_path / f"{launchd.LABEL}.plist"
        current.write_bytes(b"live")
        assert launchd.sweep_stale(launchd.LABEL) is False
        assert current.exists()
        assert no_launchctl == []  # not even booted out

    def test_leaves_the_agent_label_alone(self, tmp_path, monkeypatch, no_launchctl):
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        monkeypatch.setattr(config, "AGENT_LABEL", "agent.live")
        live = tmp_path / "agent.live.plist"
        live.write_bytes(b"live")
        assert launchd.sweep_stale("agent.live") is False
        assert live.exists()
        assert no_launchctl == []


class TestInstallAgent:
    def test_install_mints_token_records_peer_and_sweeps_legacy(
            self, tmp_path, monkeypatch, no_launchctl):
        """The one path `agent install` takes: sweep 6f, mint the token, record
        the peer, then load the plist — each piece landing where the plan says."""
        cluster = tmp_path / "cluster"
        cluster.mkdir()
        legacy = tmp_path / f"{launchd.LEGACY_AGENT_LABEL}.plist"
        legacy.write_bytes(b"old")
        monkeypatch.setattr(launchd, "_launch_agents", lambda: tmp_path)
        monkeypatch.setattr(config, "CLUSTER_CONFIG", cluster / "config.json")
        monkeypatch.setattr(config, "AGENT_TOKEN_FILE", cluster / "agent.token")
        monkeypatch.delenv("MLX_PEER", raising=False)
        monkeypatch.setenv("MLX_PEER", "peer@10.99.0.2")

        plist = launchd.install_agent(Path("/repo"), Path("/python"))

        assert not legacy.exists()
        assert stat.S_IMODE((cluster / "agent.token").stat().st_mode) == 0o600
        assert json.loads((cluster / "config.json").read_text()) == {
            "peer": "peer@10.99.0.2"}
        assert plist.name == f"{config.AGENT_LABEL}.plist"
        assert plistlib.loads(plist.read_bytes())["KeepAlive"] == {
            "SuccessfulExit": False}


class TestLockReentrancy:
    def test_write_bytes_atomic_inside_locked_does_not_deadlock(self, tmp_path):
        """The token path does check-then-write in one `_locked` section and calls
        `write_bytes_atomic` inside it; a non-reentrant flock would hang."""
        target = tmp_path / "f"
        with store._locked(target):
            store.write_bytes_atomic(target, b"x", 0o600)
        assert target.read_bytes() == b"x"
