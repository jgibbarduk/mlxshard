"""The `mlxshard agent` command group and doctor's agent check.

This module exists so `cli.py` — already the repo's largest file — takes one
registration, one doctor line and one service factory, not six more commands.
Nothing here is a second server or a second client: it calls `launchd` for the
LaunchAgent, `agentclient` for the wire, and `config` for the token and peer.

The three states `status` must keep apart are genuinely different, and the token
file alone cannot tell them apart: it survives `uninstall` and a failed
`bootstrap`, so "agentclient.installed()" is not "installed". The plist on disk
is the installation marker, the launchd job is the load state, and only a live
`/health` answer is "answering".
"""

from __future__ import annotations

import stat
from pathlib import Path

from . import agentclient, config, launchd
from .config import CLUSTER_DEFAULT
from .exits import FAIL as EXIT_FAIL, OK as EXIT_OK
from .shell import log


def _service_root() -> Path:
    """The import root the plists put on `PYTHONPATH`.

    One derivation for every service this package installs. It is `src/`, not
    the repo root: `launchd` puts this on `PYTHONPATH` and `mlxshard` lives one
    level down.
    """
    return Path(__file__).resolve().parents[1]


def supervisor_service(idle: int = launchd.DEFAULT_IDLE_SECONDS) -> launchd.Service:
    """The supervisor's LaunchAgent, built from the one root derivation."""
    return launchd.supervisor(_service_root(), CLUSTER_DEFAULT.venv_py, idle)


def agent_service() -> launchd.Service:
    """The node agent's LaunchAgent, built from the one root derivation."""
    return launchd.agent(_service_root(), CLUSTER_DEFAULT.venv_py)


def cmd_agent(action: str = "status") -> int:
    """Install, remove, inspect, reload or stop this Mac's node agent.

    Parameters
    ----------
    status
        Three states kept distinct: not installed here, installed but not
        loaded, and loaded and answering.
    reload
        Re-read the token and peer config without restarting the process.
    shutdown
        Stop the agent. LOOPBACK ONLY by design: the agent requires a loopback
        caller for `/shutdown`, so a `--peer` target could never work and does
        not exist. The agent stays stopped until the next login or a reinstall.
    token
        Report the token file's path and mode; the bytes are never printed.
    """
    handlers = {
        "install": _install,
        "uninstall": _uninstall,
        "status": _status,
        "reload": _reload,
        "shutdown": _shutdown,
        "token": _token,
    }
    return handlers[action]()


def _install() -> int:
    """Run THE installer, then refuse to claim success if launchd did not load."""
    try:
        installed = launchd.install_agent(_service_root(), CLUSTER_DEFAULT.venv_py)
    except (launchd.TokenRefused, ValueError) as exc:
        log(f"agent not installed: {exc}")
        return EXIT_FAIL
    if not installed.loaded:
        log(f"wrote {installed.plist} but launchd refused to load it: "
            f"{installed.error}")
        log("  the agent is NOT running; fix: mlxshard agent install")
        return EXIT_FAIL
    print(f"installed {installed.plist}")
    print(f"token: {config.AGENT_TOKEN_FILE}")
    peer = config.peer_config()
    print(f"peer: {peer or 'none (single-Mac mode)'}")
    return EXIT_OK


def _uninstall() -> int:
    """Unload and delete the plist, and say plainly that the token stays."""
    service = agent_service()
    launchd.uninstall(service)
    print(f"agent uninstalled ({service.label} removed from launchd)")
    print(f"token KEPT at {config.AGENT_TOKEN_FILE} — the peer's copy stays "
          f"valid; delete the file to revoke it")
    return EXIT_OK


def _status() -> int:
    """Combine what launchd knows with a live probe, as three distinct states."""
    service = agent_service()
    if not service.plist.exists():
        print("agent: not installed here — fix: mlxshard agent install")
        return EXIT_OK
    loaded, state = launchd.status(service)
    if not loaded:
        print(f"agent: installed but not loaded ({state}) — "
              f"fix: mlxshard agent install")
        return EXIT_FAIL
    result = agentclient.command("health")
    if not result.ok:
        print(f"agent: loaded but not answering — {result.error()}")
        return EXIT_FAIL
    payload = result.payload or {}
    version = payload.get("version", "?")
    uptime = payload.get("uptime", "?")
    print(f"agent: loaded and answering (version {version}, up {uptime}s)")
    return EXIT_OK


def _reload() -> int:
    """Re-read the agent's token and peer config; a 500 is a failure, not a win."""
    result = agentclient.command("reload", method="POST")
    if not result.ok:
        log(f"reload failed: {result.error()}")
        return EXIT_FAIL
    payload = result.payload or {}
    peer = str(payload.get("peer") or "")
    print(f"reloaded; peer: {peer or 'single-Mac mode'}")
    return EXIT_OK


def _shutdown() -> int:
    """Stop the agent over loopback. A remote shutdown is impossible, by design."""
    result = agentclient.command("shutdown", method="POST")
    if not result.ok:
        log(f"shutdown failed: {result.error()}")
        return EXIT_FAIL
    print("agent shutting down; it stays stopped until the next login or "
          "`mlxshard agent install`")
    return EXIT_OK


def _token() -> int:
    """Report the token file's path and mode. Never the bytes."""
    path = config.AGENT_TOKEN_FILE
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        log(f"token: {path} — not created yet; fix: mlxshard agent install")
        return EXIT_FAIL
    if mode & 0o077:
        log(f"token: {path} — mode 0o{mode:o} is group/other-readable; "
            f"fix: chmod 600 {path}")
        return EXIT_FAIL
    print(f"token: {path} (0o{mode:o})")
    return EXIT_OK


def agent_check() -> int:
    """Doctor's one line about the agent; the count of problems it found.

    "No token file" is not a problem: one Mac is a complete install. Everything
    past that is, because an installed agent that is not loaded, not reachable,
    or refusing this caller looks exactly like a healthy idle node otherwise.
    """
    if not config.AGENT_TOKEN_FILE.is_file():
        print("agent: not installed here")
        return 0
    service = agent_service()
    loaded, state = launchd.status(service)
    if not service.plist.exists() or not loaded:
        print(f"agent: installed but not loaded ({state}) — "
              f"fix: mlxshard agent install")
        return 1
    result = agentclient.command("health")
    if result.unreachable:
        print(f"agent: loaded but unreachable on port {config.AGENT_PORT}")
        return 1
    if result.status == 401:
        print(f"agent: loaded, token refused — {result.error()}; "
              f"token file {config.AGENT_TOKEN_FILE}")
        return 1
    if result.status == 403:
        print(f"agent: loaded but refused — {result.error()}")
        return 1
    if not result.ok:
        print(f"agent: loaded but not healthy — {result.error()}")
        return 1
    peer = config.peer_config()
    if peer:
        print(f"agent: loaded and answering — peer {peer}")
    else:
        print("agent: loaded and answering — single-Mac mode")
    return 0
