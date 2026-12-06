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
from typing import Literal

from . import agentclient, config, launchd
from .config import CLUSTER_DEFAULT
from .exits import FAIL as EXIT_FAIL, OK as EXIT_OK, USAGE as EXIT_USAGE
from .shell import log

#: THE action list. `cli.py`'s `Literal` is built from this, so a new action is
#: added once and cannot be offered by the parser but missing from the dispatch.
ACTIONS = ("install", "uninstall", "status", "reload", "shutdown", "token", "start", "stop")
Action = Literal[*ACTIONS]

#: The consequence of the settled one-token-per-cluster decision, said out loud.
#: Per-host tokens are deferred (`sync token` copies the one token); until then a
#: compromised peer holds THIS Mac's control-plane credential. The tool must not
#: stay silent about that — it is not something an operator can infer.
_SHARED_TOKEN_NOTE = (
    "the peer holds a copy of this token only after `mlxshard sync --action "
    "token`; once it does, a compromise of either Mac reaches both control "
    "planes (per-host tokens are deferred)"
)


def _token_warning() -> str:
    """What to say about the token's reach, which depends on whether there is a peer.

    Two states, because the first one is a fact about the install and the second
    would be a fact about the PAIR — which this function cannot know:

    * **No peer** -> nothing. A single-Mac install shares its token with nobody,
      and a warning about a peer that does not exist is noise an operator learns
      to skip.
    * **Peer** -> the invariant, phrased so it is true both before and after
      `sync token`. It must NOT assert "shared" (false on a fresh pair) or "not
      shared" (false after a sync) — there is no local flag recording that, and
      inventing one would be a second source of truth for a one-line message.
      The consequence is therefore stated as conditional, and `sync token` states
      it flatly at the moment it becomes true.
    """
    if not config.peer_config():
        return ""
    return _SHARED_TOKEN_NOTE


def _service_root() -> Path:
    """The import root the plists put on `PYTHONPATH`.

    `config.SRC_ROOT` is the one derivation, not a second copy of `parents[N]`.
    """
    return config.SRC_ROOT


def supervisor_service(idle: int = launchd.DEFAULT_IDLE_SECONDS) -> launchd.Service:
    """The supervisor's LaunchAgent, built from the one root derivation."""
    return launchd.supervisor(_service_root(), CLUSTER_DEFAULT.venv_py, idle)


def agent_service() -> launchd.Service:
    """The node agent's LaunchAgent, built from the one root derivation."""
    return launchd.agent(_service_root(), CLUSTER_DEFAULT.venv_py)


def install_result(installed: launchd.Installed, subject: str, fix: str) -> int:
    """Report a write-then-load outcome; the ONE policy for both install verbs.

    `launchd.install` writes the plist whether or not `bootstrap` accepts it, so
    a caller that printed success on the path alone could claim an install that
    runs nothing. Both `agent install` and `autostart install` take their exit
    code from here, so the two commands cannot drift on what "installed" means.
    """
    if installed.loaded:
        return EXIT_OK
    log(f"wrote {installed.plist} but launchd refused to load it: {installed.error}")
    log(f"  the {subject} is NOT running; fix: {fix}")
    return EXIT_FAIL


def cmd_agent(action: Action = "status") -> int:
    """Install, remove, inspect, reload, start, stop or query this Mac's agent.

    Parameters
    ----------
    action
        install writes the LaunchAgent, mints the token and loads the job;
        uninstall unloads it and keeps the token; status distinguishes not
        installed from installed-but-not-loaded from loaded-and-answering;
        reload re-reads the token and peer config; shutdown stops the AGENT
        LOCALLY ONLY (the agent requires a loopback caller, so there is no
        --peer target and cannot be); start and stop change the MODEL's life
        through the supervisor's control path — the SUPERVISED way to do it,
        unlike `mlxshard stop`, which still kills ranks directly; token reports
        the token file's path, mode and the daemon's own verdict on its
        contents, never the bytes.
    """
    handlers = {
        "install": _install,
        "uninstall": _uninstall,
        "status": _status,
        "reload": _reload,
        "shutdown": _shutdown,
        "token": _token,
        "start": _model_start,
        "stop": _model_stop,
    }
    handler = handlers.get(action)
    if handler is None:
        log(f"unknown agent action {action!r}; expected one of: {', '.join(ACTIONS)}")
        return EXIT_USAGE
    return handler()


def _install() -> int:
    """Run THE installer, then refuse to claim success if launchd did not load."""
    try:
        installed = launchd.install_agent(_service_root(), CLUSTER_DEFAULT.venv_py)
    except (launchd.TokenRefused, ValueError, OSError) as exc:
        log(f"agent not installed: {exc}")
        return EXIT_FAIL
    if install_result(installed, "agent", "mlxshard agent install") != EXIT_OK:
        return EXIT_FAIL
    print(f"installed {installed.plist}")
    print(f"token: {config.AGENT_TOKEN_FILE}")
    print(_token_warning())
    peer = config.peer_config()
    print(f"peer: {peer or 'none (single-Mac mode)'}")
    return EXIT_OK


def _uninstall() -> int:
    """Unload and delete the plist, and say plainly that the token stays."""
    service = agent_service()
    was_installed = service.plist.exists()
    launchd.uninstall(service)
    print(
        f"agent uninstalled ({service.label} "
        f"{'removed from' if was_installed else 'was already absent from'} "
        f"launchd)"
    )
    print(
        f"token KEPT at {config.AGENT_TOKEN_FILE} — so a reinstall does not "
        f"invalidate the token this Mac already uses; the peer keeps whatever "
        f"copy it has — run `mlxshard sync --action token` to give both Macs "
        f"the same one"
    )
    return EXIT_OK


def _status() -> int:
    """Combine what launchd knows with a live probe, as three distinct states."""
    service = agent_service()
    if not service.plist.exists():
        print("agent: not installed here — fix: mlxshard agent install")
        return EXIT_OK
    loaded, state = launchd.status(service)
    if not loaded:
        print(f"agent: installed but not loaded ({state}) — fix: mlxshard agent install")
        return EXIT_FAIL
    result = agentclient.command("health")
    if not result.ok:
        print(f"agent: loaded but not answering — {result.error()}")
        return EXIT_FAIL
    payload = result.payload or {}
    version = str(payload.get("version") or "")
    uptime = payload.get("uptime")
    details = [
        part
        for part in (
            f"version {version}" if version else "",
            f"up {uptime}s" if uptime is not None else "",
        )
        if part
    ]
    suffix = f" ({', '.join(details)})" if details else ""
    print(f"agent: loaded and answering{suffix}")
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
    print("agent shutting down; it stays stopped until the next login or `mlxshard agent install`")
    return EXIT_OK


def _lifecycle(action: str, *, expected_running: bool) -> int:
    """POST one model-lifecycle verb and report the state it OBSERVED.

    The exit code follows the RESULT, not the request: asking the supervisor to
    start is not the model running, and a caller that cannot tell them apart
    believes a machine that failed to load. The supervisor's own sentence is
    printed on failure — it names launchd or the token, which this layer cannot.
    """
    result = agentclient.command(action, method="POST")
    if not result.ok:
        log(f"{action} failed: {result.error()}")
        return EXIT_FAIL
    payload = result.payload or {}
    running = payload.get("running")
    state = "running" if running else "stopped"
    if running is expected_running:
        print(f"model {state}")
        return EXIT_OK
    log(f"model {state}; the supervisor did not report it {action}ed")
    return EXIT_FAIL


def _model_start() -> int:
    """Start the model through the supervisor — the supervised path."""
    return _lifecycle("start", expected_running=True)


def _model_stop() -> int:
    """Stop the model through the supervisor — the supervised path."""
    return _lifecycle("stop", expected_running=False)


def _token() -> int:
    """Report the token file's path, mode and the daemon's verdict. Never bytes."""
    path = config.AGENT_TOKEN_FILE
    if not path.exists():
        log(f"token: {path} — not created yet; fix: mlxshard agent install")
        log("  `mlxshard agent status` is the authority on whether the agent is actually installed")
        return EXIT_FAIL
    ok, reason = launchd.token_problem(path)
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        log(f"token: {path} — cannot read: {exc}")
        return EXIT_FAIL
    if not ok:
        log(f"token: {path} (0o{mode:o}) — the daemon would refuse it: {reason}")
        return EXIT_FAIL
    print(f"token: {path} (0o{mode:o})")
    print(_token_warning())
    return EXIT_OK


def agent_check() -> int:
    """Doctor's one line about the agent; the count of problems it found.

    The token file is NOT the installation marker — it survives `uninstall` and
    a failed `bootstrap`. So the single-Mac OK state is the absence of BOTH the
    plist and the token; a plist with no token is a real fault (the daemon exits
    2 and every request 401s), and a token with no plist is the leftover after
    an uninstall or a refused load.
    """
    service = agent_service()
    plist_exists = service.plist.exists()
    token_exists = config.AGENT_TOKEN_FILE.exists()
    if not plist_exists and not token_exists:
        print("agent: not installed here")
        return 0
    if not token_exists:
        print(
            f"agent: installed but the token is missing "
            f"({config.AGENT_TOKEN_FILE}) — the daemon refuses to start; "
            f"fix: mlxshard agent install"
        )
        return 1
    loaded, state = launchd.status(service)
    if not plist_exists or not loaded:
        print(f"agent: installed but not loaded ({state}) — fix: mlxshard agent install")
        return 1
    result = agentclient.command("health")
    if result.unreachable:
        print(f"agent: loaded but unreachable on port {config.AGENT_PORT}")
        return 1
    if result.status == 401:
        print(
            f"agent: loaded, token refused — {result.error()}; token file {config.AGENT_TOKEN_FILE}"
        )
        return 1
    if result.status == 403:
        print(f"agent: loaded but refused — {result.error()}")
        return 1
    if not result.ok:
        print(f"agent: loaded but not healthy — {result.error()}")
        return 1
    peer = config.peer_config()
    if not peer:
        print("agent: loaded and answering — single-Mac mode")
        return 0
    # The LOCAL half answered. Ask the PEER directly, through `command` rather
    # than `probe`: a rejected token is not an absent peer, and `probe`
    # deliberately collapses both to None for the read callers. Saying "rank 1
    # is down" when the peer merely rejects this token is the exact
    # misdiagnosis this feature exists to kill.
    #
    # 401 and 403 are DIFFERENT faults and must not share a sentence: on
    # `/health` a 401 comes only from `bearer_ok` (the token), while a 403 comes
    # only from `_origin_ok`/`_host_ok` — `command` sends no Origin, so it is the
    # Host allowlist. Telling an operator to sync a token cannot fix a Host
    # rejection, and `sync token` would then fail confusingly on top of it.
    host = config.peer_agent_host(peer)
    answer = agentclient.command("health", host=host)
    if answer.status == 401:
        # `return 0` is LOAD-BEARING, not a missed `return 1`: the LOCAL agent is
        # healthy, and a fresh pair has not run the token sync yet. Failing
        # doctor here would make every fresh pair look broken; `sync token` is
        # the fix it names. Every other peer fault below does fail.
        print(
            "agent: loaded and answering; the peer agent answered "
            "401 — its token differs; fix: mlxshard sync --action token"
        )
        return 0
    if answer.status == 403:
        print(
            f"agent: loaded and answering; the peer agent REFUSED this host "
            f"({answer.error()}) — a Host/Origin check, not a token problem; "
            f"the peer's agent needs {host!r} on its allowlist"
        )
        return 1
    if answer.unreachable:
        # `answer.error()` stays in the sentence: this branch is reached both by
        # a peer that is genuinely asleep and by a target `agentclient` refuses
        # to dial at all (an ssh alias with no MLX_AGENT_URL, a Host-allowlist
        # misconfiguration). Calling the second "peer asleep" sends the operator
        # to the wrong machine.
        print(
            f"agent: loaded and answering; the peer agent is unreachable "
            f"({answer.error()}) — fix: mlxshard agent install --peer"
        )
        return 1
    if not answer.ok:
        # One gate, not a status ladder: a 500, a malformed 200 (payload=None),
        # and any future non-OK code are all "not healthy", never "answering".
        print(
            f"agent: loaded and answering; the peer agent is NOT healthy "
            f"({answer.error()}) — fix: mlxshard agent install --peer"
        )
        return 1
    print(f"agent: loaded and answering — peer {peer}")
    return 0
