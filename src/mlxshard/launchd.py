"""Boot-time autostart for the supervisor and the node agent.

A LaunchAgent rather than a shell profile hack: it survives logout, restarts on
crash, and can be inspected with `launchctl`. Each plist is generated from the
same config the CLI uses, so the Python path and repo root cannot drift from what
`mlx` runs by hand.

Two `KeepAlive` policies, ONE renderer, deliberately:

* **Supervisor — `KeepAlive: false`.** It is a stable listener, but a crash loop
  behind `KeepAlive` would restart a 12 GiB model load every ten seconds and
  leave the machine unusable; better to start at login and be restarted by the
  user, with `mlx doctor` reporting it. `RunAtLoad` is what is actually wanted.
* **Agent — `KeepAlive: {SuccessfulExit: false}`.** The agent holds no model and
  starts in milliseconds, so being down is pure loss. Per `launchd.plist(5)` this
  restarts the job on a NON-ZERO exit and leaves a zero exit stopped, which is
  what makes `POST /shutdown` (which exits 0) an escape hatch rather than a
  ten-second relaunch. `ThrottleInterval` is stated explicitly at launchd's
  default of 10 so the crash-loop rate is visible in the plist.

`KeepAlive` and the program are the only things that differ; the one renderer is
what keeps them from being two half-remembered copies of a plist.
"""

from __future__ import annotations

import os
import plistlib
import secrets
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import store

#: Reverse-DNS label. `local.` is not a registrable domain, so no third party's
#: namespace is claimed and nothing ties the agent to one person's domain.
LABEL = "local.mlxshard.supervisor"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG = Path.home() / "Library" / "Logs" / "mlx-supervisor.log"

#: The label an earlier release used for the agent service. `agent install`
#: sweeps it (bootout + unlink) so a renamed service cannot leave two agents
#: fighting over the port. Never the supervisor's CURRENT label: that is a
#: different service the user may be running deliberately.
LEGACY_AGENT_LABEL = "net.dingous.mlx-supervisor"

#: Every plist this module writes is 0600. launchd reads it as the user, so the
#: tighter mode costs nothing, and one constant beats a mode per call site.
PLIST_MODE = 0o600

#: Bearer token: 32 bytes of OS entropy, url-safe so it survives a header.
TOKEN_BYTES = 32
TOKEN_MODE = 0o600

#: Seconds of inactivity before the model is unloaded. Five minutes matches the
#: "used a few minutes ago" behaviour asked for; a cold load is 4-18s, so coming
#: back costs one wait.
DEFAULT_IDLE_SECONDS = 300


class TokenRefused(RuntimeError):
    """An existing token is too permissive to keep and too precious to replace."""


@dataclass(frozen=True)
class Service:
    """One LaunchAgent: what it runs, under which policy, and where it lives."""

    label: str
    plist: Path
    log: Path
    #: `False` or a `KeepAlive` dict; the policy, not a boolean flag, because
    #: the two services need different restart conditions (see module docstring).
    keep_alive: object
    program: list[str]
    working_dir: Path
    env: dict[str, str]
    #: `None` omits the key (the supervisor's plist predates it and stays
    #: byte-identical); the agent states launchd's default of 10 explicitly.
    throttle_interval: int | None = None


def render(service: Service) -> bytes:
    """The plist payload. Pure, so a test can assert it without touching disk."""
    payload: dict[str, object] = {
        "Label": service.label,
        "ProgramArguments": list(service.program),
        "WorkingDirectory": str(service.working_dir),
        # The child imports mlxshard from the repo, so cwd alone is not enough:
        # launchd does not always honour WorkingDirectory for imports.
        "EnvironmentVariables": dict(service.env),
        "RunAtLoad": True,
        "KeepAlive": service.keep_alive,
        "StandardOutPath": str(service.log),
        "StandardErrorPath": str(service.log),
    }
    if service.throttle_interval is not None:
        payload["ThrottleInterval"] = service.throttle_interval
    return plistlib.dumps(payload)


def supervisor(repo: Path, python: Path,
               idle_seconds: int = DEFAULT_IDLE_SECONDS) -> Service:
    """The supervisor's service: start at login, do not crash-loop a model load."""
    return Service(
        label=LABEL,
        plist=PLIST,
        log=LOG,
        keep_alive=False,
        program=[str(python), "-m", "mlxshard.supervisor",
                 "--idle", str(idle_seconds)],
        working_dir=repo,
        env={"PYTHONPATH": str(repo)},
    )


def agent(repo: Path, python: Path) -> Service:
    """The node agent's service: restart on a crash, stay stopped on `/shutdown`.

    `EnvironmentVariables` carries ONLY `PYTHONPATH`. In particular it does NOT
    carry `MLX_PEER`: env wins over `config.json` in `peer_config()`, so an
    embedded peer would silently outrank the file and make "move the cable, edit
    config.json" require a reinstall. The file is the daemon's peer source.
    """
    from . import config

    label = config.AGENT_LABEL
    return Service(
        label=label,
        plist=_launch_agents() / f"{label}.plist",
        log=Path.home() / "Library" / "Logs" / "mlx-agent.log",
        keep_alive={"SuccessfulExit": False},
        program=[str(python), "-m", "mlxshard.agent"],
        working_dir=repo,
        env={"PYTHONPATH": str(repo)},
        throttle_interval=10,
    )


def install(service: Service) -> Path:
    """Write the plist and load it. Reinstalling replaces the previous version."""
    service.log.parent.mkdir(parents=True, exist_ok=True)
    service.plist.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes_atomic(service.plist, render(service), PLIST_MODE)
    # bootout first: a loaded agent keeps running the old program otherwise.
    _bootout(service.label)
    _launchctl("bootstrap", f"gui/{_uid()}", str(service.plist))
    return service.plist


def uninstall(service: Service) -> None:
    """Unload and delete the plist. Idempotent."""
    _bootout(service.label)
    service.plist.unlink(missing_ok=True)


def status(service: Service) -> tuple[bool, str]:
    """(loaded, description) for the service as launchd sees it."""
    result = _launchctl("print", f"gui/{_uid()}/{service.label}",
                        capture_text=True)
    if result.returncode != 0:
        return False, "not loaded"
    for line in result.stdout.splitlines():
        if line.strip().startswith("state ="):
            return True, line.split("=", 1)[1].strip()
    return True, "loaded"


def install_agent(repo: Path, python: Path) -> Path:
    """`agent install`: sweep the old label, settle the token, record the peer, load.

    The token is minted HERE, never at agent start: two agents booting together
    must not mint two tokens and de-authenticate each other. `set_peer` writes
    the current setting so a moved peer survives a reboot without a reinstall;
    an empty peer is the file's default, so no file is created for it.
    """
    from . import config

    sweep_stale(LEGACY_AGENT_LABEL)
    ensure_token()
    config.set_peer(config.peer_config())
    return install(agent(repo, python))


def ensure_token(path: Path | None = None) -> Path:
    """The bearer token file, created on first install and KEPT afterwards.

    `path` defaults to `config.AGENT_TOKEN_FILE` resolved at CALL time, never
    bound as a default argument (a frozen default survives a config change and
    breaks `/reload`'s re-read).

    Reinstalling must not rotate the token: `sync` mirrors it to the peer, and a
    new one would lock the peer out. So a usable file is left byte-for-byte
    alone. A MISSING or EMPTY file is minted from 32 bytes of OS entropy. A file
    that is group/other-readable is REFUSED rather than silently repaired: it
    may have been copied somewhere already, and the operator must decide whether
    to rotate it or accept it.

    The read-check-write runs under `store._locked`; the write itself is
    `store.write_bytes_atomic`, which re-enters that same lock as a no-op in
    this thread (see `_locked`). It is one critical section because generate-
    then-write outside it lets two concurrent installs mint two tokens.
    """
    from . import config

    target = path if path is not None else config.AGENT_TOKEN_FILE
    with store._locked(target):
        try:
            mode = target.stat().st_mode
            existing = target.read_bytes()
        except FileNotFoundError:
            mode, existing = None, b""
        if mode is not None and existing.strip():
            if mode & 0o077:
                raise TokenRefused(
                    f"refusing to overwrite {target}: mode 0o{mode & 0o777:o} is "
                    f"group- or other-readable; run `chmod 600 {target}` to keep it, "
                    f"or delete it to mint a new one")
            return target
        # Missing, or present but empty: no secret exists yet, so minting at
        # 0600 both creates the token and tightens a permissive placeholder.
        store.write_bytes_atomic(
            target, secrets.token_urlsafe(TOKEN_BYTES).encode("utf-8"), TOKEN_MODE)
    return target


def sweep_stale(label: str) -> bool:
    """Boot out and delete a legacy plist. True when it existed; idempotent.

    Refuses the supervisor's current label and the agent's own label: those are
    services the user may be running deliberately, and a sweep must never take
    one down as a side effect.
    """
    from . import config

    if label in (LABEL, config.AGENT_LABEL):
        return False
    plist = _launch_agents() / f"{label}.plist"
    existed = plist.exists()
    _bootout(label)
    plist.unlink(missing_ok=True)
    return existed


def _bootout(label: str) -> None:
    """Unload `label`, ignoring "not loaded" and a missing gui domain."""
    _launchctl("bootout", f"gui/{_uid()}/{label}")


def _launchctl(*args: str, capture_text: bool = False) -> subprocess.CompletedProcess:
    """One launchctl call, never fatal: every caller decides what a failure means."""
    return subprocess.run(["launchctl", *args], capture_output=capture_text,
                          text=capture_text, check=False)


def _launch_agents() -> Path:
    """`~/Library/LaunchAgents`, resolved at CALL time so a test can redirect it."""
    return Path.home() / "Library" / "LaunchAgents"


def _uid() -> int:
    return os.getuid()
