"""Boot-time autostart for the supervisor.

A LaunchAgent rather than a shell profile hack: it survives logout, restarts on
crash, and can be inspected with `launchctl`. The plist is generated from the same
config the CLI uses, so the Python path and repo root cannot drift from what
`mlx` runs by hand.

`KeepAlive` is intentionally false. The supervisor is a stable listener, but a
crash loop behind `KeepAlive` would restart a 12 GiB model load every ten seconds
and leave the machine unusable; better to start at login and be restarted by the
user, with `mlx doctor` reporting it. `RunAtLoad` is what is actually wanted here.
"""

from __future__ import annotations

import plistlib
import subprocess
from pathlib import Path

#: Reverse-DNS label. `local.` is not a registrable domain, so no third party's
#: namespace is claimed and nothing ties the agent to one person's domain.
LABEL = "local.mlxshard.supervisor"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG = Path.home() / "Library" / "Logs" / "mlx-supervisor.log"

#: Seconds of inactivity before the model is unloaded. Five minutes matches the
#: "used a few minutes ago" behaviour asked for; a cold load is 4-18s, so coming
#: back costs one wait.
DEFAULT_IDLE_SECONDS = 300


def render(repo: Path, python: Path, idle_seconds: int = DEFAULT_IDLE_SECONDS) -> bytes:
    """The plist payload. Pure, so a test can assert it without touching the disk."""
    payload = {
        "Label": LABEL,
        "ProgramArguments": [
            str(python), "-m", "mlxshard.supervisor",
            "--idle", str(idle_seconds),
        ],
        "WorkingDirectory": str(repo),
        # The supervisor imports mlxshard from the repo, so cwd alone is not
        # enough: launchd does not always honour WorkingDirectory for imports.
        "EnvironmentVariables": {"PYTHONPATH": str(repo)},
        "RunAtLoad": True,
        "KeepAlive": False,
        "StandardOutPath": str(LOG),
        "StandardErrorPath": str(LOG),
    }
    return plistlib.dumps(payload)


def install(repo: Path, python: Path, idle_seconds: int = DEFAULT_IDLE_SECONDS) -> Path:
    """Write the plist and load it. Reinstalling replaces the previous version."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(render(repo, python, idle_seconds))
    # bootout first: a loaded agent keeps running the old program otherwise.
    subprocess.run(["launchctl", "bootout", f"gui/{_uid()}/{LABEL}"],
                   capture_output=True, check=False)
    subprocess.run(["launchctl", "bootstrap", f"gui/{_uid()}", str(PLIST)],
                   capture_output=True, check=False)
    return PLIST


def uninstall() -> None:
    """Unload and delete the plist. Idempotent."""
    subprocess.run(["launchctl", "bootout", f"gui/{_uid()}/{LABEL}"],
                   capture_output=True, check=False)
    PLIST.unlink(missing_ok=True)


def status() -> tuple[bool, str]:
    """(loaded, description) for the agent as launchd sees it."""
    result = subprocess.run(["launchctl", "print", f"gui/{_uid()}/{LABEL}"],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return False, "not loaded"
    for line in result.stdout.splitlines():
        if line.strip().startswith("state ="):
            return True, line.split("=", 1)[1].strip()
    return True, "loaded"


def _uid() -> int:
    import os

    return os.getuid()
