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

import hmac
import os
import plistlib
import secrets
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import config, store

#: Reverse-DNS label in the project's own domain (`shardly.dev`). A registrable
#: domain the project controls, so no third party's namespace is claimed.
#:
#: `local.shardly.supervisor` was the previous spelling. `local.` is not a  # allow-private-domain
#: registrable TLD, so it could never collide, but it also did not match the
#: agent's naming and read as an accident rather than a convention.
SUPERVISOR_LABEL = "dev.shardly.supervisor"
#: Where the supervisor writes its own stdout. Aliases `config.SUPERVISOR_LOG` so
#: the launchd service and a manual `shardly supervisor` run land in ONE file —
#: they previously wrote to `~/Library/Logs/` and `~/mlx-cluster/logs/`
#: respectively, so the log an operator went looking for depended on how the
#: process was started.
LOG = config.SUPERVISOR_LOG

#: Program arguments that identify a service this tool owns, regardless of the
#: label it was installed under. A rename changes the label but never the entry
#: point, so this is the stable identity: any plist whose `ProgramArguments`
#: launches one of these is ours to remove, and nothing else is.
#:
#: The alternative — naming each retired label — hardcodes a string per rename
#: and leaves the source carrying vocabulary that no longer belongs anywhere.
OURS_ARGV = (
    ("-m", "shardly.supervisor"),
    ("-m", "shardly.agent"),
    ("shardly", "supervisor"),
    ("shardly", "agent"),
)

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


#: How long one `launchctl` round trip may take before launchd is called wedged.
#:
#: `print`/`bootstrap`/`bootout` are synchronous RPCs into a local daemon; a
#: healthy one answers in tens of milliseconds, so this is a hang detector with
#: ~3 orders of magnitude of headroom rather than a work budget. 30 s is the
#: bound the rest of the control plane already gives a possibly-wedged remote
#: (`pair`'s `pkill`/`pgrep` probes), so a stuck daemon is bounded the same way
#: everywhere and `doctor` reports it instead of hanging.
LAUNCHCTL_TIMEOUT = 30.0


class TokenRefused(RuntimeError):
    """An existing token is too permissive to keep and too precious to replace."""


#: The remedy for a token no client can present, worded once. A bad token is not
#: repairable in place — the user does not know what a good one is — so the
#: instruction is the one that mints a fresh secret.
INVALID_TOKEN_FIX = "delete it and run `shardly agent install`"


def token_state(path: Path) -> tuple[str, str]:
    """`(code, reason)`: the ONE token-validity policy, in one place.

    `code` is `"ok"` or one of `"missing"`, `"unreadable"`, `"empty"`,
    `"invalid"`, `"permissive"`; `reason` is the human sentence (empty when ok).
    Every caller — `_Token.load`, `ensure_token`, `agent token` — answers from
    here, so a diagnostic verb cannot certify a token the daemon refuses (an
    empty 0600 file was exactly that divergence). `ensure_token` needs the CODE,
    not a substring of the message, to decide between "mint" and "refuse".

    `"invalid"` is the content check, and it runs BEFORE the mode check because
    a token no client can send is the more actionable fault: the fix is the same
    on a 0600 file, and rotation would otherwise stop on a mode complaint for a
    file it is about to replace anyway.
    """
    try:
        token = path.read_bytes().strip()
    except FileNotFoundError:
        return "missing", f"{path} does not exist"
    except OSError as exc:
        return "unreadable", f"cannot read {path}: {exc}"
    if not token:
        return "empty", f"{path} is empty"
    # `http.client` puts header values through a LATIN-1 codec and rejects CR/LF
    # before that, so a token must be valid UTF-8, carry no newline, and hold
    # nothing above U+00FF. Each clause below was measured against the real
    # `putheader`: NUL, tab, DEL, U+00E9 and U+00FF pass; CR/LF raise ValueError;
    # U+0100, the euro sign and emoji raise UnicodeEncodeError. A euro-sign token
    # used to certify "ok" and then break every client.
    try:
        text = token.decode("utf-8")
        text.encode("latin-1")
    except UnicodeDecodeError:
        return "invalid", f"{path} is not valid UTF-8; {INVALID_TOKEN_FIX}"
    except UnicodeEncodeError:
        return "invalid", (
            f"{path} holds a character above U+00FF, which no HTTP header can "
            f"carry; {INVALID_TOKEN_FIX}"
        )
    if "\r" in text or "\n" in text:
        return "invalid", f"{path} contains a newline; {INVALID_TOKEN_FIX}"
    if path.stat().st_mode & 0o077:
        return "permissive", (
            f"{path} is group- or other-readable (mode 0o077 set); fix: chmod 600 {path}"
        )
    return "ok", ""


def token_problem(path: Path) -> tuple[bool, str]:
    """`(usable, reason)`, the boolean face of `token_state` for reporters."""
    code, reason = token_state(path)
    return code == "ok", reason


#: The refusal sentence both token-authenticated servers send, so a caller sees
#: one wording and this module owns it.
TOKEN_REFUSAL = "missing or wrong token; see the agent's token file"

#: `(status, reason)` from `bearer_ok`: an unusable token file makes the endpoint
#: UNAVAILABLE rather than open, so it is distinct from a caller with no token.
OK = 200
UNAUTHORISED = 401
UNAVAILABLE = 503


def bearer_ok(
    headers: Mapping[str, str], path: Path | None = None, expected: bytes | None = None
) -> tuple[int, str]:
    """`(status, reason)`: the ONE bearer-header check, beside `token_state`.

    `status` is `OK` (200), `UNAUTHORISED` (401) or `UNAVAILABLE` (503); `reason`
    is the sentence to send, empty on `OK`. The token path is resolved at CALL
    time (`config.AGENT_TOKEN_FILE`) unless given or supplied as `expected`, so a
    rotation takes effect without a restart — the same rule `_Token.load`
    follows.

    `expected` lets a caller that already holds token bytes it validated at
    startup (the agent's `_Token`) compare against them without re-reading the
    file: a live agent keeps serving under the token it loaded even if the file
    is later damaged, and `/reload` is what reports that. Without `expected`, the
    file's validity is asked of `token_state` every call, so `/control` cannot
    authenticate against a token the daemon would refuse.

    `token_state` owns validity and this function owns the comparison, so the
    parse, the empty-header refusal and `compare_digest` live once. An EMPTY
    presented header is refused before the comparison because
    `compare_digest(b"", b"")` is True; `token_state` already refuses an empty
    FILE for the same reason.
    """
    if expected is None:
        if path is None:
            from . import config

            path = config.AGENT_TOKEN_FILE
        code, reason = token_state(path)
        if code != "ok":
            return UNAVAILABLE, f"token is unusable: {reason}"
        try:
            expected = path.read_bytes().strip()
        except OSError as exc:
            return UNAVAILABLE, f"token is unusable: cannot read {path}: {exc}"
    # HTTP header names are case-insensitive, and this function's two callers
    # hand it different maps: the agent passes `email.message.Message`, whose
    # `.get` folds case, while the supervisor's `_read_request` builds a PLAIN
    # dict with the client's original casing. `headers.get("Authorization")` on
    # that dict missed a spec-correct lowercase `authorization:` and answered
    # 401 — the agent accepted the same request. Fold the lookup once, here.
    header = ""
    for name, value in headers.items():
        if name.lower() == "authorization":
            header = value
            break
    scheme, _, presented = header.partition(" ")
    if scheme != "Bearer" or not presented:
        return UNAUTHORISED, TOKEN_REFUSAL
    if not hmac.compare_digest(presented.encode("utf-8"), expected):
        return UNAUTHORISED, TOKEN_REFUSAL
    return OK, ""


@dataclass(frozen=True)
class Installed:
    """Where a plist was written, and why launchd did not load it.

    `install` used to return only the path and ignore `bootstrap`'s exit code,
    so "installed" could print with nothing running. One fact is stored — the
    failure (None when the load succeeded) — so the contradictory
    `Installed(plist, False, "")` cannot be constructed and printed as a
    dangling "refused to load it: ".
    """

    plist: Path
    error: str | None = None

    @property
    def loaded(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class Service:
    """One LaunchAgent: what it runs, under which policy, and where it lives."""

    label: str
    plist: Path
    log: Path
    #: `False` or a `KeepAlive` dict; the policy, not a boolean flag, because
    #: the two services need different restart conditions (see module docstring).
    keep_alive: bool | dict[str, bool]
    program: list[str]
    working_dir: Path
    env: dict[str, str]
    #: `None` omits the key (the supervisor's plist predates it and stays
    #: byte-identical); the agent states launchd's default of 10 explicitly.
    throttle_interval: int | None = None
    #: Seconds launchd waits after SIGTERM before SIGKILL. `None` omits the key.
    #: Stated for the supervisor because its teardown can legitimately exceed
    #: launchd's 20 s default, and a SIGKILL mid-cleanup orphans the model.
    exit_timeout: int | None = None

    def __hash__(self) -> int:
        """Hash by label: `env` is a dict, which `frozen=True` alone cannot hash.

        A dataclass with a dict field raises TypeError from the generated
        `__hash__`, so `{service: ...}` or a set would blow up at the call site
        rather than here. The label identifies a LaunchAgent, so it is the key.
        """
        return hash(self.label)


def render(service: Service) -> bytes:
    """The plist payload. Pure, so a test can assert it without touching disk."""
    payload: dict[str, object] = {
        "Label": service.label,
        "ProgramArguments": list(service.program),
        "WorkingDirectory": str(service.working_dir),
        # The child imports shardly from the repo, so cwd alone is not enough:
        # launchd does not always honour WorkingDirectory for imports.
        "EnvironmentVariables": dict(service.env),
        "RunAtLoad": True,
        "KeepAlive": service.keep_alive,
        "StandardOutPath": str(service.log),
        "StandardErrorPath": str(service.log),
    }
    if service.throttle_interval is not None:
        payload["ThrottleInterval"] = service.throttle_interval
    if service.exit_timeout is not None:
        payload["ExitTimeOut"] = service.exit_timeout
    return plistlib.dumps(payload)


def supervisor(repo: Path, python: Path, idle_seconds: int = DEFAULT_IDLE_SECONDS) -> Service:
    """The supervisor's service: start at login, do not crash-loop a model load."""
    from .supervisor import EXIT_TIMEOUT

    return Service(
        label=SUPERVISOR_LABEL,
        plist=_launch_agents() / f"{SUPERVISOR_LABEL}.plist",
        log=LOG,
        keep_alive=False,
        program=[str(python), "-m", "shardly.supervisor", "--idle", str(idle_seconds)],
        working_dir=repo,
        env={"PYTHONPATH": str(repo)},
        exit_timeout=EXIT_TIMEOUT,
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
        program=[str(python), "-m", "shardly.agent"],
        working_dir=repo,
        env={"PYTHONPATH": str(repo)},
        throttle_interval=10,
    )


def install(service: Service) -> Installed:
    """Write the plist and load it. Reinstalling replaces the previous version.

    The bootstrap exit code is REPORTED, not swallowed: a written plist with a
    failed load is exactly the "installed but nothing runs" state `doctor` used
    to have to guess at. `bootout` stays best-effort (a job that was never
    loaded is the normal first-install case).
    """
    # A renamed service must not outlive the rename: the old supervisor would
    # keep :8420 bound while this one fails to start. Every stale plist this tool
    # owns is removed before the new one is written. Idempotent, so a fresh
    # machine pays one `launchctl bootout` that reports "not loaded".
    for stale in stale_plists():
        sweep_stale(stale)
    service.log.parent.mkdir(parents=True, exist_ok=True)
    service.plist.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes_atomic(service.plist, render(service), PLIST_MODE)
    # bootout first: a loaded agent keeps running the old program otherwise.
    _bootout(service.label)
    result = _launchctl("bootstrap", f"gui/{_uid()}", str(service.plist))
    if result.returncode == 0:
        return Installed(service.plist)
    error = (getattr(result, "stderr", "") or "").strip()
    return Installed(service.plist, error or f"launchctl bootstrap exited {result.returncode}")


def uninstall(service: Service) -> None:
    """Unload and delete the plist. Idempotent."""
    _bootout(service.label)
    service.plist.unlink(missing_ok=True)


def status(service: Service) -> tuple[bool, str]:
    """(loaded, description) for the service as launchd sees it."""
    result = _launchctl("print", f"gui/{_uid()}/{service.label}")
    if result.returncode != 0:
        # A missing `launchctl` (non-macOS) is reported in its own words rather
        # than as the normal "not loaded", so doctor does not blame the install.
        detail = getattr(result, "stderr", "") or ""
        return False, detail.strip() or "not loaded"
    for line in result.stdout.splitlines():
        if line.strip().startswith("state ="):
            return True, line.split("=", 1)[1].strip()
    return True, "loaded"


def install_agent(repo: Path, python: Path) -> Installed:
    """The installer behind `agent install`: token, peer, then load.

    The legacy-label sweep happens inside `install()`, so this path and
    `autostart --action install` share one migration and cannot drift.

    The token is minted HERE, never at agent start: two agents booting together
    must not mint two tokens and de-authenticate each other. The peer is recorded
    so it survives a reboot without a reinstall — but only when there IS one, or
    one is already recorded: `set_peer("")` would otherwise create a config.json
    holding "{}" on every peer-less install, and rewrite its mtime every time.
    """
    from . import config

    ensure_token()
    peer = config.peer_config()
    if peer or config.CLUSTER_CONFIG.exists():
        config.set_peer(peer)
    return install(agent(repo, python))


def ensure_token(path: Path | None = None) -> Path:
    """The bearer token file, created on first install and KEPT afterwards.

    `path` defaults to `config.AGENT_TOKEN_FILE` resolved at CALL time, never
    bound as a default argument (a frozen default survives a config change and
    breaks `/reload`'s re-read).

    Reinstalling must not rotate the token: a reinstall that minted a new one
    would invalidate whatever this Mac's token is already configured against,
    including a copy the peer holds from `sync token` (`shardly sync --action
    token` is what mirrors it; install does not). So a usable file is left
    byte-for-byte alone. A MISSING or EMPTY file is minted
    from 32 bytes of OS entropy. A file that is group/other-readable is REFUSED
    rather than silently repaired: it may have been copied somewhere already,
    and the operator must decide whether to rotate it or accept it.

    The read-check-write runs under `store._locked`; the write itself is
    `store.write_bytes_atomic`, which re-enters that same lock as a no-op in
    this thread (see `_locked`). It is one critical section because generate-
    then-write outside it lets two concurrent installs mint two tokens.
    """
    from . import config

    target = path if path is not None else config.AGENT_TOKEN_FILE
    with store._locked(target):
        code, _reason = token_state(target)
        if code == "ok":
            return target
        if code == "permissive":
            raise TokenRefused(
                f"refusing to overwrite {target}: mode is group- or "
                f"other-readable; run `chmod 600 {target}` to keep it, "
                f"or delete it to mint a new one"
            )
        if code in ("missing", "empty"):
            # No secret exists yet, so minting at 0600 both creates the token
            # and tightens a permissive placeholder.
            store.write_bytes_atomic(
                target, secrets.token_urlsafe(TOKEN_BYTES).encode("utf-8"), TOKEN_MODE
            )
            return target
        raise TokenRefused(f"refusing to replace {target}: {_reason}")


def is_ours(plist: Path) -> bool:
    """True when `plist` launches this tool, whoever installed it.

    Content, not name: a service renamed in a later release is still ours, and a
    service that merely shares our namespace is not. An unreadable or malformed
    plist is not ours — a diagnostic must not delete something it cannot read.
    """
    try:
        payload = plistlib.loads(plist.read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError):
        return False
    argv = payload.get("ProgramArguments")
    if not isinstance(argv, list):
        return False
    tokens = [str(a) for a in argv]
    return any(
        any(
            tokens[i : i + len(marker)] == list(marker)
            for i in range(len(tokens) - len(marker) + 1)
        )
        for marker in OURS_ARGV
    )


def sweep_stale(plist: Path) -> bool:
    """Boot out and delete a stale plist belonging to this tool. True when removed.

    Refuses anything `is_ours` does not recognise, and refuses the label this
    process is currently installing: a running supervisor must not boot itself
    out between writing its plist and loading it.
    """
    if not plist.exists() or not is_ours(plist):
        return False
    label = plist.stem
    if label in (SUPERVISOR_LABEL, config.AGENT_LABEL):
        return False
    _bootout(label)
    plist.unlink(missing_ok=True)
    return True


def stale_plists() -> list[Path]:
    """Every plist in the LaunchAgents directory that belongs to this tool and is
    not a current label. The one source of "what should be removed"."""
    directory = _launch_agents()
    current = {f"{SUPERVISOR_LABEL}.plist", f"{config.AGENT_LABEL}.plist"}
    try:
        entries = sorted(directory.glob("*.plist"))
    except OSError:
        return []
    return [p for p in entries if p.name not in current and is_ours(p)]


def _bootout(label: str) -> None:
    """Unload `label`, ignoring "not loaded" and a missing gui domain."""
    _launchctl("bootout", f"gui/{_uid()}/{label}")


def _launchctl(*args: str, capture_text: bool = True) -> subprocess.CompletedProcess:
    """One launchctl call; a missing or wedged launchctl is a returncode, not a traceback.

    Output is captured by DEFAULT, because `bootstrap` prints a job summary that
    used to be swallowed and would otherwise be dumped into `shardly autostart
    install`'s stdout. `status` reads its output; nothing needs a live stream.

    `launchctl` does not exist off macOS, and `subprocess.run` raises
    `FileNotFoundError` for it. Synthesising a non-zero result keeps `doctor`
    and `agent status` from tracebacking on a Linux box — the caller's
    "not loaded / refused" path then says so in its own words.

    Every verb used here (`print`, `bootstrap`, `bootout`) is a round trip to
    launchd that answers in milliseconds, so `LAUNCHCTL_TIMEOUT` is a hang
    detector rather than a work budget: past it the daemon itself is wedged and
    no amount of waiting helps. A `TimeoutExpired` becomes the same shape of
    non-zero result, so no caller learns a second failure mode. (A `kickstart`
    would be the exception — it waits for the job to start — and should pass its
    own bound rather than inherit this one.)
    """
    argv = ["launchctl", *args]
    try:
        return subprocess.run(
            argv,
            capture_output=capture_text,
            text=capture_text,
            check=False,
            timeout=LAUNCHCTL_TIMEOUT,
        )
    except FileNotFoundError:
        return subprocess.CompletedProcess(argv, 127, "", "launchctl: command not found")
    except subprocess.TimeoutExpired:
        # 124 is what `timeout(1)` reports, so a shell caller reads the same thing.
        verb = args[0] if args else "launchctl"
        return subprocess.CompletedProcess(
            argv,
            124,
            "",
            f"launchctl {verb}: timed out after {LAUNCHCTL_TIMEOUT:g}s",
        )


def _launch_agents() -> Path:
    """`~/Library/LaunchAgents`, resolved at CALL time so a test can redirect it."""
    return Path.home() / "Library" / "LaunchAgents"


def _uid() -> int:
    return os.getuid()
