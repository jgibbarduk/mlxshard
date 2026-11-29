"""Keeping the peer's model directory in step with this Mac's.

`mlx pull` fetches to both machines, but nothing repaired a peer that missed a
pull: a failed ssh mid-pull, a model downloaded by hand, or one symlinked into
an external store and therefore invisible to the repo allowlist. The pair then
refuses to shard a model the peer does not have, and no command fixed it.

Two mechanisms, because neither covers everything:

* **pull** re-fetches by repo id on the peer. Only works for entries whose repo
  the registry recorded; a symlinked or hand-copied model has none.
* **mirror** rsyncs the bytes over Thunderbolt. Covers every layout including
  symlinks (dereferenced), at the cost of moving the weights.

Direction is one-way, so deleting here does not delete there. `prune` closes that:
`rm` records a tombstone, and `prune` deletes the peer's copies of exactly those
names. It is deliberately not "everything the peer has that this Mac lacks" -- a
peer directory may have been pulled there directly or copied by hand, and a
one-way mirror must never be able to destroy the only copy of a model.

Packed LookAtMyQuant checkpoints are never mirrored: they have no shard path, so
a copy on the peer would be bytes that can never participate in a ring.
"""

from __future__ import annotations

import base64
import shlex
import sys
from pathlib import Path

from .config import CLUSTER_DEFAULT, model_dir
from .registry import load_registry
from .shell import PROBE_BUDGETS, Shell, int_field, log, run_shell_local, transport_answer
from .store import read_json, update_json


#: Names that are not servable models and must never be synced.
def _skippable(name: str) -> bool:
    """Drafters and packed checkpoints: nothing the peer can join a ring with."""
    from . import packed

    return name.endswith("-drafter") or packed.is_packed(model_dir(name))


def _models_command() -> str:
    """The one listing of a models directory: name and KiB per model dir.

    The peer's agent answers with `local_models()`, so one command text serves
    both machines by construction: this process runs it here, and the same
    function runs it there. Two strings could describe one directory two ways.
    """
    return (
        f"for d in {shlex.quote(str(model_dir('')))}/*/; do "
        f'[ -d "$d" ] && printf "%s %s\\n" "$(basename "$d")" "$(du -sk "$d" | cut -f1)"; '
        f"done 2>/dev/null"
    )


def _parse_models(out: str) -> dict[str, int]:
    """`name KiB` lines to name -> bytes."""
    found: dict[str, int] = {}
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            found[parts[0]] = int(parts[1]) * 1024
    return found


def _free_command() -> str:
    """The one free-space probe, in KiB. The peer's agent runs the same one."""
    return f"df -k {shlex.quote(str(model_dir('')))} | tail -1 | awk '{{print $4}}'"


def _parse_free(out: str) -> int:
    """KiB from the free-space probe, converted to bytes; 0 when unparseable."""
    try:
        return int((out or "").strip()) * 1024
    except ValueError:
        return 0


def synced_model_names() -> list[str]:
    """Model directories this Mac has, minus what the peer could not use.

    Named for what it does rather than `local_models`: that name now belongs to
    the probe that reports this machine's models the way `peer_models` reports
    the peer's, and two different questions under one name is how callers end up
    comparing a list to a dict.
    """
    from .registry import _is_drafter

    root = model_dir("")
    try:
        entries = sorted(p.name for p in root.iterdir() if p.is_dir())
    except OSError:
        return []
    return [n for n in entries if not _skippable(n) and not _is_drafter(root / n)]


def local_models(shell: Shell | None = None) -> dict[str, int]:
    """Model directory name -> bytes on THIS machine.

    The same listing `peer_models` asks the peer for, run here. Before this,
    every probe in the package was remote-only, so a process on the peer could
    not report its own models without ssh-ing back.
    """
    result = run_shell_local(shell or Shell(), _models_command(), timeout=PROBE_BUDGETS["models"])
    return _parse_models(result.stdout or "")


def peer_models(shell: Shell) -> dict[str, int]:
    """Model directory name -> bytes on the peer, or empty when unreachable.

    Bytes, not just names: an rsync killed partway, or a pull that died, leaves a
    directory that exists and is short. A name-only check called a 15 GiB
    fragment of a 18 GiB model "present" and then reported nothing to sync.

    The read path is the agent and nothing else. None means the question could
    not be asked, and that is reported as {}, the contract every caller already
    handles; there is no ssh branch to fall back to.
    """
    answer = transport_answer(shell, "models")
    if answer is None:
        return {}
    return {
        str(name): int(size)
        for name, size in answer.items()
        if isinstance(size, int) and not isinstance(size, bool)
    }


def local_bytes(name: str) -> int:
    """On-disk bytes of one model here, following a symlinked model dir."""
    root = model_dir(name)
    try:
        real = root.resolve() if root.is_symlink() else root
    except OSError:
        return 0
    total = 0
    try:
        for f in real.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except OSError:
        return 0
    return total


#: A peer copy this much smaller than the local one is incomplete, not merely
#: different: filesystem block sizes differ between APFS volumes by a few KiB.
INCOMPLETE_SLACK_BYTES = 64 * 1024 * 1024


def missing_on_peer(shell: Shell) -> list[str]:
    """Local models the peer lacks, or has only partially. Empty if unreachable."""
    present = peer_models(shell)
    if not present:
        # An empty listing is indistinguishable from a broken link here, and
        # syncing everything because the peer went silent would move terabytes.
        return []
    short: list[str] = []
    for name in synced_model_names():
        have = present.get(name)
        if have is None:
            short.append(name)
            continue
        want = local_bytes(name)
        if want and have < want - INCOMPLETE_SLACK_BYTES:
            log(
                f"{name}: peer copy is {have / 2**30:.1f} GiB of "
                f"{want / 2**30:.1f} GiB — incomplete"
            )
            short.append(name)
    return short


def local_free_bytes(shell: Shell | None = None) -> int:
    """Free bytes on THIS machine's models volume, or 0 when unmeasurable.

    The local half of `peer_free_bytes`, sharing its command and parser so the
    two halves cannot disagree about what "free" means.
    """
    result = run_shell_local(shell or Shell(), _free_command(), timeout=PROBE_BUDGETS["free"])
    return _parse_free(result.stdout)


def peer_free_bytes(shell: Shell) -> int:
    """Free bytes on the peer's models volume, or 0 when unmeasurable.

    The agent answers or the answer is 0; the read path has no ssh branch.
    """
    answer = transport_answer(shell, "free")
    if answer is None:
        return 0
    return int_field(answer, "bytes", 0)


def pull_to_peer(names: list[str], shell: Shell) -> int:
    """Re-download registered repos on the peer. Returns how many succeeded."""
    models = load_registry()
    done = 0
    for name in names:
        entry = models.get(name)
        if entry is None or not entry.repo:
            log(f"{name}: no repo id recorded, cannot pull — use sync:mirror")
            continue
        from .cli import _pull_peer  # the peer-side downloader, one definition
        from .models import PullPlan

        plan = PullPlan(
            repo=entry.repo,
            name=entry.name,
            revision=entry.revision,
            total_bytes=0,
            free_bytes=0,
        )
        log(f"{name}: pulling {entry.repo} on the peer")
        if _pull_peer(plan):
            done += 1
        else:
            log(f"{name}: peer pull failed — use sync:mirror")
    return done


def record_removed(name: str) -> None:
    """Remember that this Mac deliberately deleted `name`.

    Called by `rm` after the local delete succeeds. This is the only evidence that
    a directory on the peer *should* go: without it, a peer directory this Mac does
    not have is indistinguishable from one pulled there directly or copied by hand,
    and deleting those would let a one-way mirror destroy the only copy.
    """
    from .config import REMOVED

    def add(current):
        names = {n for n in (current or []) if isinstance(n, str)}
        names.add(name)
        return sorted(names)

    REMOVED.parent.mkdir(parents=True, exist_ok=True)
    update_json(REMOVED, add, default=[])


def removed_names() -> list[str]:
    """Models this Mac has deleted and the peer may still hold."""
    from .config import REMOVED

    raw = read_json(REMOVED, [])
    return [n for n in raw if isinstance(n, str)] if isinstance(raw, list) else []


def forget_removed(name: str) -> None:
    """Drop a tombstone once the peer no longer holds the model."""
    from .config import REMOVED

    def drop(current):
        return [n for n in (current or []) if isinstance(n, str) and n != name]

    REMOVED.parent.mkdir(parents=True, exist_ok=True)
    update_json(REMOVED, drop, default=[])


def pending_prunes(shell: Shell) -> list[str]:
    """Tombstoned models the peer still has. Empty when the link is down.

    An unreachable peer yields nothing on purpose: an empty listing cannot be told
    apart from a silent agent, and acting on that would report every tombstone as
    already-cleaned or, worse, delete blindly.
    """
    present = peer_models(shell)
    if not present:
        return []
    return [n for n in removed_names() if n in present]


def prune_peer(names: list[str], shell: Shell, *, dry_run: bool) -> int:
    """Delete the peer's copies of models this Mac deliberately removed."""
    from . import pair

    if any(pair.live_ranks(CLUSTER_DEFAULT, shell=shell)):
        log("refusing to prune while a model is serving: mlxshard stop")
        return 0

    done = 0
    for name in names:
        if dry_run:
            log(f"{name}: would delete from peer")
            done += 1
            continue
        res = shell.remote(f"rm -rf {shlex.quote(str(model_dir(name)))}", timeout=600)
        if res.returncode != 0:
            log(f"{name}: delete failed: {(res.stderr or '')[-200:]}")
            continue
        # Only forget the tombstone once the bytes are actually gone here.
        if name not in peer_models(shell):
            forget_removed(name)
        log(f"{name}: deleted from peer")
        done += 1
    return done


def mirror_to_peer(names: list[str], shell: Shell, *, dry_run: bool) -> int:
    """rsync model directories to the peer, dereferencing symlinks.

    `--ignore-existing` rather than a checksum pass: weights are immutable once
    published, so a file already there is the right bytes. That makes a repeat
    run cheap — it only moves what is genuinely absent, which is also how a
    half-finished mirror from an interrupted run gets completed.
    """
    from .models import DISK_HEADROOM_BYTES

    free = peer_free_bytes(shell)
    need = sum(local_bytes(n) for n in names)
    if free and need + DISK_HEADROOM_BYTES > free:
        log(
            f"refusing: {need / 2**30:.1f} GiB to send plus "
            f"{DISK_HEADROOM_BYTES / 2**30:.0f} GiB headroom, peer has "
            f"{free / 2**30:.1f} GiB free"
        )
        return 0

    done = 0
    for name in names:
        source = model_dir(name)
        target = f"{shell.cluster.peer}:{model_dir(name)}/"
        argv = [
            # No `--info=progress2`: it does not exist in openrsync, which is what
            # `/usr/bin/rsync` is on macOS 15+, so `sync mirror` exited 1 before
            # transferring anything on a stock Mac. Progress would be invisible
            # here regardless — `shell.local` captures the child's output.
            "rsync",
            "-aL",
            "--ignore-existing",
            "-e",
            "ssh -o BatchMode=yes",
        ]
        if dry_run:
            argv.append("--dry-run")
        argv += [f"{source}/", target]
        log(f"{name}: {'would mirror' if dry_run else 'mirroring'} {source.resolve()} -> peer")
        res = shell.local(argv, timeout=7200)
        if res.returncode != 0:
            log(f"{name}: rsync failed: {(res.stderr or '')[-200:]}")
            continue
        done += 1
    return done


#: The peer half of `sync token`: one program, on stdin, never argv, so neither
#: the token nor any peer-resolved path is a shell word the peer's shell can
#: expand. The new bytes are inlined as an ASCII-safe `bytes` literal because
#: `python -` consumes the WHOLE of stdin as source: a secret appended after the
#: program would be parsed as Python, not read. The program prints the OLD bytes
#: base64-encoded (and nothing else) so the caller can present them to
#: `/reload` — the peer agent still holds the old token in memory, and only
#: those bytes authenticate a reload.
_TOKEN_PROGRAM = """\
import base64
import sys
from mlxshard import config, launchd, store

new = __NEW__
p = config.AGENT_TOKEN_FILE
code, reason = launchd.token_state(p)
if code == "permissive":
    sys.stderr.write(reason + "\\n")
    raise SystemExit(3)
try:
    old = p.read_bytes().strip()
except OSError:
    old = b""
store.write_bytes_atomic(p, new, launchd.TOKEN_MODE)
sys.stdout.write(base64.b64encode(old).decode("ascii"))
"""


def _token_program(new: bytes) -> str:
    """The peer program with the new token inlined as a `bytes` literal."""
    return _TOKEN_PROGRAM.replace("__NEW__", repr(new))


def _peer_host(shell: Shell) -> str:
    """The peer's agent address, derived the way `agentcli.agent_check` does.

    An ssh target carries a user that an HTTP client cannot use, and
    `agentclient` refuses a non-literal host with a diagnosis rather than letting
    the Host allowlist 403 it. An explicit `MLX_AGENT_URL` names the peer when its
    ssh name is not a literal address.
    """
    from . import config

    return config.peer_agent_host(shell.cluster.peer)


def _local_token() -> bytes | None:
    """This Mac's token bytes, or None with a logged reason when unusable.

    `launchd.token_state` is the ONE validity policy. A missing, empty or
    permissive local token is never mirrored: sending an unusable secret would
    spread a token the daemon refuses, and a missing one would overwrite the
    peer's working copy with nothing.
    """
    from . import config, launchd

    path = config.AGENT_TOKEN_FILE
    code, reason = launchd.token_state(path)
    if code != "ok":
        log(f"token: not mirroring — {reason}")
        return None
    try:
        raw = path.read_bytes().strip()
    except OSError as exc:
        log(f"token: not mirroring — cannot read {path}: {exc}")
        return None
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        # The bearer travels in a UTF-8 header; such a file cannot authenticate
        # anyone, so copying it would only spread a broken secret.
        log(
            f"token: not mirroring — {path} is not UTF-8; rotate it on this Mac "
            f"with `mlxshard agent install` after deleting it"
        )
        return None
    return raw


def mirror_token(shell: Shell, *, dry_run: bool = False) -> int:
    """Write THIS Mac's agent token to the peer, reload there, and verify.

    ORDER IS THE WHOLE FEATURE. The peer's agent holds the token it loaded AT
    START in memory, and `/reload` is authenticated against THAT in-memory value.
    So this reads the peer's CURRENT bytes first, then writes the new ones, then
    POSTs `/reload` with the OLD bytes. Writing before reading, or reloading with
    the new bytes, fails precisely in the state the command exists to fix — two
    tokens that differ. The peer program therefore prints the OLD bytes it read
    before overwriting, and this side presents exactly those to `/reload`.

    The peer's write goes through `store.write_bytes_atomic` at
    `launchd.TOKEN_MODE`, the same writer and mode `agent install` uses, so the
    secret is never published 0644 even for an instant. A permissive peer token
    is refused there (exit 3) instead of silently repaired, matching install.

    Returns 0 only when the peer's `/health` answers with the NEW token: a write
    is not a working credential, and claiming success on it would hide a reload
    that did not take.
    """
    from . import agentclient

    new = _local_token()
    if new is None:
        return 1
    host = _peer_host(shell)
    if dry_run:
        print(f"would write this Mac's token to the peer ({host}) and reload its agent")
        return 0

    res = shell.remote(f"{shell.cluster.peer_python()} -", timeout=60, stdin=_token_program(new))
    if res.returncode != 0:
        detail = (res.stderr or "").strip()[-300:] or f"exit {res.returncode}"
        log(f"token: the peer refused the write — {detail}")
        return 1
    old = b""
    if (res.stdout or "").strip():
        try:
            old = base64.b64decode((res.stdout or "").strip())
        except ValueError:
            log("token: the peer's program printed something that is not base64")
            return 1
    try:
        old_text = old.decode("utf-8")
    except UnicodeDecodeError:
        log(
            "token: the peer's existing token is not UTF-8; the agent cannot "
            "present it as a header — rotate it by restarting the peer agent "
            "after this write"
        )
        old_text = ""

    if old_text:
        reload_result = agentclient.command("reload", method="POST", host=host, bearer=old_text)
        if not reload_result.ok:
            log(
                f"token: wrote the peer's token but reload failed — "
                f"{reload_result.error()}; the peer agent still holds the old "
                f"token until it restarts"
            )
            return 1
    elif not old:
        log(
            "token: the peer had no token; wrote this Mac's and left its agent "
            "to load it at next start"
        )

    health = agentclient.command("health", host=host, bearer=new.decode("utf-8"))
    if not health.ok:
        log(f"token: the peer did not accept the new token — {health.error()}")
        return 1
    print(f"token mirrored to the peer ({host}) and its agent accepted it")
    # Said HERE because this is the moment it becomes true. It is the one place
    # in the tool that can assert it without guessing: before this command the
    # peer holds no copy, after it the pair shares one credential.
    print(
        "the pair now shares one credential: a compromise of either Mac reaches "
        "both control planes (per-host tokens are deferred)"
    )
    return 0


def audit(shell: Shell) -> list[tuple[str, int, str]]:
    """Every mirrored model, with the gate evidence for it: (name, bytes, verdict).

    `sync` compares presence, which answers "will the peer refuse to shard?" but
    not "are these bytes worth their disk?". A mirrored model that was never gated
    may not load, generate, hold context, or fit that machine's memory -- it is
    storage paid for on faith.

    The verdict is one of:
      * `verified`     -- every gate this kind declares passes;
      * `failed: a, b` -- gated, and these do not;
      * `never gated`  -- no gate was ever recorded, so nothing is known.
    """
    from .kinds import gates_for

    present = peer_models(shell)
    registry = load_registry()
    rows: list[tuple[str, int, str]] = []
    for name in sorted(present):
        entry = registry.get(name)
        if entry is None:
            # On the peer and unknown here: either pulled there directly or a
            # registry entry lost. Say so rather than calling it unverified.
            rows.append((name, present[name], "not in registry"))
            continue
        if entry.verified:
            verdict = "verified"
        elif not entry.gates:
            verdict = "never gated"
        else:
            missing = [g for g in gates_for(entry.kind) if g not in entry.gates]
            bad = [g for g in entry.failed_gates() if entry.gates.get(g)]
            parts = []
            if bad:
                parts.append(f"failed: {', '.join(bad)}")
            if missing:
                parts.append(f"not run: {', '.join(missing)}")
            verdict = "; ".join(parts) or "never gated"
        rows.append((name, present[name], verdict))
    return rows


def cmd_sync(
    action: str = "status", models: list[str] | tuple[str, ...] = (), dry_run: bool = False
) -> int:
    """Copy this Mac's models to the peer, or report what the peer lacks.

    `pull` re-downloads on the peer from its repo id; `mirror` rsyncs the bytes.
    `pull` needs a repo id, so a model with none falls back to mirroring.
    `token` gives the pair one agent token: it writes this Mac's token to the
    peer, reloads the peer's agent with the OLD credential, and verifies the NEW
    one. It runs before the peer-reachability gate for the reason in the branch.
    """
    shell = Shell(CLUSTER_DEFAULT)
    if not CLUSTER_DEFAULT.peer_configured:
        print(
            "no peer configured — nothing to sync. Set MLX_PEER to a second "
            "Mac's ssh target to mirror or prune weights there."
        )
        return 0

    if action == "token":
        # BEFORE the `peer_models` reachability gate: that gate returns 1 when
        # the peer 401s, so running the token sync after it would make the
        # command unreachable in exactly the state it exists to fix.
        return mirror_token(shell, dry_run=dry_run)

    present = peer_models(shell)
    if not present:
        # The commonest cause is LOCAL, and saying otherwise sends an operator to
        # the wrong machine: `Shell.probe` returns None before it ever dials when
        # THIS Mac has no token file, so "the peer's agent is not installed" is a
        # guess about a machine that was never contacted — and `sync token` then
        # fails on the same missing local file.
        from . import agentclient as _ac

        if not _ac.installed():
            log(
                "this Mac has no agent token, so the read path never asked "
                "the peer; fix: mlxshard agent install"
            )
            return 1
        log(
            f"peer {CLUSTER_DEFAULT.peer} did not answer — its node agent is not "
            f"installed, or its token differs; fix: mlxshard sync --action token"
        )
        return 1

    if action == "prune":
        # Undoes a mirror for models deleted here. Tombstone-driven: only names
        # `rm` recorded are candidates, so a directory the peer got some other way
        # is never touched.
        names = list(models) or pending_prunes(shell)
        if not names:
            print("peer has no copies left to prune")
            return 0
        for name in names:
            print(f"  {name}: delete from peer")
        ok = prune_peer(names, shell, dry_run=dry_run)
        print(f"{'dry run' if dry_run else 'done'}: {ok}/{len(names)}")
        return 0 if ok == len(names) else 1

    if action == "audit":
        # Before the `names` computation below: audit reports on what the PEER
        # holds, whether or not this Mac has anything left to send it. Placed after
        # that guard it would be unreachable whenever the peer was fully in sync.
        rows = audit(shell)
        if not rows:
            print("peer holds no models")
            return 0
        from .formatting import filled, human_size

        rows.sort(key=lambda r: -r[1])
        print(
            filled(
                ("MODEL", "SIZE", "EVIDENCE"),
                [(name, human_size(size), verdict) for name, size, verdict in rows],
            )
        )
        ungated = [r for r in rows if r[2] != "verified"]
        if ungated:
            wasted = sum(r[1] for r in ungated)
            print(
                f"\n{len(ungated)} of {len(rows)} models have no passing gate — "
                f"{human_size(wasted)} with nothing proving it runs"
            )
        return 0

    names = list(models) or missing_on_peer(shell)
    if not names:
        # Still worth saying when the peer holds something deleted here, because
        # otherwise the only way to discover it is to read the peer's disk.
        stale = pending_prunes(shell)
        if stale:
            print("peer already has every model this Mac can share")
            print(f"but still holds {len(stale)} deleted here — run: mlxshard sync --action prune")
            return 0
        print("peer already has every model this Mac can share")
        return 0

    if action == "status":
        for name in names:
            repo = (load_registry().get(name) or type("E", (), {"repo": ""})()).repo
            how = f"pull {repo}" if repo else "mirror (no repo id)"
            print(f"  {name}: {how}")
        return 0

    if action == "pull":
        ok = pull_to_peer(names, shell)
    else:
        ok = mirror_to_peer(names, shell, dry_run=dry_run)
    print(f"{'dry run' if dry_run else 'done'}: {ok}/{len(names)}")
    return 0 if ok == len(names) else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point for `python -m mlxshard.sync`; delegates to the shared App."""
    from .cli import main as cli_main

    return cli_main(["sync"] + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())


#: The one command an operator runs ON THE PEER to join this Mac's pair.
#:
#: Deliberately a `mlxshard` verb rather than a shell script: the peer bootstraps
#: from THIS Mac over Thunderbolt and then has the same code the launcher has, so
#: a later `mlxshard install` there can repair it. A `curl | sh` or a copied
#: script would leave the peer with no way to re-derive its own config.
PEER_BOOTSTRAP = "mlxshard peer --action install --from %s"


def cmd_peer(
    action: str = "status",
    *,
    source: str = "",
    model: str = "",
    dry_run: bool = False,
) -> int:
    """Install or inspect THIS Mac as a rank-1 peer, bootstrapping from `source`.

    Runs on the peer, not the launcher: it fetches the tool and the cluster state
    from `source` over the Thunderbolt link, builds its own serving venv, and
    installs rank 1 as a system LaunchDaemon -- which is the launchd kind Apple
    exempts from Local Network Privacy (TN3179), unlike a LaunchAgent.

    Nothing is assumed to exist here. `mlxshard` itself is not required: `install`
    uses `rsync` and `ssh`, both shipped with macOS, to copy the tree from
    `source` before importing anything from it.
    """
    from . import launchd as _launchd

    if action == "status":
        try:
            service = _rank1_service(model)
        except RuntimeError as exc:
            log(str(exc))
            return 1
        loaded, state = _launchd.status(service, domain="system")
        print(f"peer rank1: {'loaded' if loaded else 'not loaded'} ({state})")
        print(f"plist: {service.plist}")
        return 0 if loaded else 1

    if not source:
        log("--source is required: the Mac to bootstrap from, e.g. jamesgibbard@10.99.0.1")
        return 1

    if _bootstrap_tree(source, dry_run=dry_run) is None:
        return 1
    try:
        service = _rank1_service(model)
    except RuntimeError as exc:
        log(str(exc))
        return 1
    if dry_run:
        print(f"would install rank 1 as {service.plist} (system domain)")
        return 0
    try:
        installed = _launchd.install(service, domain="system")
    except (PermissionError, OSError) as exc:
        # `/Library/LaunchDaemons` is root-owned, so a non-root run fails here
        # rather than at `bootstrap`. Naming the fix beats a traceback.
        log(f"cannot write {service.plist}: {exc}")
        log("  rank 1 is a system daemon; re-run this command with sudo")
        return 1
    if not installed.loaded:
        log(f"wrote {installed.plist} but launchd refused to load it: {installed.error}")
        log("  rank 1 needs root; re-run this command with sudo")
        return 1
    print(f"installed {installed.plist}")
    print(f"start it with: sudo launchctl kickstart -k system/{_launchd.RANK1_LABEL}")
    return 0


def _rank1_service(model: str = ""):
    """The peer's rank-1 daemon, built from the cluster state just fetched.

    The model path comes from the supervisor's own resolver, which is THE
    source for "which model should be served": defaults.json, then the omp
    provider block, then the single verified LLM. A local copy here would skip
    two of those three and repeat the error messages, so a peer could refuse to
    start on a cluster where rank 0 happily serves.

    Not `config.DEFAULT_MODEL_ID`: that is the API alias `"default_model"` a
    client sends in a request, and using it made the daemon try to serve
    `models/default_model`, which huggingface_hub rejected as a bad repo id.
    """
    from . import config
    from .launchd import rank1_daemon
    from .supervisor import _resident_path

    cluster = config.CLUSTER_DEFAULT
    path = str(config.model_dir(model)) if model else _resident_path()
    return rank1_daemon(
        config.CLUSTER,
        cluster.venv_py,
        path,
        hostfile=cluster.hostfile,
        source_ip=_peer_ring_ip(cluster),
    )


def _peer_ring_ip(cluster) -> str:
    """This machine's Thunderbolt address -- rank 1's egress for the ring.

    Resolved locally because this code RUNS on the peer: asking the launcher
    would be one more thing that must be reachable before the ring can form.
    """
    from .pair import _interface_address

    return _interface_address(cluster.local_iface) or ""


def _bootstrap_tree(source: str, *, dry_run: bool) -> Path | None:
    """Copy this Mac's checkout from `source` and build the serving venv.

    `rsync` and `ssh` only, so this works on a Mac with no Python packages and no
    git. The venv is rebuilt rather than copied: it is 400+ MB of absolute paths
    that do not survive a different home directory.
    """
    import subprocess

    from . import config

    dest = Path.home() / "mlxshard"
    if dry_run:
        print(f"would rsync {source}:{config.SRC_ROOT.parent}/ -> {dest}/")
        print(f"would build the serving venv at {config.CLUSTER_DEFAULT.venv_py}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # No `--delete`: the destination is this Mac's own checkout, and a file the
    # peer cannot remove (a root-owned leftover, or one being written) would
    # abort the whole copy. Overwriting is what matters; stale-file removal is
    # not worth failing the bootstrap for.
    argv = [
        "rsync",
        "-a",
        "--exclude",
        ".venv",
        "--exclude",
        ".git",
        "--exclude",
        "__pycache__",
        f"{source}:{config.SRC_ROOT.parent}/",
        f"{dest}/",
    ]
    if subprocess.run(argv, check=False).returncode != 0:
        log(f"failed: {' '.join(argv)}")
        return None
    print(f"copied the checkout to {dest}")
    return dest
