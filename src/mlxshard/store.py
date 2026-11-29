"""One way to rewrite a shared JSON file.

Four files under `~/mlx-cluster` are read-modify-written by short-lived CLI
processes: the registry, `removed.json`, `defaults.json` and omp's models file.
Every one of them used to do its own `path.with_suffix(".tmp")` + `replace`, which
has three failure modes that all read as data loss rather than as an error:

* **One temp name for every writer.** Two `mlxshard` commands writing at once
  interleave in the same `registry.tmp`; whichever renames second publishes a
  half-written file, and `load_registry` reads that as "nothing was ever
  verified".
* **Lost update.** Load at T1, write at T2: the slower writer's older snapshot
  replaces the newer one wholesale. The registry merges *gates* for names it was
  given, but a name missing from the argument is dropped entirely.
* **Torn on crash.** No `fsync`, so a power cut after `replace` can leave a
  zero-length file where a verified model used to be.

An `flock` on a sibling lock file serialises the writers, a per-process temp name
keeps them from sharing a buffer, and the fsync pair makes the rename durable.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

#: Lock paths held by the current thread, so `_locked` is reentrant within a
#: thread (see its docstring). Thread-local rather than a plain set: a second
#: thread must still block, and `flock` on a different open file description in
#: the same process does not distinguish threads at all.
_HELD = threading.local()


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialise every writer of `path` for the duration of the block.

    Reentrant within a thread: a caller that must do check-then-write in ONE
    critical section (the installer deciding whether a token exists and then
    writing it) opens `_locked`, and the `write_bytes_atomic` it calls inside
    opens `_locked` again. `flock` is per open file description, so a second
    `open` + `LOCK_EX` in the same process BLOCKS on its own lock — a silent
    deadlock. Holding the lock file's IDENTITY in a thread-local set turns the
    inner call into a no-op instead, so one lock still covers both.

    Identity is the lock file's INODE, not its path string: if the lock file is
    removed and recreated between the outer and inner acquire, the path is the
    same while the inode is different, and treating them as one would join a
    critical section held on a file that no longer exists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    if not hasattr(_HELD, "inodes"):
        _HELD.inodes = set()
    with open(lock, "a+") as handle:
        inode = os.fstat(handle.fileno()).st_ino
        if inode in _HELD.inodes:
            yield
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        _HELD.inodes.add(inode)
        try:
            yield
        finally:
            _HELD.inodes.discard(inode)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte of `data`, raising on a short write.

    POSIX permits `os.write` to write fewer bytes than it was given, and the
    return value was discarded: under a short write the rename below publishes a
    TRUNCATED file with no error anywhere, and for the token file that is a
    silent lockout rather than a loud failure. Loop until the buffer is drained,
    and treat a zero return (a full disk that reported nothing) as an error
    rather than spinning.
    """
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if not written:
            raise OSError(f"short write: {len(view)} bytes left in {fd}")
        view = view[written:]


@contextmanager
def _tmp_file(path: Path, mode: int = 0o666):
    """Publish `path` by the fsync-rename dance, whatever the writer writes.

    ONE definition of "rewrite a file without ever publishing a torn one": a
    temp file, the writer's block filling it, then fsync, replace, dir fsync.
    `update_json` (text) and `write_bytes_atomic` (bytes, and a mode that is
    itself the secret) both go through this, so a durability fix lands on every
    writer at once.

    `tempfile.mkstemp` creates the temp with `O_CREAT | O_EXCL` and a RANDOM
    name. A predictable `<name>.<pid>.tmp` was a disclosure primitive: a local
    attacker who pre-planted a symlink at that name made the next write follow
    it, so `ensure_token` wrote the bearer token into a file the attacker could
    read (and truncated the victim). `O_EXCL` refuses an existing entry —
    symlink included — instead of following it. The random name removes the
    guess, `O_EXCL` removes the race.

    On any failure the temp file is unlinked, so a failed write leaves no `.tmp`
    behind; on success it has already been renamed away.
    """
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        yield fd
        os.fsync(fd)
        os.replace(tmp, path)
    finally:
        os.close(fd)
        tmp.unlink(missing_ok=True)
    # The rename is only durable once the directory entry is.
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def read_json(path: Path, default):
    """Parsed contents, or `default` for a missing, damaged or wrong-shaped file.

    Deliberately forgiving: these files are preferences and observations, and a
    corrupt one must not make `list` or `ps` unusable.
    """
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def update_json(path: Path, mutate, default=None, mode: int = 0o644) -> None:
    """Read, transform and rewrite `path` with every other writer locked out.

    `mutate(current)` returns the payload to write. Holding the lock across the
    read is the point: a read outside it can be stale by the time the write
    lands, which is how a slower writer erased a newer record.

    `mode` is the file's final permissions, applied before the bytes land (same
    as `write_bytes_atomic`). 0644 by default — these are preferences — and
    0600 for `config.json`, which records a hostname.
    """
    with _locked(path):
        payload = mutate(read_json(path, default))
        # A write-all loop, not fdopen: `_tmp_file` owns the fd and closes it once.
        with _tmp_file(path, mode) as fd:
            _write_all(fd, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _write_bytes_locked(path: Path, data: bytes, mode: int) -> None:
    """`write_bytes_atomic`'s publish step, for a caller that already holds the lock.

    One implementation of "publish these bytes atomically", two entry points:
    `write_bytes_atomic` takes `_locked` itself, while a caller that needs its
    own check-then-write inside ONE critical section can open `_locked` and call
    this. `ensure_token` goes through the public `write_bytes_atomic` instead —
    `_locked` is reentrant within a thread, so the inner acquire is a no-op —
    and this split stays because an explicit already-locked entry point is
    honest about the contract. Neither path re-implements the temp-file dance.
    """
    with _tmp_file(path, mode) as fd:
        _write_all(fd, data)


def write_bytes_atomic(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Write `data` to `path` with the mode set before the bytes land.

    The atomic-byte writer beside `update_json`: a token file, or anything else
    whose content is bytes and whose mode IS the secret, goes through this and
    never through `write_text`. `write_text` creates the file 0644 and only then
    could a chmod tighten it — there is a window in which another local user can
    read it, which for a bearer token is the whole secret handed away.

    A per-process temp name, opened with `mode` and then `fchmod`ed anyway
    (umask must not be trusted to leave the mode the caller asked for), fsynced,
    and only then `os.replace`d over the live file; the directory entry is
    fsynced so the rename is durable and a crash mid-write publishes nothing.
    Under `_locked`, like every other writer: one lock, not a second lock.
    """
    with _locked(path):
        _write_bytes_locked(path, data, mode)
