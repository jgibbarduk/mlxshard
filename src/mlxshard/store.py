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
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialise every writer of `path` for the duration of the block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with open(lock, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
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
    per-process temp name, the writer's block filling it, then fsync, replace,
    dir fsync. `update_json` (text) and `write_bytes_atomic` (bytes, and a mode
    that is itself the secret) both go through this, so a durability fix lands
    on every writer at once.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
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


def update_json(path: Path, mutate, default=None) -> None:
    """Read, transform and rewrite `path` with every other writer locked out.

    `mutate(current)` returns the payload to write. Holding the lock across the
    read is the point: a read outside it can be stale by the time the write
    lands, which is how a slower writer erased a newer record.
    """
    with _locked(path):
        payload = mutate(read_json(path, default))
        # A write-all loop, not fdopen: `_tmp_file` owns the fd and closes it once.
        with _tmp_file(path, 0o644) as fd:
            _write_all(fd, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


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
        with _tmp_file(path, mode) as fd:
            _write_all(fd, data)
