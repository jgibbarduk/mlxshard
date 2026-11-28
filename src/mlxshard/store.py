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
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "w") as handle:
                handle.write(json.dumps(payload, indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        # The rename is only durable once the directory entry is.
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
