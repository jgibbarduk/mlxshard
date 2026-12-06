"""Benchmark history: one row per measurement, in SQLite.

Why SQLite here and not for the registry: the registry is 1.8 KB of config read
once per command, which a JSON file handles fine. Measurements are different --
they are tabular, they accumulate every run, and the useful questions are
aggregations ("how has GLM's sharded decode drifted since the driver update?",
"which model wins at 4k context?"). Markdown cannot answer those and a JSON file
would be rewritten in full on each run.

The database is a cache of observations, never a source of truth: deleting it
loses history and nothing else. Every function tolerates a missing or corrupt
file by returning empty, so a query cannot break a command.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

#: Columns as recorded; kept explicit so an old DB is extended, not broken.
_COLUMNS = (
    "model",
    "arch",
    "kind",
    "layers",
    "gib",
    "mode",
    "ctx",
    "prefill_s",
    "decode_tps",
    "repeat",
    "measured_at",
)


#: Schema migrations, one rung per version, applied ascending from whatever the
#: file records. A ladder rather than a single CREATE so a database written by an
#: older build upgrades in place instead of losing its history -- the same
#: pattern remarkable's state.py uses. Each rung carries its own idempotency
#: guard and bumps the version, so a rung that finds itself already applied
#: cannot run twice.
#
#: Ordering invariant: contiguous 1..N, asserted by the tests.
@dataclass(frozen=True)
class Migration:
    version: int
    apply: Callable[[sqlite3.Connection], None]


def _migrate_1(conn: sqlite3.Connection) -> None:
    """Version 1: the base measurement table and its index."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS measurement (
            model       TEXT    NOT NULL,
            mode        TEXT    NOT NULL,
            ctx         INTEGER NOT NULL,
            prefill_s   REAL,
            decode_tps  REAL,
            repeat      INTEGER NOT NULL DEFAULT 1,
            measured_at REAL    NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_measurement_model
            ON measurement(model, mode, ctx);
    """)


def _migrate_2(conn: sqlite3.Connection) -> None:
    """Version 2: record what the model IS, so a row is readable on its own.

    Without these, a history query cannot tell a MoE row from a dense one --
    which is the distinction that decides what sharding costs.
    """
    existing = {row[1] for row in conn.execute("PRAGMA table_info(measurement)")}
    for column, decl in (
        ("arch", "TEXT NOT NULL DEFAULT ''"),
        ("kind", "TEXT NOT NULL DEFAULT ''"),
        ("layers", "INTEGER NOT NULL DEFAULT 0"),
        ("gib", "REAL NOT NULL DEFAULT 0"),
    ):
        if column not in existing:
            conn.execute(f"ALTER TABLE measurement ADD COLUMN {column} {decl}")


MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, _migrate_1),
    Migration(2, _migrate_2),
)

SCHEMA_VERSION = MIGRATIONS[-1].version


def _connect(path) -> sqlite3.Connection:
    """Open the database, upgrading its schema to this build's version.

    A database newer than this build is left alone: an old reader must not
    rewrite a future schema it does not understand.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS _meta (key TEXT PRIMARY KEY, value TEXT)")
    row = conn.execute("SELECT value FROM _meta WHERE key = 'schema_version'").fetchone()
    current = int(row[0]) if row and str(row[0]).isdigit() else 0
    if current < SCHEMA_VERSION:
        for migration in MIGRATIONS:
            if migration.version > current:
                migration.apply(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO _meta (key, value) VALUES ('schema_version', ?)",
                    (str(migration.version),),
                )
                conn.commit()
    return conn


def record(path, row: dict) -> None:
    """Append one measurement. Missing numeric fields are stored as NULL."""
    values = dict(row)
    values.setdefault("measured_at", time.time())
    conn = _connect(path)
    try:
        placeholders = ", ".join("?" for _ in _COLUMNS)
        conn.execute(
            f"INSERT INTO measurement ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
            tuple(values.get(col) for col in _COLUMNS),
        )
        conn.commit()
    except sqlite3.OperationalError:
        # A database written by a NEWER build may not have this shape. Dropping
        # a measurement is preferable to failing the whole benchmark run.
        pass
    finally:
        conn.close()


def query(
    path,
    *,
    model: str | None = None,
    mode: str | None = None,
    min_ctx: int | None = None,
    limit: int = 500,
) -> list[dict]:
    """Measurements newest first, optionally filtered.

    A missing or unreadable database yields [] rather than an exception: this
    feeds reporting commands, which must not fail because nobody has
    benchmarked yet.
    """
    if not Path(path).exists():
        return []
    try:
        conn = _connect(path)
    except sqlite3.DatabaseError:
        return []
    try:
        where, params = [], []
        if model is not None:
            where.append("model = ?")
            params.append(model)
        if mode is not None:
            where.append("mode = ?")
            params.append(mode)
        if min_ctx is not None:
            where.append("ctx >= ?")
            params.append(min_ctx)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        rows = conn.execute(
            f"SELECT * FROM measurement {clause} ORDER BY measured_at DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.DatabaseError:
        return []
    finally:
        conn.close()


def summary(path, *, model: str | None = None) -> list[dict]:
    """Per model: the latest single and shard measurement, and their ratios.

    Ratios follow the convention the reports use: decode_ratio > 1 means
    sharding decoded faster; prefill_ratio > 1 means it prefilled faster.

    `model` narrows the table to one model. It is applied here rather than at the
    caller because `history --model X` used to print every model: the summary is
    the common path, and it had no filter at all.
    """
    rows = query(path, model=model, limit=10_000)
    latest: dict[tuple[str, str], dict] = {}
    for row in rows:  # newest first, so first sighting wins
        key = (row["model"], row["mode"])
        if key not in latest:
            latest[key] = row

    out = []
    for model in sorted({m for m, _ in latest}):
        single = latest.get((model, "single"))
        shard = latest.get((model, "shard"))
        if not single or not shard:
            continue
        s_decode, h_decode = single.get("decode_tps"), shard.get("decode_tps")
        s_prefill, h_prefill = single.get("prefill_s"), shard.get("prefill_s")
        out.append(
            {
                "model": model,
                "kind": single.get("kind") or shard.get("kind") or "",
                "decode_ratio": (h_decode / s_decode) if s_decode and h_decode else None,
                "prefill_ratio": (s_prefill / h_prefill) if s_prefill and h_prefill else None,
                "single_decode": s_decode,
                "shard_decode": h_decode,
            }
        )
    return out
