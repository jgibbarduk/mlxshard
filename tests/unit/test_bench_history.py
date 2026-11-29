"""Benchmark history in SQLite: a row per measurement, queryable over time.

The registry stays JSON -- 1.8 KB of config read once per command does not need
a database. Measurements do: they are tabular, grow without bound, and the
useful questions ("how has GLM's sharded decode drifted?") need ORDER BY, which
markdown cannot answer.
"""

import sqlite3

import pytest

from mlxshard import bench_history


@pytest.fixture
def db(tmp_path):
    return tmp_path / "history.db"


def _row(**kw):
    base = dict(
        model="GLM-4.7-Flash-4bit",
        arch="glm4_moe_lite",
        kind="MoE",
        layers=47,
        gib=15.7,
        mode="shard",
        ctx=1500,
        prefill_s=2.58,
        decode_tps=36.44,
        repeat=2,
    )
    base.update(kw)
    return base


class TestRecording:
    def test_records_a_measurement(self, db):
        bench_history.record(db, _row())
        rows = bench_history.query(db)
        assert len(rows) == 1
        assert rows[0]["decode_tps"] == pytest.approx(36.44)

    def test_schema_is_created_on_first_write(self, db):
        assert not db.exists()
        bench_history.record(db, _row())
        assert db.exists()

    def test_a_rerun_appends_rather_than_replacing(self, db):
        """History is the point: the same model measured twice keeps both rows."""
        bench_history.record(db, _row(decode_tps=36.4))
        bench_history.record(db, _row(decode_tps=41.2))
        assert len(bench_history.query(db)) == 2

    def test_each_row_is_timestamped(self, db):
        bench_history.record(db, _row())
        assert bench_history.query(db)[0]["measured_at"] > 0


class TestQuerying:
    def test_filters_by_model_and_mode(self, db):
        bench_history.record(db, _row(model="a", mode="single"))
        bench_history.record(db, _row(model="a", mode="shard"))
        bench_history.record(db, _row(model="b", mode="shard"))
        assert len(bench_history.query(db, model="a")) == 2
        assert len(bench_history.query(db, model="a", mode="shard")) == 1

    def test_filters_by_context_floor(self, db):
        bench_history.record(db, _row(ctx=200))
        bench_history.record(db, _row(ctx=6000))
        assert len(bench_history.query(db, min_ctx=1000)) == 1

    def test_returns_newest_first(self, db):
        bench_history.record(db, _row(decode_tps=1.0))
        bench_history.record(db, _row(decode_tps=2.0))
        rows = bench_history.query(db)
        assert rows[0]["decode_tps"] == pytest.approx(2.0)

    def test_missing_db_returns_empty_not_an_error(self, tmp_path):
        """`mlx bench:history` before any run must not traceback."""
        assert bench_history.query(tmp_path / "absent.db") == []

    def test_a_corrupt_file_returns_empty(self, tmp_path):
        p = tmp_path / "junk.db"
        p.write_bytes(b"not a database")
        assert bench_history.query(p) == []


class TestSummary:
    def test_compares_modes_per_model(self, db):
        bench_history.record(db, _row(mode="single", decode_tps=51.2, prefill_s=2.97))
        bench_history.record(db, _row(mode="shard", decode_tps=36.4, prefill_s=2.58))
        out = bench_history.summary(db)
        assert len(out) == 1
        row = out[0]
        assert row["model"] == "GLM-4.7-Flash-4bit"
        assert row["decode_ratio"] == pytest.approx(36.4 / 51.2, rel=1e-3)
        assert row["prefill_ratio"] == pytest.approx(2.97 / 2.58, rel=1e-3)


class TestSchemaVersioning:
    """A rung per version, applied in order -- the pattern remarkable uses.

    A database written by an older build must upgrade rather than fail; a newer
    one must be left alone rather than corrupted by an old reader.
    """

    def test_fresh_db_records_the_schema_version(self, db):
        bench_history.record(db, _row())
        conn = sqlite3.connect(db)
        version = conn.execute("SELECT value FROM _meta WHERE key='schema_version'").fetchone()[0]
        conn.close()
        assert int(version) == bench_history.SCHEMA_VERSION

    def test_migrations_are_contiguous_from_one(self):
        """A gap would skip a rung and leave the schema half-built."""
        assert [r.version for r in bench_history.MIGRATIONS] == list(
            range(1, len(bench_history.MIGRATIONS) + 1)
        )

    def test_an_old_db_is_upgraded_in_place(self, db):
        """A v1 database (no arch/kind columns) gains them without losing rows."""
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO _meta VALUES ('schema_version', '1');
            CREATE TABLE measurement (
                model TEXT NOT NULL, mode TEXT NOT NULL, ctx INTEGER NOT NULL,
                prefill_s REAL, decode_tps REAL, repeat INTEGER NOT NULL DEFAULT 1,
                measured_at REAL NOT NULL
            );
            INSERT INTO measurement VALUES ('old-model','single',100,1.0,50.0,1,1.0);
        """)
        conn.commit()
        conn.close()

        bench_history.record(db, _row(model="new-model"))
        rows = bench_history.query(db)
        assert {r["model"] for r in rows} == {"old-model", "new-model"}

    def test_a_newer_db_is_not_downgraded(self, db):
        """A future schema must not be rewritten by this build."""
        conn = sqlite3.connect(db)
        conn.executescript(f"""
            CREATE TABLE _meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO _meta VALUES ('schema_version', '{bench_history.SCHEMA_VERSION + 5}');
        """)
        conn.commit()
        conn.close()
        # Must not raise, and must not pretend it migrated.
        bench_history.record(db, _row())
        conn = sqlite3.connect(db)
        v = conn.execute("SELECT value FROM _meta WHERE key='schema_version'").fetchone()[0]
        conn.close()
        assert int(v) == bench_history.SCHEMA_VERSION + 5
