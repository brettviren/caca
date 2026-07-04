from pathlib import Path

from caca import db


def test_connect_creates_db_and_core_tables(tmp_path: Path):
    conn = db.connect(tmp_path / "sub" / "caca.db")
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"sources", "sessions", "entries"} <= tables
    (version,) = conn.execute("PRAGMA user_version").fetchone()
    assert version == db.SCHEMA_VERSION


def test_connect_is_idempotent(tmp_path: Path):
    path = tmp_path / "caca.db"
    db.connect(path).close()
    conn = db.connect(path)  # should not raise, no data loss
    (version,) = conn.execute("PRAGMA user_version").fetchone()
    assert version == db.SCHEMA_VERSION


def test_get_or_create_source_is_idempotent(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    id1 = db.get_or_create_source(conn, "claude-code")
    id2 = db.get_or_create_source(conn, "claude-code")
    assert id1 == id2


def test_entries_kind_check_constraint(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute(
        "INSERT INTO sessions (source_id, external_id) VALUES (?, ?)",
        (source_id, "sess-1"),
    )
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    import pytest
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO entries (session_id, seq, kind) VALUES (?, ?, ?)",
            (session_id, 0, "not-a-real-kind"),
        )
