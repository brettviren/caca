from pathlib import Path

from caca import bookmark, db


def test_new_items_returns_only_unseen_suffix():
    assert bookmark.new_items(["a", "b", "c"], marker_count=1) == ["b", "c"]
    assert bookmark.new_items(["a", "b", "c"], marker_count=3) == []
    assert bookmark.new_items(["a", "b", "c"], marker_count=0) == ["a", "b", "c"]


def test_compute_digest_stable_and_order_sensitive():
    d1 = bookmark.compute_digest(["a", "b"])
    d2 = bookmark.compute_digest(["a", "b"])
    d3 = bookmark.compute_digest(["b", "a"])
    assert d1 == d2
    assert d1 != d3


def test_get_marker_defaults_empty_and_round_trips(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    conn.commit()

    assert bookmark.get_marker(conn, session_id) == {}

    bookmark.update_marker(conn, session_id, {"line": 5}, "digest-1")
    conn.commit()
    assert bookmark.get_marker(conn, session_id) == {"line": 5}

    row = bookmark.get_session_row(conn, source_id, "sess-1")
    assert row["content_digest"] == "digest-1"


def test_get_session_row_missing_returns_none(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    assert bookmark.get_session_row(conn, source_id, "does-not-exist") is None
