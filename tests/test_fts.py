from pathlib import Path

from caca import db, fts


def _make_entry(conn, session_id, seq, text, kind="prompt"):
    conn.execute(
        "INSERT INTO entries (session_id, seq, kind, text) VALUES (?, ?, ?, ?)",
        (session_id, seq, kind, text),
    )
    conn.commit()


def test_fts_search_finds_inserted_entry(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()

    _make_entry(conn, session_id, 0, "how do I configure sqlite-vec for embeddings")
    _make_entry(conn, session_id, 1, "completely unrelated text about gardening")

    hits = fts.search(conn, '"sqlite-vec"')
    assert len(hits) == 1
    assert "sqlite-vec" in hits[0]["text"]


def test_fts_index_stays_in_sync_on_update_and_delete(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    _make_entry(conn, session_id, 0, "original wording here")
    (entry_id,) = conn.execute("SELECT id FROM entries").fetchone()

    conn.execute("UPDATE entries SET text = 'updated wording here' WHERE id = ?", (entry_id,))
    conn.commit()
    assert len(fts.search(conn, "original")) == 0
    assert len(fts.search(conn, "updated")) == 1

    conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))
    conn.commit()
    assert len(fts.search(conn, "updated")) == 0


def test_fts_search_kinds_filter_restricts_matches(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    _make_entry(conn, session_id, 0, "sqlite-vec prompt text", kind="prompt")
    _make_entry(conn, session_id, 1, "sqlite-vec response text", kind="response")

    hits = fts.search(conn, '"sqlite-vec"', kinds=("prompt",))
    assert len(hits) == 1
    assert hits[0]["kind"] == "prompt"

    hits = fts.search(conn, '"sqlite-vec"', kinds=("prompt", "response"))
    assert len(hits) == 2

    assert fts.search(conn, '"sqlite-vec"') == fts.search(conn, '"sqlite-vec"', kinds=None)
