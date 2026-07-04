from pathlib import Path

from caca import db, sessions


def _session(conn, external_id, title=None, updated_at=None):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute(
        "INSERT INTO sessions (source_id, external_id, title, updated_at) VALUES (?, ?, ?, ?)",
        (source_id, external_id, title, updated_at),
    )
    (session_id,) = conn.execute(
        "SELECT id FROM sessions WHERE external_id = ?", (external_id,)
    ).fetchone()
    return session_id


def test_summarize_prefers_title():
    assert sessions.summarize("My Title", "first prompt text") == "My Title"


def test_summarize_falls_back_to_first_prompt_line():
    assert sessions.summarize(None, "first line\nsecond line") == "first line"


def test_summarize_falls_back_to_placeholder_when_nothing_available():
    assert sessions.summarize(None, None) == "(empty session)"
    assert sessions.summarize("", "") == "(empty session)"


def test_summarize_truncates_long_first_line():
    long_line = "x" * 300
    assert len(sessions.summarize(None, long_line)) == sessions.MAX_SUMMARY_CHARS


def test_list_sessions_uses_title_when_present(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _session(conn, "s1", title="A Title")
    conn.commit()

    listings = sessions.list_sessions(conn)
    assert len(listings) == 1
    assert listings[0].summary == "A Title"
    assert listings[0].source == "claude-code"
    assert listings[0].entry_count == 0


def test_list_sessions_falls_back_to_first_prompt_entry(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session(conn, "s1")
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 0, 0, 'other', 'bookkeeping')",
        (session_id,),
    )
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 1, 0, 'prompt', 'the real question')",
        (session_id,),
    )
    conn.commit()

    listings = sessions.list_sessions(conn)
    assert listings[0].summary == "the real question"
    assert listings[0].entry_count == 2


def test_list_sessions_skips_synthetic_meta_prompts(tmp_path: Path):
    import json

    conn = db.connect(tmp_path / "caca.db")
    session_id = _session(conn, "s1")
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text, metadata) VALUES (?, 0, 0, 'prompt', ?, ?)",
        (session_id, "<local-command-caveat>Caveat: ...", json.dumps({"isMeta": True})),
    )
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text, metadata) VALUES (?, 1, 0, 'prompt', ?, ?)",
        (session_id, "what is the capital of France", json.dumps({"isMeta": False})),
    )
    conn.commit()

    listings = sessions.list_sessions(conn)
    assert listings[0].summary == "what is the capital of France"


def test_list_sessions_orders_most_recently_updated_first(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _session(conn, "old", title="Old", updated_at="2026-01-01T00:00:00Z")
    _session(conn, "new", title="New", updated_at="2026-06-01T00:00:00Z")
    conn.commit()

    listings = sessions.list_sessions(conn)
    assert [listing.summary for listing in listings] == ["New", "Old"]


def test_list_sessions_handles_no_sessions(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    assert sessions.list_sessions(conn) == []
    assert sessions.format_listing([]) == "(no sessions)"


def test_format_listing_includes_header_and_rows(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _session(conn, "s1", title="Hello World")
    conn.commit()

    text = sessions.format_listing(sessions.list_sessions(conn))
    assert "ID" in text and "SOURCE" in text and "SUMMARY" in text
    assert "Hello World" in text


def test_run_list_prints_and_returns(tmp_path: Path, capsys):
    conn = db.connect(tmp_path / "caca.db")
    _session(conn, "s1", title="Hello World")
    conn.commit()

    listings = sessions.run_list(tmp_path / "caca.db")
    assert len(listings) == 1
    assert "Hello World" in capsys.readouterr().out
