from pathlib import Path

from caca import db, status, vecstore


def _seed(conn):
    cc_id = db.get_or_create_source(conn, "claude-code")
    ai_id = db.get_or_create_source(conn, "claude-ai-web")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 's1')", (cc_id,))
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 's2')", (cc_id,))
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 's3')", (ai_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions WHERE external_id = 's1'").fetchone()
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 0, 0, 'prompt', 'hi')",
        (session_id,),
    )
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 1, 0, 'response', 'hello')",
        (session_id,),
    )
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 2, 0, 'response', 'again')",
        (session_id,),
    )
    conn.commit()
    return session_id


def test_get_status_counts_sessions_and_entries(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)

    result = status.get_status(conn, tmp_path / "caca.db")

    assert result.total_sessions == 3
    assert result.sessions_by_source == {"claude-code": 2, "claude-ai-web": 1}
    assert result.total_entries == 3
    assert result.entries_by_kind == {"prompt": 1, "response": 2}
    assert result.embeddings_by_model == []


def test_get_status_reflects_embeddings_by_model(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _seed(conn)
    model_id = vecstore.get_or_create_model(conn, "fake", "m1", 4)
    vecstore.upsert_embedding(conn, "entry", 1, model_id, 4, [1.0, 0.0, 0.0, 0.0], "d1")
    vecstore.upsert_embedding(conn, "session", session_id, model_id, 4, [0.0, 1.0, 0.0, 0.0], "d2")

    result = status.get_status(conn, tmp_path / "caca.db")

    by_target = {row["target_type"]: row["count"] for row in result.embeddings_by_model}
    assert by_target == {"entry": 1, "session": 1}
    assert result.embeddings_by_model[0]["library"] == "fake"


def test_format_status_includes_all_sections(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)
    result = status.get_status(conn, tmp_path / "caca.db")

    text = status.format_status(result)

    assert "Sessions: 3" in text
    assert "claude-code: 2" in text
    assert "Entries: 3" in text
    assert "Embeddings: none" in text


def test_run_status_prints_and_returns(tmp_path: Path, capsys):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)

    result = status.run_status(tmp_path / "caca.db")

    assert result.total_sessions == 3
    out = capsys.readouterr().out
    assert "Sessions: 3" in out
