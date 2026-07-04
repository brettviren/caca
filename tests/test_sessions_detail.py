import json
from pathlib import Path

from caca import db, sessions


def _session_with_entries(conn):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute(
        "INSERT INTO sessions (source_id, external_id, title, project_hint, created_at, updated_at) "
        "VALUES (?, 's1', 'A Title', '/srv/x', 't0', 't1')",
        (source_id,),
    )
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, role, timestamp, text, raw_json) "
        "VALUES (?, 0, 0, 'prompt', 'user', 't0', 'hello', ?)",
        (session_id, json.dumps({"type": "text", "text": "hello"})),
    )
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, role, timestamp, text, raw_json) "
        "VALUES (?, 1, 0, 'response', 'assistant', 't1', 'hi there', ?)",
        (session_id, json.dumps({"type": "text", "text": "hi there"})),
    )
    conn.commit()
    return session_id


def test_get_session_detail_returns_none_for_unknown_id(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    assert sessions.get_session_detail(conn, 999) is None


def test_get_session_detail_includes_metadata_and_ordered_entries(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn)

    detail = sessions.get_session_detail(conn, session_id)

    assert detail["source"] == "claude-code"
    assert detail["title"] == "A Title"
    assert detail["project_hint"] == "/srv/x"
    assert [e["text"] for e in detail["entries"]] == ["hello", "hi there"]


def test_format_session_detail_summary_includes_header_and_entries(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn)
    detail = sessions.get_session_detail(conn, session_id)

    text = sessions.format_session_detail(detail, "summary")

    assert f"Session {session_id}" in text
    assert "A Title" in text
    assert "hello" in text
    assert "hi there" in text
    assert text.index("hello") < text.index("hi there")


def test_format_session_detail_json_reconstructs_raw_records(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn)
    detail = sessions.get_session_detail(conn, session_id)

    parsed = json.loads(sessions.format_session_detail(detail, "json"))

    assert parsed["id"] == session_id
    assert parsed["title"] == "A Title"
    assert len(parsed["entries"]) == 2
    assert parsed["entries"][0]["entry"]["raw"] == {"type": "text", "text": "hello"}
    assert parsed["entries"][1]["entry"]["raw"] == {"type": "text", "text": "hi there"}


def test_run_session_returns_none_for_unknown_id(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    assert sessions.run_session(tmp_path / "caca.db", 999) is None


def test_run_session_writes_to_stdout_by_default(tmp_path: Path, capsys):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn)

    result = sessions.run_session(tmp_path / "caca.db", session_id)

    assert result is not None
    out = capsys.readouterr().out
    assert "hello" in out
    assert "hi there" in out


def test_run_session_writes_json_to_file(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn)
    out_path = tmp_path / "out.json"

    sessions.run_session(tmp_path / "caca.db", session_id, output_format="json", output_sink=str(out_path))

    parsed = json.loads(out_path.read_text())
    assert parsed["id"] == session_id
