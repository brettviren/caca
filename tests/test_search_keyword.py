from pathlib import Path

from caca import db
from caca.search.keyword import build_fts_query, search_entries


def _seed(conn):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute(
        "INSERT INTO sessions (source_id, external_id, title, project_hint) VALUES (?, 'sess-1', 'My Session', '/srv/x')",
        (source_id,),
    )
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    for seq, (kind, text) in enumerate(
        [
            ("prompt", "how do I configure sqlite-vec for embeddings"),
            ("response", "you can install sqlite-vec via pip"),
            ("prompt", "completely unrelated text about gardening"),
        ]
    ):
        conn.execute(
            "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, ?, ?, ?, ?)",
            (session_id, seq, 0, kind, text),
        )
    conn.commit()
    return session_id


def test_build_fts_query_quotes_terms_as_ANDed_phrases():
    assert build_fts_query(["sqlite-vec"]) == '"sqlite-vec"'
    assert build_fts_query(["sqlite-vec", "pip"]) == '"sqlite-vec" AND "pip"'


def test_build_fts_query_escapes_embedded_quotes():
    assert build_fts_query(['say "hi"']) == '"say ""hi"""'


def test_search_entries_returns_ranked_hits_with_session_context(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)

    results = search_entries(conn, ["sqlite-vec"])

    assert len(results) == 2
    assert all("sqlite-vec" in r["text"] for r in results)
    assert results[0]["session_title"] == "My Session"
    assert results[0]["project_hint"] == "/srv/x"
    assert results[0]["source"] == "claude-code"


def test_search_entries_ands_multiple_terms(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)

    results = search_entries(conn, ["sqlite-vec", "pip"])

    assert len(results) == 1
    assert "pip" in results[0]["text"]


def test_search_entries_empty_terms_returns_empty(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)
    assert search_entries(conn, []) == []


def test_search_entries_kinds_filter_restricts_to_given_kinds(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)

    results = search_entries(conn, ["sqlite-vec"], kinds=("response",))

    assert len(results) == 1
    assert results[0]["kind"] == "response"
