from pathlib import Path

import caca.embeddings as embeddings_pkg
from caca import db
from caca.embeddings import refresh
from caca.search.semantic import search_entries
from tests.helpers import FakeEmbeddingProvider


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
            "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, ?, 0, ?, ?)",
            (session_id, seq, kind, text),
        )
    conn.commit()
    return session_id


def test_search_entries_returns_empty_when_no_provider_configured(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)
    assert search_entries(conn, ["sqlite-vec"]) == []


def test_search_entries_returns_empty_for_empty_terms(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)
    assert search_entries(conn, []) == []


def test_search_entries_finds_nearest_by_vector_and_attaches_session_context(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    conn = db.connect(tmp_path / "caca.db")
    session_id = _seed(conn)
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    entry_id = conn.execute("SELECT id FROM entries WHERE text LIKE '%gardening%'").fetchone()[0]
    exact_text = conn.execute("SELECT text FROM entries WHERE id = ?", (entry_id,)).fetchone()[0]

    results = search_entries(conn, [exact_text], limit=5)

    assert len(results) == 3
    assert results[0]["entry_id"] == entry_id
    assert results[0]["rank"] < 1e-6  # FakeEmbeddingProvider is deterministic -> exact-text query is a perfect match
    assert results[0]["session_title"] == "My Session"
    assert results[0]["source"] == "claude-code"


def test_search_entries_kinds_filter_restricts_to_given_kinds(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    conn = db.connect(tmp_path / "caca.db")
    session_id = _seed(conn)
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    results = search_entries(conn, ["sqlite-vec"], limit=5, kinds=("response",))

    assert len(results) == 1
    assert results[0]["kind"] == "response"
