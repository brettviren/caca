from pathlib import Path

import caca.embeddings as embeddings_pkg
from caca import db
from caca.embeddings import refresh
from caca.search import hybrid
from tests.helpers import FakeEmbeddingProvider


def _seed(conn):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id, title) VALUES (?, 'sess-1', 'S')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    texts = [
        "how do I configure sqlite-vec for embeddings",
        "you can install sqlite-vec via pip",
        "completely unrelated text about gardening",
    ]
    for seq, text in enumerate(texts):
        conn.execute(
            "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, ?, 0, 'prompt', ?)",
            (session_id, seq, text),
        )
    conn.commit()
    return session_id, texts


def test_hybrid_degrades_to_keyword_only_without_embedding_provider(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)

    results = hybrid.search_entries(conn, ["sqlite-vec"])
    assert len(results) == 2
    assert all("sqlite-vec" in r["text"] for r in results)


def test_hybrid_returns_empty_for_empty_terms(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    _seed(conn)
    assert hybrid.search_entries(conn, []) == []


def test_hybrid_fuses_keyword_and_semantic_and_boosts_entries_in_both(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    conn = db.connect(tmp_path / "caca.db")
    session_id, texts = _seed(conn)
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    # Searching with the exact text of entry 0: it's a perfect semantic match
    # (FakeEmbeddingProvider is deterministic) *and* the only keyword phrase
    # match (as one quoted phrase, it doesn't match entries 1/2's differently
    # worded text), so RRF should rank it first thanks to scoring in both
    # lists while everything else only scores in the (hash-arbitrary)
    # semantic list.
    query_text = texts[0]
    results = hybrid.search_entries(conn, [query_text])

    assert len(results) == 3
    assert results[0]["text"] == texts[0]


def test_hybrid_respects_limit(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    conn = db.connect(tmp_path / "caca.db")
    session_id, _ = _seed(conn)
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    results = hybrid.search_entries(conn, ["sqlite-vec"], limit=1)
    assert len(results) == 1


def test_hybrid_kinds_filter_restricts_to_given_kinds(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    session_id, _ = _seed(conn)
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 3, 0, 'response', 'sqlite-vec response')",
        (session_id,),
    )
    conn.commit()

    results = hybrid.search_entries(conn, ["sqlite-vec"], kinds=("response",))

    assert all(r["kind"] == "response" for r in results)
    assert len(results) == 1
