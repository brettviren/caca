from pathlib import Path

from caca import bookmark, db, vecstore
from caca.embeddings import rollup
from tests.helpers import FakeEmbeddingProvider


def _session_with_entries(conn, texts):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    for seq, text in enumerate(texts):
        conn.execute(
            "INSERT INTO entries (session_id, seq, kind, text) VALUES (?, ?, 'prompt', ?)",
            (session_id, seq, text),
        )
    digest = bookmark.compute_digest(texts)
    bookmark.update_marker(conn, session_id, {"line": len(texts)}, digest)
    conn.commit()
    return session_id


def test_build_session_text_orders_by_seq(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["first", "second"])
    text = rollup.build_session_text(conn, session_id)
    assert text.index("first") < text.index("second")


def test_chunk_text_splits_long_text():
    chunks = rollup.chunk_text("a" * 25, max_chars=10)
    assert chunks == ["a" * 10, "a" * 10, "a" * 5]


def test_mean_pool_averages_elementwise():
    pooled = rollup.mean_pool([[1.0, 2.0], [3.0, 4.0]])
    assert pooled == [2.0, 3.0]


def test_refresh_computes_once_then_skips_when_unchanged(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello world"])
    provider = FakeEmbeddingProvider(dimension=8)

    assert rollup.refresh_session_embedding(conn, session_id, provider) is True
    assert rollup.refresh_session_embedding(conn, session_id, provider) is False

    hits = vecstore.knn(conn, provider.embed(["hello world"])[0], limit=5)
    assert hits[0]["session_id"] == session_id


def test_refresh_recomputes_after_content_changes(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello world"])
    provider = FakeEmbeddingProvider(dimension=8)
    rollup.refresh_session_embedding(conn, session_id, provider)

    conn.execute(
        "INSERT INTO entries (session_id, seq, kind, text) VALUES (?, 1, 'response', 'more content')",
        (session_id,),
    )
    new_digest = bookmark.compute_digest(["hello world", "more content"])
    bookmark.update_marker(conn, session_id, {"line": 2}, new_digest)
    conn.commit()

    assert rollup.refresh_session_embedding(conn, session_id, provider) is True
