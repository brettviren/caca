from pathlib import Path

from caca import bookmark, db, vecstore
from caca.embeddings import refresh
from tests.helpers import FakeEmbeddingProvider


def _session_with_entries(conn, texts):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    for seq, text in enumerate(texts):
        conn.execute(
            "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, ?, 0, 'prompt', ?)",
            (session_id, seq, text),
        )
    digest = bookmark.compute_digest(texts)
    bookmark.update_marker(conn, session_id, {"line": len(texts)}, digest)
    conn.commit()
    return session_id


def test_chunk_text_splits_long_text():
    assert refresh.chunk_text("a" * 25, max_chars=10) == ["a" * 10, "a" * 10, "a" * 5]


def test_mean_pool_averages_elementwise():
    assert refresh.mean_pool([[1.0, 2.0], [3.0, 4.0]]) == [2.0, 3.0]


def test_refresh_entry_embeddings_embeds_each_entry_once(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello", "world"])
    provider = FakeEmbeddingProvider(dimension=8)

    count = refresh.refresh_entry_embeddings(conn, session_id, provider)
    assert count == 2

    # entries are immutable, so a second call embeds nothing new
    assert refresh.refresh_entry_embeddings(conn, session_id, provider) == 0

    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    entry_ids = [row["id"] for row in db.entries_for_session(conn, session_id)]
    vectors = vecstore.get_vectors(conn, "entry", model_id, entry_ids)
    assert len(vectors) == 2


def test_refresh_entry_embeddings_only_embeds_new_entries_on_append(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello"])
    provider = FakeEmbeddingProvider(dimension=8)
    assert refresh.refresh_entry_embeddings(conn, session_id, provider) == 1

    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 1, 0, 'response', 'more')",
        (session_id,),
    )
    conn.commit()
    assert refresh.refresh_entry_embeddings(conn, session_id, provider) == 1


def test_refresh_session_rollup_is_mean_of_entry_vectors(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello", "world"])
    provider = FakeEmbeddingProvider(dimension=8)
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    assert refresh.refresh_session_rollup_embedding(conn, session_id, provider) is True

    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    entry_ids = [row["id"] for row in db.entries_for_session(conn, session_id)]
    entry_vectors = vecstore.get_vectors(conn, "entry", model_id, entry_ids)
    expected = refresh.mean_pool(list(entry_vectors.values()))
    session_vector = vecstore.get_vectors(conn, "session", model_id, [session_id])[session_id]
    import pytest

    assert session_vector == pytest.approx(expected, rel=1e-4)


def test_refresh_session_rollup_skips_when_content_digest_unchanged(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello"])
    provider = FakeEmbeddingProvider(dimension=8)
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    assert refresh.refresh_session_rollup_embedding(conn, session_id, provider) is True
    assert refresh.refresh_session_rollup_embedding(conn, session_id, provider) is False


def test_refresh_session_rollup_recomputes_after_new_entries(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello"])
    provider = FakeEmbeddingProvider(dimension=8)
    refresh.refresh_entry_embeddings(conn, session_id, provider)
    refresh.refresh_session_rollup_embedding(conn, session_id, provider)

    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 1, 0, 'response', 'more')",
        (session_id,),
    )
    new_digest = bookmark.compute_digest(["hello", "more"])
    bookmark.update_marker(conn, session_id, {"line": 2}, new_digest)
    conn.commit()

    refresh.refresh_entry_embeddings(conn, session_id, provider)
    assert refresh.refresh_session_rollup_embedding(conn, session_id, provider) is True


def test_refresh_session_does_both_steps(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello", "world"])
    provider = FakeEmbeddingProvider(dimension=8)

    result = refresh.refresh_session(conn, session_id, provider)
    assert result.entries_embedded == 2
    assert result.rollup_recomputed is True


def test_multiple_models_can_coexist_after_migration(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello"])
    old_provider = FakeEmbeddingProvider(dimension=8, model_name="old-model")
    new_provider = FakeEmbeddingProvider(dimension=16, model_name="new-model")

    refresh.refresh_session(conn, session_id, old_provider)
    refresh.refresh_session(conn, session_id, new_provider)

    old_model_id = vecstore.get_or_create_model(conn, "fake", "old-model", 8)
    new_model_id = vecstore.get_or_create_model(conn, "fake", "new-model", 16)
    entry_id = db.entries_for_session(conn, session_id)[0]["id"]

    assert not vecstore.is_stale(conn, "entry", entry_id, old_model_id, refresh.text_digest("hello"))
    assert not vecstore.is_stale(conn, "entry", entry_id, new_model_id, refresh.text_digest("hello"))


def test_refresh_touched_sessions_returns_none_without_default_provider(tmp_path: Path, monkeypatch):
    import caca.embeddings as embeddings_pkg

    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello"])
    assert refresh.refresh_touched_sessions(conn, {session_id}) is None


def test_refresh_touched_sessions_uses_default_provider_when_available(tmp_path: Path, monkeypatch):
    import caca.embeddings as embeddings_pkg

    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    conn = db.connect(tmp_path / "caca.db")
    session_id = _session_with_entries(conn, ["hello"])

    assert refresh.refresh_touched_sessions(conn, {session_id}) is provider

    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    assert vecstore.get_vectors(conn, "session", model_id, [session_id])
