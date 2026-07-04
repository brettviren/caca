from pathlib import Path

from caca import db, vecstore


def _session(conn):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    return session_id


def test_get_or_create_model_is_idempotent(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    id1 = vecstore.get_or_create_model(conn, "fastembed", "bge-small-en-v1.5", 384)
    id2 = vecstore.get_or_create_model(conn, "fastembed", "bge-small-en-v1.5", 384)
    assert id1 == id2


def test_get_or_create_model_rejects_dimension_mismatch(tmp_path: Path):
    import pytest

    conn = db.connect(tmp_path / "caca.db")
    vecstore.get_or_create_model(conn, "fastembed", "bge-small-en-v1.5", 384)
    with pytest.raises(ValueError):
        vecstore.get_or_create_model(conn, "fastembed", "bge-small-en-v1.5", 768)


def test_upsert_and_knn_for_entry_target(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    model_id = vecstore.get_or_create_model(conn, "fake", "m1", 4)

    vecstore.upsert_embedding(conn, "entry", 101, model_id, 4, [1.0, 0.0, 0.0, 0.0], "d1")
    vecstore.upsert_embedding(conn, "entry", 102, model_id, 4, [0.0, 1.0, 0.0, 0.0], "d2")

    results = vecstore.knn(conn, "entry", model_id, [1.0, 0.0, 0.0, 0.0], limit=5)
    assert results[0]["target_id"] == 101
    assert results[0]["distance"] < 1e-6


def test_entry_and_session_targets_are_independent(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    model_id = vecstore.get_or_create_model(conn, "fake", "m1", 4)

    vecstore.upsert_embedding(conn, "entry", 1, model_id, 4, [1.0, 0.0, 0.0, 0.0], "d1")
    vecstore.upsert_embedding(conn, "session", 1, model_id, 4, [0.0, 1.0, 0.0, 0.0], "d2")

    entry_hits = vecstore.knn(conn, "entry", model_id, [1.0, 0.0, 0.0, 0.0], limit=5)
    session_hits = vecstore.knn(conn, "session", model_id, [1.0, 0.0, 0.0, 0.0], limit=5)
    assert [h["target_id"] for h in entry_hits] == [1]
    assert [h["target_id"] for h in session_hits] == [1]  # nearest session by that (different) vector


def test_is_stale_tracks_content_digest_per_model(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    model_a = vecstore.get_or_create_model(conn, "fake", "a", 4)
    model_b = vecstore.get_or_create_model(conn, "fake", "b", 4)

    assert vecstore.is_stale(conn, "entry", 1, model_a, "d1") is True

    vecstore.upsert_embedding(conn, "entry", 1, model_a, 4, [1.0, 0.0, 0.0, 0.0], "d1")
    assert vecstore.is_stale(conn, "entry", 1, model_a, "d1") is False
    assert vecstore.is_stale(conn, "entry", 1, model_a, "d2") is True
    # a different model has no embedding yet for the same entry -- independent staleness
    assert vecstore.is_stale(conn, "entry", 1, model_b, "d1") is True


def test_upsert_overwrites_existing_vector_for_same_target_and_model(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    model_id = vecstore.get_or_create_model(conn, "fake", "m1", 4)

    vecstore.upsert_embedding(conn, "entry", 1, model_id, 4, [1.0, 0.0, 0.0, 0.0], "d1")
    vecstore.upsert_embedding(conn, "entry", 1, model_id, 4, [0.0, 1.0, 0.0, 0.0], "d2")

    count = conn.execute(f"SELECT COUNT(*) FROM {vecstore._vec_table_name('entry', model_id)}").fetchone()[0]
    assert count == 1
    results = vecstore.knn(conn, "entry", model_id, [0.0, 1.0, 0.0, 0.0], limit=5)
    assert results[0]["target_id"] == 1
    assert results[0]["distance"] < 1e-6


def test_multiple_models_can_coexist_for_the_same_target(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    model_a = vecstore.get_or_create_model(conn, "fake", "a", 4)
    model_b = vecstore.get_or_create_model(conn, "fake", "b", 6)

    vecstore.upsert_embedding(conn, "entry", 1, model_a, 4, [1.0, 0.0, 0.0, 0.0], "d1")
    vecstore.upsert_embedding(conn, "entry", 1, model_b, 6, [0.0] * 6, "d1")

    assert vecstore.knn(conn, "entry", model_a, [1.0, 0.0, 0.0, 0.0], limit=5)[0]["target_id"] == 1
    assert vecstore.knn(conn, "entry", model_b, [0.0] * 6, limit=5)[0]["target_id"] == 1


def test_get_vectors_returns_decoded_floats_keyed_by_target_id(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    model_id = vecstore.get_or_create_model(conn, "fake", "m1", 3)
    vecstore.upsert_embedding(conn, "entry", 5, model_id, 3, [1.5, 2.5, 3.5], "d1")
    vecstore.upsert_embedding(conn, "entry", 6, model_id, 3, [4.0, 5.0, 6.0], "d1")

    vectors = vecstore.get_vectors(conn, "entry", model_id, [5, 6, 999])

    assert set(vectors.keys()) == {5, 6}
    assert vectors[5] == [1.5, 2.5, 3.5]
    assert vectors[6] == [4.0, 5.0, 6.0]


def test_knn_returns_empty_when_table_does_not_exist_yet(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    assert vecstore.knn(conn, "entry", 999, [1.0, 2.0], limit=5) == []


def test_get_vectors_returns_empty_when_table_does_not_exist_yet(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    assert vecstore.get_vectors(conn, "entry", 999, [1, 2]) == {}
