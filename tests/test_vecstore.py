from pathlib import Path

from caca import db, vecstore


def _session(conn):
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    return session_id


def test_upsert_and_knn(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    vecstore.init_vec_store(conn, dimension=4)
    sid = _session(conn)

    vecstore.upsert_embedding(
        conn, sid, [1.0, 0.0, 0.0, 0.0], model_id="fake", content_digest="d1", computed_at="2026-07-04"
    )
    results = vecstore.knn(conn, [1.0, 0.0, 0.0, 0.0], limit=5)
    assert results[0]["session_id"] == sid
    assert results[0]["distance"] < 1e-6


def test_is_stale_tracks_content_digest(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    vecstore.init_vec_store(conn, dimension=4)
    sid = _session(conn)

    assert vecstore.is_stale(conn, sid, "d1") is True

    vecstore.upsert_embedding(
        conn, sid, [0.1, 0.2, 0.3, 0.4], model_id="fake", content_digest="d1", computed_at="2026-07-04"
    )
    assert vecstore.is_stale(conn, sid, "d1") is False
    assert vecstore.is_stale(conn, sid, "d2") is True


def test_upsert_overwrites_existing_vector(tmp_path: Path):
    conn = db.connect(tmp_path / "caca.db")
    vecstore.init_vec_store(conn, dimension=4)
    sid = _session(conn)

    vecstore.upsert_embedding(conn, sid, [1.0, 0.0, 0.0, 0.0], "fake", "d1", "t1")
    vecstore.upsert_embedding(conn, sid, [0.0, 1.0, 0.0, 0.0], "fake", "d2", "t2")

    count = conn.execute("SELECT COUNT(*) FROM session_embeddings").fetchone()[0]
    assert count == 1
    results = vecstore.knn(conn, [0.0, 1.0, 0.0, 0.0], limit=5)
    assert results[0]["session_id"] == sid
    assert results[0]["distance"] < 1e-6
