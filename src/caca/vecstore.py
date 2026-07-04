"""sqlite-vec backed storage for per-session roll-up embeddings.

session_embeddings is a vec0 virtual table keyed by session_id, holding one
vector per session. embedding_meta records which model produced that vector
and the session content_digest it was computed from, so callers can tell
whether a stored embedding is stale relative to the session's current content.
"""

from __future__ import annotations

import sqlite3

import sqlite_vec

_META_SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_meta (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id),
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    computed_at TEXT NOT NULL,
    content_digest_at_compute TEXT NOT NULL
);
"""


def load_extension(conn: sqlite3.Connection) -> None:
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)


def init_vec_store(conn: sqlite3.Connection, dimension: int) -> None:
    load_extension(conn)
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS session_embeddings "
        f"USING vec0(session_id INTEGER PRIMARY KEY, embedding FLOAT[{dimension}])"
    )
    conn.executescript(_META_SCHEMA)
    conn.commit()


def is_stale(conn: sqlite3.Connection, session_id: int, content_digest: str) -> bool:
    row = conn.execute(
        "SELECT content_digest_at_compute FROM embedding_meta WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    return row is None or row[0] != content_digest


def upsert_embedding(
    conn: sqlite3.Connection,
    session_id: int,
    vector: list[float],
    model_id: str,
    content_digest: str,
    computed_at: str,
) -> None:
    conn.execute("DELETE FROM session_embeddings WHERE session_id = ?", (session_id,))
    conn.execute(
        "INSERT INTO session_embeddings (session_id, embedding) VALUES (?, ?)",
        (session_id, sqlite_vec.serialize_float32(vector)),
    )
    conn.execute(
        """
        INSERT INTO embedding_meta (session_id, model_id, dim, computed_at, content_digest_at_compute)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (session_id) DO UPDATE SET
            model_id = excluded.model_id,
            dim = excluded.dim,
            computed_at = excluded.computed_at,
            content_digest_at_compute = excluded.content_digest_at_compute
        """,
        (session_id, model_id, len(vector), computed_at, content_digest),
    )
    conn.commit()


def knn(conn: sqlite3.Connection, query_vector: list[float], limit: int = 10) -> list[sqlite3.Row]:
    """Return the nearest sessions to query_vector, closest first."""
    return conn.execute(
        """
        SELECT session_id, distance
        FROM session_embeddings
        WHERE embedding MATCH ?
        ORDER BY distance
        LIMIT ?
        """,
        (sqlite_vec.serialize_float32(query_vector), limit),
    ).fetchall()
