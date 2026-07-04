"""Multi-model embedding vector storage via sqlite-vec.

Supports carrying more than one embedding per source text -- e.g. while
migrating from one embedding library/model to another -- for both
fine-grained entry-level embeddings and per-session roll-up embeddings.
Every stored vector is tied to a row in `embedding_models` recording exactly
which library+model produced it, since different models' vectors are not
comparable and a query must be re-embedded with the *same* model it is being
matched against.

sqlite-vec's vec0 virtual tables require one fixed dimension per table, so
each (target_type, model) pairing gets its own vec0 table, created lazily on
first use and named `vec_<target_type>_<model_id>`. `embedding_records.id`
is the shared rowid space between a vec0 table and its metadata row.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

import sqlite_vec

_REGISTRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_models (
    id INTEGER PRIMARY KEY,
    library TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    registered_at TEXT NOT NULL,
    UNIQUE (library, model_name)
);

CREATE TABLE IF NOT EXISTS embedding_records (
    id INTEGER PRIMARY KEY,
    target_type TEXT NOT NULL CHECK (target_type IN ('entry', 'session')),
    target_id INTEGER NOT NULL,
    model_id INTEGER NOT NULL REFERENCES embedding_models(id),
    content_digest TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    UNIQUE (target_type, target_id, model_id)
);

CREATE INDEX IF NOT EXISTS idx_embedding_records_target ON embedding_records(target_type, target_id);
"""


def load_extension(conn: sqlite3.Connection) -> None:
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)


def init_registry(conn: sqlite3.Connection) -> None:
    """Create the (dimension-agnostic) model registry and embedding metadata tables."""
    load_extension(conn)
    conn.executescript(_REGISTRY_SCHEMA)
    conn.commit()


def get_or_create_model(conn: sqlite3.Connection, library: str, model_name: str, dimension: int) -> int:
    conn.execute(
        "INSERT OR IGNORE INTO embedding_models (library, model_name, dimension, registered_at) VALUES (?, ?, ?, ?)",
        (library, model_name, dimension, datetime.now(UTC).isoformat()),
    )
    row = conn.execute(
        "SELECT id, dimension FROM embedding_models WHERE library = ? AND model_name = ?",
        (library, model_name),
    ).fetchone()
    if row["dimension"] != dimension:
        raise ValueError(
            f"embedding model {library}/{model_name} was previously registered with "
            f"dimension {row['dimension']}, but the provider now reports dimension {dimension}"
        )
    conn.commit()
    return row["id"]


def _vec_table_name(target_type: str, model_id: int) -> str:
    return f"vec_{target_type}_{model_id}"


def _ensure_vec_table(conn: sqlite3.Connection, target_type: str, model_id: int, dimension: int) -> str:
    table = _vec_table_name(target_type, model_id)
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0(embedding FLOAT[{dimension}])")
    return table


def get_content_digest(
    conn: sqlite3.Connection, target_type: str, target_id: int, model_id: int
) -> str | None:
    row = conn.execute(
        "SELECT content_digest FROM embedding_records WHERE target_type = ? AND target_id = ? AND model_id = ?",
        (target_type, target_id, model_id),
    ).fetchone()
    return row[0] if row else None


def is_stale(
    conn: sqlite3.Connection, target_type: str, target_id: int, model_id: int, content_digest: str
) -> bool:
    return get_content_digest(conn, target_type, target_id, model_id) != content_digest


def upsert_embedding(
    conn: sqlite3.Connection,
    target_type: str,
    target_id: int,
    model_id: int,
    dimension: int,
    vector: list[float],
    content_digest: str,
    computed_at: str | None = None,
) -> None:
    computed_at = computed_at or datetime.now(UTC).isoformat()
    table = _ensure_vec_table(conn, target_type, model_id, dimension)
    existing = conn.execute(
        "SELECT id FROM embedding_records WHERE target_type = ? AND target_id = ? AND model_id = ?",
        (target_type, target_id, model_id),
    ).fetchone()
    if existing:
        record_id = existing[0]
        conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (record_id,))
        conn.execute(
            "UPDATE embedding_records SET content_digest = ?, computed_at = ? WHERE id = ?",
            (content_digest, computed_at, record_id),
        )
    else:
        cursor = conn.execute(
            """
            INSERT INTO embedding_records (target_type, target_id, model_id, content_digest, computed_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (target_type, target_id, model_id, content_digest, computed_at),
        )
        record_id = cursor.lastrowid
    conn.execute(
        f"INSERT INTO {table} (rowid, embedding) VALUES (?, ?)",
        (record_id, sqlite_vec.serialize_float32(vector)),
    )
    conn.commit()


def get_vectors(
    conn: sqlite3.Connection, target_type: str, model_id: int, target_ids: list[int]
) -> dict[int, list[float]]:
    """Fetch stored vectors for the given target_ids (of target_type, model_id), keyed by target_id."""
    if not target_ids:
        return {}
    table = _vec_table_name(target_type, model_id)
    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    if not table_exists:
        return {}
    placeholders = ",".join("?" for _ in target_ids)
    rows = conn.execute(
        f"""
        SELECT embedding_records.target_id AS target_id, vec_to_json({table}.embedding) AS vec_json
        FROM {table}
        JOIN embedding_records ON embedding_records.id = {table}.rowid
        WHERE embedding_records.target_type = ?
          AND embedding_records.model_id = ?
          AND embedding_records.target_id IN ({placeholders})
        """,
        [target_type, model_id, *target_ids],
    ).fetchall()
    return {row["target_id"]: json.loads(row["vec_json"]) for row in rows}


def knn(
    conn: sqlite3.Connection,
    target_type: str,
    model_id: int,
    query_vector: list[float],
    limit: int = 10,
) -> list[sqlite3.Row]:
    """Nearest `target_id`s (of the given target_type and model) to query_vector, closest first."""
    table = _vec_table_name(target_type, model_id)
    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    if not table_exists:
        return []
    # sqlite-vec requires the KNN table's own LIMIT to be directly visible to
    # it, which isn't the case once wrapped in a join -- so the KNN scan runs
    # in its own subquery first, and the join to fetch target_id happens on
    # that already-limited result.
    return conn.execute(
        f"""
        SELECT embedding_records.target_id AS target_id, knn.distance AS distance
        FROM (
            SELECT rowid, distance FROM {table} WHERE embedding MATCH ? ORDER BY distance LIMIT ?
        ) AS knn
        JOIN embedding_records ON embedding_records.id = knn.rowid
        ORDER BY knn.distance
        """,
        (sqlite_vec.serialize_float32(query_vector), limit),
    ).fetchall()
