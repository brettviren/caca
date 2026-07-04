"""Per-session roll-up embedding: text building + staleness-aware refresh.

The roll-up embedding is the single per-session vector the spec calls for
(as opposed to FTS, which indexes individual entries). Long sessions are
chunked to fit within a provider's input limits and the chunk embeddings are
mean-pooled into one vector per session.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from .. import vecstore
from .base import EmbeddingProvider

DEFAULT_MAX_CHUNK_CHARS = 8000


def build_session_text(conn: sqlite3.Connection, session_id: int) -> str:
    # `seq` only disambiguates content blocks *within* one message/record and
    # resets to 0 for the next one, so it is not a valid whole-session
    # ordering; `id` (insertion order) is, since entries are always inserted
    # in chronological order by both scan and import.
    rows = conn.execute(
        "SELECT kind, text FROM entries WHERE session_id = ? ORDER BY id", (session_id,)
    ).fetchall()
    return "\n\n".join(f"[{row['kind']}] {row['text']}" for row in rows if row["text"])


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[str]:
    if not text:
        return [""]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def mean_pool(vectors: list[list[float]]) -> list[float]:
    dimension = len(vectors[0])
    sums = [0.0] * dimension
    for vector in vectors:
        for i, value in enumerate(vector):
            sums[i] += value
    return [total / len(vectors) for total in sums]


def refresh_session_embedding(
    conn: sqlite3.Connection,
    session_id: int,
    provider: EmbeddingProvider,
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> bool:
    """Recompute and store the session's roll-up embedding if its content changed.

    Returns True if an embedding was (re)computed, False if the existing one
    was already up to date.
    """
    vecstore.init_vec_store(conn, provider.dimension)
    row = conn.execute("SELECT content_digest FROM sessions WHERE id = ?", (session_id,)).fetchone()
    content_digest = row["content_digest"] or ""
    if not vecstore.is_stale(conn, session_id, content_digest):
        return False

    text = build_session_text(conn, session_id)
    chunks = chunk_text(text, max_chunk_chars)
    vectors = provider.embed(chunks)
    pooled = mean_pool(vectors)

    vecstore.upsert_embedding(
        conn,
        session_id,
        pooled,
        model_id=provider.model_id,
        content_digest=content_digest,
        computed_at=datetime.now(UTC).isoformat(),
    )
    return True
