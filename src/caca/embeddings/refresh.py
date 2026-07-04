"""Entry-level and session-roll-up embedding refresh routines.

Entries are insert-only/immutable once ingested, so an entry only ever needs
embedding once per model: refresh_entry_embeddings() skips any entry that
already has a fresh embedding_records row for the current model. The session
roll-up embedding is derived by mean-pooling that session's current
entry-level embeddings for the same model, which sidesteps ever needing to
chunk/embed a long concatenated session text.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass

from .. import db, vecstore
from .base import EmbeddingProvider

DEFAULT_MAX_CHUNK_CHARS = 8000
DEFAULT_BATCH_SIZE = 64


def text_digest(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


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


def _embed_text(provider: EmbeddingProvider, text: str, *, max_chunk_chars: int) -> list[float]:
    chunks = chunk_text(text, max_chunk_chars)
    vectors = provider.embed(chunks)
    return vectors[0] if len(vectors) == 1 else mean_pool(vectors)


@dataclass
class RefreshResult:
    entries_embedded: int = 0
    rollup_recomputed: bool = False


def refresh_entry_embeddings(
    conn: sqlite3.Connection,
    session_id: int,
    provider: EmbeddingProvider,
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Embed any of a session's entries not yet embedded for this model.

    Texts short enough to need no chunking are embedded in batched
    provider.embed() calls (bounded to `batch_size` texts each, sorted by
    length so a sub-batch isn't dragged down by padding to one outlier's
    length) rather than one call per entry -- with real models (e.g.
    fastembed) per-call overhead dominates at one-text-at-a-time scale, so
    batching is what makes embedding a whole session's backlog practical.

    Returns the number of entries (re)embedded.
    """
    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    candidates = [
        (row["id"], row["text"], text_digest(row["text"]))
        for row in db.entries_for_session(conn, session_id)
        if row["text"]
    ]
    candidates = [
        (entry_id, text, digest)
        for entry_id, text, digest in candidates
        if vecstore.is_stale(conn, "entry", entry_id, model_id, digest)
    ]
    if not candidates:
        return 0

    batchable = sorted((c for c in candidates if len(c[1]) <= max_chunk_chars), key=lambda c: len(c[1]))
    chunked = [c for c in candidates if len(c[1]) > max_chunk_chars]

    for start in range(0, len(batchable), batch_size):
        sub_batch = batchable[start : start + batch_size]
        vectors = provider.embed([text for _, text, _ in sub_batch])
        for (entry_id, _, digest), vector in zip(sub_batch, vectors, strict=True):
            vecstore.upsert_embedding(conn, "entry", entry_id, model_id, provider.dimension, vector, digest)

    for entry_id, text, digest in chunked:
        vector = _embed_text(provider, text, max_chunk_chars=max_chunk_chars)
        vecstore.upsert_embedding(conn, "entry", entry_id, model_id, provider.dimension, vector, digest)

    return len(candidates)


def refresh_session_rollup_embedding(
    conn: sqlite3.Connection, session_id: int, provider: EmbeddingProvider
) -> bool:
    """Derive the session roll-up embedding by mean-pooling its entry-level embeddings.

    Assumes refresh_entry_embeddings() has already been run for this
    session+model; any entry still missing an embedding is simply excluded
    from the pool rather than causing failure.
    """
    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    session = db.get_session(conn, session_id)
    content_digest = (session["content_digest"] if session else None) or ""
    if not vecstore.is_stale(conn, "session", session_id, model_id, content_digest):
        return False

    entry_ids = [row["id"] for row in db.entries_for_session(conn, session_id) if row["text"]]
    vectors_by_entry = vecstore.get_vectors(conn, "entry", model_id, entry_ids)
    vectors = [vectors_by_entry[entry_id] for entry_id in entry_ids if entry_id in vectors_by_entry]
    if not vectors:
        return False

    pooled = mean_pool(vectors)
    vecstore.upsert_embedding(conn, "session", session_id, model_id, provider.dimension, pooled, content_digest)
    return True


def refresh_session(
    conn: sqlite3.Connection,
    session_id: int,
    provider: EmbeddingProvider,
    *,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> RefreshResult:
    entries_embedded = refresh_entry_embeddings(conn, session_id, provider, max_chunk_chars=max_chunk_chars)
    rollup_recomputed = refresh_session_rollup_embedding(conn, session_id, provider)
    return RefreshResult(entries_embedded=entries_embedded, rollup_recomputed=rollup_recomputed)


def refresh_touched_sessions(conn: sqlite3.Connection, session_ids: set[int]) -> EmbeddingProvider | None:
    """Refresh entry + roll-up embeddings for touched sessions using the default provider.

    Returns None (nothing done) if no default provider is configured yet, so
    callers can decide whether to print a "skipped" note; otherwise returns
    the provider that was used.
    """
    from . import get_default_provider

    provider = get_default_provider()
    if provider is None:
        return None
    for session_id in session_ids:
        refresh_session(conn, session_id, provider)
    return provider
