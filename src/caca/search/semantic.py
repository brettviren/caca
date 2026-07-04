"""Semantic (vector similarity) search for `caca search -s/--semantic`."""

from __future__ import annotations

import sqlite3

from .. import embeddings, vecstore
from .common import with_session_context


def search_entries(
    conn: sqlite3.Connection, terms: tuple[str, ...] | list[str], limit: int = 10
) -> list[dict]:
    """Semantic-search entries via the default embedding provider, closest match first.

    Returns an empty list (rather than raising) if no embedding provider is
    configured, so callers can fall back to keyword-only results.
    """
    if not terms:
        return []
    provider = embeddings.get_default_provider()
    if provider is None:
        return []

    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    query_vector = provider.embed([" ".join(terms)])[0]
    hits = vecstore.knn(conn, "entry", model_id, query_vector, limit=limit)

    results = []
    for hit in hits:
        row = conn.execute("SELECT * FROM entries WHERE id = ?", (hit["target_id"],)).fetchone()
        if row is None:
            continue
        results.append(with_session_context(conn, row, hit["distance"]))
    return results
