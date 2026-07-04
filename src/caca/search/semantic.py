"""Semantic (vector similarity) search for `caca search -s/--semantic`."""

from __future__ import annotations

import sqlite3

from .. import embeddings, vecstore
from .common import with_session_context

# sqlite-vec's vec0 KNN has no native support for filtering by an arbitrary
# column (like entries.kind) alongside MATCH, so when a kind filter is given
# we overfetch a larger candidate pool from the unfiltered KNN scan and then
# filter/truncate in Python. Generous enough that a filter for an uncommon
# kind still has a real pool of candidates to search within.
KIND_FILTER_OVERFETCH = 20


def search_entries(
    conn: sqlite3.Connection,
    terms: tuple[str, ...] | list[str],
    limit: int = 10,
    kinds: tuple[str, ...] | None = None,
) -> list[dict]:
    """Semantic-search entries via the default embedding provider, closest match first.

    Returns an empty list (rather than raising) if no embedding provider is
    configured, so callers can fall back to keyword-only results. `kinds`, if
    given, restricts matches to entries of those entries.kind values.
    """
    if not terms:
        return []
    provider = embeddings.get_default_provider()
    if provider is None:
        return []

    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    query_vector = provider.embed([" ".join(terms)])[0]
    fetch_limit = limit * KIND_FILTER_OVERFETCH if kinds else limit
    hits = vecstore.knn(conn, "entry", model_id, query_vector, limit=fetch_limit)

    results = []
    for hit in hits:
        row = conn.execute("SELECT * FROM entries WHERE id = ?", (hit["target_id"],)).fetchone()
        if row is None:
            continue
        if kinds and row["kind"] not in kinds:
            continue
        results.append(with_session_context(conn, row, hit["distance"]))
        if len(results) >= limit:
            break
    return results
