"""Hybrid search: fuse keyword (FTS) and semantic (vector) entry rankings via RRF.

Used for `caca search`'s default mode (neither -k nor -s given), per decision
caca-6qu. Both underlying rankings are already entry-granular (see caca-rhz's
correction to also embed at entry scale, not just as a session roll-up), so
this is a direct Reciprocal Rank Fusion of two ranked entry-id lists -- no
session-to-entry projection is needed.
"""

from __future__ import annotations

import sqlite3

from . import keyword, semantic

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATE_POOL_SIZE = 50


def search_entries(
    conn: sqlite3.Connection,
    terms: tuple[str, ...] | list[str],
    limit: int = 10,
    *,
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE,
    rrf_k: int = DEFAULT_RRF_K,
    kinds: tuple[str, ...] | None = None,
) -> list[dict]:
    """Fuse keyword and semantic entry rankings via Reciprocal Rank Fusion.

    Each ranked list contributes 1/(rrf_k + rank) per entry (1-indexed rank
    within that list); an entry appearing in both lists sums both
    contributions. `candidate_pool_size` (>= limit) controls how many
    candidates are pulled from each underlying ranking before fusion. If
    semantic search returns nothing (e.g. no embedding provider configured),
    this degrades gracefully to a pure keyword ranking. `kinds`, if given,
    restricts matches to entries of those entries.kind values.
    """
    if not terms:
        return []
    pool_size = max(candidate_pool_size, limit)
    ranked_lists = [
        keyword.search_entries(conn, terms, limit=pool_size, kinds=kinds),
        semantic.search_entries(conn, terms, limit=pool_size, kinds=kinds),
    ]

    scores: dict[int, float] = {}
    rows: dict[int, dict] = {}
    for ranked_list in ranked_lists:
        for position, hit in enumerate(ranked_list, start=1):
            entry_id = hit["entry_id"]
            scores[entry_id] = scores.get(entry_id, 0.0) + 1.0 / (rrf_k + position)
            rows.setdefault(entry_id, hit)

    ranked_entry_ids = sorted(scores, key=lambda entry_id: scores[entry_id], reverse=True)[:limit]
    results = []
    for entry_id in ranked_entry_ids:
        result = dict(rows[entry_id])
        result["rank"] = scores[entry_id]
        results.append(result)
    return results
