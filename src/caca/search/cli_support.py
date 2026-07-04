"""`caca search`'s command body: mode selection, execution, formatting, output."""

from __future__ import annotations

from pathlib import Path

from .. import db
from . import hybrid, output
from . import keyword as keyword_search
from . import semantic as semantic_search


def dump_fields() -> list[str]:
    """Print the entries.kind values indexed for FTS and entry-level embeddings."""
    print("\n".join(db.ENTRY_KINDS))
    return list(db.ENTRY_KINDS)


def run_search(
    db_path: Path,
    *,
    terms: tuple[str, ...],
    keyword: bool,
    semantic: bool,
    output_format: str,
    output_sink: str,
    count: int,
    fields: tuple[str, ...] = (),
) -> list[dict]:
    """Run keyword-only, semantic-only, or hybrid (default, or if both flags given) search."""
    conn = db.connect(db_path)
    pool_size = max(count, 10)
    kinds = fields or None

    if keyword and not semantic:
        results = keyword_search.search_entries(conn, terms, limit=pool_size, kinds=kinds)
    elif semantic and not keyword:
        results = semantic_search.search_entries(conn, terms, limit=pool_size, kinds=kinds)
    else:
        results = hybrid.search_entries(conn, terms, limit=pool_size, kinds=kinds)

    results = output.truncate(results, count)
    output.write_output(output.format_results(results, output_format), output_sink)
    return results
