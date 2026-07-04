"""Output formatting for `caca search` results (-f/--format json|summary)."""

from __future__ import annotations

import json


def format_json(results: list[dict]) -> str:
    """Emit results as a JSON array, one object per match.

    Each object nests the entry's original source record (as ingested,
    e.g. a Claude Code content block or claude.ai content block) under
    "raw", alongside the session context needed to identify/locate it.
    """
    records = []
    for result in results:
        raw = json.loads(result["raw_json"]) if result["raw_json"] else None
        records.append(
            {
                "source": result["source"],
                "session_external_id": result["session_external_id"],
                "session_title": result["session_title"],
                "project_hint": result["project_hint"],
                "rank": result["rank"],
                "entry": {
                    "kind": result["kind"],
                    "role": result["role"],
                    "timestamp": result["timestamp"],
                    "text": result["text"],
                    "raw": raw,
                },
            }
        )
    return json.dumps(records, indent=2)


def format_summary(results: list[dict]) -> str:
    """Emit results as human-readable text, one match per block."""
    blocks = []
    for i, result in enumerate(results, start=1):
        header = " | ".join(
            str(part)
            for part in (
                result["source"],
                result["session_title"] or result["session_external_id"],
                result["timestamp"],
                result["kind"],
            )
            if part
        )
        blocks.append(f"[{i}] {header}\n{result['text'] or ''}")
    return "\n\n".join(blocks)


def format_results(results: list[dict], output_format: str) -> str:
    if output_format == "json":
        return format_json(results)
    if output_format == "summary":
        return format_summary(results)
    raise ValueError(f"unknown output format: {output_format}")
