"""Ingestion of local Claude Code session histories (`caca scan`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROJECTS_ROOT = Path.home() / ".claude" / "projects"


@dataclass
class DiscoveredSession:
    path: Path
    project_slug: str
    session_uuid: str


def discover_sessions(root: Path | None = None) -> list[DiscoveredSession]:
    """Enumerate Claude Code session jsonl files under `root` (~/.claude/projects by default)."""
    root = root if root is not None else DEFAULT_PROJECTS_ROOT
    if not root.is_dir():
        return []
    return [
        DiscoveredSession(path=path, project_slug=path.parent.name, session_uuid=path.stem)
        for path in sorted(root.glob("*/*.jsonl"))
    ]
