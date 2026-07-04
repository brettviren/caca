"""Ingestion of local Claude Code session histories (`caca scan`)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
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


def read_lines(path: Path) -> list[str]:
    """Raw jsonl lines of a session file, one per record (append-only)."""
    return path.read_text().splitlines()


@dataclass
class ParsedEntry:
    external_uuid: str
    parent_uuid: str | None
    seq: int
    role: str | None
    kind: str
    timestamp: str | None
    text: str | None
    metadata: dict = field(default_factory=dict)
    raw_json: str = ""


@dataclass
class ParsedSession:
    title: str | None = None
    project_hint: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


def parse_lines(lines: list[str], start_index: int = 0) -> tuple[ParsedSession, list[ParsedEntry]]:
    """Parse jsonl lines into session metadata + normalized entries.

    `start_index` should be the position of `lines[0]` within the full file
    (nonzero when parsing only a newly-appended suffix), so synthesized
    external_uuid fallbacks stay stable across incremental scans.
    """
    session = ParsedSession()
    entries: list[ParsedEntry] = []
    for offset, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        entries.extend(_parse_record(record, start_index + offset))
        _update_session(session, record)
    return session, entries


def _update_session(session: ParsedSession, record: dict) -> None:
    if record.get("type") == "ai-title":
        session.title = record.get("aiTitle")
    cwd = record.get("cwd")
    if cwd and not session.project_hint:
        session.project_hint = cwd
    timestamp = record.get("timestamp")
    if timestamp:
        if session.created_at is None:
            session.created_at = timestamp
        session.updated_at = timestamp


def _parse_record(record: dict, line_index: int) -> list[ParsedEntry]:
    if record.get("type") in ("user", "assistant"):
        return _parse_message_record(record, line_index)
    return [_other_entry(record, line_index)]


def _parse_message_record(record: dict, line_index: int) -> list[ParsedEntry]:
    message = record.get("message", {})
    role = message.get("role")
    content = message.get("content")
    base_uuid = record.get("uuid") or f"line{line_index}"
    parent_uuid = record.get("parentUuid")
    timestamp = record.get("timestamp")
    metadata = {"isSidechain": record.get("isSidechain", False), "isMeta": record.get("isMeta", False)}

    if isinstance(content, str):
        kind = "prompt" if role == "user" else "response"
        return [
            ParsedEntry(
                external_uuid=base_uuid,
                parent_uuid=parent_uuid,
                seq=0,
                role=role,
                kind=kind,
                timestamp=timestamp,
                text=content,
                metadata=metadata,
                raw_json=json.dumps(record),
            )
        ]

    entries = []
    for seq, block in enumerate(content or []):
        entries.append(
            ParsedEntry(
                external_uuid=base_uuid,
                parent_uuid=parent_uuid,
                seq=seq,
                role=role,
                kind=_block_kind(block, role),
                timestamp=timestamp,
                text=_block_text(block),
                metadata=metadata,
                raw_json=json.dumps(block),
            )
        )
    return entries


_BLOCK_KIND_MAP = {"tool_use": "tool_use", "tool_result": "tool_result", "thinking": "thinking"}


def _block_kind(block: dict, role: str | None) -> str:
    btype = block.get("type")
    if btype == "text":
        return "prompt" if role == "user" else "response"
    return _BLOCK_KIND_MAP.get(btype, "other")


def _block_text(block: dict) -> str | None:
    btype = block.get("type")
    if btype == "text":
        return block.get("text")
    if btype == "thinking":
        return block.get("thinking")
    if btype == "tool_use":
        return f"{block.get('name')}({json.dumps(block.get('input', {}))})"
    if btype == "tool_result":
        content = block.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return None
    return None


def _other_entry(record: dict, line_index: int) -> ParsedEntry:
    rtype = record.get("type") or "unknown"
    uuid = record.get("uuid") or record.get("messageId") or f"line{line_index}"
    return ParsedEntry(
        external_uuid=uuid,
        parent_uuid=record.get("parentUuid"),
        seq=0,
        role=None,
        kind="other",
        timestamp=record.get("timestamp"),
        text=_other_text(record, rtype),
        metadata={"record_type": rtype},
        raw_json=json.dumps(record),
    )


def _other_text(record: dict, rtype: str) -> str | None:
    if rtype == "ai-title":
        return record.get("aiTitle")
    if rtype == "last-prompt":
        return record.get("lastPrompt")
    if rtype == "attachment":
        return json.dumps(record.get("attachment"))
    return None
