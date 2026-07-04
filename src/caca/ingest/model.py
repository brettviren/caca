"""Normalized parse-result types shared by every ingestion source."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ParsedEntry:
    source_seq: int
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
