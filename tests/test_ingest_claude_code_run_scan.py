import json
from pathlib import Path

import caca.embeddings as embeddings_pkg
from caca.ingest import claude_code as cc
from tests.helpers import FakeEmbeddingProvider


def _write_session(root: Path, project: str, uuid: str, records: list[dict]) -> Path:
    proj_dir = root / project
    proj_dir.mkdir(parents=True, exist_ok=True)
    path = proj_dir / f"{uuid}.jsonl"
    with path.open("a") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    return path


def _msg(uuid: str, role: str, text: str) -> dict:
    return {
        "type": role,
        "uuid": uuid,
        "timestamp": "2026-07-04T00:00:00Z",
        "message": {"role": role, "content": text},
    }


def test_run_scan_dry_run_prints_summary_and_writes_nothing(tmp_path: Path, capsys):
    projects_root = tmp_path / "projects"
    _write_session(projects_root, "-srv-bv-dev-caca", "s1", [_msg("u1", "user", "hello")])

    summary = cc.run_scan(tmp_path / "caca.db", dry_run=True, root=projects_root)

    assert summary.total_new_entries == 1
    assert _entry_count(tmp_path / "caca.db") == 0
    out = capsys.readouterr().out
    assert "Would ingest 1 new entries" in out


def test_run_scan_real_run_notes_skip_when_no_embedding_provider(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    projects_root = tmp_path / "projects"
    _write_session(projects_root, "-srv-bv-dev-caca", "s1", [_msg("u1", "user", "hello")])

    summary = cc.run_scan(tmp_path / "caca.db", dry_run=False, root=projects_root)

    assert summary.total_new_entries == 1
    assert _entry_count(tmp_path / "caca.db") == 1
    out = capsys.readouterr().out
    assert "Ingested 1 new entries" in out
    assert "embedding refresh skipped" in out


def test_run_scan_real_run_computes_embeddings_when_provider_available(tmp_path: Path, capsys, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    projects_root = tmp_path / "projects"
    _write_session(projects_root, "-srv-bv-dev-caca", "s1", [_msg("u1", "user", "hello")])

    cc.run_scan(tmp_path / "caca.db", dry_run=False, root=projects_root)

    from caca import db, vecstore

    conn = db.connect(tmp_path / "caca.db")
    model_id = vecstore.get_or_create_model(conn, provider.library, provider.model_name, provider.dimension)
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    assert vecstore.get_vectors(conn, "session", model_id, [session_id])
    out = capsys.readouterr().out
    assert "embedding refresh skipped" not in out


def _entry_count(db_path: Path) -> int:
    from caca import db

    conn = db.connect(db_path)
    return conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
