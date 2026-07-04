import json
import zipfile
from pathlib import Path

import caca.embeddings as embeddings_pkg
from caca.ingest import claude_ai as ca
from tests.helpers import FakeEmbeddingProvider


def _write_export(path: Path, conversation_uuid: str, text: str) -> None:
    conversation = {
        "uuid": conversation_uuid,
        "name": "Test",
        "summary": "",
        "created_at": "2026-07-04T00:00:00Z",
        "updated_at": "2026-07-04T00:00:00Z",
        "account": {"uuid": "acct-1"},
        "chat_messages": [
            {
                "uuid": "m1",
                "text": text,
                "content": [{"type": "text", "text": text}],
                "sender": "human",
                "created_at": "2026-07-04T00:00:00Z",
                "updated_at": "2026-07-04T00:00:00Z",
                "attachments": [],
                "files": [],
                "parent_message_uuid": "00000000-0000-4000-8000-000000000000",
            }
        ],
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("conversations.json", json.dumps([conversation]))


def test_run_import_dry_run_prints_summary_and_writes_nothing(tmp_path: Path, capsys):
    zip_path = tmp_path / "export.zip"
    _write_export(zip_path, "c1", "hello")

    summary = ca.run_import(tmp_path / "caca.db", [zip_path], dry_run=True)

    assert summary.total_new_entries == 1
    assert _entry_count(tmp_path / "caca.db") == 0
    out = capsys.readouterr().out
    assert "Would import 1 new entries" in out


def test_run_import_real_run_notes_skip_when_no_embedding_provider(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    zip_path = tmp_path / "export.zip"
    _write_export(zip_path, "c1", "hello")

    summary = ca.run_import(tmp_path / "caca.db", [zip_path], dry_run=False)

    assert summary.total_new_entries == 1
    assert _entry_count(tmp_path / "caca.db") == 1
    out = capsys.readouterr().out
    assert "Imported 1 new entries" in out
    assert "embedding refresh skipped" in out


def test_run_import_real_run_computes_embeddings_when_provider_available(tmp_path: Path, capsys, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    zip_path = tmp_path / "export.zip"
    _write_export(zip_path, "c1", "hello")

    ca.run_import(tmp_path / "caca.db", [zip_path], dry_run=False)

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
