import json
from pathlib import Path

import caca.embeddings as embeddings_pkg
from caca import db
from caca.search.cli_support import dump_fields, run_search
from tests.helpers import FakeEmbeddingProvider


def _seed(tmp_path: Path) -> Path:
    db_path = tmp_path / "caca.db"
    conn = db.connect(db_path)
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id, title) VALUES (?, 'sess-1', 'S')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text, raw_json) VALUES (?, 0, 0, 'prompt', ?, ?)",
        (session_id, "how do I configure sqlite-vec", json.dumps({"type": "text", "text": "how do I configure sqlite-vec"})),
    )
    conn.commit()
    return db_path


def test_run_search_keyword_only(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    db_path = _seed(tmp_path)

    results = run_search(
        db_path, terms=["sqlite-vec"], keyword=True, semantic=False,
        output_format="summary", output_sink="-", count=5,
    )
    assert len(results) == 1
    assert "sqlite-vec" in capsys.readouterr().out


def test_run_search_default_hybrid_mode(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    db_path = _seed(tmp_path)

    results = run_search(
        db_path, terms=["sqlite-vec"], keyword=False, semantic=False,
        output_format="summary", output_sink="-", count=5,
    )
    assert len(results) == 1


def test_run_search_semantic_only_with_provider(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider(dimension=8)
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: provider)
    db_path = _seed(tmp_path)
    conn = db.connect(db_path)
    from caca.embeddings import refresh

    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    refresh.refresh_entry_embeddings(conn, session_id, provider)

    results = run_search(
        db_path, terms=["how do I configure sqlite-vec"], keyword=False, semantic=True,
        output_format="summary", output_sink="-", count=5,
    )
    assert len(results) == 1


def test_run_search_json_format_writes_to_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    db_path = _seed(tmp_path)
    out_path = tmp_path / "out.json"

    run_search(
        db_path, terms=["sqlite-vec"], keyword=True, semantic=False,
        output_format="json", output_sink=str(out_path), count=5,
    )

    parsed = json.loads(out_path.read_text())
    assert len(parsed) == 1
    assert parsed[0]["entry"]["raw"] == {"type": "text", "text": "how do I configure sqlite-vec"}


def test_run_search_count_limits_results(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    db_path = tmp_path / "caca.db"
    conn = db.connect(db_path)
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    for seq in range(3):
        conn.execute(
            "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, ?, 0, 'prompt', 'sqlite-vec question')",
            (session_id, seq),
        )
    conn.commit()

    results = run_search(
        db_path, terms=["sqlite-vec"], keyword=True, semantic=False,
        output_format="summary", output_sink="-", count=1,
    )
    assert len(results) == 1


def test_dump_fields_prints_and_returns_entry_kinds(capsys):
    from caca import db as db_module

    fields = dump_fields()
    assert fields == list(db_module.ENTRY_KINDS)
    out = capsys.readouterr().out
    for kind in db_module.ENTRY_KINDS:
        assert kind in out


def test_run_search_fields_restricts_to_given_kind(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    db_path = tmp_path / "caca.db"
    conn = db.connect(db_path)
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id) VALUES (?, 'sess-1')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 0, 0, 'prompt', 'sqlite-vec question')",
        (session_id,),
    )
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 1, 0, 'response', 'sqlite-vec answer')",
        (session_id,),
    )
    conn.commit()

    results = run_search(
        db_path, terms=["sqlite-vec"], keyword=True, semantic=False,
        output_format="summary", output_sink="-", count=5, fields=("response",),
    )
    assert len(results) == 1
    assert results[0]["kind"] == "response"
