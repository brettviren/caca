from pathlib import Path

from click.testing import CliRunner

from caca.__main__ import main


def test_bare_invocation_shows_help():
    result = CliRunner().invoke(main, [])
    assert "caca - coding agent context assistant" in result.output


def test_top_level_help_flag():
    result = CliRunner().invoke(main, ["-h"])
    assert result.exit_code == 0
    assert "Usage: main" in result.output or "Usage:" in result.output


def test_subcommand_help_flags():
    for cmd in ("scan", "import", "search"):
        result = CliRunner().invoke(main, [cmd, "-h"])
        assert result.exit_code == 0
        assert "Usage:" in result.output


def test_import_and_search_require_args():
    for cmd in ("import", "search"):
        result = CliRunner().invoke(main, [cmd])
        assert "Usage:" in result.output


def test_state_option_overrides_default(tmp_path: Path, monkeypatch):
    captured = {}

    def fake_run_scan(db_path, dry_run):
        captured["db_path"] = db_path
        captured["dry_run"] = dry_run

    import caca.ingest.claude_code as cc

    monkeypatch.setattr(cc, "run_scan", fake_run_scan)
    result = CliRunner().invoke(main, ["-s", str(tmp_path), "scan"])
    assert result.exit_code == 0, result.output
    assert captured["db_path"] == tmp_path / "caca.db"


def test_search_end_to_end_through_cli(tmp_path: Path, monkeypatch):
    import caca.embeddings as embeddings_pkg
    from caca import db

    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id, title) VALUES (?, 'sess-1', 'S')", (source_id,))
    (session_id,) = conn.execute("SELECT id FROM sessions").fetchone()
    conn.execute(
        "INSERT INTO entries (session_id, source_seq, seq, kind, text) VALUES (?, 0, 0, 'prompt', 'sqlite-vec question')",
        (session_id,),
    )
    conn.commit()

    result = CliRunner().invoke(main, ["-s", str(tmp_path), "search", "sqlite-vec"])
    assert result.exit_code == 0, result.output
    assert "sqlite-vec question" in result.output


def test_search_dump_fields_prints_kinds_without_needing_terms(tmp_path: Path):
    from caca.db import ENTRY_KINDS

    result = CliRunner().invoke(main, ["-s", str(tmp_path), "search", "--dump-fields"])
    assert result.exit_code == 0, result.output
    for kind in ENTRY_KINDS:
        assert kind in result.output


def test_search_missing_terms_without_dump_fields_is_a_usage_error(tmp_path: Path):
    result = CliRunner().invoke(main, ["-s", str(tmp_path), "search", "-k"])
    assert result.exit_code != 0
    assert "Missing argument" in result.output


def test_search_invalid_field_is_rejected(tmp_path: Path):
    result = CliRunner().invoke(main, ["-s", str(tmp_path), "search", "-F", "not-a-real-kind", "hello"])
    assert result.exit_code != 0
    assert "not one of" in result.output.lower()


def test_search_field_option_filters_results_through_cli(tmp_path: Path, monkeypatch):
    import caca.embeddings as embeddings_pkg
    from caca import db

    monkeypatch.setattr(embeddings_pkg, "get_default_provider", lambda: None)
    conn = db.connect(tmp_path / "caca.db")
    source_id = db.get_or_create_source(conn, "claude-code")
    conn.execute("INSERT INTO sessions (source_id, external_id, title) VALUES (?, 'sess-1', 'S')", (source_id,))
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

    result = CliRunner().invoke(main, ["-s", str(tmp_path), "search", "-F", "response", "sqlite-vec"])
    assert result.exit_code == 0, result.output
    assert "sqlite-vec answer" in result.output
    assert "sqlite-vec question" not in result.output
