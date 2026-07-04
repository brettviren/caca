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


def test_state_option_overrides_default(tmp_path: Path):
    captured = {}

    def fake_run_scan(db_path, dry_run):
        captured["db_path"] = db_path
        captured["dry_run"] = dry_run

    import caca.ingest.claude_code as cc

    cc.run_scan = fake_run_scan  # monkeypatch-lite, module already imported lazily
    result = CliRunner().invoke(main, ["-s", str(tmp_path), "scan"])
    assert result.exit_code == 0, result.output
    assert captured["db_path"] == tmp_path / "caca.db"
