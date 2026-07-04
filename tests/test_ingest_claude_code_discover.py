from pathlib import Path

from caca.ingest.claude_code import discover_sessions


def test_discover_sessions_finds_jsonl_files(tmp_path: Path):
    proj_a = tmp_path / "-srv-bv-dev-caca"
    proj_a.mkdir()
    (proj_a / "11111111-1111-1111-1111-111111111111.jsonl").write_text("{}\n")
    proj_b = tmp_path / "-home-bv-scripts"
    proj_b.mkdir()
    (proj_b / "22222222-2222-2222-2222-222222222222.jsonl").write_text("{}\n")
    (proj_b / "not-a-session.txt").write_text("ignore me")

    sessions = discover_sessions(tmp_path)

    assert len(sessions) == 2
    by_uuid = {s.session_uuid: s for s in sessions}
    assert "11111111-1111-1111-1111-111111111111" in by_uuid
    assert by_uuid["11111111-1111-1111-1111-111111111111"].project_slug == "-srv-bv-dev-caca"
    assert "22222222-2222-2222-2222-222222222222" in by_uuid


def test_discover_sessions_missing_root_returns_empty(tmp_path: Path):
    assert discover_sessions(tmp_path / "does-not-exist") == []
