"""caca CLI: click command definitions.

Command bodies stay thin; real logic lives in caca.db, caca.ingest, and
caca.search.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import click

from . import state as state_mod
from .db import ENTRY_KINDS

CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


@dataclass
class CacaContext:
    state_dir: Path

    @property
    def db_path(self) -> Path:
        return state_mod.db_path(self.state_dir)


@click.group(context_settings=CONTEXT_SETTINGS, no_args_is_help=True)
@click.option(
    "-s",
    "--state",
    "state_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory holding caca.db (default: XDG state dir for caca).",
)
@click.pass_context
def main(ctx: click.Context, state_dir: Path | None) -> None:
    """caca - coding agent context assistant."""
    ctx.obj = CacaContext(state_dir=state_mod.resolve_state_dir(state_dir))


@main.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-n",
    "--dry-run",
    is_flag=True,
    help="Print a summary of what would be ingested without updating the database.",
)
@click.pass_obj
def scan(cctx: CacaContext, dry_run: bool) -> None:
    """Scan local Claude Code session histories for new/updated content."""
    from .ingest.claude_code import run_scan

    run_scan(cctx.db_path, dry_run=dry_run)


@main.command("import", context_settings=CONTEXT_SETTINGS, no_args_is_help=True)
@click.argument("zip_files", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "-n",
    "--dry-run",
    is_flag=True,
    help="Print a summary of what would be imported without updating the database.",
)
@click.pass_obj
def import_(cctx: CacaContext, zip_files: tuple[Path, ...], dry_run: bool) -> None:
    """Import session histories from claude.ai data-export zip files."""
    from .ingest.claude_ai import run_import

    run_import(cctx.db_path, zip_files, dry_run=dry_run)


@main.command(context_settings=CONTEXT_SETTINGS, no_args_is_help=True)
@click.argument("terms", nargs=-1, required=False)
@click.option("-k", "--keyword", is_flag=True, help="Keyword (full-text) search only.")
@click.option("-s", "--semantic", is_flag=True, help="Semantic (vector similarity) search only.")
@click.option(
    "-F",
    "--field",
    "fields",
    multiple=True,
    type=click.Choice(ENTRY_KINDS),
    help="Limit matches to this entry kind (repeatable). See --dump-fields for the list.",
)
@click.option(
    "--dump-fields",
    is_flag=True,
    help="Print the entry kinds indexed for FTS/semantic search (usable with -F) and exit.",
)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["json", "summary"]),
    default="summary",
    help="Output format (default: summary).",
)
@click.option(
    "-o",
    "--output",
    "output_sink",
    default="-",
    help="Output sink: '-' for stdout (default) or a file path.",
)
@click.option("-c", "--count", default=1, show_default=True, help="Number of results to emit.")
@click.pass_context
def search(
    ctx: click.Context,
    terms: tuple[str, ...],
    keyword: bool,
    semantic: bool,
    fields: tuple[str, ...],
    dump_fields: bool,
    output_format: str,
    output_sink: str,
    count: int,
) -> None:
    """Search session history by keyword and/or semantic similarity."""
    from .search.cli_support import dump_fields as dump_fields_fn
    from .search.cli_support import run_search

    if dump_fields:
        dump_fields_fn()
        return
    if not terms:
        raise click.UsageError("Missing argument 'TERMS...'", ctx=ctx)

    run_search(
        ctx.obj.db_path,
        terms=terms,
        keyword=keyword,
        semantic=semantic,
        fields=fields,
        output_format=output_format,
        output_sink=output_sink,
        count=count,
    )


@main.command(context_settings=CONTEXT_SETTINGS)
@click.pass_obj
def status(cctx: CacaContext) -> None:
    """Show summary counts of what caca.db holds."""
    from .status import run_status

    run_status(cctx.db_path)


@main.command("list", context_settings=CONTEXT_SETTINGS)
@click.pass_obj
def list_(cctx: CacaContext) -> None:
    """List sessions: id, source, entry count, and a brief summary."""
    from .sessions import run_list

    run_list(cctx.db_path)


@main.command(context_settings=CONTEXT_SETTINGS, no_args_is_help=True)
@click.argument("session_id", type=int)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["json", "summary"]),
    default="summary",
    help="Output format (default: summary).",
)
@click.option(
    "-o",
    "--output",
    "output_sink",
    default="-",
    help="Output sink: '-' for stdout (default) or a file path.",
)
@click.pass_obj
def session(cctx: CacaContext, session_id: int, output_format: str, output_sink: str) -> None:
    """Show full detail for one session (id as printed by 'caca list')."""
    from .sessions import run_session

    if run_session(cctx.db_path, session_id, output_format=output_format, output_sink=output_sink) is None:
        raise click.ClickException(f"no session with id {session_id}")


if __name__ == "__main__":
    main()
