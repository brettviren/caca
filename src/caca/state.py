"""Resolution of caca's on-disk state directory."""

from __future__ import annotations

from pathlib import Path

import platformdirs

DB_FILENAME = "caca.db"


def resolve_state_dir(explicit: Path | str | None = None) -> Path:
    """Return the directory caca should use for its state (holding caca.db).

    If `explicit` is given, it is used as-is. Otherwise falls back to the
    XDG-aware user state directory (respects $XDG_STATE_HOME on Linux).
    """
    if explicit is not None:
        return Path(explicit)
    return Path(platformdirs.user_state_dir("caca"))


def db_path(state_dir: Path) -> Path:
    return state_dir / DB_FILENAME
