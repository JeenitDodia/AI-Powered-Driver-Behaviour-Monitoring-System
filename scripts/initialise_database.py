"""Initialize SQLite database tables, default settings, and audio assets."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_config
from backend.app.database.connection import db_session_scope, init_db
from backend.app.database.repositories import SettingsRepository
from scripts.generate_sounds import generate_all_sounds


def initialise_all() -> None:
    cfg = get_config()
    cfg.ensure_directories()
    init_db()
    with db_session_scope() as session:
        repo = SettingsRepository(session)
        repo.get_settings()
    generate_all_sounds()
    print(f"[OK] Initialized database at {cfg.db_file}")


if __name__ == "__main__":
    initialise_all()
