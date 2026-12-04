"""Pytest fixtures providing isolated temporary SQLite DB, data directories, and FastAPI TestClient."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_config
from backend.app.core import monitoring_engine
from backend.app.database.connection import reset_engine_for_tests
from backend.app.services import video_service


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    db_file = data_dir / "database" / "test_dms.db"
    monkeypatch.setenv("DMS_DATA_ROOT", str(data_dir))
    monkeypatch.setenv("DMS_DATABASE_PATH", str(db_file))
    get_config.cache_clear()
    monitoring_engine._MONITORING_ENGINE = None
    video_service._VIDEO_SERVICE = None
    cfg = get_config()
    cfg.ensure_directories()
    reset_engine_for_tests(db_file)
    yield db_file
    monitoring_engine._MONITORING_ENGINE = None
    video_service._VIDEO_SERVICE = None
    get_config.cache_clear()


@pytest.fixture()
def client(isolated_db: Path):
    from backend.app.main import app

    with TestClient(app) as tc:
        yield tc
