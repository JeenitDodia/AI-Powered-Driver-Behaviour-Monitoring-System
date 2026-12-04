"""FastAPI application entrypoint, lifecycle cleanup, CORS configuration, and route wiring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from backend.app.api.routes import analytics_reports, drivers, monitoring, sessions_events, system
from backend.app.api.websocket import router as ws_router
from backend.app.config import get_config
from backend.app.core.monitoring_engine import get_monitoring_engine
from backend.app.database.connection import db_session_scope, init_db
from backend.app.database.models import MonitoringSession
from backend.app.database.repositories import SessionRepository, SettingsRepository
from backend.app.utils.logger import get_logger, setup_logging


def _prune_old_records(retention_days: int) -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, retention_days))
    try:
        with db_session_scope() as db:
            old_sessions = list(
                db.scalars(select(MonitoringSession).where(MonitoringSession.start_time < cutoff)).all()
            )
            for ses in old_sessions:
                db.delete(ses)
            if old_sessions:
                db.commit()
    except Exception as exc:
        get_logger(__name__).warning("Retention cleanup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = get_config()
    setup_logging(cfg.logs_dir, cfg.log_level)
    logger = get_logger("dms.main")
    init_db()

    with db_session_scope() as db:
        closed = SessionRepository(db).close_orphaned_active_sessions()
        if closed:
            logger.info("Marked %s orphaned active sessions as interrupted.", closed)
        settings = SettingsRepository(db).get_settings()
        retention_days = int(settings.get("privacy", {}).get("retention_days", cfg.data_retention_days))

    _prune_old_records(retention_days)
    logger.info("DMS Backend initialized cleanly on %s:%s", cfg.host, cfg.port)
    try:
        yield
    finally:
        engine = get_monitoring_engine()
        if engine.is_active():
            engine.stop()
        engine.alert_service.stop_worker()
        logger.info("DMS Backend shutdown complete.")


def create_app() -> FastAPI:
    cfg = get_config()
    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description="Real-time Computer Vision Driver Behaviour Monitoring System API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system.router)
    app.include_router(monitoring.router)
    app.include_router(drivers.router)
    app.include_router(sessions_events.router)
    app.include_router(analytics_reports.router)
    app.include_router(ws_router)
    return app


app = create_app()
