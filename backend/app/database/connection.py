"""SQLite database engine, session factory, WAL configuration, and schema initialization."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.config import get_config


class Base(DeclarativeBase):
    """Declarative base class for all ORM tables."""


def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.close()


def build_engine(db_path: Path | None = None) -> Engine:
    resolved_path = db_path or get_config().db_file
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{resolved_path.as_posix()}"
    engine = create_engine(
        url,
        connect_args={"check_same_thread": False},
        future=True,
        pool_pre_ping=True,
    )
    event.listen(engine, "connect", _configure_sqlite_pragmas)
    return engine


_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = build_engine()
    return _ENGINE


def get_session_factory() -> sessionmaker[Session]:
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _SESSION_FACTORY


def reset_engine_for_tests(db_path: Path) -> Engine:
    """Rebind global engine and session factory for isolated test runs."""
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = build_engine(db_path)
    _SESSION_FACTORY = sessionmaker(
        bind=_ENGINE,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    init_db(_ENGINE)
    return _ENGINE


def init_db(engine: Engine | None = None) -> None:
    """Create all tables and indexes if they do not exist."""
    from backend.app.database import models  # noqa: F401

    target_engine = engine or get_engine()
    Base.metadata.create_all(bind=target_engine)


@contextmanager
def db_session_scope() -> Generator[Session, None, None]:
    """Provide a transactional scope around a series of DB operations."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
