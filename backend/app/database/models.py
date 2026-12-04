"""SQLAlchemy ORM models matching the DMS schema specification."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.connection import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Driver(Base):
    __tablename__ = "drivers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: new_id("drv"))
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    profile_photo_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    calibration_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    sessions: Mapped[List["MonitoringSession"]] = relationship(
        "MonitoringSession", back_populates="driver", passive_deletes=True
    )
    calibration_profiles: Mapped[List["CalibrationProfile"]] = relationship(
        "CalibrationProfile", back_populates="driver", cascade="all, delete-orphan"
    )
    events: Mapped[List["BehaviourEvent"]] = relationship(
        "BehaviourEvent", back_populates="driver", passive_deletes=True
    )
    reports: Mapped[List["Report"]] = relationship(
        "Report", back_populates="driver", passive_deletes=True
    )


class MonitoringSession(Base):
    __tablename__ = "monitoring_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: new_id("ses"))
    driver_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("drivers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    monitoring_mode: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    source_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    valid_monitoring_duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    average_risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    maximum_risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_events: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    session_status: Mapped[str] = mapped_column(String(32), default="active", nullable=False, index=True)
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    driver: Mapped[Optional["Driver"]] = relationship("Driver", back_populates="sessions")
    events: Mapped[List["BehaviourEvent"]] = relationship(
        "BehaviourEvent", back_populates="session", cascade="all, delete-orphan"
    )
    risk_history: Mapped[List["RiskScoreHistory"]] = relationship(
        "RiskScoreHistory", back_populates="session", cascade="all, delete-orphan"
    )
    reports: Mapped[List["Report"]] = relationship(
        "Report", back_populates="session", passive_deletes=True
    )


class BehaviourEvent(Base):
    __tablename__ = "behaviour_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: new_id("evt"))
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("monitoring_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    driver_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("drivers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_contribution: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="confirmed", nullable=False)
    screenshot_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    event_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column("metadata", JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    session: Mapped["MonitoringSession"] = relationship("MonitoringSession", back_populates="events")
    driver: Mapped[Optional["Driver"]] = relationship("Driver", back_populates="events")

    __table_args__ = (
        Index("ix_events_session_type_start", "session_id", "event_type", "start_time"),
    )


class RiskScoreHistory(Base):
    __tablename__ = "risk_score_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("monitoring_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_category: Mapped[str] = mapped_column(String(32), nullable=False)
    risk_breakdown: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    monitoring_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    session: Mapped["MonitoringSession"] = relationship("MonitoringSession", back_populates="risk_history")


class CalibrationProfile(Base):
    __tablename__ = "calibration_profiles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: new_id("cal"))
    driver_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("drivers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    baseline_ear: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_mar: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_pitch: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_yaw: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_roll: Mapped[float] = mapped_column(Float, nullable=False)
    calibration_quality: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    driver: Mapped["Driver"] = relationship("Driver", back_populates="calibration_profiles")


class ApplicationSetting(Base):
    __tablename__ = "application_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    setting_key: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    setting_value: Mapped[Any] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: new_id("rep"))
    driver_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("drivers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("monitoring_sessions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    report_type: Mapped[str] = mapped_column(String(32), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False, default="pdf")
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    driver: Mapped[Optional["Driver"]] = relationship("Driver", back_populates="reports")
    session: Mapped[Optional["MonitoringSession"]] = relationship("MonitoringSession", back_populates="reports")


class ModelEvaluation(Base):
    __tablename__ = "model_evaluation"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: new_id("eval"))
    model_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluation_metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(120), nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
