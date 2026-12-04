"""Repository layer encapsulating SQLAlchemy CRUD, filtering, and analytics queries."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from backend.app.config import PERFORMANCE_PRESETS, deep_merge, load_default_settings
from backend.app.database.models import (
    ApplicationSetting,
    BehaviourEvent,
    CalibrationProfile,
    Driver,
    ModelEvaluation,
    MonitoringSession,
    Report,
    RiskScoreHistory,
    utc_now,
)


class DriverRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list_all(self) -> List[Driver]:
        stmt = select(Driver).order_by(desc(Driver.created_at))
        return list(self.db.scalars(stmt).all())

    def get(self, driver_id: str) -> Optional[Driver]:
        return self.db.get(Driver, driver_id)

    def create(self, name: str, profile_photo_path: Optional[str] = None) -> Driver:
        driver = Driver(name=name.strip(), profile_photo_path=profile_photo_path)
        self.db.add(driver)
        self.db.commit()
        self.db.refresh(driver)
        return driver

    def update(
        self,
        driver: Driver,
        name: Optional[str] = None,
        profile_photo_path: Optional[str] = None,
        calibration_data: Optional[Dict[str, Any]] = None,
    ) -> Driver:
        if name is not None:
            driver.name = name.strip()
        if profile_photo_path is not None:
            driver.profile_photo_path = profile_photo_path
        if calibration_data is not None:
            driver.calibration_data = calibration_data
        driver.updated_at = utc_now()
        self.db.commit()
        self.db.refresh(driver)
        return driver

    def clear_calibration(self, driver: Driver) -> Driver:
        driver.calibration_data = None
        driver.updated_at = utc_now()
        self.db.commit()
        self.db.refresh(driver)
        return driver

    def delete(self, driver_id: str) -> bool:
        driver = self.get(driver_id)
        if not driver:
            return False
        self.db.delete(driver)
        self.db.commit()
        return True

    def stats_for_driver(self, driver_id: str) -> Dict[str, Any]:
        stmt = select(
            func.count(MonitoringSession.id),
            func.coalesce(func.sum(MonitoringSession.duration), 0.0),
            func.avg(MonitoringSession.average_risk_score),
            func.coalesce(func.sum(MonitoringSession.total_events), 0),
        ).where(
            MonitoringSession.driver_id == driver_id,
            MonitoringSession.monitoring_mode != "demo_simulation",
        )
        total_sessions, total_duration, avg_risk, total_events = self.db.execute(stmt).one()
        return {
            "total_sessions": int(total_sessions or 0),
            "total_duration": float(total_duration or 0.0),
            "average_risk_score": round(float(avg_risk), 2) if avg_risk is not None else None,
            "total_events": int(total_events or 0),
        }


class SessionRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        monitoring_mode: str,
        driver_id: Optional[str] = None,
        source_name: Optional[str] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> MonitoringSession:
        session = MonitoringSession(
            driver_id=driver_id,
            monitoring_mode=monitoring_mode,
            source_name=source_name,
            start_time=utc_now(),
            session_status="active",
            metadata_json=metadata_json or {},
        )
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        return session

    def get(self, session_id: str) -> Optional[MonitoringSession]:
        return self.db.get(MonitoringSession, session_id)

    def list_sessions(
        self,
        driver_id: Optional[str] = None,
        monitoring_mode: Optional[str] = None,
        include_demo: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[MonitoringSession], int]:
        stmt = select(MonitoringSession)
        count_stmt = select(func.count(MonitoringSession.id))
        if driver_id:
            stmt = stmt.where(MonitoringSession.driver_id == driver_id)
            count_stmt = count_stmt.where(MonitoringSession.driver_id == driver_id)
        if monitoring_mode:
            stmt = stmt.where(MonitoringSession.monitoring_mode == monitoring_mode)
            count_stmt = count_stmt.where(MonitoringSession.monitoring_mode == monitoring_mode)
        elif not include_demo:
            stmt = stmt.where(MonitoringSession.monitoring_mode != "demo_simulation")
            count_stmt = count_stmt.where(MonitoringSession.monitoring_mode != "demo_simulation")

        total = int(self.db.scalar(count_stmt) or 0)
        items = list(
            self.db.scalars(
                stmt.order_by(desc(MonitoringSession.start_time)).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def finalize(
        self,
        session_id: str,
        duration: float,
        valid_monitoring_duration: float,
        average_risk_score: Optional[float],
        maximum_risk_score: Optional[float],
        total_events: int,
        status: str = "completed",
        metadata_patch: Optional[Dict[str, Any]] = None,
    ) -> Optional[MonitoringSession]:
        session = self.get(session_id)
        if not session:
            return None
        session.end_time = utc_now()
        session.duration = round(max(0.0, float(duration)), 3)
        session.valid_monitoring_duration = round(max(0.0, float(valid_monitoring_duration)), 3)
        session.average_risk_score = (
            round(float(average_risk_score), 2) if average_risk_score is not None else None
        )
        session.maximum_risk_score = (
            round(float(maximum_risk_score), 2) if maximum_risk_score is not None else None
        )
        session.total_events = int(total_events)
        session.session_status = status
        if metadata_patch:
            merged = dict(session.metadata_json or {})
            merged.update(metadata_patch)
            session.metadata_json = merged
        self.db.commit()
        self.db.refresh(session)
        return session

    def delete(self, session_id: str) -> bool:
        session = self.get(session_id)
        if not session:
            return False
        self.db.delete(session)
        self.db.commit()
        return True

    def close_orphaned_active_sessions(self) -> int:
        stmt = select(MonitoringSession).where(MonitoringSession.session_status == "active")
        active_sessions = list(self.db.scalars(stmt).all())
        now = utc_now()
        for ses in active_sessions:
            ses.session_status = "interrupted"
            ses.end_time = now
        if active_sessions:
            self.db.commit()
        return len(active_sessions)


class EventRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def upsert_event(
        self,
        event_id: str,
        session_id: str,
        driver_id: Optional[str],
        event_type: str,
        start_time: datetime,
        end_time: Optional[datetime],
        duration: float,
        severity: str,
        confidence: Optional[float],
        risk_contribution: float,
        status: str,
        screenshot_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BehaviourEvent:
        existing = self.db.get(BehaviourEvent, event_id)
        if existing:
            existing.end_time = end_time
            existing.duration = round(max(0.0, float(duration)), 3)
            existing.severity = severity
            if confidence is not None:
                existing.confidence = round(float(confidence), 4)
            existing.risk_contribution = round(float(risk_contribution), 2)
            existing.status = status
            if screenshot_path:
                existing.screenshot_path = screenshot_path
            if metadata is not None:
                existing.event_metadata = metadata
            self.db.commit()
            self.db.refresh(existing)
            return existing

        event = BehaviourEvent(
            id=event_id,
            session_id=session_id,
            driver_id=driver_id,
            event_type=event_type,
            start_time=start_time,
            end_time=end_time,
            duration=round(max(0.0, float(duration)), 3),
            severity=severity,
            confidence=round(float(confidence), 4) if confidence is not None else None,
            risk_contribution=round(float(risk_contribution), 2),
            status=status,
            screenshot_path=screenshot_path,
            event_metadata=metadata or {},
        )
        self.db.add(event)
        self.db.commit()
        self.db.refresh(event)
        return event

    def get(self, event_id: str) -> Optional[BehaviourEvent]:
        return self.db.get(BehaviourEvent, event_id)

    def list_events(
        self,
        session_id: Optional[str] = None,
        driver_id: Optional[str] = None,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        search: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_demo: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[BehaviourEvent], int]:
        stmt = select(BehaviourEvent).join(
            MonitoringSession, BehaviourEvent.session_id == MonitoringSession.id
        )
        count_stmt = select(func.count(BehaviourEvent.id)).join(
            MonitoringSession, BehaviourEvent.session_id == MonitoringSession.id
        )

        filters = []
        if not include_demo:
            filters.append(MonitoringSession.monitoring_mode != "demo_simulation")
        if session_id:
            filters.append(BehaviourEvent.session_id == session_id)
        if driver_id:
            filters.append(BehaviourEvent.driver_id == driver_id)
        if event_type:
            filters.append(BehaviourEvent.event_type == event_type)
        if severity:
            filters.append(BehaviourEvent.severity == severity)
        if start_date:
            filters.append(BehaviourEvent.start_time >= start_date)
        if end_date:
            filters.append(BehaviourEvent.start_time <= end_date)
        if search:
            pattern = f"%{search.strip()}%"
            filters.append(
                (BehaviourEvent.id.ilike(pattern))
                | (BehaviourEvent.event_type.ilike(pattern))
                | (BehaviourEvent.session_id.ilike(pattern))
            )

        for cond in filters:
            stmt = stmt.where(cond)
            count_stmt = count_stmt.where(cond)

        total = int(self.db.scalar(count_stmt) or 0)
        items = list(
            self.db.scalars(
                stmt.order_by(desc(BehaviourEvent.start_time)).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def delete(self, event_id: str) -> bool:
        event = self.get(event_id)
        if not event:
            return False
        self.db.delete(event)
        self.db.commit()
        return True


class RiskHistoryRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def add_sample(
        self,
        session_id: str,
        risk_score: Optional[float],
        risk_category: str,
        risk_breakdown: Dict[str, Any],
        monitoring_available: bool,
        timestamp: Optional[datetime] = None,
    ) -> RiskScoreHistory:
        record = RiskScoreHistory(
            session_id=session_id,
            timestamp=timestamp or utc_now(),
            risk_score=round(float(risk_score), 2) if risk_score is not None else None,
            risk_category=risk_category,
            risk_breakdown=risk_breakdown,
            monitoring_available=monitoring_available,
        )
        self.db.add(record)
        self.db.commit()
        return record

    def list_for_session(self, session_id: str, limit: int = 500) -> List[RiskScoreHistory]:
        stmt = (
            select(RiskScoreHistory)
            .where(RiskScoreHistory.session_id == session_id)
            .order_by(asc(RiskScoreHistory.timestamp))
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())


class CalibrationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def save_profile(
        self,
        driver_id: str,
        baseline_ear: float,
        baseline_mar: float,
        baseline_pitch: float,
        baseline_yaw: float,
        baseline_roll: float,
        calibration_quality: float,
        sample_count: int,
    ) -> CalibrationProfile:
        profile = CalibrationProfile(
            driver_id=driver_id,
            baseline_ear=round(float(baseline_ear), 4),
            baseline_mar=round(float(baseline_mar), 4),
            baseline_pitch=round(float(baseline_pitch), 3),
            baseline_yaw=round(float(baseline_yaw), 3),
            baseline_roll=round(float(baseline_roll), 3),
            calibration_quality=round(float(calibration_quality), 2),
            sample_count=int(sample_count),
        )
        self.db.add(profile)
        driver = self.db.get(Driver, driver_id)
        if driver:
            driver.calibration_data = {
                "profile_id": profile.id,
                "baseline_ear": profile.baseline_ear,
                "baseline_mar": profile.baseline_mar,
                "baseline_pitch": profile.baseline_pitch,
                "baseline_yaw": profile.baseline_yaw,
                "baseline_roll": profile.baseline_roll,
                "calibration_quality": profile.calibration_quality,
                "sample_count": profile.sample_count,
                "calibrated_at": utc_now().isoformat(),
            }
            driver.updated_at = utc_now()
        self.db.commit()
        self.db.refresh(profile)
        return profile

    def latest_for_driver(self, driver_id: str) -> Optional[CalibrationProfile]:
        stmt = (
            select(CalibrationProfile)
            .where(CalibrationProfile.driver_id == driver_id)
            .order_by(desc(CalibrationProfile.created_at))
            .limit(1)
        )
        return self.db.scalars(stmt).first()


class SettingsRepository:
    MAIN_KEY = "system_settings"

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_settings(self) -> Dict[str, Any]:
        defaults = load_default_settings()
        row = self.db.scalars(
            select(ApplicationSetting).where(ApplicationSetting.setting_key == self.MAIN_KEY)
        ).first()
        if not row or not isinstance(row.setting_value, dict):
            return defaults
        return deep_merge(defaults, row.setting_value)

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_settings()
        preset_name = patch.get("performance_preset")
        if preset_name and preset_name in PERFORMANCE_PRESETS:
            current = deep_merge(current, PERFORMANCE_PRESETS[preset_name])
        merged = deep_merge(current, patch)

        row = self.db.scalars(
            select(ApplicationSetting).where(ApplicationSetting.setting_key == self.MAIN_KEY)
        ).first()
        if row:
            row.setting_value = merged
            row.updated_at = utc_now()
        else:
            row = ApplicationSetting(setting_key=self.MAIN_KEY, setting_value=merged)
            self.db.add(row)
        self.db.commit()
        return merged

    def reset_defaults(self) -> Dict[str, Any]:
        defaults = load_default_settings()
        row = self.db.scalars(
            select(ApplicationSetting).where(ApplicationSetting.setting_key == self.MAIN_KEY)
        ).first()
        if row:
            row.setting_value = defaults
            row.updated_at = utc_now()
        else:
            row = ApplicationSetting(setting_key=self.MAIN_KEY, setting_value=defaults)
            self.db.add(row)
        self.db.commit()
        return defaults


class ReportRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        report_type: str,
        file_format: str,
        file_path: str,
        title: str,
        driver_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Report:
        report = Report(
            driver_id=driver_id,
            session_id=session_id,
            report_type=report_type,
            file_format=file_format,
            file_path=file_path,
            title=title,
        )
        self.db.add(report)
        self.db.commit()
        self.db.refresh(report)
        return report

    def get(self, report_id: str) -> Optional[Report]:
        return self.db.get(Report, report_id)

    def list_all(self, limit: int = 100) -> List[Report]:
        stmt = select(Report).order_by(desc(Report.created_at)).limit(limit)
        return list(self.db.scalars(stmt).all())


class ModelEvaluationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list_all(self) -> List[ModelEvaluation]:
        stmt = select(ModelEvaluation).order_by(desc(ModelEvaluation.evaluated_at))
        return list(self.db.scalars(stmt).all())

    def upsert_evaluation(
        self,
        model_name: str,
        model_version: str,
        evaluation_metrics: Dict[str, Any],
        dataset_name: str,
    ) -> ModelEvaluation:
        record = ModelEvaluation(
            model_name=model_name,
            model_version=model_version,
            evaluation_metrics=evaluation_metrics,
            dataset_name=dataset_name,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record
