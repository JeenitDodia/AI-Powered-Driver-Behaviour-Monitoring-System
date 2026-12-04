"""Database-backed driving behaviour analytics queries."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.database.models import BehaviourEvent, Driver, MonitoringSession


def _session_query(
    db: Session,
    driver_id: Optional[str] = None,
    start_dt: Optional[datetime] = None,
    end_dt: Optional[datetime] = None,
    include_demo: bool = False,
) -> List[MonitoringSession]:
    stmt = select(MonitoringSession)
    if not include_demo:
        stmt = stmt.where(MonitoringSession.monitoring_mode != "demo_simulation")
    if driver_id:
        stmt = stmt.where(MonitoringSession.driver_id == driver_id)
    if start_dt:
        stmt = stmt.where(MonitoringSession.start_time >= start_dt)
    if end_dt:
        stmt = stmt.where(MonitoringSession.start_time <= end_dt)
    stmt = stmt.order_by(desc(MonitoringSession.start_time))
    return list(db.scalars(stmt).all())


def _events_for_sessions(db: Session, session_ids: List[str]) -> List[BehaviourEvent]:
    if not session_ids:
        return []
    stmt = (
        select(BehaviourEvent)
        .where(BehaviourEvent.session_id.in_(session_ids))
        .order_by(desc(BehaviourEvent.start_time))
    )
    return list(db.scalars(stmt).all())


class AnalyticsService:
    """Computes genuine statistics from SQLite monitoring records without synthetic placeholders."""

    def get_overview(self, db: Session, include_demo: bool = False) -> Dict[str, Any]:
        sessions = _session_query(db, include_demo=include_demo)
        session_ids = [s.id for s in sessions]
        events = _events_for_sessions(db, session_ids)

        total_sessions = len(sessions)
        total_duration = round(sum(s.duration for s in sessions), 2)
        valid_duration = round(sum(s.valid_monitoring_duration for s in sessions), 2)
        risk_scores = [s.average_risk_score for s in sessions if s.average_risk_score is not None]
        avg_risk = round(sum(risk_scores) / len(risk_scores), 2) if risk_scores else None
        critical_count = sum(1 for e in events if e.severity == "critical")

        type_counts = Counter(e.event_type for e in events)
        behaviour_distribution = [
            {"name": k, "count": v} for k, v in type_counts.most_common()
        ]

        # Risk trend across most recent 15 sessions chronologically
        recent_for_trend = list(reversed(sessions[:15]))
        risk_trend = [
            {
                "session_id": s.id,
                "label": s.start_time.strftime("%m/%d %H:%M"),
                "average_risk": s.average_risk_score,
                "max_risk": s.maximum_risk_score,
                "events": s.total_events,
                "mode": s.monitoring_mode,
            }
            for s in recent_for_trend
        ]

        drivers_map = {d.id: d.name for d in db.scalars(select(Driver)).all()}
        recent_sessions = [
            {
                "id": s.id,
                "driver_id": s.driver_id,
                "driver_name": drivers_map.get(s.driver_id, "Unassigned") if s.driver_id else "Unassigned",
                "monitoring_mode": s.monitoring_mode,
                "start_time": s.start_time.isoformat(),
                "duration": round(s.duration, 1),
                "valid_monitoring_duration": round(s.valid_monitoring_duration, 1),
                "average_risk_score": s.average_risk_score,
                "maximum_risk_score": s.maximum_risk_score,
                "total_events": s.total_events,
                "session_status": s.session_status,
            }
            for s in sessions[:10]
        ]

        recent_alerts = [
            {
                "id": e.id,
                "session_id": e.session_id,
                "event_type": e.event_type,
                "severity": e.severity,
                "duration": round(e.duration, 2),
                "start_time": e.start_time.isoformat(),
                "confidence": e.confidence,
                "status": e.status,
            }
            for e in events[:12]
        ]

        return {
            "total_sessions": total_sessions,
            "monitored_duration_seconds": total_duration,
            "valid_monitoring_duration_seconds": valid_duration,
            "availability_pct": round((valid_duration / total_duration) * 100.0, 1) if total_duration > 0 else None,
            "total_events": len(events),
            "average_historical_risk": avg_risk,
            "critical_count": critical_count,
            "behaviour_distribution": behaviour_distribution,
            "risk_trend": risk_trend,
            "recent_sessions": recent_sessions,
            "recent_alerts": recent_alerts,
        }

    def get_behaviour_analytics(
        self,
        db: Session,
        driver_id: Optional[str] = None,
        days: int = 30,
        include_demo: bool = False,
    ) -> Dict[str, Any]:
        start_dt = datetime.now(timezone.utc) - timedelta(days=days)
        sessions = _session_query(db, driver_id=driver_id, start_dt=start_dt, include_demo=include_demo)
        events = _events_for_sessions(db, [s.id for s in sessions])

        total_duration = sum(s.duration for s in sessions)
        valid_duration = sum(s.valid_monitoring_duration for s in sessions)
        hours = valid_duration / 3600.0 if valid_duration > 0 else 0.0

        type_counts = Counter(e.event_type for e in events)
        severity_counts = Counter(e.severity for e in events)

        daily_buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for ev in events:
            day_key = ev.start_time.strftime("%Y-%m-%d")
            daily_buckets[day_key]["total"] += 1
            if ev.event_type in ("prolonged_eye_closure", "drowsiness_perclos", "head_nodding"):
                daily_buckets[day_key]["fatigue"] += 1
            elif ev.event_type == "distraction":
                daily_buckets[day_key]["distraction"] += 1
            elif ev.event_type == "phone_usage":
                daily_buckets[day_key]["phone_usage"] += 1
            elif ev.event_type == "repeated_yawning":
                daily_buckets[day_key]["yawning"] += 1

        daily_trends = [
            {
                "date": day,
                "total": counts["total"],
                "fatigue": counts["fatigue"],
                "distraction": counts["distraction"],
                "phone_usage": counts["phone_usage"],
                "yawning": counts["yawning"],
            }
            for day, counts in sorted(daily_buckets.items())
        ]

        session_comparison = [
            {
                "session_id": s.id,
                "date": s.start_time.strftime("%m/%d %H:%M"),
                "duration_min": round(s.duration / 60.0, 2),
                "events": s.total_events,
                "average_risk": s.average_risk_score,
                "maximum_risk": s.maximum_risk_score,
            }
            for s in reversed(sessions[:20])
        ]

        return {
            "window_days": days,
            "total_sessions": len(sessions),
            "total_duration_seconds": round(total_duration, 1),
            "valid_duration_seconds": round(valid_duration, 1),
            "availability_pct": round((valid_duration / total_duration) * 100.0, 1) if total_duration > 0 else None,
            "total_events": len(events),
            "events_per_hour": round(len(events) / hours, 2) if hours > 0 else None,
            "behaviour_distribution": [{"name": k, "count": v} for k, v in type_counts.most_common()],
            "severity_distribution": [{"name": k, "count": v} for k, v in severity_counts.items()],
            "daily_trends": daily_trends,
            "session_comparison": session_comparison,
        }

    def get_risk_trends(
        self,
        db: Session,
        driver_id: Optional[str] = None,
        days: int = 30,
        include_demo: bool = False,
    ) -> Dict[str, Any]:
        start_dt = datetime.now(timezone.utc) - timedelta(days=days)
        sessions = _session_query(db, driver_id=driver_id, start_dt=start_dt, include_demo=include_demo)
        chronological = list(reversed(sessions))
        points = [
            {
                "session_id": s.id,
                "timestamp": s.start_time.isoformat(),
                "label": s.start_time.strftime("%m/%d %H:%M"),
                "average_risk": s.average_risk_score,
                "maximum_risk": s.maximum_risk_score,
                "total_events": s.total_events,
                "duration_seconds": round(s.duration, 1),
            }
            for s in chronological
        ]
        return {"points": points}

    def get_driver_analytics(
        self,
        db: Session,
        driver_id: str,
        include_demo: bool = False,
    ) -> Dict[str, Any]:
        driver = db.get(Driver, driver_id)
        if not driver:
            return {}
        behaviour = self.get_behaviour_analytics(db, driver_id=driver_id, days=365, include_demo=include_demo)
        trends = self.get_risk_trends(db, driver_id=driver_id, days=365, include_demo=include_demo)
        return {
            "driver": {
                "id": driver.id,
                "name": driver.name,
                "calibrated": driver.calibration_data is not None,
                "calibration_data": driver.calibration_data,
            },
            "behaviour": behaviour,
            "risk_trends": trends["points"],
        }
