"""Session history, event filtering, CSV export, and screenshot access routes."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from backend.app.config import get_config
from backend.app.database.connection import get_db
from backend.app.database.repositories import EventRepository, RiskHistoryRepository, SessionRepository

router = APIRouter(prefix="/api", tags=["sessions_events"])


def _parse_optional_date(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {val}") from exc


def _serialize_session(s) -> Dict[str, Any]:
    return {
        "id": s.id,
        "driver_id": s.driver_id,
        "monitoring_mode": s.monitoring_mode,
        "source_name": s.source_name,
        "start_time": s.start_time.isoformat(),
        "end_time": s.end_time.isoformat() if s.end_time else None,
        "duration": round(s.duration, 2),
        "valid_monitoring_duration": round(s.valid_monitoring_duration, 2),
        "average_risk_score": s.average_risk_score,
        "maximum_risk_score": s.maximum_risk_score,
        "total_events": s.total_events,
        "session_status": s.session_status,
        "metadata": s.metadata_json or {},
    }


def _serialize_event(ev) -> Dict[str, Any]:
    return {
        "id": ev.id,
        "session_id": ev.session_id,
        "driver_id": ev.driver_id,
        "event_type": ev.event_type,
        "start_time": ev.start_time.isoformat(),
        "end_time": ev.end_time.isoformat() if ev.end_time else None,
        "duration": round(ev.duration, 2),
        "severity": ev.severity,
        "confidence": ev.confidence,
        "risk_contribution": ev.risk_contribution,
        "status": ev.status,
        "screenshot_path": ev.screenshot_path,
        "metadata": ev.event_metadata or {},
        "created_at": ev.created_at.isoformat(),
    }


@router.get("/sessions")
def list_sessions(
    driver_id: Optional[str] = None,
    monitoring_mode: Optional[str] = None,
    include_demo: bool = True,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    items, total = SessionRepository(db).list_sessions(
        driver_id=driver_id,
        monitoring_mode=monitoring_mode,
        include_demo=include_demo,
        limit=limit,
        offset=offset,
    )
    return {"items": [_serialize_session(s) for s in items], "total": total}


@router.get("/sessions/{session_id}")
def get_session(session_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ses = SessionRepository(db).get(session_id)
    if not ses:
        raise HTTPException(status_code=404, detail="Monitoring session not found.")
    events, _ = EventRepository(db).list_events(session_id=session_id, include_demo=True, limit=200)
    risk_pts = RiskHistoryRepository(db).list_for_session(session_id)
    return {
        **_serialize_session(ses),
        "events": [_serialize_event(e) for e in events],
        "risk_history": [
            {
                "timestamp": r.timestamp.isoformat(),
                "risk_score": r.risk_score,
                "risk_category": r.risk_category,
                "risk_breakdown": r.risk_breakdown,
                "monitoring_available": r.monitoring_available,
            }
            for r in risk_pts
        ],
    }


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ok = SessionRepository(db).delete(session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Monitoring session not found.")
    return {"deleted": True, "session_id": session_id}


@router.get("/events")
def list_events(
    session_id: Optional[str] = None,
    driver_id: Optional[str] = None,
    event_type: Optional[str] = None,
    severity: Optional[str] = None,
    search: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_demo: bool = False,
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    items, total = EventRepository(db).list_events(
        session_id=session_id,
        driver_id=driver_id,
        event_type=event_type,
        severity=severity,
        search=search,
        start_date=_parse_optional_date(start_date),
        end_date=_parse_optional_date(end_date),
        include_demo=include_demo,
        limit=limit,
        offset=offset,
    )
    return {"items": [_serialize_event(ev) for ev in items], "total": total}


@router.get("/events/export/csv")
def export_events_csv(
    session_id: Optional[str] = None,
    driver_id: Optional[str] = None,
    event_type: Optional[str] = None,
    severity: Optional[str] = None,
    search: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_demo: bool = False,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    items, _ = EventRepository(db).list_events(
        session_id=session_id,
        driver_id=driver_id,
        event_type=event_type,
        severity=severity,
        search=search,
        start_date=_parse_optional_date(start_date),
        end_date=_parse_optional_date(end_date),
        include_demo=include_demo,
        limit=5000,
        offset=0,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Event ID",
            "Session ID",
            "Driver ID",
            "Event Type",
            "Start Time",
            "End Time",
            "Duration (s)",
            "Severity",
            "Confidence",
            "Risk Contribution",
            "Status",
        ]
    )
    for ev in items:
        writer.writerow(
            [
                ev.id,
                ev.session_id,
                ev.driver_id or "",
                ev.event_type,
                ev.start_time.isoformat(),
                ev.end_time.isoformat() if ev.end_time else "",
                round(ev.duration, 2),
                ev.severity,
                ev.confidence if ev.confidence is not None else "",
                ev.risk_contribution,
                ev.status,
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=dms_events_export.csv"},
    )


@router.get("/events/{event_id}")
def get_event(event_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ev = EventRepository(db).get(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    return _serialize_event(ev)


@router.get("/events/{event_id}/screenshot")
def get_event_screenshot(event_id: str, db: Session = Depends(get_db)) -> FileResponse:
    ev = EventRepository(db).get(event_id)
    if not ev or not ev.screenshot_path:
        raise HTTPException(status_code=404, detail="Screenshot not available for this event.")
    cfg = get_config()
    resolved = (cfg.data_dir / ev.screenshot_path).resolve()
    if not str(resolved).startswith(str(cfg.screenshots_dir.resolve())) or not resolved.exists():
        raise HTTPException(status_code=404, detail="Screenshot file not found.")
    return FileResponse(resolved)


@router.delete("/events/{event_id}")
def delete_event(event_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ok = EventRepository(db).delete(event_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Event not found.")
    return {"deleted": True, "event_id": event_id}
