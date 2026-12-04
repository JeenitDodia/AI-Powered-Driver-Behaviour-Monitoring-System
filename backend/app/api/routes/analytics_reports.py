"""Analytics, recorded video analysis, reports, and application settings routes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.config import get_config
from backend.app.core.monitoring_engine import get_monitoring_engine
from backend.app.database.connection import get_db
from backend.app.database.repositories import ReportRepository, SettingsRepository
from backend.app.schemas.api import ReportGenerateRequest, SettingsUpdateRequest, VideoAnalyseRequest
from backend.app.services.analytics_service import AnalyticsService
from backend.app.services.report_service import ReportService
from backend.app.services.video_service import get_video_service

router = APIRouter(prefix="/api", tags=["analytics_reports_video_settings"])

_analytics = AnalyticsService()
_reports = ReportService()


@router.get("/analytics/overview")
def analytics_overview(
    include_demo: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return _analytics.get_overview(db, include_demo=include_demo)


@router.get("/analytics/behaviour")
def analytics_behaviour(
    driver_id: Optional[str] = None,
    days: int = Query(default=30, ge=1, le=3650),
    include_demo: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return _analytics.get_behaviour_analytics(db, driver_id=driver_id, days=days, include_demo=include_demo)


@router.get("/analytics/risk-trends")
def analytics_risk_trends(
    driver_id: Optional[str] = None,
    days: int = Query(default=30, ge=1, le=3650),
    include_demo: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return _analytics.get_risk_trends(db, driver_id=driver_id, days=days, include_demo=include_demo)


@router.get("/analytics/driver/{driver_id}")
def analytics_driver(
    driver_id: str,
    include_demo: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    data = _analytics.get_driver_analytics(db, driver_id=driver_id, include_demo=include_demo)
    if not data:
        raise HTTPException(status_code=404, detail="Driver profile not found.")
    return data


# ---- Video Analysis ----

@router.post("/video/upload")
async def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    try:
        return get_video_service().register_upload(raw, file.filename or "upload.mp4")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/video/analyse")
def analyse_video(req: VideoAnalyseRequest) -> Dict[str, Any]:
    try:
        return get_video_service().start_analysis(
            file_id=req.file_id,
            driver_id=req.driver_id,
            export_annotated=req.export_annotated,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/video/status/{job_id}")
def video_status(job_id: str) -> Dict[str, Any]:
    try:
        return get_video_service().get_job_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/video/cancel/{job_id}")
def video_cancel(job_id: str) -> Dict[str, Any]:
    try:
        return get_video_service().cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/video/download/{job_id}")
def video_download(job_id: str) -> FileResponse:
    path = get_video_service().get_annotated_path(job_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Annotated video not available.")
    return FileResponse(path, filename=path.name, media_type="video/mp4")


# ---- Reports ----

@router.post("/reports/generate", status_code=201)
def generate_report(req: ReportGenerateRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    rep = _reports.generate(
        db=db,
        report_type=req.report_type,
        file_format=req.file_format,
        session_id=req.session_id,
        driver_id=req.driver_id,
        start_date=req.start_date,
        end_date=req.end_date,
        include_demo=req.include_demo,
    )
    return {
        "id": rep.id,
        "report_type": rep.report_type,
        "file_format": rep.file_format,
        "title": rep.title,
        "created_at": rep.created_at.isoformat(),
    }


@router.get("/reports")
def list_reports(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    rows = ReportRepository(db).list_all()
    return [
        {
            "id": r.id,
            "driver_id": r.driver_id,
            "session_id": r.session_id,
            "report_type": r.report_type,
            "file_format": r.file_format,
            "title": r.title,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.get("/reports/{report_id}/download")
def download_report(report_id: str, db: Session = Depends(get_db)) -> FileResponse:
    rep = ReportRepository(db).get(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found.")
    cfg = get_config()
    resolved = (cfg.data_dir / rep.file_path).resolve()
    if not str(resolved).startswith(str(cfg.reports_dir.resolve())) or not resolved.exists():
        raise HTTPException(status_code=404, detail="Report file missing from storage.")
    return FileResponse(resolved, filename=resolved.name)


# ---- Settings ----

@router.get("/settings")
def get_settings(db: Session = Depends(get_db)) -> Dict[str, Any]:
    return SettingsRepository(db).get_settings()


@router.put("/settings")
def update_settings(req: SettingsUpdateRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    patch = req.model_dump(exclude_none=True)
    updated = SettingsRepository(db).update_settings(patch)
    get_monitoring_engine().refresh_settings(updated)
    return updated


@router.post("/settings/reset")
def reset_settings(db: Session = Depends(get_db)) -> Dict[str, Any]:
    defaults = SettingsRepository(db).reset_defaults()
    get_monitoring_engine().refresh_settings(defaults)
    return defaults
