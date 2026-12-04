"""Live monitoring lifecycle, MJPEG frame streaming, and stationary driver calibration routes."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.app.core.monitoring_engine import get_monitoring_engine
from backend.app.database.connection import get_db
from backend.app.database.repositories import DriverRepository
from backend.app.schemas.api import (
    CalibrationResetRequest,
    CalibrationStartRequest,
    MonitoringStartRequest,
)

router = APIRouter(prefix="/api", tags=["monitoring"])


def _standby_jpeg() -> bytes:
    img = np.full((360, 640, 3), 16, dtype=np.uint8)
    cv2.putText(img, "DMS MONITORING STANDBY", (185, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (160, 180, 200), 2)
    cv2.putText(img, "Start webcam or demonstration mode from dashboard", (125, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 120, 140), 1)
    _, enc = cv2.imencode(".jpg", img)
    return enc.tobytes()


@router.post("/monitoring/start")
def start_monitoring(req: MonitoringStartRequest) -> Dict[str, Any]:
    engine = get_monitoring_engine()
    try:
        return engine.start(
            driver_id=req.driver_id,
            camera_index=req.camera_index,
            mode=req.mode,
            demo_scenario=req.demo_scenario or "mixed",
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        code = 409 if "already active" in str(exc).lower() else 503
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/monitoring/stop")
def stop_monitoring() -> Dict[str, Any]:
    return get_monitoring_engine().stop()


@router.get("/monitoring/status")
def monitoring_status() -> Dict[str, Any]:
    return get_monitoring_engine().get_status()


@router.get("/monitoring/metrics")
def monitoring_metrics() -> Dict[str, Any]:
    return get_monitoring_engine().get_telemetry()


@router.get("/monitoring/stream")
async def monitoring_stream() -> StreamingResponse:
    engine = get_monitoring_engine()
    standby = _standby_jpeg()

    async def frame_generator():
        while True:
            jpg = engine.get_latest_jpeg() if engine.is_active() else standby
            if jpg is None:
                jpg = standby
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n" + jpg + b"\r\n"
            )
            await asyncio.sleep(0.05)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/calibration/start")
def start_calibration(req: CalibrationStartRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    driver = DriverRepository(db).get(req.driver_id)
    if not driver:
        raise HTTPException(status_code=404, detail=f"Driver '{req.driver_id}' not found.")

    engine = get_monitoring_engine()
    if not engine.is_active():
        raise HTTPException(
            status_code=409,
            detail="Start live webcam monitoring before initiating stationary driver calibration.",
        )
    if engine.get_status().get("monitoring_mode") != "live_webcam":
        raise HTTPException(
            status_code=400,
            detail="Calibration requires live webcam monitoring mode.",
        )
    return engine.calibration_service.start(driver_id=req.driver_id, duration_seconds=req.duration_seconds)


@router.get("/calibration/status")
def calibration_status() -> Dict[str, Any]:
    return get_monitoring_engine().calibration_service.get_status()


@router.post("/calibration/reset")
def reset_calibration(req: CalibrationResetRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    repo = DriverRepository(db)
    driver = repo.get(req.driver_id)
    if not driver:
        raise HTTPException(status_code=404, detail=f"Driver '{req.driver_id}' not found.")
    repo.clear_calibration(driver)
    return {"reset": True, "driver_id": req.driver_id}
