"""Driver profile CRUD and optional profile photo routes (manual selection only, no face recognition)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.config import get_config
from backend.app.database.connection import get_db
from backend.app.database.repositories import DriverRepository
from backend.app.schemas.api import DriverCreate, DriverResponse, DriverUpdate

router = APIRouter(prefix="/api/drivers", tags=["drivers"])

ALLOWED_PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _serialize_driver(repo: DriverRepository, drv) -> DriverResponse:
    stats = repo.stats_for_driver(drv.id)
    return DriverResponse(
        id=drv.id,
        name=drv.name,
        profile_photo_path=drv.profile_photo_path,
        calibration_data=drv.calibration_data,
        created_at=drv.created_at,
        updated_at=drv.updated_at,
        **stats,
    )


@router.get("", response_model=List[DriverResponse])
def list_drivers(db: Session = Depends(get_db)) -> List[DriverResponse]:
    repo = DriverRepository(db)
    return [_serialize_driver(repo, drv) for drv in repo.list_all()]


@router.post("", response_model=DriverResponse, status_code=201)
def create_driver(payload: DriverCreate, db: Session = Depends(get_db)) -> DriverResponse:
    repo = DriverRepository(db)
    drv = repo.create(name=payload.name)
    return _serialize_driver(repo, drv)


@router.get("/{driver_id}", response_model=DriverResponse)
def get_driver(driver_id: str, db: Session = Depends(get_db)) -> DriverResponse:
    repo = DriverRepository(db)
    drv = repo.get(driver_id)
    if not drv:
        raise HTTPException(status_code=404, detail="Driver profile not found.")
    return _serialize_driver(repo, drv)


@router.put("/{driver_id}", response_model=DriverResponse)
def update_driver(driver_id: str, payload: DriverUpdate, db: Session = Depends(get_db)) -> DriverResponse:
    repo = DriverRepository(db)
    drv = repo.get(driver_id)
    if not drv:
        raise HTTPException(status_code=404, detail="Driver profile not found.")
    updated = repo.update(drv, name=payload.name)
    return _serialize_driver(repo, updated)


@router.delete("/{driver_id}")
def delete_driver(driver_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ok = DriverRepository(db).delete(driver_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Driver profile not found.")
    return {"deleted": True, "driver_id": driver_id}


@router.post("/{driver_id}/photo", response_model=DriverResponse)
async def upload_driver_photo(
    driver_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DriverResponse:
    repo = DriverRepository(db)
    drv = repo.get(driver_id)
    if not drv:
        raise HTTPException(status_code=404, detail="Driver profile not found.")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_PHOTO_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported image format. Use JPG, PNG, or WEBP.")

    raw = await file.read()
    if len(raw) == 0 or len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Photo must be between 1 byte and 5 MB.")

    cfg = get_config()
    photos_dir = cfg.data_dir / "driver_photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{driver_id}_{uuid.uuid4().hex[:8]}{ext}"
    target = (photos_dir / safe_name).resolve()
    if target.parent != photos_dir.resolve():
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target.write_bytes(raw)

    updated = repo.update(drv, profile_photo_path=f"driver_photos/{safe_name}")
    return _serialize_driver(repo, updated)


@router.get("/{driver_id}/photo")
def get_driver_photo(driver_id: str, db: Session = Depends(get_db)) -> FileResponse:
    drv = DriverRepository(db).get(driver_id)
    if not drv or not drv.profile_photo_path:
        raise HTTPException(status_code=404, detail="Driver photo not found.")
    cfg = get_config()
    resolved = (cfg.data_dir / drv.profile_photo_path).resolve()
    if not str(resolved).startswith(str(cfg.data_dir.resolve())) or not resolved.exists():
        raise HTTPException(status_code=404, detail="Driver photo file missing.")
    return FileResponse(resolved)
