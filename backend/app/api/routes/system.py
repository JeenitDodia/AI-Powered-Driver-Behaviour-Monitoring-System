"""System health, hardware status, device enumeration, model availability, and benchmarks."""

from __future__ import annotations

import json
import platform
from typing import Any, Dict, List

import psutil
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.config import get_config
from backend.app.core.camera_manager import enumerate_cameras
from backend.app.core.model_manager import get_model_manager
from backend.app.core.monitoring_engine import get_monitoring_engine
from backend.app.database.connection import get_db
from backend.app.database.repositories import ModelEvaluationRepository

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "unavailable",
        "monitoring_active": get_monitoring_engine().is_active(),
    }


@router.get("/system/status")
def system_status() -> Dict[str, Any]:
    mem = psutil.virtual_memory()
    mgr = get_model_manager()
    cameras = enumerate_cameras() if not get_monitoring_engine().is_active() else None
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_cores": psutil.cpu_count(logical=True),
        "memory_total_gb": round(mem.total / (1024**3), 2),
        "memory_used_gb": round(mem.used / (1024**3), 2),
        "memory_percent": mem.percent,
        "cuda": mgr.cuda_info(),
        "cameras_count": len(cameras) if cameras is not None else "In Use",
        "monitoring_active": get_monitoring_engine().is_active(),
    }


@router.get("/system/devices")
def list_devices() -> Dict[str, Any]:
    if get_monitoring_engine().is_active():
        return {"cameras": [], "note": "Stop live monitoring before probing camera devices."}
    return {"cameras": enumerate_cameras()}


@router.get("/models/status")
def models_status() -> Dict[str, Any]:
    return get_model_manager().get_models_status()


@router.get("/models/performance")
def model_performance(db: Session = Depends(get_db)) -> Dict[str, Any]:
    cfg = get_config()
    evaluations: List[Dict[str, Any]] = []

    if cfg.evaluations_dir.exists():
        for json_file in sorted(cfg.evaluations_dir.glob("*.json")):
            if json_file.name == "benchmark_latest.json":
                continue
            try:
                evaluations.append(json.loads(json_file.read_text(encoding="utf-8")))
            except Exception:
                continue

    db_evals = ModelEvaluationRepository(db).list_all()
    for row in db_evals:
        evaluations.append(
            {
                "model_name": row.model_name,
                "model_version": row.model_version,
                "dataset_name": row.dataset_name,
                "evaluated_at": row.evaluated_at.isoformat(),
                **(row.evaluation_metrics or {}),
            }
        )

    return {"evaluations": evaluations}


@router.get("/models/benchmark")
def model_benchmark(run: bool = Query(default=False)) -> Dict[str, Any]:
    cfg = get_config()
    bench_file = cfg.evaluations_dir / "benchmark_latest.json"
    if run:
        try:
            from training.benchmark import run_benchmark

            return run_benchmark(num_frames=30, save_json=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc

    if bench_file.exists():
        try:
            return json.loads(bench_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Corrupted benchmark file: {exc}") from exc
    return {"presets": []}
