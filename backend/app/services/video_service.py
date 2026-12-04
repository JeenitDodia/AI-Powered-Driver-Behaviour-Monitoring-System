"""Recorded video upload validation and background CV analysis using media timestamps."""

from __future__ import annotations

import statistics
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from backend.app.analysis.behaviour_engine import BehaviourEngine
from backend.app.config import get_config
from backend.app.core.frame_processor import FrameProcessor
from backend.app.core.model_manager import get_model_manager
from backend.app.database.connection import db_session_scope
from backend.app.database.repositories import (
    DriverRepository,
    RiskHistoryRepository,
    SessionRepository,
    SettingsRepository,
)
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class VideoJobState:
    job_id: str
    file_id: str
    input_path: Path
    original_name: str
    driver_id: Optional[str]
    export_annotated: bool
    status: str = "queued"  # queued, running, completed, cancelled, failed
    session_id: Optional[str] = None
    total_frames: int = 0
    processed_frames: int = 0
    progress_pct: float = 0.0
    eta_seconds: Optional[float] = None
    output_video_path: Optional[Path] = None
    summary: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    cancel_requested: bool = False


class VideoAnalysisService:
    """Manages secure video uploads and offline recorded-video CV jobs."""

    @property
    def _cfg(self):
        return get_config()

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._uploads: Dict[str, Dict[str, Any]] = {}
        self._jobs: Dict[str, VideoJobState] = {}

    def register_upload(self, file_bytes: bytes, original_filename: str) -> Dict[str, Any]:
        ext = Path(original_filename).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}")

        max_bytes = int(self._cfg.max_upload_size_mb) * 1024 * 1024
        if len(file_bytes) == 0:
            raise ValueError("Uploaded video file is empty.")
        if len(file_bytes) > max_bytes:
            raise ValueError(f"Uploaded file exceeds {self._cfg.max_upload_size_mb} MB limit.")

        file_id = f"vid_{uuid.uuid4().hex[:12]}"
        safe_name = f"{file_id}{ext}"
        self._cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        dest_path = (self._cfg.uploads_dir / safe_name).resolve()
        if dest_path.parent != self._cfg.uploads_dir.resolve():
            raise ValueError("Invalid upload path.")

        dest_path.write_bytes(file_bytes)

        cap = cv2.VideoCapture(str(dest_path))
        if not cap.isOpened():
            dest_path.unlink(missing_ok=True)
            raise ValueError("Video file could not be decoded by OpenCV. Check codec compatibility.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()

        if frame_count <= 0 or width <= 0 or height <= 0:
            dest_path.unlink(missing_ok=True)
            raise ValueError("Video contains no readable frames.")

        info = {
            "file_id": file_id,
            "original_name": Path(original_filename).name,
            "path": dest_path,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": round(frame_count / fps, 2),
        }
        with self._lock:
            self._uploads[file_id] = info
        return {k: v for k, v in info.items() if k != "path"}

    def start_analysis(
        self,
        file_id: str,
        driver_id: Optional[str] = None,
        export_annotated: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            up = self._uploads.get(file_id)
            if not up:
                raise KeyError(f"Uploaded video '{file_id}' not found.")

            job_id = f"job_{uuid.uuid4().hex[:10]}"
            job = VideoJobState(
                job_id=job_id,
                file_id=file_id,
                input_path=up["path"],
                original_name=up["original_name"],
                driver_id=driver_id,
                export_annotated=export_annotated,
                total_frames=up["frame_count"],
            )
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id,),
            name=f"dms-video-{job_id}",
            daemon=True,
        )
        thread.start()
        return self.get_job_status(job_id)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Video analysis job '{job_id}' not found.")
            job.cancel_requested = True
            return self.get_job_status(job_id)

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Video analysis job '{job_id}' not found.")
            return {
                "job_id": job.job_id,
                "file_id": job.file_id,
                "status": job.status,
                "session_id": job.session_id,
                "total_frames": job.total_frames,
                "processed_frames": job.processed_frames,
                "progress_pct": round(job.progress_pct, 1),
                "eta_seconds": job.eta_seconds,
                "annotated_available": bool(job.output_video_path and job.output_video_path.exists()),
                "summary": job.summary,
                "events": job.events,
                "error": job.error,
            }

    def get_annotated_path(self, job_id: str) -> Optional[Path]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or not job.output_video_path or not job.output_video_path.exists():
                return None
            return job.output_video_path

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"

        processor: Optional[FrameProcessor] = None
        writer: Optional[cv2.VideoWriter] = None
        cap: Optional[cv2.VideoCapture] = None
        session_id: Optional[str] = None

        try:
            with db_session_scope() as db:
                settings = SettingsRepository(db).get_settings()
                calibration_data = None
                if job.driver_id:
                    drv = DriverRepository(db).get(job.driver_id)
                    if drv:
                        calibration_data = drv.calibration_data
                session_rec = SessionRepository(db).create(
                    monitoring_mode="recorded_video",
                    driver_id=job.driver_id,
                    source_name=job.original_name,
                    metadata_json={"job_id": job_id},
                )
                session_id = session_rec.id

            with self._lock:
                job.session_id = session_id

            model_mgr = get_model_manager()
            behaviour_engine = BehaviourEngine(
                session_id=session_id,
                driver_id=job.driver_id,
                settings=settings,
                calibration_data=calibration_data,
                alert_service=None,
                persist_to_db=True,
                emit_audio=False,
                model_availability=model_mgr.get_availability_flags(),
            )
            processor = FrameProcessor(
                model_manager=model_mgr,
                behaviour_engine=behaviour_engine,
                settings=settings,
            )

            cap = cv2.VideoCapture(str(job.input_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 0.0 or fps > 240.0:
                fps = 25.0
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or job.total_frames or 1))
            out_path: Optional[Path] = None
            if job.export_annotated:
                out_path = self._cfg.uploads_dir / f"{job.job_id}_annotated.mp4"
                with self._lock:
                    job.output_video_path = out_path

            frame_idx = 0
            valid_duration = 0.0
            risk_samples: List[float] = []
            last_risk_media_ts = -1.0
            wall_start = time.monotonic()

            while True:
                if job.cancel_requested:
                    behaviour_engine.event_manager.resolve_all(frame_idx / fps)
                    with db_session_scope() as db:
                        SessionRepository(db).finalize(
                            session_id=session_id,
                            duration=frame_idx / fps,
                            valid_monitoring_duration=valid_duration,
                            average_risk_score=statistics.mean(risk_samples) if risk_samples else None,
                            maximum_risk_score=max(risk_samples) if risk_samples else None,
                            total_events=behaviour_engine.event_manager.total_confirmed_events,
                            status="cancelled",
                        )
                    with self._lock:
                        job.status = "cancelled"
                        job.events = list(behaviour_engine.event_manager.recent_event_records)
                    return

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                # Use exact video media timestamp rather than wall-clock time
                media_ts = frame_idx / fps
                annotated, analysis, _face, _lat = processor.process(frame, timestamp=media_ts)

                if out_path is not None:
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            str(out_path),
                            fourcc,
                            fps,
                            (annotated.shape[1], annotated.shape[0]),
                        )
                    writer.write(annotated)

                if analysis.get("monitoring_available"):
                    valid_duration += 1.0 / fps

                risk_score = analysis.get("risk", {}).get("score")
                if risk_score is not None:
                    risk_samples.append(float(risk_score))

                if (media_ts - last_risk_media_ts) >= 1.0:
                    last_risk_media_ts = media_ts
                    with db_session_scope() as db:
                        RiskHistoryRepository(db).add_sample(
                            session_id=session_id,
                            risk_score=risk_score,
                            risk_category=analysis["risk"]["category"],
                            risk_breakdown=analysis["risk"].get("breakdown", {}),
                            monitoring_available=bool(analysis["monitoring_available"]),
                        )

                frame_idx += 1
                elapsed_wall = max(0.05, time.monotonic() - wall_start)
                proc_fps = frame_idx / elapsed_wall
                remaining = max(0, total_frames - frame_idx)
                eta = round(remaining / proc_fps, 1) if proc_fps > 0 else None

                with self._lock:
                    job.processed_frames = frame_idx
                    job.total_frames = max(total_frames, frame_idx)
                    job.progress_pct = min(99.5, (frame_idx / max(1, total_frames)) * 100.0)
                    job.eta_seconds = eta

            final_media_ts = frame_idx / fps
            behaviour_engine.event_manager.resolve_all(final_media_ts)

            avg_risk = round(statistics.mean(risk_samples), 2) if risk_samples else None
            max_risk = round(max(risk_samples), 2) if risk_samples else None
            total_events = behaviour_engine.event_manager.total_confirmed_events

            with db_session_scope() as db:
                SessionRepository(db).finalize(
                    session_id=session_id,
                    duration=final_media_ts,
                    valid_monitoring_duration=valid_duration,
                    average_risk_score=avg_risk,
                    maximum_risk_score=max_risk,
                    total_events=total_events,
                    status="completed",
                )

            with self._lock:
                job.status = "completed"
                job.progress_pct = 100.0
                job.eta_seconds = 0.0
                job.events = list(behaviour_engine.event_manager.recent_event_records)
                job.summary = {
                    "duration_seconds": round(final_media_ts, 2),
                    "valid_monitoring_duration": round(valid_duration, 2),
                    "average_risk_score": avg_risk,
                    "maximum_risk_score": max_risk,
                    "total_events": total_events,
                }
        except Exception as exc:
            logger.exception("Video analysis job %s failed: %s", job_id, exc)
            if session_id:
                try:
                    with db_session_scope() as db:
                        SessionRepository(db).finalize(
                            session_id=session_id,
                            duration=0.0,
                            valid_monitoring_duration=0.0,
                            average_risk_score=None,
                            maximum_risk_score=None,
                            total_events=0,
                            status="failed",
                            metadata_patch={"error": str(exc)},
                        )
                except Exception:
                    pass
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if processor is not None:
                processor.close()


_VIDEO_SERVICE: Optional[VideoAnalysisService] = None


def get_video_service() -> VideoAnalysisService:
    global _VIDEO_SERVICE
    if _VIDEO_SERVICE is None:
        _VIDEO_SERVICE = VideoAnalysisService()
    return _VIDEO_SERVICE
