"""Thread-safe real-time MonitoringEngine coordinating webcam or demo sessions, WebSocket telemetry, and MJPEG."""

from __future__ import annotations

import math
import statistics
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.app.analysis.behaviour_engine import BehaviourEngine, DetectorBundleInput
from backend.app.core.camera_manager import CameraManager
from backend.app.core.frame_processor import FrameProcessor
from backend.app.core.model_manager import get_model_manager
from backend.app.database.connection import db_session_scope
from backend.app.database.repositories import (
    DriverRepository,
    RiskHistoryRepository,
    SessionRepository,
    SettingsRepository,
)
from backend.app.services.alert_service import AlertService
from backend.app.services.calibration_service import CalibrationService
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


class MonitoringEngine:
    """Manages active webcam monitoring or explicitly-labelled demonstration mode."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._active: bool = False
        self._session_id: Optional[str] = None
        self._driver_id: Optional[str] = None
        self._mode: str = "live_webcam"
        self._demo_scenario: str = "mixed"
        self._camera_index: int = 0
        self._started_mono: float = 0.0
        self._valid_duration: float = 0.0
        self._risk_samples: List[float] = []
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Dict[str, Any] = {
            "active": False,
            "session_id": None,
            "monitoring_mode": None,
            "fps": 0.0,
            "inference_latency_ms": 0.0,
            "session_duration_seconds": 0.0,
            "frame": None,
            "recent_alerts": [],
        }

        self.alert_service = AlertService()
        self.calibration_service = CalibrationService()
        self._behaviour_engine: Optional[BehaviourEngine] = None
        self._frame_processor: Optional[FrameProcessor] = None
        self._camera_manager: Optional[CameraManager] = None

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "session_id": self._session_id,
                "driver_id": self._driver_id,
                "monitoring_mode": self._mode if self._active else None,
                "camera_index": self._camera_index if self._active else None,
                "session_duration_seconds": round(time.monotonic() - self._started_mono, 1) if self._active else 0.0,
            }

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._latest_telemetry)
            snap["recent_alerts"] = self.alert_service.get_recent_alerts(limit=15)
            snap["calibration"] = self.calibration_service.get_status()
            return snap

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def refresh_settings(self, settings: Dict[str, Any]) -> None:
        with self._lock:
            self.alert_service.update_settings(settings)
            if self._frame_processor is not None:
                self._frame_processor.update_settings(settings)
            elif self._behaviour_engine is not None:
                self._behaviour_engine.update_settings(settings)

    def start(
        self,
        driver_id: Optional[str] = None,
        camera_index: Optional[int] = None,
        mode: str = "live_webcam",
        demo_scenario: str = "mixed",
    ) -> Dict[str, Any]:
        with self._lock:
            if self._active:
                raise RuntimeError("A monitoring session is already active. Stop the current session first.")

            with db_session_scope() as db:
                settings = SettingsRepository(db).get_settings()
                calibration_data = None
                if driver_id:
                    drv = DriverRepository(db).get(driver_id)
                    if not drv:
                        raise ValueError(f"Driver profile '{driver_id}' not found.")
                    calibration_data = drv.calibration_data

                cam_idx = (
                    camera_index
                    if camera_index is not None
                    else int(settings.get("camera", {}).get("device_index", 0))
                )
                session_rec = SessionRepository(db).create(
                    monitoring_mode=mode,
                    driver_id=driver_id,
                    source_name=f"camera:{cam_idx}" if mode == "live_webcam" else f"demo:{demo_scenario}",
                    metadata_json={
                        "preset": settings.get("performance_preset", "balanced"),
                        "demo_scenario": demo_scenario if mode == "demo_simulation" else None,
                    },
                )
                session_id = session_rec.id

            self.alert_service.update_settings(settings)
            self.alert_service.clear_history()

            model_mgr = get_model_manager()
            availability = model_mgr.get_availability_flags()

            if mode == "live_webcam":
                cam_cfg = settings.get("camera", {})
                frozen_s = float(settings.get("thresholds", {}).get("frozen_frame_seconds", 3.0))
                cam_mgr = CameraManager(frozen_threshold_seconds=frozen_s)
                ok, err = cam_mgr.open(
                    device_index=cam_idx,
                    width=int(cam_cfg.get("frame_width", 640)),
                    height=int(cam_cfg.get("frame_height", 480)),
                    target_fps=int(cam_cfg.get("target_fps", 20)),
                )
                if not ok:
                    with db_session_scope() as db:
                        SessionRepository(db).finalize(
                            session_id=session_id,
                            duration=0.0,
                            valid_monitoring_duration=0.0,
                            average_risk_score=None,
                            maximum_risk_score=None,
                            total_events=0,
                            status="failed",
                            metadata_patch={"error": err},
                        )
                    raise RuntimeError(err or "Failed opening camera device.")
                self._camera_manager = cam_mgr
            else:
                self._camera_manager = None

            self._behaviour_engine = BehaviourEngine(
                session_id=session_id,
                driver_id=driver_id,
                settings=settings,
                calibration_data=calibration_data,
                alert_service=self.alert_service,
                persist_to_db=True,
                emit_audio=(mode == "live_webcam"),
                model_availability=availability,
            )

            if mode == "live_webcam":
                self._frame_processor = FrameProcessor(
                    model_manager=model_mgr,
                    behaviour_engine=self._behaviour_engine,
                    settings=settings,
                )
            else:
                self._frame_processor = None

            self._active = True
            self._session_id = session_id
            self._driver_id = driver_id
            self._mode = mode
            self._demo_scenario = demo_scenario
            self._camera_index = cam_idx
            self._started_mono = time.monotonic()
            self._valid_duration = 0.0
            self._risk_samples = []
            self._latest_jpeg = None
            self._latest_telemetry = {
                "active": True,
                "session_id": session_id,
                "driver_id": driver_id,
                "monitoring_mode": mode,
                "fps": 0.0,
                "inference_latency_ms": 0.0,
                "session_duration_seconds": 0.0,
                "frame": None,
            }
            self._stop_event.clear()

            target = self._live_loop if mode == "live_webcam" else self._demo_loop
            self._worker_thread = threading.Thread(target=target, name="dms-monitoring-loop", daemon=True)
            self._worker_thread.start()
            return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if not self._active:
                return {"stopped": False, "message": "No monitoring session active."}
            self._stop_event.set()
            thread = self._worker_thread

        if thread is not None and thread.is_alive():
            thread.join(timeout=4.0)

        self._cleanup_after_stop(status="stopped")
        return {"stopped": True, "session_id": self._session_id}

    def _cleanup_after_stop(self, status: str = "completed") -> None:
        with self._lock:
            now = time.monotonic()
            if self._behaviour_engine is not None:
                self._behaviour_engine.event_manager.resolve_all(now)
                total_events = self._behaviour_engine.event_manager.total_confirmed_events
            else:
                total_events = 0

            if self._frame_processor is not None:
                self._frame_processor.close()
                self._frame_processor = None

            if self._camera_manager is not None:
                self._camera_manager.close()
                self._camera_manager = None

            self.calibration_service.cancel()

            duration = max(0.0, now - self._started_mono) if self._started_mono > 0 else 0.0
            avg_risk = round(statistics.mean(self._risk_samples), 2) if self._risk_samples else None
            max_risk = round(max(self._risk_samples), 2) if self._risk_samples else None

            if self._session_id:
                try:
                    with db_session_scope() as db:
                        SessionRepository(db).finalize(
                            session_id=self._session_id,
                            duration=duration,
                            valid_monitoring_duration=self._valid_duration,
                            average_risk_score=avg_risk,
                            maximum_risk_score=max_risk,
                            total_events=total_events,
                            status=status,
                        )
                except Exception as exc:
                    logger.error("Failed finalizing session %s: %s", self._session_id, exc)

            self._active = False
            self._worker_thread = None
            self._latest_telemetry = {
                "active": False,
                "session_id": self._session_id,
                "monitoring_mode": None,
                "fps": 0.0,
                "inference_latency_ms": 0.0,
                "session_duration_seconds": round(duration, 1),
                "frame": None,
                "recent_alerts": self.alert_service.get_recent_alerts(limit=15),
            }

    def _live_loop(self) -> None:
        last_seq = -1
        last_tick = time.monotonic()
        last_db_risk_sample = 0.0
        fps_ema = 0.0

        try:
            while not self._stop_event.is_set():
                assert self._camera_manager is not None
                assert self._frame_processor is not None

                with db_session_scope() as db:
                    target_fps = max(5, int(SettingsRepository(db).get_settings().get("camera", {}).get("target_fps", 20)))
                frame_period = 1.0 / target_fps

                loop_start = time.monotonic()
                frame, _ts, seq, cam_err = self._camera_manager.read_latest()
                if frame is None and cam_err is None:
                    time.sleep(0.02)
                    continue
                if seq == last_seq and cam_err is None:
                    time.sleep(0.01)
                    continue
                last_seq = seq

                annotated, analysis, face_out, latency_ms = self._frame_processor.process(
                    frame, timestamp=loop_start, camera_error=cam_err
                )

                # Feed stationary calibration if active
                if self.calibration_service.is_active():
                    cal_st = self.calibration_service.feed_sample(
                        driver_status=face_out.driver_status,
                        quality=face_out.monitoring_quality,
                        ear_avg=face_out.ear_avg,
                        mar=face_out.mar,
                        pitch=face_out.pitch_deg,
                        yaw=face_out.yaw_deg,
                        roll=face_out.roll_deg,
                    )
                    if cal_st and cal_st.get("status") == "completed" and cal_st.get("result"):
                        assert self._behaviour_engine is not None
                        self._behaviour_engine.update_calibration(cal_st["result"])

                dt = max(1e-3, loop_start - last_tick)
                last_tick = loop_start
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.8 * fps_ema + 0.2 * inst_fps)

                if analysis.get("monitoring_available"):
                    self._valid_duration += min(dt, 0.5)

                risk_score = analysis.get("risk", {}).get("score")
                if risk_score is not None:
                    self._risk_samples.append(float(risk_score))

                if (loop_start - last_db_risk_sample) >= 1.0 and self._session_id:
                    last_db_risk_sample = loop_start
                    try:
                        with db_session_scope() as db:
                            RiskHistoryRepository(db).add_sample(
                                session_id=self._session_id,
                                risk_score=risk_score,
                                risk_category=analysis["risk"]["category"],
                                risk_breakdown=analysis["risk"].get("breakdown", {}),
                                monitoring_available=bool(analysis["monitoring_available"]),
                            )
                    except Exception as exc:
                        logger.debug("Skipping risk sample DB write: %s", exc)

                ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                with self._lock:
                    if ok:
                        self._latest_jpeg = enc.tobytes()
                    self._latest_telemetry = {
                        "active": True,
                        "session_id": self._session_id,
                        "driver_id": self._driver_id,
                        "monitoring_mode": "live_webcam",
                        "fps": round(fps_ema, 1),
                        "inference_latency_ms": round(latency_ms, 1),
                        "session_duration_seconds": round(loop_start - self._started_mono, 1),
                        "frame": analysis,
                    }

                elapsed = time.monotonic() - loop_start
                if elapsed < frame_period:
                    time.sleep(frame_period - elapsed)
        except Exception as exc:
            logger.exception("Monitoring loop error: %s", exc)
            self._cleanup_after_stop(status="failed")

    def _demo_loop(self) -> None:
        """
        Explicitly labelled Demonstration Mode simulating realistic temporal behaviour scenarios
        through the real BehaviourEngine, RiskScorer, and EventManager without faking webcam inference.
        """
        last_tick = time.monotonic()
        last_db_sample = 0.0
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                t = now - self._started_mono
                dt = max(1e-3, now - last_tick)
                last_tick = now

                bundle = self._build_demo_input(now, t)
                assert self._behaviour_engine is not None
                analysis = self._behaviour_engine.process_frame_inputs(bundle)

                if analysis.get("monitoring_available"):
                    self._valid_duration += min(dt, 0.5)
                risk_score = analysis.get("risk", {}).get("score")
                if risk_score is not None:
                    self._risk_samples.append(float(risk_score))

                if (now - last_db_sample) >= 1.0 and self._session_id:
                    last_db_sample = now
                    try:
                        with db_session_scope() as db:
                            RiskHistoryRepository(db).add_sample(
                                session_id=self._session_id,
                                risk_score=risk_score,
                                risk_category=analysis["risk"]["category"],
                                risk_breakdown=analysis["risk"].get("breakdown", {}),
                                monitoring_available=bool(analysis["monitoring_available"]),
                            )
                    except Exception:
                        pass

                canvas = self._render_demo_frame(bundle, analysis, t)
                ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                with self._lock:
                    if ok:
                        self._latest_jpeg = enc.tobytes()
                    self._latest_telemetry = {
                        "active": True,
                        "session_id": self._session_id,
                        "driver_id": self._driver_id,
                        "monitoring_mode": "demo_simulation",
                        "fps": 15.0,
                        "inference_latency_ms": 2.5,
                        "session_duration_seconds": round(t, 1),
                        "frame": analysis,
                    }

                time.sleep(1.0 / 15.0)
        except Exception as exc:
            logger.exception("Demo loop error: %s", exc)
            self._cleanup_after_stop(status="failed")

    def _build_demo_input(self, timestamp: float, elapsed: float) -> DetectorBundleInput:
        phase = elapsed % 28.0
        ear = 0.29 + 0.02 * math.sin(elapsed * 2.0)
        mar = 0.08
        yaw = 2.0 * math.sin(elapsed * 0.6)
        pitch = 1.5 * math.cos(elapsed * 0.5)
        phone_active = False
        eating_active = False

        scen = self._demo_scenario
        if scen == "drowsy" or (scen == "mixed" and 5.0 <= phase < 10.0):
            ear = 0.14
        elif scen == "distracted" or (scen == "mixed" and 12.0 <= phase < 17.0):
            yaw = 31.0
        elif scen == "phone_and_yawn" or (scen == "mixed" and 19.0 <= phase < 24.5):
            mar = 0.78 if phase < 22.0 else 0.12
            phone_active = True

        return DetectorBundleInput(
            timestamp=timestamp,
            driver_status="Driver Detected",
            monitoring_quality=92.0,
            brightness=126.0,
            face_detected=True,
            face_box=[210, 110, 430, 350],
            ear_left=ear,
            ear_right=ear,
            ear_avg=ear,
            mar=mar,
            pitch_deg=round(pitch, 2),
            yaw_deg=round(yaw, 2),
            roll_deg=0.5,
            gaze_offset={"horizontal": round(yaw / 90.0, 3), "vertical": 0.0},
            phone_near_driver=phone_active,
            phone_confidence=0.89 if phone_active else None,
            eating_near_mouth=eating_active,
        )

    def _render_demo_frame(
        self, bundle: DetectorBundleInput, analysis: Dict[str, Any], elapsed: float
    ) -> np.ndarray:
        frame = np.full((480, 640, 3), 18, dtype=np.uint8)
        cx = int(320 + (bundle.yaw_deg or 0) * 2.2)
        cy = 235

        cv2.rectangle(frame, (64, 24), (576, 468), (200, 180, 40), 1)
        cv2.ellipse(frame, (cx, cy), (90, 118), 0, 0, 360, (70, 95, 125), 2)

        eye_h = 2 if (bundle.ear_avg or 0.3) < 0.21 else 10
        cv2.ellipse(frame, (cx - 34, cy - 26), (18, eye_h), 0, 0, 360, (0, 235, 255), 2)
        cv2.ellipse(frame, (cx + 34, cy - 26), (18, eye_h), 0, 0, 360, (0, 235, 255), 2)

        mouth_h = 22 if (bundle.mar or 0.1) > 0.55 else 5
        cv2.ellipse(frame, (cx, cy + 48), (28, mouth_h), 0, 0, 360, (255, 190, 70), 2)

        if bundle.phone_near_driver:
            cv2.rectangle(frame, (cx + 75, cy + 10), (cx + 125, cy + 95), (60, 175, 255), 2)
            cv2.putText(frame, "SIMULATED PHONE 0.89", (cx + 60, cy + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 175, 255), 1)

        cv2.rectangle(frame, (0, 0), (640, 34), (180, 110, 10), -1)
        cv2.putText(
            frame,
            "DEMONSTRATION MODE — SIMULATED TELEMETRY (NOT LIVE CAMERA)",
            (18, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )
        risk_val = analysis.get("risk", {}).get("score")
        cv2.putText(
            frame,
            f"t={elapsed:.1f}s | Status: {analysis.get('drowsiness_status')} | Risk: {risk_val}",
            (18, 458),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 225, 255),
            1,
        )
        return frame


_MONITORING_ENGINE: Optional[MonitoringEngine] = None


def get_monitoring_engine() -> MonitoringEngine:
    global _MONITORING_ENGINE
    if _MONITORING_ENGINE is None:
        _MONITORING_ENGINE = MonitoringEngine()
    return _MONITORING_ENGINE
