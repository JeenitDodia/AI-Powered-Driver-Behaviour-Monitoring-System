"""Driver calibration collector validating frame quality and computing personalized baselines."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.app.database.connection import db_session_scope
from backend.app.database.repositories import CalibrationRepository


@dataclass
class CalibrationSessionState:
    driver_id: str
    duration_seconds: float
    started_at: float
    status: str = "in_progress"  # idle, in_progress, completed, failed
    message: str = "Look straight ahead naturally with eyes open."
    ear_samples: List[float] = field(default_factory=list)
    mar_samples: List[float] = field(default_factory=list)
    pitch_samples: List[float] = field(default_factory=list)
    yaw_samples: List[float] = field(default_factory=list)
    roll_samples: List[float] = field(default_factory=list)
    quality_scores: List[float] = field(default_factory=list)
    rejected_count: int = 0
    last_rejection_reason: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


class CalibrationService:
    """Collects neutral stationary facial samples and computes personal EAR/MAR/head-pose baselines."""

    MIN_REQUIRED_SAMPLES = 20

    def __init__(self) -> None:
        self._active: Optional[CalibrationSessionState] = None

    def start(self, driver_id: str, duration_seconds: float = 6.0) -> Dict[str, Any]:
        self._active = CalibrationSessionState(
            driver_id=driver_id,
            duration_seconds=max(3.0, min(20.0, float(duration_seconds))),
            started_at=time.monotonic(),
        )
        return self.get_status()

    def is_active(self) -> bool:
        return self._active is not None and self._active.status == "in_progress"

    def cancel(self) -> None:
        if self._active and self._active.status == "in_progress":
            self._active.status = "failed"
            self._active.message = "Calibration cancelled."

    def feed_sample(
        self,
        driver_status: str,
        quality: float,
        ear_avg: Optional[float],
        mar: Optional[float],
        pitch: Optional[float],
        yaw: Optional[float],
        roll: Optional[float],
    ) -> Optional[Dict[str, Any]]:
        st = self._active
        if st is None or st.status != "in_progress":
            return None

        elapsed = time.monotonic() - st.started_at

        rejection = self._validate_sample(driver_status, quality, ear_avg, mar, pitch, yaw)
        if rejection:
            st.rejected_count += 1
            st.last_rejection_reason = rejection
            st.message = rejection
        else:
            assert ear_avg is not None and mar is not None
            assert pitch is not None and yaw is not None and roll is not None
            st.ear_samples.append(float(ear_avg))
            st.mar_samples.append(float(mar))
            st.pitch_samples.append(float(pitch))
            st.yaw_samples.append(float(yaw))
            st.roll_samples.append(float(roll))
            st.quality_scores.append(float(quality))
            st.message = "Hold steady — collecting neutral baseline samples..."

        if elapsed >= st.duration_seconds:
            return self._finalize()
        return self.get_status()

    def _validate_sample(
        self,
        driver_status: str,
        quality: float,
        ear_avg: Optional[float],
        mar: Optional[float],
        pitch: Optional[float],
        yaw: Optional[float],
    ) -> Optional[str]:
        if driver_status != "Driver Detected":
            return f"Sample rejected: {driver_status}"
        if quality < 55.0:
            return "Sample rejected: Tracking quality too low — improve lighting or camera alignment."
        if ear_avg is None or mar is None or pitch is None or yaw is None:
            return "Sample rejected: Facial landmarks incomplete."
        if ear_avg < 0.16:
            return "Sample rejected: Keep eyes naturally open during calibration."
        if mar > 0.45:
            return "Sample rejected: Maintain neutral closed mouth expression."
        if abs(yaw) > 18.0 or abs(pitch) > 18.0:
            return "Sample rejected: Look straight ahead at the road/camera."
        return None

    def _finalize(self) -> Dict[str, Any]:
        st = self._active
        assert st is not None
        if len(st.ear_samples) < self.MIN_REQUIRED_SAMPLES:
            st.status = "failed"
            st.message = (
                f"Calibration failed: collected only {len(st.ear_samples)} valid samples "
                f"(minimum {self.MIN_REQUIRED_SAMPLES}). Ensure adequate lighting and look straight ahead."
            )
            return self.get_status()

        baseline_ear = float(statistics.median(st.ear_samples))
        baseline_mar = float(statistics.median(st.mar_samples))
        baseline_pitch = float(statistics.median(st.pitch_samples))
        baseline_yaw = float(statistics.median(st.yaw_samples))
        baseline_roll = float(statistics.median(st.roll_samples))
        cal_quality = float(statistics.mean(st.quality_scores))

        with db_session_scope() as db:
            repo = CalibrationRepository(db)
            profile = repo.save_profile(
                driver_id=st.driver_id,
                baseline_ear=baseline_ear,
                baseline_mar=baseline_mar,
                baseline_pitch=baseline_pitch,
                baseline_yaw=baseline_yaw,
                baseline_roll=baseline_roll,
                calibration_quality=cal_quality,
                sample_count=len(st.ear_samples),
            )
            st.result = {
                "profile_id": profile.id,
                "driver_id": st.driver_id,
                "baseline_ear": profile.baseline_ear,
                "baseline_mar": profile.baseline_mar,
                "baseline_pitch": profile.baseline_pitch,
                "baseline_yaw": profile.baseline_yaw,
                "baseline_roll": profile.baseline_roll,
                "calibration_quality": profile.calibration_quality,
                "sample_count": profile.sample_count,
            }

        st.status = "completed"
        st.message = "Driver calibration saved successfully."
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        st = self._active
        if st is None:
            return {
                "status": "idle",
                "progress_pct": 0.0,
                "valid_samples": 0,
                "rejected_samples": 0,
                "message": "No calibration running.",
                "result": None,
            }
        elapsed = max(0.0, time.monotonic() - st.started_at)
        progress = (
            100.0
            if st.status == "completed"
            else min(99.0, (elapsed / st.duration_seconds) * 100.0)
        )
        return {
            "status": st.status,
            "driver_id": st.driver_id,
            "progress_pct": round(progress, 1),
            "valid_samples": len(st.ear_samples),
            "rejected_samples": st.rejected_count,
            "last_rejection_reason": st.last_rejection_reason,
            "message": st.message,
            "result": st.result,
        }
