"""Central Driver Behaviour Analysis Engine combining CV detections, temporal trackers, events, and risk scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.analysis.event_manager import EventManager
from backend.app.analysis.risk_scoring import RiskScorer
from backend.app.analysis.temporal_analyser import (
    BlinkAndPerclosTracker,
    DistractionTracker,
    YawnTracker,
)
from backend.app.services.alert_service import AlertService


@dataclass
class DetectorBundleInput:
    """Normalized per-frame inputs collected from CV detectors."""

    timestamp: float
    driver_status: str  # Driver Detected, Driver Not Detected, Face Obstructed, Poor Lighting, Camera Misaligned, Monitoring Unavailable
    monitoring_quality: float  # 0.0 to 100.0
    brightness: float
    face_detected: bool
    face_box: Optional[List[int]] = None  # [x1, y1, x2, y2]
    landmarks_norm: Optional[List[List[float]]] = None  # subset/preview or normalized points
    ear_left: Optional[float] = None
    ear_right: Optional[float] = None
    ear_avg: Optional[float] = None
    mar: Optional[float] = None
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    gaze_offset: Optional[Dict[str, float]] = None
    pose_available: bool = False
    hand_points_norm: List[List[float]] = field(default_factory=list)
    mouth_center_norm: Optional[List[float]] = None
    object_detections: List[Dict[str, Any]] = field(default_factory=list)
    phone_near_driver: bool = False
    phone_confidence: Optional[float] = None
    phone_idle_present: bool = False
    eating_near_mouth: bool = False
    eating_confidence: Optional[float] = None
    eating_idle_present: bool = False
    seatbelt_status: str = "Seat Belt Status Unknown"  # Detected, Not Detected, Unknown, Custom Model Required
    seatbelt_confidence: Optional[float] = None
    smoking_status: str = "Custom Model Required"
    smoking_near_mouth: bool = False
    smoking_confidence: Optional[float] = None
    activity_label: Optional[str] = None
    activity_confidence: Optional[float] = None
    camera_error: Optional[str] = None


class BehaviourEngine:
    """Aggregates raw CV measurements into verified behavioural states, events, alerts, and heuristic risk."""

    def __init__(
        self,
        session_id: Optional[str],
        driver_id: Optional[str],
        settings: Dict[str, Any],
        calibration_data: Optional[Dict[str, Any]] = None,
        alert_service: Optional[AlertService] = None,
        persist_to_db: bool = True,
        emit_audio: bool = True,
        model_availability: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.settings = settings
        self.calibration_data = calibration_data or {}
        self.model_availability = model_availability or {}
        thresholds = settings.get("thresholds", {})

        self.blink_tracker = BlinkAndPerclosTracker(
            perclos_window_seconds=float(thresholds.get("perclos_window_seconds", 60.0)),
            blink_max_duration=float(thresholds.get("blink_max_duration_seconds", 0.4)),
        )
        self.yawn_tracker = YawnTracker(
            yawn_min_duration=float(thresholds.get("yawn_min_duration_seconds", 1.2)),
            yawn_window_seconds=float(thresholds.get("yawn_window_seconds", 300.0)),
        )
        self.distraction_tracker = DistractionTracker()
        self.risk_scorer = RiskScorer(weights=settings.get("risk_weights", {}))
        self.event_manager = EventManager(
            session_id=session_id,
            driver_id=driver_id,
            settings=settings,
            alert_service=alert_service,
            persist_to_db=persist_to_db,
            emit_audio=emit_audio,
        )
        self._phone_started_at: Optional[float] = None
        self._phone_last_seen_at: Optional[float] = None

    def update_settings(self, settings: Dict[str, Any]) -> None:
        self.settings = settings
        thresholds = settings.get("thresholds", {})
        self.blink_tracker.perclos_window_seconds = float(thresholds.get("perclos_window_seconds", 60.0))
        self.blink_tracker.blink_max_duration = float(thresholds.get("blink_max_duration_seconds", 0.4))
        self.yawn_tracker.yawn_min_duration = float(thresholds.get("yawn_min_duration_seconds", 1.2))
        self.yawn_tracker.yawn_window_seconds = float(thresholds.get("yawn_window_seconds", 300.0))
        self.risk_scorer.update_weights(settings.get("risk_weights", {}))
        self.event_manager.update_settings(settings)

    def update_calibration(self, calibration_data: Optional[Dict[str, Any]]) -> None:
        self.calibration_data = calibration_data or {}

    def _effective_ear_threshold(self) -> float:
        thresholds = self.settings.get("thresholds", {})
        default_ear = float(thresholds.get("ear_threshold", 0.21))
        base_ear = self.calibration_data.get("baseline_ear")
        if base_ear is not None and float(base_ear) > 0.12:
            ratio = float(thresholds.get("ear_calibration_ratio", 0.76))
            return max(0.14, min(0.32, float(base_ear) * ratio))
        return default_ear

    def _effective_mar_threshold(self) -> float:
        thresholds = self.settings.get("thresholds", {})
        default_mar = float(thresholds.get("mar_threshold", 0.46))
        base_mar = self.calibration_data.get("baseline_mar")
        if base_mar is not None and 0.01 <= float(base_mar) <= 0.35:
            return max(default_mar, float(base_mar) + 0.32)
        return default_mar

    def process_frame_inputs(
        self,
        inputs: DetectorBundleInput,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        modules = self.settings.get("modules", {})
        thresholds = self.settings.get("thresholds", {})

        driver_assessable = inputs.driver_status == "Driver Detected" and inputs.face_detected
        ear_threshold = self._effective_ear_threshold()
        mar_threshold = self._effective_mar_threshold()

        base_pitch = float(self.calibration_data.get("baseline_pitch", 0.0))
        base_yaw = float(self.calibration_data.get("baseline_yaw", 0.0))

        # 1. Drowsiness & Blinks
        drowsiness_enabled = bool(modules.get("drowsiness", True))
        blink_info = self.blink_tracker.update(
            timestamp=inputs.timestamp,
            ear=inputs.ear_avg,
            ear_threshold=ear_threshold,
            pitch_deg=inputs.pitch_deg,
            assessable=driver_assessable and drowsiness_enabled,
        )

        # 2. Yawning
        yawn_enabled = bool(modules.get("yawning", True))
        yawn_info = self.yawn_tracker.update(
            timestamp=inputs.timestamp,
            mar=inputs.mar,
            mar_threshold=mar_threshold,
            assessable=driver_assessable and yawn_enabled,
        )

        # 3. Distraction / Head Pose
        distraction_enabled = bool(modules.get("distraction", True))
        distraction_info = self.distraction_tracker.update(
            timestamp=inputs.timestamp,
            pitch=inputs.pitch_deg,
            yaw=inputs.yaw_deg,
            roll=inputs.roll_deg,
            baseline_pitch=base_pitch,
            baseline_yaw=base_yaw,
            yaw_thresh=float(thresholds.get("head_yaw_threshold_deg", 24.0)),
            pitch_down_thresh=float(thresholds.get("head_pitch_down_threshold_deg", 18.0)),
            pitch_up_thresh=float(thresholds.get("head_pitch_up_threshold_deg", 20.0)),
            confirm_seconds=float(thresholds.get("distraction_duration_seconds", 2.0)),
            assessable=driver_assessable and distraction_enabled,
        )

        # Evaluate statuses cleanly
        closure_dur = float(blink_info["eye_closure_duration"])
        perclos = float(blink_info["perclos"])
        nodding = bool(blink_info["nodding_detected"])
        recent_yawns = int(yawn_info["recent_yawn_count"])
        repeated_yawn_limit = int(thresholds.get("repeated_yawn_count", 2))
        eye_warn_s = float(thresholds.get("eye_closure_warning_seconds", 1.2))
        eye_crit_s = float(thresholds.get("eye_closure_critical_seconds", 2.0))
        perclos_warn = float(thresholds.get("perclos_warning_threshold", 0.2))
        perclos_crit = float(thresholds.get("perclos_critical_threshold", 0.35))

        if not driver_assessable or not drowsiness_enabled:
            drowsiness_status = "Unable to Assess"
        elif closure_dur >= eye_crit_s or perclos >= perclos_crit:
            drowsiness_status = "Critical Eye Closure"
        elif closure_dur >= eye_warn_s or perclos >= perclos_warn or nodding:
            drowsiness_status = "Drowsiness Warning"
        elif recent_yawns >= repeated_yawn_limit or perclos >= max(0.1, perclos_warn * 0.65):
            drowsiness_status = "Possible Fatigue"
        else:
            drowsiness_status = "Alert"

        # Module availability checks for optional custom models
        seatbelt_available = bool(self.model_availability.get("seatbelt", False))
        smoking_available = bool(self.model_availability.get("smoking", False))

        seatbelt_status = (
            inputs.seatbelt_status
            if (modules.get("seatbelt", True) and seatbelt_available)
            else ("Disabled" if not modules.get("seatbelt", True) else "Custom Model Required")
        )
        smoking_status = (
            inputs.smoking_status
            if (modules.get("smoking", False) and smoking_available)
            else ("Disabled" if not modules.get("smoking", False) else "Custom Model Required")
        )

        # Monitoring availability: usable if driver detected OR YOLO/camera itself is healthy?
        # Wait: per Section 7: "If monitoring is unavailable, display unavailable or stale rather than zero risk."
        # When camera fails / poor lighting / face obstructed / driver absent, face-dependent monitoring is unavailable.
        monitoring_available = driver_assessable

        # Compute Risk Dimensions (anti-double-counting: combine drowsiness signals into single 'drowsiness' dim)
        active_dimensions: Dict[str, Dict[str, float]] = {}
        if monitoring_available:
            drowsy_intensity = 0.0
            if closure_dur >= eye_crit_s or perclos >= perclos_crit:
                drowsy_intensity = 1.0
            elif closure_dur >= eye_warn_s or perclos >= perclos_warn or nodding:
                drowsy_intensity = 0.72
            elif perclos >= 0.12:
                drowsy_intensity = 0.35
            if drowsy_intensity > 0:
                active_dimensions["drowsiness"] = {
                    "intensity": drowsy_intensity,
                    "duration": closure_dur,
                }

            if recent_yawns >= repeated_yawn_limit or yawn_info["is_yawning"]:
                yawn_intensity = min(1.0, 0.5 + 0.25 * max(0, recent_yawns - 1))
                active_dimensions["yawning"] = {
                    "intensity": yawn_intensity,
                    "duration": float(yawn_info["yawn_duration"]),
                }

            if distraction_info["is_distracted"]:
                active_dimensions["distraction"] = {
                    "intensity": 0.8,
                    "duration": float(distraction_info["distraction_duration"]),
                }

            if modules.get("phone_usage", True) and inputs.phone_near_driver:
                active_dimensions["phone_usage"] = {
                    "intensity": 0.9,
                    "duration": 1.0,
                }

            if seatbelt_available and modules.get("seatbelt", True) and seatbelt_status == "Seat Belt Not Detected":
                active_dimensions["seatbelt_absent"] = {
                    "intensity": 0.85,
                    "duration": 1.0,
                }

            if smoking_available and modules.get("smoking", False) and inputs.smoking_near_mouth:
                active_dimensions["smoking"] = {
                    "intensity": 0.75,
                    "duration": 1.0,
                }

            if modules.get("eating_drinking", True) and inputs.eating_near_mouth:
                active_dimensions["eating_drinking"] = {
                    "intensity": 0.65,
                    "duration": 1.0,
                }

        risk_info = self.risk_scorer.compute(
            timestamp=inputs.timestamp,
            monitoring_available=monitoring_available,
            active_dimensions=active_dimensions,
        )

        # Track continuous mobile phone usage duration with brief occlusion grace gap
        phone_enabled = bool(modules.get("phone_usage", True))
        if phone_enabled and inputs.phone_near_driver:
            if self._phone_started_at is None:
                self._phone_started_at = inputs.timestamp
            self._phone_last_seen_at = inputs.timestamp
        elif self._phone_started_at is not None and self._phone_last_seen_at is not None:
            if (inputs.timestamp - self._phone_last_seen_at) > 0.85 or not phone_enabled:
                self._phone_started_at = None
                self._phone_last_seen_at = None
        phone_duration = round(
            max(0.0, inputs.timestamp - self._phone_started_at)
            if self._phone_started_at is not None
            else 0.0,
            3,
        )
        phone_crit_s = float(thresholds.get("phone_critical_seconds", 6.0))
        sustained_eye_alarm_s = float(thresholds.get("sustained_eye_closure_alarm_seconds", 6.0))

        # Build event lifecycle input signals
        signals: Dict[str, Dict[str, Any]] = {
            "prolonged_eye_closure": {
                "active": driver_assessable and drowsiness_enabled and closure_dur >= eye_warn_s,
                "severity": "critical" if closure_dur >= eye_crit_s else "warning",
                "confidence": 0.95 if driver_assessable else None,
                "metadata": {"ear": inputs.ear_avg, "threshold": round(ear_threshold, 3)},
            },
            "drowsiness_perclos": {
                "active": driver_assessable and drowsiness_enabled and perclos >= perclos_warn,
                "severity": "critical" if perclos >= perclos_crit else "info",
                "confidence": min(0.99, 0.6 + perclos * 0.5),
                "metadata": {"perclos": perclos},
            },
            "head_nodding": {
                "active": driver_assessable and drowsiness_enabled and nodding,
                "severity": "critical" if perclos >= perclos_warn else "warning",
                "confidence": 0.8,
                "metadata": {"pitch_deg": inputs.pitch_deg},
            },
            "yawn_detected": {
                "active": driver_assessable and yawn_enabled and (
                    bool(yawn_info["just_confirmed_yawn"]) or bool(yawn_info["is_yawning"])
                ) and recent_yawns < repeated_yawn_limit,
                "severity": "info",
                "confidence": 0.85,
                "metadata": {"yawn_count": yawn_info["yawn_count"], "mar": inputs.mar},
            },
            "repeated_yawning": {
                "active": driver_assessable and yawn_enabled and (
                    (bool(yawn_info["just_confirmed_yawn"]) and recent_yawns >= repeated_yawn_limit)
                    or (bool(yawn_info["is_yawning"]) and recent_yawns >= repeated_yawn_limit)
                ),
                "severity": "warning",
                "confidence": 0.88,
                "metadata": {"recent_yawn_count": recent_yawns, "mar": inputs.mar},
            },
            "distraction": {
                "active": driver_assessable and distraction_enabled and bool(distraction_info["is_deviated"]),
                "severity": "warning",
                "confidence": 0.85,
                "metadata": {
                    "direction": distraction_info["direction"],
                    "pitch_deg": inputs.pitch_deg,
                    "yaw_deg": inputs.yaw_deg,
                },
            },
            "phone_usage": {
                "active": phone_enabled and inputs.phone_near_driver,
                "severity": "critical" if phone_duration >= phone_crit_s else "warning",
                "confidence": inputs.phone_confidence,
                "metadata": {"driver_region_verified": True, "duration_seconds": round(phone_duration, 2)},
            },
            "seatbelt_absent": {
                "active": seatbelt_available and bool(modules.get("seatbelt", True)) and seatbelt_status == "Seat Belt Not Detected",
                "severity": "warning",
                "confidence": inputs.seatbelt_confidence,
                "metadata": {"seatbelt_status": seatbelt_status},
            },
            "smoking": {
                "active": smoking_available and bool(modules.get("smoking", False)) and inputs.smoking_near_mouth,
                "severity": "warning",
                "confidence": inputs.smoking_confidence,
                "metadata": {"smoking_status": smoking_status},
            },
            "eating_drinking": {
                "active": bool(modules.get("eating_drinking", True)) and inputs.eating_near_mouth,
                "severity": "warning",
                "confidence": inputs.eating_confidence,
                "metadata": {},
            },
            "monitoring_unavailable": {
                "active": not driver_assessable,
                "severity": "info",
                "confidence": None,
                "metadata": {"reason": inputs.driver_status, "camera_error": inputs.camera_error},
            },
        }

        emitted_alerts = self.event_manager.process_signals(
            timestamp=inputs.timestamp,
            signals=signals,
            risk_breakdown=risk_info.get("breakdown", {}),
            frame_bgr=frame_bgr,
        )

        # Escalate to BIG Level 3 critical siren + stop-car voice alert after >6s eye closure or phone use
        alert_svc = self.event_manager.alert_service
        if alert_svc is not None:
            if driver_assessable and drowsiness_enabled and closure_dur >= sustained_eye_alarm_s:
                eye_crit_alert = alert_svc.trigger(
                    event_type="prolonged_eye_closure",
                    severity="critical",
                    message=(
                        f"Critical alert! Eyes closed for {closure_dur:.1f} seconds. "
                        "Please stop the car safely and take a rest immediately!"
                    ),
                    timestamp=inputs.timestamp,
                    emit_audio=self.event_manager.emit_audio,
                    metadata={"eye_closure_duration": round(closure_dur, 2), "threshold_seconds": sustained_eye_alarm_s},
                    cooldown_key="sustained_eye_closure_6s",
                    cooldown_override=8.0,
                )
                if eye_crit_alert:
                    emitted_alerts.append(eye_crit_alert)

            if phone_enabled and phone_duration >= phone_crit_s:
                phone_crit_alert = alert_svc.trigger(
                    event_type="phone_usage",
                    severity="critical",
                    message=(
                        f"Critical alert! Mobile phone used for {phone_duration:.1f} seconds while driving. "
                        "Please put down the phone or stop safely!"
                    ),
                    timestamp=inputs.timestamp,
                    emit_audio=self.event_manager.emit_audio,
                    metadata={"phone_usage_duration": round(phone_duration, 2), "threshold_seconds": phone_crit_s},
                    cooldown_key="sustained_phone_usage_6s",
                    cooldown_override=8.0,
                )
                if phone_crit_alert:
                    emitted_alerts.append(phone_crit_alert)

        # Escalate critical alert if multiple sustained high-risk behaviours happen simultaneously
        active_high_risk_count = sum(
            1 for k in ("prolonged_eye_closure", "distraction", "phone_usage", "drowsiness_perclos")
            if k in self.event_manager.active_events
        )
        if active_high_risk_count >= 2 and alert_svc is not None:
            multi_alert = alert_svc.trigger(
                event_type="prolonged_eye_closure" if "prolonged_eye_closure" in self.event_manager.active_events else "distraction",
                severity="critical",
                message="Critical alert. Multiple concurrent unsafe driving behaviours detected.",
                timestamp=inputs.timestamp,
                emit_audio=self.event_manager.emit_audio,
                metadata={"concurrent_events": active_high_risk_count},
                cooldown_key="multi_high_risk_escalation",
                cooldown_override=10.0,
            )
            if multi_alert:
                emitted_alerts.append(multi_alert)

        phone_card_status = (
            "Disabled"
            if not modules.get("phone_usage", True)
            else (
                "Probable Phone Usage"
                if inputs.phone_near_driver
                else ("Phone Detected (Unused)" if inputs.phone_idle_present else "Not Detected")
            )
        )
        eating_card_status = (
            "Disabled"
            if not modules.get("eating_drinking", True)
            else (
                "Probable Eating/Drinking"
                if inputs.eating_near_mouth
                else ("Object Detected (Idle)" if inputs.eating_idle_present else "Not Detected")
            )
        )

        return {
            "driver_status": inputs.driver_status,
            "monitoring_available": monitoring_available,
            "monitoring_quality": round(inputs.monitoring_quality, 1),
            "brightness": round(inputs.brightness, 1),
            "drowsiness_status": drowsiness_status,
            "ear": {
                "left": round(inputs.ear_left, 3) if inputs.ear_left is not None else None,
                "right": round(inputs.ear_right, 3) if inputs.ear_right is not None else None,
                "avg": round(inputs.ear_avg, 3) if inputs.ear_avg is not None else None,
                "threshold": round(ear_threshold, 3),
                "eye_closure_duration": blink_info["eye_closure_duration"],
                "perclos": blink_info["perclos"],
                "blink_count": blink_info["blink_count"],
                "blink_rate_per_min": blink_info["blink_rate_per_min"],
                "nodding_detected": blink_info["nodding_detected"],
            },
            "yawn": {
                "mar": round(inputs.mar, 3) if inputs.mar is not None else None,
                "threshold": round(mar_threshold, 3),
                "is_yawning": yawn_info["is_yawning"],
                "yawn_duration": yawn_info["yawn_duration"],
                "yawn_count": yawn_info["yawn_count"],
                "recent_yawn_count": yawn_info["recent_yawn_count"],
            },
            "distraction": {
                "pitch_deg": inputs.pitch_deg,
                "yaw_deg": inputs.yaw_deg,
                "roll_deg": inputs.roll_deg,
                "gaze_offset": inputs.gaze_offset,
                "direction": distraction_info["direction"],
                "is_distracted": distraction_info["is_distracted"],
                "distraction_duration": distraction_info["distraction_duration"],
                "distraction_count": distraction_info["distraction_count"],
                "note": "Head orientation & iris offset estimate (not verified road gaze)",
            },
            "objects": {
                "phone_status": phone_card_status,
                "phone_confidence": inputs.phone_confidence,
                "phone_usage_duration": round(phone_duration, 2),
                "seatbelt_status": seatbelt_status,
                "seatbelt_confidence": inputs.seatbelt_confidence,
                "smoking_status": smoking_status,
                "smoking_confidence": inputs.smoking_confidence,
                "eating_drinking_status": eating_card_status,
                "eating_confidence": inputs.eating_confidence,
                "activity_label": inputs.activity_label,
                "activity_confidence": inputs.activity_confidence,
                "detections": inputs.object_detections,
            },
            "risk": risk_info,
            "active_events": list(self.event_manager.active_events.values()),
            "total_events": self.event_manager.total_confirmed_events,
            "emitted_alerts": emitted_alerts,
            "camera_error": inputs.camera_error,
        }
