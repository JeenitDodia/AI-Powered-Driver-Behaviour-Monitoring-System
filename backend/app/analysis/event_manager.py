"""Event lifecycle management, screenshot privacy controls, and SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.app.analysis.temporal_analyser import (
    EventLifecycleState,
    LifecycleTransition,
    TemporalEventTracker,
)
from backend.app.config import get_config
from backend.app.database.connection import db_session_scope
from backend.app.database.repositories import EventRepository
from backend.app.services.alert_service import AlertService
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


class EventManager:
    """
    Coordinates TemporalEventTrackers for every monitored behaviour dimension,
    prevents duplicate frame-by-frame records, triggers AlertService notifications,
    and writes confirmed/resolved events cleanly to SQLite.
    """

    @property
    def _cfg(self):
        return get_config()

    def __init__(
        self,
        session_id: Optional[str],
        driver_id: Optional[str],
        settings: Dict[str, Any],
        alert_service: Optional[AlertService] = None,
        persist_to_db: bool = True,
        emit_audio: bool = True,
    ) -> None:
        self.session_id = session_id
        self.driver_id = driver_id
        self.settings = settings
        self.alert_service = alert_service
        self.persist_to_db = persist_to_db
        self.emit_audio = emit_audio
        self._session_wall_anchor: Optional[datetime] = None
        self._first_ts: Optional[float] = None
        self.total_confirmed_events: int = 0
        self.active_events: Dict[str, Dict[str, Any]] = {}
        self.recent_event_records: List[Dict[str, Any]] = []
        self.trackers: Dict[str, TemporalEventTracker] = {}
        self._build_trackers(settings)

    def _build_trackers(self, settings: Dict[str, Any]) -> None:
        thresholds = settings.get("thresholds", {})
        cooldown = float(settings.get("alerts", {}).get("cooldown_seconds", 12.0))
        self.trackers = {
            "prolonged_eye_closure": TemporalEventTracker(
                "prolonged_eye_closure",
                confirm_seconds=float(thresholds.get("eye_closure_warning_seconds", 1.2)),
                cooldown_seconds=max(5.0, cooldown * 0.6),
            ),
            "drowsiness_perclos": TemporalEventTracker(
                "drowsiness_perclos",
                confirm_seconds=2.5,
                cooldown_seconds=cooldown,
            ),
            "head_nodding": TemporalEventTracker(
                "head_nodding",
                confirm_seconds=0.5,
                cooldown_seconds=cooldown,
            ),
            "yawn_detected": TemporalEventTracker(
                "yawn_detected",
                confirm_seconds=0.0,
                cooldown_seconds=max(6.0, cooldown * 0.7),
            ),
            "repeated_yawning": TemporalEventTracker(
                "repeated_yawning",
                confirm_seconds=0.0,
                cooldown_seconds=cooldown,
            ),
            "distraction": TemporalEventTracker(
                "distraction",
                confirm_seconds=float(thresholds.get("distraction_duration_seconds", 2.0)),
                cooldown_seconds=max(5.0, cooldown * 0.7),
            ),
            "phone_usage": TemporalEventTracker(
                "phone_usage",
                confirm_seconds=float(thresholds.get("phone_confirm_seconds", 0.7)),
                cooldown_seconds=cooldown,
                grace_gap_seconds=0.85,
            ),
            "seatbelt_absent": TemporalEventTracker(
                "seatbelt_absent",
                confirm_seconds=float(thresholds.get("seatbelt_confirm_seconds", 3.0)),
                cooldown_seconds=max(15.0, cooldown * 1.5),
                grace_gap_seconds=0.85,
            ),
            "smoking": TemporalEventTracker(
                "smoking",
                confirm_seconds=float(thresholds.get("smoking_confirm_seconds", 1.4)),
                cooldown_seconds=cooldown,
                grace_gap_seconds=0.85,
            ),
            "eating_drinking": TemporalEventTracker(
                "eating_drinking",
                confirm_seconds=float(thresholds.get("eating_confirm_seconds", 0.8)),
                cooldown_seconds=cooldown,
                grace_gap_seconds=0.85,
            ),
            "monitoring_unavailable": TemporalEventTracker(
                "monitoring_unavailable",
                confirm_seconds=3.0,
                cooldown_seconds=max(15.0, cooldown * 1.5),
            ),
        }

    def update_settings(self, settings: Dict[str, Any]) -> None:
        self.settings = settings
        thresholds = settings.get("thresholds", {})
        cooldown = float(settings.get("alerts", {}).get("cooldown_seconds", 12.0))
        if "prolonged_eye_closure" in self.trackers:
            self.trackers["prolonged_eye_closure"].confirm_seconds = float(
                thresholds.get("eye_closure_warning_seconds", 1.2)
            )
        if "distraction" in self.trackers:
            self.trackers["distraction"].confirm_seconds = float(
                thresholds.get("distraction_duration_seconds", 2.0)
            )
        if "phone_usage" in self.trackers:
            self.trackers["phone_usage"].confirm_seconds = float(
                thresholds.get("phone_confirm_seconds", 0.7)
            )
        if "eating_drinking" in self.trackers:
            self.trackers["eating_drinking"].confirm_seconds = float(
                thresholds.get("eating_confirm_seconds", 0.8)
            )
        for tr in self.trackers.values():
            tr.cooldown_seconds = cooldown

    def _to_wall_time(self, ts: float) -> datetime:
        if self._session_wall_anchor is None:
            self._session_wall_anchor = datetime.now(timezone.utc)
            self._first_ts = ts
        first = self._first_ts if self._first_ts is not None else ts
        offset = max(0.0, ts - first)
        return self._session_wall_anchor + timedelta(seconds=offset)

    def process_signals(
        self,
        timestamp: float,
        signals: Dict[str, Dict[str, Any]],
        risk_breakdown: Dict[str, float],
        frame_bgr: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        emitted_alerts: List[Dict[str, Any]] = []

        for event_type, tracker in self.trackers.items():
            sig = signals.get(event_type, {"active": False})
            transition = tracker.update(
                timestamp=timestamp,
                condition_active=bool(sig.get("active", False)),
                severity=str(sig.get("severity", "warning")),
                confidence=sig.get("confidence"),
                metadata=sig.get("metadata"),
            )
            if transition is None:
                continue

            alert_item = self._handle_transition(transition, risk_breakdown, frame_bgr, timestamp)
            if alert_item:
                emitted_alerts.append(alert_item)

        return emitted_alerts

    def resolve_all(self, timestamp: float) -> None:
        for tracker in self.trackers.values():
            transition = tracker.force_resolve(timestamp)
            if transition:
                self._handle_transition(transition, {}, None, timestamp)

    def _handle_transition(
        self,
        transition: LifecycleTransition,
        risk_breakdown: Dict[str, float],
        frame_bgr: Optional[np.ndarray],
        timestamp: float,
    ) -> Optional[Dict[str, Any]]:
        start_dt = self._to_wall_time(transition.started_at)
        end_dt = self._to_wall_time(transition.ended_at) if transition.ended_at is not None else None

        dim_map = {
            "prolonged_eye_closure": "drowsiness",
            "drowsiness_perclos": "drowsiness",
            "head_nodding": "drowsiness",
            "yawn_detected": "yawning",
            "repeated_yawning": "yawning",
            "distraction": "distraction",
            "phone_usage": "phone_usage",
            "seatbelt_absent": "seatbelt_absent",
            "smoking": "smoking",
            "eating_drinking": "eating_drinking",
        }
        risk_contrib = float(risk_breakdown.get(dim_map.get(transition.event_type, ""), 0.0))

        screenshot_rel_path: Optional[str] = None
        if (
            transition.is_new
            and frame_bgr is not None
            and bool(self.settings.get("privacy", {}).get("save_event_screenshots", False))
        ):
            screenshot_rel_path = self._save_screenshot(transition.event_id, frame_bgr)

        status_str = "resolved" if transition.is_resolved else (
            "confirmed" if transition.is_new else "active"
        )

        record_dict = {
            "id": transition.event_id,
            "session_id": self.session_id,
            "driver_id": self.driver_id,
            "event_type": transition.event_type,
            "start_time": start_dt.isoformat(),
            "end_time": end_dt.isoformat() if end_dt else None,
            "duration": round(transition.duration, 2),
            "severity": transition.severity,
            "confidence": round(transition.confidence, 3) if transition.confidence is not None else None,
            "risk_contribution": round(risk_contrib, 2),
            "status": status_str,
            "lifecycle": transition.lifecycle.value,
            "screenshot_path": screenshot_rel_path,
            "metadata": transition.metadata,
        }

        if transition.is_new:
            self.total_confirmed_events += 1
            self.recent_event_records.insert(0, record_dict)
            if len(self.recent_event_records) > 50:
                self.recent_event_records.pop()

        if transition.is_resolved:
            self.active_events.pop(transition.event_type, None)
            for idx, item in enumerate(self.recent_event_records):
                if item["id"] == transition.event_id:
                    self.recent_event_records[idx] = record_dict
                    break
        else:
            self.active_events[transition.event_type] = record_dict

        if self.persist_to_db and self.session_id and transition.should_persist:
            try:
                with db_session_scope() as db:
                    repo = EventRepository(db)
                    repo.upsert_event(
                        event_id=transition.event_id,
                        session_id=self.session_id,
                        driver_id=self.driver_id,
                        event_type=transition.event_type,
                        start_time=start_dt,
                        end_time=end_dt,
                        duration=transition.duration,
                        severity=transition.severity,
                        confidence=transition.confidence,
                        risk_contribution=risk_contrib,
                        status=status_str,
                        screenshot_path=screenshot_rel_path,
                        metadata=transition.metadata,
                    )
            except Exception as exc:
                logger.error("Failed persisting behaviour event %s: %s", transition.event_id, exc)

        if transition.is_new and self.alert_service is not None:
            return self.alert_service.trigger(
                event_type=transition.event_type,
                severity=transition.severity,
                timestamp=timestamp,
                event_id=transition.event_id,
                emit_audio=self.emit_audio,
                metadata=transition.metadata,
            )
        return None

    def _save_screenshot(self, event_id: str, frame_bgr: np.ndarray) -> Optional[str]:
        try:
            self._cfg.screenshots_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{event_id}.jpg"
            target = self._cfg.screenshots_dir / filename
            cv2.imwrite(str(target), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return f"screenshots/{filename}"
        except Exception as exc:
            logger.warning("Could not save screenshot for %s: %s", event_id, exc)
            return None
