"""Non-blocking priority-queued alert service supporting visual banners, WAV chimes, and offline TTS."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from backend.app.config import get_config
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)

ALERT_VOICE_MESSAGES: Dict[str, str] = {
    "prolonged_eye_closure": "Prolonged eye closure detected. Please take a break immediately.",
    "drowsiness_perclos": "Warning. Possible driver fatigue detected.",
    "head_nodding": "Warning. Head nodding detected. Please rest safely.",
    "yawn_detected": "Driver yawning detected. Please stay alert.",
    "repeated_yawning": "Repeated yawning detected. Possible fatigue.",
    "distraction": "Please keep your attention on the road.",
    "phone_usage": "Possible mobile phone usage detected.",
    "seatbelt_absent": "Seat belt status warning. Please ensure your seat belt is fastened.",
    "smoking": "Possible smoking activity detected.",
    "eating_drinking": "Possible eating or drinking distraction detected.",
    "monitoring_unavailable": "Monitoring is unavailable. Please check camera positioning and lighting.",
    "camera_misaligned": "Please adjust camera alignment to keep your face centered.",
}

SEVERITY_TO_LEVEL: Dict[str, int] = {
    "info": 1,
    "warning": 2,
    "critical": 3,
}


@dataclass(order=True)
class QueuedAudioTask:
    priority: int  # Negative level so higher severity pops first
    created_at: float
    event_type: str = field(compare=False)
    severity: str = field(compare=False)
    message: str = field(compare=False)


class AlertService:
    """Thread-safe alert dispatcher with cooldowns, deduplication, chimes, and pyttsx3 TTS."""

    @property
    def _cfg(self):
        return get_config()

    def __init__(self, settings: Optional[Dict[str, Any]] = None) -> None:
        self._settings = settings or {}
        self._lock = threading.RLock()
        self._cooldowns: Dict[str, float] = {}
        self._recent_alerts: Deque[Dict[str, Any]] = deque(maxlen=50)
        self._audio_queue: "queue.PriorityQueue[QueuedAudioTask]" = queue.PriorityQueue(maxsize=8)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._last_spoken_at: float = 0.0
        self._tts_available = False

    def start_worker(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._audio_worker_loop,
                name="dms-audio-alert-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop_worker(self) -> None:
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)

    def update_settings(self, settings: Dict[str, Any]) -> None:
        with self._lock:
            self._settings = settings

    def clear_history(self) -> None:
        with self._lock:
            self._cooldowns.clear()
            self._recent_alerts.clear()

    def trigger(
        self,
        event_type: str,
        severity: str,
        message: Optional[str] = None,
        timestamp: Optional[float] = None,
        event_id: Optional[str] = None,
        emit_audio: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        cooldown_key: Optional[str] = None,
        cooldown_override: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        now_mono = timestamp if timestamp is not None else time.monotonic()
        alerts_cfg = self._settings.get("alerts", {})
        enabled_types = alerts_cfg.get("enabled_types", {})
        if event_type in enabled_types and not bool(enabled_types[event_type]):
            return None

        cooldown_sec = (
            float(cooldown_override)
            if cooldown_override is not None
            else float(alerts_cfg.get("cooldown_seconds", 12.0))
        )
        key = cooldown_key or event_type
        level = SEVERITY_TO_LEVEL.get(severity, 1)
        voice_text = message or ALERT_VOICE_MESSAGES.get(event_type, "Driver safety alert.")

        with self._lock:
            last_time = self._cooldowns.get(key)
            if last_time is not None and (now_mono - last_time) < cooldown_sec:
                return None
            self._cooldowns[key] = now_mono

            alert_record = {
                "event_id": event_id,
                "event_type": event_type,
                "severity": severity,
                "level": level,
                "message": voice_text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metadata": metadata or {},
            }
            self._recent_alerts.appendleft(alert_record)

        if emit_audio:
            self._enqueue_audio(event_type, severity, level, voice_text, now_mono)

        return alert_record

    def get_recent_alerts(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._recent_alerts)[:limit]

    def _enqueue_audio(
        self,
        event_type: str,
        severity: str,
        level: int,
        message: str,
        now_mono: float,
    ) -> None:
        alerts_cfg = self._settings.get("alerts", {})
        if bool(alerts_cfg.get("stationary_mute", False)):
            return
        audio_enabled = bool(alerts_cfg.get("audio_enabled", True))
        voice_enabled = bool(alerts_cfg.get("voice_enabled", True))
        if not audio_enabled and not voice_enabled:
            return

        self.start_worker()
        task = QueuedAudioTask(
            priority=-level,
            created_at=now_mono,
            event_type=event_type,
            severity=severity,
            message=message,
        )
        try:
            self._audio_queue.put_nowait(task)
        except queue.Full:
            # Drop oldest item if saturated to stay non-blocking and responsive
            try:
                self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(task)
            except Exception:
                pass

    def _audio_worker_loop(self) -> None:
        tts_engine = None
        com_initialized = False
        if os.name == "nt":
            try:
                import pythoncom

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

        try:
            import pyttsx3

            tts_engine = pyttsx3.init()
            tts_engine.setProperty("rate", 172)
            self._tts_available = True
        except Exception as exc:
            logger.warning("Offline TTS initialization skipped/unavailable: %s", exc)
            tts_engine = None
            self._tts_available = False

        try:
            while not self._stop_event.is_set():
                try:
                    task = self._audio_queue.get(timeout=0.35)
                except queue.Empty:
                    continue

                alerts_cfg = self._settings.get("alerts", {})
                if bool(alerts_cfg.get("stationary_mute", False)):
                    continue

                volume = max(0.0, min(1.0, float(alerts_cfg.get("volume", 0.8))))
                audio_enabled = bool(alerts_cfg.get("audio_enabled", True))
                voice_enabled = bool(alerts_cfg.get("voice_enabled", True))

                if audio_enabled and volume > 0.0:
                    self._play_chime(task.severity)

                if voice_enabled and tts_engine is not None and volume > 0.0:
                    now = time.monotonic()
                    # Critical Level 3 urgent voice alerts bypass lower-priority speech throttle
                    if task.severity == "critical" or (now - self._last_spoken_at) >= 3.0:
                        try:
                            tts_engine.setProperty("volume", volume)
                            tts_engine.say(task.message)
                            tts_engine.runAndWait()
                            self._last_spoken_at = time.monotonic()
                        except Exception as exc:
                            logger.debug("TTS playback warning: %s", exc)
        finally:
            if tts_engine is not None:
                try:
                    tts_engine.stop()
                except Exception:
                    pass
            if com_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _play_chime(self, severity: str) -> None:
        sound_map = {
            "info": self._cfg.sounds_dir / "info_chime.wav",
            "warning": self._cfg.sounds_dir / "warning_chime.wav",
            "critical": self._cfg.sounds_dir / "critical_alarm.wav",
        }
        sound_path = sound_map.get(severity, sound_map["info"])
        if not sound_path.exists():
            return
        if os.name == "nt":
            try:
                import winsound

                winsound.PlaySound(str(sound_path), winsound.SND_FILENAME)
            except Exception as exc:
                logger.debug("Chime playback failed: %s", exc)
