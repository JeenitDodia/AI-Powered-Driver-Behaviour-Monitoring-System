"""Timestamp-based temporal analyzers for blinks, PERCLOS, yawning, nodding, and event states."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple


class EventLifecycleState(str, Enum):
    NORMAL = "Normal"
    POTENTIAL = "Potential Event"
    CONFIRMED = "Confirmed Event"
    ACTIVE = "Active Event"
    RESOLVED = "Resolved Event"
    COOLDOWN = "Cooldown"


@dataclass
class TrackedEventState:
    event_type: str
    lifecycle: EventLifecycleState = EventLifecycleState.NORMAL
    event_id: Optional[str] = None
    condition_started_at: Optional[float] = None
    confirmed_at: Optional[float] = None
    last_seen_at: Optional[float] = None
    cooldown_until: Optional[float] = None
    last_persisted_at: Optional[float] = None
    peak_confidence: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class LifecycleTransition:
    event_type: str
    event_id: str
    lifecycle: EventLifecycleState
    severity: str
    started_at: float
    ended_at: Optional[float]
    duration: float
    confidence: Optional[float]
    should_persist: bool
    is_new: bool
    is_resolved: bool
    metadata: Dict[str, object]


class TemporalEventTracker:
    """
    Timestamp-driven finite-state machine enforcing:
    Normal -> Potential Event -> Confirmed Event -> Active Event -> Resolved Event -> Cooldown.
    Prevents duplicate event creation across consecutive frames and uses elapsed timestamps.
    """

    def __init__(
        self,
        event_type: str,
        confirm_seconds: float,
        cooldown_seconds: float = 10.0,
        grace_gap_seconds: float = 0.35,
        persist_interval_seconds: float = 2.0,
    ) -> None:
        self.event_type = event_type
        self.confirm_seconds = max(0.0, float(confirm_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.grace_gap_seconds = max(0.05, float(grace_gap_seconds))
        self.persist_interval_seconds = max(0.5, float(persist_interval_seconds))
        self.state = TrackedEventState(event_type=event_type)

    def update(
        self,
        timestamp: float,
        condition_active: bool,
        severity: str = "warning",
        confidence: Optional[float] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> Optional[LifecycleTransition]:
        st = self.state

        if st.lifecycle == EventLifecycleState.COOLDOWN:
            if st.cooldown_until is not None and timestamp >= st.cooldown_until:
                st.lifecycle = EventLifecycleState.NORMAL
                st.cooldown_until = None
            else:
                return None

        if condition_active:
            if metadata:
                st.metadata.update(metadata)
            if confidence is not None:
                st.peak_confidence = max(st.peak_confidence, float(confidence))

            if st.lifecycle == EventLifecycleState.NORMAL:
                st.lifecycle = EventLifecycleState.POTENTIAL
                st.condition_started_at = timestamp
                st.last_seen_at = timestamp
                st.peak_confidence = float(confidence) if confidence is not None else 0.0
                if self.confirm_seconds <= 0.0:
                    return self._confirm(timestamp, severity, confidence)
                return None

            if st.lifecycle == EventLifecycleState.POTENTIAL:
                st.last_seen_at = timestamp
                started_at = st.condition_started_at if st.condition_started_at is not None else timestamp
                elapsed = timestamp - started_at
                if elapsed >= self.confirm_seconds:
                    return self._confirm(timestamp, severity, confidence)
                return None

            if st.lifecycle in (EventLifecycleState.CONFIRMED, EventLifecycleState.ACTIVE):
                st.lifecycle = EventLifecycleState.ACTIVE
                st.last_seen_at = timestamp
                started = st.condition_started_at if st.condition_started_at is not None else timestamp
                duration = max(0.0, timestamp - started)
                should_persist = (
                    st.last_persisted_at is None
                    or (timestamp - st.last_persisted_at) >= self.persist_interval_seconds
                )
                if should_persist:
                    st.last_persisted_at = timestamp
                return LifecycleTransition(
                    event_type=self.event_type,
                    event_id=st.event_id or "",
                    lifecycle=EventLifecycleState.ACTIVE,
                    severity=severity,
                    started_at=started,
                    ended_at=None,
                    duration=duration,
                    confidence=st.peak_confidence if st.peak_confidence > 0 else confidence,
                    should_persist=should_persist,
                    is_new=False,
                    is_resolved=False,
                    metadata=dict(st.metadata),
                )
            return None

        # Condition is not active on this frame
        if st.lifecycle == EventLifecycleState.POTENTIAL:
            last_seen = st.last_seen_at if st.last_seen_at is not None else timestamp
            if (timestamp - last_seen) > self.grace_gap_seconds:
                self._reset_to_normal()
            return None

        if st.lifecycle in (EventLifecycleState.CONFIRMED, EventLifecycleState.ACTIVE):
            last_seen = st.last_seen_at if st.last_seen_at is not None else timestamp
            if (timestamp - last_seen) <= self.grace_gap_seconds:
                started = st.condition_started_at if st.condition_started_at is not None else timestamp
                # Tolerate single missed detection frame without chopping one event into two
                return LifecycleTransition(
                    event_type=self.event_type,
                    event_id=st.event_id or "",
                    lifecycle=EventLifecycleState.ACTIVE,
                    severity=severity,
                    started_at=started,
                    ended_at=None,
                    duration=max(0.0, timestamp - started),
                    confidence=st.peak_confidence if st.peak_confidence > 0 else confidence,
                    should_persist=False,
                    is_new=False,
                    is_resolved=False,
                    metadata=dict(st.metadata),
                )
            return self.force_resolve(timestamp, severity=severity)

        return None

    def _confirm(
        self, timestamp: float, severity: str, confidence: Optional[float]
    ) -> LifecycleTransition:
        st = self.state
        st.lifecycle = EventLifecycleState.CONFIRMED
        st.event_id = f"evt_{uuid.uuid4().hex[:12]}"
        st.confirmed_at = timestamp
        st.last_persisted_at = timestamp
        started = st.condition_started_at if st.condition_started_at is not None else timestamp
        return LifecycleTransition(
            event_type=self.event_type,
            event_id=st.event_id,
            lifecycle=EventLifecycleState.CONFIRMED,
            severity=severity,
            started_at=started,
            ended_at=None,
            duration=max(0.0, timestamp - started),
            confidence=st.peak_confidence if st.peak_confidence > 0 else confidence,
            should_persist=True,
            is_new=True,
            is_resolved=False,
            metadata=dict(st.metadata),
        )

    def force_resolve(self, timestamp: float, severity: str = "warning") -> Optional[LifecycleTransition]:
        st = self.state
        if st.lifecycle not in (EventLifecycleState.CONFIRMED, EventLifecycleState.ACTIVE):
            self._reset_to_normal()
            return None

        event_id = st.event_id or f"evt_{uuid.uuid4().hex[:12]}"
        started = st.condition_started_at if st.condition_started_at is not None else timestamp
        duration = max(0.0, timestamp - started)
        peak_conf = st.peak_confidence if st.peak_confidence > 0 else None
        meta = dict(st.metadata)

        st.lifecycle = EventLifecycleState.COOLDOWN if self.cooldown_seconds > 0 else EventLifecycleState.NORMAL
        st.cooldown_until = (timestamp + self.cooldown_seconds) if self.cooldown_seconds > 0 else None
        st.event_id = None
        st.condition_started_at = None
        st.confirmed_at = None
        st.last_seen_at = None
        st.last_persisted_at = None
        st.peak_confidence = 0.0
        st.metadata.clear()

        return LifecycleTransition(
            event_type=self.event_type,
            event_id=event_id,
            lifecycle=EventLifecycleState.RESOLVED,
            severity=severity,
            started_at=started,
            ended_at=timestamp,
            duration=duration,
            confidence=peak_conf,
            should_persist=True,
            is_new=False,
            is_resolved=True,
            metadata=meta,
        )

    def _reset_to_normal(self) -> None:
        self.state = TrackedEventState(event_type=self.event_type)


class BlinkAndPerclosTracker:
    """
    Tracks blinks, continuous eye closure duration, time-weighted PERCLOS over a rolling window,
    and head-nodding oscillation using timestamps.
    """

    def __init__(self, perclos_window_seconds: float = 60.0, blink_max_duration: float = 0.4) -> None:
        self.perclos_window_seconds = max(5.0, float(perclos_window_seconds))
        self.blink_max_duration = max(0.1, float(blink_max_duration))
        self.samples: Deque[Tuple[float, float, bool]] = deque()  # (timestamp, dt, is_closed)
        self.blink_timestamps: Deque[float] = deque()
        self.pitch_history: Deque[Tuple[float, float]] = deque()
        self.blink_count: int = 0
        self.eyes_currently_closed: bool = False
        self.closure_started_at: Optional[float] = None
        self.last_sample_ts: Optional[float] = None
        self.last_blink_duration: float = 0.0

    def update(
        self,
        timestamp: float,
        ear: Optional[float],
        ear_threshold: float,
        pitch_deg: Optional[float],
        assessable: bool,
    ) -> Dict[str, object]:
        if not assessable or ear is None:
            # Do NOT count unassessable frames as closed eyes
            self.last_sample_ts = timestamp
            if self.eyes_currently_closed:
                self.eyes_currently_closed = False
                self.closure_started_at = None
            self._prune(timestamp)
            return {
                "eyes_closed": False,
                "eye_closure_duration": 0.0,
                "perclos": self.current_perclos(),
                "blink_count": self.blink_count,
                "blink_rate_per_min": self.blink_rate_per_min(timestamp),
                "last_blink_duration": round(self.last_blink_duration, 3),
                "nodding_detected": False,
            }

        dt = 0.0
        if self.last_sample_ts is not None and timestamp > self.last_sample_ts:
            dt = min(timestamp - self.last_sample_ts, 0.5)
        self.last_sample_ts = timestamp

        is_closed = ear < ear_threshold
        if dt > 0.0:
            self.samples.append((timestamp, dt, is_closed))

        if is_closed:
            if not self.eyes_currently_closed:
                self.eyes_currently_closed = True
                self.closure_started_at = timestamp
        else:
            if self.eyes_currently_closed and self.closure_started_at is not None:
                closed_dur = timestamp - self.closure_started_at
                if 0.04 <= closed_dur <= self.blink_max_duration:
                    self.blink_count += 1
                    self.last_blink_duration = closed_dur
                    self.blink_timestamps.append(timestamp)
            self.eyes_currently_closed = False
            self.closure_started_at = None

        if pitch_deg is not None:
            self.pitch_history.append((timestamp, float(pitch_deg)))

        self._prune(timestamp)

        closure_duration = (
            max(0.0, timestamp - self.closure_started_at)
            if self.eyes_currently_closed and self.closure_started_at is not None
            else 0.0
        )

        return {
            "eyes_closed": is_closed,
            "eye_closure_duration": round(closure_duration, 3),
            "perclos": self.current_perclos(),
            "blink_count": self.blink_count,
            "blink_rate_per_min": self.blink_rate_per_min(timestamp),
            "last_blink_duration": round(self.last_blink_duration, 3),
            "nodding_detected": self.detect_nodding(),
        }

    def _prune(self, timestamp: float) -> None:
        cutoff = timestamp - self.perclos_window_seconds
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        blink_cutoff = timestamp - 60.0
        while self.blink_timestamps and self.blink_timestamps[0] < blink_cutoff:
            self.blink_timestamps.popleft()
        pitch_cutoff = timestamp - 8.0
        while self.pitch_history and self.pitch_history[0][0] < pitch_cutoff:
            self.pitch_history.popleft()

    def current_perclos(self) -> float:
        if not self.samples:
            return 0.0
        total_dt = sum(item[1] for item in self.samples)
        if total_dt <= 1e-6:
            return 0.0
        closed_dt = sum(item[1] for item in self.samples if item[2])
        return round(min(1.0, max(0.0, closed_dt / total_dt)), 4)

    def blink_rate_per_min(self, timestamp: float) -> float:
        if not self.blink_timestamps:
            return 0.0
        span = max(10.0, min(60.0, timestamp - self.blink_timestamps[0] + 5.0))
        return round(len(self.blink_timestamps) * (60.0 / span), 1)

    def detect_nodding(self, min_swing_deg: float = 11.0, min_cycles: int = 2) -> bool:
        """Detect repeated downward head pitch oscillations over the last 8 seconds."""
        if len(self.pitch_history) < 8:
            return False
        values = [p for _, p in self.pitch_history]
        mean_p = sum(values) / len(values)
        crossings = 0
        prev_diff = values[0] - mean_p
        min_val = min(values)
        max_val = max(values)
        if (max_val - min_val) < min_swing_deg:
            return False
        for val in values[1:]:
            diff = val - mean_p
            if (prev_diff <= -3.0 and diff >= 3.0) or (prev_diff >= 3.0 and diff <= -3.0):
                crossings += 1
                prev_diff = diff
        return crossings >= min_cycles


class YawnTracker:
    """Detects sustained mouth opening consistent with yawning and counts yawns over a rolling window."""

    def __init__(self, yawn_min_duration: float = 1.2, yawn_window_seconds: float = 300.0) -> None:
        self.yawn_min_duration = max(0.4, float(yawn_min_duration))
        self.yawn_window_seconds = max(30.0, float(yawn_window_seconds))
        self.open_started_at: Optional[float] = None
        self.yawn_counted_for_current_open: bool = False
        self.yawn_count: int = 0
        self.recent_yawn_timestamps: Deque[float] = deque()

    def update(self, timestamp: float, mar: Optional[float], mar_threshold: float, assessable: bool) -> Dict[str, object]:
        self._prune(timestamp)
        if not assessable or mar is None:
            self.open_started_at = None
            self.yawn_counted_for_current_open = False
            return {
                "is_yawning": False,
                "yawn_duration": 0.0,
                "yawn_count": self.yawn_count,
                "recent_yawn_count": len(self.recent_yawn_timestamps),
                "just_confirmed_yawn": False,
            }

        just_confirmed = False
        is_open = mar >= mar_threshold
        duration = 0.0

        if is_open:
            if self.open_started_at is None:
                self.open_started_at = timestamp
                self.yawn_counted_for_current_open = False
            duration = max(0.0, timestamp - self.open_started_at)
            if duration >= self.yawn_min_duration and not self.yawn_counted_for_current_open:
                self.yawn_counted_for_current_open = True
                self.yawn_count += 1
                self.recent_yawn_timestamps.append(timestamp)
                just_confirmed = True
        else:
            self.open_started_at = None
            self.yawn_counted_for_current_open = False

        return {
            "is_yawning": is_open and duration >= self.yawn_min_duration,
            "yawn_duration": round(duration, 3),
            "yawn_count": self.yawn_count,
            "recent_yawn_count": len(self.recent_yawn_timestamps),
            "just_confirmed_yawn": just_confirmed,
        }

    def _prune(self, timestamp: float) -> None:
        cutoff = timestamp - self.yawn_window_seconds
        while self.recent_yawn_timestamps and self.recent_yawn_timestamps[0] < cutoff:
            self.recent_yawn_timestamps.popleft()


class DistractionTracker:
    """Tracks prolonged deviation from calibrated forward-facing head orientation."""

    def __init__(self) -> None:
        self.deviated_started_at: Optional[float] = None
        self.current_direction: str = "forward"
        self.distraction_count: int = 0
        self.total_distraction_seconds: float = 0.0
        self.last_update_ts: Optional[float] = None
        self.counted_active_bout: bool = False

    def update(
        self,
        timestamp: float,
        pitch: Optional[float],
        yaw: Optional[float],
        roll: Optional[float],
        baseline_pitch: float,
        baseline_yaw: float,
        yaw_thresh: float,
        pitch_down_thresh: float,
        pitch_up_thresh: float,
        confirm_seconds: float,
        assessable: bool,
    ) -> Dict[str, object]:
        dt = 0.0
        if self.last_update_ts is not None and timestamp > self.last_update_ts:
            dt = min(timestamp - self.last_update_ts, 0.5)
        self.last_update_ts = timestamp

        if not assessable or pitch is None or yaw is None:
            self.deviated_started_at = None
            self.current_direction = "unknown"
            self.counted_active_bout = False
            return {
                "direction": "unknown",
                "is_deviated": False,
                "is_distracted": False,
                "distraction_duration": 0.0,
                "distraction_count": self.distraction_count,
                "total_distraction_seconds": round(self.total_distraction_seconds, 2),
                "relative_pitch": None,
                "relative_yaw": None,
            }

        rel_yaw = yaw - baseline_yaw
        rel_pitch = pitch - baseline_pitch

        direction = "forward"
        if rel_yaw <= -yaw_thresh:
            direction = "looking_left"
        elif rel_yaw >= yaw_thresh:
            direction = "looking_right"
        elif rel_pitch <= -pitch_down_thresh:
            direction = "looking_down"
        elif rel_pitch >= pitch_up_thresh:
            direction = "looking_up"

        is_deviated = direction != "forward"
        self.current_direction = direction

        if is_deviated:
            if self.deviated_started_at is None:
                self.deviated_started_at = timestamp
                self.counted_active_bout = False
            duration = max(0.0, timestamp - self.deviated_started_at)
            is_sustained = duration >= confirm_seconds
            if is_sustained:
                self.total_distraction_seconds += dt
                if not self.counted_active_bout:
                    self.counted_active_bout = True
                    self.distraction_count += 1
        else:
            self.deviated_started_at = None
            self.counted_active_bout = False
            duration = 0.0
            is_sustained = False

        return {
            "direction": direction,
            "is_deviated": is_deviated,
            "is_distracted": is_sustained,
            "distraction_duration": round(duration, 2),
            "distraction_count": self.distraction_count,
            "total_distraction_seconds": round(self.total_distraction_seconds, 2),
            "relative_pitch": round(rel_pitch, 2),
            "relative_yaw": round(rel_yaw, 2),
        }
