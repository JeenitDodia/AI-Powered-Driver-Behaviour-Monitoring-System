"""Explainable heuristic driver risk scoring system (0-100) with recency decay."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


RISK_DISCLAIMER = (
    "Experimental heuristic behavioural risk score (0-100). "
    "Not a validated accident probability, medical diagnosis, or certified safety assessment."
)


@dataclass
class RecentRiskSignal:
    dimension: str
    intensity: float  # 0.0 to 1.0
    timestamp: float
    duration: float = 0.0


def classify_risk_category(score: Optional[float], monitoring_available: bool) -> str:
    if not monitoring_available or score is None:
        return "Monitoring Unavailable"
    if score <= 20.0:
        return "Low Risk"
    if score <= 40.0:
        return "Moderate Risk"
    if score <= 60.0:
        return "Elevated Risk"
    if score <= 80.0:
        return "High Risk"
    return "Critical Risk"


class RiskScorer:
    """
    Computes an explainable 0-100 heuristic risk metric with:
    - Dimension-level anti-double-counting (max per dimension rather than stacking redundant flags)
    - Duration scaling for sustained unsafe behaviours
    - Exponential recency decay over recent confirmed signals
    - Concurrent behaviour escalation multiplier
    - Explicit unavailable/stale handling when monitoring is disrupted
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        self.weights = dict(weights or {})
        self.last_valid_score: Optional[float] = None
        self.last_valid_timestamp: Optional[float] = None
        self.recent_signals: Dict[str, RecentRiskSignal] = {}

    def update_weights(self, weights: Dict[str, float]) -> None:
        self.weights = dict(weights)

    def _weight(self, key: str, default: float) -> float:
        return float(self.weights.get(key, default))

    def compute(
        self,
        timestamp: float,
        monitoring_available: bool,
        active_dimensions: Dict[str, Dict[str, float]],
    ) -> Dict[str, Any]:
        """
        active_dimensions maps dimension name -> {"intensity": 0..1, "duration": seconds}.
        Dimensions: drowsiness, yawning, distraction, phone_usage, seatbelt_absent, smoking, eating_drinking.
        """
        if not monitoring_available:
            stale = (
                self.last_valid_score is not None
                and self.last_valid_timestamp is not None
                and (timestamp - self.last_valid_timestamp) <= 15.0
            )
            return {
                "score": None,
                "status": "stale" if stale else "unavailable",
                "last_valid_score": self.last_valid_score,
                "category": "Monitoring Unavailable",
                "breakdown": {},
                "concurrent_multiplier": 1.0,
                "disclaimer": RISK_DISCLAIMER,
            }

        half_life = max(5.0, self._weight("recency_half_life_seconds", 45.0))
        concurrent_mult_cfg = max(1.0, self._weight("concurrent_multiplier", 1.15))

        default_weights = {
            "drowsiness": 35.0,
            "yawning": 15.0,
            "distraction": 25.0,
            "phone_usage": 25.0,
            "seatbelt_absent": 15.0,
            "smoking": 10.0,
            "eating_drinking": 10.0,
        }

        # Update recent signal memory per dimension to avoid double-counting within the same dimension
        for dim, payload in active_dimensions.items():
            intensity = max(0.0, min(1.0, float(payload.get("intensity", 0.0))))
            duration = max(0.0, float(payload.get("duration", 0.0)))
            if intensity > 0.0:
                self.recent_signals[dim] = RecentRiskSignal(
                    dimension=dim,
                    intensity=intensity,
                    timestamp=timestamp,
                    duration=duration,
                )

        # Prune old signals past 4 half-lives
        max_age = half_life * 4.0
        stale_keys = [k for k, sig in self.recent_signals.items() if (timestamp - sig.timestamp) > max_age]
        for k in stale_keys:
            del self.recent_signals[k]

        breakdown: Dict[str, float] = {}
        active_count = 0

        for dim, default_w in default_weights.items():
            weight = max(0.0, self._weight(dim, default_w))
            active_info = active_dimensions.get(dim, {})
            active_intensity = max(0.0, min(1.0, float(active_info.get("intensity", 0.0))))
            active_duration = max(0.0, float(active_info.get("duration", 0.0)))

            if active_intensity > 0.05:
                active_count += 1
                # Duration multiplier up to 1.35x over 6 seconds of sustained activity
                dur_factor = 1.0 + min(0.35, active_duration * 0.05)
                dim_points = min(weight * 1.25, weight * active_intensity * dur_factor)
            elif dim in self.recent_signals:
                sig = self.recent_signals[dim]
                age = max(0.0, timestamp - sig.timestamp)
                decay = math.pow(0.5, age / half_life)
                dim_points = weight * sig.intensity * decay * 0.75
            else:
                dim_points = 0.0

            if dim_points >= 0.1:
                breakdown[dim] = round(dim_points, 2)

        raw_sum = sum(breakdown.values())
        applied_multiplier = concurrent_mult_cfg if active_count >= 2 else 1.0
        if active_count >= 3:
            applied_multiplier = min(1.35, concurrent_mult_cfg + 0.1)

        total_score = round(min(100.0, max(0.0, raw_sum * applied_multiplier)), 1)
        category = classify_risk_category(total_score, monitoring_available=True)

        self.last_valid_score = total_score
        self.last_valid_timestamp = timestamp

        return {
            "score": total_score,
            "status": "valid",
            "last_valid_score": total_score,
            "category": category,
            "breakdown": breakdown,
            "concurrent_multiplier": round(applied_multiplier, 2),
            "disclaimer": RISK_DISCLAIMER,
        }
