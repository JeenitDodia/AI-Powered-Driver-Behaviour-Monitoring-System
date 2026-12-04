"""Tests for heuristic risk scoring, normalization, anti-double-counting, and alert cooldowns."""

from __future__ import annotations

from backend.app.analysis.risk_scoring import RiskScorer, classify_risk_category
from backend.app.services.alert_service import AlertService


def test_risk_categories_and_bounds():
    assert classify_risk_category(10, True) == "Low Risk"
    assert classify_risk_category(30, True) == "Moderate Risk"
    assert classify_risk_category(55, True) == "Elevated Risk"
    assert classify_risk_category(75, True) == "High Risk"
    assert classify_risk_category(90, True) == "Critical Risk"
    assert classify_risk_category(0, False) == "Monitoring Unavailable"


def test_risk_unavailable_never_reports_zero():
    scorer = RiskScorer()
    unavail = scorer.compute(timestamp=1.0, monitoring_available=False, active_dimensions={})
    assert unavail["score"] is None
    assert unavail["status"] == "unavailable"

    valid = scorer.compute(
        timestamp=2.0,
        monitoring_available=True,
        active_dimensions={"drowsiness": {"intensity": 0.9, "duration": 2.0}},
    )
    assert valid["score"] is not None and valid["score"] > 20.0

    stale = scorer.compute(timestamp=5.0, monitoring_available=False, active_dimensions={})
    assert stale["score"] is None
    assert stale["status"] == "stale"
    assert stale["last_valid_score"] == valid["score"]


def test_risk_recency_decay_and_concurrent_multiplier():
    scorer = RiskScorer({"recency_half_life_seconds": 10.0, "concurrent_multiplier": 1.2})
    r1 = scorer.compute(
        timestamp=0.0,
        monitoring_available=True,
        active_dimensions={
            "drowsiness": {"intensity": 1.0, "duration": 3.0},
            "distraction": {"intensity": 0.8, "duration": 2.0},
        },
    )
    assert r1["concurrent_multiplier"] == 1.2
    assert r1["score"] <= 100.0

    # Later with no active risks, score decays smoothly rather than resetting instantly or staying max
    r_later = scorer.compute(timestamp=25.0, monitoring_available=True, active_dimensions={})
    assert 0.0 < r_later["score"] < r1["score"]


def test_alert_service_cooldown_and_toggles():
    settings = {
        "alerts": {
            "audio_enabled": False,
            "voice_enabled": False,
            "stationary_mute": True,
            "cooldown_seconds": 10.0,
            "enabled_types": {
                "phone_usage": True,
                "eating_drinking": False,
            },
        }
    }
    svc = AlertService(settings=settings)
    first = svc.trigger("phone_usage", "warning", timestamp=1.0, emit_audio=False)
    assert first is not None
    # Within 10s cooldown -> suppressed
    dup = svc.trigger("phone_usage", "warning", timestamp=4.0, emit_audio=False)
    assert dup is None
    # Past cooldown -> fires
    second = svc.trigger("phone_usage", "warning", timestamp=12.5, emit_audio=False)
    assert second is not None
    # Disabled type -> suppressed
    disabled = svc.trigger("eating_drinking", "warning", timestamp=15.0, emit_audio=False)
    assert disabled is None


def test_sustained_6s_eye_closure_and_phone_critical_alerts(isolated_db):
    from backend.app.analysis.behaviour_engine import BehaviourEngine, DetectorBundleInput
    from backend.app.config import load_default_settings

    settings = load_default_settings()
    settings["alerts"]["stationary_mute"] = True
    alert_svc = AlertService(settings=settings)
    engine = BehaviourEngine(
        session_id=None,
        driver_id=None,
        settings=settings,
        alert_service=alert_svc,
        persist_to_db=False,
        emit_audio=False,
        model_availability={"seatbelt": False, "smoking": False},
    )

    # Test 1: Eyes closed > 6s triggers critical stop-and-rest alert
    eye_alerts = []
    t = 0.0
    while t <= 6.5:
        res = engine.process_frame_inputs(
            DetectorBundleInput(
                timestamp=t,
                driver_status="Driver Detected",
                monitoring_quality=92.0,
                brightness=125.0,
                face_detected=True,
                ear_avg=0.12,
                mar=0.10,
                pitch_deg=0.0,
                yaw_deg=0.0,
                roll_deg=0.0,
            )
        )
        eye_alerts.extend(res["emitted_alerts"])
        t += 0.4

    eye_crit = [a["message"].lower() for a in eye_alerts if a["severity"] == "critical"]
    assert any("stop the car" in m and "rest" in m for m in eye_crit)

    # Test 2: Mobile phone used > 6s triggers critical phone alert
    phone_alerts = []
    t = 20.0
    while t <= 26.5:
        res = engine.process_frame_inputs(
            DetectorBundleInput(
                timestamp=t,
                driver_status="Driver Detected",
                monitoring_quality=92.0,
                brightness=125.0,
                face_detected=True,
                ear_avg=0.29,
                mar=0.10,
                pitch_deg=0.0,
                yaw_deg=0.0,
                roll_deg=0.0,
                phone_near_driver=True,
                phone_confidence=0.72,
            )
        )
        phone_alerts.extend(res["emitted_alerts"])
        t += 0.4

    phone_crit = [a["message"].lower() for a in phone_alerts if a["severity"] == "critical"]
    assert any("mobile phone" in m and "put down the phone" in m for m in phone_crit)
