"""Edge-case tests: missing custom models, low light, driver absence, and camera failure recovery."""

from __future__ import annotations

import numpy as np

from backend.app.analysis.behaviour_engine import BehaviourEngine, DetectorBundleInput
from backend.app.config import load_default_settings
from backend.app.core.camera_manager import CameraManager
from backend.app.core.model_manager import get_model_manager
from backend.app.detection.face_detector import FaceAndLandmarkDetector


def test_face_detector_handles_dark_and_empty_frames():
    detector = FaceAndLandmarkDetector(face_landmarker=None)
    # Empty frame -> Monitoring Unavailable
    out_empty = detector.analyze(np.array([], dtype=np.uint8), driver_roi={"enabled": True})
    assert out_empty.driver_status == "Monitoring Unavailable"
    assert out_empty.face_detected is False

    # Very dark frame -> Poor Lighting
    dark = np.full((240, 320, 3), 8, dtype=np.uint8)
    out_dark = detector.analyze(dark, driver_roi={"enabled": True}, min_brightness=35.0)
    assert out_dark.driver_status == "Poor Lighting"
    assert out_dark.face_detected is False


def test_unavailable_face_never_classified_as_sleeping(isolated_db):
    settings = load_default_settings()
    engine = BehaviourEngine(
        session_id=None,
        driver_id=None,
        settings=settings,
        persist_to_db=False,
        emit_audio=False,
        model_availability={"seatbelt": False, "smoking": False},
    )

    for status in ("Driver Not Detected", "Face Obstructed", "Poor Lighting", "Camera Misaligned", "Monitoring Unavailable"):
        res = engine.process_frame_inputs(
            DetectorBundleInput(
                timestamp=1.0,
                driver_status=status,
                monitoring_quality=10.0,
                brightness=20.0,
                face_detected=False,
                ear_avg=0.05,  # even if noisy low EAR passed, must NOT trigger sleeping
            )
        )
        assert res["drowsiness_status"] == "Unable to Assess"
        assert res["risk"]["score"] is None
        assert res["objects"]["seatbelt_status"] == "Custom Model Required"


def test_camera_manager_invalid_index_does_not_crash():
    cam = CameraManager()
    ok, err = cam.open(device_index=99)
    assert ok is False
    assert err is not None and "camera" in err.lower()
    cam.close()


def test_model_manager_reports_missing_custom_weights():
    mgr = get_model_manager()
    status = mgr.get_models_status()
    by_key = {m["key"]: m for m in status["models"]}
    assert "yolo11n" in by_key
    assert "face_landmarker" in by_key
    assert by_key["seatbelt"]["status"] in ("Available", "Custom Model Required")


def test_bbox_proximity_for_tall_bottle_and_phone():
    from backend.app.detection.object_detector import _box_to_point_dist_norm, _boxes_distance_norm

    w, h = 640, 480
    # Tall bottle whose top reaches near mouth (0.50, 0.45), even though box center is lower (y=0.675)
    tall_bottle = [280, 210, 355, 430]
    mouth_pt = (0.5, 0.45)
    assert _box_to_point_dist_norm(tall_bottle, w, h, mouth_pt) < 0.02

    # Idle bottle resting low on desk far from face/mouth
    desk_bottle = [450, 380, 510, 465]
    assert _box_to_point_dist_norm(desk_bottle, w, h, mouth_pt) > 0.35

    # Phone held beside face box
    face_box = [220, 120, 400, 340]
    phone_box = [380, 160, 440, 290]
    assert _boxes_distance_norm(phone_box, face_box, w, h) == 0.0


def test_frame_processor_preserves_portrait_and_widescreen_aspect_ratio(isolated_db):
    from backend.app.core.frame_processor import FrameProcessor

    settings = load_default_settings()
    engine = BehaviourEngine(
        session_id=None,
        driver_id=None,
        settings=settings,
        persist_to_db=False,
        emit_audio=False,
        model_availability={"seatbelt": False, "smoking": False},
    )
    proc = FrameProcessor(model_manager=get_model_manager(), behaviour_engine=engine, settings=settings)
    try:
        portrait = np.full((640, 480, 3), 110, dtype=np.uint8)
        annotated_p, _, _, _ = proc.process(portrait, timestamp=1.0)
        assert annotated_p.shape[:2] == (640, 480)

        wide = np.full((720, 1280, 3), 110, dtype=np.uint8)
        annotated_w, _, _, _ = proc.process(wide, timestamp=1.1)
        assert annotated_w.shape[:2] == (360, 640)
    finally:
        proc.close()


def test_single_yawn_and_repeated_yawn_events(isolated_db):
    settings = load_default_settings()
    engine = BehaviourEngine(
        session_id=None,
        driver_id=None,
        settings=settings,
        persist_to_db=False,
        emit_audio=False,
        model_availability={"seatbelt": False, "smoking": False},
    )
    # 1st natural yawn at MAR=0.50 for 1.1s
    engine.process_frame_inputs(
        DetectorBundleInput(timestamp=0.0, driver_status="Driver Detected", monitoring_quality=90.0, brightness=120.0, face_detected=True, ear_avg=0.28, mar=0.50, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0)
    )
    r1 = engine.process_frame_inputs(
        DetectorBundleInput(timestamp=1.1, driver_status="Driver Detected", monitoring_quality=90.0, brightness=120.0, face_detected=True, ear_avg=0.28, mar=0.50, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0)
    )
    assert r1["yawn"]["yawn_count"] == 1
    assert "yawn_detected" in {e["event_type"] for e in r1["active_events"]}

    # Close mouth, then 2nd yawn escalates to repeated_yawning + Possible Fatigue
    engine.process_frame_inputs(
        DetectorBundleInput(timestamp=2.0, driver_status="Driver Detected", monitoring_quality=90.0, brightness=120.0, face_detected=True, ear_avg=0.28, mar=0.10, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0)
    )
    engine.process_frame_inputs(
        DetectorBundleInput(timestamp=3.0, driver_status="Driver Detected", monitoring_quality=90.0, brightness=120.0, face_detected=True, ear_avg=0.28, mar=0.50, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0)
    )
    r2 = engine.process_frame_inputs(
        DetectorBundleInput(timestamp=4.2, driver_status="Driver Detected", monitoring_quality=90.0, brightness=120.0, face_detected=True, ear_avg=0.28, mar=0.50, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0)
    )
    assert r2["yawn"]["yawn_count"] == 2
    assert r2["drowsiness_status"] == "Possible Fatigue"
    assert "repeated_yawning" in {e["event_type"] for e in r2["active_events"]}

