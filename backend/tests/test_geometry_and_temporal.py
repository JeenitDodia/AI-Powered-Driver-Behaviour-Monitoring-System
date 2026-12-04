"""Tests for facial landmark geometry (EAR, MAR, solvePnP head pose) and temporal analyzers."""

from __future__ import annotations

import numpy as np

from backend.app.analysis.temporal_analyser import (
    BlinkAndPerclosTracker,
    DistractionTracker,
    EventLifecycleState,
    TemporalEventTracker,
    YawnTracker,
)
from backend.app.detection.geometry import (
    CANONICAL_FACE_3D,
    CANONICAL_POSE_INDICES,
    LEFT_EYE_INDICES,
    MOUTH_CORNER_INDICES,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_INDICES,
    compute_ears,
    compute_frame_luminance,
    compute_mar,
    estimate_head_pose,
)


def _make_blank_landmarks() -> np.ndarray:
    return np.zeros((478, 2), dtype=np.float64)


def test_ear_open_vs_closed_eyes():
    lms = _make_blank_landmarks()
    # Set open right eye (horizontal=40, vertical=12 => EAR = 0.30)
    p1, p2, p3, p4, p5, p6 = RIGHT_EYE_INDICES
    lms[p1] = [100, 100]
    lms[p4] = [140, 100]
    lms[p2] = [115, 94]
    lms[p6] = [115, 106]
    lms[p3] = [125, 94]
    lms[p5] = [125, 106]

    # Set open left eye similarly
    l1, l2, l3, l4, l5, l6 = LEFT_EYE_INDICES
    lms[l1] = [200, 100]
    lms[l4] = [240, 100]
    lms[l2] = [215, 94]
    lms[l6] = [215, 106]
    lms[l3] = [225, 94]
    lms[l5] = [225, 106]

    _, _, avg_open = compute_ears(lms)
    assert 0.28 <= avg_open <= 0.32

    # Close eyes (vertical=2 => EAR = 0.05)
    lms[p2] = [115, 99]
    lms[p6] = [115, 101]
    lms[p3] = [125, 99]
    lms[p5] = [125, 101]
    lms[l2] = [215, 99]
    lms[l6] = [215, 101]
    lms[l3] = [225, 99]
    lms[l5] = [225, 101]
    _, _, avg_closed = compute_ears(lms)
    assert avg_closed < 0.10


def test_mar_closed_vs_yawn():
    lms = _make_blank_landmarks()
    c_l, c_r = MOUTH_CORNER_INDICES
    lms[c_l] = [100, 200]
    lms[c_r] = [160, 200]

    for idx_t, idx_b in MOUTH_VERTICAL_PAIRS:
        lms[idx_t] = [130, 198]
        lms[idx_b] = [130, 202]
    assert compute_mar(lms) < 0.12

    for idx_t, idx_b in MOUTH_VERTICAL_PAIRS:
        lms[idx_t] = [130, 176]
        lms[idx_b] = [130, 224]
    assert compute_mar(lms) > 0.75


def test_solvepnp_head_pose_neutral():
    import cv2

    w, h = 640, 480
    focal = float(max(w, h))
    cam_mtx = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype=np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)
    pts2d, _ = cv2.projectPoints(CANONICAL_FACE_3D, rvec, tvec, cam_mtx, np.zeros((4, 1)))
    pts2d = pts2d.reshape(-1, 2)

    lms = _make_blank_landmarks()
    for i, lm_idx in enumerate(CANONICAL_POSE_INDICES):
        lms[lm_idx] = pts2d[i]

    pose = estimate_head_pose(lms, w, h)
    assert pose is not None
    assert abs(pose.pitch_deg) < 2.0
    assert abs(pose.yaw_deg) < 2.0
    assert abs(pose.roll_deg) < 2.0
    assert pose.reprojection_error < 1.0


def test_blink_distinguished_from_prolonged_closure_and_unassessable_excluded():
    tracker = BlinkAndPerclosTracker(perclos_window_seconds=10.0, blink_max_duration=0.4)

    # Normal open eyes then 0.15s blink then reopen
    tracker.update(0.0, ear=0.30, ear_threshold=0.21, pitch_deg=0.0, assessable=True)
    tracker.update(0.1, ear=0.14, ear_threshold=0.21, pitch_deg=0.0, assessable=True)
    res = tracker.update(0.25, ear=0.30, ear_threshold=0.21, pitch_deg=0.0, assessable=True)
    assert res["blink_count"] == 1
    assert res["eye_closure_duration"] == 0.0

    # Unassessable frames must NEVER inflate PERCLOS or trigger closure duration
    res_unavail = tracker.update(2.0, ear=None, ear_threshold=0.21, pitch_deg=None, assessable=False)
    assert res_unavail["eyes_closed"] is False
    assert res_unavail["eye_closure_duration"] == 0.0

    # Prolonged eye closure (1.6s)
    tracker.update(3.0, ear=0.13, ear_threshold=0.21, pitch_deg=0.0, assessable=True)
    res_long = tracker.update(4.6, ear=0.13, ear_threshold=0.21, pitch_deg=0.0, assessable=True)
    assert res_long["eye_closure_duration"] >= 1.5
    assert res_long["perclos"] > 0.25


def test_yawn_and_distraction_temporal_thresholds():
    yawn = YawnTracker(yawn_min_duration=1.2, yawn_window_seconds=60.0)
    # Brief speaking / open mouth (0.5s) -> not counted as yawn
    yawn.update(0.0, mar=0.70, mar_threshold=0.62, assessable=True)
    r1 = yawn.update(0.5, mar=0.70, mar_threshold=0.62, assessable=True)
    assert r1["is_yawning"] is False
    yawn.update(0.6, mar=0.15, mar_threshold=0.62, assessable=True)
    assert yawn.yawn_count == 0

    # Sustained yawn (>1.2s)
    yawn.update(2.0, mar=0.75, mar_threshold=0.62, assessable=True)
    r2 = yawn.update(3.4, mar=0.75, mar_threshold=0.62, assessable=True)
    assert r2["is_yawning"] is True
    assert r2["yawn_count"] == 1

    # Distraction: brief glance (<2.0s) ignored; sustained >= 2.0s triggers
    dist = DistractionTracker()
    dist.update(0.0, pitch=0.0, yaw=30.0, roll=0.0, baseline_pitch=0.0, baseline_yaw=0.0,
                yaw_thresh=24.0, pitch_down_thresh=18.0, pitch_up_thresh=20.0, confirm_seconds=2.0, assessable=True)
    d1 = dist.update(1.0, pitch=0.0, yaw=30.0, roll=0.0, baseline_pitch=0.0, baseline_yaw=0.0,
                     yaw_thresh=24.0, pitch_down_thresh=18.0, pitch_up_thresh=20.0, confirm_seconds=2.0, assessable=True)
    assert d1["is_distracted"] is False
    d2 = dist.update(2.3, pitch=0.0, yaw=30.0, roll=0.0, baseline_pitch=0.0, baseline_yaw=0.0,
                     yaw_thresh=24.0, pitch_down_thresh=18.0, pitch_up_thresh=20.0, confirm_seconds=2.0, assessable=True)
    assert d2["is_distracted"] is True
    assert d2["direction"] == "looking_right"
    assert d2["distraction_count"] == 1


def test_event_lifecycle_deduplication_and_cooldown():
    tracker = TemporalEventTracker("distraction", confirm_seconds=1.0, cooldown_seconds=3.0)

    assert tracker.update(0.0, True, "warning") is None
    assert tracker.state.lifecycle == EventLifecycleState.POTENTIAL

    confirmed = tracker.update(1.2, True, "warning", confidence=0.9)
    assert confirmed is not None
    assert confirmed.is_new is True
    assert confirmed.lifecycle == EventLifecycleState.CONFIRMED
    evt_id = confirmed.event_id

    # Consecutive frames keep SAME event_id (no duplicate records)
    active = tracker.update(1.5, True, "warning", confidence=0.92)
    assert active is not None
    assert active.is_new is False
    assert active.event_id == evt_id
    assert active.lifecycle == EventLifecycleState.ACTIVE

    # Condition disappears past grace gap -> Resolved + Cooldown
    resolved = tracker.update(2.2, False, "warning")
    assert resolved is not None
    assert resolved.is_resolved is True
    assert resolved.event_id == evt_id
    assert tracker.state.lifecycle == EventLifecycleState.COOLDOWN

    # During cooldown, new triggers are suppressed until cooldown expires
    assert tracker.update(3.0, True, "warning") is None
    assert tracker.update(5.5, True, "warning") is None
    assert tracker.state.lifecycle == EventLifecycleState.POTENTIAL


def test_luminance_detection():
    dark = np.full((100, 100, 3), 10, dtype=np.uint8)
    lum = compute_frame_luminance(dark)
    assert lum["mean_brightness"] < 20.0
