"""Geometric and photometric utilities for facial landmarks, head pose, and image quality."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

# MediaPipe 478-landmark indices
RIGHT_EYE_INDICES = (33, 160, 158, 133, 153, 144)
LEFT_EYE_INDICES = (362, 385, 387, 263, 373, 380)
MOUTH_CORNER_INDICES = (78, 308)
MOUTH_VERTICAL_PAIRS = ((81, 178), (13, 14), (311, 402))

# Iris and surrounding eye bounds (present in 478-point FaceLandmarker)
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER = 473
RIGHT_EYE_BOUNDS = (33, 133, 159, 145)
LEFT_EYE_BOUNDS = (362, 263, 386, 374)

# 6-point canonical face model aligned to OpenCV camera frame (+X right, +Y down, +Z away from camera)
CANONICAL_POSE_INDICES = (1, 152, 33, 263, 61, 291)
CANONICAL_FACE_3D = np.array(
    [
        (0.0, 0.0, 0.0),        # Nose tip (1)
        (0.0, 63.6, 12.5),      # Chin (152)
        (-43.3, -32.7, 26.0),   # Image-left eye outer corner (33)
        (43.3, -32.7, 26.0),    # Image-right eye outer corner (263)
        (-28.9, 28.9, 24.1),    # Image-left mouth corner (61)
        (28.9, 28.9, 24.1),     # Image-right mouth corner (291)
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class HeadPoseResult:
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    rvec: Tuple[float, float, float]
    tvec: Tuple[float, float, float]
    reprojection_error: float


def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    dx = float(p1[0]) - float(p2[0])
    dy = float(p1[1]) - float(p2[1])
    return math.hypot(dx, dy)


def compute_eye_ear(landmarks_px: np.ndarray, eye_indices: Sequence[int]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 2D eye landmark points."""
    p1, p2, p3, p4, p5, p6 = [landmarks_px[idx] for idx in eye_indices]
    vertical_a = euclidean_distance(p2, p6)
    vertical_b = euclidean_distance(p3, p5)
    horizontal = euclidean_distance(p1, p4)
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def compute_ears(landmarks_px: np.ndarray) -> Tuple[float, float, float]:
    """Return (left_ear, right_ear, average_ear)."""
    right_ear = compute_eye_ear(landmarks_px, RIGHT_EYE_INDICES)
    left_ear = compute_eye_ear(landmarks_px, LEFT_EYE_INDICES)
    return left_ear, right_ear, float((left_ear + right_ear) / 2.0)


def compute_mar(landmarks_px: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio (MAR) from inner-lip vertical pairs and corners."""
    left_corner = landmarks_px[MOUTH_CORNER_INDICES[0]]
    right_corner = landmarks_px[MOUTH_CORNER_INDICES[1]]
    horizontal = euclidean_distance(left_corner, right_corner)
    if horizontal <= 1e-6:
        return 0.0
    vertical_sum = sum(
        euclidean_distance(landmarks_px[top_idx], landmarks_px[bot_idx])
        for top_idx, bot_idx in MOUTH_VERTICAL_PAIRS
    )
    return float(vertical_sum / (len(MOUTH_VERTICAL_PAIRS) * horizontal))


def estimate_head_pose(
    landmarks_px: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> Optional[HeadPoseResult]:
    """Estimate head orientation (pitch, yaw, roll in degrees) using OpenCV solvePnP."""
    if len(landmarks_px) <= max(CANONICAL_POSE_INDICES):
        return None

    image_points = np.array(
        [landmarks_px[idx][:2] for idx in CANONICAL_POSE_INDICES],
        dtype=np.float64,
    )
    focal_length = float(max(frame_width, frame_height))
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        CANONICAL_FACE_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    # Compute reprojection error to catch degenerate fits
    projected, _ = cv2.projectPoints(CANONICAL_FACE_3D, rvec, tvec, camera_matrix, dist_coeffs)
    reproj_error = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))

    rmat, _ = cv2.Rodrigues(rvec)
    # Extract Euler angles cleanly around neutral identity orientation:
    # pitch (+ up, - down), yaw (+ right, - left), roll (+ clockwise tilt)
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = 0.0

    return HeadPoseResult(
        pitch_deg=round(float(pitch), 2),
        yaw_deg=round(float(yaw), 2),
        roll_deg=round(float(roll), 2),
        rvec=(float(rvec[0, 0]), float(rvec[1, 0]), float(rvec[2, 0])),
        tvec=(float(tvec[0, 0]), float(tvec[1, 0]), float(tvec[2, 0])),
        reprojection_error=round(reproj_error, 2),
    )


def estimate_gaze_offset(landmarks_px: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Estimate normalized iris position within the eye sockets when 478 iris landmarks are available.
    Returns values centered near 0.0 (-0.5 left/up to +0.5 right/down). Note this is an
    approximate geometric indicator, not calibrated corneal-reflection eye tracking.
    """
    if len(landmarks_px) <= LEFT_IRIS_CENTER:
        return None

    def _eye_offset(iris_idx: int, bounds: Tuple[int, int, int, int]) -> Tuple[float, float]:
        left_pt = landmarks_px[bounds[0]]
        right_pt = landmarks_px[bounds[1]]
        top_pt = landmarks_px[bounds[2]]
        bot_pt = landmarks_px[bounds[3]]
        iris_pt = landmarks_px[iris_idx]

        eye_w = max(abs(float(right_pt[0]) - float(left_pt[0])), 1e-6)
        eye_h = max(abs(float(bot_pt[1]) - float(top_pt[1])), 1e-6)
        cx = (float(left_pt[0]) + float(right_pt[0])) / 2.0
        cy = (float(top_pt[1]) + float(bot_pt[1])) / 2.0
        dx = (float(iris_pt[0]) - cx) / eye_w
        dy = (float(iris_pt[1]) - cy) / eye_h
        return dx, dy

    rx, ry = _eye_offset(RIGHT_IRIS_CENTER, RIGHT_EYE_BOUNDS)
    lx, ly = _eye_offset(LEFT_IRIS_CENTER, LEFT_EYE_BOUNDS)
    return {
        "horizontal": round((rx + lx) / 2.0, 3),
        "vertical": round((ry + ly) / 2.0, 3),
    }


def compute_frame_luminance(frame_bgr: np.ndarray) -> Dict[str, float]:
    """Compute grayscale mean brightness and contrast (std dev) to detect poor lighting."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    return {
        "mean_brightness": round(mean_val, 2),
        "contrast_std": round(std_val, 2),
    }
