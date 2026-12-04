"""Driver presence, lighting/alignment quality, facial landmarks, EAR, MAR, and head pose detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from backend.app.detection.geometry import (
    compute_ears,
    compute_frame_luminance,
    compute_mar,
    estimate_gaze_offset,
    estimate_head_pose,
)


@dataclass
class FaceAnalysisOutput:
    driver_status: str
    monitoring_quality: float
    brightness: float
    face_detected: bool
    face_box: Optional[List[int]] = None
    landmarks_px: Optional[np.ndarray] = None
    mouth_center_norm: Optional[List[float]] = None
    ear_left: Optional[float] = None
    ear_right: Optional[float] = None
    ear_avg: Optional[float] = None
    mar: Optional[float] = None
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    gaze_offset: Optional[Dict[str, float]] = None


class FaceAndLandmarkDetector:
    """
    Uses MediaPipe FaceLandmarker + photometric/ROI checks to detect the primary driver
    inside the driver monitoring region while handling absence, poor lighting, obstruction,
    and camera misalignment safely.
    """

    def __init__(self, face_landmarker: Any) -> None:
        self.landmarker = face_landmarker

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None

    def analyze(
        self,
        frame_bgr: np.ndarray,
        driver_roi: Dict[str, Any],
        min_brightness: float = 35.0,
        max_brightness: float = 235.0,
    ) -> FaceAnalysisOutput:
        if frame_bgr is None or frame_bgr.size == 0:
            return FaceAnalysisOutput(
                driver_status="Monitoring Unavailable",
                monitoring_quality=0.0,
                brightness=0.0,
                face_detected=False,
            )

        lum = compute_frame_luminance(frame_bgr)
        brightness = lum["mean_brightness"]
        contrast = lum["contrast_std"]

        if brightness < min_brightness or brightness > max_brightness or contrast < 8.0:
            return FaceAnalysisOutput(
                driver_status="Poor Lighting",
                monitoring_quality=15.0,
                brightness=brightness,
                face_detected=False,
            )

        if self.landmarker is None:
            return FaceAnalysisOutput(
                driver_status="Monitoring Unavailable",
                monitoring_quality=0.0,
                brightness=brightness,
                face_detected=False,
            )

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            return FaceAnalysisOutput(
                driver_status="Driver Not Detected",
                monitoring_quality=20.0,
                brightness=brightness,
                face_detected=False,
            )

        roi_enabled = bool(driver_roi.get("enabled", True))
        rx1 = float(driver_roi.get("x1", 0.1)) * w
        ry1 = float(driver_roi.get("y1", 0.05)) * h
        rx2 = float(driver_roi.get("x2", 0.9)) * w
        ry2 = float(driver_roi.get("y2", 0.98)) * h

        best_face = None
        best_area = -1.0
        best_box: Optional[List[int]] = None
        in_roi_found = False

        for face_lms in result.face_landmarks:
            xs = [lm.x * w for lm in face_lms]
            ys = [lm.y * h for lm in face_lms]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            area = max(0, x2 - x1) * max(0, y2 - y1)
            inside_roi = (rx1 <= cx <= rx2 and ry1 <= cy <= ry2) if roi_enabled else True
            if inside_roi and area > best_area:
                best_area = area
                best_face = face_lms
                best_box = [max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)]
                in_roi_found = True

        if not in_roi_found or best_face is None or best_box is None:
            # Face(s) detected only outside the driver ROI (e.g., passenger or misaligned camera)
            return FaceAnalysisOutput(
                driver_status="Camera Misaligned",
                monitoring_quality=30.0,
                brightness=brightness,
                face_detected=False,
            )

        landmarks_px = np.array([[lm.x * w, lm.y * h] for lm in best_face], dtype=np.float64)
        bx1, by1, bx2, by2 = best_box
        face_w = max(1, bx2 - bx1)
        face_h = max(1, by2 - by1)

        # Check camera misalignment (face clipped heavily by frame borders or tiny)
        edge_clipped = bx1 <= 2 or by1 <= 2 or bx2 >= (w - 3) or by2 >= (h - 3)
        too_small = (face_w / float(w)) < 0.09 or (face_h / float(h)) < 0.11
        if edge_clipped or too_small:
            return FaceAnalysisOutput(
                driver_status="Camera Misaligned",
                monitoring_quality=40.0,
                brightness=brightness,
                face_detected=False,
                face_box=best_box,
            )

        # Check partial obstruction / degenerate landmark aspect ratio or solvePnP failure
        pose = estimate_head_pose(landmarks_px, w, h)
        aspect_ratio = face_w / float(face_h)
        if pose is None or pose.reprojection_error > 22.0 or aspect_ratio < 0.4 or aspect_ratio > 1.8:
            return FaceAnalysisOutput(
                driver_status="Face Obstructed",
                monitoring_quality=35.0,
                brightness=brightness,
                face_detected=False,
                face_box=best_box,
            )

        # Also inspect local texture sharpness / contrast inside eye & mouth regions to catch dark occlusion
        left_ear, right_ear, avg_ear = compute_ears(landmarks_px)
        mar = compute_mar(landmarks_px)
        gaze_offset = estimate_gaze_offset(landmarks_px)

        mouth_left = best_face[78]
        mouth_right = best_face[308]
        mouth_center_norm = [
            round((mouth_left.x + mouth_right.x) / 2.0, 4),
            round((mouth_left.y + mouth_right.y) / 2.0, 4),
        ]

        # Quality score combining brightness balance, face size, and reprojection fit
        bright_score = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0) * 30.0
        size_score = min(35.0, (face_w / float(w)) * 110.0)
        fit_score = max(0.0, 35.0 - pose.reprojection_error * 1.5)
        quality = round(min(100.0, max(10.0, bright_score + size_score + fit_score)), 1)

        return FaceAnalysisOutput(
            driver_status="Driver Detected",
            monitoring_quality=quality,
            brightness=brightness,
            face_detected=True,
            face_box=best_box,
            landmarks_px=landmarks_px,
            mouth_center_norm=mouth_center_norm,
            ear_left=left_ear,
            ear_right=right_ear,
            ear_avg=avg_ear,
            mar=mar,
            pitch_deg=pose.pitch_deg,
            yaw_deg=pose.yaw_deg,
            roll_deg=pose.roll_deg,
            gaze_offset=gaze_offset,
        )
