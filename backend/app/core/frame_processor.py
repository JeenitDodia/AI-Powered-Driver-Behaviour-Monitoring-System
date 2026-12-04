"""Per-frame CV orchestration: resizing, skipped-frame scheduling, inference, and HUD annotation."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.analysis.behaviour_engine import BehaviourEngine, DetectorBundleInput
from backend.app.core.model_manager import ModelManager
from backend.app.detection.face_detector import FaceAnalysisOutput, FaceAndLandmarkDetector
from backend.app.detection.geometry import LEFT_EYE_INDICES, RIGHT_EYE_INDICES
from backend.app.detection.object_detector import ObjectAndPoseDetector, ObjectPoseOutput

MOUTH_RING_INDICES = (61, 291, 78, 308, 13, 14, 81, 178, 311, 402)


class FrameProcessor:
    """Executes MediaPipe Face/Pose + YOLO11n + custom models and draws visual overlays."""

    def __init__(
        self,
        model_manager: ModelManager,
        behaviour_engine: BehaviourEngine,
        settings: Dict[str, Any],
    ) -> None:
        self.model_manager = model_manager
        self.behaviour_engine = behaviour_engine
        self.settings = settings

        inf = settings.get("inference", {})
        face_lm = model_manager.create_face_landmarker(
            min_det_conf=float(inf.get("face_min_detection_confidence", 0.5)),
            min_pres_conf=float(inf.get("face_min_presence_confidence", 0.5)),
            min_track_conf=float(inf.get("face_min_tracking_confidence", 0.5)),
        )
        pose_lm = model_manager.create_pose_landmarker(
            min_det_conf=float(inf.get("face_min_detection_confidence", 0.5))
        )
        self.face_detector = FaceAndLandmarkDetector(face_lm)
        self.object_detector = ObjectAndPoseDetector(model_manager, pose_lm)

        self._frame_idx: int = 0
        self._last_hand_points: List[List[float]] = []
        self._last_obj_out: ObjectPoseOutput = ObjectPoseOutput(
            seatbelt_status="Custom Model Required"
            if not model_manager.get_availability_flags().get("seatbelt", False)
            else "Seat Belt Status Unknown",
            smoking_status="Custom Model Required"
            if not model_manager.get_availability_flags().get("smoking", False)
            else "Not Detected",
        )

    def update_settings(self, settings: Dict[str, Any]) -> None:
        self.settings = settings
        self.behaviour_engine.update_settings(settings)

    def close(self) -> None:
        self.face_detector.close()
        self.object_detector.close()

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        camera_error: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any], FaceAnalysisOutput, float]:
        t0 = time.perf_counter()
        cam_cfg = self.settings.get("camera", {})
        thresh = self.settings.get("thresholds", {})
        target_w = int(cam_cfg.get("frame_width", 640))
        target_h = int(cam_cfg.get("frame_height", 480))

        if frame_bgr is not None and frame_bgr.size > 0:
            src_h, src_w = frame_bgr.shape[:2]
            max_dim = max(target_w, target_h)
            if max(src_w, src_h) > max_dim:
                scale = max_dim / float(max(src_w, src_h))
                new_w = max(2, int(round(src_w * scale)))
                new_h = max(2, int(round(src_h * scale)))
                frame = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                frame = frame_bgr.copy()
        else:
            frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)

        if camera_error:
            face_out = FaceAnalysisOutput(
                driver_status="Monitoring Unavailable",
                monitoring_quality=0.0,
                brightness=0.0,
                face_detected=False,
            )
            bundle = DetectorBundleInput(
                timestamp=timestamp,
                driver_status="Monitoring Unavailable",
                monitoring_quality=0.0,
                brightness=0.0,
                face_detected=False,
                camera_error=camera_error,
            )
            analysis = self.behaviour_engine.process_frame_inputs(bundle, frame)
            annotated = self._annotate_frame(frame, face_out, self._last_obj_out, analysis)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return annotated, analysis, face_out, latency_ms

        face_out = self.face_detector.analyze(
            frame,
            driver_roi=cam_cfg.get("driver_roi", {}),
            min_brightness=float(thresh.get("min_brightness", 35.0)),
            max_brightness=float(thresh.get("max_brightness", 235.0)),
        )

        pose_skip = max(1, int(cam_cfg.get("pose_frame_skip", 2)))
        yolo_skip = max(1, int(cam_cfg.get("yolo_frame_skip", 2)))

        if self._frame_idx % pose_skip == 0:
            self._last_hand_points = self.object_detector.detect_pose(frame)

        if self._frame_idx % yolo_skip == 0:
            self._last_obj_out = self.object_detector.detect_objects(
                frame_bgr=frame,
                settings=self.settings,
                face_box=face_out.face_box,
                mouth_center_norm=face_out.mouth_center_norm,
                hand_points_norm=self._last_hand_points,
                driver_assessable=face_out.face_detected and face_out.driver_status == "Driver Detected",
            )

        self._frame_idx += 1
        obj_out = self._last_obj_out

        bundle = DetectorBundleInput(
            timestamp=timestamp,
            driver_status=face_out.driver_status,
            monitoring_quality=face_out.monitoring_quality,
            brightness=face_out.brightness,
            face_detected=face_out.face_detected,
            face_box=face_out.face_box,
            ear_left=face_out.ear_left,
            ear_right=face_out.ear_right,
            ear_avg=face_out.ear_avg,
            mar=face_out.mar,
            pitch_deg=face_out.pitch_deg,
            yaw_deg=face_out.yaw_deg,
            roll_deg=face_out.roll_deg,
            gaze_offset=face_out.gaze_offset,
            pose_available=obj_out.pose_available,
            hand_points_norm=self._last_hand_points,
            mouth_center_norm=face_out.mouth_center_norm,
            object_detections=obj_out.detections,
            phone_near_driver=obj_out.phone_near_driver,
            phone_confidence=obj_out.phone_confidence,
            phone_idle_present=obj_out.phone_idle_present,
            eating_near_mouth=obj_out.eating_near_mouth,
            eating_confidence=obj_out.eating_confidence,
            eating_idle_present=obj_out.eating_idle_present,
            seatbelt_status=obj_out.seatbelt_status,
            seatbelt_confidence=obj_out.seatbelt_confidence,
            smoking_status=obj_out.smoking_status,
            smoking_near_mouth=obj_out.smoking_near_mouth,
            smoking_confidence=obj_out.smoking_confidence,
            activity_label=obj_out.activity_label,
            activity_confidence=obj_out.activity_confidence,
            camera_error=camera_error,
        )

        analysis = self.behaviour_engine.process_frame_inputs(bundle, frame)
        annotated = self._annotate_frame(frame, face_out, obj_out, analysis)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return annotated, analysis, face_out, latency_ms

    def _annotate_frame(
        self,
        frame: np.ndarray,
        face_out: FaceAnalysisOutput,
        obj_out: ObjectPoseOutput,
        analysis: Dict[str, Any],
    ) -> np.ndarray:
        ui = self.settings.get("ui", {})
        cam_cfg = self.settings.get("camera", {})
        h, w = frame.shape[:2]

        if ui.get("show_driver_roi", True):
            roi = cam_cfg.get("driver_roi", {})
            if roi.get("enabled", True):
                rx1 = int(float(roi.get("x1", 0.1)) * w)
                ry1 = int(float(roi.get("y1", 0.05)) * h)
                rx2 = int(float(roi.get("x2", 0.9)) * w)
                ry2 = int(float(roi.get("y2", 0.98)) * h)
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (200, 180, 40), 1)
                if ui.get("show_labels", True):
                    cv2.putText(frame, "DRIVER ROI", (rx1 + 6, ry1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 180, 40), 1)

        if ui.get("show_boxes", True) and face_out.face_box:
            x1, y1, x2, y2 = face_out.face_box
            drowsy = analysis.get("drowsiness_status", "Alert")
            box_color = (60, 200, 90)
            if drowsy in ("Critical Eye Closure",):
                box_color = (60, 60, 235)
            elif drowsy in ("Drowsiness Warning", "Possible Fatigue") or analysis.get("distraction", {}).get("is_distracted"):
                box_color = (40, 170, 245)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            if ui.get("show_labels", True):
                cv2.putText(frame, face_out.driver_status, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2)

        if ui.get("show_landmarks", True) and face_out.landmarks_px is not None:
            lms = face_out.landmarks_px
            for idx in (*LEFT_EYE_INDICES, *RIGHT_EYE_INDICES):
                pt = (int(lms[idx][0]), int(lms[idx][1]))
                cv2.circle(frame, pt, 2, (0, 255, 255), -1)
            for idx in MOUTH_RING_INDICES:
                pt = (int(lms[idx][0]), int(lms[idx][1]))
                cv2.circle(frame, pt, 2, (255, 190, 60), -1)
            if len(lms) > 473:
                cv2.circle(frame, (int(lms[468][0]), int(lms[468][1])), 3, (80, 255, 120), -1)
                cv2.circle(frame, (int(lms[473][0]), int(lms[473][1])), 3, (80, 255, 120), -1)

        if ui.get("show_landmarks", True) and obj_out.hand_points_norm:
            for pt in obj_out.hand_points_norm:
                cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 3, (56, 189, 248), -1)

        if ui.get("show_boxes", True):
            for det in obj_out.detections:
                x1, y1, x2, y2 = det["box"]
                if det.get("active_usage"):
                    color = (40, 70, 245)
                elif det.get("in_driver_roi"):
                    color = (255, 180, 50)
                else:
                    color = (140, 140, 140)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if ui.get("show_labels", True):
                    txt = det["label"]
                    if det.get("active_usage"):
                        txt = f"{txt} [ACTIVE]"
                    if ui.get("show_confidence", True):
                        txt = f"{txt} {det['confidence']:.2f}"
                    cv2.putText(frame, txt, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

        # Compact status bar at top-left
        risk_val = analysis.get("risk", {}).get("score")
        risk_txt = f"Risk: {risk_val:.1f}" if risk_val is not None else "Risk: Unavailable"
        ear_val = analysis.get("ear", {}).get("avg")
        ear_txt = f"EAR: {ear_val:.2f}" if ear_val is not None else "EAR: --"
        mar_val = analysis.get("yawn", {}).get("mar")
        mar_txt = f"MAR: {mar_val:.2f}" if mar_val is not None else "MAR: --"

        cv2.rectangle(frame, (0, 0), (w, 28), (12, 16, 24), -1)
        cv2.putText(
            frame,
            f"{analysis.get('driver_status')} | {analysis.get('drowsiness_status')} | {ear_txt} | {mar_txt} | {risk_txt}",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (225, 240, 255),
            1,
        )
        if analysis.get("camera_error"):
            cv2.rectangle(frame, (12, h - 46), (w - 12, h - 12), (20, 20, 160), -1)
            cv2.putText(frame, str(analysis["camera_error"])[:78], (20, h - 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        return frame
