"""Object detection (YOLO11n + optional custom detectors) and Pose hand-proximity analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from backend.app.core.model_manager import ModelManager

EATING_DRINKING_CLASSES = {
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
}

PRIORITY_SAFETY_CLASSES = {"cell phone"} | EATING_DRINKING_CLASSES

# MediaPipe Pose Landmarker upper-body indices: wrists (15,16) and hand landmarks (17-22)
HAND_POSE_INDICES = (15, 16, 17, 18, 19, 20, 21, 22)


@dataclass
class ObjectPoseOutput:
    pose_available: bool = False
    hand_points_norm: List[List[float]] = field(default_factory=list)
    detections: List[Dict[str, Any]] = field(default_factory=list)
    phone_near_driver: bool = False
    phone_idle_present: bool = False
    phone_confidence: Optional[float] = None
    eating_near_mouth: bool = False
    eating_idle_present: bool = False
    eating_confidence: Optional[float] = None
    seatbelt_status: str = "Custom Model Required"
    seatbelt_confidence: Optional[float] = None
    smoking_status: str = "Custom Model Required"
    smoking_near_mouth: bool = False
    smoking_confidence: Optional[float] = None
    activity_label: Optional[str] = None
    activity_confidence: Optional[float] = None


def _box_center_norm(box: List[int], w: int, h: int) -> Tuple[float, float]:
    return ((box[0] + box[2]) / (2.0 * max(1, w)), (box[1] + box[3]) / (2.0 * max(1, h)))


def _box_to_point_dist_norm(box: List[int], w: int, h: int, pt_norm: Tuple[float, float]) -> float:
    """Normalized distance from a point to the closest edge/interior of a bounding box."""
    x1, y1, x2, y2 = box[0] / max(1, w), box[1] / max(1, h), box[2] / max(1, w), box[3] / max(1, h)
    cx = min(max(pt_norm[0], x1), x2)
    cy = min(max(pt_norm[1], y1), y2)
    return math.hypot(pt_norm[0] - cx, pt_norm[1] - cy)


def _boxes_distance_norm(box_a: List[int], box_b: List[int], w: int, h: int) -> float:
    """Minimum normalized distance between two bounding boxes (0.0 when overlapping)."""
    ax1, ay1, ax2, ay2 = box_a[0] / max(1, w), box_a[1] / max(1, h), box_a[2] / max(1, w), box_a[3] / max(1, h)
    bx1, by1, bx2, by2 = box_b[0] / max(1, w), box_b[1] / max(1, h), box_b[2] / max(1, w), box_b[3] / max(1, h)
    dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0.0, max(ay1 - by2, by1 - ay2))
    return math.hypot(dx, dy)


def _in_driver_roi(cx_norm: float, cy_norm: float, driver_roi: Dict[str, Any]) -> bool:
    if not driver_roi.get("enabled", True):
        return True
    return (
        float(driver_roi.get("x1", 0.08)) <= cx_norm <= float(driver_roi.get("x2", 0.92))
        and float(driver_roi.get("y1", 0.04)) <= cy_norm <= float(driver_roi.get("y2", 0.98))
    )


def _min_box_dist_to_points(box: List[int], w: int, h: int, points: List[List[float]]) -> float:
    if not points:
        return 999.0
    return min(_box_to_point_dist_norm(box, w, h, (p[0], p[1])) for p in points)


class ObjectAndPoseDetector:
    """
    Combines MediaPipe PoseLandmarker hand/wrist tracking with Ultralytics YOLO11n and
    optional custom safety detectors to distinguish object presence from active unsafe use.
    """

    def __init__(self, model_manager: ModelManager, pose_landmarker: Any = None) -> None:
        self.model_manager = model_manager
        self.pose_landmarker = pose_landmarker

    def close(self) -> None:
        if self.pose_landmarker is not None:
            try:
                self.pose_landmarker.close()
            except Exception:
                pass
            self.pose_landmarker = None

    def detect_pose(self, frame_bgr: np.ndarray) -> List[List[float]]:
        if self.pose_landmarker is None or frame_bgr is None or frame_bgr.size == 0:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.pose_landmarker.detect(mp_img)
        if not res.pose_landmarks:
            return []
        pose_lms = res.pose_landmarks[0]
        points: List[List[float]] = []
        for idx in HAND_POSE_INDICES:
            if idx < len(pose_lms):
                lm = pose_lms[idx]
                vis = getattr(lm, "visibility", 1.0)
                if vis is None or vis >= 0.22:
                    points.append([round(float(lm.x), 4), round(float(lm.y), 4)])
        return points

    def detect_objects(
        self,
        frame_bgr: np.ndarray,
        settings: Dict[str, Any],
        face_box: Optional[List[int]],
        mouth_center_norm: Optional[List[float]],
        hand_points_norm: List[List[float]],
        driver_assessable: bool,
    ) -> ObjectPoseOutput:
        h, w = frame_bgr.shape[:2]
        inf_cfg = settings.get("inference", {})
        cam_cfg = settings.get("camera", {})
        thresholds = settings.get("thresholds", {})
        modules = settings.get("modules", {})
        driver_roi = cam_cfg.get("driver_roi", {})

        conf_thr = float(inf_cfg.get("yolo_confidence", 0.25))
        priority_conf_thr = min(conf_thr, 0.23) if conf_thr <= 0.45 else max(0.24, conf_thr * 0.7)
        iou_thr = float(inf_cfg.get("yolo_iou", 0.45))
        imgsz = int(inf_cfg.get("yolo_imgsz", 640))
        device = self.model_manager.resolve_device(str(inf_cfg.get("device", "auto")))
        prox_ratio = float(thresholds.get("phone_proximity_ratio", 0.5))

        out = ObjectPoseOutput(
            pose_available=self.pose_landmarker is not None,
            hand_points_norm=hand_points_norm,
        )

        # 1. Pretrained YOLO11n (cell phone, bottle, cup, food, person)
        yolo = self.model_manager.get_yolo_pretrained()
        if yolo is not None:
            try:
                results = yolo.predict(
                    frame_bgr,
                    conf=min(conf_thr, priority_conf_thr),
                    iou=iou_thr,
                    imgsz=imgsz,
                    device=device,
                    verbose=False,
                )
                if results:
                    res = results[0]
                    names = res.names if hasattr(res, "names") else yolo.names
                    for box in res.boxes:
                        cls_id = int(box.cls[0])
                        label = str(names.get(cls_id, cls_id))
                        conf = round(float(box.conf[0]), 3)
                        required_conf = priority_conf_thr if label in PRIORITY_SAFETY_CLASSES else conf_thr
                        if conf < required_conf:
                            continue

                        xyxy = [int(v) for v in box.xyxy[0].tolist()]
                        cx_n, cy_n = _box_center_norm(xyxy, w, h)
                        y1_n = xyxy[1] / max(1, h)
                        in_roi = _in_driver_roi(cx_n, cy_n, driver_roi)

                        det_entry = {
                            "label": label,
                            "confidence": conf,
                            "box": xyxy,
                            "in_driver_roi": in_roi,
                            "active_usage": False,
                            "source": "yolo11n",
                        }
                        out.detections.append(det_entry)

                        if not in_roi:
                            continue

                        if label == "cell phone" and modules.get("phone_usage", True):
                            dist_hand = _min_box_dist_to_points(xyxy, w, h, hand_points_norm)
                            dist_face = (
                                _boxes_distance_norm(xyxy, face_box, w, h)
                                if face_box is not None
                                else 999.0
                            )
                            near_hand = dist_hand <= (prox_ratio * 0.35)
                            near_face = dist_face <= (prox_ratio * 0.40)
                            held_elevated = y1_n < 0.78 and (bool(hand_points_norm) or face_box is not None)
                            if near_hand or near_face or held_elevated:
                                out.phone_near_driver = True
                                out.phone_confidence = max(out.phone_confidence or 0.0, conf)
                                det_entry["active_usage"] = True
                            else:
                                out.phone_idle_present = True
                                out.phone_confidence = max(out.phone_confidence or 0.0, conf)

                        elif label in EATING_DRINKING_CLASSES and modules.get("eating_drinking", True):
                            dist_mouth = (
                                _box_to_point_dist_norm(xyxy, w, h, (mouth_center_norm[0], mouth_center_norm[1]))
                                if mouth_center_norm is not None
                                else 999.0
                            )
                            dist_face = (
                                _boxes_distance_norm(xyxy, face_box, w, h)
                                if face_box is not None
                                else 999.0
                            )
                            dist_hand = _min_box_dist_to_points(xyxy, w, h, hand_points_norm)
                            near_mouth = dist_mouth <= (prox_ratio * 0.40) or dist_face <= (prox_ratio * 0.25)
                            near_hand_elevated = dist_hand <= (prox_ratio * 0.32) and y1_n < 0.76
                            if near_mouth or near_hand_elevated:
                                out.eating_near_mouth = True
                                out.eating_confidence = max(out.eating_confidence or 0.0, conf)
                                det_entry["active_usage"] = True
                            else:
                                out.eating_idle_present = True
                                out.eating_confidence = max(out.eating_confidence or 0.0, conf)
            except Exception:
                if device != "cpu":
                    try:
                        yolo.predict(frame_bgr, conf=conf_thr, imgsz=imgsz, device="cpu", verbose=False)
                    except Exception:
                        pass

        # 2. Custom Seat Belt Detector (only if weights exist)
        sb_model = self.model_manager.get_custom_yolo("seatbelt")
        if sb_model is None:
            out.seatbelt_status = "Custom Model Required"
        elif not driver_assessable:
            out.seatbelt_status = "Seat Belt Status Unknown"
        elif modules.get("seatbelt", True):
            try:
                sb_res = sb_model.predict(frame_bgr, conf=conf_thr, imgsz=imgsz, device=device, verbose=False)
                sb_detected = False
                sb_absent = False
                best_conf = 0.0
                if sb_res:
                    names = sb_res[0].names
                    for box in sb_res[0].boxes:
                        lbl = str(names.get(int(box.cls[0]), "")).lower()
                        conf = round(float(box.conf[0]), 3)
                        xyxy = [int(v) for v in box.xyxy[0].tolist()]
                        cx_n, cy_n = _box_center_norm(xyxy, w, h)
                        if not _in_driver_roi(cx_n, cy_n, driver_roi):
                            continue
                        out.detections.append(
                            {"label": lbl, "confidence": conf, "box": xyxy, "in_driver_roi": True, "source": "seatbelt_custom"}
                        )
                        best_conf = max(best_conf, conf)
                        if "no" in lbl or "absent" in lbl or "unbuckled" in lbl:
                            sb_absent = True
                        elif "seatbelt" in lbl or "belt" in lbl:
                            sb_detected = True
                if sb_detected:
                    out.seatbelt_status = "Seat Belt Detected"
                    out.seatbelt_confidence = best_conf
                elif sb_absent:
                    out.seatbelt_status = "Seat Belt Not Detected"
                    out.seatbelt_confidence = best_conf
                else:
                    out.seatbelt_status = "Seat Belt Status Unknown"
            except Exception:
                out.seatbelt_status = "Seat Belt Status Unknown"

        # 3. Custom Smoking Detector (only if weights exist)
        sm_model = self.model_manager.get_custom_yolo("smoking")
        if sm_model is None:
            out.smoking_status = "Custom Model Required"
        elif modules.get("smoking", False):
            try:
                sm_res = sm_model.predict(frame_bgr, conf=conf_thr, imgsz=imgsz, device=device, verbose=False)
                out.smoking_status = "Not Detected"
                if sm_res:
                    names = sm_res[0].names
                    for box in sm_res[0].boxes:
                        lbl = str(names.get(int(box.cls[0]), "")).lower()
                        conf = round(float(box.conf[0]), 3)
                        xyxy = [int(v) for v in box.xyxy[0].tolist()]
                        cx_n, cy_n = _box_center_norm(xyxy, w, h)
                        if not _in_driver_roi(cx_n, cy_n, driver_roi):
                            continue
                        out.detections.append(
                            {"label": lbl, "confidence": conf, "box": xyxy, "in_driver_roi": True, "source": "smoking_custom"}
                        )
                        near_mouth = (
                            mouth_center_norm is not None
                            and _box_to_point_dist_norm(xyxy, w, h, (mouth_center_norm[0], mouth_center_norm[1])) <= (prox_ratio * 0.35)
                        )
                        if near_mouth:
                            out.smoking_near_mouth = True
                            out.smoking_status = "Probable Smoking"
                            out.smoking_confidence = max(out.smoking_confidence or 0.0, conf)
                        else:
                            out.smoking_status = "Object Detected (Idle)"
                            out.smoking_confidence = max(out.smoking_confidence or 0.0, conf)
            except Exception:
                out.smoking_status = "Monitoring Unavailable"

        # 4. Optional Activity Classifier (only if valid weights exist)
        if modules.get("activity_classifier", False):
            cls_model, meta = self.model_manager.get_activity_classifier(str(inf_cfg.get("device", "auto")))
            if cls_model is not None and meta:
                try:
                    import torch

                    sz = int(meta["img_size"])
                    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (sz, sz)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                    tensor = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(meta["device"])
                    with torch.no_grad():
                        probs = torch.softmax(cls_model(tensor), dim=1)[0]
                        top_idx = int(torch.argmax(probs).item())
                        out.activity_label = meta["classes"][top_idx]
                        out.activity_confidence = round(float(probs[top_idx].item()), 3)
                except Exception:
                    pass

        return out
