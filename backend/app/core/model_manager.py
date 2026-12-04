"""Thread-safe model manager with CUDA/CPU auto-detection, lazy loading, and availability reporting."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from backend.app.config import get_config
from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


class ModelManager:
    """Manages pretrained and optional custom CV models without redundant memory allocation."""

    @property
    def _cfg(self):
        return get_config()

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._yolo_pretrained = None
        self._face_landmarker = None
        self._pose_landmarker = None
        self._seatbelt_model = None
        self._smoking_model = None
        self._activity_model = None
        self._activity_meta: Dict[str, Any] = {}
        self._load_errors: Dict[str, str] = {}
        self._warmed_up = False

    def resolve_device(self, preferred: str = "auto") -> str:
        pref = (preferred or "auto").lower()
        if pref == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            return "0"
        if pref == "cuda":
            logger.warning("CUDA requested but not available; falling back to CPU.")
        return "cpu"

    def cuda_info(self) -> Dict[str, Any]:
        avail = bool(torch.cuda.is_available())
        info: Dict[str, Any] = {"available": avail, "device_name": None, "vram_gb": None}
        if avail:
            try:
                props = torch.cuda.get_device_properties(0)
                info["device_name"] = props.name
                info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            except Exception as exc:
                info["error"] = str(exc)
        return info

    def _model_paths(self) -> Dict[str, Path]:
        return {
            "yolo11n": self._cfg.pretrained_models_dir / "yolo11n.pt",
            "face_landmarker": self._cfg.pretrained_models_dir / "face_landmarker.task",
            "pose_landmarker": self._cfg.pretrained_models_dir / "pose_landmarker_lite.task",
            "seatbelt": self._cfg.custom_models_dir / "seatbelt_detector.pt",
            "smoking": self._cfg.custom_models_dir / "smoking_detector.pt",
            "activity_classifier": self._cfg.custom_models_dir / "activity_classifier.pth",
        }

    def get_availability_flags(self) -> Dict[str, bool]:
        paths = self._model_paths()
        return {k: p.exists() for k, p in paths.items()}

    def get_models_status(self) -> Dict[str, Any]:
        paths = self._model_paths()
        specs = [
            (
                "face_landmarker",
                "MediaPipe Face Landmarker",
                "Pretrained",
                True,
                "478 facial & iris landmarks for EAR, MAR, blink, and solvePnP head pose.",
            ),
            (
                "pose_landmarker",
                "MediaPipe Pose Landmarker Lite",
                "Pretrained",
                False,
                "Upper-body wrist & shoulder landmarks for phone and eating/drinking proximity.",
            ),
            (
                "yolo11n",
                "Ultralytics YOLO11n (COCO)",
                "Pretrained",
                True,
                "Detects person, cell phone, bottle, cup, and food classes.",
            ),
            (
                "seatbelt",
                "Custom Seat Belt Detector (YOLO)",
                "Custom",
                False,
                "Place custom-trained weights at models/custom/seatbelt_detector.pt.",
            ),
            (
                "smoking",
                "Custom Smoking Detector (YOLO)",
                "Custom",
                False,
                "Place custom-trained weights at models/custom/smoking_detector.pt.",
            ),
            (
                "activity_classifier",
                "Driver Activity Classifier (PyTorch)",
                "Custom",
                False,
                "Optional MobileNetV3/EfficientNet checkpoint at models/custom/activity_classifier.pth.",
            ),
        ]

        items: List[Dict[str, Any]] = []
        for key, display_name, kind, required, notes in specs:
            p = paths[key]
            exists = p.exists()
            items.append(
                {
                    "key": key,
                    "display_name": display_name,
                    "kind": kind,
                    "required": required,
                    "available": exists,
                    "status": "Available" if exists else ("Missing" if required else "Custom Model Required"),
                    "size_mb": round(p.stat().st_size / (1024**2), 2) if exists else 0.0,
                    "path": str(p.relative_to(self._cfg.root_dir)),
                    "error": self._load_errors.get(key),
                    "notes": notes,
                }
            )
        return {"cuda": self.cuda_info(), "models": items}

    def get_yolo_pretrained(self):
        with self._lock:
            if self._yolo_pretrained is not None:
                return self._yolo_pretrained
            path = self._model_paths()["yolo11n"]
            if not path.exists():
                self._load_errors["yolo11n"] = f"Weights not found at {path}"
                return None
            try:
                from ultralytics import YOLO

                self._yolo_pretrained = YOLO(str(path))
                self._load_errors.pop("yolo11n", None)
                return self._yolo_pretrained
            except Exception as exc:
                self._load_errors["yolo11n"] = str(exc)
                logger.error("Failed loading YOLO11n: %s", exc)
                return None

    def create_face_landmarker(
        self,
        min_det_conf: float = 0.5,
        min_pres_conf: float = 0.5,
        min_track_conf: float = 0.5,
    ):
        """Create an isolated MediaPipe FaceLandmarker instance (IMAGE mode for thread/timestamp safety)."""
        path = self._model_paths()["face_landmarker"]
        if not path.exists():
            self._load_errors["face_landmarker"] = f"Task model not found at {path}"
            return None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=min_det_conf,
                min_face_presence_confidence=min_pres_conf,
                min_tracking_confidence=min_track_conf,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._load_errors.pop("face_landmarker", None)
            return mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            self._load_errors["face_landmarker"] = str(exc)
            logger.error("Failed creating FaceLandmarker: %s", exc)
            return None

    def create_pose_landmarker(self, min_det_conf: float = 0.5):
        path = self._model_paths()["pose_landmarker"]
        if not path.exists():
            self._load_errors["pose_landmarker"] = f"Task model not found at {path}"
            return None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=min_det_conf,
                min_pose_presence_confidence=min_det_conf,
                min_tracking_confidence=min_det_conf,
            )
            self._load_errors.pop("pose_landmarker", None)
            return mp_vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            self._load_errors["pose_landmarker"] = str(exc)
            logger.error("Failed creating PoseLandmarker: %s", exc)
            return None

    def get_custom_yolo(self, kind: str):
        """Load optional custom YOLO model ('seatbelt' or 'smoking') only if weights exist."""
        with self._lock:
            cache_attr = f"_{kind}_model"
            cached = getattr(self, cache_attr, None)
            if cached is not None:
                return cached
            path = self._model_paths().get(kind)
            if path is None or not path.exists():
                return None
            try:
                from ultralytics import YOLO

                model = YOLO(str(path))
                setattr(self, cache_attr, model)
                self._load_errors.pop(kind, None)
                return model
            except Exception as exc:
                self._load_errors[kind] = str(exc)
                logger.error("Failed loading custom %s model: %s", kind, exc)
                return None

    def get_activity_classifier(self, preferred_device: str = "auto"):
        with self._lock:
            if self._activity_model is not None:
                return self._activity_model, self._activity_meta
            path = self._model_paths()["activity_classifier"]
            if not path.exists():
                return None, {}
            try:
                from training.train_classifier import build_classifier_model

                dev_str = "cuda" if self.resolve_device(preferred_device) != "cpu" else "cpu"
                device = torch.device(dev_str)
                ckpt = torch.load(path, map_location=device, weights_only=True)
                classes = ckpt["classes"]
                arch = str(ckpt.get("architecture", "mobilenet_v3_small"))
                img_size = int(ckpt.get("img_size", 224))
                model = build_classifier_model(arch, num_classes=len(classes), pretrained=False).to(device)
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._activity_model = model
                self._activity_meta = {"classes": classes, "img_size": img_size, "device": device}
                self._load_errors.pop("activity_classifier", None)
                return self._activity_model, self._activity_meta
            except Exception as exc:
                self._load_errors["activity_classifier"] = str(exc)
                logger.error("Failed loading activity classifier: %s", exc)
                return None, {}

    def unload_optional_models(self) -> None:
        with self._lock:
            self._seatbelt_model = None
            self._smoking_model = None
            self._activity_model = None
            self._activity_meta = {}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


_MODEL_MANAGER: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _MODEL_MANAGER
    if _MODEL_MANAGER is None:
        _MODEL_MANAGER = ModelManager()
    return _MODEL_MANAGER
