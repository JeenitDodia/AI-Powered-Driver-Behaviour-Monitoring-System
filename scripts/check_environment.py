"""Inspect Python environment, CUDA GPU availability, CV libraries, and model files."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def check_environment() -> dict:
    report = {
        "python_version": sys.version.split()[0],
        "packages": {},
        "cuda": {"available": False, "device_name": None, "vram_gb": None},
        "models": {},
    }

    for pkg in (
        "torch",
        "torchvision",
        "ultralytics",
        "mediapipe",
        "cv2",
        "fastapi",
        "sqlalchemy",
        "pydantic",
        "reportlab",
        "pyttsx3",
        "onnxruntime",
        "sklearn",
        "pandas",
        "psutil",
        "pytest",
    ):
        try:
            mod = importlib.import_module(pkg)
            report["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            report["packages"][pkg] = f"MISSING ({exc})"

    try:
        import torch

        report["cuda"]["available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["cuda"]["device_name"] = props.name
            report["cuda"]["vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:
        report["cuda"]["error"] = str(exc)

    expected_models = {
        "yolo11n.pt": PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt",
        "face_landmarker.task": PROJECT_ROOT / "models" / "pretrained" / "face_landmarker.task",
        "pose_landmarker_lite.task": PROJECT_ROOT / "models" / "pretrained" / "pose_landmarker_lite.task",
        "seatbelt_detector.pt": PROJECT_ROOT / "models" / "custom" / "seatbelt_detector.pt",
        "smoking_detector.pt": PROJECT_ROOT / "models" / "custom" / "smoking_detector.pt",
        "activity_classifier.pth": PROJECT_ROOT / "models" / "custom" / "activity_classifier.pth",
    }
    for name, path in expected_models.items():
        report["models"][name] = {
            "exists": path.exists(),
            "size_mb": round(path.stat().st_size / (1024**2), 2) if path.exists() else 0.0,
        }

    return report


if __name__ == "__main__":
    print(json.dumps(check_environment(), indent=2))
