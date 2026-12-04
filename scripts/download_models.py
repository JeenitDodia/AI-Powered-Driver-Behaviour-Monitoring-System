"""Download legally redistributable official pretrained CV model weights."""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRETRAINED_DIR = PROJECT_ROOT / "models" / "pretrained"

MEDIAPIPE_MODELS: Dict[str, Tuple[str, int]] = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        1_000_000,
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        1_000_000,
    ),
}

YOLO_MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def _download_file(url: str, target_path: Path, min_bytes: int = 100_000) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size >= min_bytes:
        print(f"[OK] Already exists: {target_path.name} ({target_path.stat().st_size:,} bytes)")
        return

    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    print(f"[DOWNLOAD] {url} -> {target_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "DMS-Model-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out)

    size = tmp_path.stat().st_size
    if size < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {target_path.name} is unexpectedly small ({size} bytes)")
    tmp_path.replace(target_path)
    print(f"[SAVED] {target_path.name} ({size:,} bytes)")


def download_all() -> bool:
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    ok = True

    for filename, (url, min_bytes) in MEDIAPIPE_MODELS.items():
        try:
            _download_file(url, PRETRAINED_DIR / filename, min_bytes=min_bytes)
        except Exception as exc:
            print(f"[ERROR] Failed downloading {filename}: {exc}")
            ok = False

    yolo_target = PRETRAINED_DIR / "yolo11n.pt"
    try:
        if not (yolo_target.exists() and yolo_target.stat().st_size >= 1_000_000):
            _download_file(YOLO_MODEL_URL, yolo_target, min_bytes=1_000_000)
        else:
            print(f"[OK] Already exists: {yolo_target.name} ({yolo_target.stat().st_size:,} bytes)")
    except Exception as exc:
        print(f"[WARN] Direct YOLO URL download failed ({exc}), trying Ultralytics loader...")
        try:
            from ultralytics import YOLO

            model = YOLO(str(yolo_target))
            del model
        except Exception as inner_exc:
            print(f"[ERROR] Failed acquiring yolo11n.pt: {inner_exc}")
            ok = False

    return ok


if __name__ == "__main__":
    success = download_all()
    sys.exit(0 if success else 1)
