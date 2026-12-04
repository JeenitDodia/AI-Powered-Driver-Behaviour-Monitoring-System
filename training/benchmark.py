"""Local hardware inference benchmarking across Lightweight, Balanced, and High-Accuracy presets."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _create_benchmark_frame(width: int, height: int, step: int) -> np.ndarray:
    """Create a deterministic BGR test frame (or reuse synthetic cabin geometry) for hardware timing."""
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    cx, cy = width // 2 + int(8 * np.sin(step * 0.2)), height // 2
    cv2.ellipse(frame, (cx, cy), (width // 7, height // 4), 0, 0, 360, (190, 165, 145), -1)
    cv2.circle(frame, (cx - width // 18, cy - height // 18), 10, (40, 40, 40), -1)
    cv2.circle(frame, (cx + width // 18, cy - height // 18), 10, (40, 40, 40), -1)
    cv2.rectangle(frame, (cx - 25, cy + 25), (cx + 25, cy + 40), (70, 50, 50), -1)
    return frame


def run_benchmark(num_frames: int = 40, save_json: bool = True) -> Dict[str, Any]:
    from ultralytics import YOLO
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    pretrained_dir = PROJECT_ROOT / "models" / "pretrained"
    yolo_path = pretrained_dir / "yolo11n.pt"
    face_path = pretrained_dir / "face_landmarker.task"

    if not yolo_path.exists() or not face_path.exists():
        raise FileNotFoundError(
            "Pretrained models missing. Run scripts/download_models.py before benchmarking."
        )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    yolo_device = "0" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(str(yolo_path))

    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
    )
    face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

    presets = [
        {"name": "lightweight", "width": 480, "height": 360, "yolo_imgsz": 320, "yolo_skip": 4},
        {"name": "balanced", "width": 640, "height": 480, "yolo_imgsz": 416, "yolo_skip": 2},
        {"name": "high_accuracy", "width": 960, "height": 720, "yolo_imgsz": 640, "yolo_skip": 1},
    ]

    process = psutil.Process()
    results: List[Dict[str, Any]] = []

    try:
        for preset in presets:
            w, h = preset["width"], preset["height"]
            imgsz = preset["yolo_imgsz"]
            yolo_skip = preset["yolo_skip"]

            # Warmup
            warm_frame = _create_benchmark_frame(w, h, 0)
            rgb_warm = cv2.cvtColor(warm_frame, cv2.COLOR_BGR2RGB)
            face_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_warm))
            yolo.predict(warm_frame, imgsz=imgsz, device=yolo_device, verbose=False)

            latencies_ms: List[float] = []
            cpu_samples: List[float] = []
            ram_samples: List[float] = []
            process.cpu_percent(interval=None)

            for i in range(num_frames):
                frame = _create_benchmark_frame(w, h, i)
                t0 = time.perf_counter()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if i % yolo_skip == 0:
                    yolo.predict(frame, imgsz=imgsz, device=yolo_device, verbose=False)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                ram_samples.append(process.memory_info().rss / (1024**2))
                if i % 5 == 0:
                    cpu_samples.append(psutil.cpu_percent(interval=None))

            fps_values = [1000.0 / max(1e-3, l) for l in latencies_ms]
            gpu_vram_mb = (
                round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
                if torch.cuda.is_available()
                else None
            )
            results.append(
                {
                    "preset": preset["name"],
                    "resolution": f"{w}x{h}",
                    "yolo_imgsz": imgsz,
                    "yolo_frame_skip": yolo_skip,
                    "frames_measured": num_frames,
                    "avg_fps": round(statistics.mean(fps_values), 2),
                    "min_fps": round(min(fps_values), 2),
                    "max_fps": round(max(fps_values), 2),
                    "median_latency_ms": round(statistics.median(latencies_ms), 2),
                    "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
                    "avg_cpu_percent": round(statistics.mean(cpu_samples), 1) if cpu_samples else None,
                    "peak_ram_mb": round(max(ram_samples), 1),
                    "peak_gpu_vram_mb": gpu_vram_mb,
                }
            )
    finally:
        face_landmarker.close()

    report = {
        "benchmarked_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": psutil.cpu_count(logical=True),
        "system_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "presets": results,
    }

    if save_json:
        out_path = PROJECT_ROOT / "models" / "evaluations" / "benchmark_latest.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark DMS CV pipeline on local hardware.")
    parser.add_argument("--frames", type=int, default=40)
    args = parser.parse_args()
    output = run_benchmark(num_frames=args.frames, save_json=True)
    print(json.dumps(output, indent=2))
