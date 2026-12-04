"""Evaluate trained YOLO or PyTorch classifier models and persist genuine JSON metrics."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ultralytics import YOLO

from training.train_classifier import build_classifier_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate_yolo(model_path: Path, data_yaml: Path, imgsz: int = 416) -> Dict[str, Any]:
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(model_path))
    val_res = model.val(data=str(data_yaml), split="test", imgsz=imgsz, device=device, verbose=False)

    # Measure single-frame latency on 30 dummy frames of imgsz
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    latencies = []
    for _ in range(30):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    precision = float(val_res.box.mp)
    recall = float(val_res.box.mr)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    cm_matrix = val_res.confusion_matrix.matrix.tolist() if getattr(val_res, "confusion_matrix", None) else []
    names = list(model.names.values()) if isinstance(model.names, dict) else []

    return {
        "model_name": model_path.stem,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "dataset_name": data_yaml.stem,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "device": f"cuda:{device}" if device != "cpu" else "cpu",
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(float(val_res.box.map50), 4),
        "map50_95": round(float(val_res.box.map), 4),
        "confusion_matrix": {"labels": names, "matrix": cm_matrix},
        "latency_ms_median": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / max(1e-3, statistics.mean(latencies)), 2),
        "model_size_mb": round(model_path.stat().st_size / (1024**2), 2),
    }


def evaluate_classifier(ckpt_path: Path, data_dir: Path) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    classes: List[str] = ckpt["classes"]
    img_size = int(ckpt.get("img_size", 224))
    arch = str(ckpt.get("architecture", "mobilenet_v3_small"))

    model = build_classifier_model(arch, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    split_dir = data_dir / "test" if (data_dir / "test").exists() else data_dir / "val"
    ds = datasets.ImageFolder(split_dir, transform=tf)
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    y_true: List[int] = []
    y_pred: List[int] = []
    latencies: List[float] = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            t0 = time.perf_counter()
            out = model(imgs)
            latencies.append(((time.perf_counter() - t0) * 1000.0) / max(1, imgs.size(0)))
            y_true.extend(labels.tolist())
            y_pred.extend(out.argmax(dim=1).cpu().tolist())

    rep = classification_report(y_true, y_pred, target_names=ds.classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "model_name": ckpt_path.stem,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "architecture": arch,
        "dataset_name": data_dir.name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "precision": round(float(rep["weighted avg"]["precision"]), 4),
        "recall": round(float(rep["weighted avg"]["recall"]), 4),
        "f1": round(float(rep["weighted avg"]["f1-score"]), 4),
        "accuracy": round(float(rep["accuracy"]), 4),
        "confusion_matrix": {"labels": ds.classes, "matrix": cm},
        "per_class": {k: rep[k] for k in ds.classes if k in rep},
        "latency_ms_median": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / max(1e-3, statistics.mean(latencies)), 2),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024**2), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO or PyTorch classifier on test split.")
    parser.add_argument("--type", choices=["yolo", "classifier"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()

    if args.type == "yolo":
        res = evaluate_yolo(args.weights, args.data, imgsz=args.imgsz)
    else:
        res = evaluate_classifier(args.weights, args.data)

    out_dir = PROJECT_ROOT / "models" / "evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.weights.stem}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
