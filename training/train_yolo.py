"""YOLO11n custom driver safety training script optimized for RTX 2050 (4 GB VRAM) with CPU fallback."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom YOLO11n driver safety model.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training" / "configs" / "yolo_rtx2050.yaml")
    parser.add_argument("--data", type=Path, default=None, help="Override dataset.yaml path")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--target-name", default="seatbelt_detector.pt", help="Output filename under models/custom/")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.data:
        cfg["data"] = str(args.data)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch:
        cfg["batch"] = args.batch
    if args.imgsz:
        cfg["imgsz"] = args.imgsz

    device_arg = cfg.get("device", "auto")
    if device_arg == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = str(device_arg)

    model_path = Path(cfg.get("model", "models/pretrained/yolo11n.pt"))
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    data_path = Path(cfg["data"])
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(str(model_path))
    results = model.train(
        data=str(data_path),
        epochs=int(cfg.get("epochs", 60)),
        patience=int(cfg.get("patience", 15)),
        batch=int(cfg.get("batch", 4)),
        imgsz=int(cfg.get("imgsz", 416)),
        workers=int(cfg.get("workers", 2)),
        device=device,
        amp=bool(cfg.get("amp", True)) and device != "cpu",
        cache=bool(cfg.get("cache", False)),
        cos_lr=bool(cfg.get("cos_lr", True)),
        hsv_h=float(cfg.get("hsv_h", 0.015)),
        hsv_s=float(cfg.get("hsv_s", 0.5)),
        hsv_v=float(cfg.get("hsv_v", 0.35)),
        degrees=float(cfg.get("degrees", 8.0)),
        translate=float(cfg.get("translate", 0.08)),
        scale=float(cfg.get("scale", 0.25)),
        fliplr=float(cfg.get("fliplr", 0.5)),
        project=str(PROJECT_ROOT / cfg.get("project", "runs/yolo")),
        name=str(cfg.get("name", "driver_safety_yolo11n")),
        resume=args.resume,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    custom_dir = PROJECT_ROOT / "models" / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        target_pt = custom_dir / args.target_name
        shutil.copy2(best_pt, target_pt)
        print(f"[SAVED] Best checkpoint copied to {target_pt}")

    # Persist real training metrics summary if results.csv exists
    results_csv = save_dir / "results.csv"
    eval_dir = PROJECT_ROOT / "models" / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if results_csv.exists():
        import pandas as pd

        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        payload = {
            "model_name": Path(args.target_name).stem,
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d"),
            "dataset_name": data_path.stem,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "device": f"cuda:{device}" if device != "cpu" else "cpu",
            "training_history": {
                "epochs": df["epoch"].tolist() if "epoch" in df.columns else list(range(1, len(df) + 1)),
                "train_loss": df["train/box_loss"].tolist() if "train/box_loss" in df.columns else [],
                "val_loss": df["val/box_loss"].tolist() if "val/box_loss" in df.columns else [],
            },
            "map50": float(df["metrics/mAP50(B)"].iloc[-1]) if "metrics/mAP50(B)" in df.columns else None,
            "map50_95": float(df["metrics/mAP50-95(B)"].iloc[-1]) if "metrics/mAP50-95(B)" in df.columns else None,
            "precision": float(df["metrics/precision(B)"].iloc[-1]) if "metrics/precision(B)" in df.columns else None,
            "recall": float(df["metrics/recall(B)"].iloc[-1]) if "metrics/recall(B)" in df.columns else None,
            "model_size_mb": round((custom_dir / args.target_name).stat().st_size / (1024**2), 2)
            if (custom_dir / args.target_name).exists()
            else None,
        }
        (eval_dir / f"{Path(args.target_name).stem}_training.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
