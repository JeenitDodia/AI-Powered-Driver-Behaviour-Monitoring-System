"""Train MobileNetV3-Small or EfficientNet-B0 driver activity classifier with AMP and early stopping."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_classifier_model(architecture: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if architecture == "efficientnet_b0":
        weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = torchvision.models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = torchvision.models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += float(loss.item()) * images.size(0)
            preds = outputs.argmax(dim=1)
            total += images.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
    avg_loss = total_loss / max(1, total)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))
    return avg_loss, acc, y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Train driver behaviour image classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "training" / "configs" / "classifier_rtx2050.yaml",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_dir = args.data_dir or Path(cfg["data_dir"])
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    if not (data_dir / "train").exists() or not (data_dir / "val").exists():
        raise FileNotFoundError(f"Expected train/ and val/ folders inside {data_dir}")

    epochs = int(args.epochs or cfg.get("epochs", 30))
    batch_size = int(args.batch_size or cfg.get("batch_size", 16))
    img_size = int(cfg.get("img_size", 224))
    arch = str(cfg.get("architecture", "mobilenet_v3_small"))

    req_dev = str(cfg.get("device", "auto"))
    if req_dev == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(req_dev)

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.RandomRotation(degrees=8),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.25),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    num_workers = int(cfg.get("num_workers", 2))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    model = build_classifier_model(arch, num_classes=len(train_ds.classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 5e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir = PROJECT_ROOT / cfg.get("output_dir", "models/custom")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_model_path = output_dir / cfg.get("model_filename", "activity_classifier.pth")

    best_val_loss = float("inf")
    patience = int(cfg.get("patience", 8))
    no_improve = 0
    history: Dict[str, List[float]] = {"epochs": [], "train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * images.size(0)
            seen += images.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_acc, _, _ = evaluate_split(model, val_loader, criterion, device)

        history["epochs"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(
                {
                    "architecture": arch,
                    "classes": train_ds.classes,
                    "img_size": img_size,
                    "state_dict": model.state_dict(),
                },
                out_model_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[EARLY STOP] No validation improvement for {patience} epochs.")
                break

    # Final evaluation on test split (or val if test absent)
    eval_split_dir = data_dir / "test" if (data_dir / "test").exists() else data_dir / "val"
    eval_ds = datasets.ImageFolder(eval_split_dir, transform=eval_tf)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    ckpt = torch.load(out_model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    t0 = time.perf_counter()
    _, test_acc, y_true, y_pred = evaluate_split(model, eval_loader, criterion, device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    cls_rep = classification_report(y_true, y_pred, target_names=eval_ds.classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    eval_json = {
        "model_name": out_model_path.stem,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "architecture": arch,
        "dataset_name": data_dir.name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "precision": round(float(cls_rep["weighted avg"]["precision"]), 4),
        "recall": round(float(cls_rep["weighted avg"]["recall"]), 4),
        "f1": round(float(cls_rep["weighted avg"]["f1-score"]), 4),
        "accuracy": round(float(test_acc), 4),
        "confusion_matrix": {"labels": eval_ds.classes, "matrix": cm},
        "per_class": {k: cls_rep[k] for k in eval_ds.classes if k in cls_rep},
        "training_history": history,
        "latency_ms_median": round((elapsed / max(1, len(eval_ds))) * 1000.0, 2),
        "fps": round(len(eval_ds) / elapsed, 2),
        "model_size_mb": round(out_model_path.stat().st_size / (1024**2), 2),
    }
    eval_path = PROJECT_ROOT / "models" / "evaluations" / f"{out_model_path.stem}.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(eval_json, indent=2), encoding="utf-8")
    print(f"[SAVED] Model -> {out_model_path}, Evaluation -> {eval_path}")


if __name__ == "__main__":
    main()
