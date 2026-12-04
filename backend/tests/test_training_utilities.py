"""Tests for dataset splitting (zero leakage), validation, and temporal event evaluation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from training.evaluate_events import IntervalEvent, compute_temporal_event_metrics
from training.prepare_dataset import split_groups
from training.validate_dataset import validate_yolo_dataset


def test_split_groups_disjoint_no_leakage():
    groups = [f"driver_{i}" for i in range(20)]
    mapping = split_groups(groups, train_ratio=0.7, val_ratio=0.15, seed=42)
    train_g = {g for g, s in mapping.items() if s == "train"}
    val_g = {g for g, s in mapping.items() if s == "val"}
    test_g = {g for g, s in mapping.items() if s == "test"}
    assert train_g.isdisjoint(val_g)
    assert train_g.isdisjoint(test_g)
    assert val_g.isdisjoint(test_g)
    assert len(train_g) + len(val_g) + len(test_g) == 20


def test_validate_yolo_dataset_catches_bad_labels_and_corrupted_images(tmp_path: Path):
    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    cv2.imwrite(str(img_dir / "ok.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
    (lbl_dir / "ok.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    (img_dir / "bad.jpg").write_bytes(b"not an image")
    (lbl_dir / "bad_lbl.txt").write_text("99 1.5 0.5 0.2 0.2\n", encoding="utf-8")
    cv2.imwrite(str(img_dir / "bad_lbl.jpg"), np.full((64, 64, 3), 120, dtype=np.uint8))

    yaml_path = tmp_path / "dataset.yaml"
    yaml_path.write_text(
        yaml.safe_dump({"path": str(tmp_path), "train": "images/train", "names": {0: "seatbelt"}}),
        encoding="utf-8",
    )
    res = validate_yolo_dataset(yaml_path)
    assert len(res["corrupted_images"]) == 1
    assert len(res["invalid_labels"]) == 1
    assert res["splits"]["train"]["total_boxes"] == 1


def test_temporal_event_evaluation_metrics():
    gt = [
        IntervalEvent("prolonged_eye_closure", 10.0, 14.0),
        IntervalEvent("distraction", 30.0, 35.0),
    ]
    preds = [
        IntervalEvent("prolonged_eye_closure", 10.8, 14.1),
        IntervalEvent("phone_usage", 50.0, 52.0),  # false positive
    ]
    metrics = compute_temporal_event_metrics(
        ground_truth=gt,
        predictions=preds,
        monitored_seconds=100.0,
        valid_monitoring_seconds=90.0,
    )
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["event_precision"] == 0.5
    assert metrics["event_recall"] == 0.5
    assert metrics["monitoring_availability_pct"] == 90.0
