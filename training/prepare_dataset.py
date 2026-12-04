"""Dataset preparation utilities: video frame extraction and leak-free 70/15/15 driver-grouped splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_video_frames(
    video_dir: Path,
    output_dir: Path,
    every_n_frames: int = 10,
    max_frames_per_video: int = 300,
) -> Dict[str, int]:
    """Extract evenly spaced JPEG frames from video files preserving session/video folder names."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, int] = {}
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}

    for video_path in sorted(video_dir.rglob("*")):
        if video_path.suffix.lower() not in video_exts:
            continue
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue
        rel_label = video_path.parent.name
        target_cls_dir = output_dir / rel_label
        target_cls_dir.mkdir(parents=True, exist_ok=True)

        idx = 0
        saved = 0
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", video_path.stem)
        while saved < max_frames_per_video:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % max(1, every_n_frames) == 0:
                out_file = target_cls_dir / f"{stem}_f{idx:06d}.jpg"
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                saved += 1
            idx += 1
        cap.release()
        stats[str(video_path.name)] = saved
    return stats


def split_groups(
    groups: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """Assign each group (driver/session ID) deterministically to train, val, or test."""
    unique_groups = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(unique_groups)

    n = len(unique_groups)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1 if n >= 3 else 0, int(round(n * val_ratio)))
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    mapping: Dict[str, str] = {}
    for idx, grp in enumerate(unique_groups):
        if idx < n_train:
            mapping[grp] = "train"
        elif idx < n_train + n_val:
            mapping[grp] = "val"
        else:
            mapping[grp] = "test"
    return mapping


def prepare_state_farm_classification(
    source_dir: Path,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Prepare State Farm Distracted Driver Detection dataset using driver_imgs_list.csv
    so the same driver never appears in both train and val/test splits.
    """
    csv_path = source_dir / "driver_imgs_list.csv"
    train_img_root = source_dir / "imgs" / "train"
    if not csv_path.exists() or not train_img_root.exists():
        raise FileNotFoundError(
            "Expected State Farm structure: driver_imgs_list.csv and imgs/train/<c0..c9>/"
        )

    rows: List[Tuple[str, str, str]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append((row["subject"], row["classname"], row["img"]))

    group_map = split_groups([r[0] for r in rows], seed=seed)
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for subject, classname, img_name in rows:
        src = train_img_root / classname / img_name
        if not src.exists():
            continue
        split = group_map[subject]
        dst = output_dir / split / classname / f"{subject}_{img_name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        counts[split][classname] += 1

    summary = {"mode": "state_farm", "driver_splits": group_map, "counts": {k: dict(v) for k, v in counts.items()}}
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def prepare_yolo_grouped_split(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    class_names: List[str],
    group_regex: str = r"^([^_]+)",
    seed: int = 42,
) -> Dict[str, object]:
    """
    Split YOLO images+labels into 70/15/15 train/val/test by recording/subject prefix regex
    (prevents adjacent-frame leakage) and write dataset.yaml.
    """
    pattern = re.compile(group_regex)
    items: List[Tuple[Path, Path, str]] = []
    for img_path in sorted(images_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        match = pattern.search(img_path.stem)
        group_id = match.group(1) if match else img_path.stem
        items.append((img_path, lbl_path, group_id))

    if not items:
        raise RuntimeError(f"No matched image/label pairs found in {images_dir} and {labels_dir}")

    group_map = split_groups([item[2] for item in items], seed=seed)
    split_counts: Dict[str, int] = defaultdict(int)

    for img_path, lbl_path, group_id in items:
        split = group_map[group_id]
        dst_img = output_dir / "images" / split / img_path.name
        dst_lbl = output_dir / "labels" / split / lbl_path.name
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_img)
        shutil.copy2(lbl_path, dst_lbl)
        split_counts[split] += 1

    yaml_payload = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    summary = {
        "mode": "yolo_grouped",
        "dataset_yaml": str(yaml_path),
        "split_counts": dict(split_counts),
        "total_groups": len(group_map),
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def augment_image_realistic(image_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic cabin lighting, blur, noise, and JPEG compression augmentations."""
    out = image_bgr.copy()
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-25.0, 25.0)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if rng.random() < 0.35:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    if rng.random() < 0.35:
        noise = np.random.default_rng(rng.randint(0, 100000)).normal(0, 6.0, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.4:
        q = rng.randint(55, 85)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if decoded is not None:
                out = decoded
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare driving behaviour datasets without data leakage.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_vid = sub.add_parser("extract-videos", help="Extract frames from video folders")
    p_vid.add_argument("--video-dir", type=Path, required=True)
    p_vid.add_argument("--output-dir", type=Path, required=True)
    p_vid.add_argument("--every-n", type=int, default=10)
    p_vid.add_argument("--max-per-video", type=int, default=300)

    p_sf = sub.add_parser("state-farm", help="Split State Farm dataset by driver subject ID")
    p_sf.add_argument("--source-dir", type=Path, required=True)
    p_sf.add_argument("--output-dir", type=Path, required=True)
    p_sf.add_argument("--seed", type=int, default=42)

    p_yolo = sub.add_parser("yolo-split", help="Split YOLO images/labels 70/15/15 by filename group prefix")
    p_yolo.add_argument("--images-dir", type=Path, required=True)
    p_yolo.add_argument("--labels-dir", type=Path, required=True)
    p_yolo.add_argument("--output-dir", type=Path, required=True)
    p_yolo.add_argument("--classes", nargs="+", required=True)
    p_yolo.add_argument("--group-regex", default=r"^([^_]+)")
    p_yolo.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "extract-videos":
        res = extract_video_frames(args.video_dir, args.output_dir, args.every_n, args.max_per_video)
    elif args.command == "state-farm":
        res = prepare_state_farm_classification(args.source_dir, args.output_dir, args.seed)
    else:
        res = prepare_yolo_grouped_split(
            args.images_dir, args.labels_dir, args.output_dir, args.classes, args.group_regex, args.seed
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
