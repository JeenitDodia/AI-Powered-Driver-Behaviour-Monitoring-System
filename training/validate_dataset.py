"""Validate image/YOLO datasets for corruption, duplicates, label syntax, and class balance."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_yolo_dataset(dataset_yaml: Path) -> Dict[str, object]:
    with dataset_yaml.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    base = Path(cfg.get("path", dataset_yaml.parent))
    if not base.is_absolute():
        base = (dataset_yaml.parent / base).resolve()

    names = cfg.get("names", {})
    if isinstance(names, list):
        names_map = {idx: name for idx, name in enumerate(names)}
    else:
        names_map = {int(k): v for k, v in names.items()}

    report: Dict[str, object] = {
        "dataset_yaml": str(dataset_yaml),
        "base_path": str(base),
        "classes": names_map,
        "splits": {},
        "corrupted_images": [],
        "duplicate_hashes": 0,
        "invalid_labels": [],
        "missing_labels": [],
    }

    seen_hashes: Dict[str, str] = {}
    duplicate_count = 0

    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = base / rel
        if not img_dir.exists():
            report["splits"][split] = {"exists": False, "images": 0}
            continue

        class_counts: Counter[str] = Counter()
        valid_images = 0
        total_boxes = 0

        for img_path in sorted(img_dir.rglob("*")):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                report["corrupted_images"].append(str(img_path))
                continue

            digest = file_md5(img_path)
            if digest in seen_hashes:
                duplicate_count += 1
            else:
                seen_hashes[digest] = str(img_path)

            valid_images += 1
            lbl_path = Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
            if not lbl_path.exists():
                report["missing_labels"].append(str(lbl_path))
                continue

            for line_no, raw in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = raw.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    report["invalid_labels"].append(f"{lbl_path}:{line_no} expected 5 columns")
                    continue
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = [float(x) for x in parts[1:]]
                except ValueError:
                    report["invalid_labels"].append(f"{lbl_path}:{line_no} non-numeric coordinate")
                    continue
                if cls_id not in names_map:
                    report["invalid_labels"].append(f"{lbl_path}:{line_no} unknown class_id {cls_id}")
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    report["invalid_labels"].append(f"{lbl_path}:{line_no} out-of-bounds bbox")
                    continue
                class_counts[names_map[cls_id]] += 1
                total_boxes += 1

        report["splits"][split] = {
            "exists": True,
            "valid_images": valid_images,
            "total_boxes": total_boxes,
            "class_distribution": dict(class_counts),
        }

    report["duplicate_hashes"] = duplicate_count
    return report


def validate_classification_dataset(root_dir: Path) -> Dict[str, object]:
    report: Dict[str, object] = {
        "root_dir": str(root_dir),
        "splits": {},
        "corrupted_images": [],
        "duplicate_hashes": 0,
    }
    seen_hashes: Dict[str, str] = {}
    dup = 0
    for split in ("train", "val", "test"):
        split_dir = root_dir / split
        if not split_dir.exists():
            continue
        counts: Dict[str, int] = {}
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            valid = 0
            for img_path in cls_dir.rglob("*"):
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path))
                if img is None or img.size == 0:
                    report["corrupted_images"].append(str(img_path))
                    continue
                digest = file_md5(img_path)
                if digest in seen_hashes:
                    dup += 1
                else:
                    seen_hashes[digest] = str(img_path)
                valid += 1
            counts[cls_dir.name] = valid
        report["splits"][split] = counts
    report["duplicate_hashes"] = dup
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO or classification driving datasets.")
    parser.add_argument("--mode", choices=["yolo", "classification"], required=True)
    parser.add_argument("--target", type=Path, required=True, help="Path to dataset YAML or root directory")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "yolo":
        result = validate_yolo_dataset(args.target)
    else:
        result = validate_classification_dataset(args.target)

    print(json.dumps(result, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
