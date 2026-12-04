# Datasets Directory

This workspace does **not** redistribute restricted or copyrighted third-party driving datasets. Instead, `training/prepare_dataset.py` and `training/validate_dataset.py` convert locally acquired datasets into YOLO / PyTorch image-classification formats with **subject/session-aware train/val/test splitting (70/15/15)** to prevent frame-level data leakage.

## Supported Research Datasets (Manual Download Required)

Verify licensing terms before downloading and training:

1. **State Farm Distracted Driver Detection** (Kaggle) — 10 driver posture/distraction classes (safe driving, texting, phone call, radio, drinking, reaching behind, hair/makeup, talking to passenger). Contains driver-to-image mapping (`driver_imgs_list.csv`) used for leak-free driver splitting.
2. **YawDD (Yawning Detection Dataset)** — Videos of drivers talking, singing, and yawning across day/night/glasses conditions.
3. **NTHU Drowsy Driver Detection (DDD)** — Infrared/RGB videos with frame-level drowsiness/eye/head/yawn annotations across subjects.
4. **DMD (Driver Monitoring Dataset)** — Multi-camera RGB/IR/Depth driving behaviour annotations.
5. **Custom Annotated Seat Belt & Smoking Datasets** — Export in YOLOv8/YOLO11 `.txt` normalized format (`class_id x_center y_center width height`) or Roboflow YOLO export structure.

## Preparing Data

See [MODEL_TRAINING.md](../docs/MODEL_TRAINING.md) and [DATASET_GUIDE.md](../docs/DATASET_GUIDE.md) for detailed preparation commands.
