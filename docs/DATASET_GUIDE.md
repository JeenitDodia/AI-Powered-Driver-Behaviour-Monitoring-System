# Dataset Acquisition & Preparation Guide

This project does **not** bundle or redistribute third-party datasets. Follow licensing rules on each source before downloading.

## 1. Recommended Research Datasets

| Behaviour / Task | Dataset | Structure & Notes |
| --- | --- | --- |
| Distracted Posture & Activity | **State Farm Distracted Driver Detection** (Kaggle) | 10 classes (`c0`–`c9`) + `driver_imgs_list.csv` driver IDs for leak-free splits |
| Yawning / Mouth Dynamics | **YawDD (Yawning Detection Dataset)** | Dashboard & mirror camera videos across normal talking/singing/yawning |
| Drowsiness / Eye Closure | **NTHU Drowsy Driver Detection (DDD)** | Subject videos with frame-level drowsiness/eye/yawn labels |
| Multi-Modal Cabin Actions | **DMD (Driver Monitoring Dataset)** | Multi-angle RGB/IR recordings with action annotations |
| Seat Belt & Smoking | Custom / Roboflow annotated YOLO datasets | Export in YOLO format (`class_id xc yc w h`) |

## 2. Leak-Free Dataset Splitting Policy

Splitting randomly at the **frame** level puts adjacent frames from the same video into both train and test sets, producing artificially inflated accuracy that fails on unseen drivers.

Use `training/prepare_dataset.py` to split strictly by **driver ID or video session prefix** (70% train / 15% val / 15% test):

```bat
.\venv\Scripts\python.exe training\prepare_dataset.py state-farm ^
  --source-dir datasets\raw\state_farm ^
  --output-dir datasets\processed\activity_cls
```

For video datasets (e.g., YawDD / custom recordings):

```bat
.\venv\Scripts\python.exe training\prepare_dataset.py extract-videos ^
  --video-dir datasets\raw\yawdd ^
  --output-dir datasets\processed\yawdd_frames ^
  --every-n 10 --max-per-video 300
```

For YOLO bounding-box datasets with subject/session filename prefixes (e.g. `driver01_0001.jpg`):

```bat
.\venv\Scripts\python.exe training\prepare_dataset.py yolo-split ^
  --images-dir datasets\raw\seatbelt\images ^
  --labels-dir datasets\raw\seatbelt\labels ^
  --output-dir datasets\processed\seatbelt_yolo ^
  --classes seatbelt no_seatbelt
```

## 3. Dataset Validation

Detect corrupted images, MD5 duplicates, missing labels, and out-of-range YOLO coordinates before training:

```bat
.\venv\Scripts\python.exe training\validate_dataset.py --mode yolo --target datasets\processed\seatbelt_yolo\dataset.yaml
.\venv\Scripts\python.exe training\validate_dataset.py --mode classification --target datasets\processed\activity_cls
```
