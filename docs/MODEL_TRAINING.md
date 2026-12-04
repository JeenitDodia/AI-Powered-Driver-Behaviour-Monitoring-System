# Custom Model Training, Evaluation & Export Guide

## 1. Local Training Profile (RTX 2050 4 GB VRAM / 8 GB RAM)

Training configs under `training/configs/` use conservative memory limits (`imgsz: 416`, `batch: 4`, `workers: 2`, `amp: true`) suited for a laptop RTX 2050 with 4 GB VRAM and automatic CPU fallback.

### Train Custom YOLO11n Safety Detector (Seat Belt / Smoking)

```bat
.\venv\Scripts\python.exe training\train_yolo.py ^
  --data datasets\processed\seatbelt_yolo\dataset.yaml ^
  --target-name seatbelt_detector.pt ^
  --epochs 60 --batch 4 --imgsz 416
```

- Best weights are automatically copied to `models/custom/seatbelt_detector.pt`.
- For smoking detection, pass `--target-name smoking_detector.pt`.

### Train Activity Classifier (MobileNetV3-Small / EfficientNet-B0)

```bat
.\venv\Scripts\python.exe training\train_classifier.py ^
  --data-dir datasets\processed\activity_cls ^
  --epochs 30 --batch-size 16
```

- Best checkpoint is saved to `models/custom/activity_classifier.pth` alongside genuine test metrics in `models/evaluations/activity_classifier.json`.

## 2. Google Colab Cloud Training

For larger batch sizes (`batch=16`, `imgsz=640`), open `training/notebooks/colab_training.ipynb` in Google Colab, point `DATASET_YAML` to Google Drive, and copy the resulting `.pt` and `.json` files into `models/custom/` and `models/evaluations/`.

## 3. Evaluation, Temporal Metrics & ONNX Export

```bat
:: Object detector evaluation (mAP@50, mAP@50-95, precision, recall, confusion matrix, latency)
.\venv\Scripts\python.exe training\evaluate_model.py --type yolo --weights models\custom\seatbelt_detector.pt --data datasets\processed\seatbelt_yolo\dataset.yaml

:: Classifier evaluation
.\venv\Scripts\python.exe training\evaluate_model.py --type classifier --weights models\custom\activity_classifier.pth --data datasets\processed\activity_cls

:: Temporal event-level metrics (precision, recall, false alerts/hour, detection delay)
.\venv\Scripts\python.exe training\evaluate_events.py --input-json path\to\timeline.json

:: Export to ONNX & verify numerical parity
.\venv\Scripts\python.exe training\export_onnx.py --type yolo --weights models\custom\seatbelt_detector.pt --imgsz 416
```
