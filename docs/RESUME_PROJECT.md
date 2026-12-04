# Portfolio & Technical Interview Reference

## Project Title

**AI-Powered Driver Behaviour Monitoring System (DMS)**

## Concise Portfolio Summary

Engineered an offline, real-time Driver Behaviour Monitoring System combining MediaPipe Face/Pose Landmarkers, OpenCV 3D head-pose geometry (`solvePnP`), and CUDA-accelerated Ultralytics YOLO11n object detection with a timestamp-driven finite-state behaviour engine, explainable heuristic risk scoring, SQLite analytics, ReportLab reporting, and a React + FastAPI WebSocket dashboard.

## Resume Bullet Points (Implemented Functionality)

- Built a real-time multi-stage Computer Vision pipeline integrating **MediaPipe Face Landmarker** (478 facial/iris landmarks), **MediaPipe Pose Landmarker**, and **Ultralytics YOLO11n** with automatic CUDA GPU acceleration and CPU fallback, optimized via frame-skipping and bounded latest-frame queues.
- Implemented temporal driver safety analytics using **Eye Aspect Ratio (EAR)**, rolling-window **PERCLOS**, **Mouth Aspect Ratio (MAR)** yawn duration filtering, and OpenCV **`solvePnP`** head-pose estimation with per-driver stationary calibration and lighting/occlusion fail-safes.
- Designed a timestamp-based event lifecycle finite-state machine (`Normal → Potential → Confirmed → Active → Resolved → Cooldown`) with event deduplication, proximity-verified mobile phone / eating detection, non-blocking `pyttsx3` voice alerts, and an explainable 0–100 heuristic risk scorer with recency decay.
- Architected a full-stack **FastAPI + SQLAlchemy (SQLite WAL) + WebSocket/MJPEG + React/Recharts** platform supporting live webcam monitoring, recorded video analysis with annotated MP4 export, driver profile calibration, ReportLab PDF/CSV/JSON reports, and leak-free driver-grouped YOLO11n / MobileNetV3 training pipelines.

## Interview Questions & Grounded Answers

### 1. Why combine MediaPipe Face/Pose Landmarker with YOLO11n instead of a single end-to-end model?
MediaPipe Face Landmarker provides dense 478-point geometric landmarks (eyes, inner lips, irises, canonical facial anchors) at very high CPU/XNNPACK speed, enabling sub-second blink, EAR, MAR, and 6-DoF head-pose math. YOLO11n complements landmarks with general semantic object localization (`cell phone`, `bottle`, `cup`, `person`) on CUDA GPU. Separating them lets us run Face Landmarker every frame for responsive blink timing while scheduling YOLO every N frames (`yolo_frame_skip`).

### 2. How are EAR, MAR, and PERCLOS calculated?
- **EAR**: `(|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)` across 6 landmarks per eye. Drops sharply when eyelids close.
- **MAR**: Mean of 3 inner-lip vertical distances `(81-178, 13-14, 311-402)` divided by horizontal inner-lip width `(78-308)`. Requires sustained elevation (`>= 1.2s`) to reject normal speech.
- **PERCLOS**: Time-weighted ratio `closed_dt / valid_dt` over a rolling 60-second window. Unassessable frames (`Face Obstructed`, `Poor Lighting`, `Driver Not Detected`) are explicitly excluded so sensor loss never inflates fatigue metrics.

### 3. How do you estimate head pose and what are its limitations?
`backend/app/detection/geometry.py` maps 6 facial landmarks (nose tip, chin, eye outer corners, mouth corners) to an image-aligned 3D canonical face model using `cv2.solvePnP`, checks reprojection error to reject obstructed fits, and extracts `(pitch, yaw, roll)` relative to the driver's calibrated neutral baseline. Crucially, the UI and docs clarify this is head orientation + iris socket offset, **not** true corneal-reflection gaze tracking.

### 4. How do you reduce false positives and prevent duplicate events across consecutive frames?
1. Temporal confirmation thresholds (`confirm_seconds`) ignore brief blinks (`<= 0.4s`), brief talking (`< 1.2s`), and mirror glances (`< 2.0s`).
2. `TemporalEventTracker` enforces a strict state machine (`Normal → Potential → Confirmed → Active → Resolved → Cooldown`) with a brief grace gap (`0.35s`) so a 1-frame landmark flicker doesn't split one event into two DB rows.
3. Phone and eating/drinking detections verify spatial proximity to MediaPipe Pose wrists/face inside the driver ROI so an idle phone on a seat is labelled `Phone Detected (Unused)` rather than active usage.

### 5. Why use driver/session-grouped splits during dataset preparation?
Randomly splitting video frames leaks nearly identical adjacent frames across train and test splits, causing models to memorize background lighting and driver appearance. `training/prepare_dataset.py` groups samples by subject/driver ID (e.g., State Farm `driver_imgs_list.csv`) or filename session prefix before applying a 70/15/15 split.

### 6. How does the heuristic Risk Scoring System prevent double-counting and handle unavailable monitoring?
`RiskScorer` groups related metrics under orthogonal behavioral dimensions (`drowsiness`, `yawning`, `distraction`, `phone_usage`, `seatbelt_absent`, `smoking`, `eating_drinking`), scales active intensity by sustained duration, decays resolved dimensions exponentially (`half_life = 45s`), and applies a concurrent multiplier when multiple independent risks occur together. When `driver_status != "Driver Detected"`, risk immediately reports `None` (`unavailable` or `stale`) instead of misleadingly showing `0`.
