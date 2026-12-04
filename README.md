# AI-Powered Driver Behaviour Monitoring System (DMS)

An offline-first, research-grade **Computer Vision and Deep Learning** platform for real-time driver drowsiness, yawning, head-pose distraction, mobile phone usage, eating/drinking proximity, and cabin safety analytics — built with **MediaPipe Landmarkers**, **Ultralytics YOLO11n**, **OpenCV**, **FastAPI**, **SQLite (WAL)**, and a frosted-glass **React + Framer Motion** dashboard.

> **Research & Safety Disclaimer:** This software is an educational AI/ML portfolio and research application. It is **not** a certified automotive safety product, performs **no** vehicle actuation (braking/steering), and its heuristic risk scores (0–100) are not validated accident probabilities or medical diagnoses. Test strictly using recorded videos or stationary environments.

---

## Problem Statement & Objectives

Driver fatigue, microsleep, visual distraction, and handheld phone interaction contribute significantly to road incidents, yet simple single-frame classifiers frequently suffer from false alerts caused by normal blinking, speaking, mirror checks, or unused phones sitting on a seat.

This project addresses those challenges by combining geometric facial/pose landmarks, deep-learning object detection, and **timestamp-driven temporal state machines**:
1. Monitor driver presence, lighting, obstruction, and camera alignment before making any drowsiness assessment.
2. Fuse Eye Aspect Ratio (**EAR**), Mouth Aspect Ratio (**MAR**), rolling **PERCLOS**, and 6-DoF **head pose** with individual stationary driver calibration.
3. Combine **YOLO11n** object boxes with **MediaPipe Pose** wrist/face bounding-box proximity to distinguish active phone/food use from idle cabin objects.
4. Escalate sustained critical risks (eyes closed `>= 6.0s` or continuous phone use `>= 6.0s`) with high-priority audible sirens and offline voice warnings.
5. Maintain full privacy via local offline inference, SQLite persistence, and ReportLab PDF/CSV/JSON reporting.

---

## Core Capabilities

- **Driver Presence & Quality Gate**: Evaluates driver ROI coverage, brightness/contrast (`Poor Lighting`), face clipping/misalignment (`Camera Misaligned`), occlusion (`Face Obstructed`), and frozen/disconnected camera feeds. Unavailable or obstructed faces never trigger false sleeping alerts (`Unable to Assess`).
- **Drowsiness & Microsleep Analysis**: Real-time 6-point **EAR** per eye, normal blink vs. prolonged eye closure differentiation, rolling time-weighted **PERCLOS**, and head-nodding oscillation detection.
- **Yawning Detection**: Inner-lip **MAR** (`>= 0.46`) with sustained duration filtering (`>= 1.0s`) emitting Level 1 single-yawn notices and Level 2 repeated-yawning fatigue warnings.
- **Head Pose & Distraction**: 6-DoF head orientation (`cv2.solvePnP` pitch, yaw, roll) + approximate iris offset relative to per-driver stationary calibration (explicitly distinguished from calibrated road-gaze tracking).
- **Object & Proximity Analysis**: CUDA-accelerated **YOLO11n** (`cell phone`, `bottle`, `cup`, `wine glass`, utensils, food classes) fused with **MediaPipe Pose Landmarker** hand/wrist coordinates and exact bounding-box proximity checks.
- **6-Second Critical Alarm Escalation**: Continuous eye closure `>= 6.0s` or continuous mobile phone use `>= 6.0s` bypasses initial warning cooldowns to trigger a multi-pulse critical siren (`critical_alarm.wav`) and immediate offline `pyttsx3` voice instructions to stop safely / put down the phone.
- **Optional Custom Safety Models**: Plug-in support for custom-trained `seatbelt_detector.pt`, `smoking_detector.pt`, and `activity_classifier.pth` (automatically disabled with `"Custom Model Required"` when weights are absent).
- **Temporal Behaviour Engine & Heuristic Risk (0–100)**: Deduplicated event lifecycle (`Normal → Potential → Confirmed → Active → Resolved → Cooldown`), exponential recency decay, anti-double-counting, and `unavailable`/`stale` risk reporting.
- **10-Page Frosted-Glass Dashboard**: Overview, Live Monitoring (MJPEG + WebSocket), Recorded Video Analysis (with annotated MP4 export), Event History, Driver Analytics, Driver Profiles & Calibration, Reports, Model Performance & Benchmarks, Settings, and About System.

---

## Technology Stack

- **CV & ML**: Python 3.12, PyTorch (CUDA 12.6 + CPU fallback), Ultralytics YOLO11n, MediaPipe (`FaceLandmarker` 478pts & `PoseLandmarker`), OpenCV (`CAP_MSMF` / `solvePnP`), NumPy, Pandas, Scikit-learn, ONNX Runtime
- **Backend**: FastAPI, Uvicorn, WebSockets, SQLAlchemy, Pydantic, SQLite (WAL mode), ReportLab, `pyttsx3`
- **Frontend**: React 18, Vite 5, CSS3 (glassmorphism theme), Lucide React, Framer Motion, Recharts

---

## Computer Vision & Temporal Methodology

| Metric / Component | Formulation & Logic | Purpose |
| --- | --- | --- |
| **EAR** | `(\|p2-p6\| + \|p3-p5\|) / (2 * \|p1-p4\|)` across 6 landmarks/eye | Distinguishes fast blinks (`<= 0.4s`) from prolonged closure |
| **PERCLOS** | Time-weighted `closed_dt / valid_dt` over rolling 60s window | Quantifies sustained eye closure without counting unassessable frames |
| **MAR** | Mean of 3 inner-lip vertical pairs divided by corner width | Filters brief speech; confirms yawns held `>= 1.0s` |
| **Head Pose** | `cv2.solvePnP` over 6 canonical 3D landmarks + reprojection gate | Tracks pitch/yaw/roll relative to calibrated neutral pose |
| **Proximity Fusion** | Normalized bbox-to-point/face edge distance + Pose wrists | Separates `Phone Detected (Unused)` from `Probable Phone Usage` |
| **Risk Score (0–100)** | Dimension-capped weights + duration scale + `exp` decay + concurrency | Explainable research heuristic (`Low` to `Critical` / `Unavailable`) |

---

## System Architecture

```mermaid
flowchart LR
    A[Webcam / DroidCam / Video] --> B[CameraManager / VideoService]
    B --> C[FrameProcessor]
    C --> D[FaceLandmarker + PoseLandmarker + YOLO11n]
    D --> E[BehaviourEngine + Temporal FSM + RiskScorer]
    E --> F[AlertService WAV + pyttsx3]
    E --> G[(SQLite WAL DB)]
    C -->|MJPEG| H[FastAPI]
    E -->|WebSocket| H
    H <--> I[React Glassmorphism Dashboard]
```

---

## Hardware Requirements & Measured Benchmarks

Optimized for **Windows 10/11**, **8 GB RAM**, and **NVIDIA GeForce RTX 2050 (4 GB VRAM)** with automatic CPU fallback and aspect-ratio-preserving camera scaling (supporting laptop webcams, USB webcams, and phone virtual webcams like DroidCam).

Measured locally via `.\venv\Scripts\python.exe training\benchmark.py --frames 30` on `NVIDIA GeForce RTX 2050` (synthetic in-memory BGR frames without webcam capture or PoseLandmarker overhead — full details in [VALIDATION_REPORT.md](VALIDATION_REPORT.md)):

| Preset | Resolution | YOLO `imgsz` / Skip | Avg FPS | Median Latency | Peak GPU VRAM |
| --- | --- | --- | --- | --- | --- |
| **Lightweight** | `480×360` | `320` / skip `4` | `78.42 FPS` | `10.64 ms` | `46.71 MB` |
| **Balanced** | `640×480` | `416` / skip `2` *(runtime default updated to `640` / skip `1`)* | `65.88 FPS` | `16.97 ms` | `49.65 MB` |
| **High Accuracy** | `960×720` | `640` / skip `1` | `40.93 FPS` | `24.23 ms` | `59.77 MB` |

---

## Quick Start (Windows 10/11)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/JeenitDodia/AI-Powered-Driver-Behaviour-Monitoring-System.git
   cd AI-Powered-Driver-Behaviour-Monitoring-System
   ```
2. **Run initial setup** (creates `venv`, installs PyTorch + CV/backend/frontend dependencies, initializes SQLite, generates WAV chimes, and downloads official MediaPipe & YOLO11n pretrained weights):
   ```powershell
   .\setup.bat
   ```
3. **Start the application** (launches FastAPI backend + Vite React frontend and opens the dashboard):
   ```powershell
   .\start.bat
   ```
   - Frontend Dashboard: `http://localhost:5173`
   - Backend API: `http://127.0.0.1:8000`
   - Swagger API Docs: `http://127.0.0.1:8000/docs`
4. **Stop launched application processes cleanly:**
   ```powershell
   .\stop.bat
   ```
5. **Run automated backend tests + frontend lint/build** (`27/27` Pytest tests, ESLint, Vite build):
   ```powershell
   .\run_tests.bat
   ```

*(PowerShell note: run batch scripts directly as `.\start.bat`, not `python start.bat`.)*

---

## Privacy, Limitations & Future Improvements

- **Local-First Privacy**: All video inference, SQLite storage, voice alerts, and PDF reports run 100% locally on `127.0.0.1`. No cloud uploads, no facial identity recognition, and event screenshots remain disabled by default.
- **Future Roadmap**: Collect annotated seatbelt/smoking/distracted-posture datasets for custom `models/custom/*.pt` training, add direct IP/RTSP stream URL support alongside local webcams, and optionally support Apache-2.0 object detectors (e.g., YOLOX ONNX) for proprietary commercial licensing.

---

## Documentation Index

- [System Architecture & Mermaid Diagrams](docs/ARCHITECTURE.md)
- [REST & WebSocket API Reference](docs/API_DOCUMENTATION.md)
- [User & Camera Setup Guide](docs/USER_GUIDE.md)
- [Dataset Preparation Guide](docs/DATASET_GUIDE.md)
- [Model Training, Evaluation & ONNX Export](docs/MODEL_TRAINING.md)
- [Testing & Hardware Checklist](docs/TESTING.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Limitations & Safety Disclaimers](docs/LIMITATIONS.md)
- [Portfolio & Interview Guide](docs/RESUME_PROJECT.md)
- [Validation Report](VALIDATION_REPORT.md)

---

## License & Third-Party Notices

- Project source code authored in this repository is provided under the [MIT License](LICENSE).
- Third-party dependencies and pretrained models are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). In particular, `ultralytics` (`yolo11n.pt`) is licensed under **AGPL-3.0**; review Ultralytics licensing terms before any proprietary/closed-source commercial redistribution.
