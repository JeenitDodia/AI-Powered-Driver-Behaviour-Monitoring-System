# AI-Powered Driver Behaviour Monitoring System (DMS)

An offline-capable, research-grade Computer Vision and Deep Learning platform for real-time driver drowsiness, yawning, distraction, mobile phone usage, and cabin safety analytics.

> **Research & Safety Disclaimer:** This software is an educational AI/ML portfolio and research application. It is **not** a certified automotive safety product, performs **no** vehicle actuation, and its heuristic risk scores (0–100) are not validated accident probabilities or medical diagnoses. Test strictly using recorded videos or stationary environments.

## Core Capabilities

- **Driver Presence & Quality Gate**: Evaluates driver ROI coverage, brightness/contrast (`Poor Lighting`), face cropping/misalignment (`Camera Misaligned`), occlusion (`Face Obstructed`), and frozen camera feeds. Never misclassifies an obstructed/absent face as a sleeping driver.
- **Drowsiness & Microsleep Analysis**: Real-time **EAR** (Eye Aspect Ratio), blink duration/rate vs. prolonged closure, rolling time-weighted **PERCLOS**, and head-nodding oscillation detection.
- **Yawning Detection**: Inner-lip **MAR** (Mouth Aspect Ratio) with sustained duration filtering (`>= 1.2s`) and rolling-window repeated yawn counting.
- **Head Pose & Distraction**: 6-DoF head orientation (`cv2.solvePnP` pitch, yaw, roll) + approximate iris offset relative to personalized stationary calibration.
- **Object & Proximity Analysis**: CUDA-accelerated **YOLO11n** (`cell phone`, `bottle`, `cup`, food classes) fused with **MediaPipe Pose Landmarker** hand/wrist coordinates to distinguish idle objects from probable active phone usage or eating/drinking.
- **Optional Custom Safety Models**: Clean plug-in support for custom-trained `seatbelt_detector.pt`, `smoking_detector.pt`, and `activity_classifier.pth` (auto-disabled with `"Custom Model Required"` when absent).
- **Temporal Behaviour Engine & Heuristic Risk (0–100)**: Deduplicated event lifecycle (`Normal → Potential → Confirmed → Active → Resolved → Cooldown`), exponential recency decay, and anti-double-counting risk breakdown.
- **Offline Alerts & Reporting**: Non-blocking priority-queued WAV chimes + `pyttsx3` voice alerts, SQLite WAL persistence, and ReportLab PDF/CSV/JSON reports.
- **10-Page Analytics Dashboard**: Overview, Live Monitoring (MJPEG + WebSocket), Recorded Video Analysis (with annotated MP4 export), Event History, Driver Analytics, Driver Profiles & Calibration, Reports, Model Performance & Benchmarks, Settings, and About System.

## Technology Stack

- **CV & ML**: Python 3.12, PyTorch (CUDA 12.6 + CPU fallback), Ultralytics YOLO11n, MediaPipe (`FaceLandmarker` & `PoseLandmarker`), OpenCV, NumPy, Pandas, Scikit-learn, ONNX Runtime
- **Backend**: FastAPI, Uvicorn, WebSockets, SQLAlchemy, Pydantic, SQLite (WAL mode), ReportLab, pyttsx3
- **Frontend**: React 18, Vite, CSS3, Lucide React, Framer Motion, Recharts

## Architecture Overview

```mermaid
flowchart LR
    A[Webcam / Video] --> B[CameraManager / VideoService]
    B --> C[FrameProcessor]
    C --> D[FaceLandmarker + PoseLandmarker + YOLO11n]
    D --> E[BehaviourEngine + Temporal FSM + RiskScorer]
    E --> F[AlertService WAV + pyttsx3]
    E --> G[(SQLite WAL DB)]
    C -->|MJPEG| H[FastAPI]
    E -->|WebSocket| H
    H <--> I[React Dashboard]
```

## Installation & Startup (Windows 10/11)

1. Run initial setup (creates `venv`, installs dependencies, initializes SQLite, generates alert chimes, downloads official MediaPipe & YOLO11n weights):
   ```bat
   setup.bat
   ```
2. Launch backend + frontend and open the dashboard:
   ```bat
   start.bat
   ```
   - Frontend: `http://localhost:5173`
   - Backend API: `http://127.0.0.1:8000`
   - Swagger Docs: `http://127.0.0.1:8000/docs`
3. Stop application processes cleanly:
   ```bat
   stop.bat
   ```
4. Execute automated backend tests + frontend lint/build:
   ```bat
   run_tests.bat
   ```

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
