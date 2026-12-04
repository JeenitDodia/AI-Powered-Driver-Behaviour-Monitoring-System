# User Guide

## 1. Quick Start

1. Run `setup.bat` once to configure the Python virtual environment, install dependencies, initialize SQLite, and download official MediaPipe & YOLO11n pretrained weights.
2. Run `start.bat` to launch the FastAPI backend (`127.0.0.1:8000`) and React frontend (`localhost:5173`).
3. When finished, run `stop.bat` to cleanly shut down the application services.

## 2. Camera Positioning Guidelines

- Position the webcam slightly below or at eye level facing the driver directly (0°–15° offset), avoiding extreme side mounting.
- Ensure even frontal illumination (`min_brightness >= 35`). Avoid strong backlighting behind the driver.
- Keep the driver's face centered inside the yellow **Driver ROI** rectangle on the Live Monitoring preview.

## 3. Driver Profile & Stationary Calibration

1. Open **Driver Profiles** and create a profile (profiles are selected manually; no facial recognition is performed).
2. Open **Live Monitoring**, select your driver profile and camera device, and click **Start Webcam**.
3. While seated stationary looking naturally straight ahead with eyes open, click **Calibrate Driver**.
4. The system collects 20+ valid frames over 6 seconds (rejecting dark, turned, or blinking frames) and saves personalized EAR, MAR, and neutral head pose baselines.

## 4. Demonstration Mode vs. Recorded Video Analysis

- **Demonstration Mode**: Generates explicitly watermarked simulated preview frames and deterministic behaviour timelines (`demo_simulation`) so UI banners, risk gauges, and WebSocket flows can be inspected without a live camera. Demo records are excluded from default analytics.
- **Video Analysis**: Upload `.mp4`, `.avi`, `.mov`, or `.mkv` recordings to evaluate the full CV pipeline offline using exact video timestamps, optionally exporting an annotated MP4 and PDF report.

## 5. Settings & Performance Presets

- **Lightweight** (`480x360`, 15 FPS, YOLO skip 4): Best for battery/CPU-only laptops.
- **Balanced** (`640x480`, 20 FPS, YOLO skip 2): Recommended default for RTX 2050 + 8 GB RAM.
- **High Accuracy** (`960x720`, 25 FPS, YOLO skip 1): Maximum spatial detail when GPU headroom is available.
