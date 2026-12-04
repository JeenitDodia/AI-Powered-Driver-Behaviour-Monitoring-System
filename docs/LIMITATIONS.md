# System Limitations, Research Scope, and Safety Disclaimers

## 1. Educational & Research Scope Only

This **AI-Powered Driver Behaviour Monitoring System (DMS)** is an educational, portfolio-focused Computer Vision and Machine Learning research application.

- It is **not** a certified automotive safety product and does **not** claim compliance with Euro NCAP, ISO 26262, ASPICE, or regulatory Driver Monitoring System standards.
- It performs **no** vehicle actuation (no automatic braking, steering, throttle control, or emergency intervention).
- Drivers must **never** rely on this software for safe vehicle operation, nor interact with the dashboard while driving. All live testing should occur strictly using recorded videos, desktop webcams, or stationary vehicles in safe, controlled environments.

## 2. Known Technical & Model Limitations

1. **Estimated Head Orientation vs. Verified Gaze**:
   - Distraction detection uses 3D head pose (`cv2.solvePnP` over MediaPipe facial landmarks) combined with approximate iris socket displacement. This estimates where the head/eyes are oriented rather than true corneal-reflection gaze tracking or verified road-scene attention.
2. **Environmental & Hardware Sensitivity**:
   - Severe low-light conditions, night glare, harsh backlighting, heavy rain reflections, polarized sunglasses, face masks, or extreme camera mounting angles degrade landmark precision.
   - When tracking quality drops or the face is obstructed, the system deliberately marks status as `Face Obstructed`, `Poor Lighting`, `Camera Misaligned`, or `Monitoring Unavailable` and suppresses drowsiness/risk scoring rather than guessing.
3. **Drowsiness & Heuristic Risk Score**:
   - EAR, MAR, PERCLOS, and blink dynamics are physiological indicators, **not** medical diagnoses of fatigue or sleep disorders.
   - The 0–100 Driver Risk Score is an experimental weighted heuristic metric with recency decay, **not** an actuarially validated accident probability.
4. **Custom Model Dependencies**:
   - **Seat Belt Detection** (`models/custom/seatbelt_detector.pt`), **Smoking Detection** (`models/custom/smoking_detector.pt`), and **Activity Classification** (`models/custom/activity_classifier.pth`) are optional custom-trained models. Without user-supplied annotated datasets and trained weights, those modules automatically disable and display `Custom Model Required`.
   - Standard pretrained YOLO11n (`yolo11n.pt` on COCO) does **not** include seat belt or cigarette classes and is never falsely substituted for them.
5. **Single-User Local Deployment**:
   - Designed for `127.0.0.1` / `localhost` offline usage without multi-tenant authentication. Do not expose backend ports directly to public networks.
6. **Audio Hardware Dependency**:
   - Offline voice alerts (`pyttsx3` via Windows SAPI5) and WAV chimes require an active local audio output device.
