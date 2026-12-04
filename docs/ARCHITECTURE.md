# System Architecture

## 1. High-Level Component Architecture

```mermaid
flowchart LR
    CAM[Webcam / USB Camera / Video File] --> CM[CameraManager / VideoService]
    CM --> FP[FrameProcessor]
    FP --> FD[FaceAndLandmarkDetector\nMediaPipe FaceLandmarker 478pts]
    FP --> OD[ObjectAndPoseDetector\nYOLO11n + PoseLandmarker + Optional Custom Models]
    FD --> BE[BehaviourEngine]
    OD --> BE
    BE --> TA[Temporal Analyzers\nEAR / PERCLOS / MAR / SolvePnP / FSM]
    BE --> RS[RiskScorer\nHeuristic 0-100 + Decay]
    BE --> EM[EventManager\nDeduplication & Lifecycle]
    EM --> AS[AlertService\nPriority Queue + WAV + pyttsx3]
    EM --> DB[(SQLite WAL\nSQLAlchemy)]
    RS --> DB
    FP -->|MJPEG Frames| API[FastAPI REST & WebSocket Server]
    BE -->|JSON Telemetry| API
    DB --> API
    API -->|HTTP + WS| UI[React + Vite Dashboard]
```

## 2. Computer Vision Pipeline

1. **Frame Ingestion & Quality Gate**: Frames are captured at configured dimensions (`480x360`, `640x480`, or `960x720`). Photometric brightness/contrast checks immediately catch dark/overexposed cabin feeds (`Poor Lighting`) and frozen frame sequences (`Camera video feed appears frozen`) before landmark inference.
2. **Driver Region Filtering**: FaceLandmarker runs with `num_faces=2` and selects the largest face whose center falls within the configurable normalized `driver_roi`. Faces outside the ROI (e.g., passengers) are ignored, triggering `Camera Misaligned` if no driver face is centered inside the region.
3. **Facial Landmarks & Head Pose**:
   - **EAR** (6-point ratio per eye) detects blinks vs. sustained eye closure.
   - **PERCLOS** computes the time-weighted closed-eye percentage over a rolling 60s window strictly across valid assessable frames.
   - **MAR** (inner-lip ratio) requires sustained opening (`>= 1.2s`) to confirm yawning rather than talking.
   - **Head Pose** projects 6 canonical 3D facial coordinates via `cv2.solvePnP` to recover `(pitch, yaw, roll)` relative to calibrated neutral baselines, plus iris displacement estimates.
4. **Object Detection & Proximity Fusion**:
   - YOLO11n (`yolo11n.pt`) runs at configurable frame-skip intervals (`yolo_frame_skip`) on CUDA GPU (with automatic CPU fallback).
   - MediaPipe PoseLandmarker extracts wrist/hand coordinates so `cell phone`, `bottle`, and `cup` detections inside the driver ROI trigger warnings only when corroborated by hand/face/mouth proximity and temporal persistence.
   - Optional custom detectors (`seatbelt_detector.pt`, `smoking_detector.pt`, `activity_classifier.pth`) activate automatically when placed in `models/custom/`, and cleanly display `Custom Model Required` when absent.

## 3. Event Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Normal
    Normal --> Potential: Condition starts
    Potential --> Normal: Drops before confirm_seconds
    Potential --> Confirmed: Elapsed >= confirm_seconds
    Confirmed --> Active: Persists across frames
    Active --> Active: Grace gap <= 0.35s
    Active --> Resolved: Condition ends > grace gap
    Resolved --> Cooldown: Start cooldown timer
    Cooldown --> Normal: Cooldown expires
```

## 4. Database Entity-Relationship Diagram

```mermaid
erDiagram
    DRIVERS ||--o{ MONITORING_SESSIONS : conducts
    DRIVERS ||--o{ CALIBRATION_PROFILES : owns
    DRIVERS ||--o{ BEHAVIOUR_EVENTS : associated
    DRIVERS ||--o{ REPORTS : scopes
    MONITORING_SESSIONS ||--o{ BEHAVIOUR_EVENTS : logs
    MONITORING_SESSIONS ||--o{ RISK_SCORE_HISTORY : samples
    MONITORING_SESSIONS ||--o{ REPORTS : summarizes

    DRIVERS {
        string id PK
        string name
        string profile_photo_path
        json calibration_data
        datetime created_at
    }
    MONITORING_SESSIONS {
        string id PK
        string driver_id FK
        string monitoring_mode
        datetime start_time
        float duration
        float average_risk_score
        int total_events
        string session_status
    }
    BEHAVIOUR_EVENTS {
        string id PK
        string session_id FK
        string driver_id FK
        string event_type
        datetime start_time
        float duration
        string severity
        float confidence
        float risk_contribution
        string status
    }
    RISK_SCORE_HISTORY {
        int id PK
        string session_id FK
        datetime timestamp
        float risk_score
        string risk_category
        bool monitoring_available
    }
```

## 5. Model Training & Evaluation Workflow

```mermaid
flowchart TD
    RAW[Raw Dataset / Videos] --> PREP[training/prepare_dataset.py\nDriver/Session Grouped 70/15/15 Split]
    PREP --> VAL[training/validate_dataset.py\nCorruption, MD5 Duplicate & BBox Checks]
    VAL --> TRAIN[training/train_yolo.py or train_classifier.py\nAMP Mixed Precision + Early Stopping]
    TRAIN --> EVAL[training/evaluate_model.py\nPrecision, Recall, F1, mAP, Confusion Matrix]
    EVAL --> JSON[models/evaluations/*.json]
    TRAIN --> ONNX[training/export_onnx.py\nONNX Export & Parity Check]
    JSON --> UI[Frontend Model Performance Page]
```
