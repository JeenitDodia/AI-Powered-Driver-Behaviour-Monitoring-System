# Validation Report — AI-Powered Driver Behaviour Monitoring System

**Environment Tested On:**
- **OS:** Microsoft Windows 11 Home Single Language (Build 26300)
- **GPU:** NVIDIA GeForce RTX 2050 (4.0 GB VRAM, NVIDIA Driver 566.07 / CUDA 12.7)
- **System RAM:** 7.73–7.91 GB (~8 GB)
- **Python:** 3.12.6 (`venv\Scripts\python.exe`)
- **Node.js / npm:** v24.12.0 / 11.6.2

---

## 1. Automated Checks & Actual Results

| Check | Command | Result | Details |
| --- | --- | --- | --- |
| Dependency Compatibility & CUDA | `.\venv\Scripts\python.exe scripts\check_environment.py` | **PASSED** | `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `ultralytics==8.4.226`, `mediapipe==0.10.35`, `cv2==5.1.0`, `fastapi==0.165.1`, `sqlalchemy==2.1.9`, `pydantic==2.14.4`, `reportlab==5.1.3`, `onnxruntime==1.32.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `pytest==9.2.0`; CUDA detected (`NVIDIA GeForce RTX 2050`) |
| Pretrained Model Download & Load | `.\venv\Scripts\python.exe scripts\download_models.py` & live API test | **PASSED** | Downloaded & loaded `face_landmarker.task` (3.58 MB), `pose_landmarker_lite.task` (5.51 MB), `yolo11n.pt` (5.35 MB) |
| Database & Audio Asset Init | `.\venv\Scripts\python.exe scripts\initialise_database.py` | **PASSED** | Created SQLite WAL schema in `data/database/dms.db` and generated synthetic alert WAV chimes in `assets/sounds/` |
| Backend Pytest Suite | `.\venv\Scripts\python.exe -m pytest backend\tests -v` | **PASSED (27/27)** | 27 tests passed (geometry math, temporal FSM, risk decay, alert cooldowns & 6s sustained eye/phone critical alarms, bbox proximity, aspect-ratio preservation, single/repeated yawning, CV edge cases, FastAPI REST/WebSocket, synthetic MP4 video analysis, PDF/CSV/JSON reports, leak-free dataset splitting) |
| Frontend Lint | `npm run lint` (inside `frontend/`) | **PASSED** | 0 errors, 0 warnings across `src/**/*.{js,jsx}` |
| Frontend Production Build | `npm run build` (inside `frontend/`) | **PASSED** | Vite 5.4.21 transformed 2,543 modules into `frontend/dist/` |
| Live Server Startup & Proxy Check | Uvicorn (`127.0.0.1:8000`) + Vite (`127.0.0.1:5173`) | **PASSED** | `/api/health` (`ok`), DB (`connected`), CUDA (`True`), `/api/models/status` (6 entries), `/docs` (`HTTP 200`), `/` (`HTTP 200`), Vite `/api/health` proxy (`ok`) |

---

## 2. Local Hardware Inference Benchmark Results

Executed via `.\venv\Scripts\python.exe training\benchmark.py --frames 30` (`models/evaluations/benchmark_latest.json`):

| Preset | Resolution | YOLO `imgsz` / Skip | Avg FPS | Min / Max FPS | Median Latency | P95 Latency | Peak RAM | Peak GPU VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lightweight | `480x360` | `320` / skip 4 | `78.42` | `7.56 / 102.59` | `10.64 ms` | `32.8 ms` | `1354.7 MB` | `46.71 MB` |
| Balanced | `640x480` | `416` / skip 2 | `65.88` | `31.03 / 110.35` | `16.97 ms` | `31.48 ms` | `1360.2 MB` | `49.65 MB` |
| High Accuracy | `960x720` | `640` / skip 1 | `40.93` | `27.65 / 62.15` | `24.23 ms` | `34.66 ms` | `1384.1 MB` | `59.77 MB` |

> **Benchmark Scope Note:** `benchmark.py` measures MediaPipe `FaceLandmarker` + Ultralytics `YOLO11n` inference on deterministic synthetic BGR frames in memory without live webcam capture, MJPEG JPEG encoding, or `PoseLandmarker` frame overhead. Real-world webcam FPS depends on camera driver throughput and active modules.

---

## 3. Issues Identified & Resolved During Validation

1. **Timestamp `0.0` Falsy Bug in `TemporalEventTracker` & `EventManager`**:
   - Initial test run caught `st.condition_started_at or timestamp` evaluating `0.0` as falsy at `timestamp=0.0` (e.g., first frame of recorded video analysis). Replaced with explicit `is not None` checks in `backend/app/analysis/temporal_analyser.py` and `backend/app/analysis/event_manager.py`.
2. **Immediate WebSocket State Sync on Session Start**:
   - Initial WebSocket test observed `active: False` briefly before the background worker thread emitted its first frame. Updated `MonitoringEngine.start()` to initialize `_latest_telemetry` synchronously before starting the worker thread.
3. **ESLint Missing Browser Globals**:
   - Added `URLSearchParams` and `structuredClone` to `frontend/eslint.config.js` globals, resolving 7 ESLint `no-undef` errors.
4. **Test Path Isolation Across Singletons**:
   - Converted `_cfg` in services (`ReportService`, `AlertService`, `EventManager`, `ModelManager`, `VideoAnalysisService`) into dynamic `@property` lookups against `get_config()` and added `DMS_DATA_ROOT` override in `conftest.py` so automated tests never leave artifacts in `data/uploads/` or `data/reports/`.
5. **DroidCam DirectShow Crash & Aspect-Ratio Distortion**:
   - Switched Windows camera enumeration/opening to `CAP_MSMF` (with `CAP_ANY` fallback) after observing DroidCam's `CAP_DSHOW` virtual driver raise an `int divide by zero` C++ exception.
   - Replaced fixed `640x480` stretching in `FrameProcessor` with aspect-preserving scaling so portrait phone streams (`480x640`) and widescreen cameras (`1280x720`) preserve exact MAR/EAR and object proportions.
6. **Handheld Object Recall, Yawn Sensitivity & 6-Second Critical Alarms**:
   - Tuned `balanced` preset (`yolo_imgsz: 640`, `yolo_frame_skip: 1`, `yolo_confidence: 0.25`), replaced box-center-only proximity with exact bounding-box edge/overlap distance, tuned `mar_threshold` (`0.46` / `1.0s`) with Level 1 single-yawn confirmation, and added 6-second sustained critical alarm escalation (`critical_alarm.wav` + immediate voice stop-car/phone warning) bypassing initial warning cooldowns.

---

## 4. Missing Optional Custom Model Weights

No fabricated weights or metrics are included. The following optional custom models are absent until trained on user-supplied datasets (see `docs/DATASET_GUIDE.md` and `docs/MODEL_TRAINING.md`):

- `models/custom/seatbelt_detector.pt` — Seat belt card shows `"Custom Model Required"` and auto-disables cleanly.
- `models/custom/smoking_detector.pt` — Smoking card shows `"Custom Model Required"` and auto-disables cleanly.
- `models/custom/activity_classifier.pth` — Activity classifier remains disabled cleanly.
- No custom dataset evaluation `.json` files are included in `models/evaluations/`, so **Model Performance** displays `"Evaluation Not Available"` alongside the verified local hardware benchmark table.

---

## 5. Tests Not Performed & Hardware-Dependent Verification Required

The following checks could not be executed in an automated headless environment and require manual verification by the user with physical hardware:

1. **Physical Webcam & Live Human Driver Scenarios**: Real webcam open/close, driver entry/exit, eye closure/blinking, yawning, head pose under real room/cabin lighting, eyewear glare, and physical USB webcam hot-unplug recovery.
2. **Physical Audio Output**: Hearing actual `assets/sounds/*.wav` chimes and Windows SAPI5 `pyttsx3` voice announcements through physical speakers/headphones.
3. **Custom Model Training Execution**: Running `training/train_yolo.py` and `training/train_classifier.py` on full external datasets (State Farm, YawDD, NTHU, custom seatbelt/smoking annotations).
4. **Interactive Browser Visual Inspection**: Opening `http://localhost:5173` via `start.bat` and manually verifying live webcam preview rendering, MJPEG stream smoothness, fullscreen mode, and dark/light theme toggling across desktop/mobile viewports.

---

## 6. Final Implementation Status

- **Backend, CV Pipeline, Behaviour Engine, Database, Reports, Training Scripts, Frontend Dashboard, Batch Automation, and Automated Test Suite:** Implemented and validated (`27/27` Pytest passing, ESLint clean, Vite production build passing, live FastAPI + Vite startup verified).
