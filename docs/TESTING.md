# Testing & Verification Guide

## 1. Automated Test Suite

Execute all backend unit/integration tests and frontend lint/build checks:

```bat
.\run_tests.bat
```

### Automated Test Coverage (`backend/tests/`)

- `test_geometry_and_temporal.py`: EAR open/closed eyes, MAR closed/yawn, OpenCV `solvePnP` 3D-to-2D projection parity, blink vs prolonged closure, exclusion of unassessable frames from PERCLOS, sustained yawn vs speech duration, distraction duration filtering, event FSM deduplication (`Normal -> Potential -> Confirmed -> Active -> Resolved -> Cooldown`).
- `test_risk_and_alerts.py`: Risk category bounds (0–100), `unavailable`/`stale` status when monitoring is disrupted, exponential recency decay, concurrent multiplier, AlertService cooldown suppression and toggle filtering.
- `test_cv_edge_cases.py`: Empty/dark frames, `Poor Lighting` & `Unable to Assess` invariant (obstructed faces never classified as sleeping), invalid camera index safety, missing custom model (`Custom Model Required`) reporting.
- `test_api_and_integration.py`: FastAPI REST endpoints, driver CRUD & calibration reset, settings validation, duplicate session prevention (`409 Conflict`), WebSocket telemetry streaming, invalid upload rejection, synthetic MP4 recorded video analysis, PDF/CSV/JSON report generation.
- `test_training_utilities.py`: Leak-free driver/session grouped dataset splits, YOLO dataset validation (corrupted images & invalid coordinates), temporal event precision/recall/delay evaluation.

## 2. Manual Physical Hardware Verification Checklist

Because automated CI tests run deterministically without assuming a live driver in front of a physical camera, validate the following manually on target hardware:

- [ ] **Webcam Enumeration**: Confirm integrated laptop webcam and external USB webcam appear under Live Monitoring device selector.
- [ ] **Driver Presence & ROI**: Sit in driver seat -> `Driver Detected`; step out of frame -> `Driver Not Detected`; cover face with hand -> `Face Obstructed`; turn off lights -> `Poor Lighting`.
- [ ] **Calibration**: Run stationary calibration; confirm poor samples (looking sideways/eyes closed) are rejected and baseline EAR/MAR/pose saves cleanly.
- [ ] **Drowsiness & Yawning**: Close eyes for 1.5s–2.2s -> verify Drowsiness Warning / Critical Eye Closure banner & offline `pyttsx3` voice alert; yawn for >1.5s twice -> verify yawn count & fatigue notice.
- [ ] **Distraction & Phone Usage**: Look away >2.0s -> verify direction (`looking_left`/`looking_right`/`looking_down`); hold cell phone near face -> verify `Probable Phone Usage` vs placing phone unused on desk.
- [ ] **Camera Disconnect Recovery**: Unplug USB webcam during active monitoring -> verify status transitions to `Monitoring Unavailable` without backend crash.
- [ ] **Audio & Mute**: Verify WAV chime + voice alerts play without overlapping, and toggling stationary mute suppresses audio immediately.
