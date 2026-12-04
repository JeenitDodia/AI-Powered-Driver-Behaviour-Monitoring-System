# API Documentation

Interactive Swagger UI is available when the backend is running at `http://127.0.0.1:8000/docs`.

## System & Models

- `GET /api/health` — Database connectivity and monitoring run state.
- `GET /api/system/status` — OS, CPU cores/usage, RAM, CUDA GPU availability, and camera count.
- `GET /api/system/devices` — Enumerated local camera indices and resolutions.
- `GET /api/models/status` — Availability and file sizes of pretrained and custom CV models.
- `GET /api/models/performance` — Authentic JSON evaluations loaded from `models/evaluations/` and DB.
- `GET /api/models/benchmark?run=false` — Returns latest hardware benchmark or runs a fresh benchmark when `run=true`.

## Live Monitoring & Calibration

- `POST /api/monitoring/start` — Body: `{ driver_id, camera_index, mode: "live_webcam"|"demo_simulation", demo_scenario }`. Returns `409` if a session is already active.
- `POST /api/monitoring/stop` — Gracefully stops camera, resolves open events, finalizes session stats.
- `GET /api/monitoring/status` — Current session status and elapsed time.
- `GET /api/monitoring/metrics` — Latest telemetry snapshot, recent alerts, and calibration progress.
- `GET /api/monitoring/stream` — Multipart MJPEG annotated frame stream (`multipart/x-mixed-replace`).
- `WS /ws/monitoring` — Real-time JSON telemetry stream (~5 Hz active / 1 Hz standby).
- `POST /api/calibration/start` — Starts stationary baseline collection for a driver during live monitoring.
- `GET /api/calibration/status` — Calibration progress, valid/rejected sample counts, and completion status.
- `POST /api/calibration/reset` — Clears stored calibration profile for a driver.

## Drivers, Sessions & Events

- `GET /api/drivers`, `POST /api/drivers`, `GET /api/drivers/{id}`, `PUT /api/drivers/{id}`, `DELETE /api/drivers/{id}`
- `POST /api/drivers/{id}/photo`, `GET /api/drivers/{id}/photo`
- `GET /api/sessions`, `GET /api/sessions/{id}`, `DELETE /api/sessions/{id}`
- `GET /api/events` — Query params: `session_id`, `driver_id`, `event_type`, `severity`, `search`, `start_date`, `end_date`, `include_demo`, `limit`, `offset`.
- `GET /api/events/export/csv` — Streams filtered events as CSV.
- `GET /api/events/{id}`, `GET /api/events/{id}/screenshot`, `DELETE /api/events/{id}`

## Analytics, Video Analysis, Reports & Settings

- `GET /api/analytics/overview?include_demo=false`
- `GET /api/analytics/behaviour`, `GET /api/analytics/risk-trends`, `GET /api/analytics/driver/{id}`
- `POST /api/video/upload` — Multipart video upload (`.mp4`, `.avi`, `.mov`, `.mkv`).
- `POST /api/video/analyse` — Starts background CV analysis on uploaded `file_id`.
- `GET /api/video/status/{job_id}`, `POST /api/video/cancel/{job_id}`, `GET /api/video/download/{job_id}`
- `POST /api/reports/generate`, `GET /api/reports`, `GET /api/reports/{id}/download`
- `GET /api/settings`, `PUT /api/settings`, `POST /api/settings/reset`
