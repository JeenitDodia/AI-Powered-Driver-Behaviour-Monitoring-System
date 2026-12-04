"""Integration tests for FastAPI routes, SQLite CRUD, WebSocket, synthetic video analysis, and reports."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def test_health_and_system_endpoints(client):
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["database"] == "connected"

    r_sys = client.get("/api/system/status")
    assert r_sys.status_code == 200
    assert "cuda" in r_sys.json()

    r_mods = client.get("/api/models/status")
    assert r_mods.status_code == 200
    assert len(r_mods.json()["models"]) >= 5


def test_driver_profile_crud_and_calibration_reset(client):
    created = client.post("/api/drivers", json={"name": "Alex Driver"})
    assert created.status_code == 201
    drv_id = created.json()["id"]

    listed = client.get("/api/drivers")
    assert any(d["id"] == drv_id for d in listed.json())

    updated = client.put(f"/api/drivers/{drv_id}", json={"name": "Alex Updated"})
    assert updated.status_code == 200
    assert updated.json()["name"] == "Alex Updated"

    # Calibration without live session rejects with 409
    cal_err = client.post("/api/calibration/start", json={"driver_id": drv_id})
    assert cal_err.status_code == 409

    # Reset calibration succeeds cleanly
    reset_res = client.post("/api/calibration/reset", json={"driver_id": drv_id})
    assert reset_res.status_code == 200

    deleted = client.delete(f"/api/drivers/{drv_id}")
    assert deleted.status_code == 200


def test_settings_validation_and_reset(client):
    r_get = client.get("/api/settings")
    assert r_get.status_code == 200
    assert "thresholds" in r_get.json()

    # Invalid EAR threshold (>0.4) rejected with 422
    bad = client.put("/api/settings", json={"thresholds": {"ear_threshold": 0.99}})
    assert bad.status_code == 422

    # Valid update persists
    good = client.put("/api/settings", json={"performance_preset": "lightweight"})
    assert good.status_code == 200
    assert good.json()["performance_preset"] == "lightweight"

    reset = client.post("/api/settings/reset")
    assert reset.status_code == 200
    assert reset.json()["performance_preset"] == "balanced"


def test_demo_monitoring_lifecycle_prevent_duplicates_and_websocket(client):
    start = client.post("/api/monitoring/start", json={"mode": "demo_simulation", "demo_scenario": "drowsy"})
    assert start.status_code == 200
    assert start.json()["active"] is True

    # Duplicate start rejected with 409
    dup = client.post("/api/monitoring/start", json={"mode": "demo_simulation"})
    assert dup.status_code == 409

    with client.websocket_connect("/ws/monitoring") as ws:
        msg = ws.receive_json()
        assert msg["active"] is True
        assert msg["monitoring_mode"] == "demo_simulation"

    stop = client.post("/api/monitoring/stop")
    assert stop.status_code == 200
    assert stop.json()["stopped"] is True

    # Restart after stop works cleanly
    restart = client.post("/api/monitoring/start", json={"mode": "demo_simulation", "demo_scenario": "normal"})
    assert restart.status_code == 200
    client.post("/api/monitoring/stop")


def test_video_upload_validation_recorded_analysis_and_reports(client, tmp_path: Path):
    # Invalid extension rejected
    bad_up = client.post("/api/video/upload", files={"file": ("malware.exe", b"1234", "application/octet-stream")})
    assert bad_up.status_code == 400

    # Create valid small synthetic MP4 video with OpenCV
    vid_path = tmp_path / "synthetic_test.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(15):
        frame = np.full((240, 320, 3), 100 + (i % 10), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    up = client.post("/api/video/upload", files={"file": ("synthetic_test.mp4", vid_path.read_bytes(), "video/mp4")})
    assert up.status_code == 200
    file_id = up.json()["file_id"]

    job = client.post("/api/video/analyse", json={"file_id": file_id, "export_annotated": True})
    assert job.status_code == 200
    job_id = job.json()["job_id"]

    # Poll until job finishes
    import time

    status_data = None
    for _ in range(80):
        st = client.get(f"/api/video/status/{job_id}")
        assert st.status_code == 200
        status_data = st.json()
        if status_data["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)

    assert status_data is not None
    assert status_data["status"] == "completed"
    session_id = status_data["session_id"]

    # Generate PDF, CSV, JSON reports for that real session
    for fmt in ("pdf", "csv", "json"):
        rep = client.post(
            "/api/reports/generate",
            json={"report_type": "session", "file_format": fmt, "session_id": session_id},
        )
        assert rep.status_code == 201
        rep_id = rep.json()["id"]
        dl = client.get(f"/api/reports/{rep_id}/download")
        assert dl.status_code == 200
        assert len(dl.content) > 50
