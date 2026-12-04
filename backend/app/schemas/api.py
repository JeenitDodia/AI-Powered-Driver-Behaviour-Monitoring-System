"""Pydantic schemas for request validation and typed API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DriverCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Driver name cannot be blank")
        return cleaned


class DriverUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Driver name cannot be blank")
        return cleaned


class DriverResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    profile_photo_path: Optional[str] = None
    calibration_data: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime
    total_sessions: int = 0
    total_duration: float = 0.0
    average_risk_score: Optional[float] = None
    total_events: int = 0


class MonitoringStartRequest(BaseModel):
    driver_id: Optional[str] = None
    camera_index: Optional[int] = Field(default=None, ge=0, le=16)
    mode: Literal["live_webcam", "demo_simulation"] = "live_webcam"
    demo_scenario: Optional[Literal["normal", "drowsy", "distracted", "phone_and_yawn", "mixed"]] = "mixed"


class CalibrationStartRequest(BaseModel):
    driver_id: str
    camera_index: Optional[int] = Field(default=None, ge=0, le=16)
    duration_seconds: float = Field(default=6.0, ge=3.0, le=20.0)


class CalibrationResetRequest(BaseModel):
    driver_id: str


class VideoAnalyseRequest(BaseModel):
    file_id: str
    driver_id: Optional[str] = None
    export_annotated: bool = True


class ReportGenerateRequest(BaseModel):
    report_type: Literal["session", "daily", "weekly", "monthly", "driver", "custom"] = "session"
    file_format: Literal["pdf", "csv", "json"] = "pdf"
    session_id: Optional[str] = None
    driver_id: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    include_demo: bool = False


class CameraSettingsSchema(BaseModel):
    device_index: int = Field(default=0, ge=0, le=16)
    frame_width: int = Field(default=640, ge=320, le=1920)
    frame_height: int = Field(default=480, ge=240, le=1080)
    target_fps: int = Field(default=20, ge=5, le=60)
    yolo_frame_skip: int = Field(default=2, ge=1, le=10)
    pose_frame_skip: int = Field(default=2, ge=1, le=10)
    driver_roi: Dict[str, Any] = Field(default_factory=dict)


class InferenceSettingsSchema(BaseModel):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    yolo_confidence: float = Field(default=0.45, ge=0.1, le=0.95)
    yolo_iou: float = Field(default=0.45, ge=0.1, le=0.95)
    yolo_imgsz: int = Field(default=416, ge=256, le=1280)
    face_min_detection_confidence: float = Field(default=0.5, ge=0.1, le=0.95)
    face_min_presence_confidence: float = Field(default=0.5, ge=0.1, le=0.95)
    face_min_tracking_confidence: float = Field(default=0.5, ge=0.1, le=0.95)
    use_onnx: bool = False


class ThresholdSettingsSchema(BaseModel):
    ear_threshold: float = Field(default=0.21, ge=0.1, le=0.4)
    ear_calibration_ratio: float = Field(default=0.76, ge=0.5, le=0.95)
    mar_threshold: float = Field(default=0.62, ge=0.3, le=1.2)
    perclos_warning_threshold: float = Field(default=0.2, ge=0.05, le=0.9)
    perclos_critical_threshold: float = Field(default=0.35, ge=0.1, le=0.95)
    perclos_window_seconds: float = Field(default=60.0, ge=10.0, le=300.0)
    blink_max_duration_seconds: float = Field(default=0.4, ge=0.1, le=1.0)
    eye_closure_warning_seconds: float = Field(default=1.2, ge=0.4, le=10.0)
    eye_closure_critical_seconds: float = Field(default=2.5, ge=0.8, le=15.0)
    sustained_eye_closure_alarm_seconds: float = Field(default=6.0, ge=2.0, le=30.0)
    yawn_min_duration_seconds: float = Field(default=1.0, ge=0.5, le=5.0)
    yawn_window_seconds: float = Field(default=300.0, ge=30.0, le=1800.0)
    repeated_yawn_count: int = Field(default=2, ge=1, le=10)
    head_yaw_threshold_deg: float = Field(default=24.0, ge=8.0, le=60.0)
    head_pitch_down_threshold_deg: float = Field(default=18.0, ge=8.0, le=50.0)
    head_pitch_up_threshold_deg: float = Field(default=20.0, ge=8.0, le=50.0)
    distraction_duration_seconds: float = Field(default=2.0, ge=0.5, le=15.0)
    nodding_min_cycles: int = Field(default=2, ge=1, le=6)
    phone_confirm_seconds: float = Field(default=0.7, ge=0.3, le=10.0)
    phone_critical_seconds: float = Field(default=6.0, ge=2.0, le=30.0)
    phone_proximity_ratio: float = Field(default=0.45, ge=0.1, le=1.5)
    seatbelt_confirm_seconds: float = Field(default=3.0, ge=0.5, le=20.0)
    smoking_confirm_seconds: float = Field(default=1.8, ge=0.3, le=15.0)
    eating_confirm_seconds: float = Field(default=1.8, ge=0.3, le=15.0)
    min_brightness: float = Field(default=35.0, ge=5.0, le=120.0)
    max_brightness: float = Field(default=235.0, ge=150.0, le=255.0)
    frozen_frame_seconds: float = Field(default=3.0, ge=1.0, le=15.0)


class SettingsUpdateRequest(BaseModel):
    performance_preset: Optional[Literal["lightweight", "balanced", "high_accuracy"]] = None
    camera: Optional[CameraSettingsSchema] = None
    inference: Optional[InferenceSettingsSchema] = None
    thresholds: Optional[ThresholdSettingsSchema] = None
    modules: Optional[Dict[str, bool]] = None
    alerts: Optional[Dict[str, Any]] = None
    risk_weights: Optional[Dict[str, float]] = None
    privacy: Optional[Dict[str, Any]] = None
    ui: Optional[Dict[str, Any]] = None
