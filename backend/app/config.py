"""Application configuration, path resolution, and performance presets."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PERFORMANCE_PRESETS: Dict[str, Dict[str, Any]] = {
    "lightweight": {
        "camera": {
            "frame_width": 480,
            "frame_height": 360,
            "target_fps": 15,
            "yolo_frame_skip": 4,
            "pose_frame_skip": 3,
        },
        "inference": {
            "yolo_imgsz": 320,
        },
    },
    "balanced": {
        "camera": {
            "frame_width": 640,
            "frame_height": 480,
            "target_fps": 20,
            "yolo_frame_skip": 1,
            "pose_frame_skip": 1,
        },
        "inference": {
            "yolo_imgsz": 640,
        },
    },
    "high_accuracy": {
        "camera": {
            "frame_width": 960,
            "frame_height": 720,
            "target_fps": 25,
            "yolo_frame_skip": 1,
            "pose_frame_skip": 1,
        },
        "inference": {
            "yolo_imgsz": 640,
        },
    },
}


class AppConfig(BaseSettings):
    """Environment-backed runtime configuration for the DMS backend."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_prefix="DMS_",
        extra="ignore",
    )

    app_name: str = "AI-Powered Driver Behaviour Monitoring System"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"
    inference_device: str = "auto"
    data_root: str = "data"
    database_path: str = "data/database/dms.db"
    max_upload_size_mb: int = Field(default=500, ge=10, le=2048)
    save_event_screenshots: bool = False
    data_retention_days: int = Field(default=30, ge=1, le=3650)

    @property
    def root_dir(self) -> Path:
        return PROJECT_ROOT

    @property
    def db_file(self) -> Path:
        path = Path(self.database_path)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def default_settings_file(self) -> Path:
        return PROJECT_ROOT / "config" / "default_settings.json"

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / "models"

    @property
    def pretrained_models_dir(self) -> Path:
        return self.models_dir / "pretrained"

    @property
    def custom_models_dir(self) -> Path:
        return self.models_dir / "custom"

    @property
    def evaluations_dir(self) -> Path:
        return self.models_dir / "evaluations"

    @property
    def data_dir(self) -> Path:
        path = Path(self.data_root)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def screenshots_dir(self) -> Path:
        return self.data_dir / "screenshots"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def sounds_dir(self) -> Path:
        return PROJECT_ROOT / "assets" / "sounds"

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_directories(self) -> None:
        for directory in (
            self.db_file.parent,
            self.pretrained_models_dir,
            self.custom_models_dir,
            self.evaluations_dir,
            self.screenshots_dir,
            self.uploads_dir,
            self.reports_dir,
            self.logs_dir,
            self.sounds_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_default_settings() -> Dict[str, Any]:
    """Load baseline application settings from config/default_settings.json."""
    settings_path = get_config().default_settings_file
    with settings_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    cfg = AppConfig()
    cfg.ensure_directories()
    return cfg
