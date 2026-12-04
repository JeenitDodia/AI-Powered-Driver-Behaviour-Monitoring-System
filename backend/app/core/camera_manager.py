"""Thread-safe OpenCV camera capture manager with failure, frozen-feed, and disconnect detection."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.utils.logger import get_logger

logger = get_logger(__name__)


def enumerate_cameras(max_index: int = 4) -> List[Dict[str, Any]]:
    """Probe local camera indices safely without leaving device handles open."""
    devices: List[Dict[str, Any]] = []
    backend = cv2.CAP_MSMF if os.name == "nt" else cv2.CAP_ANY
    for idx in range(max_index):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened() and backend != cv2.CAP_ANY:
                cap.release()
                cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
            if cap is not None and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
                devices.append(
                    {
                        "index": idx,
                        "label": f"Camera {idx}" + (" (Integrated/Primary)" if idx == 0 else " (External USB)"),
                        "resolution": f"{w}x{h}",
                    }
                )
        except Exception as exc:
            logger.debug("Camera probe skipped index %s: %s", idx, exc)
        finally:
            if cap is not None:
                cap.release()
    return devices


class CameraManager:
    """
    Captures live frames on a dedicated thread using a latest-frame buffer (drop stale frames),
    detecting disconnections, permission/open failures, invalid frames, and frozen feeds.
    """

    def __init__(self, frozen_threshold_seconds: float = 3.0) -> None:
        self.frozen_threshold_seconds = max(1.0, float(frozen_threshold_seconds))
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_seq: int = 0
        self._error: Optional[str] = None
        self._last_diff_ts: float = 0.0
        self._prev_thumb: Optional[np.ndarray] = None
        self._is_open: bool = False

    def open(self, device_index: int = 0, width: int = 640, height: int = 480, target_fps: int = 20) -> Tuple[bool, Optional[str]]:
        self.close()
        backend = cv2.CAP_MSMF if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(device_index), backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(int(device_index), cv2.CAP_ANY)

        if not cap.isOpened():
            cap.release()
            err = (
                f"Unable to open camera device {device_index}. "
                "Verify camera connection, Windows privacy permissions, or close other apps using the webcam."
            )
            self._error = err
            return False, err

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, int(target_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._is_open = True
        self._error = None
        self._prev_thumb = None
        self._last_diff_ts = time.monotonic()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="dms-camera-reader", daemon=True)
        self._thread.start()
        return True, None

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set() and self._cap is not None:
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                ok, frame = False, None
                logger.error("Camera read exception: %s", exc)

            now = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    with self._lock:
                        self._error = "Camera feed disconnected or returning invalid frames."
                        self._latest_frame = None
                    time.sleep(0.25)
                else:
                    time.sleep(0.03)
                continue

            consecutive_failures = 0
            # Check for frozen camera feed using tiny 64x48 grayscale thumb diff
            thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
            is_frozen = False
            if self._prev_thumb is not None:
                mean_diff = float(np.mean(cv2.absdiff(thumb, self._prev_thumb)))
                if mean_diff > 0.25:
                    self._last_diff_ts = now
                elif (now - self._last_diff_ts) >= self.frozen_threshold_seconds:
                    is_frozen = True
            else:
                self._last_diff_ts = now
            self._prev_thumb = thumb

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = now
                self._frame_seq += 1
                self._error = "Camera video feed appears frozen." if is_frozen else None

            time.sleep(0.005)

    def read_latest(self) -> Tuple[Optional[np.ndarray], float, int, Optional[str]]:
        with self._lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            return frame, self._latest_ts, self._frame_seq, self._error

    def is_open(self) -> bool:
        return self._is_open

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._latest_frame = None
            self._is_open = False
