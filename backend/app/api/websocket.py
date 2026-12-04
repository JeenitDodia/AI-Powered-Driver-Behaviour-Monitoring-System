"""WebSocket endpoint streaming real-time monitoring telemetry, alerts, and calibration state."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.core.monitoring_engine import get_monitoring_engine

router = APIRouter()


@router.websocket("/ws/monitoring")
async def ws_monitoring(websocket: WebSocket) -> None:
    await websocket.accept()
    engine = get_monitoring_engine()
    try:
        while True:
            payload = engine.get_telemetry()
            await websocket.send_json(payload)
            await asyncio.sleep(0.2 if engine.is_active() else 1.0)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass
