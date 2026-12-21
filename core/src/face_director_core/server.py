"""FastAPI app: REST + WebSocket state bus broadcasting state_frame at 30 Hz."""

from __future__ import annotations

import asyncio
import contextlib
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from .behavior_engine import BehaviorEngine
from .protocol import (
    CommandRequest,
    EyeGaze,
    FaceStateFrame,
    HeadPose,
    PoseOverrideMode,
    TimelineScript,
    ViewerInfo,
)

TICK_HZ = 30.0


def _now_ms() -> float:
    return time.time() * 1000.0


class Hub:
    def __init__(self) -> None:
        self.engine = BehaviorEngine()
        self.clients: dict[WebSocket, ViewerInfo | None] = {}
        self.latest: FaceStateFrame = self.engine.step(_now_ms())

    @property
    def viewers(self) -> list[ViewerInfo]:
        return [v for v in self.clients.values() if v is not None]

    def tick(self) -> FaceStateFrame:
        self.latest = self.engine.step(_now_ms(), self.viewers)
        return self.latest

    async def _send_one(self, ws: WebSocket, payload: dict) -> None:
        try:
            await asyncio.wait_for(ws.send_json(payload), timeout=0.15)
        except Exception:
            self.clients.pop(ws, None)

    async def broadcast(self) -> None:
        payload = self.tick().model_dump(mode="json")
        sockets = list(self.clients)
        if sockets:
            await asyncio.gather(*(self._send_one(ws, payload) for ws in sockets))

    async def run(self) -> None:
        period = 1.0 / TICK_HZ
        while True:
            await self.broadcast()
            await asyncio.sleep(period)

    def apply_message(self, ws: WebSocket, msg: dict) -> None:
        kind = msg.get("type")
        e = self.engine
        if kind == "hello":
            self.clients[ws] = ViewerInfo(
                client_id=str(msg.get("client_id", "")),
                cam_id=str(msg.get("cam_id", "")),
                role=str(msg.get("role", "viewer")),
            )
        elif kind == "tracking_input":
            e.update_tracking(
                HeadPose(**msg["head_pose"]) if msg.get("head_pose") else None,
                EyeGaze(**msg["eye_gaze"]) if msg.get("eye_gaze") else None,
                msg.get("blendshapes"),
            )
        elif kind == "set_mode":
            raw_pose = msg.get("custom_pose") or msg.get("head_pose")
            raw_gaze = msg.get("custom_gaze") or msg.get("eye_gaze")
            e.set_mode(
                PoseOverrideMode(msg["mode"]),
                HeadPose(**raw_pose) if raw_pose else None,
                EyeGaze(**raw_gaze) if raw_gaze else None,
            )
        elif kind == "set_script":
            e.set_script(TimelineScript(**msg["script"]))
        elif kind == "set_paused":
            e.set_paused(bool(msg.get("paused", False)))


def create_app() -> FastAPI:
    hub = Hub()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(hub.run())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="face-director core", lifespan=lifespan)
    app.state.hub = hub
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "mode": hub.engine.mode.value,
            "paused": hub.engine.paused,
            "viewers_count": len(hub.viewers),
            "server_ts_ms": _now_ms(),
        }

    @app.get("/api/state", response_model=FaceStateFrame)
    async def state() -> FaceStateFrame:
        return hub.latest

    @app.post("/api/command", response_model=FaceStateFrame)
    async def command(cmd: CommandRequest) -> FaceStateFrame:
        hub.engine.set_mode(cmd.mode, cmd.head_pose, cmd.eye_gaze)
        if cmd.paused is not None:
            hub.engine.set_paused(cmd.paused)
        return hub.tick()

    @app.post("/api/script", response_model=FaceStateFrame)
    async def script(s: TimelineScript) -> FaceStateFrame:
        hub.engine.set_script(s)
        return hub.tick()

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        hub.clients[ws] = None
        try:
            while True:
                msg = await ws.receive_json()
                if not isinstance(msg, dict):
                    continue
                if msg.get("type") == "clock_ping":
                    rx = _now_ms()
                    await ws.send_json(
                        {
                            "type": "clock_pong",
                            "client_ts_ms": msg.get("client_ts_ms"),
                            "server_rx_ms": rx,
                            "server_tx_ms": _now_ms(),
                        }
                    )
                    continue
                try:
                    hub.apply_message(ws, msg)
                except (ValidationError, KeyError, ValueError, TypeError):
                    await ws.send_json({"type": "error", "message": "invalid message"})
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.pop(ws, None)

    return app


app = create_app()
