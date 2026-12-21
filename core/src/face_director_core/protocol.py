"""Shared wire contract (pydantic v2)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PoseOverrideMode(str, Enum):
    EYE_CONTACT = "EYE_CONTACT"
    LOOK_DOWN = "LOOK_DOWN"
    LOOK_UP = "LOOK_UP"
    LOOK_LEFT = "LOOK_LEFT"
    LOOK_RIGHT = "LOOK_RIGHT"
    SCRIPT = "SCRIPT"
    LIVE_PASSTHROUGH = "LIVE_PASSTHROUGH"


class HeadPose(BaseModel):
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0


class EyeGaze(BaseModel):
    x: float = 0.0
    y: float = 0.0

    @field_validator("x", "y")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(-1.0, min(1.0, v))


class TimelineKeyframe(BaseModel):
    duration_ms: int = Field(gt=0)
    mode: PoseOverrideMode
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    label: str = ""


class TimelineScript(BaseModel):
    name: str
    loop: bool = True
    keyframes: list[TimelineKeyframe]


class ViewerInfo(BaseModel):
    client_id: str
    cam_id: str
    role: str


class FaceStateFrame(BaseModel):
    type: Literal["state_frame"] = "state_frame"
    seq: int
    server_ts_ms: float
    mode: PoseOverrideMode
    paused: bool
    head_pose: HeadPose
    eye_gaze: EyeGaze
    blendshapes: dict[str, float]
    viewers: list[ViewerInfo]


class CommandRequest(BaseModel):
    """POST /api/command body: mode + optional custom pose/gaze (+ pause)."""

    mode: PoseOverrideMode
    head_pose: HeadPose | None = None
    eye_gaze: EyeGaze | None = None
    paused: bool | None = None
