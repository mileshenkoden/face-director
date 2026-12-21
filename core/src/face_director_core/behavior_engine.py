"""Pure deterministic behavior engine. Time is injected via ``step(now_ms)``."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable

from .protocol import (
    EyeGaze,
    FaceStateFrame,
    HeadPose,
    PoseOverrideMode as M,
    TimelineKeyframe,
    TimelineScript,
    ViewerInfo,
)

# (pitch, yaw, roll, gaze_x, gaze_y)
Pose = tuple[float, float, float, float, float]

PRESETS: dict[M, Pose] = {
    M.EYE_CONTACT: (0.0, 0.0, 0.0, 0.0, 0.0),
    M.LOOK_DOWN: (-22.0, 0.0, 0.0, 0.0, -0.75),
    M.LOOK_UP: (16.0, 0.0, 0.0, 0.0, 0.6),
    M.LOOK_LEFT: (0.0, -26.0, -2.0, -0.7, 0.0),
    M.LOOK_RIGHT: (0.0, 26.0, 2.0, 0.7, 0.0),
}
ZERO: Pose = (0.0, 0.0, 0.0, 0.0, 0.0)

TAU_MS = 180.0  # easing time constant
SWAY_DEG = 0.8
BLINK_MS = 140.0
BLINK_KEYS = ("eyeBlinkLeft", "eyeBlinkRight")


def default_script() -> TimelineScript:
    def kf(sec: int, mode: M) -> TimelineKeyframe:
        return TimelineKeyframe(duration_ms=sec * 1000, mode=mode, label=mode.value)

    return TimelineScript(
        name="demo",
        loop=True,
        keyframes=[
            kf(4, M.EYE_CONTACT),
            kf(4, M.LOOK_DOWN),
            kf(3, M.LOOK_RIGHT),
            kf(3, M.LOOK_LEFT),
        ],
    )


def _clamp1(v: float) -> float:
    return max(-1.0, min(1.0, v))


class BehaviorEngine:
    def __init__(self, seed: int = 0) -> None:
        self.mode: M = M.EYE_CONTACT
        self.paused = False
        self.script: TimelineScript = default_script()
        self._rng = random.Random(seed)
        self._custom: Pose | None = None
        self._cur: Pose = ZERO
        self._live_pose: Pose = ZERO
        self._live_blend: dict[str, float] = {}
        self._last_ms: float | None = None
        self._t = 0.0  # engine time (frozen while paused)
        self._script_t = 0.0
        self._seq = 0
        self._next_blink = self._interval()
        self._blink_start: float | None = None

    # ---- control -------------------------------------------------------
    def set_mode(
        self,
        mode: M,
        head_pose: HeadPose | None = None,
        eye_gaze: EyeGaze | None = None,
    ) -> None:
        if mode != self.mode or mode == M.SCRIPT:
            self._script_t = 0.0
        self.mode = mode
        if head_pose is None and eye_gaze is None:
            self._custom = None
        else:
            base = PRESETS.get(mode, ZERO)
            hp = head_pose or HeadPose(pitch_deg=base[0], yaw_deg=base[1], roll_deg=base[2])
            eg = eye_gaze or EyeGaze(x=base[3], y=base[4])
            self._custom = (hp.pitch_deg, hp.yaw_deg, hp.roll_deg, eg.x, eg.y)

    def set_script(self, script: TimelineScript, activate: bool = True) -> None:
        self.script = script
        self._script_t = 0.0
        if activate:
            self.mode = M.SCRIPT
            self._custom = None

    def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def update_tracking(
        self,
        head_pose: HeadPose | None = None,
        eye_gaze: EyeGaze | None = None,
        blendshapes: dict[str, float] | None = None,
    ) -> None:
        p = self._live_pose
        if head_pose is not None:
            p = (head_pose.pitch_deg, head_pose.yaw_deg, head_pose.roll_deg, p[3], p[4])
        if eye_gaze is not None:
            p = (p[0], p[1], p[2], eye_gaze.x, eye_gaze.y)
        self._live_pose = p
        if blendshapes is not None:
            self._live_blend = dict(blendshapes)

    # ---- internals -----------------------------------------------------
    def _interval(self) -> float:
        return self._rng.uniform(3500.0, 4500.0)

    def _keyframe_at(self, t: float) -> TimelineKeyframe | None:
        kfs = self.script.keyframes
        total = sum(k.duration_ms for k in kfs)
        if not kfs or total <= 0:
            return None
        if self.script.loop:
            t %= total
        elif t >= total:
            return kfs[-1]
        for k in kfs:
            if t < k.duration_ms:
                return k
            t -= k.duration_ms
        return kfs[-1]

    @staticmethod
    def _kf_pose(k: TimelineKeyframe) -> Pose:
        b = PRESETS.get(k.mode, ZERO)
        return (
            b[0] + k.pitch_deg,
            b[1] + k.yaw_deg,
            b[2] + k.roll_deg,
            _clamp1(b[3] + k.gaze_x),
            _clamp1(b[4] + k.gaze_y),
        )

    def current_keyframe(self) -> TimelineKeyframe | None:
        return self._keyframe_at(self._script_t) if self.mode == M.SCRIPT else None

    def _target(self) -> Pose:
        if self.mode == M.LIVE_PASSTHROUGH:
            return self._live_pose
        if self.mode == M.SCRIPT:
            k = self._keyframe_at(self._script_t)
            if k is None:
                return ZERO
            return self._live_pose if k.mode == M.LIVE_PASSTHROUGH else self._kf_pose(k)
        return self._custom or PRESETS.get(self.mode, ZERO)

    def _auto_blink(self) -> float:
        t = self._t
        if self._blink_start is None and t >= self._next_blink:
            self._blink_start = self._next_blink
        if self._blink_start is None:
            return 0.0
        phase = (t - self._blink_start) / BLINK_MS
        if phase >= 1.0:
            self._blink_start = None
            self._next_blink = t + self._interval()
            return 0.0
        return math.sin(math.pi * phase)

    # ---- tick ----------------------------------------------------------
    def step(self, now_ms: float, viewers: Iterable[ViewerInfo] = ()) -> FaceStateFrame:
        dt = 0.0 if self._last_ms is None else max(0.0, now_ms - self._last_ms)
        self._last_ms = now_ms
        if self.paused:
            dt = 0.0
        self._t += dt
        if self.mode == M.SCRIPT:
            self._script_t += dt

        alpha = 1.0 - math.exp(-dt / TAU_MS)
        tgt = self._target()
        self._cur = tuple(c + (g - c) * alpha for c, g in zip(self._cur, tgt))  # type: ignore[assignment]

        sway_p = SWAY_DEG * math.sin(2 * math.pi * self._t / 4300.0)
        sway_y = SWAY_DEG * math.sin(2 * math.pi * self._t / 6100.0 + 1.0)
        pitch, yaw, roll, gx, gy = self._cur

        blend = dict(self._live_blend)
        auto = self._auto_blink()
        for key in BLINK_KEYS:
            blend[key] = max(blend.get(key, 0.0), auto)

        self._seq += 1
        return FaceStateFrame(
            seq=self._seq,
            server_ts_ms=now_ms,
            mode=self.mode,
            paused=self.paused,
            head_pose=HeadPose(pitch_deg=pitch + sway_p, yaw_deg=yaw + sway_y, roll_deg=roll),
            eye_gaze=EyeGaze(x=gx, y=gy),
            blendshapes=blend,
            viewers=list(viewers),
        )
