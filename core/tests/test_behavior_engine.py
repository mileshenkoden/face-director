import pytest

from face_director_core.behavior_engine import PRESETS, BehaviorEngine
from face_director_core.protocol import (
    EyeGaze,
    HeadPose,
    PoseOverrideMode as M,
    TimelineKeyframe,
    TimelineScript,
)

SWAY_TOL = 1.0  # sway is +/-0.8 deg


def run(e, start, ms, dt=33.0):
    t, f = start, None
    while t < start + ms:
        t += dt
        f = e.step(t)
    return f, t


@pytest.mark.parametrize("mode", list(PRESETS))
def test_preset_modes_converge(mode):
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(mode)
    f, _ = run(e, 0.0, 3000)
    p, y, r, gx, gy = PRESETS[mode]
    assert f.mode == mode
    assert f.head_pose.pitch_deg == pytest.approx(p, abs=SWAY_TOL)
    assert f.head_pose.yaw_deg == pytest.approx(y, abs=SWAY_TOL)
    assert f.head_pose.roll_deg == pytest.approx(r, abs=0.1)
    assert f.eye_gaze.x == pytest.approx(gx, abs=0.02)
    assert f.eye_gaze.y == pytest.approx(gy, abs=0.02)


def test_live_passthrough_follows_live_smoothly():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.LIVE_PASSTHROUGH)
    e.update_tracking(HeadPose(pitch_deg=10, yaw_deg=-12, roll_deg=3), EyeGaze(x=0.4, y=-0.2))
    f1 = e.step(33.0)
    assert 0 < f1.head_pose.pitch_deg < 5  # eased, not snapped
    f, _ = run(e, 33.0, 3000)
    assert f.head_pose.pitch_deg == pytest.approx(10, abs=SWAY_TOL)
    assert f.head_pose.yaw_deg == pytest.approx(-12, abs=SWAY_TOL)
    assert f.eye_gaze.x == pytest.approx(0.4, abs=0.02)


def test_script_mode_runs():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.SCRIPT)
    assert e.step(33.0).mode == M.SCRIPT


def test_no_snap_transition():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.LOOK_DOWN)
    prev, t = 0.0, 0.0
    for _ in range(10):
        t += 33.0
        f = e.step(t)
        assert abs(f.head_pose.pitch_deg - prev) < 4.0  # small per-frame delta
        prev = f.head_pose.pitch_deg
    assert -22 < prev < -3


def test_mouth_blendshape_preserved_in_override():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.LOOK_DOWN)
    e.update_tracking(blendshapes={"jawOpen": 0.63, "mouthSmileLeft": 0.4, "browInnerUp": 0.2})
    f, _ = run(e, 0.0, 1000)
    assert f.blendshapes["jawOpen"] == 0.63
    assert f.blendshapes["mouthSmileLeft"] == 0.4
    assert f.blendshapes["browInnerUp"] == 0.2
    assert f.head_pose.pitch_deg < -10  # pose follows override, not live


def test_auto_blink_pulse_and_max_merge():
    e = BehaviorEngine()
    peaks, t = [], 0.0
    for _ in range(600):  # 6 s @ 10 ms
        t += 10.0
        peaks.append(e.step(t).blendshapes["eyeBlinkLeft"])
    assert max(peaks) > 0.95
    assert min(peaks) == 0.0
    # live blink above the auto value wins
    e2 = BehaviorEngine()
    e2.update_tracking(blendshapes={"eyeBlinkLeft": 0.9})
    assert e2.step(0.0).blendshapes["eyeBlinkLeft"] == 0.9


def test_idle_sway_is_subtle():
    e = BehaviorEngine()
    t, pitches = 0.0, []
    for _ in range(600):
        t += 33.0
        pitches.append(e.step(t).head_pose.pitch_deg)
    assert max(pitches) > 0.3
    assert all(abs(p) <= 0.81 for p in pitches)


def test_script_keyframes_and_loop():
    s = TimelineScript(
        name="t",
        loop=True,
        keyframes=[
            TimelineKeyframe(duration_ms=1000, mode=M.LOOK_DOWN),
            TimelineKeyframe(duration_ms=1000, mode=M.LOOK_RIGHT),
        ],
    )
    e = BehaviorEngine()
    e.step(0.0)
    e.set_script(s)
    assert e.mode == M.SCRIPT
    f, t = run(e, 0.0, 950, dt=10.0)
    assert e.current_keyframe().mode == M.LOOK_DOWN
    assert f.head_pose.pitch_deg < -15
    f, t = run(e, t, 1000, dt=10.0)
    assert e.current_keyframe().mode == M.LOOK_RIGHT
    assert f.head_pose.yaw_deg > 15
    f, t = run(e, t, 1000, dt=10.0)  # looped back
    assert e.current_keyframe().mode == M.LOOK_DOWN


def test_script_no_loop_holds_last():
    s = TimelineScript(
        name="t",
        loop=False,
        keyframes=[
            TimelineKeyframe(duration_ms=200, mode=M.LOOK_UP),
            TimelineKeyframe(duration_ms=200, mode=M.LOOK_LEFT),
        ],
    )
    e = BehaviorEngine()
    e.step(0.0)
    e.set_script(s)
    run(e, 0.0, 5000)
    assert e.current_keyframe().mode == M.LOOK_LEFT


def test_paused_freezes_pose_and_script():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.LOOK_DOWN)
    f1, t = run(e, 0.0, 200)
    e.set_paused(True)
    f2, t = run(e, t, 2000)
    assert f2.paused
    assert f2.head_pose == f1.head_pose
    assert f2.eye_gaze == f1.eye_gaze
    e.set_paused(False)
    f3, _ = run(e, t, 1000)
    assert f3.head_pose.pitch_deg < f1.head_pose.pitch_deg - 3  # resumes


def test_paused_freezes_script_progress():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.SCRIPT)
    _, t = run(e, 0.0, 1000)
    e.set_paused(True)
    run(e, t, 20000)
    assert e.current_keyframe().mode == M.EYE_CONTACT  # still in first 4 s


def test_custom_pose_override():
    e = BehaviorEngine()
    e.step(0.0)
    e.set_mode(M.LOOK_DOWN, head_pose=HeadPose(pitch_deg=-10), eye_gaze=EyeGaze(x=2.0, y=0))
    f, _ = run(e, 0.0, 3000)
    assert f.head_pose.pitch_deg == pytest.approx(-10, abs=SWAY_TOL)
    assert f.eye_gaze.x == pytest.approx(1.0, abs=0.02)  # clamped
