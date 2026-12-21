"""Multi-view capture ingest: video frame extraction and a synthetic dataset generator."""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from PIL import Image


class CameraIntrinsics(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def to_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float32
        )


class CameraView(BaseModel):
    camera_id: str
    intrinsics: CameraIntrinsics
    viewmat_4x4: list[list[float]]

    def to_viewmat(self) -> np.ndarray:
        return np.asarray(self.viewmat_4x4, dtype=np.float32).reshape(4, 4)


class CapturedFrame(BaseModel):
    frame_idx: int
    timestamp_ms: float
    camera_id: str
    image_relpath: str
    head_pose_deg: tuple[float, float, float]
    head_translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    eye_gaze: tuple[float, float]
    blendshapes: dict[str, float]


class CaptureDatasetMetadata(BaseModel):
    version: int = 1
    cameras: dict[str, CameraView]
    frames: list[CapturedFrame]
    sync_skew_ms: float = 0.0


def look_at_viewmat(yaw_deg: float, distance: float = 0.6) -> np.ndarray:
    """World->camera (OpenCV: +x right, +y down, +z forward) for a camera orbiting +Y at ``yaw_deg``."""
    th = math.radians(yaw_deg)
    c = np.array([distance * math.sin(th), 0.0, distance * math.cos(th)])
    fwd = -c / np.linalg.norm(c)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    rot = np.stack([right, down, fwd])
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = -rot @ c
    return m


def _make_camera(cam_id: str, yaw: float, width: int, height: int, focal_mul: float) -> CameraView:
    f = focal_mul * width
    intr = CameraIntrinsics(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0, width=width, height=height)
    return CameraView(camera_id=cam_id, intrinsics=intr, viewmat_4x4=look_at_viewmat(yaw).tolist())


# --------------------------------------------------------------------------- real video ingest


def _gaze_from_blendshapes(b: dict[str, float]) -> tuple[float, float]:
    def g(k: str) -> float:
        return float(b.get(k, 0.0))

    # Matches client/src/tracking/MediaPipeTracker.ts: Left out=+x, in=-x; Right in=+x, out=-x.
    x = 0.5 * ((g("eyeLookOutLeft") - g("eyeLookInLeft")) + (g("eyeLookInRight") - g("eyeLookOutRight")))
    y = 0.5 * (
        (g("eyeLookUpLeft") - g("eyeLookDownLeft")) + (g("eyeLookUpRight") - g("eyeLookDownRight"))
    )
    return x, y


def _euler_deg_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    r = m[:3, :3]
    r = r / np.maximum(np.linalg.norm(r, axis=0, keepdims=True), 1e-9)
    pitch = math.degrees(math.asin(-max(-1.0, min(1.0, float(r[1, 2])))))
    yaw = math.degrees(math.atan2(float(r[0, 2]), float(r[2, 2])))
    roll = math.degrees(math.atan2(float(r[1, 0]), float(r[1, 1])))
    return pitch, yaw, roll


def mediapipe_matrix_to_world_pose(
    mat_cm: np.ndarray, viewmat: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Convert MediaPipe OpenGL-camera 4x4 face matrix (cm) to world-space (pose_deg, translation_m)."""
    mat_m = np.asarray(mat_cm, dtype=np.float64).reshape(4, 4).copy()
    mat_m[:3, 3] *= 0.01
    # MediaPipe uses OpenGL camera axes (+X right, +Y up, -Z forward); viewmat uses OpenCV (+X right, +Y down, +Z forward).
    f_gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    m_world = np.linalg.inv(np.asarray(viewmat, dtype=np.float64).reshape(4, 4)) @ f_gl_to_cv @ mat_m
    pose_deg = _euler_deg_from_matrix(m_world)
    trans_m = (float(m_world[0, 3]), float(m_world[1, 3]), float(m_world[2, 3]))
    return pose_deg, trans_m


def extract_capture_dataset(
    video_paths: dict[str, Path],
    output_dir: Path,
    target_fps: float = 10.0,
    sync_offsets_ms: dict[str, float] | None = None,
    camera_views: dict[str, CameraView] | None = None,
) -> CaptureDatasetMetadata:
    """Extract synchronized frames, ARKit blendshapes and head pose from 1-2 videos.

    Requires a MediaPipe FaceLandmarker ``.task`` model file whose path is given by the
    ``FACE_DIRECTOR_FACE_LANDMARKER`` environment variable (not downloaded automatically).
    """
    try:
        import cv2  # type: ignore[import-not-found]
        import mediapipe as mp  # type: ignore[import-not-found]
        from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Video ingest needs opencv and mediapipe. Install with: uv sync --extra ingest"
        ) from exc
    if not 1 <= len(video_paths) <= 2:
        raise ValueError("expected 1 or 2 videos")
    model_path = os.environ.get("FACE_DIRECTOR_FACE_LANDMARKER")
    if not model_path or not Path(model_path).is_file():
        raise RuntimeError(
            "Set FACE_DIRECTOR_FACE_LANDMARKER to a face_landmarker.task model file path"
        )
    output_dir = Path(output_dir)
    offsets = sync_offsets_ms or {}
    caps = {cid: cv2.VideoCapture(str(p)) for cid, p in video_paths.items()}
    for cid, cap in caps.items():
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video for camera {cid}")
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
    durations = []
    for cid, cap in caps.items():
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        durations.append(n / fps * 1000.0 - offsets.get(cid, 0.0))
    total_ms = min(durations)
    step = 1000.0 / target_fps
    if camera_views is not None:
        missing = [cid for cid in video_paths if cid not in camera_views]
        if missing:
            raise ValueError(f"missing camera_views entries for cameras: {missing}")
        cameras: dict[str, CameraView] = {cid: camera_views[cid] for cid in video_paths}
    else:
        warnings.warn(
            "camera_views not provided; falling back to uncalibrated default 0/45 deg extrinsics and f=width intrinsics",
            UserWarning,
            stacklevel=2,
        )
        cameras = {}
    frames: list[CapturedFrame] = []
    skew = 0.0
    yaws = {cid: (0.0 if i == 0 else 45.0) for i, cid in enumerate(video_paths)}
    for cid in video_paths:
        (output_dir / "images" / cid).mkdir(parents=True, exist_ok=True)
    t, idx = 0.0, 0
    while t < total_ms:
        for cid, cap in caps.items():
            target_ms = t + offsets.get(cid, 0.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
            # Read frame timestamp before cap.read() so skew is not shifted by +1 frame.
            actual = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            ok, bgr = cap.read()
            if not ok:
                continue
            skew = max(skew, abs(actual - target_ms))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if cid not in cameras:
                cameras[cid] = _make_camera(cid, yaws[cid], w, h, 1.0)
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.face_blendshapes:
                continue
            bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            if res.facial_transformation_matrixes:
                mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
                pose, trans = mediapipe_matrix_to_world_pose(mat, cameras[cid].to_viewmat())
            else:
                pose = (0.0, 0.0, 0.0)
                trans = (0.0, 0.0, 0.0)
            rel = f"images/{cid}/{idx:06d}.png"
            Image.fromarray(rgb).save(output_dir / rel)
            frames.append(
                CapturedFrame(
                    frame_idx=idx,
                    timestamp_ms=t,
                    camera_id=cid,
                    image_relpath=rel,
                    head_pose_deg=pose,
                    head_translation=trans,
                    eye_gaze=_gaze_from_blendshapes(bs),
                    blendshapes=bs,
                )
            )
        t += step
        idx += 1
    for cap in caps.values():
        cap.release()
    landmarker.close()
    meta = CaptureDatasetMetadata(cameras=cameras, frames=frames, sync_skew_ms=skew)
    (output_dir / "dataset.json").write_text(meta.model_dump_json(indent=2))
    return meta


# --------------------------------------------------------------------------- synthetic

def _render_points(
    pts: np.ndarray, shade: np.ndarray, viewmat: np.ndarray, k: np.ndarray, w: int, h: int
) -> np.ndarray:
    cam = pts @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = cam[:, 2]
    ok = z > 1e-3
    uv = cam[:, :2] / np.where(ok, z, 1.0)[:, None]
    px = np.round(uv[:, 0] * k[0, 0] + k[0, 2]).astype(int)
    py = np.round(uv[:, 1] * k[1, 1] + k[1, 2]).astype(int)
    img = np.zeros((h, w, 3), dtype=np.float32)
    depth = np.full((h, w), np.inf, dtype=np.float32)
    skin = np.array([0.85, 0.65, 0.55], dtype=np.float32)
    order = np.argsort(-z)  # far first; near overwrites
    for i in order:
        if not ok[i]:
            continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x, y = px[i] + dx, py[i] + dy
                if 0 <= x < w and 0 <= y < h and z[i] <= depth[y, x]:
                    depth[y, x] = z[i]
                    img[y, x] = skin * shade[i]
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def generate_synthetic_capture_dataset(
    output_dir: Path,
    num_frames: int = 4,
    width: int = 48,
    height: int = 48,
    mesh: Any | None = None,
    camera_resolutions: dict[str, tuple[int, int]] | None = None,
) -> CaptureDatasetMetadata:
    import torch

    from ..rig import create_synthetic_head_mesh, deform_mesh, map_mediapipe_to_ict

    output_dir = Path(output_dir)
    if mesh is None:
        mesh = create_synthetic_head_mesh()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    res_map = camera_resolutions or {}
    w_front, h_front = res_map.get("front", (width, height))
    w_side, h_side = res_map.get("side45", (width, height))
    cameras = {
        "front": _make_camera("front", 0.0, w_front, h_front, 2.0),
        "side45": _make_camera("side45", 45.0, w_side, h_side, 2.0),
    }
    for cid in cameras:
        (output_dir / "images" / cid).mkdir(parents=True, exist_ok=True)
    frames: list[CapturedFrame] = []
    light = np.array([0.3, 0.4, 0.86])
    light /= np.linalg.norm(light)
    for i in range(num_frames):
        ph = 2.0 * math.pi * i / max(num_frames, 1)
        jaw = float(0.5 + 0.5 * math.sin(ph))
        smile = float(0.5 + 0.5 * math.cos(ph))
        pose = (5.0 * math.sin(ph), 8.0 * math.cos(ph), 0.0)
        bs = {"jawOpen": jaw, "mouthSmileLeft": smile, "mouthSmileRight": smile}
        with torch.no_grad():
            verts = deform_mesh(mesh, ict_weights=map_mediapipe_to_ict(bs), head_pose_deg=pose)
        v = verts.detach().cpu().numpy().astype(np.float64)
        tri = v[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        cent = tri.mean(axis=1)
        # orient normals outward from the head center
        nrm *= np.where(np.sum(nrm * (cent - v.mean(0)), axis=1, keepdims=True) < 0, -1.0, 1.0)
        pts = np.concatenate([v, cent], axis=0)
        # vertex shade from averaged face normals
        vn = np.zeros_like(v)
        for c in range(3):
            np.add.at(vn, faces[:, c], nrm)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        shade = np.concatenate([vn @ light, nrm @ light]).clip(0.0, 1.0) * 0.7 + 0.3
        for cid, cam in cameras.items():
            cw, ch = cam.intrinsics.width, cam.intrinsics.height
            img = _render_points(pts, shade, cam.to_viewmat(), cam.intrinsics.to_matrix(), cw, ch)
            rel = f"images/{cid}/{i:06d}.png"
            Image.fromarray(img).save(output_dir / rel)
            frames.append(
                CapturedFrame(
                    frame_idx=i,
                    timestamp_ms=i * 100.0,
                    camera_id=cid,
                    image_relpath=rel,
                    head_pose_deg=pose,
                    eye_gaze=(0.0, 0.0),
                    blendshapes=bs,
                )
            )
    meta = CaptureDatasetMetadata(cameras=cameras, frames=frames, sync_skew_ms=0.0)
    (output_dir / "dataset.json").write_text(meta.model_dump_json(indent=2))
    return meta


def load_capture_dataset(dataset_dir: Path) -> CaptureDatasetMetadata:
    return CaptureDatasetMetadata.model_validate(
        json.loads((Path(dataset_dir) / "dataset.json").read_text())
    )
