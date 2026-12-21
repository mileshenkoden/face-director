"""MediaPipe ARKit-52 -> ICT-FaceKit expression mapping, mesh loading and deformation.

Original code (no FLAME / SMPL-X / InsightFace). Coordinates: right-handed, Y-up, +Z forward, meters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

# Exactly matches client/src/tracking/MediaPipeTracker.ts ARKIT_BLENDSHAPES (incl. tongueOut).
MEDIAPIPE_ARKIT_52: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)

# Matches trainer/assets/ict_facekit/vertex_indices.json "expressions".
ICT_EXPRESSION_53: tuple[str, ...] = (
    "browDown_L", "browDown_R", "browInnerUp_L", "browInnerUp_R", "browOuterUp_L", "browOuterUp_R",
    "cheekPuff_L", "cheekPuff_R", "cheekSquint_L", "cheekSquint_R",
    "eyeBlink_L", "eyeBlink_R", "eyeLookDown_L", "eyeLookDown_R",
    "eyeLookIn_L", "eyeLookIn_R", "eyeLookOut_L", "eyeLookOut_R",
    "eyeLookUp_L", "eyeLookUp_R", "eyeSquint_L", "eyeSquint_R", "eyeWide_L", "eyeWide_R",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimple_L", "mouthDimple_R", "mouthFrown_L", "mouthFrown_R",
    "mouthFunnel", "mouthLeft", "mouthLowerDown_L", "mouthLowerDown_R",
    "mouthPress_L", "mouthPress_R", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmile_L", "mouthSmile_R", "mouthStretch_L", "mouthStretch_R",
    "mouthUpperUp_L", "mouthUpperUp_R", "noseSneer_L", "noseSneer_R",
)


def _build_map() -> dict[str, tuple[str, ...]]:
    m: dict[str, tuple[str, ...]] = {}
    for name in MEDIAPIPE_ARKIT_52:
        if name == "tongueOut":
            continue
        if name in ICT_EXPRESSION_53:  # jawLeft/jawRight/mouthLeft/mouthRight keep their names
            m[name] = (name,)
        elif name in ("browInnerUp", "cheekPuff"):
            m[name] = (name + "_L", name + "_R")
        elif name.endswith("Left"):
            m[name] = (name[:-4] + "_L",)
        elif name.endswith("Right"):
            m[name] = (name[:-5] + "_R",)
        else:
            m[name] = (name,)
    return m


MEDIAPIPE_TO_ICT_MAP: dict[str, tuple[str, ...]] = _build_map()


def map_mediapipe_to_ict(blendshapes: Mapping[str, float]) -> dict[str, float]:
    """Map MediaPipe blendshape scores to all 53 ICT expression weights, clamped to [0, 1]."""
    out = {k: 0.0 for k in ICT_EXPRESSION_53}
    for mp_name, targets in MEDIAPIPE_TO_ICT_MAP.items():
        v = blendshapes.get(mp_name)
        if v is None:
            continue
        v = float(v)
        if not math.isfinite(v):
            v = 0.0
        v = min(1.0, max(0.0, v))
        for t in targets:
            out[t] = v
    return out


def map_mediapipe_to_ict_vector(blendshapes: Mapping[str, float]) -> np.ndarray:
    d = map_mediapipe_to_ict(blendshapes)
    return np.asarray([d[k] for k in ICT_EXPRESSION_53], dtype=np.float32)


@dataclass
class ICTFaceMesh:
    neutral_vertices: np.ndarray  # [V, 3] float32, meters
    faces: np.ndarray  # [F, 3] int64
    expression_names: list[str]
    expression_deltas: np.ndarray  # [E, V, 3] float32, meters


def _parse_obj(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    verts: list[tuple[float, float, float]] = []
    polys: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                polys.append(idx)
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3), polys


def _triangulate(polys: list[list[int]]) -> np.ndarray:
    tris: list[tuple[int, int, int]] = []
    for p in polys:
        for k in range(1, len(p) - 1):  # fan: (v0, vk, vk+1); quad -> (0,1,2),(0,2,3)
            tris.append((p[0], p[k], p[k + 1]))
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def load_ict_facekit_mesh(
    assets_dir: Path,
    scale_to_meters: float = 0.01,
    expressions: Sequence[str] | None = None,
) -> ICTFaceMesh:
    """Load ICT-FaceKit neutral mesh + available expression OBJs, preserving vertex indices."""
    assets_dir = Path(assets_dir)
    v_neutral, polys = _parse_obj(assets_dir / "generic_neutral_mesh.obj")
    faces = _triangulate(polys)
    names = list(expressions) if expressions is not None else list(ICT_EXPRESSION_53)
    kept: list[str] = []
    deltas: list[np.ndarray] = []
    for name in names:
        p = assets_dir / f"{name}.obj"
        if not p.is_file():
            continue
        v_expr, _ = _parse_obj(p)
        if v_expr.shape != v_neutral.shape:
            raise ValueError(f"{p.name}: vertex count {v_expr.shape[0]} != neutral {v_neutral.shape[0]}")
        deltas.append(((v_expr - v_neutral) * scale_to_meters).astype(np.float32))
        kept.append(name)
    nv = v_neutral.shape[0]
    return ICTFaceMesh(
        neutral_vertices=(v_neutral * scale_to_meters).astype(np.float32),
        faces=faces,
        expression_names=kept,
        expression_deltas=np.stack(deltas).astype(np.float32) if deltas else np.zeros((0, nv, 3), np.float32),
    )


def create_synthetic_head_mesh(num_lat: int = 8, num_lon: int = 12, radius: float = 0.12) -> ICTFaceMesh:
    """Deterministic UV-sphere head (+Z forward) with 5 synthetic expression deltas."""
    verts = [(0.0, radius, 0.0)]
    for i in range(1, num_lat):
        theta = math.pi * i / num_lat
        y = radius * math.cos(theta)
        r = radius * math.sin(theta)
        for j in range(num_lon):
            phi = 2.0 * math.pi * j / num_lon
            verts.append((r * math.sin(phi), y, r * math.cos(phi)))
    verts.append((0.0, -radius, 0.0))
    v = np.asarray(verts, dtype=np.float32)
    south = len(verts) - 1

    def ring(i: int, j: int) -> int:
        return 1 + (i - 1) * num_lon + (j % num_lon)

    faces: list[tuple[int, int, int]] = []
    for j in range(num_lon):
        faces.append((0, ring(1, j + 1), ring(1, j)))
    for i in range(1, num_lat - 1):
        for j in range(num_lon):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)
            faces.append((a, b, c))
            faces.append((a, c, d))
    for j in range(num_lon):
        faces.append((south, ring(num_lat - 1, j), ring(num_lat - 1, j + 1)))
    f = np.asarray(faces, dtype=np.int64)

    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    front = np.clip(z / radius, 0.0, 1.0)

    def region(mask: np.ndarray, d: tuple[float, float, float]) -> np.ndarray:
        out = np.zeros_like(v)
        out[mask] = np.asarray(d, np.float32) * front[mask, None]
        return out

    r = radius
    deltas = {
        "jawOpen": region(y < -0.3 * r, (0.0, -0.3 * r, 0.0)),
        "eyeBlink_L": region((x > 0.0) & (y > 0.1 * r) & (y < 0.6 * r), (0.0, -0.1 * r, 0.0)),
        "eyeBlink_R": region((x < 0.0) & (y > 0.1 * r) & (y < 0.6 * r), (0.0, -0.1 * r, 0.0)),
        "mouthSmile_L": region((x > 0.0) & (y < 0.0) & (y > -0.5 * r), (0.1 * r, 0.1 * r, 0.0)),
        "mouthSmile_R": region((x < 0.0) & (y < 0.0) & (y > -0.5 * r), (-0.1 * r, 0.1 * r, 0.0)),
    }
    names = list(deltas.keys())
    return ICTFaceMesh(v, f, names, np.stack([deltas[n] for n in names]).astype(np.float32))


def _euler_yxz_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """R = Ry(yaw) @ Rx(pitch) @ Rz(roll) (YXZ order, as in MediaPipeTracker.matrixToHeadPose)."""
    p, y, r = (math.radians(a) for a in (pitch_deg, yaw_deg, roll_deg))
    cx, sx, cy, sy, cz, sz = math.cos(p), math.sin(p), math.cos(y), math.sin(y), math.cos(r), math.sin(r)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return ry @ rx @ rz


def deform_mesh(
    mesh: ICTFaceMesh,
    ict_weights: Mapping[str, float] | np.ndarray | torch.Tensor | None = None,
    head_pose_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Apply expression deltas, then YXZ head rotation (pitch, yaw, roll deg) and translation."""
    E = len(mesh.expression_names)
    w = np.zeros(E, dtype=np.float32)
    if ict_weights is not None:
        if isinstance(ict_weights, Mapping):
            for i, n in enumerate(mesh.expression_names):
                w[i] = float(ict_weights.get(n, 0.0))
        else:
            arr = ict_weights.detach().cpu().numpy() if isinstance(ict_weights, torch.Tensor) else np.asarray(ict_weights)
            arr = arr.astype(np.float32).reshape(-1)
            if arr.shape[0] == len(ICT_EXPRESSION_53):
                lut = {n: float(arr[i]) for i, n in enumerate(ICT_EXPRESSION_53)}
                for i, n in enumerate(mesh.expression_names):
                    w[i] = lut.get(n, 0.0)
            elif arr.shape[0] == E:
                w[:] = arr
            else:
                raise ValueError(f"ict_weights length {arr.shape[0]} matches neither 53 nor {E}")
    v = mesh.neutral_vertices.astype(np.float32)
    if E:
        v = v + np.tensordot(w, mesh.expression_deltas, axes=(0, 0)).astype(np.float32)
    R = _euler_yxz_matrix(*head_pose_deg).astype(np.float32)
    v = v @ R.T + np.asarray(translation, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(device)


def solve_eye_gaze_rotations(
    eye_gaze_x: float,
    eye_gaze_y: float,
    max_yaw_deg: float = 28.0,
    max_pitch_deg: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (R_left, R_right) eye rotations. +x gaze looks toward +X, +y gaze looks up (+Y)."""
    gx = min(1.0, max(-1.0, float(eye_gaze_x)))
    gy = min(1.0, max(-1.0, float(eye_gaze_y)))
    yaw = math.radians(gx * max_yaw_deg)
    pitch = math.radians(gy * max_pitch_deg)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    # Rx(-pitch): rotating +Z forward by this tilts the gaze upward (+Y).
    rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]], dtype=np.float64)
    R = (ry @ rx).astype(np.float32)
    return R.copy(), R.copy()
