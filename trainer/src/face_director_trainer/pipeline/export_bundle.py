"""Export an avatar bundle: ``avatar.spz`` + ``rig.bin`` + ``manifest.json``."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..rig import MEDIAPIPE_TO_ICT_MAP
from .spz_codec import SpzCloud, write_spz_v3

RIG_MAGIC = b"FDRG"
RIG_VERSION = 1
RIG_HEADER_SIZE = 24

# (name, dtype, shape-builder) in on-disk order
_SECTIONS = (
    ("neutral_vertices", "<f4"),
    ("faces", "<u4"),
    ("tri_idx", "<u4"),
    ("bary_weights", "<f4"),
    ("local_offset", "<f4"),
    ("local_rot_wxyz", "<f4"),
    ("local_log_scale", "<f4"),
    ("rest_tri_scale", "<f4"),
    ("expression_deltas", "<f2"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _np(t: Any) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _section_shapes(v: int, f: int, n: int, e: int) -> dict[str, tuple[int, ...]]:
    return {
        "neutral_vertices": (v, 3),
        "faces": (f, 3),
        "tri_idx": (n,),
        "bary_weights": (n, 3),
        "local_offset": (n, 3),
        "local_rot_wxyz": (n, 4),
        "local_log_scale": (n, 3),
        "rest_tri_scale": (f,),
        "expression_deltas": (e, v, 3),
    }


def export_avatar_bundle(
    model: Any, mesh: Any, output_dir: Path, sh_degree: int = 0
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    neutral = np.asarray(mesh.neutral_vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    param = next(model.parameters())
    dev = param.device
    with torch.no_grad():
        out = model(
            torch.as_tensor(neutral, dtype=torch.float32, device=dev),
            torch.as_tensor(faces, dtype=torch.long, device=dev),
        )
    n = int(out["means"].shape[0])
    opac = out["opacities"].detach().cpu().double().clamp(1e-6, 1 - 1e-6)
    sh_rest = out.get("sh_rest")
    deg = int(sh_degree)
    cloud = SpzCloud(
        positions=_np(out["means"]).astype(np.float32),
        log_scales=np.log(np.maximum(_np(out["scales"]), 1e-8)).astype(np.float32),
        quats_wxyz=_np(out["quats"]).astype(np.float32),
        logit_alpha=torch.log(opac / (1 - opac)).numpy().astype(np.float32),
        sh_dc=_np(out["sh_dc"]).astype(np.float32),
        sh_rest=None if (sh_rest is None or deg == 0) else _np(sh_rest).astype(np.float32),
        sh_degree=deg if sh_rest is not None else 0,
    )
    spz_path = write_spz_v3(output_dir / "avatar.spz", cloud)

    expr_deltas = np.asarray(mesh.expression_deltas, dtype=np.float32).reshape(-1, neutral.shape[0], 3)
    local_rot = _np(model.local_rot_wxyz).astype(np.float32)
    rot_norms = np.linalg.norm(local_rot, axis=-1, keepdims=True)
    bad_rot = rot_norms.squeeze(-1) <= 1e-8
    local_rot = np.where(
        bad_rot[:, None],
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        local_rot / np.maximum(rot_norms, 1e-8),
    )
    arrays = {
        "neutral_vertices": neutral,
        "faces": faces,
        "tri_idx": _np(model.tri_idx),
        "bary_weights": _np(model.bary_weights),
        "local_offset": _np(model.local_offset),
        "local_rot_wxyz": local_rot,
        "local_log_scale": _np(model.local_log_scale),
        "rest_tri_scale": _np(model.rest_tri_scale),
        "expression_deltas": expr_deltas,
    }
    v, f, e = neutral.shape[0], faces.shape[0], expr_deltas.shape[0]
    shapes = _section_shapes(v, f, n, e)
    rig_path = output_dir / "rig.bin"
    offsets: dict[str, dict[str, Any]] = {}
    with open(rig_path, "wb") as fh:
        fh.write(RIG_MAGIC + struct.pack("<5I", RIG_VERSION, v, f, n, e))
        off = RIG_HEADER_SIZE
        for name, dt in _SECTIONS:
            a = np.ascontiguousarray(arrays[name].reshape(shapes[name]).astype(dt))
            b = a.tobytes()
            fh.write(b)
            offsets[name] = {
                "offset": off,
                "byte_length": len(b),
                "dtype": np.dtype(dt).name,
                "shape": list(shapes[name]),
            }
            off += len(b)

    manifest = {
        "format_version": 1,
        "license": "MIT / Apache-2.0",
        "coordinate_system": "right-handed, +Y up, +Z toward viewer, meters",
        "quaternion_order": "wxyz (rig.bin); xyzw inside avatar.spz",
        "rig_math": {
            "tbn_columns": ["T", "B", "N"],
            "tri_scale": "sqrt(2 * area)",
            "scale_ratio_clamp": [0.1, 10.0],
            "pose_convention": "world_space_yxz_deg_no_selfie_flip",
            "quaternion_order_rig_bin": "wxyz",
            "quaternion_order_spz_v3": "xyzw_smallest_three",
        },
        "mediapipe_to_ict_map": {k: list(v) for k, v in MEDIAPIPE_TO_ICT_MAP.items()},
        "counts": {
            "vertices": v,
            "triangles": f,
            "gaussians": n,
            "expressions": e,
            "sh_degree": cloud.sh_degree,
        },
        "expression_names": list(mesh.expression_names),
        "files": {
            "avatar.spz": {"size_bytes": spz_path.stat().st_size, "sha256": _sha256(spz_path)},
            "rig.bin": {
                "size_bytes": rig_path.stat().st_size,
                "sha256": _sha256(rig_path),
                "header_bytes": RIG_HEADER_SIZE,
                "sections": offsets,
            },
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {"avatar.spz": spz_path, "rig.bin": rig_path, "manifest.json": manifest_path}


def read_rig_bin(path: Path) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    if data[:4] != RIG_MAGIC:
        raise ValueError("bad rig.bin magic")
    version, v, f, n, e = struct.unpack("<5I", data[4:RIG_HEADER_SIZE])
    if version != RIG_VERSION:
        raise ValueError(f"unsupported rig.bin version {version}")
    shapes = _section_shapes(v, f, n, e)
    out: dict[str, np.ndarray] = {"num_expressions": np.asarray(e)}
    off = RIG_HEADER_SIZE
    for name, dt in _SECTIONS:
        count = int(np.prod(shapes[name]))
        a = np.frombuffer(data, dtype=dt, count=count, offset=off).reshape(shapes[name])
        off += a.nbytes
        out[name] = a.copy()
    if off != len(data):
        raise ValueError("rig.bin has trailing or missing bytes")
    return out
