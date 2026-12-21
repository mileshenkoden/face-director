"""Pure Python/NumPy Niantic ``.spz`` version 3 encoder and decoder.

Original implementation of the public SPZ v3 layout (gzip stream, 16-byte header,
planar attribute arrays). Internal quaternions are wxyz; SPZ uses xyzw.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPZ_MAGIC = 0x5053474E
SPZ_VERSION = 3
COLOR_SCALE = 0.15
SQRT1_2 = 0.707106781186547524401
_C_MASK = (1 << 9) - 1
_SH_DIM = {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}


@dataclass
class SpzCloud:
    """Gaussian cloud in training conventions.

    positions [N,3]; log_scales [N,3]; quats_wxyz [N,4]; logit_alpha [N];
    sh_dc [N,3]; sh_rest [N,K,3] or None (K = coefficients for sh_degree).
    """

    positions: np.ndarray
    log_scales: np.ndarray
    quats_wxyz: np.ndarray
    logit_alpha: np.ndarray
    sh_dc: np.ndarray
    sh_rest: np.ndarray | None = None
    sh_degree: int = 0

    @property
    def num_points(self) -> int:
        return int(self.positions.shape[0])


def _pack_quats(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    xyzw = q[:, [1, 2, 3, 0]]
    n = xyzw.shape[0]
    largest = np.argmax(np.abs(xyzw), axis=1)
    sign = np.where(xyzw[np.arange(n), largest] < 0, -1.0, 1.0)
    xyzw = xyzw * sign[:, None]
    comp = np.zeros(n, dtype=np.uint64)
    for i in range(4):
        keep = largest != i
        v = xyzw[:, i]
        mag = np.minimum(np.round(np.abs(v) / SQRT1_2 * _C_MASK), _C_MASK).astype(np.uint64)
        neg = (v < 0).astype(np.uint64)
        val = (neg << np.uint64(9)) | mag
        comp = np.where(keep, (comp << np.uint64(10)) | val, comp)
    comp = comp | (largest.astype(np.uint64) << np.uint64(30))
    return comp.astype("<u4").view(np.uint8).reshape(n, 4)


def _unpack_quats(raw: np.ndarray) -> np.ndarray:
    n = raw.shape[0]
    comp = raw.astype("<u1").reshape(n, 4).copy().view("<u4").reshape(n).astype(np.uint64)
    largest = (comp >> np.uint64(30)).astype(np.int64)
    out = np.zeros((n, 4), dtype=np.float64)
    sumsq = np.zeros(n)
    for i in range(3, -1, -1):
        keep = largest != i
        mag = (comp & np.uint64(_C_MASK)).astype(np.float64)
        neg = ((comp >> np.uint64(9)) & np.uint64(1)).astype(bool)
        val = SQRT1_2 * mag / _C_MASK
        val = np.where(neg, -val, val)
        val = np.where(keep, val, 0.0)
        out[:, i] = val
        sumsq += val * val
        comp = np.where(keep, comp >> np.uint64(10), comp)
    out[np.arange(n), largest] = np.sqrt(np.maximum(0.0, 1.0 - sumsq))
    return out[:, [3, 0, 1, 2]]  # xyzw -> wxyz


def write_spz_v3(
    path: Path, cloud: SpzCloud, fractional_bits: int = 12, antialiased: bool = False
) -> Path:
    path = Path(path)
    n = cloud.num_points
    deg = int(cloud.sh_degree)
    if deg not in _SH_DIM:
        raise ValueError(f"unsupported sh_degree {deg}")
    pos = np.asarray(cloud.positions, dtype=np.float64).reshape(n, 3)
    fixed = np.round(pos * float(1 << fractional_bits)).astype(np.int64)
    if fixed.size and (fixed.min() < -(1 << 23) or fixed.max() > (1 << 23) - 1):
        raise ValueError("position out of 24-bit fixed-point range")
    u = (fixed & 0xFFFFFF).astype(np.uint32)
    pos_bytes = np.stack([u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF], axis=-1).astype(np.uint8)

    alpha = 1.0 / (1.0 + np.exp(-np.asarray(cloud.logit_alpha, dtype=np.float64).reshape(n)))
    alpha_b = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    col = np.asarray(cloud.sh_dc, dtype=np.float64).reshape(n, 3) * COLOR_SCALE * 255.0 + 0.5 * 255.0
    col_b = np.clip(np.round(col), 0, 255).astype(np.uint8)
    sc = (np.asarray(cloud.log_scales, dtype=np.float64).reshape(n, 3) + 10.0) * 16.0
    sc_b = np.clip(np.round(sc), 0, 255).astype(np.uint8)
    rot_b = _pack_quats(np.asarray(cloud.quats_wxyz).reshape(n, 4))

    parts = [pos_bytes.tobytes(), alpha_b.tobytes(), col_b.tobytes(), sc_b.tobytes(), rot_b.tobytes()]
    if deg > 0:
        k = _SH_DIM[deg]
        if cloud.sh_rest is None:
            sh = np.zeros((n, k, 3))
        else:
            sh = np.asarray(cloud.sh_rest, dtype=np.float64).reshape(n, -1, 3)[:, :k]
            if sh.shape[1] < k:
                raise ValueError("sh_rest has too few coefficients for sh_degree")
        sh_b = np.clip(np.round(sh.reshape(n, k * 3) * 128.0 + 128.0), 0, 255).astype(np.uint8)
        parts.append(sh_b.tobytes())
    flags = 1 if antialiased else 0
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, SPZ_VERSION, n, deg, fractional_bits, flags, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            gz.write(header + b"".join(parts))
    return path


def read_spz_v3(path: Path) -> SpzCloud:
    with gzip.open(Path(path), "rb") as f:
        data = f.read()
    if len(data) < 16:
        raise ValueError("truncated spz header")
    magic, version, n, deg, frac, flags, _ = struct.unpack("<IIIBBBB", data[:16])
    if magic != SPZ_MAGIC:
        raise ValueError("bad spz magic")
    if version != SPZ_VERSION:
        raise ValueError(f"unsupported spz version {version}")
    k = _SH_DIM.get(deg, 0)
    off = 16

    def take(count: int) -> np.ndarray:
        nonlocal off
        if off + count > len(data):
            raise ValueError("truncated spz body")
        a = np.frombuffer(data, dtype=np.uint8, count=count, offset=off)
        off += count
        return a

    p = take(n * 9).reshape(n, 3, 3).astype(np.int64)
    fixed = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    positions = fixed.astype(np.float64) / float(1 << frac)
    alpha = take(n).astype(np.float64) / 255.0
    alpha = np.clip(alpha, 1e-6, 1 - 1e-6)
    logit = np.log(alpha / (1.0 - alpha))
    col = take(n * 3).reshape(n, 3).astype(np.float64)
    sh_dc = (col / 255.0 - 0.5) / COLOR_SCALE
    log_scales = take(n * 3).reshape(n, 3).astype(np.float64) / 16.0 - 10.0
    quats = _unpack_quats(take(n * 4).reshape(n, 4))
    sh_rest = None
    if k > 0:
        raw = take(n * k * 3).reshape(n, k, 3).astype(np.float64)
        sh_rest = (raw - 128.0) / 128.0
    return SpzCloud(
        positions=positions.astype(np.float32),
        log_scales=log_scales.astype(np.float32),
        quats_wxyz=quats.astype(np.float32),
        logit_alpha=logit.astype(np.float32),
        sh_dc=sh_dc.astype(np.float32),
        sh_rest=None if sh_rest is None else sh_rest.astype(np.float32),
        sh_degree=int(deg),
    )
