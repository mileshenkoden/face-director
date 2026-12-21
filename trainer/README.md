# trainer/ — Wave 2 Triangle-Bound 3DGS Pipeline

100% commercially clean avatar trainer and exporter producing `avatar.spz` (SPZ v3) + `rig.bin` + `manifest.json` for `client/` (`sparkjsdev/spark`, MIT).

## Architecture

- **Rig & Deformation (`face_director_trainer.rig`)**:
  - Canonical 3D head mesh & 53 expressions: `USC-ICT/ICT-FaceKit` (**MIT**, pinned commit `da5f95a607f5e6b37755b38d3385d7f2853732e5`).
  - MediaPipe ARKit-52 -> ICT-53 blendshape mapping + world-space YXZ Euler head pose + translation.
  - Triangle-Bound Gaussians (`T, B, N` local frame, barycentric anchor, `tri_scale = sqrt(2 * area)`, scale ratio clamped `[0.1, 10.0]`).
- **Pipeline (`face_director_trainer.pipeline`)**:
  - `capture_ingest.py`: Dual-camera video extraction via `opencv` + `mediapipe` FaceLandmarker (`--extra ingest`), calibrated `CameraView` support, sync skew measurement, and synthetic multi-view generator.
  - `train_avatar.py`: Differentiable trainer using `nerfstudio-project/gsplat` (**Apache-2.0**) on Linux CUDA 12.4 (`--extra cuda`) or isotropic `cpu_soft` fallback on macOS/CPU.
  - `spz_codec.py`: Pure-Python SPZ v3 codec (`xyzw` smallest-three quaternion packing, gzipped).
  - `export_bundle.py`: Exports `avatar.spz`, `rig.bin` (unit-normalized `local_rot_wxyz` in `wxyz`), and `manifest.json` (with `rig_math` and `mediapipe_to_ict_map`).

## Local Mac CPU Setup & Tests

```bash
cd trainer
uv sync --group dev
uv run pytest -v
uv run face-director-train --synthetic-test --output-dir /tmp/smoke
```

## Docker CUDA 12.4 Build & Run

```bash
cd trainer
docker build -t face-director-trainer .
docker run --rm --gpus all face-director-trainer
```

## Commercial License Hygiene

All runtime and build dependencies are commercially permissive — zero FLAME, zero Inria 3DGS code, zero GPL/LGPL:
- `torch` (BSD-3-Clause), `gsplat` (Apache-2.0), `mediapipe` (Apache-2.0), `opencv-python-headless` (Apache-2.0)
- `numpy` (BSD-3-Clause), `trimesh` (MIT), `pydantic` (MIT), `pillow` (MIT-CMU)
- Transitive OSS deps: `certifi` (MPL-2.0), `typing-extensions` (PSF-2.0), `matplotlib` (PSF-style, transitive via `mediapipe`)
- Base runtime: NVIDIA CUDA 12.4 (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, governed by the NVIDIA CUDA EULA)
