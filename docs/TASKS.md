# face-director — Wave Plan & Acceptance Criteria

## Wave 0: Repo Scaffold & Commercial License Boundary (Done)
- [x] Monorepo structure (`core/`, `client/`, `trainer/`, `docs/`, `docker-compose.yml`, `CLAUDE.md`, `AGENTS.md`).
- [x] Hard commercial-clean license boundary: MIT / Apache-2.0 / BSD / CC0 only.

## Wave 1: Live S2 Prototype — Command Engine + Dual-Angle Sync (Done)
- [x] **W1-Core (`core/`):** FastAPI WebSocket State Bus (`:8790`), NTP-style clock sync (`ping`/`pong`), `BehaviorEngine` (`EYE_CONTACT`, `LOOK_DOWN`, `LOOK_UP`, `LOOK_LEFT`, `LOOK_RIGHT`, `SCRIPT`, `LIVE_PASSTHROUGH`), critically-damped pose smoothing, natural micro-sway & auto-blink, decoupled live mouth/brow preservation, JSON timeline scripts, full `pytest` coverage (24/24 PASS).
- [x] **W1-Client (`client/`):** Vite + TypeScript + Three.js + `@mediapipe/tasks-vision` (Apache-2.0):
  - `ClockSync` + jitter-buffered `StateInterpolator` (`<25 ms` sync skew across 2 devices).
  - `MediaPipeTracker` (52 ARKit blendshapes + webcam toggle + synthetic demo mode without camera).
  - `AvatarRenderer` adapter interface + `ParametricHeadRenderer` (anatomical 3D head/neck/shoulders/articulated eyeballs/jaw/eyelids + optional `ICT-FaceKit` `.glb` loader).
  - Director UI (hotkeys `1–7` + `Space`, timeline trigger, dual side-by-side Front `0°` + Side `45°` view) + standalone Viewer URLs (`?mode=viewer&cam=front`, `?mode=viewer&cam=side45`).
  - Unit tests (`npm test` 12/12 PASS) + clean production build (`npm run build`).

## Wave 2: Docker CUDA Triangle-Bound 3DGS Trainer (`trainer/`) (Done)
- [x] **W2-Rig (`trainer/src/face_director_trainer/rig/`):** Commercial-clean MediaPipe 52 ARKit → MIT `USC-ICT/ICT-FaceKit` 53 expression mapper, deterministic quad-triangulating OBJ loader verified on real MIT `generic_neutral_mesh.obj` (26,719 verts, 52,220 tris), YXZ Euler deformation, eye-gaze rotation solver, right-handed TBN triangle-frame Gaussian binding (`TriangleBoundGaussians`) with NaN-safe degenerate-triangle gradients, SE(3) invariance, scale equivariance, and anisotropy/offset regularization.
- [x] **W2-Pipeline (`trainer/src/face_director_trainer/pipeline/`):** Synchronized multi-view video ingest (`capture_ingest.py`) with calibrated `camera_views` and OpenGL→world pose conversion (`mediapipe_matrix_to_world_pose`), pure-Python Niantic `.spz` v3 encoder/decoder (`spz_codec.py`), `avatar.spz` + `rig.bin` + `manifest.json` bundle exporter (`export_bundle.py`), pluggable `gsplat` (Apache-2.0) CUDA + `cpu_soft` Mac CPU differentiable trainer (`train_avatar.py`) supporting mismatched camera resolutions.
- [x] **W2-Assets & Docker:** Pinned-commit MIT ICT-FaceKit downloader (`trainer/scripts/download_ict_facekit.py`), `pyproject.toml` + `uv.lock` pinned to `torch==2.6.0+cu124` (Linux) / `2.6.0` (macOS), production CUDA 12.4 `trainer/Dockerfile` (`uv:0.13.14`, two-stage `--locked` sync, non-root user).
- [x] **Verification:** `31/31 pytest PASS`, strict `-W error::RuntimeWarning` CLI `--synthetic-test` PASS, independent Claude Opus + Gemini Pro Verifier `VERDICT: PASS`.

## Wave 3: Dynamic 3DGS S2 Client (`sparkjsdev/spark`) & S2→S1 Gate (Next)
- [ ] Implement TypeScript `rig.bin` loader (with `float16` decoder) + TBN triangle-binding math matching `manifest.json` `rig_math`.
- [ ] Implement `SparkGaussianAvatarRenderer` behind `AvatarRenderer.ts` loading `avatar.spz` + `rig.bin` + `manifest.json`.
- [ ] Benchmark real FPS & inter-device sync skew on laptop + phone (Gate: ≥30 FPS & <30 ms skew → ship S2; else activate Wave 4 S1 Docker dual-render fallback via `LiveKit`/`MediaMTX`).
