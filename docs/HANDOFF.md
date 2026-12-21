# face-director (alias: `face-detector`) — Session Handoff & Wave 3 Execution Plan

> **Instant Resume Instruction (for next clean Antigravity session after `/clear`):**
> Follow the active **1:8 Gemini : Antigravity-Claude** delegation policy (the local `agy-claude-workers` skill).
> Gemini stays thin (~1/9 tokens: plan, decisions/approvals via user, short Task Briefs, compact synthesis); delegate scouting, coding, review, and analysis (~8/9 tokens) to Antigravity Claude workers (`the local `dispatch_agy_claude.py` helper`).
> External Claude Code CLI (`claude -p`) is **PAUSED**.

---

## 1. Locked Product Decisions (Do NOT Re-Ask)

1. **Goal:** Real-time 3D face/head/eye-gaze controller (`EYE_CONTACT`, `LOOK_DOWN`, `LOOK_UP`, `LOOK_LEFT`, `LOOK_RIGHT`, `SCRIPT`, `LIVE_PASSTHROUGH`) with **minimum artifacts**, **synchronized 2-device multi-angle streaming** (e.g., Front `0°` + Side `45°`), packaged in **Docker** for all devices.
2. **Commercial License Gate (HARD — Non-Negotiable):**
   - Product is planned for **commercial use with $0 license budget**.
   - **ALLOWED ONLY:** `MIT`, `Apache-2.0`, `BSD-2/3`, `ISC`, `CC0-1.0` *(documented transitive commercial-permissive exceptions: `certifi` MPL-2.0, `typing-extensions` PSF-2.0, `matplotlib` PSF-style via `mediapipe`, `pillow` MIT-CMU, NVIDIA CUDA EULA)*.
   - **AUTO-REJECT:** `FLAME`, `SMPL-X`, `InsightFace buffalo_l`, Inria `diff-gaussian-rasterization`, `GPL`, `AGPL`, `CC-BY-NC`.
3. **Delivery Architecture:**
   - **Primary (Active): S2 (Thin-Client WebGL2 Dual-Render)** — Docker trains/exports compact 3DGS avatar (`avatar.spz` v3 + `rig.bin` + `manifest.json`); Device 1 and Device 2 render locally from their own angle via `sparkjsdev/spark` (**MIT**) synced over WebSocket State Bus (`<30 ms` skew, `<1 KB/frame`).
   - **Fallback (if S2 FPS < 24 on target phones in Wave 3 benchmark): S1** — Docker CUDA `gsplat` dual-render → `livekit/livekit` (**Apache-2.0**) or `bluenviron/mediamtx` (**MIT**) WebRTC streams. Keep `AvatarRenderer.ts` and `core/` State Bus decoupled so S2→S1 is an adapter swap.

---

## 2. Current Verified State (Wave 0 + Wave 1 + Wave 2 DONE)

- **Repo root:** repository root (`face-director/`).
- **`core/` (Python FastAPI + BehaviorEngine + WebSocket State Bus, port `8790`):**
  - **Verified:** `24 / 24 pytest PASS` (`0.58s`).
- **`client/` (Vite + TypeScript + Three.js WebGL2 + `@mediapipe/tasks-vision`, port `5173`):**
  - **Verified:** `12 / 12 Vitest PASS` + `tsc --noEmit && vite build` PASS.
- **`trainer/` (Commercial-Clean Docker CUDA Triangle-Bound 3DGS Trainer & Exporter):**
  - **Verified:** `31 / 31 pytest PASS` (`3.82s`) + strict CLI `python -W error::RuntimeWarning -m face_director_trainer.pipeline.train_avatar --synthetic-test` PASS (`initial_loss=0.37863 -> final_loss=0.34553`, zero warnings) + independent Opus + Pro Verifier `VERDICT: PASS`.
  - **Rig (`rig/`):** `ict_mapping.py` (exact MediaPipe 52 ARKit ↔ ICT-FaceKit 53 expression map, deterministic quad-triangulating OBJ loader verified on real MIT `generic_neutral_mesh.obj` with 26,719 verts / 52,220 tris, YXZ Euler deformation, eye gaze rotations), `triangle_binding.py` (original right-handed TBN frame + NaN-safe degenerate-triangle gradients + Shepperd `wxyz` quaternion + `TriangleBoundGaussians` with SE(3) invariance, scale equivariance, and anisotropy/offset regularization).
  - **Pipeline (`pipeline/`):** `capture_ingest.py` (multi-view synced video ingest, calibrated `camera_views`, OpenGL→world pose conversion `mediapipe_matrix_to_world_pose`, synthetic 2-cam generator), `spz_codec.py` (pure-Python Niantic `.spz` v3 encoder/decoder verified bit-exact against `nianticlabs/spz`), `export_bundle.py` (`avatar.spz` + `rig.bin` + `manifest.json` with `rig_math`, `mediapipe_to_ict_map`, byte offsets, SHA-256), `train_avatar.py` (pluggable `gsplat` CUDA + `cpu_soft` Mac CPU differentiable rasterizer, mismatched multi-camera resolution support, L1 + SSIM + reg loss, `face-director-train` CLI).
  - **Assets & Docker:** MIT `USC-ICT/ICT-FaceKit` base + 5 core expressions in `trainer/assets/ict_facekit/` + pinned-commit downloader `trainer/scripts/download_ict_facekit.py` (`da5f95a607f5e6b37755b38d3385d7f2853732e5`); `trainer/pyproject.toml` + `uv.lock` pinned to `torch==2.6.0+cu124` (Linux) / `2.6.0` (macOS); production `trainer/Dockerfile` (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, `ghcr.io/astral-sh/uv:0.13.14`, two-stage `--locked` sync, non-root user `trainer`).

---

## 3. EXACT Next Step — Wave 3: Dynamic 3DGS S2 Client (`sparkjsdev/spark`) & S2→S1 Gate

When the user says **"запускай наступний крок face-detector"**:

### Step 3.0 — Approval Gate (Ask User First Before Installing `@sparkjsdev/spark`)
Confirm with the user:
1. Approve installing `@sparkjsdev/spark` (MIT) in `client/package.json`?
2. Should Wave 3 include generating a committed/local sample synthetic bundle (`client/public/sample-avatar/{avatar.spz,rig.bin,manifest.json}`) via `trainer/` so the 3DGS renderer can be tested immediately in the browser without waiting for a CUDA GPU training run? *(Recommended: YES!)*

### Step 3.1 — Parallel Antigravity Claude Scouts (`agy-claude-workers` `batch`, `claude-sonnet-5-5-low`)
1. **`scout-sparkjs-api` (`web_scout`):** Verify exact npm package name/version of `@sparkjsdev/spark` (MIT), Three.js version compatibility with `client/package.json`, `SplatMesh` `.spz` v3 loading, and `PackedSplats` / Dyno per-frame update API (`setSplat` / `needsUpdate` / GPU `objectModifiers`).
2. **`scout-client-render` (`scout`):** Read `client/src/render/AvatarRenderer.ts`, `client/src/main.ts`, `client/package.json`, and `trainer/src/face_director_trainer/pipeline/export_bundle.py` (`manifest.json` + `rig.bin` layout).

### Step 3.2 — Parallel Antigravity Claude Coders (`agy-claude-workers` `batch`, `claude-sonnet-5-5-medium`, disjoint `allow_paths`)
1. **`coder-rig-ts` (`allow_paths: ["client/src/render/RigBinLoader.ts", "client/src/render/TriangleBindingMath.ts", "client/src/render/TriangleBindingMath.test.ts"]`):**
   - Implement TypeScript `rig.bin` + `manifest.json` parser (including pure-TS IEEE-754 `float16 -> float32` decoder so all browsers work without `Float16Array`!) and TypeScript TBN + Shepperd quaternion + triangle-bound Gaussian deformation matching `manifest.json`'s `rig_math` contract bit-for-bit!
   - Vitest unit tests verifying exact parity against a real `trainer/`-exported bundle (`avatar.spz` + `rig.bin` + `manifest.json`).
2. **`coder-spark-renderer` (`allow_paths: ["client/src/render/SparkGaussianAvatarRenderer.ts", "client/src/main.ts", "client/src/styles.css"]`):**
   - Implement `SparkGaussianAvatarRenderer` strictly behind `AvatarRenderer.ts` interface (loading `avatar.spz` + `rig.bin` + `manifest.json`, updating splat poses/rotations/scales per frame from `FaceStateFrame`, clean fallback to `ParametricHeadRenderer` when no bundle is loaded, plus HUD FPS + sync-skew telemetry overlay for the S2→S1 gate benchmark).

### Step 3.3 — Verification, Independent Opus Reviewer & S2→S1 Gate Benchmark
- Run `client/` `npm test` + `npm run build` + browser/headless FPS benchmark (`≥30 FPS` laptop & `<30 ms` sync skew).
- Dispatch independent `reviewer` (`claude-opus-5-5-medium`) checking TS↔Python rig math parity, WebGL2 memory cleanup (`dispose()`), and commercial license cleanliness.
- Decide S2 ship vs Wave 4 S1 Docker CUDA WebRTC fallback based on measured FPS.
