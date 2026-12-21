# face-director — Claude Code & Antigravity Context

100% commercial-clean (MIT / Apache-2.0 / CC0) multi-view 3D face/head/gaze controller with S2 dual-device WebGL2 synchronization and Docker CUDA 3DGS training roadmap.

## Commands
- **Core backend (`core/`):**
  - Install: `cd core && uv sync`
  - Tests: `cd core && uv run pytest -q`
  - Run server (LAN): `cd core && uv run uvicorn face_director_core.server:app --host 0.0.0.0 --port 8790`
- **WebGL2 S2 Client (`client/`):**
  - Install: `cd client && npm install`
  - Tests: `cd client && npm test`
  - Build: `cd client && npm run build`
  - Dev server (LAN): `cd client && npm run dev -- --host 0.0.0.0 --port 5173`
- **3DGS Trainer (`trainer/`):**
  - Install (Mac CPU / dev): `cd trainer && uv sync --python 3.12`
  - Tests: `cd trainer && uv run pytest -v`
  - Synthetic E2E smoke test: `cd trainer && uv run face-director-train --synthetic-test --output-dir /tmp/face-director-smoke --steps 4`
  - Docker (NVIDIA CUDA 12.4): `docker build -t face-director-trainer ./trainer`
- **Docker:** `docker compose up --build`

## Architecture & Waves
- **START HERE AFTER `/clear`:** Read `docs/HANDOFF.md` first — contains all locked commercial/S2 decisions, verified Wave 0–2 state, and the exact Wave 3 execution playbook (using `agy-claude-workers` 1:8 Gemini:Claude policy; external Claude Code CLI paused).
- **Wave 0–1 (Done — verified):** `core/` (FastAPI WebSocket State Bus + NTP clock sync + Behavior Engine with `EYE_CONTACT` / `LOOK_DOWN` / `LOOK_UP` / `LOOK_LEFT` / `LOOK_RIGHT` / `SCRIPT` / `LIVE_PASSTHROUGH`, 24 pytest tests) + `client/` (Three.js WebGL2 `AvatarRenderer` adapter + `ParametricHeadRenderer` + `MediaPipeTracker` 52 ARKit blendshapes + `ClockSync` interpolation + Director dual-view & standalone `?mode=viewer&cam=front|side45` modes, 12 Vitest tests + clean Vite build).
- **Wave 2 (Done — verified):** `trainer/` commercial-clean Docker CUDA 12.4 Triangle-Bound 3DGS trainer on `nerfstudio-project/gsplat` (Apache-2.0) + `USC-ICT/ICT-FaceKit` (MIT) + Niantic `.spz` v3 / `rig.bin` / `manifest.json` exporter + Mac CPU `cpu_soft` test backend (`31/31 pytest PASS`, independent Verifier `PASS`).
- **Wave 3 (Next):** `sparkjsdev/spark` (MIT) dynamic 3DGS adapter + `rig.bin` loader behind `AvatarRenderer.ts` + S2→S1 gate benchmark.

## Hard Commercial License Gate (Non-Negotiable)
- **ALLOWED ONLY:** `MIT`, `Apache-2.0`, `BSD-2/3`, `ISC`, `CC0-1.0`.
- **FORBIDDEN:** `FLAME`, `SMPL-X`, `InsightFace buffalo_l`, Inria `diff-gaussian-rasterization`, `GPL`, `AGPL`, `CC-BY-NC`.
- Keep all 3D rendering behind `client/src/render/AvatarRenderer.ts` so Wave-3 3DGS (`spark`) or S1 WebRTC fallback drops in cleanly.
- No new deps, `git commit`, or `git push` without explicit user approval.
