# face-director

🇺🇦 Керований 3D-контролер обличчя, голови та погляду з синхронізацією двох пристроїв (WebGL2 + 3D Gaussian Splatting).

> Real-time multi-view 3D face / head / eye-gaze controller with synchronized dual-device WebGL2 rendering and a Docker CUDA 3D Gaussian Splatting avatar trainer — 100% commercial-clean dependencies (MIT / Apache-2.0 / CC0).

## Architecture

```mermaid
flowchart LR
    subgraph Clients["Clients (browser, WebGL2)"]
        D1["Device 1 — front 0°"]
        D2["Device 2 — side 45°"]
    end
    BUS["core/ — FastAPI WebSocket State Bus<br/>+ NTP-style clock sync + Behavior Engine"]
    TR["trainer/ — Docker CUDA 3DGS trainer<br/>(gsplat + ICT-FaceKit)"]
    BUNDLE[("avatar.spz + rig.bin + manifest.json")]

    D1 <-->|"state frames / clock sync"| BUS
    D2 <-->|"state frames / clock sync"| BUS
    TR -->|export| BUNDLE
    BUNDLE -->|"loaded by renderer (Wave 3)"| D1
    BUNDLE -->|"loaded by renderer (Wave 3)"| D2
```

| Component | Stack | Role |
|---|---|---|
| `core/` | Python, FastAPI, WebSocket | State bus, clock sync, Behavior Engine (`EYE_CONTACT`, `LOOK_DOWN/UP/LEFT/RIGHT`, `SCRIPT`, `LIVE_PASSTHROUGH`) |
| `client/` | TypeScript, Vite, Three.js (WebGL2), MediaPipe | Director UI, viewer modes, face tracking (52 ARKit blendshapes), `AvatarRenderer` adapter |
| `trainer/` | Python, PyTorch, gsplat, Docker CUDA 12.4 | Triangle-bound 3DGS avatar training + `.spz` / `rig.bin` / `manifest.json` export |

## Features

- WebSocket state bus streaming compact face/gaze state (<1 KB/frame target).
- Behavior Engine with gaze modes and scripted sequences.
- Three.js WebGL2 client with parametric head renderer and MediaPipe tracker (52 ARKit blendshapes).
- Standalone viewer modes: `?mode=viewer&cam=front` and `?mode=viewer&cam=side45`.
- Renderer hidden behind `AvatarRenderer.ts`, so 3DGS (Wave 3) or a WebRTC fallback drops in cleanly.
- Trainer with ICT-FaceKit rig, triangle-bound Gaussians, pure-Python Niantic SPZ v3 codec, and a CPU `cpu_soft` backend for Mac/dev.

## S2 dual-camera sync

Each device renders the avatar **locally** from its own camera angle (e.g. front 0° and side 45°). Only small state frames travel over the bus. To keep both views aligned:

1. Every client estimates its clock offset against the server with an NTP-style ping exchange (`ClockSync`).
2. State frames carry server timestamps; clients interpolate to a shared render time slightly in the past, which hides network jitter.
3. Target: <30 ms inter-device skew and ≥30 FPS on laptop/phone. If the Wave 3 benchmark misses this, the fallback (S1) renders both views server-side with CUDA and streams them over WebRTC. The renderer/bus split makes that an adapter swap.

## Quickstart

### core (state bus)
```bash
cd core
uv sync            # or: pip install -e . pytest httpx
uv run uvicorn face_director_core.server:app --host 0.0.0.0 --port 8790
```

### client
```bash
cd client
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

### trainer (Docker, NVIDIA CUDA 12.4)
```bash
docker build -t face-director-trainer ./trainer
docker run --rm --gpus all face-director-trainer      # runs the synthetic smoke test
```
Local CPU dev: `cd trainer && uv sync --python 3.12 && uv run face-director-train --synthetic-test --output-dir /tmp/face-director-smoke --steps 4`.
See [`trainer/README.md`](trainer/README.md) for details.

### All-in-one
```bash
docker compose up --build   # core on :8790, client on :5173
```

## Tests

```bash
cd core    && uv run pytest -q      # 24 tests
cd client  && npm test              # 12 Vitest tests (+ npm run build)
cd trainer && uv run pytest -v      # 31 tests
```

## Licensing

The project is designed so every dependency is commercially permissive. Forbidden: FLAME, SMPL-X, InsightFace, Inria `diff-gaussian-rasterization`, GPL/AGPL, CC-BY-NC.

| Dependency | License |
|---|---|
| FastAPI, Pydantic, uvicorn | MIT / BSD-3 |
| Three.js | MIT |
| `@mediapipe/tasks-vision`, `mediapipe` | Apache-2.0 |
| Vite, Vitest, TypeScript | MIT / Apache-2.0 |
| PyTorch, NumPy | BSD-3-Clause |
| `gsplat` (nerfstudio) | Apache-2.0 |
| `trimesh`, Pillow | MIT, MIT-CMU |
| `opencv-python-headless` | Apache-2.0 |
| [ICT-FaceKit](https://github.com/USC-ICT/ICT-FaceKit) (assets in `trainer/assets/ict_facekit/`) | MIT (license kept alongside) |
| Niantic SPZ format (own implementation) | MIT-compatible |
| Transitive: `certifi` (MPL-2.0), `typing-extensions` (PSF-2.0), `matplotlib` (PSF-style) | permissive |
| NVIDIA CUDA base image | NVIDIA CUDA EULA |
| Planned: `sparkjsdev/spark`, LiveKit / MediaMTX | MIT, Apache-2.0 / MIT |

## Roadmap

- [x] **Wave 0** — scaffold and license boundary
- [x] **Wave 1** — live S2 prototype: Behavior Engine, dual-angle sync, WebGL2 client
- [x] **Wave 2** — Docker CUDA triangle-bound 3DGS trainer and exporter
- [ ] **Wave 3** — dynamic 3DGS client via `sparkjsdev/spark`, `rig.bin` loader, S2→S1 gate benchmark
- [ ] **Wave 4 (conditional)** — S1 fallback: server-side dual render with WebRTC (LiveKit / MediaMTX)

Details in [`docs/HANDOFF.md`](docs/HANDOFF.md) and [`docs/TASKS.md`](docs/TASKS.md).

## License

[MIT](LICENSE) © 2026 mileshenkoden
