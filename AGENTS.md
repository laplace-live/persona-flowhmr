# persona-flowhmr Agent Guide

External single-camera buffered live mocap & dynamic 6-DoF camera bridge for **LAPLACE Persona** (`30 Hz Source -> YOLOX-L + SAM 3D Body (+ ShotCut/VO, + GMR face) -> FlowHMR MMDiT Window -> Stitcher -> 30/60 Hz VMC UDP & Persona Plugin WS`).

## Project Structure

- `pyproject.toml`: `uv` project config (Python 3.12, `pytorch-cu130`, `ruff`, `pytest`)
- `src/persona_flowhmr/`:
  - `cli.py`: `persona-flowhmr` CLI (`serve`, `run`, `export`, `setup`, `status`)
  - `web_ui.py`: FastAPI control dashboard & live/synced MJPEG preview endpoints
  - `config.py`: `EngineConfig` & `LATENCY_PRESETS` (`ultra_low`..`max`)
  - `paths.py`: Repo/vendor bootstrap & git-worktree-shared `models/` resolution
  - `setup_models.py`: Atomic checkpoint downloader (ModelScope & Hugging Face) & status checker; `--face` adds Google's face networks
  - `engine.py`: Multi-threaded `StreamingMocapEngine` (capture / GPU / playout)
  - `sources.py`: 30.0 Hz `CameraSource`, `VideoFileSource`, `PreviewRingBuffer`
  - `perception.py`: Batched FP16 `YOLOX-L` + ByteTrack & `SAM 3D Body Lite` crops, batching, and hand boxes
  - `sam_lite.py`: `SAM 3D Body` as fixed-shape GPU work (person crops in, conditioning tokens out)
  - `mhr_rig.py`: MHR body rig cut down to the 70 keypoints the SAM decoder reads back
  - `gmr_lite.py`: Google's GMR face network & GNM head as fixed-shape GPU work (face crops in, ARKit weights, lids & gaze out)
  - `face_reader.py`: `FaceReader` (places face crops by SAM's head keypoints, tells which frames have a face to read)
  - `face.py`: `FaceTrack` (performer's resting face, smoothing, fades) & what avatars without ARKit's 52 expressions show
  - `camera_tracker.py`: `ShotCutDetector`, `BackgroundVisualOdometry`, `StreamingCameraSolver`
  - `solver.py`: `FlowHMRWindowSolver` (checkpoint loading, per-frame noise, one MMDiT Euler ODE solve per window)
  - `mmdit_lite.py`: FlowHMR MMDiT that computes the SAM context once per window instead of once per ODE step
  - `cuda_graph.py`: `torch.compile` + CUDA graph replay for the GPU stages (`--no-compile` turns both off)
  - `stitcher.py`: `MotionLatentDecoder`, SLERP overlap crossfade, root & camera commit
  - `playout.py`: `PosePlayoutBuffer` (30/60 Hz pose, face & cut-aware camera interpolation)
  - `retarget.py`: SMPL-H 52-bone VMC retargeting, eye bones, expressions & Live2D parameter mapping
  - `vmc_sender.py`: Zero-dependency OSC 1.0 `#bundle` UDP sender (`Root`, `Bone`, `Cam`, `Blend`)
  - `persona_api.py`: Async LAPLACE Persona Plugin WS client (VMC setup, `vrmCamera`, `param.inject`)
- `tests/`: Unit, parity, WebUI, camera-tracking, face, and demo-video pipeline tests
- `vendor/`: Read-only upstream code (`flowhmr`, `sam-3d-body`, `dinov3`, `YOLOX`)
- `models/`: Local or worktree-shared checkpoints (gitignored)
- `cache/`: Runtime `settings.json` persistence (gitignored)

## Verification Rules

Before finishing any code change in `persona-flowhmr`, verify:

1. **Static & Unit Checks**: Run `uv run ruff check src tests` and `uv run pytest` with zero errors, adding regression tests for bug fixes and new behavior. Never modify third-party code under `vendor/`.
2. **Real-Time Latency & Zero-Overhead Gating**: For any capture, perception, solver, stitcher, or playout change, run a real-time `StreamingMocapEngine` check (including `1080×1920` input on `ultra_low`) with optional features tested **both enabled and disabled**:
   - Disabled features must bypass their compute paths (`0 ms` added overhead).
   - Steady-state `measured_latency_ms` must stay near `target_latency_ms` without upward drift or steady-state `underruns` (`< 33.3 ms/frame` budget at 30 Hz).
3. **End-to-End Stage Validation**: Validate tracking/camera changes against real reference videos (including multi-camera hard cuts when touching camera or stitcher logic), and snapshot + restore live LAPLACE Persona scene/camera state in a `finally` block whenever testing against a running instance.
