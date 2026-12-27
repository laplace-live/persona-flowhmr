"""FlowHMR MMDiT sliding-window Euler ODE solver.

Loads `HunyuanMotionMMDiT` directly from `flowhmr_latest.ckpt` + `config.yml` without
instantiating `SMPLSkeleton`/`SMPLMesh` (eliminating `smplh/neutral/model.npz`), and uses
frame-indexed deterministic initial Gaussian noise so overlapping windows remain coherent.
"""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import LATENCY_PRESETS, SAM_TOKEN_DIM
from .cuda_graph import GraphedStage
from .mmdit_lite import MmditLite
from .paths import FLOWHMR_CFG_PATH, FLOWHMR_CKPT_PATH, bootstrap_runtime


class FlowHMRWindowSolver:
    """Solves FlowHMR windows with `MmditLite`, compiled and replayed from one CUDA graph per window."""

    def __init__(
        self,
        ckpt_path: str | Path = FLOWHMR_CKPT_PATH,
        cfg_path: str | Path = FLOWHMR_CFG_PATH,
        device: str | torch.device = "cuda",
        use_compile: bool = True,
        base_seed: int = 42,
    ) -> None:
        bootstrap_runtime()
        ckpt_file = Path(ckpt_path)
        cfg_file = Path(cfg_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"FlowHMR checkpoint missing: {ckpt_file}")
        if not cfg_file.is_file():
            raise FileNotFoundError(f"FlowHMR config missing: {cfg_file}")

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        with open(cfg_file, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        pipe_args = self.cfg.get("train_pipeline_args", {})
        self.motion_style: str = str(pipe_args.get("motion_style", "basic"))
        self.pred_type: str = str(pipe_args.get("pred_type", "x1"))
        self.default_steps: int = int(
            pipe_args.get("infer_noise_scheduler_cfg", {}).get("validation_steps", 20)
        )

        from flowhmr.core.framework.loaders import load_object
        from flowhmr.core.framework.net_utils import select_state_dict_by_prefix

        net_args = dict(self.cfg["network_module_args"])
        net_args["gradient_checkpointing"] = False
        model = load_object(self.cfg["network_module"], net_args)

        raw = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw.get("state_dict", raw.get("model", raw)))
        mt_sd = (
            select_state_dict_by_prefix(sd, "motion_transformer.")
            or select_state_dict_by_prefix(sd, "module.motion_transformer.")
            or sd
        )

        # Unexpected keys are tolerated: an unprefixed raw checkpoint also carries non-transformer buffers.
        missing, _unexpected = model.load_state_dict(mt_sd, strict=False)
        if missing:
            raise RuntimeError(f"FlowHMR MMDiT missing state_dict keys: {missing[:5]}")

        self.device = torch.device(device)
        self.latent_dim = int(model.motion_input_dim)
        self.base_seed = int(base_seed)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        step_counts = {self.default_steps, *(preset.ode_steps for preset in LATENCY_PRESETS.values())}
        net = MmditLite(model.eval(), pred_type=self.pred_type, step_counts=step_counts, dtype=dtype)
        self._net = net.to(self.device)
        self._use_compile = bool(use_compile and self.device.type == "cuda")
        if self._use_compile:
            self._net.enable_compile()
        self._stages: dict[tuple[int, int], GraphedStage] = {}

        self._noise_cache: dict[int, torch.Tensor] = {}
        self.last_solve_ms: float = 0.0

    def reset_noise_cache(self) -> None:
        self._noise_cache.clear()

    def _noise_for_frame_indices(self, frame_indices: list[int]) -> torch.Tensor:
        """Build `(W, 491)` initial noise where each stream frame index has fixed Gaussian noise."""
        rows: list[torch.Tensor] = []
        for idx in frame_indices:
            vec = self._noise_cache.get(idx)
            if vec is None:
                gen = torch.Generator(device="cpu")
                # Keep seed positive within uint64 range even for negative padded history indices.
                gen.manual_seed((self.base_seed * 1_000_003 + (idx + 1_000_000)) & 0x7FFF_FFFF_FFFF)
                vec = torch.randn((self.latent_dim,), generator=gen, dtype=torch.float32)
                self._noise_cache[idx] = vec
            rows.append(vec)
        # Bound cache size over multi-hour live camera sessions.
        if len(self._noise_cache) > 2048 and frame_indices:
            cutoff = min(frame_indices) - 256
            stale = [k for k in self._noise_cache if k < cutoff]
            for k in stale:
                self._noise_cache.pop(k, None)
        return torch.stack(rows, dim=0)

    def _stage(self, window_frames: int, steps: int) -> GraphedStage:
        """The whole solve for one window length and step count."""
        stage = self._stages.get((window_frames, steps))
        if stage is None:
            solve = partial(self._net, schedule=self._net.schedule(steps), visible=self._net.visibility(window_frames))
            stage = self._stages[window_frames, steps] = GraphedStage(solve, self.device, enabled=self._use_compile)
        return stage

    @torch.no_grad()
    def warmup(self, window_frames: int, steps: int) -> float:
        """Solve a dummy window, to compile and record the GPU work for this window length and step count."""
        t0 = time.perf_counter()
        self.solve_window(torch.zeros((window_frames, SAM_TOKEN_DIM)), list(range(window_frames)), ode_steps=steps)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def solve_window(
        self,
        sam_tokens_w_3072: torch.Tensor,
        frame_indices: list[int],
        *,
        ode_steps: int | None = None,
        camera_r_w_9: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Solve a `(W, 3072)` conditioning window into `(W, 491)` float32 normalized motion latents.

        `ode_steps` is the step count of a preset, or None for the FlowHMR config's own. Only these are prepared,
        because the weights that others would need are dropped after loading.
        """
        w_len = int(sam_tokens_w_3072.shape[0])
        if len(frame_indices) != w_len:
            raise ValueError(f"frame_indices length {len(frame_indices)} != window {w_len}")
        steps = int(ode_steps or self.default_steps)

        t_start = time.perf_counter()
        if camera_r_w_9 is None:
            camera = torch.eye(3).reshape(1, 9).expand(w_len, 9)
        else:
            camera = torch.as_tensor(camera_r_w_9, dtype=torch.float32).reshape(w_len, 9)
        noise = self._noise_for_frame_indices(frame_indices)
        out_np = self._stage(w_len, steps)(sam_tokens_w_3072.float(), camera, noise).numpy()
        self.last_solve_ms = (time.perf_counter() - t_start) * 1000.0
        return out_np
