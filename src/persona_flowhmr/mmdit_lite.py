"""FlowHMR's motion transformer as fixed-shape GPU work: one conditioning window in, its motion latents out.

Runs the released weights through the same layers as the vendored `HunyuanMotionMMDiT`, in an order that takes
less GPU work:

- The context (SAM 3D Body tokens and camera) never attends to the motion, so its half of the transformer runs
  once per window, with all Euler steps in one batch, and each step only runs the motion half against it.
- The timestep modulation is the same in every window, so it is computed once for each step count in use. Its
  weights, a quarter of the network, are dropped before the rest goes to the GPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cuda_graph import compiled

Attend = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True, slots=True)
class EulerSchedule:
    """The steps from noise to motion, and what the network derives from their times alone, with one row per step."""

    times: list[float]
    refiner_time: torch.Tensor
    motion: list[torch.Tensor]  # modulation of each block's motion half
    context: list[torch.Tensor]  # modulation of each block's context half
    final: torch.Tensor


@torch.no_grad()
def _euler_schedule(model: Any, num_steps: int) -> EulerSchedule:
    """`num_steps` uniform Euler steps of a loaded `HunyuanMotionMMDiT`."""
    times = torch.linspace(0.0, 1.0, num_steps + 1)
    adapter = model.timestep_encoder(times[:-1]) + model.vtxt_encoder(torch.zeros(1, 1, model.vtxt_input_dim))
    single = [block.modulation(adapter) for block in model.single_blocks]
    return EulerSchedule(
        times=times.tolist(),
        refiner_time=model.text_refiner.timestep_encoder(times[:-1]),
        motion=[block.motion_mod(adapter) for block in model.double_blocks] + single,
        context=[block.text_mod(adapter) for block in model.double_blocks] + single,
        final=model.final_layer.adaLN_modulation(adapter),
    )


class MmditLite(nn.Module):
    """The parts of a loaded `HunyuanMotionMMDiT` that run in every window, for solves of `step_counts` steps.

    Takes over the weights of `model`, which can't be used afterwards. Matrix products run in `dtype` and
    everything between them in float32.
    """

    def __init__(self, model: Any, *, pred_type: str, step_counts: Iterable[int], dtype: torch.dtype) -> None:
        super().__init__()
        if pred_type not in ("velocity", "x1", "x1raw"):
            raise NotImplementedError(f"Unsupported pred_type: {pred_type}")
        if model.mask_mode != "narrowband_v2m" or model.narrowband_tm_length != 0 or model.insert_start_token:
            raise NotImplementedError("Only FlowHMR's context stream that ignores the motion is supported")
        if model.with_long_skip_connection or not model.double_blocks[0].apply_rope_to_single_branch:
            raise NotImplementedError("Long skip connections and positions shared by both streams are unsupported")
        self._pred_type = pred_type
        self._dtype = dtype
        self._schedules = {num_steps: _euler_schedule(model, num_steps) for num_steps in step_counts}
        for block in model.double_blocks:
            del block.motion_mod, block.text_mod
        for block in model.single_blocks:
            del block.modulation
        del model.text_refiner.timestep_encoder, model.final_layer.adaLN_modulation

        self.encode_motion = model.input_encoder
        self.encode_context = model.ctxt_encoder
        self.refiner = model.text_refiner
        self.double_blocks = model.double_blocks
        self.single_blocks = model.single_blocks
        self.final_layer = model.final_layer
        for part in (self.refiner, self.double_blocks, self.single_blocks):
            for module in part.modules():
                if isinstance(module, nn.Linear):
                    module.to(dtype)

        self._num_heads = model.double_blocks[0].num_heads
        self.rotary_emb = model.double_blocks[0].rotary_emb  # the same in every block
        for block in (*model.double_blocks, *model.single_blocks):
            del block.rotary_emb
        self._motion_band = round(model.narrowband_length)
        to_context, among_context = model.narrowband_v2m_length, model.narrowband_tt_length
        # Unlike the motion band, these two cover the whole window when the config sets them to zero or less.
        self._context_band, self._context_self_band = (
            round(band) if band > 0 else math.inf
            for band in (to_context, to_context if among_context is None else among_context)
        )

    def enable_compile(self) -> None:
        """Compile the context pass and one Euler step, not the whole solve, in which every step would be unrolled."""
        self.run_context = compiled(self.run_context)
        self.run_motion = compiled(self.run_motion)

    @property
    def _device(self) -> torch.device:
        return self.encode_motion.weight.device

    def schedule(self, num_steps: int) -> EulerSchedule:
        """The Euler steps for one of the `step_counts`, on the network's device."""
        steps = self._schedules.get(num_steps)
        if steps is None:
            raise ValueError(f"No solve with {num_steps} Euler steps was prepared, only with {sorted(self._schedules)}")
        return EulerSchedule(
            times=steps.times,
            refiner_time=steps.refiner_time.to(self._device),
            motion=[row.to(self._device) for row in steps.motion],
            context=[row.to(self._device) for row in steps.context],
            final=steps.final.to(self._device),
        )

    def visibility(self, num_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Which keys each frame attends to: `(W, 2 W)` motion to motion and context, `(W, W)` context to context."""
        frames = torch.arange(num_frames, device=self._device)
        distance = (frames[:, None] - frames).abs()
        to_motion, to_context = distance <= self._motion_band, distance <= self._context_band
        return torch.cat((to_motion, to_context), dim=1), distance <= self._context_self_band

    # Fused attention kernels are no faster on windows this short, and FlowHMR avoids them with masks.
    @sdpa_kernel(SDPBackend.MATH)
    def forward(
        self,
        feature: torch.Tensor,
        camera: torch.Tensor,
        noise: torch.Tensor,
        *,
        schedule: EulerSchedule,
        visible: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """SAM tokens `(W, 3072)`, camera rotations `(W, 9)` and noise `(W, 491)` -> motion latents `(W, 491)`."""
        motion_sees, context_sees = visible
        num_steps = len(schedule.times) - 1
        context = self.run_context(feature, camera, schedule.refiner_time, schedule.context, context_sees)
        x = noise
        for i in range(num_steps):
            step = slice(i, i + 1)
            pred = self.run_motion(
                x,
                [m[step] for m in schedule.motion],
                schedule.final[step],
                [(k[step], v[step]) for k, v in context],
                motion_sees,
            )
            start, end = schedule.times[i], schedule.times[i + 1]
            if self._pred_type == "velocity":
                velocity = pred
            elif self._pred_type == "x1":
                velocity = (pred - x) / max(1.0 - start, 1.0 / num_steps)
            else:
                velocity = pred - noise
            x = x + (end - start) * velocity
        return x

    def run_context(
        self,
        feature: torch.Tensor,
        camera: torch.Tensor,
        refiner_time: torch.Tensor,
        modulation: list[torch.Tensor],
        visible: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The context's keys and values in every block, each `(steps, heads, W, head dim)`."""
        x = self.encode_context["feature"](feature) + self.encode_context["camera_R"](camera)
        condition = refiner_time + self._project(self.refiner.context_encoder, x.mean(dim=0))
        x = self._project(self.refiner.input_embedder, x).expand(refiner_time.shape[0], -1, -1)
        x = self.refiner.individual_token_refiner(x, condition.to(self._dtype))

        seen: list[tuple[torch.Tensor, torch.Tensor]] = []

        def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            seen.append((k, v))
            return F.scaled_dot_product_attention(q, k, v, attn_mask=visible)

        self._run_blocks(x, "text", modulation, attend)
        return seen

    def run_motion(
        self,
        x: torch.Tensor,
        modulation: list[torch.Tensor],
        final_modulation: torch.Tensor,
        context: list[tuple[torch.Tensor, torch.Tensor]],
        visible: torch.Tensor,
    ) -> torch.Tensor:
        """The network's prediction `(W, 491)` for the latents `x` of one step."""
        keys_and_values = iter(context)

        def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            context_k, context_v = next(keys_and_values)
            k, v = torch.cat((k, context_k), dim=2), torch.cat((v, context_v), dim=2)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=visible)

        x = self._run_blocks(self.encode_motion(x)[None], "motion", modulation, attend)
        shift, scale = final_modulation.chunk(2, dim=-1)
        return self.final_layer.linear(self.final_layer.norm_final(x) * (1 + scale) + shift)[0]

    def _project(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        return layer(x.to(self._dtype)).float()

    def _run_blocks(self, x: torch.Tensor, half: str, modulation: list[torch.Tensor], attend: Attend) -> torch.Tensor:
        """One half, `motion` or `text`, of every block on its tokens `(B, W, dim)`."""
        for block, row in zip(self.double_blocks, modulation):
            qkv, q_norm, k_norm, project, mlp, norm1, norm2 = (
                getattr(block, f"{half}_{name}")
                for name in ("qkv", "q_norm", "k_norm", "out_proj", "mlp", "norm1", "norm2")
            )
            shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = row.chunk(6, dim=-1)
            h = qkv((norm1(x) * (1 + scale) + shift).to(self._dtype))
            x = x + project(self._attend(h, q_norm, k_norm, attend)).float() * gate
            x = x + self._project(mlp, norm2(x) * (1 + mlp_scale) + mlp_shift) * mlp_gate
        for block, row in zip(self.single_blocks, modulation[len(self.double_blocks) :]):
            shift, scale, gate = row.chunk(3, dim=-1)
            h = block.linear1((block.norm(x) * (1 + scale) + shift).to(self._dtype))
            qkv, hidden = h.split((3 * block.feat_dim, block.mlp_hidden_dim), dim=-1)
            h = torch.cat((self._attend(qkv, block.q_norm, block.k_norm, attend), block.mlp_act(hidden)), dim=-1)
            x = x + block.linear2(h).float() * gate
        return x

    def _attend(self, qkv: torch.Tensor, q_norm: Any, k_norm: Any, attend: Attend) -> torch.Tensor:
        q, k, v = qkv.unflatten(-1, (3, self._num_heads, -1)).unbind(2)
        q, k = self.rotary_emb.apply_rotary_emb(q_norm(q.float()), k_norm(k.float()))
        out = attend(*(heads.to(v).transpose(1, 2) for heads in (q, k, v)))
        return out.transpose(1, 2).flatten(2)
