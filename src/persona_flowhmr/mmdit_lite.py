"""FlowHMR's motion transformer as fixed-shape GPU work: one conditioning window in, its motion latents out.

Runs the released weights through the same layers as the vendored `HunyuanMotionMMDiT`, in an order that takes
less GPU work:

- The context (SAM 3D Body tokens and camera) never attends to the motion, so its half of the transformer runs
  once per window, with all Euler steps in one batch, and each step only runs the motion half against it.
- The timestep modulation is the same in every window, so the CPU computes it once per step count. Its weights,
  a quarter of the network, never reach the GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

Attend = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True, slots=True)
class EulerSchedule:
    """The steps from noise to motion, and what the network derives from their times alone, with one row per step."""

    times: list[float]
    refiner_time: torch.Tensor
    motion: list[torch.Tensor]  # modulation of each block's motion half
    context: list[torch.Tensor]  # modulation of each block's context half
    final: torch.Tensor


class MmditLite(nn.Module):
    """The parts of a loaded `HunyuanMotionMMDiT` that run in every window.

    Takes over the weights of `model`, which can't be used afterwards. Matrix products run in `dtype` and
    everything between them in float32.
    """

    def __init__(self, model: Any, *, pred_type: str, dtype: torch.dtype) -> None:
        super().__init__()
        if pred_type not in ("velocity", "x1", "x1raw"):
            raise NotImplementedError(f"Unsupported pred_type: {pred_type}")
        if model.mask_mode != "narrowband_v2m" or model.narrowband_tm_length != 0 or model.insert_start_token:
            raise NotImplementedError("Only FlowHMR's context stream that ignores the motion is supported")
        self._pred_type = pred_type
        self._dtype = dtype
        # Kept out of the module, so that `.to(device)` leaves them on the CPU.
        self._time_encoders = (model.timestep_encoder, model.vtxt_encoder, model.text_refiner.timestep_encoder)
        self._modulations = (
            [b.motion_mod for b in model.double_blocks] + [b.modulation for b in model.single_blocks],
            [b.text_mod for b in model.double_blocks] + [b.modulation for b in model.single_blocks],
            model.final_layer.adaLN_modulation,
        )
        self._vtxt_dim = model.vtxt_input_dim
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

        block = model.double_blocks[0]
        self._num_heads = block.num_heads
        rope_cos, rope_sin = block.rotary_emb.freqs_cis
        self.register_buffer("rope_cos", rope_cos.clone(), persistent=False)
        self.register_buffer("rope_sin", rope_sin.clone(), persistent=False)
        for block in (*model.double_blocks, *model.single_blocks):
            del block.rotary_emb
        self._motion_band = round(model.narrowband_length)
        self._context_band = round(model.narrowband_v2m_length)
        self._context_self_band = round(
            model.narrowband_v2m_length if model.narrowband_tt_length is None else model.narrowband_tt_length
        )

    @torch.no_grad()
    def schedule(self, num_steps: int) -> EulerSchedule:
        """Precompute `num_steps` uniform Euler steps."""
        device = self.rope_cos.device
        times = torch.linspace(0.0, 1.0, num_steps + 1)
        encode_time, encode_vtxt, encode_refiner_time = self._time_encoders
        adapter = encode_time(times[:-1]) + encode_vtxt(torch.zeros(1, 1, self._vtxt_dim))
        motion, context, final = self._modulations
        return EulerSchedule(
            times=times.tolist(),
            refiner_time=encode_refiner_time(times[:-1]).to(device),
            motion=[modulation(adapter).to(device) for modulation in motion],
            context=[modulation(adapter).to(device) for modulation in context],
            final=final(adapter).to(device),
        )

    def visibility(self, num_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Which keys each frame attends to: `(W, 2 W)` motion to motion and context, `(W, W)` context to context."""
        frames = torch.arange(num_frames, device=self.rope_cos.device)
        distance = (frames[:, None] - frames).abs()
        to_motion, to_context = distance <= self._motion_band, distance <= self._context_band
        return torch.cat((to_motion, to_context), dim=1), distance <= self._context_self_band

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
        # Fused attention kernels are no faster on windows this short, and FlowHMR avoids them with masks.
        with sdpa_kernel(SDPBackend.MATH):
            return self._solve(feature, camera, noise, schedule, visible)

    def _solve(
        self,
        feature: torch.Tensor,
        camera: torch.Tensor,
        noise: torch.Tensor,
        schedule: EulerSchedule,
        visible: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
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
        q, k, v = qkv.unflatten(-1, (3, self._num_heads, -1)).permute(2, 0, 3, 1, 4)
        out = attend(self._rotate(q_norm(q.float())).to(v), self._rotate(k_norm(k.float())).to(v), v)
        return out.transpose(1, 2).flatten(2)

    def _rotate(self, heads: torch.Tensor) -> torch.Tensor:
        """Rotary position embedding, from frame 0 of the window in both halves."""
        num_frames = heads.shape[2]
        a, b = heads.unflatten(-1, (-1, 2)).unbind(-1)
        turned = torch.stack((-b, a), dim=-1).flatten(-2)
        return heads * self.rope_cos[:num_frames] + turned * self.rope_sin[:num_frames]
