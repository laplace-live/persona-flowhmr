"""SAM 3D Body Lite as fixed-shape GPU work: person crops in, FlowHMR conditioning tokens out.

Runs the released weights through the same layers as the vendored `SAM3DBody`, without its hundreds of
CPU-GPU syncs per pass, so `cuda_graph.GraphedStage` can replay a whole pass with one launch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .mhr_rig import MhrKeypointRig

Backbone = Callable[[torch.Tensor], torch.Tensor]

CROP_SIZE = 512
_GRID = 32  # backbone patches per crop side

# cuDNN's attention takes 60% of the time of PyTorch's default pick; the others cover GPUs it does not support.
_ATTENTION_KERNELS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

# Decoder tokens: pose, previous estimate, prompt, two hand boxes, then 70 2D and 70 3D keypoints.
_HAND_BOX_TOKENS = slice(3, 5)
_KEYPOINTS_2D = slice(5, 75)
_LEFT_HIP, _RIGHT_HIP = 9, 10

# Columns of the per-crop geometry: where the crop sits in the frame, the frame's intrinsics, and the person box.
GEOMETRY_COLUMNS = (2, 2, 2, 2, 2, 1)  # crop scale, crop shift, focal, principal point, box center, box size


class _Backbone(nn.Module):
    """SAM 3D Body's DINOv3 encoder: `(B, 3, 512, 512)` pixels -> `(B, 1280, 32, 32)` features, both float32.

    Matrix products run in `dtype`, but the token stream stays in float32. The vendored encoder runs the
    stream in BF16 too, and rounding it to 8 bits after each of 64 layers moves the keypoints by 1 mm on
    average. FP16 products on a float32 stream cost as much and move them by 0.1 mm. The products stay below
    4,500, far from FP16's limit of 65,504; the stream reaches 55,000.
    """

    def __init__(self, encoder: Any, dtype: torch.dtype) -> None:
        super().__init__()
        self._dtype = dtype
        sin, cos = encoder.rope_embed(H=_GRID, W=_GRID)
        self.register_buffer("rope_sin", sin.float())
        self.register_buffer("rope_cos", cos.float())
        self.register_buffer(
            "first_tokens", torch.cat((encoder.cls_token, encoder.storage_tokens), dim=1).detach().float()
        )
        self.patches = encoder.patch_embed.proj.to(dtype)
        self.blocks = encoder.blocks.to(dtype)
        for block in self.blocks:
            for part in (block.norm1, block.ls1, block.norm2, block.ls2):
                part.float()
        self.norm = encoder.norm.float()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.patches(pixels.to(self._dtype)).flatten(2).mT.float()
        x = torch.cat((self.first_tokens.expand(x.shape[0], -1, -1), x), dim=1)
        for block in self.blocks:
            x = x + block.ls1(self._attend(block.attn, block.norm1(x).to(self._dtype)).float())
            h = block.norm2(x).to(self._dtype)
            x = x + block.ls2(block.mlp.w3(F.silu(block.mlp.w1(h)) * block.mlp.w2(h)).float())
        return self.norm(x[:, self.first_tokens.shape[1] :]).mT.unflatten(2, (_GRID, _GRID))

    def _attend(self, attn: Any, h: torch.Tensor) -> torch.Tensor:
        q, k, v = attn.qkv(h).unflatten(2, (3, attn.num_heads, -1)).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(self._rotate(q), self._rotate(k), v)
        return attn.proj(h.transpose(1, 2).flatten(2))

    def _rotate(self, heads: torch.Tensor) -> torch.Tensor:
        """Rotary position embedding of the patch tokens."""
        first, patches = heads.split((self.first_tokens.shape[1], _GRID * _GRID), dim=2)
        a, b = patches.float().chunk(2, dim=-1)
        rotated = patches.float() * self.rope_cos + torch.cat((-b, a), dim=-1) * self.rope_sin
        return torch.cat((first, rotated.to(heads.dtype)), dim=2)


class _TokenDecoder(nn.Module):
    """SAM 3D Body's body decoder, or its hand decoder with `suffix="_hand"`."""

    def __init__(self, model: Any, suffix: str = "") -> None:
        super().__init__()

        def part(name: str) -> Any:
            return getattr(model, name + suffix)

        prompts = model.prompt_encoder
        self.layers = part("decoder").layers
        self.norm = part("decoder").norm_final
        self.pose_head = part("head_pose").proj
        self.camera_head = part("head_camera").proj
        self.rig = MhrKeypointRig(part("head_pose"))
        self.first_token = part("init_to_token_mhr")
        self.ray_conv = part("ray_cond_emb").conv
        self.ray_norm = part("ray_cond_emb").norm
        self.keypoint_position = part("keypoint_posemb_linear")
        self.keypoint_feature = part("keypoint_feat_linear")
        self.keypoint3d_position = part("keypoint3d_posemb_linear")
        self._box_scale = float(part("head_camera").default_scale_factor)

        with torch.no_grad():
            initial = torch.cat((part("init_pose").weight, part("init_camera").weight), dim=1)
            previous = part("prev_to_token_mhr")(initial)
            prompt = model.prompt_to_token(prompts.invalid_point_embed.weight)
            tokens = (previous, prompt, model.hand_box_embedding.weight,
                      part("keypoint_embedding").weight, part("keypoint3d_embedding").weight)  # fmt: skip
            positions = model.hand_pe_layer if suffix else prompts.pe_layer
            pixels = torch.arange(CROP_SIZE, dtype=torch.float32)
            pixels = torch.stack(torch.meshgrid(pixels, pixels, indexing="xy"))[None]
            pixels = F.interpolate(pixels, scale_factor=1 / 16, mode="bilinear", align_corners=False, antialias=True)
        self.register_buffer("initial", initial.detach().clone())
        self.register_buffer("tokens", torch.cat(tokens).detach()[None])
        self.register_buffer("augment", torch.cat((torch.zeros_like(previous), previous, prompt)).detach()[None])
        self.register_buffer("image_positions", positions((_GRID, _GRID)).flatten(1).T[None])
        self.register_buffer("pixels", pixels.flatten(2).mT)
        self.register_buffer("bands", math.pi * torch.linspace(1.0, 32.0, 16))
        self.register_buffer("corners", torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))

    def forward(
        self, features: torch.Tensor, geometry: torch.Tensor, num_layers: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the pose, prior and hand-box tokens, and the last keypoints and camera the decoder read back."""
        n = features.shape[0]
        crop_scale, crop_shift, focal, principal, center, size = geometry.split(GEOMETRY_COLUMNS, dim=1)
        in_frame = (self.pixels - crop_shift[:, None]) / crop_scale[:, None]
        context = self._embed_rays(features, (in_frame - principal[:, None]) / focal[:, None])
        placement = torch.cat((center - principal, size), dim=1) / focal[:, :1]
        first = self.first_token(torch.cat((placement, self.initial.expand(n, -1)), dim=1))
        x = torch.cat((first[:, None], self.tokens.expand(n, -1, -1)), dim=1)
        fixed = F.pad(self.augment, (0, 0, 0, _HAND_BOX_TOKENS.stop - 3)).expand(n, -1, -1)
        augment = F.pad(fixed, (0, 0, 0, x.shape[1] - fixed.shape[1]))

        keypoints = camera = None
        for i, layer in enumerate(self.layers[:num_layers]):
            x = self._run_layer(layer, x, context, augment)
            if i == num_layers - 1 and keypoints is not None:
                break
            pose = self.norm(x[:, 0])
            keypoints = self.rig(self.pose_head(pose) + self.initial[:, :-3])
            camera = self._locate_camera(self.camera_head(pose) + self.initial[:, -3:], focal, principal, center, size)
            if i == num_layers - 1:
                break
            points = keypoints + camera[:, None]
            on_crop = points[..., :2] / points[..., 2:] * focal[:, None] + principal[:, None]
            on_crop = (on_crop * crop_scale[:, None] + crop_shift[:, None]) / CROP_SIZE - 0.5
            seen = ((on_crop.abs() <= 0.5).all(-1) & (points[..., 2] >= 1e-5))[..., None]
            sampled = self.keypoint_feature(self._sample(context, on_crop) * seen)
            x = torch.cat(
                (x[:, : _KEYPOINTS_2D.start], x[:, _KEYPOINTS_2D] + sampled, x[:, _KEYPOINTS_2D.stop :]), dim=1
            )
            pelvis = (keypoints[:, _LEFT_HIP] + keypoints[:, _RIGHT_HIP])[:, None] / 2
            augment = torch.cat(
                (fixed, self.keypoint_position(on_crop) * seen, self.keypoint3d_position(keypoints - pelvis)), dim=1
            )
        return self.norm(x[:, : _HAND_BOX_TOKENS.stop]), keypoints, camera

    def _embed_rays(self, features: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
        """Mix the camera ray through each patch, `(B, 1024, 2)`, into the backbone features."""
        rays = F.pad(rays, (0, 1), value=1.0)
        phase = (rays[..., None] * self.bands).flatten(2)
        encoded = torch.cat((rays, phase.sin(), phase.cos()), dim=-1).mT.unflatten(2, (_GRID, _GRID))
        return self.ray_norm(self.ray_conv(torch.cat((features, encoded), dim=1))).flatten(2).mT

    def _sample(self, context: torch.Tensor, on_crop: torch.Tensor) -> torch.Tensor:
        """Bilinear features at `(B, K, 2)` crop positions in -0.5..0.5, fading to zero past the outer patches.

        Same result as `F.grid_sample`, whose kernel takes 20 times longer for this few points.
        """
        at = (on_crop + 0.5) * _GRID - 0.5
        patches = at.floor()[:, :, None] + self.corners
        weights = (1.0 - (at[:, :, None] - patches).abs()).prod(-1) * ((patches >= 0) & (patches < _GRID)).all(-1)
        patches = patches.clamp(0, _GRID - 1).long()
        index = (patches[..., 1] * _GRID + patches[..., 0]).flatten(1)
        picked = context.gather(1, index[..., None].expand(-1, -1, context.shape[-1]))
        return (picked.unflatten(1, (-1, 4)) * weights[..., None]).sum(2)

    def _run_layer(self, layer: Any, x: torch.Tensor, context: torch.Tensor, augment: torch.Tensor) -> torch.Tensor:
        """The vendored `TransformerDecoderLayer.forward`, computing each normalization once."""
        augment = layer.ln_pe_1(augment)
        values = layer.ln1(x)
        queries = values if layer.skip_first_pe else values + augment
        x = x + layer.self_attn(queries, queries, values)
        values = layer.ln2_2(context)
        x = x + layer.cross_attn(layer.ln2_1(x) + augment, values + layer.ln_pe_2(self.image_positions), values)
        return layer.ffn(layer.ln3(x), identity=x)

    def _locate_camera(
        self,
        camera: torch.Tensor,
        focal: torch.Tensor,
        principal: torch.Tensor,
        center: torch.Tensor,
        size: torch.Tensor,
    ) -> torch.Tensor:
        """Weak-perspective `(scale, x, y)` in the person box -> `(B, 3)` translation in the frame's camera."""
        scale, tx, ty = camera[:, :1], camera[:, 1:2], camera[:, 2:]
        extent = size * -scale * self._box_scale + 1e-8
        return torch.cat(
            (torch.cat((tx, -ty), dim=1) + 2 * (center - principal) / extent, 2 * focal[:, :1] / extent), dim=1
        )


class SamLite(nn.Module):
    """The parts of a loaded `SAM3DBody` that FlowHMR's conditioning tokens depend on.

    Takes over the weights of `model`, which can't be used afterwards. `backbone_dtype` is the precision of the
    backbone's matrix products.
    """

    def __init__(self, model: Any, *, backbone_dtype: torch.dtype) -> None:
        super().__init__()
        self.backbone = _Backbone(model.backbone.encoder, backbone_dtype)
        self.body = _TokenDecoder(model)
        self.hand = _TokenDecoder(model, "_hand")
        self.hand_box_head = model.bbox_embed
        self.register_buffer("mean", model.image_mean.detach().clone())
        self.register_buffer("std", model.image_std.detach().clone())
        self.register_buffer("no_mask", model.prompt_encoder.no_mask_embed.weight.detach().view(-1, 1, 1).clone())

    def _encode(self, crops: torch.Tensor, backbone: Backbone) -> torch.Tensor:
        pixels = (crops.permute(0, 3, 1, 2).contiguous().float() / 255.0 - self.mean) / self.std
        with sdpa_kernel(_ATTENTION_KERNELS, set_priority=True):
            return backbone(pixels) + self.no_mask

    def run_body(
        self,
        crops: torch.Tensor,
        geometry: torch.Tensor,
        *,
        backbone: Backbone,
        num_layers: int,
        find_hands: bool,
    ) -> tuple[torch.Tensor, ...]:
        """`(B, 512, 512, 3)` uint8 crops -> body tokens `(B, 1024)`, 70 keypoints and the camera translation.

        With `find_hands`, also the hand boxes `(B, 2, 4)`: left then right, as center and size in crop units.
        `backbone` is `self.backbone` or a compiled version of it.
        """
        tokens, keypoints, camera = self.body(self._encode(crops, backbone), geometry, num_layers)
        out = (tokens[:, 0], keypoints, camera)
        return (*out, self.hand_box_head(tokens[:, _HAND_BOX_TOKENS]).sigmoid()) if find_hands else out

    def run_hands(
        self, crops: torch.Tensor, geometry: torch.Tensor, *, backbone: Backbone, num_layers: int
    ) -> torch.Tensor:
        """Hand crops, left hands mirrored, -> hand tokens `(B, 1024)`."""
        return self.hand(self._encode(crops, backbone), geometry, num_layers)[0][:, 0]
