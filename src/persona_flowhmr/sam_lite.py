"""SAM 3D Body Lite as fixed-shape GPU work: person crops in, FlowHMR conditioning tokens out.

Runs the released weights through the same layers as the vendored `SAM3DBody`, without its hundreds of
CPU-GPU syncs per pass, so `cuda_graph.GraphedStage` can replay a whole pass with one launch.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cuda_graph import compiled
from .mhr_rig import MhrKeypointRig

CROP_SIZE = 512
_GRID = 32  # backbone patches per crop side

# cuDNN's attention takes 60% of the time of PyTorch's default pick; the others cover GPUs it does not support.
_ATTENTION_KERNELS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

# Decoder tokens: pose, previous estimate, prompt, two hand boxes, then 70 2D and 70 3D keypoints.
_HAND_BOX_TOKENS = slice(3, 5)
_KEYPOINTS_2D = slice(5, 75)
_LEFT_HIP, _RIGHT_HIP = 9, 10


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
        rope = (self.rope_sin, self.rope_cos)
        for block in self.blocks:
            x = x + block.ls1(block.attn(block.norm1(x).to(self._dtype), rope=rope).float())
            x = x + block.ls2(block.mlp(block.norm2(x).to(self._dtype)).float())
        return self.norm(x[:, self.first_tokens.shape[1] :]).mT.unflatten(2, (_GRID, _GRID))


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
            tokens = torch.cat((previous, prompt, model.hand_box_embedding.weight,
                                part("keypoint_embedding").weight, part("keypoint3d_embedding").weight))  # fmt: skip
            positions = model.hand_pe_layer if suffix else prompts.pe_layer
            pixels = torch.arange(CROP_SIZE, dtype=torch.float32)
            pixels = torch.stack(torch.meshgrid(pixels, pixels, indexing="xy"))[None]
            pixels = F.interpolate(pixels, scale_factor=1 / 16, mode="bilinear", align_corners=False, antialias=True)
        self.register_buffer("initial", initial)
        self.register_buffer("tokens", tokens[None])
        # The previous estimate and the prompt are their own positions; all other tokens start without one.
        self.register_buffer("augment", F.pad(tokens[:2], (0, 0, 1, len(tokens) - 2))[None])
        self.register_buffer("image_positions", positions((_GRID, _GRID)).flatten(1).T[None])
        self.register_buffer("pixels", pixels.flatten(2).mT)
        self.register_buffer("bands", math.pi * torch.linspace(1.0, 32.0, 16))
        self.register_buffer("corners", torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))

    def forward(
        self, features: torch.Tensor, to_crop: torch.Tensor, cameras_k: torch.Tensor, box: torch.Tensor, num_layers: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the pose, prior and hand-box tokens, and the last keypoints and camera the decoder read back.

        `to_crop` are the `(B, 2, 3)` transforms from frame to crop, `cameras_k` the frames' intrinsics, and `box`
        the person boxes `(B, 3)` as center and size. Keypoints are read back between layers, so it takes two or more.
        """
        n = features.shape[0]
        crop_scale, crop_shift = to_crop.diagonal(dim1=1, dim2=2), to_crop[..., 2]
        focal, principal = cameras_k.diagonal(dim1=1, dim2=2)[:, :2], cameras_k[:, :2, 2]
        center, size = box.split((2, 1), dim=1)
        in_frame = (self.pixels - crop_shift[:, None]) / crop_scale[:, None]
        context = self._embed_rays(features, (in_frame - principal[:, None]) / focal[:, None])
        placement = torch.cat((center - principal, size), dim=1) / focal[:, :1]
        first = self.first_token(torch.cat((placement, self.initial.expand(n, -1)), dim=1))
        x = torch.cat((first[:, None], self.tokens.expand(n, -1, -1)), dim=1)
        augment = self.augment.expand(n, -1, -1)
        *layers, last_layer = self.layers[:num_layers]
        for layer in layers:
            x = layer(x, context, augment, self.image_positions)[0]
            pose = self.norm(x[:, 0])
            keypoints = self.rig(self.pose_head(pose) + self.initial[:, :-3])
            camera = self._locate_camera(self.camera_head(pose) + self.initial[:, -3:], focal, principal, center, size)
            points = keypoints + camera[:, None]
            on_crop = points[..., :2] / points[..., 2:] * focal[:, None] + principal[:, None]
            on_crop = (on_crop * crop_scale[:, None] + crop_shift[:, None]) / CROP_SIZE - 0.5
            seen = ((on_crop.abs() <= 0.5).all(-1) & (points[..., 2] >= 1e-5))[..., None]
            sampled = self.keypoint_feature(self._sample(context, on_crop) * seen)
            x = torch.cat(
                (x[:, : _KEYPOINTS_2D.start], x[:, _KEYPOINTS_2D] + sampled, x[:, _KEYPOINTS_2D.stop :]), dim=1
            )
            pelvis = (keypoints[:, _LEFT_HIP] + keypoints[:, _RIGHT_HIP])[:, None] / 2
            positions = (self.keypoint_position(on_crop) * seen, self.keypoint3d_position(keypoints - pelvis))
            augment = torch.cat((augment[:, : _KEYPOINTS_2D.start], *positions), dim=1)
        x = last_layer(x, context, augment, self.image_positions)[0]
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

    def enable_compile(self) -> None:
        """Compile the backbone, which takes most of the GPU time."""
        self.backbone.forward = compiled(self.backbone.forward)

    def _encode(self, crops: torch.Tensor) -> torch.Tensor:
        pixels = (crops.permute(0, 3, 1, 2).contiguous().float() / 255.0 - self.mean) / self.std
        with sdpa_kernel(_ATTENTION_KERNELS, set_priority=True):
            return self.backbone(pixels) + self.no_mask

    def run_body(
        self,
        crops: torch.Tensor,
        to_crop: torch.Tensor,
        cameras_k: torch.Tensor,
        box: torch.Tensor,
        *,
        num_layers: int,
        find_hands: bool,
    ) -> tuple[torch.Tensor, ...]:
        """`(B, 512, 512, 3)` uint8 crops -> body tokens `(B, 1024)`, 70 keypoints and the camera translation.

        With `find_hands`, also the hand boxes `(B, 2, 4)`: left then right, as center and size in crop units.
        """
        tokens, keypoints, camera = self.body(self._encode(crops), to_crop, cameras_k, box, num_layers)
        out = (tokens[:, 0], keypoints, camera)
        return (*out, self.hand_box_head(tokens[:, _HAND_BOX_TOKENS]).sigmoid()) if find_hands else out

    def run_hands(
        self, crops: torch.Tensor, to_crop: torch.Tensor, cameras_k: torch.Tensor, box: torch.Tensor, *, num_layers: int
    ) -> torch.Tensor:
        """Hand crops, left hands mirrored, -> hand tokens `(B, 1024)`."""
        return self.hand(self._encode(crops), to_crop, cameras_k, box, num_layers)[0][:, 0]
