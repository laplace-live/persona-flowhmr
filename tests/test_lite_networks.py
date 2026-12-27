"""The rebuilt networks compute what the vendored ones do, from the same weights."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from persona_flowhmr import perception
from persona_flowhmr.camera_tracker import extract_mhr_body14_cam
from persona_flowhmr.mhr_rig import euler_xyz_from_matrix, matrix_from_euler_xyz
from persona_flowhmr.mmdit_lite import MmditLite
from persona_flowhmr.paths import bootstrap_runtime, is_sam3d_available
from persona_flowhmr.perception import Sam3DStreamExtractor, default_camera_intrinsics, load_sam_network
from persona_flowhmr.sam_lite import _Backbone, _TokenDecoder

bootstrap_runtime()


def _small_mmdit(**overrides: Any) -> Any:
    """FlowHMR's transformer with 64 features and random weights."""
    from flowhmr.network.hymotion_mmdit_for_v2m import HunyuanMotionMMDiT

    settings: dict[str, Any] = {
        "input_dim": 491,
        "feat_dim": 64,
        "ctxt_input_dim": {"camera_R": 9, "feature": 3072},
        "vtxt_input_dim": 768,
        "text_refiner_module": "flowhmr/network/token_refiner.SingleTokenRefiner",
        "text_refiner_cfg": {"num_layers": 2},
        "num_layers": 6,
        "num_heads": 4,
        "mask_mode": "narrowband_v2m",
        "narrowband_length": 0.4,  # in seconds at 30 fps, the others in frames
        "narrowband_v2m_length": 3.0,
        "narrowband_tm_length": 0.0,
        "narrowband_tt_length": 5.0,
        "time_factor": 1000.0,
    }
    torch.manual_seed(0)
    model = HunyuanMotionMMDiT(**settings | overrides).eval()
    with torch.no_grad():
        for param in model.parameters():  # Zero-initialized layers would hide differences in what feeds them.
            if param.ndim > 1:
                param.normal_(std=0.6 / param.shape[-1] ** 0.5)
            else:
                param.add_(0.1 * torch.randn_like(param))
    return model


@pytest.mark.parametrize(
    ("pred_type", "overrides"),
    [
        ("velocity", {}),
        ("x1", {}),
        ("x1raw", {}),
        ("x1", {"narrowband_v2m_length": -1.0, "narrowband_tt_length": None}),  # context visible everywhere
        ("x1", {"narrowband_v2m_length": 0.3, "narrowband_tt_length": 0.0}),  # 0.3 rounds to the same frame only
    ],
)
@torch.no_grad()
def test_mmdit_lite_takes_the_same_euler_steps_as_the_vendored_network(
    pred_type: str, overrides: dict[str, Any]
) -> None:
    model = _small_mmdit(**overrides)
    frames, steps = 24, 5
    feature, camera, noise = torch.randn(frames, 3072), torch.randn(frames, 9), torch.randn(frames, 491)

    x = noise[None]
    everyone = torch.ones(1, frames, dtype=torch.bool)
    times = torch.linspace(0.0, 1.0, steps + 1)
    for start, end in zip(times[:-1], times[1:]):
        pred = model(
            x=x,
            ctxt_input={"feature": feature[None], "camera_R": camera[None]},
            vtxt_input=torch.zeros(1, 1, 768),
            timesteps=start.expand(1),
            x_mask_temporal=everyone,
            ctxt_mask_temporal=everyone,
        )
        velocity = {
            "velocity": pred,
            "x1": (pred - x) / torch.clamp(1.0 - start, min=1.0 / steps),
            "x1raw": pred - noise,
        }[pred_type]
        x = x + (end - start) * velocity

    lite = MmditLite(model, pred_type=pred_type, step_counts=[steps], dtype=torch.float32)
    solved = lite(feature, camera, noise, schedule=lite.schedule(steps), visible=lite.visibility(frames))

    assert (x[0] - noise).abs().mean() > 0.1  # the network did something
    torch.testing.assert_close(solved, x[0], rtol=0, atol=2e-5)


def test_mmdit_lite_refuses_networks_it_would_get_wrong() -> None:
    with pytest.raises(NotImplementedError):  # The context would have to be recomputed in every step.
        MmditLite(_small_mmdit(narrowband_tm_length=3.0), pred_type="x1", step_counts=[2], dtype=torch.float32)
    for unsupported in ({"with_long_skip_connection": True}, {"apply_rope_to_single_branch": False}):
        with pytest.raises(NotImplementedError):
            MmditLite(_small_mmdit(**unsupported), pred_type="x1", step_counts=[2], dtype=torch.float32)
    with pytest.raises(NotImplementedError):
        MmditLite(_small_mmdit(), pred_type="noise", step_counts=[2], dtype=torch.float32)


def test_mmdit_lite_names_the_step_counts_it_can_solve_in() -> None:
    lite = MmditLite(_small_mmdit(), pred_type="x1", step_counts=[5, 2], dtype=torch.float32)
    assert [len(lite.schedule(steps).times) for steps in (2, 5)] == [3, 6]
    with pytest.raises(ValueError, match=r"3 Euler steps .* only with \[2, 5\]"):
        lite.schedule(3)


@torch.no_grad()
def test_sam_backbone_matches_the_vendored_encoder() -> None:
    from dinov3.models.vision_transformer import DinoVisionTransformer

    torch.manual_seed(0)
    encoder = DinoVisionTransformer(
        embed_dim=64,
        depth=3,
        num_heads=2,
        ffn_ratio=6.0,
        layerscale_init=0.5,
        ffn_layer="swiglu",
        n_storage_tokens=4,
        mask_k_bias=True,
        pos_embed_rope_dtype="fp32",
        pos_embed_rope_rescale_coords=2,
    ).eval()
    encoder.init_weights()
    pixels = torch.randn(2, 3, 512, 512)
    expected = encoder.get_intermediate_layers(pixels, n=1, reshape=True, norm=True)[-1]

    torch.testing.assert_close(_Backbone(encoder, torch.float32)(pixels), expected, rtol=0, atol=2e-5)


def test_keypoint_sampling_matches_grid_sample_inside_and_outside_the_crop() -> None:
    torch.manual_seed(0)
    features = torch.randn(2, 8, 32, 32)
    on_crop = torch.rand(2, 200, 2) * 1.3 - 0.65
    expected = F.grid_sample(
        features, on_crop[:, :, None] * 2, mode="bilinear", padding_mode="zeros", align_corners=False
    )

    decoder: Any = SimpleNamespace(corners=torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    sampled = _TokenDecoder._sample(decoder, features.flatten(2).mT, on_crop)

    torch.testing.assert_close(sampled, expected[..., 0].mT, rtol=0, atol=1e-5)


def test_rig_rotations_match_roma() -> None:
    import roma

    torch.manual_seed(0)
    angles = (torch.rand(500, 3, dtype=torch.float64) - 0.5) * torch.tensor([2.0, 0.99, 2.0]) * math.pi
    matrices = roma.euler_to_rotmat("ZYX", angles.flip(-1))

    torch.testing.assert_close(matrix_from_euler_xyz(angles), matrices)
    torch.testing.assert_close(euler_xyz_from_matrix(matrices), angles)

    # In gimbal lock the angles are ambiguous, but must still describe the same rotation.
    angles[:, 1] = math.pi / 2
    locked = matrix_from_euler_xyz(angles)
    torch.testing.assert_close(matrix_from_euler_xyz(euler_xyz_from_matrix(locked)), locked)


@pytest.mark.skipif(not is_sam3d_available(), reason="SAM 3D Body checkpoint not found")
@torch.no_grad()
def test_sam_lite_matches_the_vendored_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Released weights on the CPU in float32, with hands."""
    import sam_3d_body
    from flowhmr.utils.lite_sam_infer import extract_tokens

    rng = np.random.default_rng(0)
    frames = [cv2.resize(rng.integers(0, 256, (9, 16, 3), dtype=np.uint8), (640, 360)) for _ in range(3)]
    boxes = np.array([[200, 20, 420, 350], [90, 60, 300, 300], [330, -10, 660, 365]], dtype=np.float32)
    cameras = np.repeat(default_camera_intrinsics(360, 640)[None], 3, axis=0)
    layers = {"body_decoder_layers": 4, "hand_decoder_layers": 3}

    model, cfg = load_sam_network()
    model.backbone.float()
    model.backbone_dtype = torch.float32
    poses: list[dict[str, torch.Tensor]] = []
    project = model.camera_project
    monkeypatch.setattr(model, "camera_project", lambda *args: poses.append(project(*args)) or poses[-1])
    tokens = extract_tokens(
        sam_3d_body.SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg),
        frames,
        boxes,
        cameras,
        merge_hands=True,
        hand_stride=2,
        **layers,
    )
    keypoints, camera = poses[-1]["pred_keypoints_3d"][:, :70].numpy(), poses[-1]["pred_cam_t"].numpy()

    monkeypatch.setattr(perception, "load_sam_network", lambda *_paths: (model, cfg))
    extractor = Sam3DStreamExtractor(device="cpu", chunk_size=3, hand_mode="full", **layers)
    lite_tokens, lite_camera, lite_joints = extractor.extract_chunk_with_camera(frames, boxes, cameras)

    body, lite_body = tokens[:, :1024], lite_tokens[:, :1024]
    torch.testing.assert_close(lite_body, body, rtol=0, atol=1e-4)
    np.testing.assert_allclose(lite_camera, camera, atol=1e-4)
    np.testing.assert_allclose(lite_joints, extract_mhr_body14_cam(keypoints, camera), atol=1e-4)
    # Hand crops follow predicted boxes, so rounding there can change single pixels by one level.
    torch.testing.assert_close(lite_tokens, tokens, rtol=0, atol=1e-2)
