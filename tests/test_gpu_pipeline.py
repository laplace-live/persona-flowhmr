"""Detector batching and decoding, and running networks compiled and from CUDA graphs."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from persona_flowhmr import cuda_graph, perception
from persona_flowhmr.cuda_graph import GraphedStage, compiled
from persona_flowhmr.paths import bootstrap_runtime
from persona_flowhmr.perception import BatchedYoloxTracker

CPU = torch.device("cpu")
MakeDetector = Callable[..., BatchedYoloxTracker]


@pytest.fixture
def make_detector(monkeypatch: pytest.MonkeyPatch) -> MakeDetector:
    """Builds the detector on the CPU, around any network instead of the checkpoint."""

    def make(model: torch.nn.Module | None = None, **settings: Any) -> BatchedYoloxTracker:
        monkeypatch.setattr(perception, "load_yolox", lambda _ckpt_path: model or torch.nn.Identity())
        return BatchedYoloxTracker(device="cpu", ema_alpha=1.0, **settings)

    return make


def test_detector_decodes_boxes_like_yolox(make_detector: MakeDetector) -> None:
    bootstrap_runtime()
    from yolox.exp import get_exp

    torch.manual_seed(0)
    model = get_exp(exp_name="yolox-nano").get_model().eval()
    images = torch.randint(0, 256, (2, 416, 416, 3), dtype=torch.uint8)
    with torch.no_grad():
        center, size, objectness, classes = model(images.flip(-1).permute(0, 3, 1, 2).float()).split((2, 2, 1, 80), -1)
        model.head.decode_in_inference = False
        decoded = make_detector(model)._detect(images)

    assert decoded.shape == (2, 52 * 52 + 26 * 26 + 13 * 13, 6)
    score, label = classes.max(-1, keepdim=True)
    expected = torch.cat((center - size / 2, center + size / 2, objectness * score, label.float()), dim=-1)
    torch.testing.assert_close(decoded, expected, rtol=1e-5, atol=1e-3)


def test_detector_covers_the_last_frame_and_both_sides_of_a_cut(make_detector: MakeDetector) -> None:
    detector = make_detector()
    cut_at_5 = [i == 5 for i in range(9)]
    assert detector._frames_to_detect(9) == [0, 2, 4, 6, 8]
    assert detector._frames_to_detect(6) == [0, 2, 4, 5]
    assert detector._frames_to_detect(9, cut_at_5) == [0, 2, 4, 5, 6, 8]
    assert make_detector(yolo_stride=1)._frames_to_detect(3) == [0, 1, 2]


@pytest.mark.parametrize("recorded_batch", [2, 5, 8])
def test_detector_runs_any_number_of_frames_in_the_recorded_batch_size(
    recorded_batch: int, make_detector: MakeDetector
) -> None:
    batches: list[int] = []

    def fake_network(images: torch.Tensor) -> torch.Tensor:
        """Finds one person, whose left edge is the frame's brightness."""
        batches.append(len(images))
        assert (images[:, :, 208:] == 114).all()  # portrait frames fill half of the square
        x = images[:, 415, 207, 0].float()
        person = torch.stack((x, x * 0 + 50, x + 100, x * 0 + 200, x * 0 + 1, x * 0), dim=1)
        return torch.stack((person, person * 0), dim=1)

    detector = make_detector()
    detector._run_detector = fake_network  # type: ignore[assignment]
    detector._batch_size = recorded_batch
    frames = [np.full((832, 416, 3), 10 + 2 * i, dtype=np.uint8) for i in range(9)]
    cut_at_5 = [i == 5 for i in range(9)]
    boxes = detector.detect_and_track_batch(frames, reset_flags=cut_at_5)

    assert set(batches) == {recorded_batch}
    assert len(batches) == -(-6 // recorded_batch)  # frames 0, 2, 4, 5, 6 and 8
    np.testing.assert_allclose(boxes[:, 0], [2 * (10 + 2 * i) for i in range(9)], atol=1e-3)


def test_stage_without_a_gpu_calls_the_function_and_keeps_its_own_inputs() -> None:
    def halve_in_place(x: torch.Tensor) -> torch.Tensor:
        return x.mul_(0.5)

    stage = GraphedStage(halve_in_place, CPU)
    for value in (2.0, 8.0):
        mine = torch.full((3,), value)
        assert stage(mine).tolist() == [value / 2] * 3
        assert mine.tolist() == [value] * 3
    assert stage(torch.full((5,), 4.0)).tolist() == [2.0] * 5


@pytest.mark.parametrize(
    "error", [torch._dynamo.exc.Unsupported, torch._dynamo.exc.FailOnRecompileLimitHit, FileNotFoundError]
)
def test_failed_compilation_falls_back_once_and_for_good(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts = []

    def broken_compile(fn: Any, **_options: Any) -> Any:
        def fast(*_args: Any) -> Any:
            attempts.append(1)
            raise error("cannot compile this")

        return fast

    monkeypatch.setattr(torch, "compile", broken_compile)
    double = compiled(lambda x: 2 * x)
    with caplog.at_level(logging.WARNING, logger=cuda_graph.__name__):
        assert [double(1), double(2), double(3)] == [2, 4, 6]
    assert len(attempts) == 1
    assert [record.args for record in caplog.records] == [(f"{error.__name__}: cannot compile this",)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs an NVIDIA GPU")
def test_stage_replays_new_inputs_without_calling_the_function_again() -> None:
    gpu = torch.device("cuda")
    weights = torch.randn(64, 64, device=gpu)
    calls = []

    def network(x: torch.Tensor) -> torch.Tensor:
        calls.append(len(x))
        return (x.float() @ weights).relu().sum(-1)

    stage = GraphedStage(network, gpu)
    for batch in (4, 7, 4, 4, 7):
        x = torch.randn(batch, 64)
        torch.testing.assert_close(stage(x), (x.to(gpu) @ weights).relu().sum(-1).cpu())
    assert calls == [4, 4, 4, 7, 7, 7]  # two rehearsals and a recording for each shape
