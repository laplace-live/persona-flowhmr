"""GMR answers as it does in Google's own runtime, and its answers turn into the shapes that moved the face."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import lsq_linear

from persona_flowhmr import gmr_lite
from persona_flowhmr.face import ARKIT_SHAPES, READING_SIZE
from persona_flowhmr.gmr_lite import ArkitShapes, GmrLite, ShapeFit
from persona_flowhmr.paths import FACE_FILES, GNM_HEAD_PATH, GNM_OPENXR_HEAD_PATH, GNM_TO_OPENXR_PATH
from persona_flowhmr.setup_models import is_face_available

needs_face_files = pytest.mark.skipif(not is_face_available(), reason="Needs the files of `setup --face`")


def test_shape_fit_finds_the_best_affordable_weights() -> None:
    rng = np.random.default_rng(0)
    points = 40
    expressions, shapes = rng.normal(size=(12, points, 3)), rng.normal(size=(9, points, 3))
    shapes[1] = shapes[0] + 0.3 * rng.normal(size=(points, 3))  # two that move the face nearly alike
    known = np.arange(9) >= 7
    prices = np.where(np.arange(9) == 1, 0.5, 0.05)
    given = rng.uniform(0, 1, size=(20, 2))
    wanted = rng.uniform(-0.6, 1.4, size=(20, 7))  # Some weights would like to leave 0..1.
    # Expressions that put the known shapes, the wanted ones and something that no shape can do together.
    targets = np.einsum("bs,spd->bpd", np.concatenate((wanted, given), axis=1), shapes)
    expression = np.linalg.lstsq(expressions.reshape(12, -1).T, targets.reshape(20, -1).T, rcond=None)[0].T

    fit = ShapeFit(expressions, shapes, known, prices)
    found = fit(torch.from_numpy(expression).float(), torch.from_numpy(given).float()).numpy()

    # The same as a bounded least-squares problem, with the spring and the prices as rows of their own.
    spring = np.sqrt(gmr_lite._SPRING)
    moves = np.concatenate((shapes[:7].reshape(7, -1).T / np.sqrt(points), spring * np.eye(7)))
    for weights, numbers, others in zip(found, expression, given):
        left = numbers @ expressions.reshape(12, -1) - others @ shapes[7:].reshape(2, -1)
        exact = lsq_linear(moves, np.concatenate((left / np.sqrt(points), -prices[:7] / (2 * spring))), (0, 1)).x
        np.testing.assert_allclose(weights, exact, atol=0.02)


def _drawn_face() -> np.ndarray:
    y, x = (np.mgrid[:252, :252] - 125.5) / 126
    picture = np.full((252, 252, 3), 90.0)
    for cx, cy, rx, ry, color in (
        (0, 0, 0.55, 0.75, (205, 160, 135)),  # the head
        (-0.22, -0.12, 0.11, 0.05, (245, 245, 245)),
        (0.22, -0.12, 0.11, 0.05, (245, 245, 245)),
        (-0.2, -0.12, 0.045, 0.045, (40, 30, 25)),
        (0.24, -0.12, 0.045, 0.045, (40, 30, 25)),
        (-0.22, -0.26, 0.14, 0.025, (70, 45, 35)),  # the brows
        (0.22, -0.26, 0.14, 0.025, (70, 45, 35)),
        (0, 0.12, 0.06, 0.05, (175, 125, 105)),
        (0, 0.36, 0.2, 0.09, (120, 40, 45)),  # the mouth
    ):
        cover = np.exp(-((((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) ** 2))[..., None]
        picture = picture * (1 - cover) + np.array(color) * cover
    return picture.astype(np.uint8)


def _digest(values: torch.Tensor) -> np.ndarray:
    """Four numbers that any change in these would show in."""
    values = values.double().flatten().numpy()
    return values @ np.cos(np.arange(len(values))[:, None] * np.arange(1, 5))


@needs_face_files
def test_networks_answer_as_in_googles_runtime() -> None:
    model = GmrLite(*FACE_FILES, dtype=torch.float32).eval()
    crops = torch.from_numpy(_drawn_face()[None])
    with torch.inference_mode():
        expression, identity, rotations = model.network(crops)
        openxr = model.shapes.mapper(expression)
        reading, facing = model(crops)
    # What LiteRT 2.5 answers for the same picture and files.
    np.testing.assert_allclose(_digest(expression), (-6.5947, 5.8781, 5.3766, 9.1217), atol=2e-3)
    np.testing.assert_allclose(_digest(identity), (47.4006, 18.5156, 5.9833, -125.6114), atol=1e-2)
    np.testing.assert_allclose(_digest(rotations), (1.527, 4.3102, -1.7857, 0.3488), atol=1e-3)
    np.testing.assert_allclose(_digest(openxr), (0.7491, -0.4607, -0.4645, -0.2391), atol=1e-3)
    assert reading.shape == (1, READING_SIZE) and reading[:, :52].min() >= 0 and reading[:, :52].max() <= 1
    np.testing.assert_allclose(facing[0].norm(), 1, atol=1e-5)
    assert facing[0, 2] < -0.9  # The drawn face looks into the camera.


@needs_face_files
def test_one_moved_shape_reads_as_that_shape() -> None:
    with np.load(GNM_HEAD_PATH) as file, np.load(GNM_OPENXR_HEAD_PATH) as openxr_file:
        head = {name: file[name] for name in ("expression_basis", "vertex_group_names", "vertex_groups")}
        openxr_basis = openxr_file["expression_basis"]
    shapes = ArkitShapes(GNM_TO_OPENXR_PATH, head, openxr_basis).eval()

    skin = np.flatnonzero(head["vertex_groups"][list(head["vertex_group_names"]).index("hockey_mask")] > 0.5)
    by_number = head["expression_basis"][:, skin].reshape(len(head["expression_basis"]), -1).T
    for arkit, openxr in (
        ("jawOpen", ["jaw_drop"]),
        ("mouthSmileLeft", ["lip_corner_puller_l"]),
        ("mouthFrownRight", ["lip_corner_depressor_r"]),
        ("mouthUpperUpLeft", ["upper_lip_raiser_l"]),
        ("browDownRight", ["brow_lowerer_r"]),
        ("browInnerUp", ["inner_brow_raiser_l", "inner_brow_raiser_r"]),
        ("cheekSquintLeft", ["cheek_raiser_l"]),
    ):
        moved = sum(openxr_basis[gmr_lite._OPENXR_SHAPES.index(name)][skin] for name in openxr)
        expression = np.linalg.lstsq(by_number, moved.reshape(-1), rcond=None)[0]
        with torch.inference_mode():
            weights = shapes(torch.from_numpy(expression[None]).float())[0].numpy()
        assert ARKIT_SHAPES[weights.argmax()] == arkit and weights.max() > 0.6, arkit
