"""Finding the head in a frame, cutting it out, and telling when there is a face to read."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from persona_flowhmr import face_reader
from persona_flowhmr.face import READING_SIZE
from persona_flowhmr.face_reader import FaceReader, crop_face, locate_heads

WIDTH, HEIGHT, FOCAL = 1280, 720, 1000.0
CAMERA_K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]], dtype=np.float32)
FACING_CAMERA = np.diag([1.0, -1.0, -1.0])  # GNM's axes for someone who looks straight into the camera


def _head_points(place, *, turned=(0.0, 0.0)) -> np.ndarray:
    """Nose, eyes and ears of a head at `place`, turned by (yaw, pitch) degrees to its own left and up."""
    turn = FACING_CAMERA @ Rotation.from_euler("YX", (turned[0], -turned[1]), degrees=True).as_matrix()
    return (face_reader._LANDMARKS - face_reader._HEAD_CENTER) @ turn.T + place


def _locate(place, **kwargs) -> tuple[np.ndarray, float, np.ndarray]:
    (head,) = locate_heads(_head_points(place, **kwargs)[None], CAMERA_K[None])
    return head[:2], head[2], head[3:]


def test_crop_is_a_square_around_the_whole_head() -> None:
    at, side, facing = _locate((0.3, -0.1, 2.0))
    np.testing.assert_allclose(at, (WIDTH / 2 + 150, HEIGHT / 2 - 50), atol=0.5)
    assert side == pytest.approx(2 * 1.2 * 0.1564 * FOCAL / 2.0, rel=0.02)
    # They look straight ahead, which from the side they are on is a bit past the camera.
    assert face_reader._off_camera(facing) == pytest.approx(np.degrees(np.arctan(np.hypot(0.3, 0.1) / 2)), abs=0.5)

    # SAM 3D Body may take someone for smaller and closer, which looks the same.
    points = _head_points((0.3, -0.1, 2.0))
    np.testing.assert_allclose(*locate_heads(np.stack((points, 0.8 * points)), CAMERA_K[None].repeat(2, 0)), atol=1e-6)


@pytest.mark.parametrize("yaw", [-70.0, 0.0, 40.0])
def test_direction_of_the_face(yaw: float) -> None:
    _, _, (right, down, ahead) = _locate((0.0, 0.0, 2.0), turned=(yaw, 20.0))
    # Their left is on the right of the picture.
    assert np.degrees(np.arctan2(right, -ahead)) == pytest.approx(yaw, abs=1e-3)
    assert np.degrees(np.arcsin(-down)) == pytest.approx(20.0, abs=1e-3)


@pytest.mark.parametrize("side", [90.0, 252.0, 700.0])
def test_crop_keeps_every_point_in_its_place(side: float) -> None:
    rows, columns = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32) + 0.5
    x, y = 640.25, 361.5
    crop = crop_face(np.stack((columns, rows), axis=-1), x, y, side)
    offsets = (np.arange(252) - 125.5) * side / 252
    np.testing.assert_allclose(crop[:, :, 0], np.tile(x + offsets, (252, 1)), atol=0.05)
    np.testing.assert_allclose(crop[:, :, 1], np.tile((y + offsets)[:, None], 252), atol=0.05)


def test_crop_of_a_large_face_averages_its_pixels() -> None:
    rows, columns = np.mgrid[:HEIGHT, :WIDTH]
    checkered = ((rows + columns) % 2 * 200).astype(np.uint8)[..., None].repeat(3, axis=2)
    np.testing.assert_allclose(crop_face(checkered, 640.5, 360.5, 2 * 252), 100, atol=1)


def test_crop_repeats_the_edge_of_the_picture() -> None:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:4], frame[:, -4:] = 100, 200
    crop = crop_face(frame, WIDTH - 1, 1.0, 600.0)
    assert crop.shape == (252, 252, 3)
    assert (crop[:120, :120] == 100).all() and (crop[140:, 140:] == 200).all() and (crop[140:, :110] == 0).all()


class _FakeGmr(torch.nn.Module):
    """Reads how bright a crop is, in a face that looks where the test says."""

    facing = (0.0, 0.0, -1.0)

    def __init__(self, *_files: object, dtype: torch.dtype) -> None:
        super().__init__()
        self.batches: list[int] = []

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.batches.append(int((crops.flatten(1).amax(1) > 0).sum()))
        reading = torch.zeros(len(crops), READING_SIZE)
        reading[:, 0] = crops.float().mean((1, 2, 3))
        return reading, torch.tensor([self.facing]).expand(len(crops), 3)


@pytest.fixture
def make_reader(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FaceReader]:
    def make(batch_size: int = 1) -> FaceReader:
        monkeypatch.setattr(face_reader, "is_face_available", lambda: True)
        monkeypatch.setattr(face_reader, "GmrLite", _FakeGmr)
        reader = FaceReader(device="cpu")
        reader.configure(batch_size)
        return reader

    return make


def _read(reader: FaceReader, places, *, frame=None, first=0, shots=None, keyframes=None, lost=None, turned=(0.0, 0.0)):
    n = len(places)
    seen = list(range(n)) if keyframes is None else keyframes
    points = np.stack([_head_points(places[i], turned=turned) for i in seen])
    return reader.read_batch(
        [np.full((HEIGHT, WIDTH, 3), 50, dtype=np.uint8) if frame is None else frame] * n,
        list(range(first, first + n)),
        [0] * n if shots is None else shots,
        np.zeros(n, dtype=bool) if lost is None else np.array(lost),
        keyframes=seen,
        head_points=points,
        cameras_k=CAMERA_K[None].repeat(len(seen), 0),
    )


def test_missing_files_name_the_command_that_gets_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(face_reader, "is_face_available", lambda: False)
    with pytest.raises(FileNotFoundError, match="setup --face"):
        FaceReader(device="cpu")


def test_heads_move_evenly_between_the_frames_that_sam_looks_at(make_reader: Callable[..., FaceReader]) -> None:
    reader = make_reader(6)
    ramp = np.broadcast_to((np.arange(WIDTH) // 8).astype(np.uint8)[None, :, None], (HEIGHT, WIDTH, 3))
    places = [(0.08 * i, 0.0, 2.0) for i in range(8)]  # 40 pixels a frame, or 5 levels of the ramp
    first = _read(reader, places[:6], frame=ramp, keyframes=[0, 5])
    second = _read(reader, places[6:], frame=ramp, first=6, keyframes=[1])  # from the last one of the batch before
    brightness = [reading[0] for reading in first + second]
    np.testing.assert_allclose(np.diff(brightness), 5, atol=0.1)

    # But no head moves from one shot into the next.
    here, there = (-0.6, 0.0, 2.0), (0.6, 0.0, 2.0)
    cut = _read(reader, [here, here, there, there], frame=ramp, first=8, shots=[0, 0, 1, 1], keyframes=[0, 2])
    brightness = [reading[0] for reading in cut]
    assert brightness[0] == brightness[1] < brightness[2] - 50 and brightness[2] == brightness[3]


@pytest.mark.parametrize(
    ("place", "options", "state", "asked"),
    [
        ((0.0, 0.0, 2.0), {}, "reading", True),
        ((0.0, 0.0, 2.0), {"lost": [True]}, "not_in_view", False),
        ((1.28, 0.0, 2.0), {}, "not_in_view", False),  # half of the face is past the edge
        ((0.0, 0.0, 9.0), {}, "too_small", False),
        ((0.0, 0.0, 2.0), {"turned": (150.0, 0.0)}, "turned_away", False),
        ((0.0, 0.0, 2.0), {"turned": (80.0, 0.0)}, "turned_away", True),  # GMR says that it looks into the camera
    ],
)
def test_only_faces_in_sight_are_read(make_reader, place, options, state, asked) -> None:
    reader = make_reader()
    (reading,) = _read(reader, [place], **options)
    assert reader.state == state and (reading is not None) == (state == "reading")
    assert reader._run._fn.batches == ([1] if asked else [])


def test_face_at_the_limit_does_not_flicker(make_reader: Callable[..., FaceReader]) -> None:
    reader = make_reader()
    near, limit, far = ((0.0, 0.0, z) for z in (5.0, 6.4, 7.5))
    states = []
    for i, place in enumerate((limit, near, limit, limit, far, limit)):
        _read(reader, [place], first=i)
        states.append(reader.state)
    assert states == ["too_small", "reading", "reading", "reading", "too_small", "too_small"]


def test_new_stream_forgets_the_last_one(make_reader: Callable[..., FaceReader]) -> None:
    reader = make_reader()
    _read(reader, [(0.0, 0.0, 2.0)], first=900)
    reader.configure(2)
    assert reader.state == "not_in_view"
    readings = _read(reader, [(0.0, 0.0, 2.0)] * 2, keyframes=[1])
    assert all(reading is not None for reading in readings)
