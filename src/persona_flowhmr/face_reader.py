"""Reads the tracked person's face in every video frame: finds the head, cuts it out and shows it to GMR."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
import torch

from .cuda_graph import GraphedStage
from .gmr_lite import FACE_CROP_SIZE, GmrLite
from .paths import FACE_FILES, GNM_DIR, is_face_available

FaceState = Literal["off", "not_in_view", "too_small", "turned_away", "reading"]

# Nose, eyes and ears on GNM's head, where SAM 3D Body puts its keypoints, and an ellipsoid around the head. In
# metres, with x to the person's left, y up and z out of the face.
_LANDMARKS = np.array(
    [[0.0, 0.268, 0.1465], [0.031, 0.303, 0.111], [-0.031, 0.303, 0.111], [0.085, 0.272, 0.015], [-0.085, 0.272, 0.015]]
)
_HEAD_CENTER, _HEAD_RADII = np.array([0.0, 0.2446, 0.0136]), np.array([0.1241, 0.1564, 0.1438])
_CROP_MARGIN = 1.2  # what GMR was trained on
_INNER_FACE = 0.18  # How far the brows and the chin are from the head's center, in sides of the crop.

# When a face can be read. A face that was read in the last frame stays readable a bit longer, so that one at the limit
# doesn't flicker. Sides are those of the crop in pixels, and angles are between the face and the line of sight.
_MIN_SIDE, _MIN_SIDE_TO_KEEP = 64.0, 52.0
_MAX_ANGLE, _MAX_ANGLE_TO_KEEP = 65.0, 75.0
_MAX_BODY_ANGLE = 110.0  # by SAM 3D Body's coarser estimate, before asking GMR
_MAX_DISAGREEMENT = 45.0  # between the two


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _off_camera(facing: np.ndarray) -> np.ndarray:
    """Degrees between the directions `(..., 3)` in which faces look and the camera."""
    return np.degrees(np.arccos(np.clip(-_unit(facing)[..., 2], -1.0, 1.0)))


def _is_visible(facing: np.ndarray, body_facing: np.ndarray, *, keep: bool) -> bool:
    """Whether GMR saw a face rather than made one up: it is turned to the camera, and SAM 3D Body roughly agrees."""
    disagreement = np.degrees(np.arccos(np.clip(facing @ _unit(body_facing), -1.0, 1.0)))
    return _off_camera(facing) <= (_MAX_ANGLE_TO_KEEP if keep else _MAX_ANGLE) and disagreement <= _MAX_DISAGREEMENT


def locate_heads(points: np.ndarray, cameras_k: np.ndarray) -> np.ndarray:
    """SAM 3D Body's `(N, 5, 3)` nose, eyes and ears -> `(N, 6)`: where the head is in the picture, and its direction.

    The first three are the center and the side of the square that GMR wants, in pixels. The others are the direction
    in which the face looks, seen along the line of sight: x right, y down, and -z into the camera.
    """
    points, cameras_k = points.astype(np.float64), cameras_k.astype(np.float64)
    anchor, center = _LANDMARKS.mean(axis=0), points.mean(axis=1)
    model, seen = _LANDMARKS - anchor, points - center[:, None]
    # The rotation and the scale that lay GNM's landmarks best over these.
    u, _, vt = np.linalg.svd(model.T @ seen)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    to_camera = (u @ vt).transpose(0, 2, 1)
    scale = np.linalg.norm(seen, axis=(1, 2)) / np.linalg.norm(model)

    head = center + scale[:, None] * (to_camera @ (_HEAD_CENTER - anchor))
    radii = scale[:, None] * np.linalg.norm(to_camera * _HEAD_RADII, axis=2)[:, :2]
    focal, principal = cameras_k.diagonal(axis1=1, axis2=2)[:, :2], cameras_k[:, :2, 2]
    at = head[:, :2] / head[:, 2:] * focal + principal
    side = 2.0 * _CROP_MARGIN * (radii * focal).max(axis=1, keepdims=True) / head[:, 2:]

    ahead = _unit(head)
    right = _unit(np.cross([0.0, 1.0, 0.0], ahead))
    view = np.stack((right, np.cross(ahead, right), ahead), axis=1)
    facing = (view @ to_camera[:, :, 2:])[..., 0]
    return np.concatenate((at, side, facing), axis=1)


def crop_face(frame: np.ndarray, x: float, y: float, side: float) -> np.ndarray:
    """The square around `(x, y)`, scaled to the size that GMR takes. Pixels past the edge repeat the edge."""
    shrink = int(side // FACE_CROP_SIZE)
    if shrink > 1:  # Bilinear sampling would skip pixels, so average them first.
        h, w = frame.shape[:2]
        left, top = max(0, int(x - side / 2) - shrink), max(0, int(y - side / 2) - shrink)
        frame = frame[top : min(h, int(y + side / 2) + shrink), left : min(w, int(x + side / 2) + shrink)]
        size = (frame.shape[1] // shrink, frame.shape[0] // shrink)
        frame = cv2.resize(frame[: size[1] * shrink, : size[0] * shrink], size, interpolation=cv2.INTER_AREA)
        x, y, side = (x - left) / shrink, (y - top) / shrink, side / shrink
    zoom = FACE_CROP_SIZE / side
    to_crop = np.array([[zoom, 0, (0.5 - x) * zoom], [0, zoom, (0.5 - y) * zoom]])
    to_crop[:, 2] += (FACE_CROP_SIZE - 1) / 2
    size = (FACE_CROP_SIZE, FACE_CROP_SIZE)
    return cv2.warpAffine(frame, to_crop, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class FaceReader:
    """GMR on the faces of a stream, frame by frame."""

    def __init__(self, *, device: str | torch.device = "cuda", use_compile: bool = True) -> None:
        if not is_face_available():
            raise FileNotFoundError(
                f"Face tracking needs Google's GMR and GNM files in {GNM_DIR}. "
                "Run `persona-flowhmr setup --face` to download them, or turn face tracking off."
            )
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        network = GmrLite(*FACE_FILES, dtype=dtype).to(self.device).eval()
        self._run = GraphedStage(network, self.device, enabled=use_compile)
        self.configure(1)

    def configure(self, batch_size: int) -> None:
        """Set the largest number of frames in a batch, and start over for a new stream."""
        self._batch_size = batch_size
        self._last_key: tuple[int, int, np.ndarray] | None = None
        self.state: FaceState = "not_in_view"

    def warmup(self) -> None:
        """Record the GPU work for the configured batch size."""
        self._run(torch.from_numpy(self._empty_crops()))

    def _empty_crops(self) -> np.ndarray:
        return np.zeros((self._batch_size, FACE_CROP_SIZE, FACE_CROP_SIZE, 3), dtype=np.uint8)

    def read_batch(
        self,
        frames: Sequence[np.ndarray],
        frame_indices: Sequence[int],
        shot_ids: Sequence[int],
        lost: np.ndarray,
        *,
        keyframes: Sequence[int],
        head_points: np.ndarray,
        cameras_k: np.ndarray,
    ) -> list[np.ndarray | None]:
        """A reading for `face.FaceTrack` for each frame, or None where the face can't be read.

        SAM 3D Body only looks at the frames at the positions `keyframes`: `head_points` are the nose, the eyes and
        the ears that it found there, and `cameras_k` the intrinsics that it was given. In `lost` frames, there is no
        one to look at.
        """
        heads = self._follow_heads(frame_indices, shot_ids, keyframes, locate_heads(head_points, cameras_k))
        height, width = frames[0].shape[:2]
        x, y, side = heads[:, :3].T
        reach = _INNER_FACE * side
        in_view = ~lost & (x >= reach) & (x <= width - reach) & (y >= reach) & (y <= height - reach)
        worth_a_look = in_view & (side >= _MIN_SIDE_TO_KEEP) & (_off_camera(heads[:, 3:]) <= _MAX_BODY_ANGLE)

        answers: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if worth_a_look.any():
            crops, picked = self._empty_crops(), np.flatnonzero(worth_a_look)
            for crop, i in zip(crops, picked):
                crop[:] = crop_face(frames[i], *heads[i, :3])
            answers = dict(zip(picked, zip(*(out.numpy() for out in self._run(torch.from_numpy(crops))))))

        readings: list[np.ndarray | None] = []
        for i, head in enumerate(heads):
            keep = self.state == "reading"
            reading = None
            if not in_view[i]:
                self.state = "not_in_view"
            elif side[i] < (_MIN_SIDE_TO_KEEP if keep else _MIN_SIDE):
                self.state = "too_small"
            elif i not in answers or not _is_visible(answers[i][1], head[3:], keep=keep):
                self.state = "turned_away"
            else:
                self.state, reading = "reading", answers[i][0]
            readings.append(reading)
        return readings

    def _follow_heads(
        self, frame_indices: Sequence[int], shot_ids: Sequence[int], keyframes: Sequence[int], key_heads: np.ndarray
    ) -> np.ndarray:
        """What `locate_heads` tells about the keyframes, for all frames: linear between the keyframes of a shot."""
        keys = [(frame_indices[i], shot_ids[i], head) for i, head in zip(keyframes, key_heads)]
        if self._last_key is not None:
            keys.insert(0, self._last_key)
        self._last_key = keys[-1]
        key_at, key_shots, key_rows = (np.array(column) for column in zip(*keys))
        at, shots = np.array(frame_indices), np.array(shot_ids)
        heads = np.empty((len(at), key_rows.shape[1]))
        for shot in set(shot_ids):
            mine, known = shots == shot, key_shots == shot
            for column in range(heads.shape[1]):
                heads[mine, column] = np.interp(at[mine], key_at[known], key_rows[known, column])
        return heads
