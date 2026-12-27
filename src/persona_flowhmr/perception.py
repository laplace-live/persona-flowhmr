"""Streaming perception: batched YOLOX-L + online ByteTrack + compiled SAM 3D Body Lite."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
import torch
from torchvision.ops import nms

from .camera_tracker import extract_mhr_body14_cam, pinhole_camera_fallback
from .config import MODEL_FPS, SAM_TOKEN_DIM, ResolvedHandMode
from .cuda_graph import GraphedStage, compiled
from .paths import (
    SAM3D_CKPT_PATH,
    SAM3D_MHR_PATH,
    YOLOX_CKPT_PATH,
    bootstrap_runtime,
)
from .sam_lite import CROP_SIZE, GEOMETRY_COLUMNS, SamLite


class Sam3DCheckpointMissingError(FileNotFoundError):
    """Raised when gated `facebook/sam-3d-body-dinov3` weights have not been downloaded yet."""


def default_camera_intrinsics(height: int, width: int) -> np.ndarray:
    """FlowHMR's diagonal-focal-length static camera matrix `K` `(3, 3)`."""
    bootstrap_runtime()
    from flowhmr.utils.runtime_video_processing import VideoProcessor

    return VideoProcessor.default_K_from_hw(height, width)


def camera_intrinsics(height: int, width: int, *, fov_deg: float = 0.0) -> np.ndarray:
    """Return `(3, 3)` pinhole intrinsics from calibrated vertical `fov_deg` (> 0) or diagonal default."""
    if fov_deg > 0.0 and math.isfinite(fov_deg):
        clamped_deg = min(175.0, max(5.0, float(fov_deg)))
        fy = 0.5 * float(height) / math.tan(0.5 * math.radians(clamped_deg))
        return np.array(
            [
                [fy, 0.0, float(width) * 0.5],
                [0.0, fy, float(height) * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    return default_camera_intrinsics(height, width)


def _empty_tokens() -> torch.Tensor:
    return torch.empty((0, SAM_TOKEN_DIM), dtype=torch.float32)


def _center_box(height: int, width: int) -> np.ndarray:
    """`(1, 4)` centered person-sized box used for warmup / neutral-pose passes."""
    return np.array([[width * 0.25, height * 0.1, width * 0.75, height * 0.9]], dtype=np.float32)


def _best_box_index(dets: sv.Detections) -> int:
    """Index of the largest, most confident box (`area * confidence`)."""
    conf = dets.confidence if dets.confidence is not None else 1.0
    return int(np.argmax(dets.box_area * conf))


def _install_local_dinov3_hub_hook() -> None:
    """Redirect `torch.hub.load('facebookresearch/dinov3', ...)` to vendored `dinov3` offline."""
    bootstrap_runtime()
    orig_load = torch.hub.load
    if getattr(orig_load, "_persona_flowhmr_patched", False):
        return

    def _patched_hub_load(repo_or_dir, model, *args, **kwargs):
        if isinstance(repo_or_dir, str) and "dinov3" in repo_or_dir:
            from dinov3.hub import backbones as dinov3_backbones

            builder = getattr(dinov3_backbones, model)
            filtered_kw = {
                k: v
                for k, v in kwargs.items()
                if k not in ("source", "trust_repo", "force_reload", "skip_validation", "verbose")
            }
            return builder(*args, **filtered_kw)
        return orig_load(repo_or_dir, model, *args, **kwargs)

    _patched_hub_load._persona_flowhmr_patched = True  # type: ignore[attr-defined]
    torch.hub.load = _patched_hub_load


@contextmanager
def _torchscript_on_cpu() -> Iterator[None]:
    """SAM 3D Body puts two 633 MiB copies of its body rig on the GPU as it loads; `SamLite` keeps 20 MiB of them."""
    load = torch.jit.load
    torch.jit.load = lambda path, map_location=None: load(path, map_location="cpu")
    try:
        yield
    finally:
        torch.jit.load = load


class BatchedYoloxTracker:
    """Batched YOLOX-L human detector + online single-person ByteTrack stabilizer."""

    def __init__(
        self,
        ckpt_path: str | Path = YOLOX_CKPT_PATH,
        device: str | torch.device = "cuda",
        test_size: tuple[int, int] = (416, 416),
        yolo_stride: int = 2,
        bbox_thr: float = 0.45,
        nms_thr: float = 0.30,
        ema_alpha: float = 0.65,
        use_compile: bool = True,
    ) -> None:
        bootstrap_runtime()
        ckpt = Path(ckpt_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"YOLOX-L checkpoint missing: {ckpt}")

        from yolox.exp import get_exp
        from yolox.utils import fuse_model

        self.device = torch.device(device)
        self.bbox_thr = float(bbox_thr)
        self.nms_thr = float(nms_thr)
        self.ema_alpha = float(ema_alpha)

        model = get_exp(exp_name="yolox-l").get_model()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()
        model.head.decode_in_inference = False  # `_detect` decodes in float32, because half precision rounds box edges.
        self._dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = fuse_model(model).to(self.device, self._dtype, memory_format=torch.channels_last)
        self._use_compile = bool(use_compile and self.device.type == "cuda")

        self.configure(test_size=test_size, yolo_stride=yolo_stride)

    def configure(self, *, test_size: tuple[int, int], yolo_stride: int) -> None:
        """Set the detector input size and frame stride, and restart tracking for a new stream."""
        size = (int(test_size[0]), int(test_size[1]))
        if size != getattr(self, "test_size", None):
            self.test_size = size
            cells = []
            for stride in (8, 16, 32):
                x, y = torch.meshgrid(torch.arange(size[1] // stride), torch.arange(size[0] // stride), indexing="xy")
                cells.append(torch.stack((x, y, torch.full_like(x, stride)), dim=-1).flatten(0, 1))
            self._cells = torch.cat(cells).to(self.device, torch.float32)
            self._run_detector = GraphedStage(self._detect, self.device, enabled=self._use_compile)
        self.yolo_stride = max(1, int(yolo_stride))
        self._batch_size: int | None = None
        self.reset_tracker()

    def reset_tracker(self) -> None:
        self._tracker = sv.ByteTrack(frame_rate=int(MODEL_FPS))
        self._locked_track_id: int | None = None
        self._smoothed_bbox: np.ndarray | None = None
        self._missed_frames = 0

    @torch.no_grad()
    def warmup(self, num_frames: int) -> None:
        """Record the GPU work for batches of `num_frames` stream frames."""
        if self._use_compile:
            self._batch_size = len(self._frames_to_detect(num_frames))
            self._run_detector(torch.zeros((self._batch_size, *self.test_size, 3), dtype=torch.uint8))
            torch.cuda.synchronize(self.device)

    def _detect(self, images: torch.Tensor) -> torch.Tensor:
        """`(B, H, W, 3)` uint8 RGB -> every anchor's `(x1, y1, x2, y2, objectness, class score, class)` in float32."""
        bgr = images.flip(-1).permute(0, 3, 1, 2)
        pixels = bgr.to(self._dtype, memory_format=torch.channels_last)
        raw = self.model(pixels).float()
        cell, stride = self._cells.split((2, 1), dim=-1)
        center, half = (raw[..., :2] + cell) * stride, raw[..., 2:4].exp() * stride / 2
        score, label = raw[..., 5:].max(dim=-1, keepdim=True)
        return torch.cat((center - half, center + half, raw[..., 4:5], score, label.float()), dim=-1)

    def _frames_to_detect(self, n: int, reset_flags: Sequence[bool] | None = None) -> list[int]:
        """Every `yolo_stride`-th frame, the last one, and both sides of each cut; the rest get interpolated boxes."""
        if self.yolo_stride == 1 or n < 2:
            return list(range(n))
        picked = {*range(0, n, self.yolo_stride), n - 1}
        for i, is_reset in enumerate(reset_flags or ()):
            if is_reset:
                picked.update((i, max(0, i - 1)))
        return sorted(picked)

    @torch.no_grad()
    def detect_and_track_batch(
        self,
        rgb_frames: Sequence[np.ndarray],
        *,
        reset_flags: Sequence[bool] | None = None,
    ) -> np.ndarray:
        """Run batched YOLOX-L + ByteTrack over `N` RGB frames -> `(N, 4)`."""
        n = len(rgb_frames)
        if n == 0:
            return np.zeros((0, 4), dtype=np.float32)

        h, w = rgb_frames[0].shape[:2]
        ratio = min(self.test_size[0] / float(h), self.test_size[1] / float(w))
        new_h = max(1, int(h * ratio))
        new_w = max(1, int(w * ratio))

        det_indices = self._frames_to_detect(n, reset_flags)
        # The GPU work is recorded for one batch size, so fill up smaller batches and split larger ones.
        size = self._batch_size or len(det_indices)
        dets: list[torch.Tensor] = []
        for start in range(0, len(det_indices), size):
            canvas = np.full((size, *self.test_size, 3), 114, dtype=np.uint8)  # YOLOX pads with gray
            for image, idx in zip(canvas, det_indices[start : start + size]):
                cv2.resize(rgb_frames[idx], (new_w, new_h), dst=image[:new_h, :new_w])
            dets.extend(self._run_detector(torch.from_numpy(canvas)).cpu())

        full_box = np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)
        key_boxes: dict[int, np.ndarray] = {}
        for idx, det in zip(det_indices, dets):
            if reset_flags is not None and reset_flags[idx]:
                self.reset_tracker()
            key_boxes[idx] = self._step_single_frame(det, ratio, w, h, full_box)

        out_boxes = np.empty((n, 4), dtype=np.float32)
        seg = 0
        for i in range(n):
            if i in key_boxes:
                out_boxes[i] = key_boxes[i]
                continue
            while seg + 1 < len(det_indices) - 1 and i > det_indices[seg + 1]:
                seg += 1
            i0, i1 = det_indices[seg], det_indices[seg + 1]
            alpha = float(i - i0) / float(max(1, i1 - i0))
            out_boxes[i] = (1.0 - alpha) * key_boxes[i0] + alpha * key_boxes[i1]

        return out_boxes

    def _select_person(self, det: torch.Tensor, ratio: float, width: int, height: int) -> np.ndarray | None:
        """Pick the locked ByteTrack person (else the largest confident one) from one frame's `_detect` rows."""
        det = det[det[:, 4] * det[:, 5] >= self.bbox_thr]
        det_np = det[nms(det[:, :4], det[:, 4] * det[:, 5], self.nms_thr)].numpy()
        det_np = det_np[det_np[:, 6] == 0]
        if len(det_np) == 0:
            return None

        xyxy = det_np[:, :4] / ratio
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0.0, float(width))
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0.0, float(height))
        scores = (det_np[:, 4] * det_np[:, 5]).astype(np.float32)
        detections = sv.Detections(
            xyxy=xyxy.astype(np.float32),
            confidence=scores,
            class_id=np.zeros(len(scores), dtype=np.int32),
        )
        tracked = self._tracker.update_with_detections(detections)
        if len(tracked) == 0 or tracked.tracker_id is None:
            return detections.xyxy[_best_box_index(detections)]

        t_ids = tracked.tracker_id.astype(int)
        if self._locked_track_id is None or self._locked_track_id not in t_ids:
            best = _best_box_index(tracked)
            self._locked_track_id = int(t_ids[best])
            return tracked.xyxy[best].astype(np.float32)
        return tracked.xyxy[int(np.where(t_ids == self._locked_track_id)[0][0])].astype(np.float32)

    def _step_single_frame(
        self,
        det: torch.Tensor,
        ratio: float,
        width: int,
        height: int,
        full_box: np.ndarray,
    ) -> np.ndarray:
        selected = self._select_person(det, ratio, width, height)
        if selected is not None:
            self._missed_frames = 0
            if self._smoothed_bbox is None:
                self._smoothed_bbox = selected.copy()
            else:
                a = self.ema_alpha
                self._smoothed_bbox = (a * selected + (1.0 - a) * self._smoothed_bbox).astype(np.float32)
            return self._smoothed_bbox.copy()

        self._missed_frames += 1
        if self._missed_frames > 45:
            self._locked_track_id = None
        if self._smoothed_bbox is not None:
            return self._smoothed_bbox.copy()
        return full_box.copy()


class Sam3DStreamExtractor:
    """Compiled SAM 3D Body Lite feature extractor producing `(N, SAM_TOKEN_DIM)` tokens."""

    # Hand decoder runs on every `hand_stride`-th frame of a chunk (`fast` mode widens it to the chunk).
    hand_stride = 2

    def __init__(
        self,
        ckpt_path: str | Path = SAM3D_CKPT_PATH,
        mhr_path: str | Path = SAM3D_MHR_PATH,
        device: str | torch.device = "cuda",
        use_compile: bool = True,
        chunk_size: int = 3,
        hand_mode: ResolvedHandMode = "off",
        body_decoder_layers: int = 3,
        hand_decoder_layers: int = 2,
    ) -> None:
        bootstrap_runtime()
        _install_local_dinov3_hub_hook()

        ckpt = Path(ckpt_path)
        mhr = Path(mhr_path)
        if not (ckpt.is_file() and mhr.is_file()):
            raise Sam3DCheckpointMissingError(
                f"SAM 3D Body checkpoints not found at {ckpt.parent}. "
                "Run `persona-flowhmr setup` to download from ModelScope (`facebook/sam-3d-body-dinov3`)."
            )

        from sam_3d_body import load_sam_3d_body
        from sam_3d_body.data.transforms import GetBBoxCenterScale, TopdownAffine

        self.device = torch.device(device)
        self._use_compile = bool(use_compile and self.device.type == "cuda")
        with _torchscript_on_cpu():
            sam_model, sam_cfg = load_sam_3d_body(checkpoint_path=str(ckpt), mhr_path=str(mhr), device="cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._sam = SamLite(sam_model, backbone_dtype=dtype).to(self.device).eval()
        self._backbone = compiled(self._sam.backbone) if self._use_compile else self._sam.backbone

        # The network sees a square crop around the person box, padded 25%; hand boxes are cropped tighter.
        to_square = TopdownAffine(input_size=sam_cfg.MODEL.IMAGE_SIZE, use_udp=False)
        self._body_crop = (GetBBoxCenterScale(), to_square)
        self._hand_crop = (GetBBoxCenterScale(padding=0.9), to_square)

        self._neutral_hand_tokens: torch.Tensor | None = None
        self.configure(
            chunk_size=chunk_size,
            hand_mode=hand_mode,
            body_decoder_layers=body_decoder_layers,
            hand_decoder_layers=hand_decoder_layers,
        )

    def configure(
        self,
        *,
        chunk_size: int,
        hand_mode: ResolvedHandMode,
        body_decoder_layers: int,
        hand_decoder_layers: int,
    ) -> None:
        settings = (
            max(1, int(chunk_size)),
            hand_mode,
            max(1, int(body_decoder_layers)),
            max(1, int(hand_decoder_layers)),
        )
        if settings == getattr(self, "_settings", None):
            return
        self._settings = settings
        self.chunk_size, self.hand_mode, self.body_decoder_layers, self.hand_decoder_layers = settings
        self._warm = False
        run_body = partial(
            self._sam.run_body,
            backbone=self._backbone,
            num_layers=self.body_decoder_layers,
            find_hands=hand_mode != "off",
        )
        run_hands = partial(self._sam.run_hands, backbone=self._backbone, num_layers=self.hand_decoder_layers)
        self._run_body = GraphedStage(run_body, self.device, enabled=self._use_compile)
        self._run_hands = GraphedStage(run_hands, self.device, enabled=self._use_compile)

    @torch.no_grad()
    def _ensure_neutral_hand_tokens(self) -> torch.Tensor:
        """Hand tokens for body-only tracking: what the hand decoder sees in a flat gray frame."""
        if self._neutral_hand_tokens is None:
            h, w = 720, 1280
            # Not worth compiling for a single pass.
            body = partial(self._sam.run_body, backbone=self._sam.backbone, num_layers=2, find_hands=True)
            hands = partial(self._sam.run_hands, backbone=self._sam.backbone, num_layers=2)
            tokens, _, _ = self._extract(
                [np.full((h, w, 3), 128, dtype=np.uint8)],
                _center_box(h, w),
                default_camera_intrinsics(h, w)[None],
                run_body=GraphedStage(body, self.device, enabled=False),
                run_hands=GraphedStage(hands, self.device, enabled=False),
            )
            self._neutral_hand_tokens = tokens[:, 1024:]
        return self._neutral_hand_tokens

    @torch.no_grad()
    def warmup(self, hw: tuple[int, int] = (720, 1280)) -> None:
        """Compile the backbone and record the GPU work for the configured chunk size."""
        if self.hand_mode == "off":
            self._ensure_neutral_hand_tokens()
        if self._warm:
            return
        h, w = hw
        n = self.chunk_size
        self.extract_chunk(
            [np.zeros((h, w, 3), dtype=np.uint8)] * n,
            np.repeat(_center_box(h, w), n, axis=0),
            np.repeat(default_camera_intrinsics(h, w)[None], n, axis=0),
        )
        self._warm = True

    def _crop(
        self, frames: Sequence[np.ndarray], boxes: np.ndarray, cameras_k: np.ndarray, transforms: Sequence[Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Square uint8 crops and their `GEOMETRY_COLUMNS` geometry."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError("Person boxes must be finite and have a positive size")
        crops = np.empty((len(frames), CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        geometry = np.empty((len(frames), sum(GEOMETRY_COLUMNS)), dtype=np.float32)
        for i, (frame, box, k) in enumerate(zip(frames, boxes, cameras_k)):
            item: dict[str, Any] = {"bbox": box.copy(), "bbox_format": "xyxy"}
            for transform in transforms:
                item = transform(item)
            to_crop = item["affine_trans"]
            cv2.warpAffine(frame, to_crop, (CROP_SIZE, CROP_SIZE), dst=crops[i], flags=cv2.INTER_LINEAR)
            geometry[i] = (
                to_crop[0, 0], to_crop[1, 1], to_crop[0, 2], to_crop[1, 2],
                k[0, 0], k[1, 1], k[0, 2], k[1, 2], *item["bbox_center"], item["bbox_scale"][0],
            )  # fmt: skip
        return crops, geometry

    def _extract(
        self,
        frames: Sequence[np.ndarray],
        boxes: np.ndarray,
        cameras_k: np.ndarray,
        *,
        run_body: GraphedStage,
        run_hands: GraphedStage | None,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """One chunk: CPU tokens, camera translations `(N, 3)` and root-relative keypoints `(N, 70, 3)`."""
        crops, geometry = self._crop(frames, boxes, cameras_k, self._body_crop)
        out = [t.cpu() for t in run_body(torch.from_numpy(crops), torch.from_numpy(geometry))]
        body, keypoints, cam_t = out[0], out[1].numpy(), out[2].numpy()
        n = len(frames)
        if run_hands is None:
            return torch.cat((body, self._ensure_neutral_hand_tokens().expand(n, -1)), dim=1), cam_t, keypoints

        # Hand boxes come as center and size in crop units; the hand crop is a square of the larger side.
        found = out[3].numpy() * CROP_SIZE
        to_frame = 1.0 / geometry[:, None, :1]
        centers = (found[..., :2] - geometry[:, None, 2:4]) * to_frame
        half = found[..., 2:].max(axis=-1, keepdims=True) * to_frame / 2
        hand_boxes = np.concatenate((centers - half, centers + half), axis=-1)

        stride = max(self.hand_stride, self.chunk_size) if self.hand_mode == "fast" else self.hand_stride
        picked = np.linspace(0, n - 1, num=(n + stride - 1) // stride, dtype=int)
        width = frames[0].shape[1]
        left = hand_boxes[picked, 0]
        left[:, [0, 2]] = width - left[:, [2, 0]] - 1  # The network only knows right hands, so mirror left ones.
        crops, geometry = self._crop(
            [cv2.flip(frames[i], 1) for i in picked] + [frames[i] for i in picked],
            np.concatenate((left, hand_boxes[picked, 1])),
            np.concatenate((cameras_k[picked], cameras_k[picked])),
            self._hand_crop,
        )
        hands = run_hands(torch.from_numpy(crops), torch.from_numpy(geometry)).cpu().unflatten(0, (2, -1)).numpy()
        # Interpolate the frames in between with NumPy: PyTorch would wake a thread per CPU core for this, and
        # each of them then spins for 200 ms.
        at = np.interp(np.arange(n), picked, np.arange(len(picked)))
        before = at.astype(int)
        after = np.minimum(before + 1, len(picked) - 1)
        weight = (at - before).astype(np.float32)[:, None]
        left_hand, right_hand = torch.from_numpy(hands[:, before] * (1 - weight) + hands[:, after] * weight)
        return torch.cat((body, left_hand, right_hand), dim=1), cam_t, keypoints

    @torch.no_grad()
    def extract_chunk_with_camera(
        self,
        rgb_frames: Sequence[np.ndarray],
        bboxes_xyxy: np.ndarray,
        cameras_k: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Extract `(tokens_n_3072, sam_cam_t_n_3, sam_j3d_n_14_3)` with static batch shapes."""
        if not rgb_frames:
            return _empty_tokens(), np.empty((0, 3), dtype=np.float32), np.empty((0, 14, 3), dtype=np.float32)
        n, size = len(rgb_frames), self.chunk_size
        pieces = []
        for start in range(0, n, size):
            # Pad a short last chunk with its last frame, because the GPU work is recorded for one batch size.
            rows = np.arange(start, start + size if self._use_compile else min(n, start + size)).clip(max=n - 1)
            chunk = self._extract(
                [rgb_frames[i] for i in rows],
                bboxes_xyxy[rows],
                cameras_k[rows],
                run_body=self._run_body,
                run_hands=None if self.hand_mode == "off" else self._run_hands,
            )
            pieces.append([part[: n - start] for part in chunk])
        tokens, cam_t, keypoints = zip(*pieces)
        cam_t = np.concatenate(cam_t)
        return torch.cat(tokens), cam_t, extract_mhr_body14_cam(np.concatenate(keypoints), cam_t)

    def extract_chunk(
        self,
        rgb_frames: Sequence[np.ndarray],
        bboxes_xyxy: np.ndarray,
        cameras_k: np.ndarray,
    ) -> torch.Tensor:
        """Extract `(N, SAM_TOKEN_DIM)` float32 conditioning tokens for `N` frames."""
        # Nothing to save by leaving the camera out: the decoder locates it between layers either way.
        return self.extract_chunk_with_camera(rgb_frames, bboxes_xyxy, cameras_k)[0]


class ReplayTokenExtractor:
    """Replays pre-extracted `(T, SAM_TOKEN_DIM)` `.pt`/`.npz` SAM tokens (or deterministic bbox embeddings)."""

    def __init__(self, replay_path: str | Path | None = None) -> None:
        self._tokens: torch.Tensor | None = None
        if replay_path:
            p = Path(replay_path)
            if not p.is_file():
                raise FileNotFoundError(f"Replay tokens file not found: {p}")
            if p.suffix.lower() == ".npz":
                arr = np.load(str(p))["tokens"].astype(np.float32)
                self._tokens = torch.from_numpy(arr)
            else:
                loaded = torch.load(str(p), map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    loaded = loaded.get("tokens", loaded.get("feature"))
                self._tokens = torch.as_tensor(loaded, dtype=torch.float32)
            if self._tokens.ndim != 2 or self._tokens.shape[1] != SAM_TOKEN_DIM:
                raise ValueError(f"Expected (T, {SAM_TOKEN_DIM}) replay tokens, got {tuple(self._tokens.shape)}")
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def extract_chunk(
        self,
        rgb_frames: Sequence[np.ndarray],
        bboxes_xyxy: np.ndarray,
        cameras_k: np.ndarray,
    ) -> torch.Tensor:
        n = len(rgb_frames)
        if n == 0:
            return _empty_tokens()
        if self._tokens is not None:
            t_total = self._tokens.shape[0]
            idxs = [(self._cursor + i) % t_total for i in range(n)]
            self._cursor += n
            return self._tokens[idxs].clone()

        h, w = rgb_frames[0].shape[:2]
        cx = ((bboxes_xyxy[:, 0] + bboxes_xyxy[:, 2]) * 0.5 / max(1.0, float(w))) - 0.5
        cy = ((bboxes_xyxy[:, 1] + bboxes_xyxy[:, 3]) * 0.5 / max(1.0, float(h))) - 0.5
        bw = (bboxes_xyxy[:, 2] - bboxes_xyxy[:, 0]) / max(1.0, float(w))
        bh = (bboxes_xyxy[:, 3] - bboxes_xyxy[:, 1]) / max(1.0, float(h))
        geom = np.stack([cx, cy, bw, bh], axis=-1).astype(np.float32)
        tiled = np.tile(geom, (1, SAM_TOKEN_DIM // 4)) * 0.05
        return torch.from_numpy(tiled)

    def extract_chunk_with_camera(
        self,
        rgb_frames: Sequence[np.ndarray],
        bboxes_xyxy: np.ndarray,
        cameras_k: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        if not rgb_frames:
            return (
                _empty_tokens(),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 14, 3), dtype=np.float32),
            )
        toks = self.extract_chunk(rgb_frames, bboxes_xyxy, cameras_k)
        cam_t, j3d_14 = pinhole_camera_fallback(bboxes_xyxy, cameras_k, rgb_frames[0].shape[:2])
        return toks, cam_t, j3d_14
