"""A face on its way through the engine: read along with the body, shown in step with it, and let go of at the end."""

from __future__ import annotations

import threading
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from persona_flowhmr import engine
from persona_flowhmr.config import EngineConfig
from persona_flowhmr.engine import StreamingMocapEngine
from persona_flowhmr.face import ARKIT_SHAPES, READING_SIZE
from persona_flowhmr.perception import Sam3DStreamExtractor
from persona_flowhmr.retarget import CanonicalPoseFrame
from persona_flowhmr.sources import SampledFrame
from test_full_video_engine import fake_networks

FRAMES, TALKING = 70, range(45, 55)
JAW = ARKIT_SHAPES.index("jawOpen")


class _FakeSam(Sam3DStreamExtractor):
    """Sees a body in every frame, without a network."""

    def __init__(self) -> None:
        pass

    def warmup(self) -> None:
        pass

    def extract_chunk_with_camera(self, rgb_frames, bboxes_xyxy, cameras_k):
        n = len(rgb_frames)
        self.head_points = np.zeros((n, 5, 3), dtype=np.float32)
        return torch.zeros(n, 3072), np.tile(np.float32([0, 0, 3]), (n, 1)), np.zeros((n, 14, 3), dtype=np.float32)


class _FakeReader:
    """Reads a relaxed face, with the mouth open while the person talks."""

    state = "not_in_view"

    def configure(self, batch_size: int) -> None:
        self.batch_size = batch_size

    def warmup(self) -> None:
        pass

    def read_batch(self, frames, frame_indices, shot_ids, lost, *, keyframes, head_points, cameras_k):
        assert len(frames) == len(frame_indices) == len(shot_ids) == len(lost) <= self.batch_size
        assert len(keyframes) == len(head_points) == len(cameras_k)
        self.state = "reading"
        readings = np.zeros((len(frames), READING_SIZE), dtype=np.float32)
        readings[:, 52:54] = 1.0  # the upper lids of open eyes
        readings[:, JAW] = [0.7 if i in TALKING else 0.0 for i in frame_indices]
        return list(readings)


@pytest.fixture
def make_engine(monkeypatch, tmp_path):
    engines = []

    def make(**settings) -> StreamingMocapEngine:
        video = tmp_path / "talking.mp4"
        video.touch()
        instance = StreamingMocapEngine(EngineConfig(video_path=str(video), **settings))
        engines.append(instance)
        monkeypatch.setattr(engine.torch.cuda, "is_available", lambda: False)
        samples = [SampledFrame(i, i / 30, 1 + i / 30, np.zeros((64, 64, 3), dtype=np.uint8)) for i in range(FRAMES)]
        source = Mock()
        source.read_next.side_effect = [*samples, None]
        monkeypatch.setattr(engine, "VideoFileSource", Mock(return_value=source))
        fake_networks(instance)
        instance._face_reader = _FakeReader() if instance.config.face_enabled else None
        monkeypatch.setattr(instance, "_ensure_models_loaded", lambda: (_FakeSam(), "sam3d"))
        return instance

    yield make
    for instance in engines:
        instance.stop()


def _record(instance: StreamingMocapEngine) -> list[CanonicalPoseFrame]:
    instance.record_video()
    for thread in instance._threads:
        thread.join(timeout=20)
    status = instance.get_status()
    assert status["recording"]["video_result"] == "complete", status["telemetry"]["error"]
    return list(instance.recording.frames())


@pytest.mark.parametrize("camera_tracking", [False, True])
@pytest.mark.parametrize(("preset", "sam_stride"), [("ultra_low", 0), ("ultra_low", 1), ("high", 0)])
def test_expressions_stay_on_the_frames_they_were_read_in(make_engine, preset, sam_stride, camera_tracking) -> None:
    instance = make_engine(
        face_enabled=True, preset=preset, sam_stride=sam_stride, camera_tracking_enabled=camera_tracking
    )
    frames = _record(instance)
    assert [pose.frame_index for pose in frames] == list(range(FRAMES))
    jaw = np.array([pose.face[JAW] for pose in frames])
    np.testing.assert_allclose(jaw[TALKING.start : TALKING.stop], 0.7, atol=0.01)
    np.testing.assert_allclose(np.delete(jaw, TALKING), 0, atol=0.01)
    assert instance.telemetry.face_state == "reading"


def test_without_face_tracking_nothing_looks_for_a_face(make_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "FaceTrack", Mock(side_effect=AssertionError("Nobody asked for a face")))
    instance = make_engine(preset="ultra_low", camera_tracking_enabled=False)
    assert all(pose.face is None for pose in _record(instance))
    assert (instance.telemetry.face_state, instance.telemetry.face_ms_per_frame) == ("off", 0.0)


def test_face_networks_are_only_loaded_while_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("BatchedYoloxTracker", "FlowHMRWindowSolver", "MotionLatentDecoder", "Sam3DStreamExtractor"):
        monkeypatch.setattr(engine, name, Mock())
    monkeypatch.setattr(engine, "is_sam3d_available", lambda: True)
    load = Mock(side_effect=lambda **_: object())
    monkeypatch.setattr(engine, "FaceReader", load)
    instance = StreamingMocapEngine(EngineConfig())

    loads = []
    for face_enabled in (False, True, True, False, True):
        instance.config.face_enabled = face_enabled
        instance._ensure_models_loaded()
        assert (instance._face_reader is not None) == face_enabled
        loads.append(load.call_count)
    assert loads == [0, 1, 1, 1, 2]


class _FakeClock:
    """Time that only passes in sleeps, and calls `at_end` after a second."""

    def __init__(self, at_end) -> None:
        self.now, self._at_end = 1000.0, at_end

    def perf_counter(self) -> float:
        self.now += 1e-7
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)
        if self.now > 1001.0:
            self._at_end()


def _play(instance: StreamingMocapEngine, monkeypatch: pytest.MonkeyPatch, *, face: bool, at_packet=lambda n: None):
    """A second of playout: what goes out over VMC as `(jawOpen or None, let go of the face)`."""
    quats, weights = np.tile(np.float32([0, 0, 0, 1]), (52, 1)), np.zeros(52, dtype=np.float32)
    weights[JAW] = 0.5
    instance._playout_buffer.push_many(
        [
            CanonicalPoseFrame(i / 30, 1000 + i / 30, i, quats, np.zeros(3), face=weights if face else None)
            for i in range(90)
        ]
    )
    packets = []

    class FakeSender:
        host, port, packets_sent = instance.config.vmc_host, instance.config.vmc_port, 0
        ports = []

        def set_target(self, host: str, port: int) -> None:
            self.host, self.port = host, port

        def send_pose(self, bones, *, camera=None, expressions=None, release_face=False) -> None:
            assert len(bones) == (54 if face else 52)
            packets.append((None if expressions is None else dict(expressions)["jawOpen"], release_face))
            self.ports.append(self.port)
            at_packet(len(packets))

    monkeypatch.setattr(engine, "time", _FakeClock(instance._stop_event.set))
    instance._vmc_sender, instance._frame0_mono = FakeSender(), 1000.0
    ready = threading.Event()
    ready.set()
    instance._playout_worker(ready, True)
    return packets


def test_avatar_gets_its_face_back_when_the_stream_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    packets = _play(StreamingMocapEngine(EngineConfig(preset="ultra_low")), monkeypatch, face=True)
    assert len(packets) > 10 and set(packets[:-2]) == {(0.5, False)}
    assert packets[-2:] == [(0.0, True)] * 2


def test_avatar_gets_its_face_back_when_vmc_is_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    instance, times = StreamingMocapEngine(EngineConfig(preset="ultra_low")), []

    def switch_off(packets: int) -> None:
        times.append(engine.time.now)
        if packets == 5:
            instance.config.vmc_enabled = False

    assert _play(instance, monkeypatch, face=True, at_packet=switch_off) == [(0.5, False)] * 5 + [(0.0, True)] * 2
    assert times[5] - times[4] < 0.05  # right away, not when the stream stops


def test_avatar_gets_its_face_back_when_vmc_goes_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = StreamingMocapEngine(EngineConfig(preset="ultra_low"))

    def move(packets: int) -> None:
        if packets == 5:
            instance.update_live_settings({"vmc_port": 40000})

    packets = _play(instance, monkeypatch, face=True, at_packet=move)
    assert packets[:8] == [(0.5, False)] * 5 + [(0.0, True)] * 2 + [(0.5, False)]
    assert instance._vmc_sender.ports[:8] == [39539] * 7 + [40000]  # The old address got the release.


def test_without_a_face_vmc_is_left_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    packets = _play(StreamingMocapEngine(EngineConfig(preset="ultra_low")), monkeypatch, face=False)
    assert set(packets) == {(None, False)}


def test_live2d_gets_faces_more_often_than_angles(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = {}
    for face in (False, True):
        config = EngineConfig(preset="ultra_low", plugin_api_enabled=True, plugin_api_inject_params=True)
        instance = StreamingMocapEngine(config)
        instance._plugin_client = Mock(is_connected=True)
        _play(instance, monkeypatch, face=face)
        calls = instance._plugin_client.inject_params_fire_and_forget.call_args_list
        sent[face] = [{entry["id"]: entry["value"] for entry in call.args[0]} for call in calls]
    assert len(sent[True]) > 1.3 * len(sent[False]) > 0
    assert {entries["MouthOpen"] for entries in sent[True]} == {0.5} and "MouthOpen" not in sent[False][0]


def test_live2d_is_left_alone_unless_asked_to_drive_it(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = StreamingMocapEngine(EngineConfig(preset="ultra_low", plugin_api_enabled=True))
    instance._plugin_client = Mock(is_connected=True)
    _play(instance, monkeypatch, face=True)
    instance._plugin_client.inject_params_fire_and_forget.assert_not_called()


@pytest.mark.parametrize(("can_show_faces", "avatar"), [(True, "avatar"), (False, "avatar"), (False, None)])
def test_persona_that_cannot_show_the_face_is_reported(can_show_faces: bool, avatar: str | None) -> None:
    instance = StreamingMocapEngine(EngineConfig(face_enabled=True))
    instance._plugin_client = Mock(is_connected=True, shows_vmc_faces=can_show_faces)
    instance._plugin_client.ensure_vmc_receiver.return_value = {"sourceId": "vmc", "boundInstanceId": avatar}
    instance._configure_plugin_receiver()
    assert instance._plugin_client.ensure_vmc_receiver.call_args.kwargs["face"]
    assert ("Please update it" in instance.telemetry.error) == (avatar is not None and not can_show_faces)
