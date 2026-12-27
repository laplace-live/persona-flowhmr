"""Tests for streaming stitcher continuity, 60 Hz SLERP playout, and Persona Plugin API client."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import socket
import threading
from unittest.mock import Mock

import numpy as np
import pytest
import websockets

from persona_flowhmr import persona_api
from persona_flowhmr.paths import MOTION_STATS_PATH
from persona_flowhmr.persona_api import PersonaPluginClient
from persona_flowhmr.playout import PosePlayoutBuffer
from persona_flowhmr.retarget import CanonicalPoseFrame
from persona_flowhmr.stitcher import MotionLatentDecoder, StreamingStitcher


def test_stitcher_continuous_root_integration_and_overlap_blend() -> None:
    decoder = MotionLatentDecoder(MOTION_STATS_PATH, motion_style="basic")
    stitcher = StreamingStitcher(decoder, fps=30.0)

    # Window 1 & Window 2 with constant normalized latent = 0 (except positive X velocity in win 1 & 2).
    w1 = np.zeros((40, 491), dtype=np.float32)
    w2 = np.zeros((40, 491), dtype=np.float32)
    w1[:, 0] = 1.5  # non-zero forward/sideways velocity
    w2[:, 0] = 1.5

    c1 = stitcher.commit_window(
        w1,
        emit_offset_in_window=10,
        stride_frames=16,
        overlap_frames=6,
        first_emit_frame_index=0,
        capture_mono_times=[i / 30.0 for i in range(16)],
    )
    c2 = stitcher.commit_window(
        w2,
        emit_offset_in_window=10,
        stride_frames=16,
        overlap_frames=6,
        first_emit_frame_index=16,
        capture_mono_times=[(16 + i) / 30.0 for i in range(16)],
    )
    all_frames = c1 + c2
    xs = np.array([f.hips_pos_rh[0] for f in all_frames])
    diffs = np.diff(xs)
    # Every single step (including across seam 15 -> 16!) must have identical constant step velocity!
    assert np.allclose(diffs, diffs[0], atol=1e-5)
    assert abs(diffs[15] - diffs[0]) < 1e-6


def test_60hz_slerp_playout_midpoint() -> None:
    buf = PosePlayoutBuffer()
    q0 = np.zeros((52, 4), dtype=np.float32)
    q0[:, 3] = 1.0
    q1 = q0.copy()
    ang = math.radians(60.0)
    q1[0] = [0.0, math.sin(ang / 2), 0.0, math.cos(ang / 2)]

    p0 = CanonicalPoseFrame(0.0, 1.0, 0, q0, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    p1 = CanonicalPoseFrame(1.0 / 30.0, 1.0 + 1.0 / 30.0, 1, q1, np.array([0.2, 1.0, 0.0], dtype=np.float32))
    buf.push_many([p0, p1])

    mid = buf.sample_at_media_time(0.5 / 30.0)
    assert mid is not None
    assert mid.interpolated is True
    assert mid.underrun is False
    expected_q = [0.0, math.sin(math.radians(30.0) / 2), 0.0, math.cos(math.radians(30.0) / 2)]
    assert np.allclose(mid.pose.quats_rh_xyzw[0], expected_q, atol=1e-4)
    assert np.allclose(mid.pose.hips_pos_rh, [0.1, 1.0, 0.0], atol=1e-5)


def test_playout_blends_faces_between_frames() -> None:
    quats, hips = np.tile([0.0, 0.0, 0.0, 1.0], (52, 1)), np.zeros(3)
    buf = PosePlayoutBuffer()
    faces = [np.zeros(52, dtype=np.float32), np.full(52, 0.8, dtype=np.float32), None]
    buf.push_many([CanonicalPoseFrame(i / 30, 1 + i / 30, i, quats, hips, face=face) for i, face in enumerate(faces)])
    np.testing.assert_allclose(buf.sample_at_media_time(0.25 / 30).pose.face, 0.2, atol=1e-6)
    np.testing.assert_allclose(buf.sample_at_media_time(1.5 / 30).pose.face, 0.8)


@pytest.mark.parametrize(
    ("can_show_faces", "wanted", "bound"), [(True, True, True), (True, False, False), (False, True, False)]
)
def test_avatar_gets_its_face_from_vmc_where_persona_can_show_it(monkeypatch, can_show_faces, wanted, bound) -> None:
    client = PersonaPluginClient(url="ws://127.0.0.1:1", token="")
    client.server_hello = {"app": {"capabilities": ["tracking-vmc-face"] if can_show_faces else ["pose-movement-options"]}}
    assert client.shows_vmc_faces == can_show_faces
    calls: dict[str, dict | None] = {}
    answers = {
        "settings.get": {"settings": {"tracking": {"sources": [{"kind": "vmc", "port": 39539, "id": "vmc-1", "enabled": True}]}}},
        "instance.list": {"instances": [{"instanceId": "avatar", "kind": "model", "format": "vrm"}]},
    }

    def call(method: str, params: dict | None = None) -> dict:
        calls[method] = params
        return answers.get(method, {})

    monkeypatch.setattr(client, "call", call)
    client.ensure_vmc_receiver(vmc_port=39539, face=wanted)
    binding = calls["instance.setTrackingSources"]
    assert binding["poseSourceId"] == "vmc-1"
    assert binding.get("faceSourceId") == ("vmc-1" if bound else None)
    assert calls.get("tracking.setEnabled") == ({"enabled": True} if bound else None)


class _FakeStage:
    """A client connected to an empty stage, for a test to put models on as `{instance id: format}`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.models: dict[str, str] = {}
        self.primary, self.now, self.lookups, self.stuck = "", 100.0, 0, False
        self._driven: set[str | None] = set()
        self._client = PersonaPluginClient()
        self._client._connected.set()
        monkeypatch.setattr(self._client, "_send_request_async", self._answer)
        monkeypatch.setattr(persona_api, "time", Mock(monotonic=lambda: self.now))

    async def _answer(self, method: str, params: dict | None = None) -> dict:
        if method == "instance.list":
            self.lookups += 1
            while self.stuck:
                await asyncio.sleep(0)
            return {"instances": [{"instanceId": i, "kind": "model", "format": f} for i, f in self.models.items()]}
        if method == "instance.get":
            return {"runtime": {"instanceId": self.primary}}
        assert method == "param.inject"
        self._driven |= {entry.get("instanceId") for entry in params["entries"]}
        return {}

    async def drive(self) -> set[str | None]:
        """Send values for two seconds, and return the models that got some in the last one."""
        self._client._loop = asyncio.get_running_loop()
        for tick in range(8):
            if tick == 4:
                self._driven.clear()
            self._client.inject_params_fire_and_forget([{"type": "input", "id": "MouthOpen", "value": 0.5}])
            await asyncio.sleep(0.001)
            self.now += 0.25
        return set(self._driven)


@pytest.mark.parametrize(
    ("models", "primary", "driven"),
    [
        ({"avatar": "vrm"}, "avatar", set()),
        ({"avatar": "vrm", "cat": "live2d"}, "avatar", {"cat"}),
        ({"hat": "live2d", "cat": "live2d"}, "cat", {"cat"}),
        ({"avatar": "vrm", "cat": "live2d", "hat": "live2d"}, "avatar", {"cat"}),
    ],
)
def test_values_reach_the_live2d_model_that_is_on_stage_now(monkeypatch, models, primary, driven) -> None:
    stage = _FakeStage(monkeypatch)
    assert asyncio.run(stage.drive()) == set()
    stage.models, stage.primary = models, primary
    assert asyncio.run(stage.drive()) == driven
    stage.models = {}
    assert asyncio.run(stage.drive()) == set()
    assert stage.lookups == 6


def test_stage_is_not_asked_again_before_it_has_answered(monkeypatch) -> None:
    stage = _FakeStage(monkeypatch)
    stage.models, stage.stuck = {"cat": "live2d"}, True
    assert asyncio.run(stage.drive()) == set()
    assert stage.lookups == 1
    stage.stuck = False
    assert asyncio.run(stage.drive()) == {"cat"}


def test_reconnecting_client_looks_for_the_live2d_model_anew(monkeypatch) -> None:
    """Persona restarts with another model, as soon as the first one got something."""
    monkeypatch.setattr(persona_api, "time", Mock(monotonic=lambda: 100.0))  # The next look around is never due.
    models = iter(["cat", "dog"])
    driven: list[tuple[str, str]] = []

    async def persona(ws) -> None:
        model = next(models)
        await ws.send(json.dumps({"kind": "hello", "protocol": 4, "app": {"name": "LAPLACE Persona", "capabilities": []}}))
        async for raw in ws:
            request, result = json.loads(raw), {}
            if request["method"] == "instance.list":
                result = {"instances": [{"instanceId": model, "kind": "model", "format": "live2d"}]}
            elif request["method"] == "param.inject":
                driven.extend((model, entry["instanceId"]) for entry in request["params"]["entries"])
                if model == "cat":
                    return
            await ws.send(json.dumps({"kind": "response", "id": request["id"], "result": result}))

    async def play() -> None:
        async with websockets.serve(persona, "127.0.0.1", 0) as server:
            client = PersonaPluginClient(url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            client._loop = asyncio.get_running_loop()
            connection = asyncio.create_task(client._connection_supervisor())
            async with asyncio.timeout(5):
                while not driven or driven[-1][0] != "dog":
                    client.inject_params_fire_and_forget([{"type": "input", "id": "MouthOpen", "value": 0.5}])
                    await asyncio.sleep(0.005)
            connection.cancel()

    asyncio.run(play())
    assert set(driven) == {("cat", "cat"), ("dog", "dog")}


def test_persona_plugin_api_client_wire_contract(tmp_path) -> None:
    # Find an unused ephemeral TCP port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    received_methods: list[tuple[str, dict]] = []
    auth_seen: list[str] = []
    fake_png = b"\x89PNG\r\n\x1a\nFAKE"

    async def handler(ws):
        req_headers = ws.request.headers if hasattr(ws, "request") and ws.request else {}
        auth_seen.append(req_headers.get("Authorization", ""))
        await ws.send(
            json.dumps(
                {
                    "kind": "hello",
                    "protocol": 1,
                    "app": {"name": "LAPLACE Persona", "version": "0.71.2", "platform": "win32", "capabilities": ["pose-movement-options"]},
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            assert msg["kind"] == "request"
            m = msg["method"]
            params = msg.get("params") or {}
            received_methods.append((m, params))
            if m == "session.identify":
                res = {}
            elif m == "settings.get":
                res = {"settings": {"tracking": {"sources": []}}}
            elif m == "tracking.addSource":
                res = {"source": {"id": "vmc-flowhmr-1", "kind": "vmc", "enabled": True, "port": params["port"]}}
            elif m == "pose.setEnabled":
                res = {}
            elif m == "instance.list":
                res = {"instances": [{"instanceId": "inst-vrm-1", "kind": "model", "format": "vrm", "loaded": True, "capabilities": []}]}
            elif m == "instance.setTrackingSources":
                res = {}
            elif m == "param.inject":
                res = {}
            elif m == "stage.capture":
                res = {
                    "width": 640,
                    "height": 360,
                    "dataUrl": "data:image/png;base64," + base64.b64encode(fake_png).decode("ascii"),
                }
            else:
                res = {}
            await ws.send(json.dumps({"kind": "response", "id": msg["id"], "result": res}))

    stop_srv = threading.Event()

    def _run_srv() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _main() -> None:
            async with websockets.serve(handler, "127.0.0.1", port):
                while not stop_srv.is_set():
                    await asyncio.sleep(0.05)

        loop.run_until_complete(_main())

    t = threading.Thread(target=_run_srv, daemon=True)
    t.start()

    client = PersonaPluginClient(url=f"ws://127.0.0.1:{port}", token="secret-test-token")
    try:
        assert client.start(timeout_s=5.0) is True
        assert auth_seen == ["Bearer secret-test-token"]
        info = client.ensure_vmc_receiver(vmc_port=39539, bind_primary_avatar=True)
        assert info == {"sourceId": "vmc-flowhmr-1", "boundInstanceId": "inst-vrm-1"}
        out_png = client.capture_stage_png(tmp_path / "stage.png")
        assert out_png.read_bytes() == fake_png
        names = [m for m, _ in received_methods]
        assert names[:6] == [
            "session.identify",
            "settings.get",
            "tracking.addSource",
            "pose.setEnabled",
            "instance.list",
            "instance.setTrackingSources",
        ]
    finally:
        client.stop()
        stop_srv.set()
        t.join(timeout=2.0)
