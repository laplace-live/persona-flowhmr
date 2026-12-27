"""Binary OSC #bundle & VMC protocol parity tests against LAPLACE Persona's TypeScript decoder."""

from __future__ import annotations

import json
import logging
import shutil
import socket
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from persona_flowhmr import vmc_sender
from persona_flowhmr.face import ARKIT_SHAPES
from persona_flowhmr.retarget import (
    SMPLH_TO_UNITY_BONES,
    CanonicalPoseFrame,
    pose_to_vmc_bones,
    pose_to_vmc_expressions,
)
from persona_flowhmr.vmc_sender import encode_vmc_bundle


def _decode_osc_bundle_py(buf: bytes) -> list[tuple[str, list[str | float | int]]]:
    assert buf[:8] == b"#bundle\x00"
    _timetag = struct.unpack(">Q", buf[8:16])[0]
    at = 16
    messages: list[tuple[str, list[str | float | int]]] = []
    while at < len(buf):
        size = struct.unpack(">I", buf[at : at + 4])[0]
        at += 4
        elem = buf[at : at + size]
        at += size

        def _read_str(b: bytes, off: int) -> tuple[str, int]:
            end = b.index(0, off)
            nxt = off + ((end - off + 4) & ~3)
            return b[off:end].decode("utf-8"), nxt

        addr, p = _read_str(elem, 0)
        tags, p = _read_str(elem, p)
        assert tags.startswith(",")
        args: list[str | float | int] = []
        for t in tags[1:]:
            if t == "s":
                s_val, p = _read_str(elem, p)
                args.append(s_val)
            elif t == "f":
                args.append(struct.unpack(">f", elem[p : p + 4])[0])
                p += 4
            elif t == "i":
                args.append(struct.unpack(">i", elem[p : p + 4])[0])
                p += 4
            else:
                raise AssertionError(f"Unexpected OSC tag: {t}")
        messages.append((addr, args))
    return messages


def test_osc_bundle_binary_layout() -> None:
    quats = np.zeros((52, 4), dtype=np.float32)
    quats[:, 3] = 1.0
    pose = CanonicalPoseFrame(
        media_time_s=0.5,
        capture_mono_s=10.0,
        frame_index=15,
        quats_rh_xyzw=quats,
        hips_pos_rh=np.array([0.25, 0.92, -0.15], dtype=np.float32),
    )
    bones = pose_to_vmc_bones(pose, mirror=False)
    assert len(bones) == 52
    pkt = encode_vmc_bundle(bones)

    msgs = _decode_osc_bundle_py(pkt)
    assert len(msgs) == 54  # 1 root + 52 bones + 1 OK
    assert msgs[0][0] == "/VMC/Ext/Root/Pos"
    assert msgs[0][1][0] == "root"
    assert msgs[-1] == ("/VMC/Ext/OK", [1, 3, 1])

    seen_names = [m[1][0] for m in msgs[1:53]]
    assert tuple(seen_names) == SMPLH_TO_UNITY_BONES
    # Hips X negated in VMC Unity space (-0.25) so Persona's `unityVec3ToThree` recovers +0.25.
    assert np.allclose(msgs[1][1][1:4], [-0.25, 0.92, -0.15], atol=1e-6)


@pytest.mark.parametrize("mirror", [False, True])
def test_osc_bundle_carries_a_whole_face_and_its_release(mirror: bool) -> None:
    face = np.zeros(52, dtype=np.float32)
    face[ARKIT_SHAPES.index("eyeBlinkLeft")], face[ARKIT_SHAPES.index("jawOpen")] = 1.0, 0.25
    quats = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (52, 1))
    pose = CanonicalPoseFrame(0.0, 0.0, 0, quats, np.zeros(3, dtype=np.float32), face=face)
    bones, expressions = pose_to_vmc_bones(pose, mirror=mirror), pose_to_vmc_expressions(pose, mirror=mirror)
    camera = ("Camera", (0.0, 1.0, 3.0), (0.0, 0.0, 0.0, 1.0), 40.0)
    packet = encode_vmc_bundle(bones, camera=camera, expressions=expressions)
    assert len(packet) < 9216  # macOS doesn't send larger datagrams.

    messages = _decode_osc_bundle_py(packet)
    assert [args[0] for address, args in messages if address == "/VMC/Ext/Bone/Pos"][52:] == ["LeftEye", "RightEye"]
    assert [address for address, _ in messages[-55:]] == [
        "/VMC/Ext/Cam", *["/VMC/Ext/Blend/Val"] * 52, "/VMC/Ext/Blend/Apply", "/VMC/Ext/OK",
    ]
    weights = dict(args for _, args in messages[-54:-2])
    assert tuple(weights) == ARKIT_SHAPES
    shut = "eyeBlinkRight" if mirror else "eyeBlinkLeft"
    assert {name: weight for name, weight in weights.items() if weight} == {shut: 1.0, "jawOpen": 0.25}
    assert messages[-1][1] == [1, 3, 1]

    released = _decode_osc_bundle_py(encode_vmc_bundle(bones, expressions=expressions, release_face=True))
    assert released[-1] == ("/VMC/Ext/OK", [0, 3, 1])


def test_vmc_sender_caches_host_lookups_but_re_resolves_periodically(monkeypatch: pytest.MonkeyPatch) -> None:
    sender = vmc_sender.VmcUdpSender("persona-pc.local", 39539)
    sender._sock.close()
    sent_to: list[tuple[str, int]] = []
    sender._sock = SimpleNamespace(sendto=lambda packet, addr: sent_to.append(addr) or len(packet))
    addresses = iter(["10.0.0.1", "10.0.0.2"])  # the host's DHCP lease changes mid-session
    clock = [100.0]
    monkeypatch.setattr(vmc_sender, "socket", SimpleNamespace(gethostbyname=lambda host: next(addresses)))
    monkeypatch.setattr(vmc_sender, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    quats = np.zeros((52, 4), dtype=np.float32)
    quats[:, 3] = 1.0
    bones = pose_to_vmc_bones(CanonicalPoseFrame(0.0, 0.0, 0, quats, np.zeros(3, dtype=np.float32)))
    sender.send_pose(bones)
    sender.send_pose(bones)  # within the TTL: no second lookup on the 60 Hz path
    clock[0] += 60.0
    sender.send_pose(bones)  # after it: the new address is picked up

    assert sent_to == [("10.0.0.1", 39539), ("10.0.0.1", 39539), ("10.0.0.2", 39539)]


def test_vmc_sender_keeps_last_address_when_a_dns_refresh_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sender = vmc_sender.VmcUdpSender("persona-pc.local", 39539)
    sender._sock.close()
    sent_to: list[tuple[str, int]] = []
    sender._sock = SimpleNamespace(sendto=lambda packet, addr: sent_to.append(addr) or len(packet))
    lookups = iter(["10.0.0.1", socket.gaierror(8, "nodename nor servname provided"), "10.0.0.2"])

    def gethostbyname(host: str) -> str:
        result = next(lookups)
        if isinstance(result, Exception):
            raise result
        return result

    clock = [100.0]
    monkeypatch.setattr(vmc_sender, "socket", SimpleNamespace(gethostbyname=gethostbyname))
    monkeypatch.setattr(vmc_sender, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    quats = np.zeros((52, 4), dtype=np.float32)
    quats[:, 3] = 1.0
    bones = pose_to_vmc_bones(CanonicalPoseFrame(0.0, 0.0, 0, quats, np.zeros(3, dtype=np.float32)))
    sender.send_pose(bones)
    clock[0] += 60.0
    with caplog.at_level(logging.WARNING, logger="persona_flowhmr.vmc_sender"):
        sender.send_pose(bones)  # the refresh fails: keep sending to the last working address instead of raising
    clock[0] += 60.0
    sender.send_pose(bones)  # the next refresh succeeds

    assert sent_to == [("10.0.0.1", 39539), ("10.0.0.1", 39539), ("10.0.0.2", 39539)]
    # The stale-address fallback is reported once, naming the host and the address still in use.
    assert [r.getMessage() for r in caplog.records] == [
        "VMC host 'persona-pc.local' lookup failed ([Errno 8] nodename nor servname provided); still sending to 10.0.0.1"
    ]


@pytest.mark.skipif(not Path(r"D:\Git\persona\node_modules").exists(), reason="Persona repo not present")
def test_persona_typescript_vmc_decoder_accepts_all_52_bones(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw_q = rng.normal(size=(52, 4)).astype(np.float32)
    raw_q /= np.linalg.norm(raw_q, axis=-1, keepdims=True)
    pose = CanonicalPoseFrame(
        media_time_s=1.0,
        capture_mono_s=2.0,
        frame_index=30,
        quats_rh_xyzw=raw_q,
        hips_pos_rh=np.array([0.12, 0.88, 0.34], dtype=np.float32),
    )
    pkt = encode_vmc_bundle(pose_to_vmc_bones(pose, mirror=False))
    pkt_file = tmp_path / "bundle.bin"
    pkt_file.write_bytes(pkt)

    script_file = tmp_path / "check_vmc.ts"
    script_file.write_text(
        "import fs from 'node:fs';\n"
        "import { decodeOscPacket } from 'D:/Git/persona/apps/desktop/src/shared/tracking/vmc/osc.ts';\n"
        "import { VmcPose } from 'D:/Git/persona/apps/desktop/src/shared/tracking/vmc/protocol.ts';\n"
        f"const buf = fs.readFileSync({json.dumps(pkt_file.as_posix())});\n"
        "const msgs = decodeOscPacket(new Uint8Array(buf));\n"
        "const vmc = new VmcPose();\n"
        "const changed = vmc.apply(msgs);\n"
        "const f = vmc.frame();\n"
        "console.log(JSON.stringify({changed, count: Object.keys(f.bones).length, bones: Object.keys(f.bones), hips: f.hipsPosition, root: f.rootPosition}));\n",
        encoding="utf-8",
    )
    pnpm_bin = shutil.which("pnpm") or "pnpm.cmd"
    proc = subprocess.run(
        [pnpm_bin, "--filter", "laplace-persona", "exec", "tsx", str(script_file)],
        cwd=r"D:\Git\persona",
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed["changed"] is True
    assert parsed["count"] == 52
    assert "leftThumbMetacarpal" in parsed["bones"]
    assert "leftThumbProximal" in parsed["bones"]
    assert "leftThumbDistal" in parsed["bones"]
    assert "rightLittleDistal" in parsed["bones"]
    assert np.allclose(parsed["hips"], [-0.12, 0.88, 0.34], atol=1e-5)
