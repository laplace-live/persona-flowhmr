import json
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from persona_flowhmr import motion_vrma
from persona_flowhmr.face import ARKIT_SHAPES, vrm_expressions
from persona_flowhmr.motion_vrma import write_vrma
from persona_flowhmr.retarget import CanonicalPoseFrame


def _pose(i: int) -> CanonicalPoseFrame:
    quats = np.tile([0, 0, 0, 1], (52, 1)).astype(np.float32)
    # The same physical orientation with opposite quaternion signs.
    quats[34] = np.array([0.6, 0, 0.8, 0]) * (-1 if i % 2 else 1)
    return CanonicalPoseFrame(i / 30, i / 30, i, quats, np.array([i / 30, 0.8, -0.2]))


def _read(path: Path):
    """The document, and every animated `(node, property)` with its times and values."""
    raw = path.read_bytes()
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    length, tag = struct.unpack_from("<I4s", raw, 12)
    assert tag == b"JSON" and length % 4 == 0
    doc = json.loads(raw[20 : 20 + length])
    data = raw[28 + length :]
    assert struct.unpack_from("<I4s", raw, 20 + length) == (len(data), b"BIN\0")
    assert doc["buffers"] == [{"byteLength": len(data)}]

    def values(accessor):
        info = doc["accessors"][accessor]
        view = doc["bufferViews"][info["bufferView"]]
        assert view["byteOffset"] % 4 == 0 and info["componentType"] == 5126
        array = np.frombuffer(data, "<f4", view["byteLength"] // 4, view["byteOffset"])
        return array.reshape(info["count"], -1)

    anim = doc["animations"][0]
    tracks = {}
    for channel in anim["channels"]:
        target = channel["target"]
        sampler = anim["samplers"][channel["sampler"]]
        tracks[target["node"], target["path"]] = values(sampler["output"])
    assert len(tracks) == len(anim["channels"])
    times = {tuple(values(sampler["input"])[:, 0].tolist()) for sampler in anim["samplers"]}
    assert len(times) == 1
    return doc, np.array(times.pop()), tracks


@pytest.mark.parametrize("chunk_size", [1, 2, 1024])
def test_vrma_hierarchy_and_animation_keys(tmp_path: Path, monkeypatch, chunk_size):
    monkeypatch.setattr(motion_vrma, "_CHUNK_FRAMES", chunk_size)
    path = tmp_path / "motion.vrma"
    poses = [_pose(i) for i in (90, 91, 93)]
    write_vrma(path, poses)
    doc, times, tracks = _read(path)
    extension = doc["extensions"]["VRMC_vrm_animation"]
    assert extension.keys() == {"specVersion", "humanoid"} and extension["specVersion"] == "1.0"
    bones = {name: info["node"] for name, info in extension["humanoid"]["humanBones"].items()}
    assert len(bones) == len(doc["nodes"]) == 52
    assert bones["leftThumbProximal"] in doc["nodes"][bones["leftThumbMetacarpal"]]["children"]
    assert bones["rightThumbMetacarpal"] in doc["nodes"][bones["rightHand"]]["children"]
    assert doc["nodes"][bones["hips"]]["translation"][1] > 0
    assert doc["nodes"][bones["leftUpperArm"]]["translation"][0] > 0
    assert doc["nodes"][bones["rightUpperArm"]]["translation"][0] < 0
    np.testing.assert_allclose(times, [0, 1 / 30, 0.1])
    assert len(tracks) == 53
    np.testing.assert_allclose(tracks[bones["hips"], "translation"], [p.hips_pos_rh for p in poses])
    for i in range(52):
        # Magnitude one and unit absolute dot product imply equal orientations.
        actual = tracks[i, "rotation"]
        expected = np.stack([p.quats_rh_xyzw[i] for p in poses])
        np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1)
        np.testing.assert_allclose(np.abs((actual * expected).sum(axis=1)), 1)
        assert np.all((actual[1:] * actual[:-1]).sum(axis=1) >= 0)


@pytest.mark.parametrize("perfect_sync", [False, True])
@pytest.mark.parametrize("chunk_size", [2, 1024])
def test_vrma_face(tmp_path: Path, monkeypatch, chunk_size, perfect_sync):
    monkeypatch.setattr(motion_vrma, "_CHUNK_FRAMES", chunk_size)
    faces = np.random.default_rng(0).random((5, 52)).astype(np.float32)
    path = tmp_path / "motion.vrma"
    write_vrma(path, [replace(_pose(i), face=face) for i, face in enumerate(faces)], perfect_sync=perfect_sync)
    doc, _, tracks = _read(path)
    extension = doc["extensions"]["VRMC_vrm_animation"]
    assert len(extension["humanoid"]["humanBones"]) == 52  # The eyes aren't bones here, as the gaze is a track.

    if perfect_sync:
        # Avatars spell these names with a small or a capital first letter.
        shapes = {name: faces[:, i] for i, name in enumerate(ARKIT_SHAPES) if not name.startswith("eyeLook")}
        expected = shapes | {name[0].upper() + name[1:]: weights for name, weights in shapes.items()}
        assert extension["expressions"].keys() == {"custom"} and len(expected) == 88
    else:
        expected = vrm_expressions(faces)
        assert extension["expressions"].keys() == {"preset"}
    ((_, expressions),) = extension["expressions"].items()
    assert expressions.keys() == expected.keys()
    for name, weights in expected.items():
        node = expressions[name]["node"]
        assert node in doc["scenes"][0]["nodes"] and doc["nodes"][node]["name"] == name
        np.testing.assert_allclose(tracks[node, "translation"], np.stack((weights, 0 * weights, 0 * weights), axis=1))

    turns = Rotation.from_quat(tracks[extension["lookAt"]["node"], "rotation"]).as_euler("YXZ", degrees=True)
    left, right, up, down = (
        faces[:, [ARKIT_SHAPES.index(name) for name in names]].mean(axis=1)
        for names in (
            ("eyeLookOutLeft", "eyeLookInRight"),
            ("eyeLookInLeft", "eyeLookOutRight"),
            ("eyeLookUpLeft", "eyeLookUpRight"),
            ("eyeLookDownLeft", "eyeLookDownRight"),
        )
    )
    expected_turns = 85 * np.stack((left - right, down - up, 0 * up), axis=1)
    np.testing.assert_allclose(turns, expected_turns, atol=1e-3)
    assert len(tracks) == 53 + len(expected) + 1


def test_vrma_gaze_keeps_its_direction_all_the_way_up(tmp_path):
    face = np.zeros(52, dtype=np.float32)
    face[[ARKIT_SHAPES.index(f"eyeLook{way}") for way in ("UpLeft", "UpRight", "OutLeft", "InRight")]] = (1, 1, 0.5, 0.5)
    write_vrma(tmp_path / "up.vrma", [replace(_pose(0), face=face)])
    doc, _, tracks = _read(tmp_path / "up.vrma")
    (turn,) = tracks[doc["extensions"]["VRMC_vrm_animation"]["lookAt"]["node"], "rotation"]
    np.testing.assert_allclose(Rotation.from_quat(turn).as_euler("YXZ", degrees=True), (42.5, -85, 0), atol=0.01)


def test_perfect_sync_needs_a_face(tmp_path):
    with pytest.raises(ValueError, match="with a face"):
        write_vrma(tmp_path / "motion.vrma", [_pose(0)], perfect_sync=True)
    assert not list(tmp_path.iterdir())


def test_vrma_rejects_nonmonotonic_time_across_chunks_without_replacing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(motion_vrma, "_CHUNK_FRAMES", 2)
    path = tmp_path / "motion.vrma"
    path.write_bytes(b"prior take")
    with pytest.raises(ValueError, match="timestamps"):
        write_vrma(path, [_pose(7), _pose(8), _pose(8)])
    assert path.read_bytes() == b"prior take" and list(tmp_path.iterdir()) == [path]


def test_vrma_reads_a_large_source_in_one_bounded_pass(tmp_path, monkeypatch):
    class LazyTake:
        passes = 0

        def __len__(self):
            return 41

        def __getitem__(self, i):
            assert isinstance(i, int)
            return _pose(range(len(self))[i])

        def __iter__(self):
            self.passes += 1
            return (self[i] for i in range(len(self)))

    original_stack = np.stack
    chunk_size = 7

    def bounded_stack(values):
        assert len(values) <= chunk_size
        return original_stack(values)

    monkeypatch.setattr(motion_vrma, "_CHUNK_FRAMES", chunk_size)
    monkeypatch.setattr(motion_vrma.np, "stack", bounded_stack)
    source = LazyTake()
    write_vrma(tmp_path / "motion.vrma", source)
    assert source.passes == 1
