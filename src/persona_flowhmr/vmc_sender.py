"""Zero-dependency binary OSC 1.0 #bundle encoder and UDP VMC sender.

Matches LAPLACE Persona's VMC receiver (`apps/desktop/src/shared/tracking/vmc/protocol.ts`
and `osc-encode.ts`): packs `/VMC/Ext/Root/Pos`, all 52 `/VMC/Ext/Bone/Pos` messages and the
face's `/VMC/Ext/Blend/Val` into a single atomic UDP datagram per tick so Persona's 10 ms
forward throttle never splits a pose across frames.
"""

from __future__ import annotations

import functools
import logging
import socket
import struct
import time
from collections.abc import Iterable

Pos3 = tuple[float, float, float]
Quat4 = tuple[float, float, float, float]  # (x, y, z, w)
BoneTransform = tuple[str, Pos3, Quat4]
CameraTransform = tuple[str, Pos3, Quat4, float]  # (name, pos, quat, fov_deg)
Expression = tuple[str, float]  # (name, weight)

_SIZE = struct.Struct(">I")
_POS7 = struct.Struct(">7f")  # (px, py, pz, qx, qy, qz, qw)
_CAM8 = struct.Struct(">8f")  # (px, py, pz, qx, qy, qz, qw, fov)
_WEIGHT = struct.Struct(">f")
_BUNDLE_HEADER = b"#bundle\x00" + struct.pack(">Q", 1)  # immediate timetag = 1
_RESOLVE_TTL_S = 5.0  # how long a resolved target address is reused before looking the host up again
_log = logging.getLogger(__name__)


def encode_osc_string(value: str) -> bytes:
    """Encode an ASCII OSC string with NUL terminator and 4-byte padding."""
    raw = value.encode("utf-8") + b"\x00"
    pad = (4 - (len(raw) & 3)) & 3
    return raw + (b"\x00" * pad)


_TAGS_POS7 = encode_osc_string(",sfffffff")
_TAGS_CAM8 = encode_osc_string(",sffffffff")
_TAGS_WEIGHT = encode_osc_string(",sf")


def _bundle_element(msg: bytes) -> bytes:
    """Prefix an OSC message with its big-endian byte size, as stored inside a `#bundle`."""
    return _SIZE.pack(len(msg)) + msg


@functools.cache
def _bone_element_head(name: str) -> bytes:
    """Size prefix + `/VMC/Ext/Bone/Pos ,sfffffff <name>`: everything before a bone's 7 floats."""
    head = encode_osc_string("/VMC/Ext/Bone/Pos") + _TAGS_POS7 + encode_osc_string(name)
    return _SIZE.pack(len(head) + _POS7.size) + head


@functools.cache
def _cam_element_head(name: str) -> bytes:
    """Size prefix + `/VMC/Ext/Cam ,sffffffff <name>`: everything before a camera's 8 floats."""
    head = encode_osc_string("/VMC/Ext/Cam") + _TAGS_CAM8 + encode_osc_string(name)
    return _SIZE.pack(len(head) + _CAM8.size) + head


@functools.cache
def _expression_element_head(name: str) -> bytes:
    """Size prefix + `/VMC/Ext/Blend/Val ,sf <name>`: everything before an expression's weight."""
    head = encode_osc_string("/VMC/Ext/Blend/Val") + _TAGS_WEIGHT + encode_osc_string(name)
    return _SIZE.pack(len(head) + _WEIGHT.size) + head


# Identity root transform and `/VMC/Ext/OK` status (`loaded=1, calibrated=3, tracking=1`) never change.
_ROOT_ELEMENT = _bundle_element(
    encode_osc_string("/VMC/Ext/Root/Pos")
    + _TAGS_POS7
    + encode_osc_string("root")
    + _POS7.pack(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
)
_OK_HEAD = encode_osc_string("/VMC/Ext/OK") + encode_osc_string(",iii")
_OK_ELEMENT = _bundle_element(_OK_HEAD + struct.pack(">3i", 1, 3, 1))
# With `loaded=0`, a receiver lets go of the face and has the avatar blink by itself again.
_GONE_ELEMENT = _bundle_element(_OK_HEAD + struct.pack(">3i", 0, 3, 1))
_APPLY_ELEMENT = _bundle_element(encode_osc_string("/VMC/Ext/Blend/Apply") + encode_osc_string(","))


def encode_vmc_bundle(
    bones: Iterable[BoneTransform],
    *,
    camera: CameraTransform | None = None,
    expressions: Iterable[Expression] | None = None,
    release_face: bool = False,
) -> bytes:
    """Pack root, all humanoid bones, optional `/VMC/Ext/Cam` and expressions, and `/VMC/Ext/OK` into one OSC `#bundle`."""
    parts = [_BUNDLE_HEADER, _ROOT_ELEMENT]
    for name, pos, quat in bones:
        parts.append(_bone_element_head(name))
        parts.append(_POS7.pack(*pos, *quat))
    if camera is not None:
        cam_name, cam_pos, cam_quat, cam_fov = camera
        parts.append(_cam_element_head(cam_name))
        parts.append(_CAM8.pack(*cam_pos, *cam_quat, cam_fov))
    if expressions is not None:
        for name, weight in expressions:
            parts.append(_expression_element_head(name))
            parts.append(_WEIGHT.pack(weight))
        parts.append(_APPLY_ELEMENT)
    parts.append(_GONE_ELEMENT if release_face else _OK_ELEMENT)
    return b"".join(parts)


class VmcUdpSender:
    """Non-blocking UDP sender for VMC OSC `#bundle` packets."""

    def __init__(self, host: str = "127.0.0.1", port: int = 39539) -> None:
        self.host = host
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
        # ((host, port), (ip, port), expires_at): the address `sendto` uses for the current target.
        self._resolved: tuple[tuple[str, int], tuple[str, int], float] | None = None
        self.packets_sent = 0

    def set_target(self, host: str, port: int) -> None:
        self.host = host
        self.port = int(port)

    def send_pose(
        self,
        bones: Iterable[BoneTransform],
        *,
        camera: CameraTransform | None = None,
        expressions: Iterable[Expression] | None = None,
        release_face: bool = False,
    ) -> int:
        """Send one pose. Receivers keep showing the last expressions until others come, or until `release_face`."""
        target = (self.host, self.port)
        now = time.monotonic()
        resolved = self._resolved
        if resolved is None or resolved[0] != target or now >= resolved[2]:
            # Look a host name up every few seconds rather than inside every 60 Hz `sendto`, so DNS changes still land.
            try:
                addr = (socket.gethostbyname(target[0]), target[1])
            except OSError as exc:
                if resolved is None or resolved[0] != target:
                    raise
                # A failed refresh keeps the last working address and retries after the TTL.
                _log.warning("VMC host %r lookup failed (%s); still sending to %s", target[0], exc, resolved[1][0])
                addr = resolved[1]
            resolved = (target, addr, now + _RESOLVE_TTL_S)
            self._resolved = resolved
        bundle = encode_vmc_bundle(bones, camera=camera, expressions=expressions, release_face=release_face)
        sent = self._sock.sendto(bundle, resolved[1])
        self.packets_sent += 1
        return sent

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
