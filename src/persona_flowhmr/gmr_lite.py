"""Google's GMR as fixed-shape GPU work: face crops in, expressions, eyelids and gaze out.

GMR reads the shape, expression and pose of GNM, Google's parametric head, from a picture of a face. A second, small
network translates GNM's expression into the face-tracking shapes of OpenXR. Google publishes both as TFLite models
only, which run on the CPU, so this module takes the weights out of those files and runs them through PyTorch layers.
Most of ARKit's shapes don't come from that translation but from a fit to GNM's own face (`ShapeFit`).
"""

from __future__ import annotations

import struct
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel

from .cuda_graph import ATTENTION_KERNELS
from .face import ARKIT_SHAPES

FACE_CROP_SIZE = 252
_HEADS = 16

# The mapper's outputs, in order. `_l` and `_r` are the person's own left and right, and `t` and `b` the two lips.
_OPENXR_SHAPES = """
    brow_lowerer_l brow_lowerer_r cheek_puff_l cheek_puff_r cheek_raiser_l cheek_raiser_r cheek_suck_l cheek_suck_r
    chin_raiser_b chin_raiser_t dimpler_l dimpler_r eyes_closed_l eyes_closed_r eyes_look_down_l eyes_look_down_r
    eyes_look_left_l eyes_look_left_r eyes_look_right_l eyes_look_right_r eyes_look_up_l eyes_look_up_r
    inner_brow_raiser_l inner_brow_raiser_r jaw_drop jaw_sideways_left jaw_sideways_right jaw_thrust
    lid_tightener_l lid_tightener_r lip_corner_depressor_l lip_corner_depressor_r lip_corner_puller_l
    lip_corner_puller_r lip_funneler_lb lip_funneler_lt lip_funneler_rb lip_funneler_rt lip_pressor_l lip_pressor_r
    lip_pucker_l lip_pucker_r lip_stretcher_l lip_stretcher_r lip_suck_lb lip_suck_lt lip_suck_rb lip_suck_rt
    lip_tightener_l lip_tightener_r lips_toward lower_lip_depressor_l lower_lip_depressor_r mouth_left mouth_right
    nose_wrinkler_l nose_wrinkler_r outer_brow_raiser_l outer_brow_raiser_r upper_lid_raiser_l upper_lid_raiser_r
    upper_lip_raiser_l upper_lip_raiser_r tongue_out tongue_left tongue_right tongue_up tongue_down
""".split()

# ARKit's shapes in terms of OpenXR's, all on at once where there are several. Looks are left out, as the gaze tells more.
_ONE_PER_SIDE = {
    "browDown": "brow_lowerer",
    "browOuterUp": "outer_brow_raiser",
    "cheekSquint": "cheek_raiser",
    "eyeBlink": "eyes_closed",
    "eyeSquint": "lid_tightener",
    "eyeWide": "upper_lid_raiser",
    "mouthDimple": "dimpler",
    "mouthFrown": "lip_corner_depressor",
    "mouthLowerDown": "lower_lip_depressor",
    "mouthPress": "lip_pressor",
    "mouthSmile": "lip_corner_puller",
    "mouthStretch": "lip_stretcher",
    "mouthUpperUp": "upper_lip_raiser",
    "noseSneer": "nose_wrinkler",
}
_WHOLE_FACE = {
    "browInnerUp": ("inner_brow_raiser_l", "inner_brow_raiser_r"),
    "cheekPuff": ("cheek_puff_l", "cheek_puff_r"),
    "jawForward": ("jaw_thrust",),
    "jawLeft": ("jaw_sideways_left",),
    "jawOpen": ("jaw_drop",),
    "jawRight": ("jaw_sideways_right",),
    "mouthClose": ("lips_toward",),
    "mouthFunnel": ("lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt"),
    "mouthLeft": ("mouth_left",),
    "mouthPucker": ("lip_pucker_l", "lip_pucker_r"),
    "mouthRight": ("mouth_right",),
    "mouthRollLower": ("lip_suck_lb", "lip_suck_rb"),
    "mouthRollUpper": ("lip_suck_lt", "lip_suck_rt"),
    "mouthShrugLower": ("chin_raiser_b",),
    "mouthShrugUpper": ("chin_raiser_t",),
    "tongueOut": ("tongue_out",),
}

# `ShapeFit` finds the others. These agree more with other face trackers as Google's mapper has them.
_FROM_MAPPER = (
    "cheekPuff",
    "eyeSquint",
    "mouthClose",
    "mouthFunnel",
    "mouthLowerDown",
    "mouthPucker",
    "mouthShrug",
    "tongueOut",
)
# What a shape at full weight costs, in mm^2 of the mean squared distance between the faces, and how many times as much
# those do that pass for others or make a face crooked. The spring is a price on the weight's square.
_PRICE, _SPRING = 0.05, 0.06
_DEARER = {
    "jawForward": 10,
    "jawLeft": 3,
    "jawRight": 3,
    "mouthLeft": 4,
    "mouthRight": 4,
    "mouthRoll": 3,
    "noseSneer": 3,
}
_LIPS_IMPORTANCE = 4  # How many times a point on the lips counts as much as one elsewhere on the face.

# GNM's vertices around the left eye: the outer and the inner corner, five along the upper lid and five along the
# lower one. The right eye has the same ones further on.
_LEFT_EYE_VERTICES = (580, 634, 1162, 1165, 1278, 1279, 1281, 592, 600, 604, 611, 615)
_TO_RIGHT_EYE = 6128


class _FlatTable:
    """A table in a FlatBuffer, the file format of TFLite models. Its fields go by their number in TFLite's schema."""

    def __init__(self, data: np.ndarray, at: int) -> None:
        self._data, self._at = data, at

    def _read(self, fmt: str, at: int) -> int:
        return struct.unpack_from("<" + fmt, self._data, at)[0]

    def _locate(self, field: int) -> int | None:
        """Where a field is stored; None if the file leaves it out."""
        layout, slot = self._at - self._read("i", self._at), 4 + 2 * field
        offset = self._read("H", layout + slot) if slot < self._read("H", layout) else 0
        return self._at + offset if offset else None

    def number(self, field: int, fmt: str) -> int:
        at = self._locate(field)
        return 0 if at is None else self._read(fmt, at)

    def _vector(self, field: int) -> tuple[int, int]:
        """Where a vector starts, and its length."""
        at = self._locate(field)
        if at is None:
            return 0, 0
        at += self._read("I", at)
        return at + 4, self._read("I", at)

    def array(self, field: int, dtype: str) -> np.ndarray:
        at, length = self._vector(field)
        return np.frombuffer(self._data, dtype, length, at)

    def tables(self, field: int) -> list[_FlatTable]:
        at, length = self._vector(field)
        return [_FlatTable(self._data, i + self._read("I", i)) for i in range(at, at + 4 * length, 4)]


def read_constants(path: str | Path) -> Iterator[np.ndarray]:
    """The constants in a TFLite model's first graph, in the order in which its operators take them."""
    data = np.memmap(path, np.uint8, "r")
    model = _FlatTable(data, struct.unpack_from("<I", data)[0])
    graph, buffers = model.tables(2)[0], model.tables(4)
    tensors = graph.tables(0)
    for operator in graph.tables(3):
        for index in operator.array(1, "<i4"):
            if index < 0:
                continue  # An optional input that this operator does without.
            tensor = tensors[index]
            buffer = buffers[tensor.number(2, "I")]
            dtype = {0: "<f4", 2: "<i4"}.get(tensor.number(1, "b"))
            content = buffer.array(0, "u1")
            if not len(content) and buffer.number(1, "Q") > 1:  # Large files keep their weights behind the FlatBuffer.
                start = buffer.number(1, "Q")
                content = data[start : start + buffer.number(2, "Q")]
            if dtype is not None and len(content):
                yield np.frombuffer(content, dtype).reshape(tensor.array(0, "<i4"))


def _weights(path: str | Path) -> Iterator[np.ndarray]:
    """A network's weights, without the scalars and shapes between them."""
    return (c for c in read_constants(path) if c.dtype == np.float32 and c.size > 1)


def _parameter(array: np.ndarray, dtype: torch.dtype = torch.float32) -> nn.Parameter:
    return nn.Parameter(torch.tensor(array, dtype=dtype), requires_grad=False)


class _Linear(nn.Module):
    """A dense layer in `dtype` on float32 tokens."""

    def __init__(self, weights: Iterator[np.ndarray], dtype: torch.dtype = torch.float32, *, bias: bool = True) -> None:
        super().__init__()
        self.weight = _parameter(next(weights), dtype)
        self.bias = _parameter(next(weights), dtype) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class _Norm(nn.Module):
    def __init__(self, weights: Iterator[np.ndarray]) -> None:
        super().__init__()
        self.scale = _parameter(next(weights).reshape(-1))
        self.bias = _parameter(next(weights).reshape(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), self.scale.shape, self.scale, self.bias, eps=1e-6)


class _Attention(nn.Module):
    def __init__(self, weights: Iterator[np.ndarray], dtype: torch.dtype, *, bias: bool = True) -> None:
        super().__init__()
        self.key, self.value, self.query = (_Linear(weights, dtype) for _ in range(3))
        self.project = _Linear(weights, dtype, bias=bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q, k, v = (
            layer(tokens).unflatten(-1, (_HEADS, -1)).transpose(1, 2)
            for layer, tokens in ((self.query, x), (self.key, context), (self.value, context))
        )
        # The released weights include the usual division by the square root of the head size.
        out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        return self.project(out.transpose(1, 2).flatten(2)).float()


class _Mlp(nn.Module):
    def __init__(self, weights: Iterator[np.ndarray], dtype: torch.dtype) -> None:
        super().__init__()
        self.expand, self.project = _Linear(weights, dtype), _Linear(weights, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(F.gelu(self.expand(x), approximate="tanh")).float()


class _EncoderLayer(nn.Module):
    def __init__(self, weights: Iterator[np.ndarray], dtype: torch.dtype) -> None:
        super().__init__()
        self.norm, self.attention = _Norm(weights), _Attention(weights, dtype)
        self.mlp_norm, self.mlp = _Norm(weights), _Mlp(weights, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        x = x + self.attention(h, h)
        return x + self.mlp(self.mlp_norm(x))


class _FirstDecoderLayer(nn.Module):
    """The first decoder layer always starts from the same queries, so TFLite's converter precomputed most of it."""

    def __init__(self, weights: Iterator[np.ndarray], dtype: torch.dtype) -> None:
        super().__init__()
        mean_square, squared_mean, scale, centered, bias = (next(weights) for _ in range(5))
        deviation = np.sqrt(mean_square - squared_mean + 1e-6)[..., None]
        self.normed_queries = _parameter(centered / deviation * scale + bias)
        self.memory_norm, self.attention = _Norm(weights), _Attention(weights, dtype, bias=False)
        self.queries = _parameter(next(weights))  # with the attention's bias already added
        self.mlp_norm, self.mlp = _Norm(weights), _Mlp(weights, dtype)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        queries = self.normed_queries.expand(memory.shape[0], -1, -1)
        x = self.queries + self.attention(queries, self.memory_norm(memory))
        return x + self.mlp(self.mlp_norm(x))


class _DecoderLayer(nn.Module):
    def __init__(self, weights: Iterator[np.ndarray], dtype: torch.dtype) -> None:
        super().__init__()
        self.self_norm, self.self_attention = _Norm(weights), _Attention(weights, dtype)
        self.norm, self.memory_norm, self.attention = _Norm(weights), _Norm(weights), _Attention(weights, dtype)
        self.mlp_norm, self.mlp = _Norm(weights), _Mlp(weights, dtype)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        h = self.self_norm(x)
        x = x + self.self_attention(h, h)
        x = x + self.attention(self.norm(x), self.memory_norm(memory))
        return x + self.mlp(self.mlp_norm(x))


class GmrNetwork(nn.Module):
    """GMR: `(B, 252, 252, 3)` uint8 RGB crops -> GNM's expression, identity and joint rotations, all float32.

    A crop is a square around the head, 1.2 times as large. Matrix products run in `dtype`, on a float32 stream.
    """

    def __init__(self, path: str | Path, dtype: torch.dtype) -> None:
        super().__init__()
        weights = _weights(path)
        self.patches = _parameter(next(weights).transpose(0, 3, 1, 2))
        self.patch_bias = _parameter(next(weights))
        self.positions = _parameter(next(weights).reshape(1, -1, 1024))
        self.first_tokens = _parameter(next(weights))
        self.encoder = nn.ModuleList(_EncoderLayer(weights, dtype) for _ in range(24))
        self.encoder_norm = _Norm(weights)
        self.memory_token = _parameter(next(weights))
        self.first_layer = _FirstDecoderLayer(weights, dtype)
        self.layers = nn.ModuleList(_DecoderLayer(weights, dtype) for _ in range(9))
        self.norm = _Norm(weights)
        self.rotations = _Linear(weights)
        _Linear(weights)  # the head's place in the crop's camera, which no one needs
        self.identity, self.expression = _Linear(weights), _Linear(weights)

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(B, 383)`, `(B, 253)` and `(B, 4, 3, 3)`: neck, head, left eye and right eye, each in its parent."""
        n = crops.shape[0]
        pixels = crops.permute(0, 3, 1, 2).float()
        x = F.conv2d(pixels, self.patches, self.patch_bias, stride=self.patches.shape[-1]).flatten(2).mT
        x = torch.cat((self.first_tokens.expand(n, -1, -1), x + self.positions), dim=1)
        with sdpa_kernel(ATTENTION_KERNELS, set_priority=True):
            for layer in self.encoder:
                x = layer(x)
            memory = torch.cat((self.memory_token.expand(n, -1, -1), self.encoder_norm(x)), dim=1)
            x = self.first_layer(memory)
            for layer in self.layers:
                x = layer(x, memory)
        rotations, _, identity, expression = self.norm(x)[:, 4:8].unbind(1)
        two_axes = self.rotations(rotations).unflatten(-1, (4, 2, 3))
        right = F.normalize(two_axes[:, :, 0], dim=-1)
        forward = F.normalize(torch.linalg.cross(right, two_axes[:, :, 1]), dim=-1)
        axes = torch.stack((right, torch.linalg.cross(forward, right), forward), dim=-1)
        return self.expression(expression), self.identity(identity), axes


class ShapeMapper(nn.Module):
    """Google's translation of GNM's expression `(B, 383)` into OpenXR's 68 shapes `(B, 68)`, each 0..1."""

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        weights = _weights(path)

        def layer() -> tuple[nn.Module, ...]:
            return _Linear(weights), _Norm(weights), nn.GELU(approximate="tanh")

        self.trunk = nn.Sequential(_Linear(weights, bias=False), *layer())
        self.upper_face = nn.Sequential(*layer(), _Linear(weights))
        self.lower_face = nn.Sequential(*layer(), *layer(), _Linear(weights))
        self.scale = _parameter(1.5 * next(weights))
        self.tongue = nn.Sequential(
            _Linear(weights), nn.ReLU(), _Linear(weights), nn.ReLU(), _Linear(weights), nn.ReLU(), _Linear(weights)
        )
        order = next(c for c in read_constants(path) if c.dtype == np.int32 and c.size == self.scale.numel())
        self.register_buffer("order", torch.tensor(order.reshape(-1), dtype=torch.long))

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        # GNM lists the left eye's region, then the right eye's, the lower face and the tongue.
        x = self.trunk(torch.cat((expression[:, :50], expression[:, 100:150], expression[:, 200:350]), dim=1))
        face = torch.cat((self.upper_face(x), self.lower_face(x)), dim=1)[:, self.order]
        return torch.cat(((face.sigmoid() * self.scale).clamp(0, 1), self.tongue(expression[:, 350:362]).sigmoid()), 1)


class ShapeFit(nn.Module):
    """The weights of the shapes that come closest to an expression, at a price for each.

    Many shapes move a face nearly alike, so the same face can be put together in many ways. Google's mapper makes a
    smile out of dimples and pressed lips as much as out of the smile. That looks right on GNM's head, but the artists
    who make avatars put all of it into the smile. The prices leave a face with few shapes, which are the obvious ones.
    """

    _STEPS, _PULL, _REACH = 40, 0.2, 1.8  # They get within 0.02 of the exact weights.

    def __init__(self, expressions: np.ndarray, shapes: np.ndarray, known: np.ndarray, prices: np.ndarray) -> None:
        """Takes how each number of an expression and each shape moves the face, as `(count, points, 3)` in mm.

        The weights of the shapes marked in `known` are given, and the fit finds the others.
        """
        super().__init__()
        points = shapes.shape[1]
        expressions, shapes = (moves.reshape(len(moves), -1).astype(np.float64) for moves in (expressions, shapes))
        toward = shapes[~known].T / points
        curvature = shapes[~known] @ toward + _SPRING * np.eye(toward.shape[1])
        unit = 1 / np.sqrt(np.diag(curvature))  # Counts the weights in units that make every shape equally steep.
        pulled = curvature * unit * unit[:, None] + self._PULL * np.eye(len(unit))
        for name, values in {
            "from_expression": expressions @ toward * unit,
            "from_known": shapes[known] @ toward * unit,
            "price": prices[~known] / 2 * unit,
            "inverse": np.linalg.inv(pulled),
            "unit": unit,
        }.items():
            self.register_buffer(name, torch.from_numpy(values).float())

    def forward(self, expression: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """The weights 0..1 of the shapes that aren't known: `(B, E)` and `(B, K)` -> `(B, S - K)`."""
        slope = expression @ self.from_expression - known @ self.from_known - self.price
        # ADMM: solve without the limits, go a bit past that and then back to within the limits, again and again.
        start = slope @ self.inverse
        weights = excess = torch.zeros_like(slope)
        for _ in range(self._STEPS):
            solved = torch.addmm(start, weights - excess, self.inverse, alpha=self._PULL)
            moved = torch.lerp(weights, solved, self._REACH) + excess
            weights = torch.minimum(moved.clamp(min=0), 1 / self.unit)
            excess = moved - weights
        return weights * self.unit


class ArkitShapes(nn.Module):
    """GNM's expression `(B, 383)` -> weights 0..1 of `ARKIT_SHAPES` `(B, 52)`, but 0 for blinks, wide eyes and looks."""

    def __init__(self, mapper_path: str | Path, head: Mapping[str, np.ndarray], openxr_basis: np.ndarray) -> None:
        super().__init__()
        parts = dict(_WHOLE_FACE)
        for shape, source in _ONE_PER_SIDE.items():
            parts |= {shape + "Left": (source + "_l",), shape + "Right": (source + "_r",)}
        sources = {shape: [_OPENXR_SHAPES.index(name) for name in names] for shape, names in parts.items()}
        from_mapper = [shape for shape in sources if shape.startswith(_FROM_MAPPER)]
        known = np.array([shape in from_mapper for shape in sources])

        self.mapper = ShapeMapper(mapper_path)
        to_known = torch.zeros(len(_OPENXR_SHAPES), len(from_mapper))
        for column, shape in enumerate(from_mapper):
            to_known[sources[shape], column] = 1 / len(sources[shape])
        self.register_buffer("to_known", to_known)

        groups = dict(zip(head["vertex_group_names"].tolist(), head["vertex_groups"] > 0.5))
        lips = groups["upper_lip"] | groups["lower_lip"]
        points = np.flatnonzero(groups["hockey_mask"] | lips)
        importance = np.where(lips[points], _LIPS_IMPORTANCE, 1)
        mm = 1000 * np.sqrt(importance / importance.mean())[:, None]
        moves = np.stack([openxr_basis[places][:, points].sum(axis=0) for places in sources.values()])
        prices = np.array([next((x for name, x in _DEARER.items() if shape.startswith(name)), 1) for shape in sources])
        self.fit = ShapeFit(head["expression_basis"][:, points] * mm, moves * mm, known, _PRICE * prices)

        # The known shapes come first, then the fitted ones and a 0 for those that aren't told here.
        columns = from_mapper + [shape for shape in sources if shape not in from_mapper]
        told = [shape if not shape.startswith(("eyeBlink", "eyeWide")) else None for shape in columns]
        places = [told.index(shape) if shape in told else len(told) for shape in ARKIT_SHAPES]
        self.register_buffer("places", torch.tensor(places))

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        known = self.mapper(expression) @ self.to_known
        weights = torch.cat((known, self.fit(expression, known)), dim=1)
        return F.pad(weights, (0, 1))[:, self.places]


class GmrLite(nn.Module):
    """GMR and what turns its answer into the readings that `face.FaceTrack` takes."""

    def __init__(
        self,
        gmr_path: str | Path,
        mapper_path: str | Path,
        head_path: str | Path,
        openxr_head_path: str | Path,
        *,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.network = GmrNetwork(gmr_path, dtype)
        with np.load(head_path) as file, np.load(openxr_head_path) as openxr_file:
            wanted = ("template_vertex_positions", "vertex_identity_basis", "expression_basis")
            head = {name: file[name] for name in (*wanted, "vertex_group_names", "vertex_groups")}
            self.shapes = ArkitShapes(mapper_path, head, openxr_file["expression_basis"])
        eyes = np.array([_LEFT_EYE_VERTICES, np.add(_LEFT_EYE_VERTICES, _TO_RIGHT_EYE)])
        points, by_identity, by_expression = (torch.from_numpy(head[name][..., eyes, :]) for name in wanted)
        self.register_buffer("eye_points", points)
        self.register_buffer("eye_identity", by_identity)
        self.register_buffer("eye_expression", by_expression)
        self.register_buffer("up", torch.tensor([0.0, 1.0, 0.0]))

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, 252, 252, 3)` uint8 RGB crops -> readings `(B, READING_SIZE)` and where the heads face `(B, 3)`.

        Heads face -z when they look into the camera; x goes right and y down in the picture.
        """
        expression, identity, rotations = self.network(crops)
        neck, head, *eyes = rotations.unbind(1)
        x, y, z = (eyes[0] + eyes[1])[..., 2].unbind(-1)
        gaze = torch.stack((torch.atan2(x, z), torch.atan2(y, torch.hypot(x, z))), dim=-1).rad2deg()
        lids = self._measure_lids(expression, identity).flatten(1)
        return torch.cat((self.shapes(expression), lids, gaze), dim=1), (neck @ head)[..., 2]

    def _measure_lids(self, expression: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
        """`(B, 2, 2)`: how high the upper lids of both eyes stand, then the lower ones.

        In the relaxed face of the same person, the upper lids stand at 1 and the lower ones at 0.
        """
        relaxed = self.eye_points + torch.tensordot(identity, self.eye_identity, dims=1)
        upper, lower = self._lid_heights(relaxed + torch.tensordot(expression, self.eye_expression, dims=1))
        open_upper, open_lower = self._lid_heights(relaxed)
        opening = open_upper - open_lower
        return torch.stack(((upper - open_lower) / opening, (lower - open_lower) / opening), dim=1)

    def _lid_heights(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean heights `(B, 2)` of the upper and the lower lids above the line through the corners of the eye."""
        outer = points[:, :, :1]
        along = F.normalize(points[:, :, 1:2] - outer, dim=-1)
        up = F.normalize(self.up - along * along[..., 1:2], dim=-1)
        heights = ((points[:, :, 2:] - outer) * up).sum(-1)
        return heights[..., :5].mean(-1), heights[..., 5:].mean(-1)
