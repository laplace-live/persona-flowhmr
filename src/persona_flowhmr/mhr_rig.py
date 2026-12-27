"""SAM 3D Body's MHR body rig, reduced to the 70 keypoints its decoder reads back between layers.

The vendored pose head poses all 18,439 vertices of the rig on every decoder layer, with hundreds of
CPU-GPU syncs. The keypoints depend on 468 of those vertices, and everything between the network's
raw pose vector and the joint parameters is either a handful of rotations or one fixed linear map.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

NUM_KEYPOINTS = 70
_NUM_JOINTS = 127
_NUM_MODEL_PARAMS = 204  # translation 3, rotation 3, body and hands 130, bone scales 68
_POSE_PARAMS = 136

# Layout of the pose vector: rotation 6, body 260, shape 45, scale 28, left hand 54, right hand 54, face 72.
_BODY = slice(6, 266)
_SHAPE = slice(266, 311)
_SCALE = slice(311, 339)
_HANDS = slice(339, 447)

# Body parameters behind each 6D rotation and each (sin, cos) pair, in the pose vector's order. The hand and
# jaw entries are left out: the hands have their own block and the jaw is not posed.
_BODY_6D = ((0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23),
            (24, 25, 26), (27, 28, 29), (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55))  # fmt: skip
_NUM_BODY_6D = 23
_BODY_ANGLES = (1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61,
                62, 63, 67, 68, 74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110,
                111, 116, 117, 118, 119, 120, 121, 122, 123)  # fmt: skip
_BODY_HAND_PARAMS = range(62, 116)
_BODY_OFFSETS = range(124, 130)
_HAND_DOFS = (3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1)


def matrix_from_6d(six: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt `(..., 6)` -> `(..., 3, 3)`: the first two columns, orthonormalized, and their cross product."""
    a, b = six[..., :3], six[..., 3:]
    x = F.normalize(a, dim=-1)
    z = F.normalize(torch.linalg.cross(x, b, dim=-1), dim=-1)
    return torch.stack((x, torch.linalg.cross(z, x, dim=-1), z), dim=-1)


def euler_xyz_from_matrix(m: torch.Tensor) -> torch.Tensor:
    """Angles `(..., 3)` such that `m = Rz(z) @ Ry(y) @ Rx(x)`, taking `z = 0` in gimbal lock."""
    cos_y = torch.hypot(m[..., 0, 0], m[..., 1, 0])
    locked = cos_y < 1e-6
    x = torch.atan2(
        torch.where(locked, -m[..., 1, 2], m[..., 2, 1]),
        torch.where(locked, m[..., 1, 1], m[..., 2, 2]),
    )
    z = torch.where(locked, 0.0, torch.atan2(m[..., 1, 0], m[..., 0, 0]))
    return torch.stack((x, torch.atan2(-m[..., 2, 0], cos_y), z), dim=-1)


def matrix_from_euler_xyz(angles: torch.Tensor) -> torch.Tensor:
    """`Rz(z) @ Ry(y) @ Rx(x)` for angles `(..., 3)`."""
    cx, cy, cz = angles.cos().unbind(-1)
    sx, sy, sz = angles.sin().unbind(-1)
    entries = (
        cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz,
        cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz,
        -sy, sx * cy, cx * cy,
    )  # fmt: skip
    return torch.stack(entries, dim=-1).unflatten(-1, (3, 3))


def _matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    entries = (
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    )  # fmt: skip
    return torch.stack(entries, dim=-1).unflatten(-1, (3, 3))


def _pose_layout(head: Any) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    """Where the rotations sit in the pose vector, and the affine map from them to the model parameters.

    Returns `(six, pairs, matrix, bias)`. `six` holds the first index of each 6D rotation and `pairs` that of
    each (sin, cos) pair. `matrix` maps `[euler angles, pair angles, body offsets, scales]` to the parameters.
    """
    six: list[int] = []
    pairs: list[int] = []
    six_params: list[int] = []
    pair_params: list[int] = []
    for i, triplet in enumerate(_BODY_6D):
        six.append(_BODY.start + 6 * i)
        six_params += [6 + p for p in triplet]
    first_pair = _BODY.start + 6 * _NUM_BODY_6D
    for i, param in enumerate(_BODY_ANGLES):
        if param not in _BODY_HAND_PARAMS:
            pairs.append(first_pair + 2 * i)
            pair_params.append(6 + param)
    at = _HANDS.start
    for joint_params in (head.hand_joint_idxs_left.tolist(), head.hand_joint_idxs_right.tolist()):
        params = iter(joint_params)
        for dofs in _HAND_DOFS:
            if dofs == 3:
                six.append(at)
                six_params += [next(params) for _ in range(3)]
            else:
                for i in range(dofs):
                    pairs.append(at + 2 * i)
                    pair_params.append(next(params))
            at += 2 * dofs

    targets = six_params + pair_params + [6 + p for p in _BODY_OFFSETS]
    scale_comps = head.scale_comps.double()
    matrix = torch.zeros(len(targets) + len(scale_comps), _NUM_MODEL_PARAMS, dtype=torch.float64)
    matrix[torch.arange(len(targets)), torch.tensor(targets)] = 1.0
    matrix[len(targets) :, _POSE_PARAMS:] = scale_comps
    bias = torch.zeros(_NUM_MODEL_PARAMS, dtype=torch.float64)
    bias[_POSE_PARAMS:] = head.scale_mean.double()
    if head.enable_hand_model:
        matrix[:, head.nonhand_param_idxs] = 0.0
        bias[head.nonhand_param_idxs] = 0.0
    return six, pairs, matrix, bias


class MhrKeypointRig(nn.Module):
    """Poses the MHR keypoints from the raw pose vector: `(B, 519)` -> `(B, 70, 3)` camera-axis meters.

    Works in float64, which costs nothing at this size and keeps matrix products out of the TF32 rounding
    (0.5 mm at 1 m) that the rest of the pipeline runs with.
    """

    def __init__(self, head: Any) -> None:
        super().__init__()
        rig = head.mhr
        body = rig.character_torch
        skeleton, skinning = body.skeleton, body.linear_blend_skinning
        num_vertices = body.blend_shape.base_shape.shape[0]
        if not torch.equal(head.hand_pose_comps, torch.eye(len(head.hand_pose_comps))):
            raise ValueError("The MHR pose head has a hand pose basis, which this rig does not apply")

        keypoints = head.keypoint_mapping[:NUM_KEYPOINTS].double().clone()
        if head.enable_hand_model:  # The hand decoder only sees its own (right) hand.
            keypoints[:21] = 0.0
            keypoints[42:] = 0.0
        vertices = keypoints[:, :num_vertices].any(0).nonzero().flatten()
        # Centimeters to meters, and y-up, z-back rig axes to camera axes.
        self.register_buffer("axes", torch.tensor([0.01, -0.01, -0.01], dtype=torch.float64))
        keypoints = torch.cat((keypoints[:, vertices], keypoints[:, num_vertices:]), dim=1)
        self.register_buffer("keypoints", keypoints.T.contiguous())

        six, pairs, to_params, param_bias = _pose_layout(head)
        to_joints = body.parameter_transform.parameter_transform[:, :_NUM_MODEL_PARAMS].double().T
        self.register_buffer("hand_mean", head.hand_pose_mean.double().repeat(2))
        self.register_buffer("six_index", torch.tensor(six)[:, None] + torch.arange(6))
        self.register_buffer("pair_index", torch.tensor(pairs))
        self.register_buffer("to_joints", to_params @ to_joints)
        self.register_buffer("joint_bias", param_bias @ to_joints)

        self.register_buffer("offsets", skeleton.joint_translation_offsets.double())
        self.register_buffer("prerotations", _matrix_from_quat(skeleton.joint_prerotations.double()))
        # Each level multiplies the listed children by an ancestor that is already complete for its own span.
        self._levels = len(skeleton._pmi_buffer_sizes)
        for i, level in enumerate(skeleton.pmi.long().split(list(skeleton._pmi_buffer_sizes), dim=1)):
            self.register_buffer(f"level{i}", level.clone())

        skinned = skinning.vert_indices_flattened.long()
        entries = torch.isin(skinned, vertices).nonzero().flatten()
        skin_joints, column = skinning.skin_indices_flattened[entries].long().unique(return_inverse=True)
        row = torch.searchsorted(vertices, skinned[entries])
        weights = torch.zeros(len(vertices), len(skin_joints), dtype=torch.float64)
        weights.index_put_((row, column), skinning.skin_weights_flattened[entries].double(), accumulate=True)
        self.register_buffer("skin_joints", skin_joints)
        self.register_buffer("skin_weights", weights)
        bind = skinning.inverse_bind_pose[skin_joints].double()
        bind_matrix = torch.eye(4, dtype=torch.float64).repeat(len(skin_joints), 1, 1)
        bind_matrix[:, :3, :3] = _matrix_from_quat(bind[:, 3:7]) * bind[:, 7, None, None]
        bind_matrix[:, :3, 3] = bind[:, :3]
        self.register_buffer("inverse_bind", bind_matrix)

        rows = (3 * vertices[:, None] + torch.arange(3)).flatten()
        self.register_buffer("rest", body.blend_shape.base_shape.double().flatten()[rows])
        self.register_buffer("shapes", body.blend_shape.shape_vectors.double().flatten(1)[:, rows])
        first = getattr(rig.pose_correctives_model.pose_dirs_predictor, "0")
        second = getattr(rig.pose_correctives_model.pose_dirs_predictor, "2").weight[rows]
        hidden = second.any(0)
        first = torch.sparse_coo_tensor(first.sparse_indices, first.sparse_weight, tuple(first.sparse_shape))
        self.register_buffer("correctives_in", first.to_dense()[hidden].T.contiguous())
        self.register_buffer("correctives_out", second[:, hidden].T.contiguous())
        self.register_buffer(
            "rest_columns", torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float64).repeat(_NUM_JOINTS - 2)
        )
        self.register_buffer("corner", torch.diag(torch.tensor([0, 0, 0, 1], dtype=torch.float64)))

        self._ln2 = math.log(2.0)
        self._is_hand = bool(head.enable_hand_model)
        if self._is_hand:
            self.register_buffer("wrist_rotation", head.local_to_world_wrist.double().clone())
            self.register_buffer("wrist_offset", 100 * (head.right_wrist_coords - head.root_coords).double())
            self.register_buffer("root_offset", 100 * head.root_coords.double())

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        pose = pose.double()
        n = pose.shape[0]
        cont = torch.cat((pose[:, : _HANDS.start], pose[:, _HANDS] + self.hand_mean), dim=1)
        euler = euler_xyz_from_matrix(matrix_from_6d(cont[:, self.six_index]))
        angles = torch.atan2(cont[:, self.pair_index], cont[:, self.pair_index + 1])
        offsets = cont[:, _BODY.stop - len(_BODY_OFFSETS) : _BODY.stop]
        inputs = torch.cat((euler.flatten(1), angles, offsets, cont[:, _SCALE]), dim=1)
        joints = (inputs @ self.to_joints + self.joint_bias).view(n, _NUM_JOINTS, 7)

        # The network's global rotation `Rz(a) @ Ry(b) @ Rx(c)` enters the rig as `Rz(c) @ Ry(b) @ Rx(a)`,
        # which is its transpose with the x and z axes swapped.
        root = matrix_from_6d(pose[:, :6]).mT.flip((1, 2))
        translations = joints[..., :3] + self.offsets
        if self._is_hand:
            # The hand decoder predicts the wrist; move the body so that its right wrist lands there.
            root = root @ self.wrist_rotation
            shift = -(root @ self.wrist_offset + self.root_offset)
            translations = torch.cat(
                (translations[:, :1], translations[:, 1:2] + shift[:, None], translations[:, 2:]), dim=1
            )
        rotations = matrix_from_euler_xyz(joints[..., 3:6])
        columns = rotations[:, 2:, :, :2].mT.flatten(1)
        rotations = torch.cat((rotations[:, :1], root[:, None], rotations[:, 2:]), dim=1)

        scaled = self.prerotations @ rotations * torch.exp(self._ln2 * joints[..., 6, None, None])
        pose4 = F.pad(torch.cat((scaled, translations[..., None]), dim=-1), (0, 0, 0, 1)) + self.corner
        for i in range(self._levels):
            child, ancestor = getattr(self, f"level{i}")
            pose4 = pose4.index_copy(1, child, pose4[:, ancestor] @ pose4[:, child])

        # Muscle correctives shift vertices by millimeters, so float32 is plenty for these two large matrices.
        correctives = F.relu((columns - self.rest_columns).float() @ self.correctives_in) @ self.correctives_out
        rest = (self.rest + pose[:, _SHAPE] @ self.shapes + correctives).view(n, -1, 3)
        skin = (pose4[:, self.skin_joints] @ self.inverse_bind)[:, :, :3].flatten(2)
        skin = (self.skin_weights @ skin).unflatten(-1, (3, 4))
        vertices = (skin[..., :3] * rest[:, :, None]).sum(-1) + skin[..., 3]
        points = torch.cat((vertices, pose4[:, :, :3, 3]), dim=1)
        return ((points.mT @ self.keypoints).mT * self.axes).float()
