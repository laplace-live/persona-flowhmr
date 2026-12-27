"""Facial expressions: what GMR reads in the frames of a stream, as the weights of ARKit's 52 blend shapes.

A resting face doesn't read as zero. Lips that are merely shut look pressed, for example, and everyone's face rests
differently. `FaceTrack` therefore learns how this performer's face rests and shows what differs from that.
"""

from __future__ import annotations

import numpy as np

# Left and right are the person's own. In the order of Persona's plugin SDK.
ARKIT_SHAPES: tuple[str, ...] = tuple(
    """
    browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight
    eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft
    eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward
    jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel
    mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight
    mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft
    mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight tongueOut
    """.split()
)
_AT = {name: i for i, name in enumerate(ARKIT_SHAPES)}


def _both(name: str) -> list[int]:
    return [_AT[name + "Left"], _AT[name + "Right"]]


# A reading: ARKit's shapes without those of the eyes, then the heights of the lids (left and right eye), which are 1 for
# the upper and 0 for the lower ones of a relaxed eye, then the gaze in degrees to the person's left and up.
_SHAPES = slice(0, len(ARKIT_SHAPES))
_UPPER_LIDS, _LOWER_LIDS, _GAZE = slice(52, 54), slice(54, 56), slice(56, 58)
READING_SIZE = 58

_BLINK, _WIDE = _both("eyeBlink"), _both("eyeWide")
_LOOK_UP, _LOOK_DOWN = _both("eyeLookUp"), _both("eyeLookDown")
_LOOK_LEFT = [_AT["eyeLookOutLeft"], _AT["eyeLookInRight"]]
_LOOK_RIGHT = [_AT["eyeLookInLeft"], _AT["eyeLookOutRight"]]
_SMILE, _UPPER_LIP, _TONGUE = _both("mouthSmile"), _both("mouthUpperUp"), _AT["tongueOut"]
_BROWS_UP = [_AT["browInnerUp"], *_both("browOuterUp")]
_LIPS_APART = _both("mouthLowerDown") + _UPPER_LIP
_NOT_EYES = [i for name, i in _AT.items() if not name.startswith("eye")]

_MIRRORED = [
    _AT[name[:-4] + "Right"] if name.endswith("Left") else _AT[name[:-5] + "Left"] if name.endswith("Right") else i
    for name, i in _AT.items()
]

# How far a value in a neighboring frame may be off and still count as the same one with some noise. Lids move further
# than anything else, and are the first to tremble when the face is small.
_NOISE = np.zeros(READING_SIZE, dtype=np.float32)
_NOISE[_SHAPES], _NOISE[_UPPER_LIDS], _NOISE[_LOWER_LIDS], _NOISE[_GAZE] = 0.06, 0.1, 0.1, 3.0
_NEIGHBORS = {-2: 0.6, -1: 0.9, 0: 1.0, 1: 0.9, 2: 0.6}

# A face that can't be read keeps its expression for this many frames, then relaxes over the others. So does one that is
# lost at a cut: the performance goes on through it, and a jump would show on avatars whose own camera doesn't cut.
_HOLD_FRAMES, _FADE_FRAMES = 4, 8

_LOOK_DEGREES = 24.0  # An eye that turns this far reads 1.

# How open an eye is, 1 being relaxed, and how far that shuts the avatar's. Between the two ends, eyes are narrowed by a
# smile or the light, which on an avatar's large eyes would soon look sleepy.
_OPENING, _SHUT = (0.2, 0.5, 0.9), (1.0, 0.4, 0.0)


def mirror_face(face: np.ndarray) -> np.ndarray:
    """The same expression in a mirror."""
    return face[_MIRRORED]


# What avatars without these 52 shapes make of a face. All of these take `(..., 52)` weights.


def gaze(face: np.ndarray) -> np.ndarray:
    """Where the eyes look: `(..., 2)` shares, -1..1, of the way to the person's left and up."""
    left, right, up, down = (face[..., i].mean(axis=-1) for i in (_LOOK_LEFT, _LOOK_RIGHT, _LOOK_UP, _LOOK_DOWN))
    return np.stack((left - right, up - down), axis=-1)


def mouth_opening(face: np.ndarray) -> np.ndarray:
    """How far the lips are apart, 0..1. In speech, they part more than the jaw opens."""
    jaw = face[..., _AT["jawOpen"]] - face[..., _AT["mouthClose"]]
    return np.clip(jaw + face[..., _LIPS_APART].mean(axis=-1), 0, 1)


def mouth_curve(face: np.ndarray) -> np.ndarray:
    """From -1 for a mouth turned down to 1 for a smile, as LAPLACE Persona reads it off a webcam."""
    frown = 5 * _past(face[..., _both("mouthFrown")].mean(axis=-1), 0.2)
    pout = _past(face[..., _AT["mouthPucker"]], 0.2)
    chin = np.minimum(1.7 * _past(face[..., _AT["mouthShrugLower"]], 0.2), 1)
    return np.clip(1.8 * face[..., _SMILE].mean(axis=-1) - frown - pout - chin, -1, 1)


def vrm_expressions(face: np.ndarray) -> dict[str, np.ndarray]:
    """The blinks and vowels that any VRM avatar has, by the rules of LAPLACE Persona."""
    jaw = _past(mouth_opening(face), 0.15)
    funnel, ou = (_past(face[..., _AT[name]], 0.15) for name in ("mouthFunnel", "mouthPucker"))
    aa = np.clip(1.2 * jaw - funnel, 0, 1)
    ih = np.minimum(2 * jaw * np.maximum(mouth_curve(face), 0), 1)
    # A mouth has room for one vowel, or for a blend of them.
    return {
        "blinkLeft": face[..., _BLINK[0]],
        "blinkRight": face[..., _BLINK[1]],
        "aa": np.minimum(aa, 1 - ou),
        "ih": np.minimum(ih, 1 - np.maximum(aa, ou)),
        "ou": ou,
        "oh": np.minimum(3 * funnel, 1 - np.maximum.reduce((aa, ih, ou))),
    }


def _past(value: np.ndarray, floor: float) -> np.ndarray:
    """What is left of a weight that a face at rest reaches as well, 0..1."""
    return np.maximum(value - floor, 0) / (1 - floor)


class _RestingFace:
    """The performer's relaxed face as a reading, learned while they perform."""

    _FIRST_LESSONS, _FIRST_INTERVAL = 8, 2  # past a blink, within half a second
    _INTERVAL, _MAX_LESSONS = 30, 64
    _MAX_SMILE = 0.28  # More of a smile than this isn't how anyone rests.
    _OPEN_LIDS = 0.45  # The lids of an open eye are at least this far apart.
    _UPPER_LID_RANGE = (0.6, 1.15)  # Anyone's relaxed upper lids are in it, narrow and wide eyes included.
    _USUAL_GAZE = np.array([(0.0, -8.0)] * 4)  # Counts until there are more lessons, as eyes wander.

    def __init__(self) -> None:
        self._lessons: list[np.ndarray] = []
        self._interval = self._FIRST_INTERVAL
        self._until_next = 0
        self.reading: np.ndarray | None = None

    def learn_from(self, reading: np.ndarray) -> None:
        """Look at one more frame. Every second or so, one becomes a lesson."""
        self._until_next -= 1
        if self._until_next > 0:
            return
        self._lessons.append(reading)
        if self._interval == self._FIRST_INTERVAL and len(self._lessons) == self._FIRST_LESSONS:
            # They all are of one look at the face, so they count as one from here on.
            self._lessons = [np.median(self._lessons, axis=0)]
            self._interval = self._INTERVAL
        elif len(self._lessons) == self._MAX_LESSONS:
            del self._lessons[1::2]
            self._interval *= 2
        self._until_next = self._interval
        self.reading = self._relaxed()

    def _relaxed(self) -> np.ndarray:
        faces = np.stack(self._lessons)
        calmest = np.argsort(faces[:, _NOT_EYES].sum(axis=1), kind="stable")[: max(1, 3 * len(faces) // 8)]
        rest = np.median(faces, axis=0)
        rest[_NOT_EYES] = np.median(faces[calmest][:, _NOT_EYES], axis=0)
        rest[_SMILE] = np.minimum(rest[_SMILE], self._MAX_SMILE)

        # Eyes that blink or look down at something don't tell where they rest or how far they open.
        opened = (faces[:, _UPPER_LIDS] - faces[:, _LOWER_LIDS]).mean(axis=1) > self._OPEN_LIDS
        rest[_GAZE] = np.median(np.concatenate((faces[opened][:, _GAZE], self._USUAL_GAZE)), axis=0)
        if not opened.any():
            rest[_UPPER_LIDS], rest[_LOWER_LIDS] = 0.9, 0.05
            return rest
        # Raised brows come with wide eyes.
        brows = faces[:, _BROWS_UP].max(axis=1)
        calm = opened & (brows <= np.median(brows[calmest]) + 0.25)
        lids = faces[calm if calm.any() else opened]
        rest[_UPPER_LIDS] = np.clip(np.percentile(lids[:, _UPPER_LIDS], 75, axis=0), *self._UPPER_LID_RANGE)
        rest[_LOWER_LIDS] = np.percentile(lids[:, _LOWER_LIDS], 25, axis=0)
        return rest


class FaceTrack:
    """The expressions of one stream, from readings that come in frame by frame ahead of the frames to show."""

    def __init__(self) -> None:
        self._readings: dict[int, tuple[int, np.ndarray | None]] = {}
        self._resting = _RestingFace()
        self._rest: np.ndarray | None = None
        self._gaze = np.zeros(2, dtype=np.float32)
        self._expression = np.zeros(len(ARKIT_SHAPES), dtype=np.float32)
        self._shot: int | None = None
        self._unread = 0
        self._presence = 0.0

    def add(self, frame_index: int, shot_id: int, reading: np.ndarray | None) -> None:
        """Take the reading of a frame, or None if its face can't be read."""
        self._readings[frame_index] = (shot_id, reading)
        if reading is not None:
            self._resting.learn_from(reading)

    def show(self, frame_index: int) -> np.ndarray:
        """The `(52,)` weights of `ARKIT_SHAPES` in a frame, 0..1. Call it for every frame, in order."""
        shot, reading = self._readings.get(frame_index, (self._shot, None))
        new_shot, self._shot = shot != self._shot, shot
        if reading is None:
            self._unread += 1
            if self._unread > _HOLD_FRAMES:
                self._presence = max(0.0, self._presence - 1 / _FADE_FRAMES)
        else:
            self._unread = 0
            anew = new_shot or self._presence == 0
            self._presence = 1.0 if new_shot else min(1.0, self._presence + 1 / _FADE_FRAMES)
            self._ease_rest()
            self._expression = self._express(self._smooth(frame_index, shot, reading), anew=anew)
        for old in [i for i in self._readings if i < frame_index - 1]:
            del self._readings[old]
        return self._expression * self._presence

    def _smooth(self, frame_index: int, shot: int, reading: np.ndarray) -> np.ndarray:
        """Average the noise out over the neighboring frames, without what moved in the meantime."""
        found = [(*self._readings.get(frame_index + offset, (shot, None)), share) for offset, share in _NEIGHBORS.items()]
        near = [(other, share) for other_shot, other, share in found if other is not None and other_shot == shot]
        others, shares = np.stack([other for other, _ in near]), np.array([[share] for _, share in near], np.float32)
        weights = shares * np.exp(-0.5 * ((others - reading) / _NOISE) ** 2)
        smooth = (weights * others).sum(axis=0) / weights.sum(axis=0)
        smooth[_TONGUE] = others[:, _TONGUE].min()  # In an open mouth, it seems to be out for a frame or two.
        return smooth

    def _ease_rest(self) -> None:
        """Follow what is learned about the resting face over a second, so that it doesn't show."""
        learned = self._resting.reading
        assert learned is not None
        self._rest = learned if self._rest is None else self._rest + (learned - self._rest) / 30

    def _express(self, reading: np.ndarray, *, anew: bool) -> np.ndarray:
        """The blend shapes that turn the performer's resting face into this one."""
        rest = self._rest
        assert rest is not None
        # A face can rest with a shape at full weight, which leaves nothing to divide by.
        shapes = np.clip((reading[_SHAPES] - rest[_SHAPES]) / np.maximum(1 - rest[_SHAPES], 0.05), 0, 1)

        shapes[_TONGUE] = (reading[_TONGUE] - 0.7) / 0.25  # Under that, it is a tongue that shows between the lips.
        # A chin that pushes the upper lip up is part of a shrug, while GMR takes it for a lip drawn up off the teeth.
        chin = shapes[_AT["mouthShrugLower"]]
        pushed = np.minimum(chin, shapes[_UPPER_LIP])
        shapes[_UPPER_LIP] -= pushed
        shapes[_AT["mouthShrugUpper"]] += pushed.sum() / 2
        # GNM's shapes at full weight are more than a face can do, or than ARKit takes for all the way.
        shapes[_AT["mouthShrugLower"]] = chin / 0.45
        shapes[_AT["mouthPucker"]] /= 0.55
        # Lips flared for a kiss look like puffed cheeks too, but only shut ones hold the air in.
        shapes[_AT["cheekPuff"]] = (shapes[_AT["cheekPuff"]] - shapes[_AT["mouthFunnel"]]) / 0.5
        aside = shapes[_AT["mouthLeft"]] - shapes[_AT["mouthRight"]]
        shapes[_AT["mouthLeft"]], shapes[_AT["mouthRight"]] = (aside - 0.05) / 0.35, (-aside - 0.05) / 0.35

        # How far the upper lid has come down to where the lower one is, as smiles push that up without shutting the eye.
        upper, lower = reading[_UPPER_LIDS], reading[_LOWER_LIDS]
        rest_upper, rest_lower = rest[_UPPER_LIDS], rest[_LOWER_LIDS]
        opening = (upper - lower) / np.maximum(rest_upper - lower, 0.3)
        shapes[_BLINK] = np.interp(opening, _OPENING, _SHUT)
        shapes[_WIDE] = ((upper - lower) / (rest_upper - rest_lower) - 1.1) / 0.5

        # Eyes read as if they rolled down in a blink, so follow them slowly while the lids are low.
        follow = 1.0 if anew else np.clip((opening.mean() - 0.6) / 0.3, 0.06, 1)
        self._gaze += (reading[_GAZE] - self._gaze) * follow
        left, up = (self._gaze - rest[_GAZE]) / _LOOK_DEGREES
        shapes[_LOOK_LEFT], shapes[_LOOK_RIGHT] = left, -left
        shapes[_LOOK_UP], shapes[_LOOK_DOWN] = up, -up
        return np.clip(shapes, 0, 1).astype(np.float32)
