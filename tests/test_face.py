"""From readings of a face to the expressions of an avatar."""

from __future__ import annotations

import numpy as np
import pytest

from persona_flowhmr.face import ARKIT_SHAPES, READING_SIZE, FaceTrack, gaze, mirror_face, vrm_expressions

BOTH_EYES = ("eyeBlinkLeft", "eyeBlinkRight")


def _reading(*, lids=(1.0, 1.0), lower_lids=0.0, looks=(0.0, -8.0), **shapes: float) -> np.ndarray:
    """What GMR reads in a face with these shapes, upper lids (left, right), lower lids and gaze (left, up)."""
    reading = np.zeros(READING_SIZE, dtype=np.float32)
    for name, weight in shapes.items():
        reading[ARKIT_SHAPES.index(name)] = weight
    reading[52:54], reading[54:56], reading[56:58] = lids, lower_lids, looks
    return reading


def _face(**shapes: float) -> np.ndarray:
    return _reading(**shapes)[: len(ARKIT_SHAPES)]


def _show(readings: list[np.ndarray | None], shots: list[int] | None = None) -> dict[str, np.ndarray]:
    """Every shape over time, for readings that arrive five frames ahead of the frame to show."""
    track, ahead = FaceTrack(), 5
    shown = []
    for i in range(len(readings) + ahead):
        if i < len(readings):
            track.add(i, shots[i] if shots else 0, readings[i])
        if i >= ahead:
            shown.append(track.show(i - ahead))
        assert len(track._readings) <= ahead + 2  # A stream can go on for hours.
    weights = np.array(shown)
    assert weights.shape == (len(readings), 52) and weights.min() >= 0 and weights.max() <= 1
    return dict(zip(ARKIT_SHAPES, weights.T))


def test_resting_face_shows_nothing_and_a_smile_shows_only_itself() -> None:
    # This performer's lips look pressed and their eyes narrow while they do nothing.
    habits = {"mouthPressLeft": 0.35, "mouthPressRight": 0.3, "browInnerUp": 0.2, "lids": (0.8, 0.85)}
    relaxed = _reading(**habits)
    smiling = _reading(**habits, mouthSmileLeft=0.7, mouthSmileRight=0.6)
    shown = _show([relaxed] * 60 + [smiling] * 30)

    smile = {name: shown.pop(name) for name in ("mouthSmileLeft", "mouthSmileRight")}
    assert max(weights.max() for weights in shown.values()) < 0.03
    for name, expected in (("mouthSmileLeft", 0.7), ("mouthSmileRight", 0.6)):
        assert smile[name][:57].max() < 0.03
        np.testing.assert_allclose(smile[name][63:], expected, atol=0.05)


def test_someone_who_never_stops_smiling_still_smiles() -> None:
    shown = _show([_reading(mouthSmileLeft=0.8, mouthSmileRight=0.8)] * 120)
    assert min(shown["mouthSmileLeft"].min(), shown["mouthSmileRight"].min()) > 0.6


def test_shape_that_rests_at_full_weight_shows_nothing() -> None:
    shown = _show([_reading(jawOpen=1.0, mouthPucker=1.0)] * 60)
    assert shown["jawOpen"].max() == shown["mouthPucker"].max() == 0


def test_blinks_shut_the_eyes_and_leave_the_gaze_alone() -> None:
    relaxed = _reading()
    # Eyes read as if they rolled down behind the lids.
    blink = [_reading(lids=(lid, lid), looks=(0.0, looks_up)) for lid, looks_up in ((0.5, -25), (0.1, -40), (0.5, -25))]
    wink = [_reading(lids=(lid, 1.0)) for lid in (0.5, 0.1, 0.1, 0.5)]
    shown = _show([relaxed] * 60 + blink + [relaxed] * 30 + wink + [relaxed] * 30)

    for name in BOTH_EYES:
        assert shown[name][61] == 1
        assert shown[name][:58].max() == shown[name][70:90].max() == 0
    assert max(shown[f"eyeLookDown{side}"][55:70].max() for side in ("Left", "Right")) < 0.2
    assert shown["eyeBlinkLeft"][94] == 1 and shown["eyeBlinkRight"][90:].max() == 0


def test_narrowed_eyes_stay_open_and_cheeks_do_not_shut_them() -> None:
    relaxed, narrow = _reading(), _reading(lids=(0.65, 0.65))
    smiling, laughing = _reading(lower_lids=0.35), _reading(lids=(0.4, 0.4), lower_lids=0.35)
    shown = _show([relaxed] * 60 + [narrow] * 20 + [relaxed] * 20 + [smiling] * 20 + [laughing] * 20)
    for name in BOTH_EYES:
        assert 0.1 < shown[name][70] < 0.35
        assert shown[name][110] == 0
        assert shown[name][130] == 1  # The lids meet higher up than in a blink.


def test_only_shut_lips_puff_the_cheeks() -> None:
    puffed, kissing = _reading(cheekPuff=0.4), _reading(cheekPuff=0.4, mouthFunnel=0.5)
    shown = _show([_reading()] * 60 + [puffed] * 10 + [_reading()] * 10 + [kissing] * 10)["cheekPuff"]
    assert shown[65] > 0.7 and shown[80:].max() == 0


def test_wide_eyes_and_looks_go_to_the_right_side() -> None:
    relaxed = _reading()
    left_and_up = _reading(lids=(1.4, 1.4), looks=(12.0, 4.0))  # 12 degrees each from where the eyes rest
    shown = _show([relaxed] * 60 + [left_and_up] * 20)
    for name in ("eyeLookOutLeft", "eyeLookInRight", "eyeLookUpLeft", "eyeLookUpRight"):
        assert shown[name][70] == pytest.approx(0.5, abs=0.02)
    for name in ("eyeLookInLeft", "eyeLookOutRight", "eyeLookDownLeft", "eyeLookDownRight"):
        assert shown[name].max() < 0.02
    assert shown["eyeWideLeft"][70] > 0.5 and shown["eyeWideLeft"][:55].max() == 0


def test_noise_is_smoothed_without_flattening_what_moves() -> None:
    noise = np.random.default_rng(0).normal(0, 0.04, 200)
    jaw = np.clip(0.3 + noise, 0, 1)
    jaw[:60] = 0
    jaw[120] = 0.9  # one frame of a syllable
    shown = _show([_reading(jawOpen=weight) for weight in jaw])["jawOpen"]
    assert shown[62:118].std() < 0.6 * jaw[62:118].std()
    assert shown[120] > 0.85 and shown[[118, 122]].max() < 0.45


def test_tongue_that_flickers_in_an_open_mouth_stays_in() -> None:
    mouth, tongue = _reading(jawOpen=0.6), _reading(jawOpen=0.6, tongueOut=1.0)
    shown = _show([_reading()] * 40 + [mouth] * 10 + [tongue] * 2 + [mouth] * 10 + [tongue] * 20)["tongueOut"]
    assert shown[:60].max() == 0 and shown[70:80].min() == 1


@pytest.mark.parametrize("shots", [[0] * 100, [0] * 60 + [1] * 40], ids=["within a shot", "from a cut on"])
def test_unreadable_face_holds_its_expression_then_relaxes_and_eases_back(shots: list[int]) -> None:
    relaxed, talking = _reading(), _reading(jawOpen=0.6)
    shown = _show([relaxed] * 40 + [talking] * 20 + [None] * 20 + [talking] * 20, shots)["jawOpen"]
    np.testing.assert_allclose(shown[60:64], shown[59])
    assert (np.diff(shown[63:72]) < 0).all() and shown[72:80].max() == 0
    assert (np.diff(shown[79:88]) > 0).all() and shown[88:].min() == pytest.approx(shown[59], abs=0.01)


@pytest.mark.parametrize("gap", [0, 20], ids=["in a new shot", "when the face comes back"])
def test_gaze_starts_over(gap: int) -> None:
    # Eyes that stay in view are followed slowly while the lids are this low.
    before, after = [_reading(lids=(0.5, 0.5), looks=(left, -8.0)) for left in (12.0, -12.0)]
    readings, back = [_reading()] * 60 + [before] * 40 + [None] * gap + [after] * 20, 100 + gap
    shown = _show(readings, shots=[0] * back + [0 if gap else 1] * 20)
    assert shown["eyeLookOutLeft"][99] > 0.4 and shown["eyeLookOutLeft"][back:].max() == 0
    np.testing.assert_allclose(shown["eyeLookInLeft"][back + 8 :], 0.5, atol=0.02)


def test_nothing_shows_before_a_face_was_read() -> None:
    assert max(weights.max() for weights in _show([None] * 20).values()) == 0


def test_expressions_do_not_leak_across_a_cut() -> None:
    relaxed, talking = _reading(), _reading(jawOpen=0.6)
    readings = [relaxed] * 40 + [talking] * 20 + [relaxed] * 20 + [None] * 20 + [talking] * 5
    shown = _show(readings, shots=[0] * 60 + [1] * 40 + [2] * 5)["jawOpen"]
    assert shown[59] > 0.55 and shown[60] < 0.02
    assert shown[100] > 0.55  # The new shot starts with the whole expression.

    # Two faces that hardly differ aren't taken for one with some noise either.
    before, after = _reading(jawOpen=0.30), _reading(jawOpen=0.24)
    shown = _show([relaxed] * 40 + [before] * 10 + [after] * 10, shots=[0] * 50 + [1] * 10)["jawOpen"]
    np.testing.assert_allclose(shown[[49, 50]], [0.30, 0.24], atol=1e-3)


def test_mirror_swaps_the_sides_and_turns_the_gaze() -> None:
    face = _face(eyeBlinkLeft=1.0, mouthRight=0.4, jawOpen=0.5, eyeLookOutLeft=0.6, eyeLookInRight=0.6)
    mirrored = mirror_face(face)
    expected = _face(eyeBlinkRight=1.0, mouthLeft=0.4, jawOpen=0.5, eyeLookOutRight=0.6, eyeLookInLeft=0.6)
    np.testing.assert_array_equal(mirrored, expected)
    np.testing.assert_allclose((gaze(face), gaze(mirrored)), [(0.6, 0), (-0.6, 0)])
    np.testing.assert_array_equal(mirror_face(mirrored), face)


@pytest.mark.parametrize(
    ("shapes", "vowel"),
    [
        ({"jawOpen": 0.7}, "aa"),
        ({"jawOpen": 0.4, "mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}, "ih"),
        ({"jawOpen": 0.2, "mouthPucker": 0.8}, "ou"),
        ({"jawOpen": 0.3, "mouthFunnel": 0.5}, "oh"),
    ],
)
def test_vowels_follow_the_shape_of_the_mouth(shapes: dict[str, float], vowel: str) -> None:
    expressions = vrm_expressions(_face(**shapes, eyeBlinkRight=0.9))
    assert (expressions.pop("blinkLeft"), expressions.pop("blinkRight")) == (0, pytest.approx(0.9))
    assert max(expressions, key=expressions.get) == vowel and expressions[vowel] > 0.5


def test_vrm_expressions_share_one_mouth_and_take_many_faces_at_once() -> None:
    faces = np.random.default_rng(0).random((500, 52)) ** 2
    expressions = vrm_expressions(faces)
    assert list(expressions) == ["blinkLeft", "blinkRight", "aa", "ih", "ou", "oh"]
    for weights in expressions.values():
        assert weights.shape == (500,) and weights.min() >= 0 and weights.max() <= 1
    for first, second in (("aa", "ih"), ("aa", "ou"), ("aa", "oh"), ("ih", "ou"), ("ih", "oh"), ("ou", "oh")):
        assert (expressions[first] + expressions[second]).max() <= 1 + 1e-6
    np.testing.assert_allclose(vrm_expressions(faces[7])["aa"], expressions["aa"][7])
    assert not any(weight for weight in vrm_expressions(_face()).values())
