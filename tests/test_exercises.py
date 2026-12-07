import numpy as np
import pytest

from app import Recorder, Session, joint_angle
from counter import DOWN, UP
from exercises import DEFAULT, EXERCISES, by_hotkey
from pose_detector import ELBOW, KNEE

FRAME = np.zeros((10, 10, 3), np.uint8)


def arm_points(elbow_angle):
    """33 de puncte vizibile, cu cotul stang indoit la `elbow_angle` grade."""
    points = np.ones((33, 3))
    rad = np.radians(elbow_angle)
    points[[11, 13, 15], :2] = [(100, 0), (0, 0), (100 * np.cos(rad), 100 * np.sin(rad))]
    points[[12, 14, 16], 2] = 0.1  # bratul drept e acoperit
    return points


def test_three_exercises_with_valid_thresholds():
    assert set(EXERCISES) == {"genuflexiuni", "flotari", "flexii"}
    assert DEFAULT in EXERCISES
    for exercise in EXERCISES.values():
        assert 0 < exercise.down < exercise.up < 180
        assert set(exercise.labels) == {UP, DOWN}


def test_exercises_use_the_right_joint():
    assert EXERCISES["genuflexiuni"].joint is KNEE
    assert EXERCISES["flotari"].joint is ELBOW
    assert EXERCISES["flexii"].joint is ELBOW


def test_hotkeys_select_the_exercises():
    assert by_hotkey(ord("1")).key == "genuflexiuni"
    assert by_hotkey(ord("2")).key == "flotari"
    assert by_hotkey(ord("3")).key == "flexii"
    assert by_hotkey(ord("x")) is None
    assert len({e.hotkey for e in EXERCISES.values()}) == len(EXERCISES)


def test_elbow_angle_uses_the_right_landmarks():
    assert joint_angle(arm_points(90), ELBOW["left"]) == pytest.approx(90)
    assert joint_angle(arm_points(90), ELBOW["right"]) is None  # nu se vede


def test_recorder_for_the_elbow_picks_the_visible_arm():
    recorder = Recorder(ELBOW, "cotului")
    recorder.add(0.0, FRAME, arm_points(45))
    assert recorder.side == "left"
    assert recorder.angles["left"] == [pytest.approx(45)]


def test_recorder_saves_elbow_figures(tmp_path):
    recorder = Recorder(ELBOW, "cotului")
    recorder.add(0.0, FRAME, arm_points(45))
    recorder.add(0.1, FRAME, arm_points(170))
    assert recorder.save(tmp_path) is True
    assert (tmp_path / "4_grafic_unghi.png").exists()


@pytest.mark.parametrize("key, low, high", [("flotari", 80, 170), ("flexii", 35, 170)])
def test_session_counts_elbow_reps(key, low, high):
    session = Session(EXERCISES[key], smooth=1)
    for value in [high, low, high] * 4:
        session.add(0.0, FRAME, arm_points(value))
    assert session.counter.count == 4


def test_curl_labels_describe_the_arm():
    session = Session(EXERCISES["flexii"], smooth=1)
    assert session.state_label == "-"
    session.add(0.0, FRAME, arm_points(170))
    assert session.state_label == "brat intins"
    session.add(0.0, FRAME, arm_points(35))
    assert session.state_label == "brat flexat"


def test_shallow_curl_is_not_counted():
    session = Session(EXERCISES["flexii"], smooth=1)
    for value in [170, 90, 170]:  # cotul nu se indoaie sub 60 de grade
        session.add(0.0, FRAME, arm_points(value))
    assert session.counter.count == 0


def test_session_threshold_override():
    session = Session(EXERCISES["flotari"], down=70, up=160)
    assert (session.counter.down, session.counter.up) == (70, 160)
    assert (Session(EXERCISES["flotari"]).counter.down, Session(EXERCISES["flotari"]).counter.up) == (100, 150)
