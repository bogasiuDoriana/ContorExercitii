import numpy as np
import pytest

from app import MAX_SIZE, Recorder, joint_angle, progress, resize
from counter import RepCounter
from drawing import STATE_COLORS, draw_person, person_box
from counter import EXERCISES
from pose_detector import KNEE

FRAME = np.zeros((10, 10, 3), np.uint8)


def make_points():
    """33 de puncte, cu genunchiul stang indoit la 90 de grade si cel drept intins."""
    points = np.ones((33, 3))
    points[[23, 25, 27], :2] = [(100, 0), (0, 0), (0, 100)]
    points[[24, 26, 28], :2] = [(0, 0), (0, 100), (0, 200)]
    return points


def test_knee_angle_uses_the_right_landmarks():
    assert joint_angle(make_points(), KNEE["left"]) == pytest.approx(90)
    assert joint_angle(make_points(), KNEE["right"]) == pytest.approx(180)


def test_hidden_landmark_gives_no_angle():
    points = make_points()
    points[27, 2] = 0.2  # glezna stanga acoperita
    assert joint_angle(points, KNEE["left"]) is None
    assert joint_angle(points, KNEE["right"]) is not None


def test_recorder_picks_the_more_visible_leg():
    points = make_points()
    points[[23, 25, 27], 2] = 0.6
    recorder = Recorder()
    recorder.add(0.0, FRAME, points)
    assert recorder.side == "right"


def test_recorder_handles_frames_without_person(tmp_path):
    recorder = Recorder()
    recorder.add(0.0, FRAME, None)
    assert recorder.angles["left"] == [None]
    assert recorder.save(tmp_path) is False


def test_recorder_saves_all_figures(tmp_path):
    recorder = Recorder()
    recorder.add(0.0, FRAME, make_points())
    recorder.add_counter(90.0, 0)
    recorder.add(0.1, FRAME, None)
    recorder.add_counter(None, 0)
    assert recorder.save(tmp_path) is True
    assert {p.name for p in tmp_path.iterdir()} == {
        "1_sursa.png", "2_puncte.png", "3a_jos.png", "3b_sus.png", "4_grafic_unghi.png", "unghiuri.csv",
    }
    lines = (tmp_path / "unghiuri.csv").read_text().splitlines()
    assert lines[0] == "secunde,unghi_grade,unghi_netezit,repetari"


def test_recorder_measures_the_elbow_for_push_ups():
    points = make_points()
    points[[11, 13, 15], :2] = [(0, 0), (0, 100), (100, 100)]
    recorder = Recorder(EXERCISES["pushup"])
    recorder.add(0.0, FRAME, points)
    assert recorder.angles["left"] == [pytest.approx(90)]


def test_progress_goes_from_the_upper_to_the_lower_threshold():
    counter = RepCounter(EXERCISES["squat"])  # praguri 100 / 160
    assert progress(counter, 170) == 0.0
    assert progress(counter, 130) == pytest.approx(0.5)
    assert progress(counter, 60) == 1.0
    assert progress(counter, None) is None


def test_curl_counter_gets_both_arms_and_shows_them():
    from app import panel_lines, update_counter
    from counter import make_counter

    points = make_points()
    points[[11, 13, 15], :2] = [(0, 0), (0, 100), (100, 100)]  # cot stang la 90 de grade
    points[[12, 14, 16], :2] = [(0, 0), (0, 100), (0, 200)]  # cot drept intins
    exercise = EXERCISES["curl"]
    recorder, counter = Recorder(exercise), make_counter(exercise)
    recorder.add(0.0, FRAME, points)
    smoothed, deepest = update_counter(counter, recorder, 0.0)
    assert deepest == pytest.approx(90)
    assert smoothed in (pytest.approx(90), pytest.approx(180))
    assert "Stanga: 0  Dreapta: 0" in panel_lines(counter, 30)


def test_single_side_counter_in_the_panel():
    from app import panel_lines, update_counter
    from counter import make_counter

    recorder, counter = Recorder(), make_counter(EXERCISES["squat"])
    recorder.add(0.0, FRAME, make_points())
    smoothed, deepest = update_counter(counter, recorder, 0.0)
    assert smoothed == deepest
    assert not any(line.startswith("Stanga") for line in panel_lines(counter, 30))


def test_person_box_and_feedback_drawing():
    frame = np.zeros((300, 300, 3), np.uint8)
    points = make_points()
    points[0] = (1000, 1000, 0.1)  # punct ascuns, ignorat
    box = person_box(frame, points, margin=0)
    assert box == (0, 0, 100, 200)
    draw_person(frame, box, STATE_COLORS["jos"], progress=0.5, new_rep=True)
    assert frame.any()
    points[:, 2] = 0
    assert person_box(frame, points) is None
