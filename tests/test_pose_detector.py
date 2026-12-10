import numpy as np

from pose_detector import PoseDetector, person_center, person_size, pick_person


def test_no_person_gives_none():
    with PoseDetector() as detector:
        assert detector.detect(np.zeros((480, 640, 3), np.uint8), 0) is None


def person(x0, y0, x1, y1):
    """33 de puncte vizibile, raspandite in chenarul (x0, y0, x1, y1)."""
    points = np.ones((33, 3))
    points[:, 0] = np.linspace(x0, x1, 33)
    points[:, 1] = np.linspace(y0, y1, 33)
    return points


def test_size_and_center_use_only_visible_points():
    points = person(0, 0, 100, 200)
    points[0] = (5000, 5000, 0.1)  # punct ascuns, ignorat
    assert person_size(points) == np.float64((100 - points[1, 0]) * (200 - points[1, 1]))
    hidden = person(0, 0, 10, 10)
    hidden[:, 2] = 0
    assert person_size(hidden) == 0
    assert person_center(hidden) is None


def test_starts_with_the_largest_person():
    small, large = person(0, 0, 50, 100), person(200, 0, 400, 400)
    assert pick_person([small, large]) is large
    assert pick_person([]) is None


def test_keeps_following_the_same_person():
    # persoana urmarita (in dreapta) devine mai mica decat cealalta; ramanem tot pe ea
    tracked, other = person(300, 100, 340, 180), person(0, 0, 200, 400)
    assert pick_person([other, tracked], previous_center=np.array([310.0, 150.0])) is tracked
