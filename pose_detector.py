from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = Path(__file__).parent / "pose_landmarker_full.task"

# Indicii MediaPipe: (sold, genunchi, glezna)
KNEE = {"left": (23, 25, 27), "right": (24, 26, 28)}
# Indicii MediaPipe: (umar, cot, incheietura)
ELBOW = {"left": (11, 13, 15), "right": (12, 14, 16)}

# Perechile de puncte unite la desenarea scheletului (fara fata si degete)
CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),  # trunchi
    (11, 13), (13, 15), (12, 14), (14, 16),  # brate
    (23, 25), (25, 27), (24, 26), (26, 28),  # picioare
    (27, 29), (29, 31), (28, 30), (30, 32),  # talpi
]


MAX_POSES = 3  # cate persoane cauta detectorul in cadru; se numara doar una dintre ele
MIN_VISIBILITY = 0.5


def _visible(points):
    return points[points[:, 2] >= MIN_VISIBILITY, :2]


def person_size(points):
    """Aria chenarului din jurul punctelor vizibile (0 daca nu se vede niciun punct)."""
    visible = _visible(points)
    if len(visible) == 0:
        return 0.0
    width, height = visible.max(axis=0) - visible.min(axis=0)
    return float(width * height)


def person_center(points):
    """Centrul chenarului punctelor vizibile, sau None."""
    visible = _visible(points)
    if len(visible) == 0:
        return None
    return (visible.min(axis=0) + visible.max(axis=0)) / 2


def pick_person(people, previous_center=None):
    """Alege persoana urmarita dintre cele detectate.

    La inceput (sau daca nu stim unde era) se alege persoana cea mai mare, adica cea mai apropiata
    de camera. Apoi se alege persoana cea mai apropiata de pozitia precedenta, ca sa nu sarim
    de la o persoana la alta cand cele doua se misca sau isi schimba marimea.
    """
    if not people:
        return None
    if previous_center is None:
        return max(people, key=person_size)

    def distance(points):
        center = person_center(points)
        return np.inf if center is None else float(np.linalg.norm(center - previous_center))

    return min(people, key=distance)


class PoseDetector:
    def __init__(self, model_path=MODEL_PATH):
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=MAX_POSES,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._center = None  # unde era persoana urmarita in ultimul cadru in care a fost gasita

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._landmarker.close()

    def detect(self, frame, timestamp_ms):
        """Intoarce o matrice 33x3 (x, y in pixeli, vizibilitate) a persoanei urmarite, sau None.

        Daca in cadru sunt mai multe persoane, se urmareste una singura (vezi pick_person).
        timestamp_ms trebuie sa creasca de la un cadru la altul.
        """
        # OpenCV citeste BGR, MediaPipe asteapta RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        h, w = frame.shape[:2]
        people = [np.array([(p.x * w, p.y * h, p.visibility) for p in pose]) for pose in result.pose_landmarks]
        points = pick_person(people, self._center)
        center = person_center(points)
        if center is not None:
            self._center = center
        return points
