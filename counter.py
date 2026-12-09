"""Numararea repetarilor: medie mobila + masina de stari cu histerezis (O3).

Pragurile implicite se pot inlocui cu cele calculate pentru o persoana de partea OpenCV
(opencv/L11_mbsas_praguri.cpp, clustering MBSAS pe unghiurile salvate in unghiuri.csv).
"""
from collections import deque
from dataclasses import dataclass

from pose_detector import ELBOW, KNEE


@dataclass(frozen=True)
class Exercise:
    name: str
    joint: dict  # {"left": (a, b, c), "right": (a, b, c)}, unghiul se masoara in b
    joint_name: str
    down: float  # sub acest unghi miscarea a ajuns "jos"
    up: float  # peste acest unghi miscarea a revenit "sus"


EXERCISES = {
    "squat": Exercise("Genuflexiuni", KNEE, "genunchiului", down=100, up=160),
    "pushup": Exercise("Flotari", ELBOW, "cotului", down=100, up=150),
    "curl": Exercise("Flexii biceps", ELBOW, "cotului", down=60, up=140),
}


class RepCounter:
    SMOOTHING = 5  # cadre in media mobila

    def __init__(self, exercise, thresholds=None):
        """thresholds = (jos, sus) in grade; implicit pragurile exercitiului."""
        self.exercise = exercise
        self.down, self.up = thresholds or (exercise.down, exercise.up)
        if self.down >= self.up:
            raise ValueError("Pragul de jos trebuie sa fie mai mic decat cel de sus.")
        self.count = 0
        self.state = "sus"
        self._window = deque(maxlen=self.SMOOTHING)

    def update(self, angle):
        """Primeste unghiul cadrului (sau None) si intoarce unghiul netezit (sau None)."""
        if angle is None:
            return None
        self._window.append(angle)
        value = sum(self._window) / len(self._window)
        # histerezis: doua praguri diferite, ca zgomotul sa nu numere repetari false
        if self.state == "sus" and value < self.down:
            self.state = "jos"
        elif self.state == "jos" and value > self.up:
            self.state = "sus"
            self.count += 1
        return value
