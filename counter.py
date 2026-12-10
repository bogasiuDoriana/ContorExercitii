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
    both_sides: bool = False  # True: fiecare parte se misca separat si se numara separat (ex. flexii alternative)


EXERCISES = {
    "squat": Exercise("Genuflexiuni", KNEE, "genunchiului", down=100, up=160),
    "pushup": Exercise("Flotari", ELBOW, "cotului", down=100, up=150),
    "curl": Exercise("Flexii biceps", ELBOW, "cotului", down=60, up=140, both_sides=True),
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


class BothSidesCounter:
    """Cate un RepCounter pentru fiecare parte a corpului (ex. mana stanga si mana dreapta).

    Flexii alternative: repetarile celor doua maini se aduna.
    Flexii simultane (ambele maini odata): doua repetari pe parti diferite care au inceput (au trecut
    in "jos") si s-au terminat (au revenit "sus") la cel mult TOGETHER secunde una de alta sunt aceeasi
    repetare si se numara o singura data. Nu ajunge sa se termine odata: o mana poate reveni tarziu
    (bratul nu se intinde destul) exact cand cealalta isi termina repetarea.
    """
    TOGETHER = 0.5  # secunde

    def __init__(self, exercise, thresholds=None):
        self.exercise = exercise
        self.sides = {side: RepCounter(exercise, thresholds) for side in exercise.joint}
        first = next(iter(self.sides.values()))
        self.down, self.up = first.down, first.up
        self.count = 0
        self._went_down = {side: None for side in self.sides}  # cand a trecut fiecare parte in "jos"
        self._last = None  # (inceput, sfarsit, partea) ultimei repetari numarate, daca poate avea pereche

    @property
    def state(self):
        """"jos" cat timp cel putin o parte e jos."""
        return "jos" if any(c.state == "jos" for c in self.sides.values()) else "sus"

    def counts(self):
        """Repetarile terminate de fiecare parte, {"left": n, "right": m}."""
        return {side: c.count for side, c in self.sides.items()}

    def update(self, angles, seconds):
        """angles = {"left": unghi sau None, "right": ...}; intoarce unghiurile netezite, pe parti."""
        smoothed = {}
        for side, counter in self.sides.items():
            before_count, before_state = counter.count, counter.state
            smoothed[side] = counter.update(angles.get(side))
            if before_state == "sus" and counter.state == "jos":
                self._went_down[side] = seconds
            if counter.count == before_count:
                continue
            start = self._went_down[side]
            last = self._last
            if (last is not None and last[2] != side and seconds - last[1] <= self.TOGETHER
                    and start is not None and abs(start - last[0]) <= self.TOGETHER):
                self._last = None  # perechea repetarii de pe cealalta parte: deja numarata
            else:
                self.count += 1
                self._last = (start, seconds, side)
        return smoothed


def make_counter(exercise, thresholds=None):
    """Contorul potrivit exercitiului: pe ambele parti sau pe o singura parte."""
    if exercise.both_sides:
        return BothSidesCounter(exercise, thresholds)
    return RepCounter(exercise, thresholds)
