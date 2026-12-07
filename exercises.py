"""Etapa 3: exercitiile recunoscute si pragurile lor.

Toate folosesc aceeasi masina de stari (counter.RepCounter): o repetare este
unghi mare -> unghi mic (sub `down`) -> unghi mare (peste `up`).
Pragurile pentru flotari si flexii sunt valori de pornire; trebuie ajustate dupa
graficele obtinute pe clipuri reale, ca la genuflexiuni.
"""
from dataclasses import dataclass

from counter import DOWN, UP
from pose_detector import ELBOW, KNEE


@dataclass(frozen=True)
class Exercise:
    key: str  # numele din linia de comanda si din adnotari
    name: str  # numele afisat
    joint: dict  # piciorul/bratul -> (a, varf, c), indicii MediaPipe
    joint_name: str  # pentru textul graficului: "Unghiul <joint_name>"
    down: float  # prag: unghi <= down -> starea DOWN
    up: float  # prag: unghi >= up -> starea UP
    labels: dict  # starea counter-ului -> textul afisat
    hotkey: str  # tasta care selecteaza exercitiul in fereastra


EXERCISES = {
    e.key: e for e in (
        # clipul din documentatie: ~47 grade jos, ~170 sus; clipul de test (Pexels 7426039): ~43-58 jos, ~172-177 sus
        Exercise("genuflexiuni", "Genuflexiuni", KNEE, "genunchiului", 90, 160,
                 {UP: "sus", DOWN: "jos"}, "1"),
        # clipul de test (Pexels 4804817): ~51-58 grade jos, ~160-167 grade sus
        Exercise("flotari", "Flotari", ELBOW, "cotului", 100, 150,
                 {UP: "sus", DOWN: "jos"}, "2"),
        # clipul de test (Pexels 4367641): ~53 grade flexat, dar bratul se intinde doar la ~140-154,
        # deoarece la flexii bratul nu se intinde de obicei complet intre repetari
        Exercise("flexii", "Flexii biceps", ELBOW, "cotului", 60, 130,
                 {UP: "brat intins", DOWN: "brat flexat"}, "3"),
    )
}
DEFAULT = "genuflexiuni"


def by_hotkey(key):
    """Exercitiul selectat de tasta apasata (cod din cv2.waitKey) sau None."""
    for exercise in EXERCISES.values():
        if key == ord(exercise.hotkey):
            return exercise
    return None
