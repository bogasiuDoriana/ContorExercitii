import math

import pytest

from counter import EXERCISES, RepCounter


def squats(reps, low=50, high=170, frames=40, noise=0.0):
    """Semnal sintetic: unghiul coboara si urca de `reps` ori (cosinus), cu zgomot alternant."""
    values = []
    for i in range(reps * frames):
        phase = 2 * math.pi * i / frames
        value = low + (high - low) * (1 + math.cos(phase)) / 2
        values.append(value + (noise if i % 2 else -noise))
    values.append(high)
    return values


def count(values, exercise="squat", thresholds=None):
    counter = RepCounter(EXERCISES[exercise], thresholds)
    for v in values:
        counter.update(v)
    return counter


@pytest.mark.parametrize("exercise", ["squat", "pushup"])
def test_counts_every_full_repetition(exercise):
    assert count(squats(10), exercise).count == 10


def test_curl_uses_its_own_range():
    assert count(squats(12, low=35, high=160), "curl").count == 12


def test_noise_does_not_add_repetitions():
    assert count(squats(15, noise=8)).count == 15


def test_incomplete_repetitions_are_not_counted():
    shallow = squats(5, low=130, high=170)  # coborare prea mica
    assert count(shallow).count == 0


def test_custom_thresholds_for_a_person_with_a_smaller_range():
    # persoana coboara doar pana la 115 grade: pragul implicit de 100 nu este atins niciodata;
    # pragurile calculate de partea OpenCV (MBSAS) pentru ea sunt de ex. 130 / 155
    values = squats(12, low=115, high=170)
    assert count(values).count == 0
    assert count(values, thresholds=(130, 155)).count == 12


def test_thresholds_must_be_in_order():
    with pytest.raises(ValueError):
        RepCounter(EXERCISES["squat"], thresholds=(150, 100))


def test_missing_angles_are_ignored():
    counter = RepCounter(EXERCISES["squat"])
    assert counter.update(None) is None
    values = squats(3)
    for v in values:
        counter.update(v)
        counter.update(None)
    assert counter.count == 3
