import math

import pytest

from counter import EXERCISES, BothSidesCounter, RepCounter, make_counter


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


FPS = 30


def curls(left, right):
    """Ruleaza contorul de flexii pe doua semnale (cate unul pe mana), la 30 de cadre pe secunda."""
    counter = BothSidesCounter(EXERCISES["curl"])
    for i in range(max(len(left), len(right))):
        angles = {"left": left[i] if i < len(left) else None, "right": right[i] if i < len(right) else None}
        counter.update(angles, i / FPS)
    return counter


def curl_signal(reps, frames=60, delay=0):
    """Flexii cu o mana: bratul intins (160) -> indoit (35) -> intins, de `reps` ori, dupa `delay` cadre."""
    return [160.0] * delay + squats(reps, low=35, high=160, frames=frames)


def test_only_curls_count_each_side_separately():
    assert isinstance(make_counter(EXERCISES["curl"]), BothSidesCounter)
    assert isinstance(make_counter(EXERCISES["squat"]), RepCounter)
    assert isinstance(make_counter(EXERCISES["pushup"]), RepCounter)


def test_alternating_curls_add_both_arms():
    # mana dreapta incepe cand stanga e la jumatatea repetarii (1 secunda mai tarziu)
    counter = curls(curl_signal(6), curl_signal(6, delay=30))
    assert counter.counts() == {"left": 6, "right": 6}
    assert counter.count == 12


def test_simultaneous_curls_are_counted_once():
    counter = curls(curl_signal(8), curl_signal(8, delay=3))  # 0,1 s diferenta intre maini
    assert counter.counts() == {"left": 8, "right": 8}
    assert counter.count == 8


def test_arm_that_finishes_late_is_not_merged_with_the_other():
    # mana dreapta coboara la 1 s, dar revine "sus" abia la ~3 s, exact cand stanga
    # (care a coborat la 2,3 s) isi termina repetarea: sunt doua repetari diferite
    left = [160.0] * 70 + [30.0] * 15 + [160.0] * 30
    right = [160.0] * 30 + [30.0] * 15 + [100.0] * 40 + [160.0] * 30
    counter = curls(left, right)
    assert counter.counts() == {"left": 1, "right": 1}
    assert counter.count == 2


def test_one_hidden_arm_counts_only_the_other():
    counter = curls(curl_signal(5), [None] * 400)
    assert counter.counts() == {"left": 5, "right": 0}
    assert counter.count == 5
    assert counter.state == "sus"


def test_both_sides_counter_uses_custom_thresholds():
    counter = BothSidesCounter(EXERCISES["curl"], thresholds=(50, 120))
    assert (counter.down, counter.up) == (50, 120)
    assert all((c.down, c.up) == (50, 120) for c in counter.sides.values())


def test_missing_angles_are_ignored():
    counter = RepCounter(EXERCISES["squat"])
    assert counter.update(None) is None
    values = squats(3)
    for v in values:
        counter.update(v)
        counter.update(None)
    assert counter.count == 3
