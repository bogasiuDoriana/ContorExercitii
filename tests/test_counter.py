import pytest

from counter import DOWN, UP, RepCounter, Smoother


def count(values, down=90, up=160):
    counter = RepCounter(down, up)
    for value in values:
        counter.update(value)
    return counter


# Smoother

def test_smoother_averages_the_last_values():
    smoother = Smoother(3)
    assert smoother.add(10) == pytest.approx(10)
    assert smoother.add(20) == pytest.approx(15)
    assert smoother.add(30) == pytest.approx(20)
    assert smoother.add(40) == pytest.approx(30)  # 10 a iesit din fereastra


def test_smoother_skips_missing_values_without_forgetting():
    smoother = Smoother(2)
    smoother.add(100)
    assert smoother.add(None) is None
    assert smoother.add(120) == pytest.approx(110)


def test_smoother_window_of_one_returns_the_value():
    assert Smoother(1).add(42) == 42


def test_smoother_rejects_empty_window():
    with pytest.raises(ValueError):
        Smoother(0)


def test_smoother_reduces_frame_to_frame_noise():
    noisy = [170, 167, 171, 168, 172, 169, 171, 168]  # oscilatii de 1-3 grade
    smoother = Smoother(5)
    smoothed = [smoother.add(v) for v in noisy][4:]
    assert max(smoothed) - min(smoothed) < max(noisy) - min(noisy)


# RepCounter

def test_full_squats_are_counted():
    # sus -> jos -> sus de trei ori, ca in clipul de test (~170 / ~47 grade)
    assert count([170, 120, 47, 120, 170] * 3).count == 3


def test_rep_is_counted_only_when_back_up():
    counter = count([170, 47])
    assert (counter.count, counter.state) == (0, DOWN)
    counter.update(170)
    assert (counter.count, counter.state) == (1, UP)


def test_incomplete_squat_is_not_counted():
    assert count([170, 100, 170]).count == 0  # nu coboara sub pragul de jos


def test_incomplete_stand_up_is_not_counted():
    assert count([170, 47, 140, 47, 170]).count == 1  # 140 nu ajunge sus


def test_noise_around_a_threshold_does_not_add_reps():
    # oscilatii in jurul pragului de jos: histerezisul le ignora
    assert count([170, 91, 89, 91, 89, 91, 89, 170]).count == 1


def test_thresholds_are_inclusive():
    assert count([160, 90, 160]).count == 1


def test_starting_in_the_down_position_does_not_count():
    counter = count([47, 170])
    assert counter.count == 0
    assert counter.state == UP


def test_clip_starting_during_a_descent_counts_the_first_rep():
    # ca in clipul Pexels 7426039: incepe la ~132 grade, deja coborand
    assert count([132, 110, 47, 120, 172, 47, 172]).count == 2


def test_starting_at_the_bottom_then_going_through_the_middle_does_not_count():
    assert count([47, 120, 170]).count == 0


def test_state_is_unknown_until_a_threshold_is_crossed():
    assert count([120, 130]).state is None


def test_missing_angles_keep_the_state():
    assert count([170, 47, None, None, 170]).count == 1


def test_counter_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        RepCounter(down=160, up=90)
