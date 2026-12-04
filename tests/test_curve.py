import numpy as np
import pytest

from inspection.curve import area_under_curve, curve_points

# labels: 1 = defective, 0 = good. A part is flagged KO when score >= threshold.


def test_perfect_separation_gives_area_one():
    # Every defect scores above every good part.
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 0, 1, 1])
    frr, recall = curve_points(scores, labels)
    assert area_under_curve(frr, recall) == pytest.approx(1.0)


def test_inverted_order_gives_area_zero():
    # Every defect scores below every good part.
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([1, 1, 0, 0])
    frr, recall = curve_points(scores, labels)
    assert area_under_curve(frr, recall) == pytest.approx(0.0)


def test_mixed_case_matches_hand_computation():
    # The case that exposed the sorting bug.
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 1, 0, 1])
    frr, recall = curve_points(scores, labels)
    assert area_under_curve(frr, recall) == pytest.approx(0.75)


def test_curve_goes_from_origin_to_one_one_and_never_goes_down():
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 1, 0, 1])
    frr, recall = curve_points(scores, labels)
    assert frr[0] == pytest.approx(0.0)
    assert recall[0] == pytest.approx(0.0)
    assert frr[-1] == pytest.approx(1.0)
    assert recall[-1] == pytest.approx(1.0)
    assert np.all(np.diff(frr) >= 0)
    assert np.all(np.diff(recall) >= 0)
