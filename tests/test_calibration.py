import math

import numpy as np
import pytest

from uncertaintyml import (
    ReliabilityBin,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_bins,
)


def test_reliability_bins_manual():
    probs = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.5, 0.5],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    labels = np.array([0, 1, 0, 1, 1])
    bins = reliability_bins(probs, labels, n_bins=10)
    assert len(bins) == 10
    assert all(isinstance(b, ReliabilityBin) for b in bins)
    assert [b.count for b in bins] == [0, 0, 0, 0, 0, 1, 0, 0, 1, 3]
    assert bins[0].lower == 0.0 and bins[0].upper == 0.1
    assert bins[9].lower == 0.9 and bins[9].upper == 1.0
    assert bins[5].confidence == 0.5 and bins[5].accuracy == 1.0
    assert bins[8].confidence == 0.8 and bins[8].accuracy == 0.0
    assert math.isclose(bins[9].confidence, 2.9 / 3.0)
    assert math.isclose(bins[9].accuracy, 2.0 / 3.0)
    empty = [b for b in bins if b.count == 0]
    assert all(math.isnan(b.confidence) and math.isnan(b.accuracy) for b in empty)


def test_reliability_bins_boundary_goes_to_next_bin():
    probs = np.full((1, 10), 0.1)
    labels = np.array([0])
    bins = reliability_bins(probs, labels, n_bins=10)
    assert bins[0].count == 0
    assert bins[1].count == 1
    assert math.isclose(bins[1].confidence, 0.1)
    assert bins[1].accuracy == 1.0


def test_reliability_bins_argmax_tie_uses_lowest_index():
    probs = np.array([[0.5, 0.5]])
    bins = reliability_bins(probs, np.array([1]), n_bins=10)
    assert bins[5].count == 1
    assert bins[5].confidence == 0.5
    assert bins[5].accuracy == 0.0


def test_expected_and_maximum_calibration_error_manual():
    probs = np.array(
        [
            [0.95, 0.05],
            [0.85, 0.15],
            [0.35, 0.65],
        ]
    )
    labels = np.array([0, 1, 1])
    ece = expected_calibration_error(probs, labels, n_bins=10)
    mce = maximum_calibration_error(probs, labels, n_bins=10)
    assert math.isclose(ece, (0.05 + 0.85 + 0.35) / 3.0)
    assert math.isclose(mce, 0.85)


def test_calibration_error_is_zero_when_bin_confidence_equals_accuracy():
    probs = np.array([[0.5, 0.5], [0.5, 0.5]])
    labels = np.array([0, 1])
    assert expected_calibration_error(probs, labels, n_bins=10) == 0.0
    assert maximum_calibration_error(probs, labels, n_bins=10) == 0.0


def test_ece_is_bounded_by_mce():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.7, 0.3]])
    labels = np.array([0, 0, 0, 1])
    ece = expected_calibration_error(probs, labels, n_bins=10)
    mce = maximum_calibration_error(probs, labels, n_bins=10)
    assert 0.0 <= ece <= mce <= 1.0
    assert math.isclose(ece, 0.5)
    assert math.isclose(mce, 0.8)


def test_brier_score_binary_manual():
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    labels = np.array([0, 0])
    # (0.2^2 + 0.2^2) and (0.7^2 + 0.7^2), averaged
    assert math.isclose(brier_score(probs, labels), 0.53)


def test_brier_score_is_twice_single_class_brier_for_binary():
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    labels = np.array([1, 0])
    p_positive = probs[:, 1]
    expected = 2.0 * np.mean((p_positive - labels) ** 2)
    assert math.isclose(brier_score(probs, labels), expected)


def test_brier_score_multiclass_manual():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1]])
    labels = np.array([0, 2])
    expected = (0.38 + 1.46) / 2.0
    assert math.isclose(brier_score(probs, labels), expected)
    perfect = np.eye(3)
    assert brier_score(perfect, np.array([0, 1, 2])) == 0.0


@pytest.mark.parametrize(
    "probs",
    [
        [0.5, 0.5],
        np.zeros((0, 2)),
        np.ones((2, 1)),
        [[0.5, 0.6]],
        [[0.5, 0.4]],
        [[-0.1, 1.1]],
        [[np.nan, 1.0]],
        [[np.inf, 0.0]],
        [[True, False]],
        [["a", "b"]],
    ],
)
def test_invalid_probabilities_rejected(probs):
    with pytest.raises(ValueError):
        reliability_bins(probs, [0], n_bins=10)


@pytest.mark.parametrize(
    "labels",
    [
        [0],
        [0.0],
        [2],
        [-1],
        [True],
        [[0]],
    ],
)
def test_invalid_labels_rejected(labels):
    probs = np.array([[0.6, 0.4], [0.5, 0.5]])
    with pytest.raises(ValueError):
        reliability_bins(probs, labels, n_bins=10)


@pytest.mark.parametrize("n_bins", [0, -1, 1.5, True, "10", None])
def test_invalid_n_bins_rejected(n_bins):
    probs = np.array([[0.6, 0.4]])
    with pytest.raises(ValueError):
        reliability_bins(probs, np.array([0]), n_bins=n_bins)


def test_numpy_integer_inputs_accepted():
    probs = np.array([[0.6, 0.4]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)
    bins = reliability_bins(probs, labels, n_bins=np.int64(5))
    assert sum(b.count for b in bins) == 1
