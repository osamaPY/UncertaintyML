import math

import numpy as np
import pytest

from uncertaintyml import (
    absolute_residual_scores,
    conformal_interval,
    conformal_prediction_sets,
    conformal_quantile,
    interval_coverage,
    lac_scores,
)


def test_conformal_quantile_rank_formula():
    scores = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
    assert conformal_quantile(scores, 0.2) == 5.0  # ceil(6 * 0.8) = 5
    assert conformal_quantile(scores, 0.5) == 3.0  # ceil(6 * 0.5) = 3
    assert conformal_quantile(scores, 0.8) == 2.0  # ceil(6 * 0.2) = 2


@pytest.mark.parametrize(
    "n,alpha,expected",
    [
        (19, 0.05, 19.0),  # ceil(20 * 0.95) = 19
        (99, 0.1, 90.0),  # ceil(100 * 0.9) = 90
        (19, 0.1, 18.0),  # ceil(20 * 0.9) = 18
    ],
)
def test_conformal_quantile_near_integer_rank(n, alpha, expected):
    scores = np.arange(1.0, n + 1.0)
    assert conformal_quantile(scores, alpha) == expected


def test_conformal_quantile_rank_beyond_calibration_size_is_infinite():
    assert math.isinf(conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.1))
    assert math.isinf(conformal_quantile(np.array([1.0]), 0.1))
    assert conformal_quantile(np.array([1.0]), 0.5) == 1.0


def test_conformal_quantile_duplicate_scores():
    scores = np.array([2.0, 2.0, 2.0])
    assert conformal_quantile(scores, 0.5) == 2.0


@pytest.mark.parametrize(
    "alpha",
    [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.1", None],
)
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, 2.0]), alpha)


@pytest.mark.parametrize(
    "scores",
    [[], [[1.0]], [np.nan], [np.inf], ["a"], None],
)
def test_invalid_scores_rejected(scores):
    with pytest.raises(ValueError):
        conformal_quantile(scores, 0.1)


def test_absolute_residual_scores_manual():
    scores = absolute_residual_scores([1.0, 4.0, 2.0], [2.0, 1.0, 2.0])
    np.testing.assert_allclose(scores, [1.0, 3.0, 0.0])


def test_absolute_residual_scores_length_and_input_checks():
    with pytest.raises(ValueError):
        absolute_residual_scores([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        absolute_residual_scores([[1.0]], [1.0])
    with pytest.raises(ValueError):
        absolute_residual_scores([1.0, np.nan], [1.0, 2.0])


def test_conformal_interval_manual():
    lower, upper = conformal_interval([1.0, 2.0, 3.0], 0.5)
    np.testing.assert_allclose(lower, [0.5, 1.5, 2.5])
    np.testing.assert_allclose(upper, [1.5, 2.5, 3.5])
    lower, upper = conformal_interval([1.0, 2.0], 0)
    np.testing.assert_allclose(lower, [1.0, 2.0])
    np.testing.assert_allclose(upper, [1.0, 2.0])


def test_conformal_interval_infinite_q():
    lower, upper = conformal_interval([1.0, 2.0], float("inf"))
    assert np.all(np.isneginf(lower))
    assert np.all(np.isposinf(upper))


@pytest.mark.parametrize("q", [-0.1, float("nan"), True, "0.5", None])
def test_conformal_interval_invalid_q(q):
    with pytest.raises(ValueError):
        conformal_interval([1.0], q)


@pytest.mark.parametrize("q", [-0.1, float("nan"), True, "0.5", None])
def test_conformal_prediction_sets_invalid_q(q):
    with pytest.raises(ValueError):
        conformal_prediction_sets([[0.5, 0.5]], q)


def test_interval_coverage_manual_and_boundaries():
    y_true = np.array([0.0, 1.0, 2.0, 3.0])
    lower = np.array([0.0, 0.5, 2.0, 1.0])
    upper = np.array([1.0, 1.5, 2.0, 2.0])
    assert interval_coverage(y_true, lower, upper) == 0.75
    assert interval_coverage([1.0], [1.0], [1.0]) == 1.0
    assert (
        interval_coverage([1.0], [float("-inf")], [float("inf")]) == 1.0
    )


def test_interval_coverage_validation():
    with pytest.raises(ValueError):
        interval_coverage([1.0, 2.0], [0.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        interval_coverage([1.0], [2.0], [1.0])
    with pytest.raises(ValueError):
        interval_coverage([1.0], [np.nan], [1.0])
    with pytest.raises(ValueError):
        interval_coverage([1.0], ["a"], ["b"])
    with pytest.raises(ValueError):
        interval_coverage([np.nan], [0.0], [1.0])


def test_lac_scores_manual():
    probs = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    labels = np.array([1, 2])
    np.testing.assert_allclose(lac_scores(probs, labels), [0.8, 0.5])


def test_lac_scores_validation():
    with pytest.raises(ValueError):
        lac_scores([[0.7, 0.2, 0.1]], [0.0])
    with pytest.raises(ValueError):
        lac_scores([[0.7, 0.2, 0.1]], [3])
    with pytest.raises(ValueError):
        lac_scores([[0.7, 0.5]], [0])


def test_conformal_prediction_sets_manual():
    probs = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    expected = np.array([[True, False, False], [False, True, True]])
    np.testing.assert_array_equal(conformal_prediction_sets(probs, 0.75), expected)
    np.testing.assert_array_equal(
        conformal_prediction_sets(probs, 0.0), np.zeros((2, 3), dtype=bool)
    )
    np.testing.assert_array_equal(
        conformal_prediction_sets(probs, 1.0), np.ones((2, 3), dtype=bool)
    )
    np.testing.assert_array_equal(
        conformal_prediction_sets(probs, float("inf")), np.ones((2, 3), dtype=bool)
    )


def test_regression_coverage_seeded_exchangeable():
    rng = np.random.default_rng(0)
    n_cal, n_test = 500, 5000
    pred_cal = rng.normal(size=n_cal)
    pred_test = rng.normal(size=n_test)
    y_cal = pred_cal + rng.normal(scale=2.0, size=n_cal)
    y_test = pred_test + rng.normal(scale=2.0, size=n_test)
    q = conformal_quantile(absolute_residual_scores(y_cal, pred_cal), 0.1)
    lower, upper = conformal_interval(pred_test, q)
    coverage = interval_coverage(y_test, lower, upper)
    assert 0.88 <= coverage <= 0.95


def test_classification_coverage_seeded_exchangeable():
    rng = np.random.default_rng(0)

    def draw(n):
        probs = rng.uniform(size=(n, 4))
        probs /= probs.sum(axis=1, keepdims=True)
        labels = np.array([rng.choice(4, p=row) for row in probs])
        return probs, labels

    cal_probs, cal_labels = draw(500)
    test_probs, test_labels = draw(2000)
    q = conformal_quantile(lac_scores(cal_probs, cal_labels), 0.1)
    sets = conformal_prediction_sets(test_probs, q)
    coverage = float(np.mean(sets[np.arange(test_labels.size), test_labels]))
    assert 0.86 <= coverage <= 0.95
