import math

import numpy as np
import pytest

from uncertaintyml import (
    class_temperature_scale,
    expected_calibration_error,
    fit_class_temperatures,
    fit_temperature,
    temperature_scale,
)


def _nll(probs, labels):
    return float(-np.mean(np.log(probs[np.arange(labels.size), labels])))


def test_temperature_scale_manual():
    probs = np.array([[0.6, 0.4]])
    scaled = temperature_scale(probs, 2.0)
    expected = np.sqrt(probs)
    expected = expected / expected.sum(axis=1, keepdims=True)
    assert np.allclose(scaled, expected)


def test_temperature_one_is_identity():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.allclose(temperature_scale(probs, 1.0), probs)


def test_temperature_above_one_flattens_and_below_sharpens():
    probs = np.array([[0.8, 0.15, 0.05], [0.2, 0.5, 0.3]])
    flat = temperature_scale(probs, 3.0)
    sharp = temperature_scale(probs, 0.5)
    assert np.all(flat.max(axis=1) < probs.max(axis=1))
    assert np.all(sharp.max(axis=1) > probs.max(axis=1))
    assert np.allclose(flat.sum(axis=1), 1.0)
    assert np.allclose(sharp.sum(axis=1), 1.0)
    assert np.array_equal(flat.argmax(axis=1), probs.argmax(axis=1))
    assert np.array_equal(sharp.argmax(axis=1), probs.argmax(axis=1))


def test_zero_probabilities_stay_zero():
    probs = np.array([[0.0, 1.0], [0.5, 0.5]])
    scaled = temperature_scale(probs, 2.0)
    assert scaled[0, 0] == 0.0
    assert scaled[0, 1] == 1.0
    assert np.allclose(scaled[1], [0.5, 0.5])


def test_fit_temperature_allows_zero_non_true_class_probability():
    probs = np.array([[0.0, 1.0], [0.4, 0.6]])
    labels = np.array([1, 0])
    fitted = fit_temperature(probs, labels)
    assert math.isfinite(fitted)
    scaled = temperature_scale(probs, fitted)
    assert scaled[0, 0] == 0.0 and math.isclose(scaled[0, 1], 1.0)


def test_fit_temperature_recovers_generating_temperature():
    rng = np.random.default_rng(0)
    logits = rng.normal(0.0, 3.0, size=(20000, 4))
    true_scaled = logits / 2.0
    true_probs = np.exp(true_scaled - true_scaled.max(axis=1, keepdims=True))
    true_probs /= true_probs.sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(4, p=row) for row in true_probs])
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    fitted = fit_temperature(probs, labels)
    assert abs(fitted - 2.0) < 0.1
    assert _nll(temperature_scale(probs, fitted), labels) <= _nll(probs, labels)


def test_fit_temperature_lowers_ece_on_overconfident_probs():
    probs = np.array(
        [
            [0.98, 0.02],
            [0.99, 0.01],
            [0.95, 0.05],
            [0.02, 0.98],
            [0.01, 0.99],
            [0.05, 0.95],
            [0.97, 0.03],
            [0.03, 0.97],
        ]
    )
    labels = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    fitted = fit_temperature(probs, labels)
    calibrated = temperature_scale(probs, fitted)
    assert fitted > 1.0
    assert expected_calibration_error(calibrated, labels) < expected_calibration_error(
        probs, labels
    )
    assert _nll(calibrated, labels) < _nll(probs, labels)


def test_fit_temperature_is_deterministic():
    probs = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8]])
    labels = np.array([0, 0, 1])
    assert fit_temperature(probs, labels) == fit_temperature(probs, labels)


def test_fit_temperature_respects_bounds():
    probs = np.array([[0.6, 0.4]])
    fitted = fit_temperature(probs, np.array([0]), min_temperature=2.0, max_temperature=3.0)
    assert math.isclose(fitted, 2.0, abs_tol=1e-6)
    fitted = fit_temperature(probs, np.array([1]), min_temperature=0.2, max_temperature=0.5)
    assert math.isclose(fitted, 0.5, abs_tol=1e-6)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf"), True, "2", None])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        temperature_scale([[0.6, 0.4]], temperature)


@pytest.mark.parametrize("bounds", [(0.0, 2.0), (2.0, 2.0), (3.0, 2.0), (1.0, float("inf")), (True, 2.0)])
def test_invalid_temperature_bounds_rejected(bounds):
    with pytest.raises(ValueError):
        fit_temperature([[0.6, 0.4]], [0], min_temperature=bounds[0], max_temperature=bounds[1])


def test_fit_temperature_rejects_zero_true_class_probability():
    probs = np.array([[0.0, 1.0], [0.6, 0.4]])
    labels = np.array([0, 1])
    with pytest.raises(ValueError, match="true class probability"):
        fit_temperature(probs, labels)


def test_fit_temperature_validates_inputs():
    with pytest.raises(ValueError):
        fit_temperature([[0.5, 0.5]], [1], min_temperature=0.0)
    with pytest.raises(ValueError):
        fit_temperature([[0.5, 0.5]], [2])
    with pytest.raises(ValueError):
        fit_temperature([[0.5, 0.6]], [0])


def test_class_temperature_scale_manual():
    probs = np.array([[0.5, 0.25, 0.25]])
    scaled = class_temperature_scale(probs, [2.0, 1.0, 1.0])
    expected = np.array([math.sqrt(0.5), 0.25, 0.25])
    expected = expected / expected.sum()
    assert np.allclose(scaled, expected)


def test_class_temperature_equal_values_match_scalar_scale():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.allclose(
        class_temperature_scale(probs, [2.5, 2.5, 2.5]), temperature_scale(probs, 2.5)
    )
    assert np.allclose(class_temperature_scale(probs, np.ones(3)), probs)


def test_class_temperature_can_change_predicted_class():
    probs = np.array([[0.5, 0.45, 0.05]])
    scaled = class_temperature_scale(probs, [1.0, 10.0, 1.0])
    assert scaled.argmax() == 1
    assert np.allclose(scaled.sum(axis=1), 1.0)


def test_class_temperature_zero_probabilities_stay_zero():
    probs = np.array([[0.0, 0.6, 0.4], [0.5, 0.5, 0.0]])
    scaled = class_temperature_scale(probs, [0.5, 1.5, 2.0])
    assert scaled[0, 0] == 0.0
    assert scaled[1, 2] == 0.0
    assert np.allclose(scaled.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "temperatures",
    [
        [1.0, 1.0],
        [[1.0, 1.0, 1.0]],
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 1.0],
        [1.0, float("nan"), 1.0],
        [1.0, float("inf"), 1.0],
        [1.0, True, 1.0],
        ["1", "1", "1"],
        1.0,
    ],
)
def test_invalid_class_temperatures_rejected(temperatures):
    with pytest.raises(ValueError):
        class_temperature_scale([[0.5, 0.3, 0.2]], temperatures)


def test_fit_class_temperatures_recovers_generating_temperatures():
    rng = np.random.default_rng(0)
    logits = rng.normal(0.0, 2.0, size=(20000, 3))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    true_temperatures = np.array([0.7, 1.8, 3.0])
    target = class_temperature_scale(probs, true_temperatures)
    labels = np.array([rng.choice(3, p=row) for row in target])
    fitted = fit_class_temperatures(probs, labels)
    assert np.allclose(fitted, true_temperatures, atol=0.1)


def test_fit_class_temperatures_not_worse_than_scalar_and_deterministic():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=2000)
    labels = np.array(
        [rng.choice(3, p=row) for row in class_temperature_scale(probs, [0.8, 1.5, 1.0])]
    )
    scalar = fit_temperature(probs, labels)
    fitted = fit_class_temperatures(probs, labels)
    assert _nll(class_temperature_scale(probs, fitted), labels) <= _nll(
        temperature_scale(probs, scalar), labels
    )
    assert np.array_equal(fitted, fit_class_temperatures(probs, labels))


def test_fit_class_temperatures_respects_bounds():
    probs = np.array([[0.6, 0.4], [0.5, 0.5]])
    labels = np.array([0, 0])
    fitted = fit_class_temperatures(
        probs, labels, min_temperature=2.0, max_temperature=3.0
    )
    assert np.all(fitted >= 2.0) and np.all(fitted <= 3.0)
    assert np.any(np.isclose(fitted, 2.0)) or np.any(np.isclose(fitted, 3.0))


def test_fit_class_temperatures_handles_zero_probability_columns():
    probs = np.array([[0.6, 0.4, 0.0], [0.3, 0.7, 0.0]])
    labels = np.array([0, 1])
    fitted = fit_class_temperatures(probs, labels)
    assert np.all(np.isfinite(fitted)) and np.all(fitted > 0.0)
    scaled = class_temperature_scale(probs, fitted)
    assert np.all(scaled[:, 2] == 0.0)
    assert np.allclose(scaled.sum(axis=1), 1.0)


def test_fit_class_temperatures_allows_zero_non_true_probability():
    probs = np.array([[0.0, 1.0], [0.4, 0.6]])
    labels = np.array([1, 0])
    fitted = fit_class_temperatures(probs, labels)
    scaled = class_temperature_scale(probs, fitted)
    assert scaled[0, 0] == 0.0 and math.isclose(scaled[0, 1], 1.0)


def test_fit_class_temperatures_rejects_zero_true_class_probability():
    with pytest.raises(ValueError, match="true class probability"):
        fit_class_temperatures([[0.0, 1.0], [0.6, 0.4]], [0, 1])


@pytest.mark.parametrize(
    "bounds", [(0.0, 2.0), (2.0, 2.0), (3.0, 2.0), (1.0, float("inf")), (True, 2.0)]
)
def test_fit_class_temperatures_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        fit_class_temperatures(
            [[0.6, 0.4]], [0], min_temperature=bounds[0], max_temperature=bounds[1]
        )


def test_fit_class_temperatures_validates_inputs():
    with pytest.raises(ValueError):
        fit_class_temperatures([[0.5, 0.5]], [2])
    with pytest.raises(ValueError):
        fit_class_temperatures([[0.5, 0.6]], [0])
