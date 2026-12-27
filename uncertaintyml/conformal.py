"""Split conformal prediction for regression intervals and classification sets."""

import math

import numpy as np

from ._validation import (
    validate_1d,
    validate_labels,
    validate_probabilities,
)


def absolute_residual_scores(y_true, y_pred):
    """Nonconformity scores |y_true - y_pred| for regression."""
    y_true = validate_1d(y_true, "y_true")
    y_pred = validate_1d(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    return np.abs(y_true - y_pred)


def _validate_quantile(q, name="q"):
    if isinstance(q, bool) or not isinstance(q, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a non-negative real number")
    q = float(q)
    if math.isnan(q) or q < 0.0:
        raise ValueError(f"{name} must be a non-negative real number")
    return q


def conformal_quantile(scores, alpha):
    """Finite-sample split conformal quantile.

    Returns the ceil((n + 1) * (1 - alpha))-th smallest calibration score.
    If that rank is larger than n, no finite quantile exists and the function
    returns inf.
    """
    if isinstance(alpha, bool) or not isinstance(
        alpha, (int, float, np.integer, np.floating)
    ):
        raise ValueError("alpha must be a real number in (0, 1)")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be a real number in (0, 1)")
    scores = validate_1d(scores, "scores")
    n = scores.size
    # Subtract a small multiple of n so rounding in (n + 1) * (1 - alpha)
    # cannot push an exact integer rank up to the next integer.
    target = (n + 1) * (1.0 - alpha) - 1e-12 * (n + 1)
    rank = math.ceil(target)
    if rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def conformal_interval(y_pred, q):
    """Symmetric prediction intervals y_pred -/+ q."""
    y_pred = validate_1d(y_pred, "y_pred")
    q = _validate_quantile(q)
    return y_pred - q, y_pred + q


def interval_coverage(y_true, lower, upper):
    """Share of observations with lower <= y_true <= upper."""
    y_true = validate_1d(y_true, "y_true")
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    if lower.dtype.kind not in "iuf" or upper.dtype.kind not in "iuf":
        raise ValueError("lower and upper must be numeric")
    lower = lower.astype(float, copy=False)
    upper = upper.astype(float, copy=False)
    if lower.ndim != 1 or upper.ndim != 1:
        raise ValueError("lower and upper must be 1-D")
    if not (y_true.shape == lower.shape == upper.shape):
        raise ValueError("y_true, lower and upper must have the same length")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        raise ValueError("lower and upper must not contain NaN")
    if np.any(lower > upper):
        raise ValueError("lower must not exceed upper")
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def lac_scores(probs, labels):
    """LAC nonconformity scores 1 - p(true class)."""
    probs = validate_probabilities(probs)
    labels = validate_labels(labels, probs.shape[0], probs.shape[1])
    return 1.0 - probs[np.arange(probs.shape[0]), labels]


def conformal_prediction_sets(probs, q):
    """Boolean (n_samples, n_classes) mask of classes with 1 - p <= q."""
    probs = validate_probabilities(probs)
    q = _validate_quantile(q)
    return (1.0 - probs) <= q
