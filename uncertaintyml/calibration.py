"""Top-label calibration metrics for classifier probabilities."""

from dataclasses import dataclass
import math

import numpy as np

from ._validation import (
    validate_labels,
    validate_positive_int,
    validate_probabilities,
)


@dataclass(frozen=True)
class ReliabilityBin:
    """One equal-width bin of the top-label reliability diagram."""

    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float


def reliability_bins(probs, labels, n_bins=10):
    """Group predictions by top-label confidence into equal-width bins.

    The predicted class is the argmax of each probability row (lowest index on
    ties), and its confidence is the largest probability in the row. Bins are
    [lower, upper) except the last bin, which is closed on the right. Empty
    bins keep their bounds and report NaN confidence and accuracy.
    """
    probs = validate_probabilities(probs)
    labels = validate_labels(labels, probs.shape[0], probs.shape[1])
    n_bins = validate_positive_int(n_bins, "n_bins")
    predicted = np.argmax(probs, axis=1)
    confidence = probs[np.arange(probs.shape[0]), predicted]
    correct = predicted == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.searchsorted(edges, confidence, side="right") - 1
    index = np.clip(index, 0, n_bins - 1)
    bins = []
    for i in range(n_bins):
        mask = index == i
        count = int(mask.sum())
        if count == 0:
            conf = float("nan")
            acc = float("nan")
        else:
            conf = float(confidence[mask].mean())
            acc = float(correct[mask].mean())
        bins.append(
            ReliabilityBin(float(edges[i]), float(edges[i + 1]), count, conf, acc)
        )
    return bins


def expected_calibration_error(probs, labels, n_bins=10):
    """Count-weighted mean gap between accuracy and confidence over the bins."""
    bins = reliability_bins(probs, labels, n_bins)
    total = sum(b.count for b in bins)
    return float(
        math.fsum(
            (b.count / total) * abs(b.accuracy - b.confidence)
            for b in bins
            if b.count
        )
    )


def maximum_calibration_error(probs, labels, n_bins=10):
    """Largest accuracy-confidence gap among the non-empty bins."""
    bins = reliability_bins(probs, labels, n_bins)
    return float(max(abs(b.accuracy - b.confidence) for b in bins if b.count))


def brier_score(probs, labels):
    """Multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2.

    For a binary problem this is twice the single-probability Brier score
    because the squared errors of both classes are summed.
    """
    probs = validate_probabilities(probs)
    labels = validate_labels(labels, probs.shape[0], probs.shape[1])
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(probs.shape[0]), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _validate_temperature(temperature, name="temperature"):
    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a positive real number")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"{name} must be a positive real number")
    return temperature


def _softmax_scaled_logits(logits, inverse_temperatures):
    scaled = logits * inverse_temperatures
    row_max = np.max(scaled, axis=1, keepdims=True)
    exp_values = np.exp(scaled - row_max)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def temperature_scale(probs, temperature):
    """Rescale probabilities with p_i^(1/T) / sum_j p_j^(1/T).

    T > 1 flattens the distribution and T < 1 sharpens it; T = 1 returns the
    input unchanged. Zero probabilities stay zero.
    """
    probs = validate_probabilities(probs)
    temperature = _validate_temperature(temperature)
    with np.errstate(divide="ignore"):
        logits = np.log(probs)
    return _softmax_scaled_logits(logits, 1.0 / temperature)


def _validate_temperatures(temperatures, n_classes):
    values = np.asarray(temperatures)
    if values.ndim != 1 or values.shape[0] != n_classes:
        raise ValueError(f"temperatures must have length {n_classes}")
    return np.array(
        [_validate_temperature(item, "temperatures") for item in temperatures]
    )


def class_temperature_scale(probs, temperatures):
    """Rescale each class with its own temperature on log-probabilities.

    Computes softmax_k(log(p_ik) / T_k), where temperatures holds one T per
    class. Equal temperatures reduce to ``temperature_scale``. Zero
    probabilities stay zero.
    """
    probs = validate_probabilities(probs)
    temperatures = _validate_temperatures(temperatures, probs.shape[1])
    with np.errstate(divide="ignore"):
        logits = np.log(probs)
    return _softmax_scaled_logits(logits, 1.0 / temperatures)


def _scaled_nll(logits, labels, beta):
    scaled = beta * logits
    row_max = np.max(scaled, axis=1, keepdims=True)
    log_sum = row_max[:, 0] + np.log(np.sum(np.exp(scaled - row_max), axis=1))
    true = scaled[np.arange(logits.shape[0]), labels]
    return float(np.mean(log_sum - true))


def fit_temperature(probs, labels, min_temperature=0.05, max_temperature=20.0):
    """Pick the temperature that minimizes negative log-likelihood.

    Minimizes the mean negative log-likelihood of the rescaled probabilities
    over T in [min_temperature, max_temperature]. The loss is convex in 1 / T,
    so a golden-section search finds the optimum. Rows whose true-class
    probability is zero are rejected because their loss is infinite for every
    temperature.
    """
    probs = validate_probabilities(probs)
    labels = validate_labels(labels, probs.shape[0], probs.shape[1])
    min_temperature = _validate_temperature(min_temperature, "min_temperature")
    max_temperature = _validate_temperature(max_temperature, "max_temperature")
    if min_temperature >= max_temperature:
        raise ValueError("min_temperature must be less than max_temperature")
    true_probs = probs[np.arange(probs.shape[0]), labels]
    if np.any(true_probs <= 0.0):
        raise ValueError("true class probability must be positive")
    with np.errstate(divide="ignore"):
        logits = np.log(probs)
    # Search in beta = 1 / T where the NLL is convex.
    low = 1.0 / max_temperature
    high = 1.0 / min_temperature
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = high - ratio * (high - low)
    x2 = low + ratio * (high - low)
    f1 = _scaled_nll(logits, labels, x1)
    f2 = _scaled_nll(logits, labels, x2)
    for _ in range(100):
        if f1 <= f2:
            high = x2
            x2, f2 = x1, f1
            x1 = high - ratio * (high - low)
            f1 = _scaled_nll(logits, labels, x1)
        else:
            low = x1
            x1, f1 = x2, f2
            x2 = low + ratio * (high - low)
            f2 = _scaled_nll(logits, labels, x2)
    beta = (low + high) / 2.0
    return 1.0 / beta


def fit_class_temperatures(
    probs, labels, min_temperature=0.05, max_temperature=20.0
):
    """Pick one temperature per class by minimizing negative log-likelihood.

    Fits T_k for ``class_temperature_scale`` with every T_k in
    [min_temperature, max_temperature]. The mean negative log-likelihood is
    convex in beta = 1 / T, so a damped Newton method with box clipping finds
    the optimum. It starts from the best scalar temperature, so its training
    loss is never worse than ``fit_temperature``. Rows whose true-class
    probability is zero are rejected.
    """
    probs = validate_probabilities(probs)
    labels = validate_labels(labels, probs.shape[0], probs.shape[1])
    min_temperature = _validate_temperature(min_temperature, "min_temperature")
    max_temperature = _validate_temperature(max_temperature, "max_temperature")
    if min_temperature >= max_temperature:
        raise ValueError("min_temperature must be less than max_temperature")
    true_probs = probs[np.arange(probs.shape[0]), labels]
    if np.any(true_probs <= 0.0):
        raise ValueError("true class probability must be positive")
    with np.errstate(divide="ignore"):
        logits = np.log(probs)
    finite_logits = np.where(np.isfinite(logits), logits, 0.0)
    n_samples, n_classes = probs.shape
    low = 1.0 / max_temperature
    high = 1.0 / min_temperature
    scalar = fit_temperature(probs, labels, min_temperature, max_temperature)
    beta = np.full(n_classes, 1.0 / scalar)
    one_hot = np.eye(n_classes)

    def evaluate(b):
        loss = _scaled_nll(logits, labels, b)
        scaled_probs = _softmax_scaled_logits(logits, b)
        grad = np.mean((scaled_probs - one_hot[labels]) * finite_logits, axis=0)
        weighted = scaled_probs * finite_logits
        hess = np.diag(np.mean(scaled_probs * finite_logits**2, axis=0)) - (
            weighted.T @ weighted
        ) / n_samples
        return loss, grad, hess

    loss, grad, hess = evaluate(beta)
    for _ in range(100):
        blocked = ((beta <= low) & (grad > 0.0)) | ((beta >= high) & (grad < 0.0))
        if np.max(np.abs(np.where(blocked, 0.0, grad))) < 1e-9:
            break
        try:
            # a class that is zero in every row leaves a zero Hessian row
            direction = -np.linalg.solve(hess + 1e-10 * one_hot, grad)
        except np.linalg.LinAlgError:
            direction = -grad
        if not np.all(np.isfinite(direction)) or float(direction @ grad) >= 0.0:
            direction = -grad
        step = 1.0
        accepted = False
        for _ in range(50):
            candidate = np.clip(beta + step * direction, low, high)
            candidate_loss = _scaled_nll(logits, labels, candidate)
            if candidate_loss < loss:
                beta = candidate
                loss, grad, hess = evaluate(beta)
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    return 1.0 / beta
