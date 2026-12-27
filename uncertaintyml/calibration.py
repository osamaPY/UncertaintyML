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
