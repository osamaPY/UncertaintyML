"""Input checks shared by the calibration and conformal modules."""

import numpy as np


def validate_probabilities(probs, name="probs"):
    values = np.asarray(probs)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numeric")
    values = values.astype(float, copy=False)
    if values.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n_samples, n_classes)")
    n_samples, n_classes = values.shape
    if n_samples == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if n_classes < 2:
        raise ValueError(f"{name} must have at least two classes")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError(f"{name} entries must be in [0, 1]")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError(f"each row of {name} must sum to 1")
    return values


def validate_labels(labels, n_samples, n_classes, name="labels"):
    values = np.asarray(labels)
    if values.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a 1-D array of integer class indices")
    if values.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if values.shape[0] != n_samples:
        raise ValueError(f"{name} must have the same number of rows as probs")
    if np.any(values < 0) or np.any(values >= n_classes):
        raise ValueError(f"{name} entries must be in [0, {n_classes - 1}]")
    return values.astype(int, copy=False)


def validate_1d(values, name):
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numeric")
    arr = arr.astype(float, copy=False)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if arr.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
