"""Run calibration and conformal checks on small synthetic datasets."""

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from uncertaintyml import (
    absolute_residual_scores,
    brier_score,
    class_temperature_scale,
    conformal_interval,
    conformal_prediction_sets,
    conformal_quantile,
    expected_calibration_error,
    fit_class_temperatures,
    fit_temperature,
    interval_coverage,
    lac_scores,
    maximum_calibration_error,
    temperature_scale,
)


def main():
    X, y = make_classification(
        n_samples=6000,
        n_features=8,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        random_state=0,
    )
    X_fit, X_rest, y_fit, y_rest = train_test_split(X, y, test_size=0.5, random_state=0)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=0
    )
    clf = LogisticRegression(max_iter=1000).fit(X_fit, y_fit)
    cal_probs = clf.predict_proba(X_cal)
    test_probs = clf.predict_proba(X_test)
    print(
        "classification: "
        f"ece {expected_calibration_error(test_probs, y_test):.3f}, "
        f"mce {maximum_calibration_error(test_probs, y_test):.3f}, "
        f"brier {brier_score(test_probs, y_test):.3f}"
    )
    temperature = fit_temperature(cal_probs, y_cal)
    scaled_probs = temperature_scale(test_probs, temperature)
    print(
        f"temperature scaling: T {temperature:.3f}, "
        f"ece {expected_calibration_error(test_probs, y_test):.3f} -> "
        f"{expected_calibration_error(scaled_probs, y_test):.3f}"
    )
    class_temps = fit_class_temperatures(cal_probs, y_cal)
    class_scaled = class_temperature_scale(test_probs, class_temps)
    print(
        "class temperatures: T "
        + " ".join(f"{t:.3f}" for t in class_temps)
        + f", ece {expected_calibration_error(test_probs, y_test):.3f} -> "
        f"{expected_calibration_error(class_scaled, y_test):.3f}"
    )
    q = conformal_quantile(lac_scores(cal_probs, y_cal), alpha=0.1)
    sets = conformal_prediction_sets(test_probs, q)
    coverage = sets[np.arange(y_test.size), y_test].mean()
    print(
        f"conformal 90% sets: coverage {coverage:.3f}, "
        f"mean size {sets.sum(axis=1).mean():.2f}"
    )

    X, y = make_regression(n_samples=4000, n_features=5, noise=15.0, random_state=0)
    X_fit, X_rest, y_fit, y_rest = train_test_split(X, y, test_size=0.5, random_state=0)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=0
    )
    reg = GradientBoostingRegressor(random_state=0).fit(X_fit, y_fit)
    q = conformal_quantile(
        absolute_residual_scores(y_cal, reg.predict(X_cal)), alpha=0.1
    )
    lower, upper = conformal_interval(reg.predict(X_test), q)
    coverage = interval_coverage(y_test, lower, upper)
    print(
        f"conformal 90% intervals: coverage {coverage:.3f}, "
        f"mean width {np.mean(upper - lower):.2f}"
    )


if __name__ == "__main__":
    main()
