# UncertaintyML

Live report: <https://osamapy.github.io/UncertaintyML/>

Small Python library for checking whether classifier probabilities are
calibrated and for building split conformal prediction intervals and sets.
The math is written out in the docstrings and checked by the tests.

## What is in it

- `calibration.py`: top-label reliability bins, expected calibration error
  (ECE), maximum calibration error (MCE), multiclass Brier score, and
  temperature scaling (one scalar or one temperature per class).
- `conformal.py`: split conformal quantile for absolute residuals, regression
  intervals, LAC nonconformity scores, classification prediction sets, and
  interval coverage.

## Install

Requires Python 3.10+ and NumPy.

Install the tagged release from GitHub:

```powershell
pip install "uncertaintyml @ git+https://github.com/osamaPY/UncertaintyML.git@v0.2.0"
```

For development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python examples/demo.py
```

## Example

Calibration metrics take an `(n_samples, n_classes)` probability array and
integer class labels:

```python
import numpy as np
from uncertaintyml import expected_calibration_error, reliability_bins

probs = np.array([[0.8, 0.2], [0.4, 0.6]])
labels = np.array([0, 1])

print(expected_calibration_error(probs, labels))  # 0.3
for b in reliability_bins(probs, labels):
    if b.count:
        print(b.lower, b.upper, b.count, b.confidence, b.accuracy)
```

Conformal prediction uses a calibration split that the model never saw:

```python
from uncertaintyml import (
    absolute_residual_scores,
    conformal_interval,
    conformal_quantile,
    interval_coverage,
)

q = conformal_quantile(absolute_residual_scores(y_cal, pred_cal), alpha=0.1)
lower, upper = conformal_interval(pred_test, q)
print(interval_coverage(y_test, lower, upper))
```

`examples/demo.py` runs both parts on synthetic data with scikit-learn models.
Output on the fixed seeds:

```text
classification: ece 0.019, mce 0.045, brier 0.369
temperature scaling: T 1.036, ece 0.019 -> 0.023
class temperatures: T 1.104 0.952 1.041, ece 0.019 -> 0.017
conformal 90% sets: coverage 0.893, mean size 1.52
conformal 90% intervals: coverage 0.902, mean width 97.35
```

Temperature scaling fits one scalar on a calibration split by minimizing
negative log-likelihood and rescales probabilities as
`p_i^(1/T) / sum_j p_j^(1/T)`. On the demo the logistic regression model is
already close to calibrated, so scaling moves test ECE slightly up instead of
down.

## Report

`docs/index.html` shows a reliability diagram before and after temperature
scaling for a random forest (ECE 0.078 -> 0.037, MCE 0.116 -> 0.233),
conformal coverage against the target level for regression intervals and
classification sets, and a feature-shift experiment where interval coverage at
a 0.95 target drops from 0.946 to 0.731. The shift example breaks the
exchangeability assumption on purpose.

Regenerate it with:

```powershell
python reports/build_report.py
```

Each experiment is one fixed synthetic split, not a repeated-study estimate.

## Method notes

- Reliability bins are equal-width over `[0, 1]`. A bin is `[lower, upper)`
  except the last one, which includes 1.0. The predicted class is the argmax
  (lowest index on ties) and its probability is the confidence.
- ECE weights each non-empty bin's `|accuracy - confidence|` gap by its share
  of samples. MCE is the largest gap over the non-empty bins.
- The Brier score is the multiclass form
  `mean(sum_k (p_k - y_k)^2)`, which is twice the single-probability binary
  Brier score.
- Temperature scaling keeps zero probabilities at zero and preserves the
  predicted class. `fit_temperature` searches `T` in `[0.05, 20]` (loss is
  convex in `1/T`) and rejects rows where the true class probability is zero.
- `class_temperature_scale` applies one temperature per class to
  log-probabilities, `softmax_k(log(p_ik) / T_k)`. Equal temperatures reduce to
  `temperature_scale`. `fit_class_temperatures` searches every `T_k` in
  `[0.05, 20]` with damped Newton steps in `1/T`; it starts from the scalar
  optimum, so its training loss is never worse than `fit_temperature`.
- The split conformal quantile is the `ceil((n + 1) * (1 - alpha))`-th
  smallest calibration score. If that rank exceeds `n`, it returns `inf` so
  the interval or set covers every label. The finite-sample guarantee assumes
  calibration and test points are exchangeable.
- LAC scores are `1 - p(true class)` and prediction sets include each class
  with `1 - p <= q`. Sets can be empty when the threshold is small.

## Tests

```powershell
pytest
```

The suite checks probability and label validation, reliability bin
boundaries, manual ECE/MCE/Brier calculations, conformal quantile ranks and
floating-point edge cases, interval and set construction, input validation,
and seeded exchangeable coverage checks for intervals and prediction sets.
`tests/test_temperature.py` covers both scaling formulas, temperature recovery
on synthetic data, bounds, and validation. `tests/test_report.py` checks the
report experiments and the self-contained HTML output.

## Limitations

- Calibration metrics only look at the top label. Class temperatures rescale
  log-probabilities per class; there are no vector-scaling or Dirichlet
  methods on raw logits yet.
- Split conformal only. No cross-conformal, conformalized quantile regression,
  or adaptive sets, and no PyTorch models in the demo.
- The report's distribution-shift experiment is one synthetic feature shift;
  there are no weighted or adaptive conformal methods for shift.
