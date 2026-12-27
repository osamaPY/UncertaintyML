"""Build the self-contained UncertaintyML report.

Run from the repo root:

    python reports/build_report.py

The output is deterministic for the fixed seeds, has no external assets, and is
written to ``docs/index.html``.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split

from uncertaintyml import (
    absolute_residual_scores,
    brier_score,
    conformal_interval,
    conformal_prediction_sets,
    conformal_quantile,
    expected_calibration_error,
    fit_temperature,
    interval_coverage,
    lac_scores,
    maximum_calibration_error,
    reliability_bins,
    temperature_scale,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"
SEED = 0
TARGET_COVERAGES = (0.80, 0.90, 0.95, 0.98, 0.99)
FEATURE_SHIFT = 3.0
SERIES_COLORS = ("#1f6f8b", "#d17a22", "#4f7d46")
COVERAGE_X_MIN = 0.75
COVERAGE_Y_MIN = 0.60


@dataclass(frozen=True)
class CalibrationScores:
    ece: float
    mce: float
    brier: float


@dataclass(frozen=True)
class CoverageCurves:
    interval_coverage: tuple[float, ...]
    interval_width: tuple[float, ...]
    shifted_coverage: tuple[float, ...]
    set_coverage: tuple[float, ...]
    set_size: tuple[float, ...]


@dataclass(frozen=True)
class ClassificationExperiment:
    temperature: float
    before_bins: list
    after_bins: list
    before_scores: CalibrationScores
    after_scores: CalibrationScores
    set_coverage: tuple[float, ...]
    set_size: tuple[float, ...]


@dataclass(frozen=True)
class RegressionExperiment:
    interval_coverage: tuple[float, ...]
    interval_width: tuple[float, ...]
    shifted_coverage: tuple[float, ...]


def _calibration_scores(probs, labels):
    return CalibrationScores(
        ece=expected_calibration_error(probs, labels),
        mce=maximum_calibration_error(probs, labels),
        brier=brier_score(probs, labels),
    )


def run_classification_experiment():
    features, labels = make_classification(
        n_samples=6000,
        n_features=8,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        random_state=SEED,
    )
    x_fit, x_rest, y_fit, y_rest = train_test_split(
        features, labels, test_size=0.5, random_state=SEED
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=SEED
    )
    model = RandomForestClassifier(
        n_estimators=50, min_samples_leaf=5, random_state=SEED
    )
    model.fit(x_fit, y_fit)
    cal_probs = model.predict_proba(x_cal)
    test_probs = model.predict_proba(x_test)
    temperature = fit_temperature(cal_probs, y_cal)
    scaled = temperature_scale(test_probs, temperature)
    set_coverages = []
    set_sizes = []
    for target in TARGET_COVERAGES:
        q = conformal_quantile(lac_scores(cal_probs, y_cal), alpha=1.0 - target)
        sets = conformal_prediction_sets(test_probs, q)
        set_coverages.append(
            float(sets[np.arange(y_test.size), y_test].mean())
        )
        set_sizes.append(float(sets.sum(axis=1).mean()))
    return ClassificationExperiment(
        temperature=temperature,
        before_bins=reliability_bins(test_probs, y_test),
        after_bins=reliability_bins(scaled, y_test),
        before_scores=_calibration_scores(test_probs, y_test),
        after_scores=_calibration_scores(scaled, y_test),
        set_coverage=tuple(set_coverages),
        set_size=tuple(set_sizes),
    )


def run_regression_experiment():
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(4000, 3))
    noise = rng.normal(scale=1.0, size=features.shape[0])
    targets = 3.0 * features[:, 0] + 2.0 * features[:, 1] - features[:, 2] + noise
    x_fit, x_rest, y_fit, y_rest = train_test_split(
        features, targets, test_size=0.5, random_state=SEED
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=SEED
    )
    model = GradientBoostingRegressor(random_state=SEED)
    model.fit(x_fit, y_fit)
    cal_scores = absolute_residual_scores(y_cal, model.predict(x_cal))
    x_shift = x_test.copy()
    x_shift[:, 0] += FEATURE_SHIFT
    y_shift = (
        3.0 * x_shift[:, 0]
        + 2.0 * x_shift[:, 1]
        - x_shift[:, 2]
        + rng.normal(scale=1.0, size=x_shift.shape[0])
    )
    base_pred = model.predict(x_test)
    shift_pred = model.predict(x_shift)
    coverages = []
    widths = []
    shifted_coverages = []
    for target in TARGET_COVERAGES:
        q = conformal_quantile(cal_scores, alpha=1.0 - target)
        lower, upper = conformal_interval(base_pred, q)
        coverages.append(interval_coverage(y_test, lower, upper))
        widths.append(float(np.mean(upper - lower)))
        lower, upper = conformal_interval(shift_pred, q)
        shifted_coverages.append(interval_coverage(y_shift, lower, upper))
    return RegressionExperiment(
        interval_coverage=tuple(coverages),
        interval_width=tuple(widths),
        shifted_coverage=tuple(shifted_coverages),
    )


def _map(value, low, high, pixel_low, pixel_high):
    return pixel_low + (value - low) / (high - low) * (pixel_high - pixel_low)


def _reliability_chart(before, after, aria_label):
    width, height = 420, 360
    left, right, top, bottom = 50, 20, 15, 45
    x0, x1 = left, width - right
    y0, y1 = height - bottom, top

    def px(value):
        return _map(value, 0.0, 1.0, x0, x1)

    def py(value):
        return _map(value, 0.0, 1.0, y0, y1)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(aria_label)}">',
        f'<line class="axis" x1="{px(0):.1f}" y1="{py(0):.1f}" '
        f'x2="{px(1):.1f}" y2="{py(0):.1f}"/>',
        f'<line class="axis" x1="{px(0):.1f}" y1="{py(0):.1f}" '
        f'x2="{px(0):.1f}" y2="{py(1):.1f}"/>',
        f'<line class="diag" x1="{px(0):.1f}" y1="{py(0):.1f}" '
        f'x2="{px(1):.1f}" y2="{py(1):.1f}"/>',
    ]
    for tick in (0.0, 0.5, 1.0):
        parts.append(
            f'<text class="tick" x="{px(tick):.1f}" y="{y0 + 18:.1f}" '
            f'text-anchor="middle">{tick:.1f}</text>'
        )
        parts.append(
            f'<text class="tick" x="{x0 - 8:.1f}" y="{py(tick) + 4:.1f}" '
            f'text-anchor="end">{tick:.1f}</text>'
        )
    for bins, color, marker, offset in (
        (before, SERIES_COLORS[0], "circle", -2.5),
        (after, SERIES_COLORS[1], "square", 2.5),
    ):
        points = [
            (bin_.confidence, bin_.accuracy) for bin_ in bins if bin_.count > 0
        ]
        polyline = " ".join(
            f"{px(conf):.1f},{py(acc):.1f}" for conf, acc in points
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.5" '
            f'points="{polyline}"/>'
        )
        for conf, acc in points:
            x = px(conf) + offset
            y = py(acc) + offset
            if marker == "circle":
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>'
                )
            else:
                parts.append(
                    f'<rect x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" '
                    f'height="7" fill="{color}"/>'
                )
    parts.append(
        f'<text class="label" x="{(x0 + x1) / 2:.1f}" y="{height - 8}" '
        f'text-anchor="middle">mean confidence in bin</text>'
    )
    parts.append(
        f'<text class="label" x="14" y="{(y0 + y1) / 2:.1f}" '
        f'text-anchor="middle" transform="rotate(-90 14 {(y0 + y1) / 2:.1f})">'
        f'accuracy</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _coverage_chart(curves, aria_label):
    for name, values in curves:
        if len(values) != len(TARGET_COVERAGES):
            raise ValueError(f"curve {name!r} does not match target coverages")
    width, height = 460, 380
    left, right, top, bottom = 55, 20, 15, 45
    x0, x1 = left, width - right
    y0, y1 = height - bottom, top

    def px(value):
        return _map(value, COVERAGE_X_MIN, 1.0, x0, x1)

    def py(value):
        return _map(value, COVERAGE_Y_MIN, 1.0, y0, y1)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(aria_label)}">',
        f'<line class="axis" x1="{px(COVERAGE_X_MIN):.1f}" y1="{py(COVERAGE_Y_MIN):.1f}" '
        f'x2="{px(1.0):.1f}" y2="{py(COVERAGE_Y_MIN):.1f}"/>',
        f'<line class="axis" x1="{px(COVERAGE_X_MIN):.1f}" y1="{py(COVERAGE_Y_MIN):.1f}" '
        f'x2="{px(COVERAGE_X_MIN):.1f}" y2="{py(1.0):.1f}"/>',
        f'<line class="diag" x1="{px(COVERAGE_X_MIN):.1f}" '
        f'y1="{py(COVERAGE_X_MIN):.1f}" x2="{px(1.0):.1f}" y2="{py(1.0):.1f}"/>',
    ]
    for tick in (0.8, 0.9, 1.0):
        parts.append(
            f'<text class="tick" x="{px(tick):.1f}" y="{y0 + 18:.1f}" '
            f'text-anchor="middle">{tick:.1f}</text>'
        )
    for tick in (0.6, 0.7, 0.8, 0.9, 1.0):
        parts.append(
            f'<text class="tick" x="{x0 - 8:.1f}" y="{py(tick) + 4:.1f}" '
            f'text-anchor="end">{tick:.1f}</text>'
        )
    for index, (name, values) in enumerate(curves):
        color = SERIES_COLORS[index]
        polyline = " ".join(
            f"{px(target):.1f},{py(coverage):.1f}"
            for target, coverage in zip(TARGET_COVERAGES, values)
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.5" '
            f'points="{polyline}"><title>{html.escape(name)}</title></polyline>'
        )
        for target, coverage in zip(TARGET_COVERAGES, values):
            parts.append(
                f'<circle cx="{px(target):.1f}" cy="{py(coverage):.1f}" '
                f'r="3.5" fill="{color}"/>'
            )
    parts.append(
        f'<text class="label" x="{(x0 + x1) / 2:.1f}" y="{height - 8}" '
        f'text-anchor="middle">target coverage</text>'
    )
    parts.append(
        f'<text class="label" x="14" y="{(y0 + y1) / 2:.1f}" '
        f'text-anchor="middle" transform="rotate(-90 14 {(y0 + y1) / 2:.1f})">'
        f'empirical coverage</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _table(headers, rows):
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f"<table>\n<thead><tr>{head}</tr></thead>\n<tbody>\n{body}\n</tbody>\n"
        "</table>"
    )


def render_report():
    classification = run_classification_experiment()
    regression = run_regression_experiment()

    calibration_rows = [
        (
            "random forest",
            "1.000",
            f"{classification.before_scores.ece:.3f}",
            f"{classification.before_scores.mce:.3f}",
            f"{classification.before_scores.brier:.3f}",
        ),
        (
            "temperature scaled",
            f"{classification.temperature:.3f}",
            f"{classification.after_scores.ece:.3f}",
            f"{classification.after_scores.mce:.3f}",
            f"{classification.after_scores.brier:.3f}",
        ),
    ]
    coverage_rows = [
        (
            f"{target:.2f}",
            f"{coverage:.3f}",
            f"{width:.2f}",
            f"{set_coverage:.3f}",
            f"{set_size:.2f}",
        )
        for target, coverage, width, set_coverage, set_size in zip(
            TARGET_COVERAGES,
            regression.interval_coverage,
            regression.interval_width,
            classification.set_coverage,
            classification.set_size,
        )
    ]
    shift_rows = [
        (f"{target:.2f}", f"{base:.3f}", f"{shifted:.3f}")
        for target, base, shifted in zip(
            TARGET_COVERAGES,
            regression.interval_coverage,
            regression.shifted_coverage,
        )
    ]

    reliability_svg = _reliability_chart(
        classification.before_bins,
        classification.after_bins,
        "reliability diagram before and after temperature scaling",
    )
    coverage_svg = _coverage_chart(
        [
            ("regression intervals", regression.interval_coverage),
            ("classification sets", classification.set_coverage),
            ("regression intervals, feature shift", regression.shifted_coverage),
        ],
        "empirical coverage against target coverage",
    )

    mid = len(TARGET_COVERAGES) // 2
    target = TARGET_COVERAGES[mid]
    base_mid = regression.interval_coverage[mid]
    shift_mid = regression.shifted_coverage[mid]
    base_high = regression.interval_coverage[-1]
    shift_high = regression.shifted_coverage[-1]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UncertaintyML report</title>
<style>
body {{ max-width: 760px; margin: 2rem auto; padding: 0 1rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5; color: #111; background: #fff; }}
h1 {{ font-size: 1.6rem; font-weight: 600; }}
h2 {{ font-size: 1.2rem; font-weight: 600; margin-top: 2rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; font-size: 0.95rem; }}
th, td {{ border: 1px solid #bbb; padding: 0.3rem 0.6rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
figure {{ margin: 1.5rem 0; }}
figcaption {{ font-size: 0.9rem; color: #333; }}
svg {{ display: block; max-width: 100%; height: auto; }}
.axis {{ stroke: #111; stroke-width: 1; }}
.diag {{ stroke: #777; stroke-width: 1; stroke-dasharray: 4 4; }}
.tick, .label {{ font-size: 11px; fill: #111; }}
</style>
</head>
<body>
<h1>UncertaintyML report</h1>
<p>This page checks the library on fixed synthetic problems: reliability of
random forest probabilities before and after temperature scaling, split
conformal interval and set coverage, and what happens to coverage when the test
distribution is shifted away from calibration. The numbers are deterministic
for the fixed seeds; regenerate the page with
<code>python reports/build_report.py</code>.</p>

<h2>Calibration</h2>
<p>A random forest with at least five samples per leaf is underconfident on
this three-class problem: in most bins the observed accuracy is above the mean
confidence. Temperature scaling fits one scalar on a calibration split
(T = {classification.temperature:.3f}) and sharpens the probabilities. It
reduces ECE from {classification.before_scores.ece:.3f} to
{classification.after_scores.ece:.3f} and the Brier score from
{classification.before_scores.brier:.3f} to
{classification.after_scores.brier:.3f}, while MCE moves from
{classification.before_scores.mce:.3f} to
{classification.after_scores.mce:.3f}. That is expected: the fit minimizes
negative log-likelihood, not the worst-bin gap.</p>
<figure>
{reliability_svg}
<figcaption>Top-label reliability diagram on the held-out split. Circles are
before temperature scaling, squares are after; the dashed diagonal is perfect
calibration. Bins are equal width over [0, 1].</figcaption>
</figure>
{_table(("variant", "T", "ECE", "MCE", "Brier"), calibration_rows)}

<h2>Conformal coverage</h2>
<p>Both conformal constructions are fit on a separate calibration split and
evaluated on a held-out test split of 1500 points. On exchangeable data the
empirical coverage stays close to the target, which is the finite-sample
guarantee the conformal quantile uses.</p>
<figure>
{coverage_svg}
<figcaption>Empirical coverage against target coverage on the held-out split.
Blue is regression intervals, orange is classification prediction sets, green
is regression intervals after shifting the first test feature by
+{FEATURE_SHIFT:.1f}. The dashed diagonal is exact coverage.</figcaption>
</figure>
{_table(("target coverage", "interval coverage", "mean interval width", "set coverage", "mean set size"), coverage_rows)}

<h2>Feature shift</h2>
<p>For the shift experiment the test features are drawn from the same
regression as the calibration data, then the first feature gets a constant
offset of +{FEATURE_SHIFT:.1f}. Many shifted test points fall outside the
range the trees were trained on, and trees cannot extrapolate: residuals grow
while the calibration quantile stays the same. At target coverage
{target:.2f} the interval coverage drops from {base_mid:.3f} to
{shift_mid:.3f}, and at {TARGET_COVERAGES[-1]:.2f} from {base_high:.3f} to
{shift_high:.3f}. Split conformal coverage depends on calibration and test
points being exchangeable; this experiment breaks that assumption on purpose.</p>
{_table(("target coverage", "interval coverage", "shifted coverage"), shift_rows)}

<h2>Notes</h2>
<ul>
<li>The datasets, splits and hyperparameters are fixed; each experiment is one
split, not a repeated-study estimate of variance.</li>
<li>Reliability bins use the top label only, and temperature scaling is one
global scalar for all classes.</li>
<li>The report does not cover weighted or adaptive conformal methods that try
to handle distribution shift.</li>
</ul>
</body>
</html>
"""


def build_report(output=DEFAULT_OUTPUT):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(), encoding="utf-8")
    return path


def main():
    path = build_report()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
