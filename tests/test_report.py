import re
from pathlib import Path

import pytest

from reports.build_report import (
    TARGET_COVERAGES,
    _coverage_chart,
    build_report,
    run_classification_experiment,
    run_regression_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_classification_experiment_improves_calibration_and_covers():
    result = run_classification_experiment()

    assert 0.0 < result.temperature < 1.0
    assert result.after_scores.ece < result.before_scores.ece
    assert len(result.set_coverage) == len(TARGET_COVERAGES)
    for target, coverage, size in zip(
        TARGET_COVERAGES, result.set_coverage, result.set_size
    ):
        assert abs(coverage - target) < 0.05
        assert 0.5 <= size <= 3.0
    for bins in (result.before_bins, result.after_bins):
        assert all(0.0 <= b.confidence <= 1.0 for b in bins if b.count)
        assert all(0.0 <= b.accuracy <= 1.0 for b in bins if b.count)


def test_regression_experiment_matches_nominal_and_drops_under_shift():
    result = run_regression_experiment()

    assert len(result.interval_coverage) == len(TARGET_COVERAGES)
    for target, base, width, shifted in zip(
        TARGET_COVERAGES,
        result.interval_coverage,
        result.interval_width,
        result.shifted_coverage,
    ):
        assert base >= target - 0.05
        assert width > 0.0
        assert shifted < base


def test_coverage_chart_rejects_mismatched_curve():
    with pytest.raises(ValueError, match="does not match"):
        _coverage_chart([("bad", (0.9,))], "coverage")


def _table_headers(text):
    return re.findall(r"<thead>(.*?)</thead>", text, re.DOTALL)


def test_build_report_writes_self_contained_report(generated_report):
    assert generated_report.startswith("<!doctype html>")
    assert "UncertaintyML report" in generated_report
    for heading in ("Calibration", "Conformal coverage", "Feature shift", "Notes"):
        assert f"<h2>{heading}</h2>" in generated_report
    assert generated_report.count("<svg ") == 2
    assert generated_report.count("<polyline ") == 5
    assert generated_report.count("<table>") == 3
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in generated_report
    assert re.search(
        r"\b(?:nan|inf|infinity)\b", generated_report, re.IGNORECASE
    ) is None


def test_committed_report_matches_structure(generated_report):
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")

    assert committed.startswith("<!doctype html>")
    assert committed.count("<svg ") == generated_report.count("<svg ")
    assert committed.count("<polyline ") == generated_report.count("<polyline ")
    assert committed.count("<table>") == generated_report.count("<table>")
    assert _table_headers(committed) == _table_headers(generated_report)
    assert re.findall(r"<h2>(.*?)</h2>", committed) == re.findall(
        r"<h2>(.*?)</h2>", generated_report
    )
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in committed
