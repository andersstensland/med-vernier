"""Tests for accuracy, bootstrap CI, McNemar exact test, ECE, Brier, AUROC."""

import math

from med_vernier.metrics import (
    auroc_confidence,
    bootstrap_ci,
    brier_score_binary,
    expected_calibration_error,
    mcnemar_exact_pvalue,
    selective_accuracy,
    summarize_predictions,
)
from med_vernier.schema import PredictionRecord


def test_brier_and_ece_extremes() -> None:
    assert brier_score_binary(1.0, True) == 0.0
    assert brier_score_binary(1.0, False) == 1.0
    assert math.isclose(brier_score_binary(0.5, True), 0.25)

    # Perfectly calibrated: 50% right at 0.5 confidence, 100% right at 1.0 confidence
    ece_perf = expected_calibration_error(
        [0.5, 0.5, 1.0, 1.0], [True, False, True, True], n_bins=10
    )
    assert math.isclose(ece_perf, 0.0, abs_tol=1e-9)

    # Maximally miscalibrated: 1.0 confidence on all wrong
    ece_bad = expected_calibration_error([1.0, 1.0], [False, False], n_bins=10)
    assert math.isclose(ece_bad, 1.0, abs_tol=1e-9)


def test_auroc_and_selective_accuracy() -> None:
    # Perfect discrimination: all correct have higher confidence than all wrong
    confs = [0.95, 0.90, 0.85, 0.30, 0.20]
    ys = [True, True, True, False, False]
    assert math.isclose(auroc_confidence(confs, ys) or 0.0, 1.0)
    assert math.isclose(selective_accuracy(confs, ys, coverage=0.6), 1.0)
    assert auroc_confidence([0.8, 0.9], [True, True]) is None


def test_mcnemar_exact_pvalue_analytical() -> None:
    # 0 discordant -> p = 1.0
    assert mcnemar_exact_pvalue([1, 0, 1], [1, 0, 1]) == 1.0

    # b=0, c=10 discordant -> exact two-sided p = 2 * (0.5 ** 10) = 2 / 1024
    p = mcnemar_exact_pvalue([0] * 10, [1] * 10)
    assert math.isclose(p, 2.0 / 1024.0, abs_tol=1e-12)


def test_bootstrap_ci_and_summarize_predictions() -> None:
    mean, lo, hi = bootstrap_ci([1.0, 1.0, 0.0, 1.0, 0.0], seed=42)
    assert 0.0 <= lo <= mean <= hi <= 1.0

    records = [
        PredictionRecord("1", "vqa_rad_test", "yes", "yes", 0.9, "", True, True, True),
        PredictionRecord("2", "vqa_rad_test", "no", "no", 0.8, "", True, True, True),
        PredictionRecord("3", "vqa_rad_test", "yes", "no", 0.2, "", False, True, True),
        PredictionRecord("4", "vqa_rad_test", "no", None, None, "", False, False, False),
    ]
    summary = summarize_predictions(records, seed=42)
    assert summary["n"] == 4
    assert math.isclose(summary["accuracy"], 0.5)
    assert math.isclose(summary["parse_rate"], 0.75)
    assert summary["n_with_confidence"] == 3
    assert summary["auroc"] == 1.0
    assert summary["mean_conf_correct"] > summary["mean_conf_wrong"]
