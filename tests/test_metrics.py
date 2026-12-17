"""Tests for accuracy, bootstrap CI, McNemar exact test, ECE, Brier, AUROC."""

import math

from med_vernier.metrics import (
    adaptive_ece,
    apply_platt_scaling,
    aurc_and_eaurc,
    auroc_confidence,
    bootstrap_ci,
    brier_score_binary,
    brier_skill_score,
    expected_calibration_error,
    fit_platt_scaling,
    fit_temperature_scaling,
    holm_bonferroni,
    macro_summarize,
    mcnemar_exact_pvalue,
    paired_bootstrap_pvalue,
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
    assert math.isclose(summary["conf_rate"], 0.75)
    assert summary["auroc"] == 1.0
    assert summary["ada_ece"] is not None
    assert summary["aurc"] is not None
    assert summary["e_aurc"] == 0.0
    assert summary["brier_skill_score"] is not None
    assert summary["mean_conf_correct"] > summary["mean_conf_wrong"]

    # Missing-confidence imputation uses default_chance (e.g. 0.25 for 4-way MCQ)
    summary_mcq = summarize_predictions(records, seed=42, default_chance=0.25)
    # Record 4 is wrong, so imputing 0.25 vs 0.5 strictly reduces Brier score
    assert summary_mcq["brier"] < summary["brier"]


def test_adaptive_ece_aurc_and_brier_skill_score() -> None:
    # Adaptive ECE: perfect vs maximally miscalibrated
    assert math.isclose(
        adaptive_ece([0.5, 0.5, 1.0, 1.0], [True, False, True, True], n_bins=2),
        0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        adaptive_ece([1.0, 1.0, 1.0], [False, False, False], n_bins=15),
        1.0,
        abs_tol=1e-9,
    )

    # AURC & E-AURC: perfect ranking -> E-AURC == 0.0
    confs = [0.95, 0.90, 0.85, 0.30, 0.20]
    ys = [True, True, True, False, False]
    aurc_perf, eaurc_perf = aurc_and_eaurc(confs, ys)
    assert math.isclose(eaurc_perf, 0.0, abs_tol=1e-9)
    # Inverted ranking has strictly larger AURC and positive E-AURC
    aurc_bad, eaurc_bad = aurc_and_eaurc(list(reversed(confs)), ys)
    assert aurc_bad > aurc_perf
    assert eaurc_bad > 0.0

    # Order invariance under tied confidences
    aurc_t1, _ = aurc_and_eaurc([0.5, 0.5, 0.5, 0.5], [True, True, False, False])
    aurc_t2, _ = aurc_and_eaurc([0.5, 0.5, 0.5, 0.5], [False, False, True, True])
    assert math.isclose(aurc_t1, aurc_t2, abs_tol=1e-9)

    # Brier Skill Score: perfect = 1.0, base-rate = 0.0, all-same y = None
    bss_perf = brier_skill_score([1.0, 0.0], [True, False])
    bss_base = brier_skill_score([0.5, 0.5], [True, False])
    assert bss_perf is not None and math.isclose(bss_perf, 1.0)
    assert bss_base is not None and math.isclose(bss_base, 0.0)
    assert brier_skill_score([0.8, 0.9], [True, True]) is None


def test_paired_bootstrap_holm_and_macro_summarize() -> None:
    assert paired_bootstrap_pvalue([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]) == 1.0
    p_sig = paired_bootstrap_pvalue([1.0] * 20, [0.0] * 20, n_resamples=1000, seed=42)
    assert p_sig < 0.01

    adj = holm_bonferroni({"ds_a": 0.01, "ds_b": 0.04, "ds_c": 0.03})
    assert math.isclose(adj["ds_a"], 0.03, abs_tol=1e-9)
    assert math.isclose(adj["ds_c"], 0.06, abs_tol=1e-9)
    assert math.isclose(adj["ds_b"], 0.06, abs_tol=1e-9)

    macro = macro_summarize(
        {
            "small_ds": {"n": 10, "accuracy": 0.80, "ada_ece": 0.04, "brier": 0.12, "auroc": 0.90, "aurc": 0.05},
            "large_ds": {"n": 1000, "accuracy": 0.60, "ada_ece": 0.10, "brier": 0.24, "auroc": 0.70, "aurc": 0.15},
        }
    )
    assert macro["n_datasets"] == 2
    assert macro["total_n"] == 1010
    assert math.isclose(macro["accuracy"], 0.70, abs_tol=1e-6)
    assert math.isclose(macro["ada_ece"], 0.07, abs_tol=1e-6)
    assert math.isclose(macro["aurc"], 0.10, abs_tol=1e-6)


def test_platt_and_temperature_scaling_reduce_overconfidence() -> None:
    # Overconfident model: predicts 0.95 on 70% accurate easy items and 0.80 on 40% hard items
    confs = [0.95] * 20 + [0.80] * 20
    ys = ([True] * 14 + [False] * 6) + ([True] * 8 + [False] * 12)

    raw_brier = sum(brier_score_binary(p, y) for p, y in zip(confs, ys)) / len(ys)

    a, b = fit_platt_scaling(confs, ys)
    cal_platt = apply_platt_scaling(confs, a, b)
    platt_brier = sum(brier_score_binary(p, y) for p, y in zip(cal_platt, ys)) / len(ys)
    assert platt_brier < raw_brier

    temp = fit_temperature_scaling(confs, ys)
    assert temp > 1.0  # softens overconfident logits
    cal_temp = apply_platt_scaling(confs, 1.0 / temp, 0.0)
    temp_brier = sum(brier_score_binary(p, y) for p, y in zip(cal_temp, ys)) / len(ys)
    assert temp_brier < raw_brier


def test_adaptive_ece_and_selective_accuracy_tie_order_invariance() -> None:
    import random

    # Analytical selective_accuracy across a tie boundary:
    # 2 items at 0.90 (both correct), 4 items at 0.65 (1 correct, 3 wrong), 2 items at 0.30 (both wrong).
    # At coverage=0.5 (k=4 of 8): takes both 0.90 items (2 correct) + 2 of 4 tied 0.65 items (expected 2 * 1/4 = 0.5)
    # -> exact expected selective accuracy = 2.5 / 4 = 0.625 regardless of input order.
    confs = [0.90, 0.90, 0.65, 0.65, 0.65, 0.65, 0.30, 0.30]
    ys = [True, True, True, False, False, False, False, False]

    base_sel = selective_accuracy(confs, ys, coverage=0.5)
    assert math.isclose(base_sel, 0.625, abs_tol=1e-12)

    # All-tied confidences: AdaECE == |mean(y) - p| and selective_accuracy == mean(y)
    tied_confs = [0.65] * 20
    tied_ys = [True] * 13 + [False] * 7
    assert math.isclose(adaptive_ece(tied_confs, tied_ys, n_bins=15), abs(13 / 20 - 0.65), abs_tol=1e-12)
    assert math.isclose(selective_accuracy(tied_confs, tied_ys, coverage=0.8), 13 / 20, abs_tol=1e-12)

    # Heavy discrete ties (like Arm 4): strict permutation invariance across 30 random shuffles
    heavy_confs = [0.75] * 12 + [0.65] * 50 + [0.55] * 20 + [0.45] * 8
    heavy_ys = (
        [True] * 10 + [False] * 2
        + [True] * 31 + [False] * 19
        + [True] * 9 + [False] * 11
        + [True] * 2 + [False] * 6
    )
    ref_ada = adaptive_ece(heavy_confs, heavy_ys, n_bins=15)
    ref_sel = selective_accuracy(heavy_confs, heavy_ys, coverage=0.8)
    ref_aurc, _ = aurc_and_eaurc(heavy_confs, heavy_ys)

    rng = random.Random(12345)
    idxs = list(range(len(heavy_confs)))
    for _ in range(30):
        rng.shuffle(idxs)
        p_confs = [heavy_confs[i] for i in idxs]
        p_ys = [heavy_ys[i] for i in idxs]
        assert math.isclose(adaptive_ece(p_confs, p_ys, n_bins=15), ref_ada, abs_tol=1e-12)
        assert math.isclose(selective_accuracy(p_confs, p_ys, coverage=0.8), ref_sel, abs_tol=1e-12)
        assert math.isclose(aurc_and_eaurc(p_confs, p_ys)[0], ref_aurc, abs_tol=1e-12)
