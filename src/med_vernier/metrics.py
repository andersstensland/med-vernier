"""Accuracy, statistical significance, and calibration metrics (pure Python + numpy)."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from .schema import PredictionRecord


def brier_score_binary(confidence: float, correct: bool | int) -> float:
    """Binary Brier score (p - y)^2 in [0, 1]; 0 is perfect."""
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"confidence must be in [0, 1], got {confidence}")
    y = 1.0 if bool(correct) else 0.0
    return (confidence - y) ** 2


def expected_calibration_error(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
    n_bins: int = 10,
) -> float:
    """Standard equal-width binned Expected Calibration Error (ECE) in [0, 1]."""
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    n = len(confidences)
    if n == 0:
        return 0.0

    confs = np.asarray(confidences, dtype=np.float64)
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)
    if np.any(confs < 0.0) or np.any(confs > 1.0):
        raise ValueError("all confidences must lie in [0, 1]")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(ys[mask]))
        bin_conf = float(np.mean(confs[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def auroc_confidence(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
) -> Optional[float]:
    """AUROC of confidence predicting correctness via Mann-Whitney U with tie handling.

    Returns None if all predictions are correct or all are wrong.
    """
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    ys = [1 if bool(c) else 0 for c in corrects]
    n_pos = sum(ys)
    n_neg = len(ys) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    # Average-rank Mann-Whitney U
    order = sorted(range(len(confidences)), key=lambda idx: confidences[idx])
    ranks = [0.0] * len(confidences)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and confidences[order[j + 1]] == confidences[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    rank_sum_pos = sum(ranks[idx] for idx, y in enumerate(ys) if y == 1)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def selective_accuracy(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
    coverage: float = 0.8,
) -> float:
    """Accuracy on the top ``coverage`` fraction most confident predictions."""
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    n = len(confidences)
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(n * coverage)))
    top_idx = sorted(range(n), key=lambda idx: confidences[idx], reverse=True)[:k]
    return float(sum(1 for idx in top_idx if bool(corrects[idx])) / k)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via seeded percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def mcnemar_exact_pvalue(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> float:
    """Exact two-sided binomial McNemar test on discordant pairs (zero scipy dep)."""
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have equal length")
    b = sum(1 for a, c in zip(correct_a, correct_b) if bool(a) and not bool(c))
    c = sum(1 for a, d in zip(correct_a, correct_b) if not bool(a) and bool(d))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial p-value for Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def summarize_predictions(
    records: Sequence[PredictionRecord],
    seed: int = 42,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Aggregate accuracy, parse/format rates, and calibration metrics."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "accuracy_ci95": [0.0, 0.0],
            "parse_rate": 0.0,
            "format_rate": 0.0,
            "n_with_confidence": 0,
            "ece": None,
            "brier": None,
            "auroc": None,
            "selective_acc_80": None,
            "mean_conf_correct": None,
            "mean_conf_wrong": None,
        }

    corrects = [1.0 if r.correct else 0.0 for r in records]
    acc, lo, hi = bootstrap_ci(corrects, seed=seed)
    parse_rate = sum(1 for r in records if r.parse_ok) / n
    format_rate = sum(1 for r in records if r.format_ok) / n

    conf_records = [r for r in records if r.confidence is not None]
    if conf_records:
        confs = [float(r.confidence) for r in conf_records]  # type: ignore[arg-type]
        ys = [r.correct for r in conf_records]
        ece = expected_calibration_error(confs, ys, n_bins=n_bins)
        brier = float(np.mean([brier_score_binary(p, y) for p, y in zip(confs, ys)]))
        auroc = auroc_confidence(confs, ys)
        sel80 = selective_accuracy(confs, ys, coverage=0.8)
        right_confs = [p for p, y in zip(confs, ys) if y]
        wrong_confs = [p for p, y in zip(confs, ys) if not y]
        mean_conf_right = float(np.mean(right_confs)) if right_confs else None
        mean_conf_wrong = float(np.mean(wrong_confs)) if wrong_confs else None
    else:
        ece = brier = auroc = sel80 = mean_conf_right = mean_conf_wrong = None

    return {
        "n": n,
        "accuracy": round(acc, 6),
        "accuracy_ci95": [round(lo, 6), round(hi, 6)],
        "parse_rate": round(parse_rate, 6),
        "format_rate": round(format_rate, 6),
        "n_with_confidence": len(conf_records),
        "ece": None if ece is None else round(ece, 6),
        "brier": None if brier is None else round(brier, 6),
        "auroc": None if auroc is None else round(auroc, 6),
        "selective_acc_80": None if sel80 is None else round(sel80, 6),
        "mean_conf_correct": None if mean_conf_right is None else round(mean_conf_right, 6),
        "mean_conf_wrong": None if mean_conf_wrong is None else round(mean_conf_wrong, 6),
    }
