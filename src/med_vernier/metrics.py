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


def adaptive_ece(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
    n_bins: int = 15,
) -> float:
    """Adaptive Expected Calibration Error (equal-mass quantile bins) in [0, 1].

    Tied confidence values receive their tie-group mean accuracy before quantile
    binning so the metric is strictly invariant to input ordering.
    """
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n = len(confidences)
    if n == 0:
        return 0.0

    confs = np.asarray(confidences, dtype=np.float64)
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)
    if np.any(confs < 0.0) or np.any(confs > 1.0):
        raise ValueError("all confidences must lie in [0, 1]")

    order = np.argsort(confs, kind="mergesort")
    sorted_confs = confs[order]
    sorted_ys = ys[order]

    # Average outcomes across tied confidence values for strict permutation invariance
    adj_ys = sorted_ys.copy()
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_confs[j + 1] == sorted_confs[i]:
            j += 1
        if j > i:
            adj_ys[i : j + 1] = float(np.mean(sorted_ys[i : j + 1]))
        i = j + 1

    k_bins = min(n_bins, n)
    chunks = np.array_split(np.arange(n), k_bins)
    ece = 0.0
    for chunk in chunks:
        if chunk.size == 0:
            continue
        bin_acc = float(np.mean(adj_ys[chunk]))
        bin_conf = float(np.mean(sorted_confs[chunk]))
        ece += (chunk.size / n) * abs(bin_acc - bin_conf)
    return float(ece)


def aurc_and_eaurc(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
) -> tuple[float, float]:
    """Area Under Risk-Coverage curve (AURC) and Excess AURC (E-AURC).

    Tied confidence values receive their group-mean error rate so the metric is
    invariant to input ordering (equal to expected AURC under uniform random
    tie-breaking).
    """
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    n = len(confidences)
    if n == 0:
        return 0.0, 0.0

    confs = np.asarray(confidences, dtype=np.float64)
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)

    order = np.argsort(-confs, kind="mergesort")
    sorted_confs = confs[order]
    sorted_errors = 1.0 - ys[order]

    # Average errors across tied confidence values for order-invariance
    adj_errors = sorted_errors.copy()
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_confs[j + 1] == sorted_confs[i]:
            j += 1
        if j > i:
            adj_errors[i : j + 1] = float(np.mean(sorted_errors[i : j + 1]))
        i = j + 1

    coverages = np.arange(1, n + 1, dtype=np.float64)
    risks = np.cumsum(adj_errors) / coverages
    aurc = float(np.mean(risks))

    # Optimal oracle AURC: all k correct items ranked before all (n - k) errors
    n_correct = int(np.sum(ys))
    if n_correct == n:
        aurc_opt = 0.0
    else:
        opt_errors = np.zeros(n, dtype=np.float64)
        opt_errors[n_correct:] = 1.0
        opt_risks = np.cumsum(opt_errors) / coverages
        aurc_opt = float(np.mean(opt_risks))

    e_aurc = max(0.0, aurc - aurc_opt)
    return float(aurc), float(e_aurc)


def brier_skill_score(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
) -> Optional[float]:
    """Brier Skill Score: 1 - BS / (acc * (1 - acc)).

    Returns None when empty or when climatological variance acc*(1-acc) == 0.
    """
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    n = len(confidences)
    if n == 0:
        return None

    confs = np.asarray(confidences, dtype=np.float64)
    if np.any(confs < 0.0) or np.any(confs > 1.0):
        raise ValueError("all confidences must lie in [0, 1]")
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)

    acc = float(np.mean(ys))
    bs_ref = acc * (1.0 - acc)
    if bs_ref <= 0.0:
        return None
    bs = float(np.mean((confs - ys) ** 2))
    return float(1.0 - bs / bs_ref)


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
    """Expected accuracy on the top ``coverage`` fraction most confident predictions.

    When the top-``k`` cutoff falls inside a tied confidence group of size ``m``
    with ``c`` correct items and ``r`` remaining slots, contributes exact expected
    correctness ``r * (c / m)`` so the metric is strictly tie-order-invariant.
    """
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    n = len(confidences)
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(n * coverage)))

    confs = np.asarray(confidences, dtype=np.float64)
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)
    order = np.argsort(-confs, kind="mergesort")
    sorted_confs = confs[order]
    sorted_ys = ys[order]

    selected_correct = 0.0
    remaining = k
    i = 0
    while i < n and remaining > 0:
        j = i
        while j + 1 < n and sorted_confs[j + 1] == sorted_confs[i]:
            j += 1
        block_size = j - i + 1
        block_correct = float(np.sum(sorted_ys[i : j + 1]))
        if block_size <= remaining:
            selected_correct += block_correct
            remaining -= block_size
        else:
            selected_correct += remaining * (block_correct / block_size)
            remaining = 0
        i = j + 1
    return float(selected_correct / k)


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


def paired_bootstrap_pvalue(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided paired bootstrap p-value testing H0: E[vals_a - vals_b] = 0."""
    if len(vals_a) != len(vals_b):
        raise ValueError("vals_a and vals_b must have equal length")
    n = len(vals_a)
    if n == 0:
        return 1.0

    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    if np.all(diff == 0.0):
        return 1.0

    obs = float(np.mean(diff))
    diff_null = diff - obs
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diff_null[idx], axis=1)
    extreme = int(np.sum(np.abs(boot_means) >= abs(obs) - 1e-12))
    return float(min(1.0, (1 + extreme) / (n_resamples + 1)))


def holm_bonferroni(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiple-testing p-value adjustment."""
    if not pvalues:
        return {}
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, (m - i) * float(p))
        running_max = max(running_max, adj)
        adjusted[key] = float(running_max)
    return adjusted


def _logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def fit_platt_scaling(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
    max_iter: int = 200,
    l2: float = 1e-4,
) -> tuple[float, float]:
    """Fit pure-numpy Platt scaling (a, b) minimizing NLL of sigmoid(a * logit(p) + b)."""
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    n = len(confidences)
    if n == 0:
        return 1.0, 0.0

    confs = np.asarray(confidences, dtype=np.float64)
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)
    x = _logit(confs)
    X = np.column_stack([x, np.ones(n, dtype=np.float64)])
    theta = np.array([1.0, 0.0], dtype=np.float64)
    eye = np.eye(2, dtype=np.float64)

    def _reg_nll(th: np.ndarray) -> float:
        q = np.clip(_sigmoid(X @ th), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(ys * np.log(q) + (1.0 - ys) * np.log(1.0 - q)))
        return nll + 0.5 * l2 * float(np.dot(th, th))

    cur_loss = _reg_nll(theta)
    for _ in range(max_iter):
        q = _sigmoid(X @ theta)
        grad = (X.T @ (q - ys)) / n + l2 * theta
        w = np.clip(q * (1.0 - q), 1e-6, 0.25)
        H = (X.T * w) @ X / n + l2 * eye
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break

        # Backtracking line search to guarantee monotonic decrease on convex NLL
        alpha = 1.0
        accepted = False
        while alpha >= 1e-6:
            cand = theta - alpha * step
            cand_loss = _reg_nll(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.linalg.norm(alpha * step)) < 1e-8:
            break

    return float(theta[0]), float(theta[1])


def apply_platt_scaling(
    confidences: Sequence[float],
    a: float,
    b: float,
) -> list[float]:
    """Apply Platt scaling sigmoid(a * logit(p) + b) to confidences."""
    if len(confidences) == 0:
        return []
    confs = np.asarray(confidences, dtype=np.float64)
    z = float(a) * _logit(confs) + float(b)
    return [float(v) for v in _sigmoid(z)]


def fit_temperature_scaling(
    confidences: Sequence[float],
    corrects: Sequence[bool | int],
    t_min: float = 0.05,
    t_max: float = 10.0,
) -> float:
    """Fit pure-numpy scalar temperature T > 0 minimizing NLL of sigmoid(logit(p) / T)."""
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects must have equal length")
    if not (0.0 < t_min < t_max):
        raise ValueError(f"Expected 0 < t_min < t_max, got ({t_min}, {t_max})")
    n = len(confidences)
    if n == 0:
        return 1.0

    confs = np.asarray(confidences, dtype=np.float64)
    ys = np.asarray([1.0 if bool(c) else 0.0 for c in corrects], dtype=np.float64)
    logits = _logit(confs)

    def _nll(t: float) -> float:
        q = np.clip(_sigmoid(logits / t), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(ys * np.log(q) + (1.0 - ys) * np.log(1.0 - q)))

    # Coarse log-space grid search to bracket global minimum
    grid = np.geomspace(t_min, t_max, num=200)
    losses = np.array([_nll(float(t)) for t in grid], dtype=np.float64)
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    # Golden-section refinement
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _nll(c)
    fd = _nll(d)
    for _ in range(60):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _nll(d)
    return float(0.5 * (lo + hi))


_MACRO_KEYS = (
    "accuracy",
    "parse_rate",
    "format_rate",
    "conf_rate",
    "ece",
    "ada_ece",
    "brier",
    "brier_skill_score",
    "auroc",
    "aurc",
    "e_aurc",
    "selective_acc_80",
    "mean_conf_correct",
    "mean_conf_wrong",
)


def macro_summarize(per_dataset: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute equal-weight macro-averaged metrics across non-empty datasets."""
    valid = [
        stats
        for stats in per_dataset.values()
        if isinstance(stats, dict) and stats.get("n", 1) > 0
    ]
    if not valid:
        out: dict[str, Any] = {"n_datasets": 0, "total_n": 0}
        for key in _MACRO_KEYS:
            out[key] = 0.0 if key in {"accuracy", "parse_rate", "format_rate", "conf_rate"} else None
        return out

    out = {
        "n_datasets": len(valid),
        "total_n": int(sum(int(d.get("n", 0)) for d in valid)),
    }
    for key in _MACRO_KEYS:
        vals = [float(d[key]) for d in valid if d.get(key) is not None]
        out[key] = round(float(np.mean(vals)), 6) if vals else None
    return out


def summarize_predictions(
    records: Sequence[PredictionRecord],
    seed: int = 42,
    n_bins: int = 10,
    default_chance: float = 0.5,
) -> dict[str, Any]:
    """Aggregate accuracy, parse/format rates, and full-set calibration metrics.

    Missing confidences are imputed to ``default_chance`` (default 0.5, or 1/k)
    to eliminate missing-confidence selection bias, while ``conf_rate`` reports
    the fraction of items with an explicit parsed confidence.
    """
    if not (0.0 <= default_chance <= 1.0):
        raise ValueError(f"default_chance must be in [0, 1], got {default_chance}")

    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "accuracy_ci95": [0.0, 0.0],
            "parse_rate": 0.0,
            "format_rate": 0.0,
            "n_with_confidence": 0,
            "conf_rate": 0.0,
            "ece": None,
            "ada_ece": None,
            "brier": None,
            "brier_skill_score": None,
            "auroc": None,
            "aurc": None,
            "e_aurc": None,
            "selective_acc_80": None,
            "mean_conf_correct": None,
            "mean_conf_wrong": None,
        }

    corrects = [1.0 if r.correct else 0.0 for r in records]
    acc, lo, hi = bootstrap_ci(corrects, seed=seed)
    parse_rate = sum(1 for r in records if r.parse_ok) / n
    format_rate = sum(1 for r in records if r.format_ok) / n

    n_with_conf = sum(1 for r in records if r.confidence is not None)
    conf_rate = n_with_conf / n

    confs = [
        float(r.confidence) if r.confidence is not None else float(default_chance)
        for r in records
    ]
    ys = [bool(r.correct) for r in records]

    ece = expected_calibration_error(confs, ys, n_bins=n_bins)
    ada_ece = adaptive_ece(confs, ys, n_bins=15)
    brier = float(np.mean([brier_score_binary(p, y) for p, y in zip(confs, ys)]))
    bss = brier_skill_score(confs, ys)
    auroc = auroc_confidence(confs, ys)
    aurc, e_aurc = aurc_and_eaurc(confs, ys)
    sel80 = selective_accuracy(confs, ys, coverage=0.8)
    right_confs = [p for p, y in zip(confs, ys) if y]
    wrong_confs = [p for p, y in zip(confs, ys) if not y]
    mean_conf_right = float(np.mean(right_confs)) if right_confs else None
    mean_conf_wrong = float(np.mean(wrong_confs)) if wrong_confs else None

    return {
        "n": n,
        "accuracy": round(acc, 6),
        "accuracy_ci95": [round(lo, 6), round(hi, 6)],
        "parse_rate": round(parse_rate, 6),
        "format_rate": round(format_rate, 6),
        "n_with_confidence": n_with_conf,
        "conf_rate": round(conf_rate, 6),
        "ece": round(ece, 6),
        "ada_ece": round(ada_ece, 6),
        "brier": round(brier, 6),
        "brier_skill_score": None if bss is None else round(bss, 6),
        "auroc": None if auroc is None else round(auroc, 6),
        "aurc": round(aurc, 6),
        "e_aurc": round(e_aurc, 6),
        "selective_acc_80": round(sel80, 6),
        "mean_conf_correct": None if mean_conf_right is None else round(mean_conf_right, 6),
        "mean_conf_wrong": None if mean_conf_wrong is None else round(mean_conf_wrong, 6),
    }
