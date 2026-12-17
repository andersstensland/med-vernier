"""Verifiable medical RLVR reward functions (TRL GRPOTrainer compatible).

Mathematical derivation for ``brier_calibrated_reward``:
    Let y in {0, 1} be answer correctness and p in [0, 1] be the model's
    verbalized confidence. We define:

        R_cal(y, p) = y + lambda * (1 - (p - y)^2),    lambda = 0.5 (default)

    Properties:
    1. Anti-hack dominance: For any lambda in (0, 1), the worst correct answer
       R_cal(1, 0) = 1.0 strictly exceeds the best wrong answer R_cal(0, 0) = lambda.
       Therefore the model can NEVER gain reward by intentionally answering
       wrongly with p = 0 (unlike bare Brier 1 - (p - y)^2, which gives 1.0
       for wrong + p = 0!).
    2. Strict properness in p: For any fixed policy accuracy q = P(y = 1 | x),
       E[R_cal(y, p)] = q + lambda * (1 - (q*(1-p)^2 + (1-q)*p^2)), whose
       derivative wrt p is 2 * lambda * (q - p) = 0 iff p* = q.
       Thus the model is uniquely incentivized to report its true probability
       of being correct while maximizing accuracy.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Optional, Sequence

from .prompts import parse_response
from .schema import AnswerType


def extract_completion_text(completion: Any) -> str:
    """Support both plain string completions and TRL conversational lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            content = last.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                return "\n".join(text_parts)
            return str(content)
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def normalize_answer(text: str, answer_type: AnswerType) -> str:
    """Normalize gold or predicted answer for deterministic exact-match grading."""
    cleaned = text.strip()
    if answer_type == "yesno":
        lowered = re.sub(r"[^a-z\s]", " ", cleaned.lower()).strip()
        return lowered.split()[0] if lowered else ""
    if answer_type == "mcq":
        return cleaned.strip(" .()[]").upper()
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", cleaned.lower()).split())


def is_correct(
    pred: str | None, gold: str, answer_type: AnswerType
) -> bool:
    if pred is None:
        return False
    norm_pred = normalize_answer(pred, answer_type)
    norm_gold = normalize_answer(gold, answer_type)
    return bool(norm_pred) and norm_pred == norm_gold


def _broadcast(value: Any, n: int) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * n


def _broadcast_valid_choices(
    valid_choices: Any, n: int
) -> list[Optional[Sequence[str]]]:
    """Broadcast per-item or shared valid_choices, mapping empty sequences to None."""
    if valid_choices is None:
        return [None] * n
    if isinstance(valid_choices, (list, tuple)):
        if len(valid_choices) == 0:
            return [None] * n
        if all(isinstance(x, str) for x in valid_choices):
            return [list(valid_choices)] * n
        return [
            list(vc) if isinstance(vc, (list, tuple, set)) and len(vc) > 0 else None
            for vc in valid_choices
        ]
    return [None] * n


def format_reward(
    completions: Sequence[Any],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    require_confidence: bool = True,
    weight: float = 0.2,
    valid_choices: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> list[float]:
    """Reward strict XML reasoning/answer/(confidence) structure."""
    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    scores: list[float] = []
    for comp, atype, vchoices in zip(completions, types, choices_list):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text,
            atype,
            valid_choices=vchoices,
            require_confidence=require_confidence,
        )
        if parsed.format_ok:
            scores.append(float(weight))
        elif parsed.parse_ok:
            scores.append(float(weight) * 0.25)
        else:
            scores.append(0.0)
    return scores


def binary_accuracy_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    valid_choices: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> list[float]:
    """Standard RLVR binary correctness reward in {0.0, 1.0}."""
    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    scores: list[float] = []
    for comp, gold, atype, vchoices in zip(completions, answer, types, choices_list):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text, atype, valid_choices=vchoices, require_confidence=False
        )
        scores.append(1.0 if is_correct(parsed.answer, gold, atype) else 0.0)
    return scores


def brier_calibrated_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    brier_weight: float = 0.5,
    valid_choices: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> list[float]:
    """Anti-hack proper scoring rule reward: y + brier_weight * (1 - (p - y)^2).

    If confidence is missing or out of bounds:
    - correct answer gets 1.0 (no calibration bonus)
    - wrong or unparseable answer gets 0.0
    """
    if not (0.0 < brier_weight < 1.0):
        raise ValueError(
            f"brier_weight must be in (0, 1) to guarantee anti-hack dominance, got {brier_weight}"
        )

    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    scores: list[float] = []
    for comp, gold, atype, vchoices in zip(completions, answer, types, choices_list):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text, atype, valid_choices=vchoices, require_confidence=True
        )
        if not parsed.parse_ok:
            scores.append(0.0)
            continue

        y = 1.0 if is_correct(parsed.answer, gold, atype) else 0.0
        if parsed.confidence is None:
            scores.append(y)
            continue

        p = parsed.confidence
        brier_skill = 1.0 - (p - y) ** 2
        scores.append(y + brier_weight * brier_skill)
    return scores


def group_brier_calibrated_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    brier_weight: float = 3.0,
    valid_choices: Optional[Sequence[Any]] = None,
    id: Optional[Sequence[Any] | Any] = None,
    dataset: Optional[Sequence[Any] | Any] = None,
    **kwargs: Any,
) -> list[float]:
    """Rao-Blackwellized group-empirical Brier reward: y_i + lambda * (1 - (p_i - y_bar_g)^2).

    Replacing single-rollout ``y_i`` inside the Brier term with the prompt's G-rollout
    empirical pass rate ``y_bar_g`` eliminates Brier's ``(2p - 1) * Cov(y, p)`` upward
    leakage and expands the anti-sabotage bound G-fold (pointwise accuracy dominance
    holds for ``lambda < G / (2 + 1/G)``; e.g., ``lambda < 3.76`` at ``G = 8``).

    Single-item groups (``len(idxs) < 2``) have no sibling rollouts so ``y_bar_g == y_i``,
    which would violate anti-hack dominance whenever ``brier_weight >= 1.0``; in that
    degenerate case the group-empirical Brier bonus is skipped and only ``y_i`` is returned.
    """
    if brier_weight <= 0.0:
        raise ValueError(
            f"brier_weight must be > 0 for group_brier_calibrated_reward, got {brier_weight}"
        )

    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    ids = _broadcast(id, n) if id is not None else [None] * n
    datasets = _broadcast(dataset, n) if dataset is not None else [None] * n

    parsed_list = []
    ys: list[float] = []
    groups: dict[tuple[Any, Any], list[int]] = {}
    for idx, (comp, gold, atype, vchoices) in enumerate(
        zip(completions, answer, types, choices_list)
    ):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text, atype, valid_choices=vchoices, require_confidence=True
        )
        parsed_list.append(parsed)
        y = 1.0 if (parsed.parse_ok and is_correct(parsed.answer, gold, atype)) else 0.0
        ys.append(y)
        group_key = (
            str(datasets[idx]) if datasets[idx] is not None else "",
            str(ids[idx]) if ids[idx] is not None else "__single_group__",
        )
        groups.setdefault(group_key, []).append(idx)

    y_bar_by_idx = [0.0] * n
    group_size_by_idx = [0] * n
    for idxs in groups.values():
        g_size = len(idxs)
        mean_y = sum(ys[j] for j in idxs) / g_size
        for j in idxs:
            y_bar_by_idx[j] = mean_y
            group_size_by_idx[j] = g_size

    scores: list[float] = []
    for idx, parsed in enumerate(parsed_list):
        if not parsed.parse_ok:
            scores.append(0.0)
            continue
        y = ys[idx]
        if parsed.confidence is None or group_size_by_idx[idx] < 2:
            scores.append(y)
            continue
        p = parsed.confidence
        brier_skill = 1.0 - (p - y_bar_by_idx[idx]) ** 2
        scores.append(y + brier_weight * brier_skill)
    return scores


def capped_hybrid_log_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    brier_weight: float = 3.5,
    group_alpha: float = 0.8,
    min_prob: float = 0.01,
    cap: float = 0.40,
    valid_choices: Optional[Sequence[Any]] = None,
    id: Optional[Sequence[Any] | Any] = None,
    dataset: Optional[Sequence[Any] | Any] = None,
    require_confidence: bool = True,
    **kwargs: Any,
) -> list[float]:
    """Smoothly capped, group-centered hybrid proper log-score reward.

    For each prompt group ``g`` of size ``G >= 2`` with empirical pass rate ``y_bar_g``
    and each parseable rollout with valid confidence ``p_i`` (when ``>= 2`` valid
    confidences exist in ``g``), let ``p = clip(p_i, min_prob, 1 - min_prob)`` and
    ``D = log(1 / min_prob)``:

        ll_grp = 1 + (y_bar_g * log(p) + (1 - y_bar_g) * log(1 - p)) / D
        ll_own = 1 + (y_i     * log(p) + (1 - y_i)     * log(1 - p)) / D
        S_i    = brier_weight * (group_alpha * ll_grp + (1 - group_alpha) * ll_own)
        R_i    = y_i + cap * tanh((S_i - S_bar_g) / cap)

    Properties (at default ``brier_weight=3.5, group_alpha=0.8, min_prob=0.01, cap=0.40``):
    1. Strictly 0% within-group rank reversal even under a 0.15 ``format_reward`` gap:
       ``cap * tanh(.) in (-0.40, +0.40)`` ensures ``R(1, p_c) + 0.05 > R(0, p_w) + 0.20``.
    2. Strictly 0% GRPO-advantage sabotage at ``G = 8`` (``2 * cap = 0.80 < (G - 1) / G``).
    3. ``min_prob = 0.01`` preserves Base Qwen3-VL's ``{0.95, 0.98, 0.99}`` upper tail.
    4. Single-item groups (``len(idxs) < 2``), missing confidences, and unparseable
       completions receive ``y_i`` only (0.0 calibration bonus) and do not pollute ``S_bar_g``.
    """
    if brier_weight <= 0.0:
        raise ValueError(
            f"brier_weight must be > 0 for capped_hybrid_log_reward, got {brier_weight}"
        )
    if not (0.0 <= group_alpha <= 1.0):
        raise ValueError(f"group_alpha must be in [0, 1], got {group_alpha}")
    if not (0.0 < min_prob < 0.5):
        raise ValueError(f"min_prob must be in (0, 0.5), got {min_prob}")
    if not (0.0 < cap < 0.5):
        raise ValueError(f"cap must be in (0, 0.5), got {cap}")

    denom = math.log(1.0 / min_prob)
    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    ids = _broadcast(id, n) if id is not None else [None] * n
    datasets = _broadcast(dataset, n) if dataset is not None else [None] * n

    parsed_list = []
    ys: list[float] = []
    groups: dict[tuple[Any, Any], list[int]] = {}
    for idx, (comp, gold, atype, vchoices) in enumerate(
        zip(completions, answer, types, choices_list)
    ):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text,
            atype,
            valid_choices=vchoices,
            require_confidence=require_confidence,
        )
        parsed_list.append(parsed)
        y = 1.0 if (parsed.parse_ok and is_correct(parsed.answer, gold, atype)) else 0.0
        ys.append(y)
        group_key = (
            str(datasets[idx]) if datasets[idx] is not None else "",
            str(ids[idx]) if ids[idx] is not None else "__single_group__",
        )
        groups.setdefault(group_key, []).append(idx)

    scores: list[float] = list(ys)
    for idxs in groups.values():
        g_size = len(idxs)
        if g_size < 2:
            continue
        valid_idxs = [
            j
            for j in idxs
            if parsed_list[j].parse_ok and parsed_list[j].confidence is not None
        ]
        if len(valid_idxs) < 2:
            continue

        y_bar_g = sum(ys[j] for j in idxs) / g_size
        raw_s: dict[int, float] = {}
        for j in valid_idxs:
            p_raw = parsed_list[j].confidence
            assert p_raw is not None
            p = min(max(p_raw, min_prob), 1.0 - min_prob)
            log_p = math.log(p)
            log_1mp = math.log(1.0 - p)
            ll_grp = 1.0 + (y_bar_g * log_p + (1.0 - y_bar_g) * log_1mp) / denom
            ll_own = 1.0 + (ys[j] * log_p + (1.0 - ys[j]) * log_1mp) / denom
            raw_s[j] = brier_weight * (
                group_alpha * ll_grp + (1.0 - group_alpha) * ll_own
            )

        s_bar_g = sum(raw_s.values()) / len(valid_idxs)
        for j in valid_idxs:
            bonus = cap * math.tanh((raw_s[j] - s_bar_g) / cap)
            scores[j] = ys[j] + bonus
    return scores


def bare_brier_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    valid_choices: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> list[float]:
    """Bare Brier reward: 1.0 - (p - y)^2 (no y dominance term; anti-hack ablation)."""
    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    scores: list[float] = []
    for comp, gold, atype, vchoices in zip(completions, answer, types, choices_list):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text, atype, valid_choices=vchoices, require_confidence=True
        )
        if not parsed.parse_ok or parsed.confidence is None:
            scores.append(0.0)
            continue

        y = 1.0 if is_correct(parsed.answer, gold, atype) else 0.0
        p = parsed.confidence
        scores.append(1.0 - (p - y) ** 2)
    return scores


def log_score_calibrated_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    brier_weight: float = 0.5,
    valid_choices: Optional[Sequence[Any]] = None,
    min_prob: float = 0.05,
    **kwargs: Any,
) -> list[float]:
    """Bounded proper log-score reward:
    y + brier_weight * (1.0 + log(clip(p_y, min_prob, 1.0)) / abs(log(min_prob))),
    where p_y = p if y == 1 else 1 - p.
    """
    if not (0.0 < brier_weight < 1.0):
        raise ValueError(
            f"brier_weight must be in (0, 1) to guarantee anti-hack dominance, got {brier_weight}"
        )
    if not (0.0 < min_prob < 0.5):
        raise ValueError(f"min_prob must be in (0, 0.5), got {min_prob}")

    denom = abs(math.log(min_prob))
    n = len(completions)
    types = _broadcast(answer_type, n)
    choices_list = _broadcast_valid_choices(valid_choices, n)
    scores: list[float] = []
    for comp, gold, atype, vchoices in zip(completions, answer, types, choices_list):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text, atype, valid_choices=vchoices, require_confidence=True
        )
        if not parsed.parse_ok:
            scores.append(0.0)
            continue

        y = 1.0 if is_correct(parsed.answer, gold, atype) else 0.0
        if parsed.confidence is None:
            scores.append(y)
            continue

        p = parsed.confidence
        p_y = p if y == 1.0 else (1.0 - p)
        clipped = min(1.0, max(min_prob, p_y))
        log_skill = 1.0 + math.log(clipped) / denom
        scores.append(y + brier_weight * log_skill)
    return scores


def make_reward_funcs(
    mode: str = "brier",
    brier_weight: float = 0.5,
    format_weight: float = 0.2,
    require_confidence: bool = True,
) -> list[Callable[..., list[float]]]:
    """Build reward function list for TRL GRPOTrainer."""
    if mode == "binary":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=require_confidence,
                weight=format_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        def _acc(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return binary_accuracy_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                valid_choices=kwargs.get("valid_choices"),
            )

        _fmt.__name__ = "format_reward"
        _acc.__name__ = "binary_accuracy_reward"
        return [_acc, _fmt]

    if mode == "brier":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=True,
                weight=format_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        def _brier(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return brier_calibrated_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                brier_weight=brier_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        _fmt.__name__ = "format_reward"
        _brier.__name__ = "brier_calibrated_reward"
        return [_brier, _fmt]

    if mode == "bare_brier":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=True,
                weight=format_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        def _bare_brier(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return bare_brier_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                valid_choices=kwargs.get("valid_choices"),
            )

        _fmt.__name__ = "format_reward"
        _bare_brier.__name__ = "bare_brier_reward"
        return [_bare_brier, _fmt]

    if mode == "log_score":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=True,
                weight=format_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        def _log_score(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return log_score_calibrated_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                brier_weight=brier_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        _fmt.__name__ = "format_reward"
        _log_score.__name__ = "log_score_calibrated_reward"
        return [_log_score, _fmt]

    if mode == "group_brier":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=True,
                weight=format_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        def _group_brier(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return group_brier_calibrated_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                brier_weight=brier_weight,
                valid_choices=kwargs.get("valid_choices"),
                id=kwargs.get("id"),
                dataset=kwargs.get("dataset"),
            )

        _fmt.__name__ = "format_reward"
        _group_brier.__name__ = "group_brier_calibrated_reward"
        return [_group_brier, _fmt]

    if mode == "capped_hybrid_log":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=require_confidence,
                weight=format_weight,
                valid_choices=kwargs.get("valid_choices"),
            )

        def _capped_hybrid_log(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return capped_hybrid_log_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                brier_weight=brier_weight,
                valid_choices=kwargs.get("valid_choices"),
                id=kwargs.get("id"),
                dataset=kwargs.get("dataset"),
                require_confidence=require_confidence,
            )

        _fmt.__name__ = "format_reward"
        _capped_hybrid_log.__name__ = "capped_hybrid_log_reward"
        return [_capped_hybrid_log, _fmt]

    raise ValueError(
        f"Unknown reward mode: {mode!r} "
        "(expected 'binary', 'brier', 'bare_brier', 'log_score', 'group_brier', or 'capped_hybrid_log')"
    )
