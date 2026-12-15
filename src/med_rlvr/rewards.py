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

import re
from typing import Any, Callable, Sequence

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


def format_reward(
    completions: Sequence[Any],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    require_confidence: bool = True,
    weight: float = 0.2,
    **kwargs: Any,
) -> list[float]:
    """Reward strict XML reasoning/answer/(confidence) structure."""
    types = _broadcast(answer_type, len(completions))
    scores: list[float] = []
    for comp, atype in zip(completions, types):
        text = extract_completion_text(comp)
        parsed = parse_response(
            text, atype, require_confidence=require_confidence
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
    **kwargs: Any,
) -> list[float]:
    """Standard RLVR binary correctness reward in {0.0, 1.0}."""
    types = _broadcast(answer_type, len(completions))
    scores: list[float] = []
    for comp, gold, atype in zip(completions, answer, types):
        text = extract_completion_text(comp)
        parsed = parse_response(text, atype, require_confidence=False)
        scores.append(1.0 if is_correct(parsed.answer, gold, atype) else 0.0)
    return scores


def brier_calibrated_reward(
    completions: Sequence[Any],
    answer: Sequence[str],
    answer_type: Sequence[AnswerType] | AnswerType = "yesno",
    brier_weight: float = 0.5,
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

    types = _broadcast(answer_type, len(completions))
    scores: list[float] = []
    for comp, gold, atype in zip(completions, answer, types):
        text = extract_completion_text(comp)
        parsed = parse_response(text, atype, require_confidence=True)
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


def make_reward_funcs(
    mode: str = "brier",
    brier_weight: float = 0.5,
    format_weight: float = 0.2,
) -> list[Callable[..., list[float]]]:
    """Build reward function list for TRL GRPOTrainer."""
    if mode == "binary":
        def _fmt(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return format_reward(
                completions,
                answer_type=kwargs.get("answer_type", "yesno"),
                require_confidence=False,
                weight=format_weight,
            )

        def _acc(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return binary_accuracy_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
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
            )

        def _brier(completions: Sequence[Any], **kwargs: Any) -> list[float]:
            return brier_calibrated_reward(
                completions,
                answer=kwargs["answer"],
                answer_type=kwargs.get("answer_type", "yesno"),
                brier_weight=brier_weight,
            )

        _fmt.__name__ = "format_reward"
        _brier.__name__ = "brier_calibrated_reward"
        return [_brier, _fmt]

    raise ValueError(f"Unknown reward mode: {mode!r} (expected 'binary' or 'brier')")
