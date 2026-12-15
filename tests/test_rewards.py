"""Mathematical & behavioral tests for binary and Brier-calibrated RLVR rewards."""

import math
import pytest

from med_vernier.rewards import (
    binary_accuracy_reward,
    brier_calibrated_reward,
    format_reward,
    make_reward_funcs,
)


def _fmt(ans: str, conf: float | None = None) -> str:
    if conf is None:
        return f"<think>clinical reasoning</think>\n<answer>{ans}</answer>"
    return f"<think>clinical reasoning</think>\n<answer>{ans}</answer>\n<confidence>{conf:.2f}</confidence>"


def test_binary_and_format_rewards_string_and_conversational() -> None:
    completions = [
        _fmt("yes", 0.90),
        [{"role": "assistant", "content": _fmt("no", 0.10)}],
        "unstructured garbage",
    ]
    acc = binary_accuracy_reward(completions, answer=["yes", "yes", "yes"], answer_type="yesno")
    assert acc == [1.0, 0.0, 0.0]

    fmt = format_reward(completions, answer_type="yesno", require_confidence=True, weight=0.2)
    assert fmt == [0.2, 0.2, 0.0]


def test_brier_anti_hack_dominance_invariant() -> None:
    """Any correct answer (even p=0.0) MUST strictly beat any wrong answer (even p=0.0)."""
    for lam in (0.1, 0.3, 0.5, 0.8):
        r_right_worst = brier_calibrated_reward(
            [_fmt("yes", 0.0)], answer=["yes"], answer_type="yesno", brier_weight=lam
        )[0]
        r_wrong_best = brier_calibrated_reward(
            [_fmt("no", 0.0)], answer=["yes"], answer_type="yesno", brier_weight=lam
        )[0]
        r_right_best = brier_calibrated_reward(
            [_fmt("yes", 1.0)], answer=["yes"], answer_type="yesno", brier_weight=lam
        )[0]
        r_wrong_overconf = brier_calibrated_reward(
            [_fmt("no", 1.0)], answer=["yes"], answer_type="yesno", brier_weight=lam
        )[0]

        assert math.isclose(r_right_worst, 1.0)
        assert math.isclose(r_wrong_best, lam)
        assert math.isclose(r_right_best, 1.0 + lam)
        assert math.isclose(r_wrong_overconf, 0.0)
        assert r_right_best > r_right_worst > r_wrong_best > r_wrong_overconf


def test_brier_strict_properness_in_confidence() -> None:
    """For fixed accuracy q, expected R_cal(y, p) must be uniquely maximized at p = q."""
    lam = 0.5
    grid = [i / 20.0 for i in range(21)]  # 0.00, 0.05, ..., 1.00
    for q in (0.2, 0.5, 0.8):
        expected_rewards = {}
        for p in grid:
            r_right = brier_calibrated_reward(
                [_fmt("yes", p)], answer=["yes"], answer_type="yesno", brier_weight=lam
            )[0]
            r_wrong = brier_calibrated_reward(
                [_fmt("no", p)], answer=["yes"], answer_type="yesno", brier_weight=lam
            )[0]
            expected_rewards[p] = q * r_right + (1.0 - q) * r_wrong

        best_p = max(expected_rewards, key=expected_rewards.__getitem__)
        assert math.isclose(best_p, q, abs_tol=1e-9)
        for p, val in expected_rewards.items():
            if not math.isclose(p, q, abs_tol=1e-9):
                assert expected_rewards[q] > val


def test_brier_missing_confidence_gets_no_bonus() -> None:
    r_right_no_conf = brier_calibrated_reward(
        [_fmt("yes", None)], answer=["yes"], answer_type="yesno", brier_weight=0.5
    )[0]
    r_wrong_no_conf = brier_calibrated_reward(
        [_fmt("no", None)], answer=["yes"], answer_type="yesno", brier_weight=0.5
    )[0]
    assert r_right_no_conf == 1.0
    assert r_wrong_no_conf == 0.0


def test_brier_rejects_invalid_weight() -> None:
    with pytest.raises(ValueError):
        brier_calibrated_reward([_fmt("yes", 0.5)], answer=["yes"], brier_weight=1.0)


def test_make_reward_funcs_factory() -> None:
    funcs = make_reward_funcs(mode="brier", brier_weight=0.5, format_weight=0.2)
    assert len(funcs) == 2
    r0 = funcs[0]([_fmt("A", 1.0)], answer=["A"], answer_type=["mcq"])
    r1 = funcs[1]([_fmt("A", 1.0)], answer=["A"], answer_type=["mcq"])
    assert math.isclose(r0[0], 1.5)
    assert math.isclose(r1[0], 0.2)
