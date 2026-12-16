"""Mathematical & behavioral tests for binary and Brier-calibrated RLVR rewards."""

import math
import pytest

from med_vernier.rewards import (
    bare_brier_reward,
    binary_accuracy_reward,
    brier_calibrated_reward,
    format_reward,
    group_brier_calibrated_reward,
    log_score_calibrated_reward,
    make_reward_funcs,
)


def _fmt(ans: str, conf: float | None = None) -> str:
    if conf is None:
        return f"<reasoning>clinical reasoning</reasoning>\n<answer>{ans}</answer>"
    return f"<reasoning>clinical reasoning</reasoning>\n<answer>{ans}</answer>\n<confidence>{conf:.2f}</confidence>"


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


def test_valid_choices_filtering_and_empty_list_skip() -> None:
    completions = [_fmt("E", 0.80), _fmt("B", 0.80), _fmt("yes", 0.90)]
    answers = ["A", "B", "yes"]
    types = ["mcq", "mcq", "yesno"]
    # First item only allows A-D so "E" is invalid; third has empty list -> skipped (uses default yesno)
    vchoices = [["A", "B", "C", "D"], ["A", "B", "C", "D"], []]

    fmt = format_reward(completions, answer_type=types, valid_choices=vchoices, weight=0.2)
    assert fmt == [0.0, 0.2, 0.2]

    acc = binary_accuracy_reward(
        completions, answer=answers, answer_type=types, valid_choices=vchoices
    )
    assert acc == [0.0, 1.0, 1.0]

    brier = brier_calibrated_reward(
        completions, answer=answers, answer_type=types, brier_weight=0.5, valid_choices=vchoices
    )
    assert brier[0] == 0.0
    assert math.isclose(brier[1], 1.0 + 0.5 * (1.0 - 0.2**2))
    assert math.isclose(brier[2], 1.0 + 0.5 * (1.0 - 0.1**2))


def test_binary_mode_defaults_to_require_confidence_true() -> None:
    funcs_default = make_reward_funcs(mode="binary", format_weight=0.2)
    # Missing <confidence> should not get full format reward by default
    fmt_no_conf = funcs_default[1]([_fmt("yes", None)], answer_type=["yesno"])
    fmt_with_conf = funcs_default[1]([_fmt("yes", 0.75)], answer_type=["yesno"])
    assert math.isclose(fmt_no_conf[0], 0.05)  # parse_ok only -> 0.25 * weight
    assert math.isclose(fmt_with_conf[0], 0.2)

    # Explicit require_confidence=False restores no-confidence binary format
    funcs_no_conf = make_reward_funcs(
        mode="binary", format_weight=0.2, require_confidence=False
    )
    assert math.isclose(
        funcs_no_conf[1]([_fmt("yes", None)], answer_type=["yesno"])[0], 0.2
    )


def test_bare_brier_reward_and_mode() -> None:
    # Demonstrates why bare Brier is hackable: wrong + p=0.0 gets 1.0 (equal to right + p=1.0)
    r_right_1 = bare_brier_reward([_fmt("yes", 1.0)], answer=["yes"])[0]
    r_wrong_0 = bare_brier_reward([_fmt("no", 0.0)], answer=["yes"])[0]
    r_right_0 = bare_brier_reward([_fmt("yes", 0.0)], answer=["yes"])[0]
    r_no_conf = bare_brier_reward([_fmt("yes", None)], answer=["yes"])[0]
    assert math.isclose(r_right_1, 1.0)
    assert math.isclose(r_wrong_0, 1.0)
    assert math.isclose(r_right_0, 0.0)
    assert math.isclose(r_no_conf, 0.0)

    funcs = make_reward_funcs(mode="bare_brier", format_weight=0.2)
    assert funcs[0].__name__ == "bare_brier_reward"
    assert math.isclose(funcs[0]([_fmt("no", 0.0)], answer=["yes"])[0], 1.0)


def test_log_score_calibrated_reward_dominance_and_properness() -> None:
    lam = 0.5
    r_right_best = log_score_calibrated_reward(
        [_fmt("yes", 1.0)], answer=["yes"], brier_weight=lam
    )[0]
    r_right_worst = log_score_calibrated_reward(
        [_fmt("yes", 0.0)], answer=["yes"], brier_weight=lam
    )[0]
    r_wrong_best = log_score_calibrated_reward(
        [_fmt("no", 0.0)], answer=["yes"], brier_weight=lam
    )[0]
    r_wrong_worst = log_score_calibrated_reward(
        [_fmt("no", 1.0)], answer=["yes"], brier_weight=lam
    )[0]
    assert math.isclose(r_right_best, 1.5)
    assert math.isclose(r_right_worst, 1.0)
    assert math.isclose(r_wrong_best, 0.5)
    assert math.isclose(r_wrong_worst, 0.0)
    assert r_right_best > r_right_worst > r_wrong_best > r_wrong_worst

    # Properness on interior q in [0.2, 0.5, 0.8]
    grid = [i / 20.0 for i in range(1, 20)]
    for q in (0.2, 0.5, 0.8):
        exp_r = {
            p: q * log_score_calibrated_reward([_fmt("yes", p)], answer=["yes"], brier_weight=lam)[0]
            + (1.0 - q) * log_score_calibrated_reward([_fmt("no", p)], answer=["yes"], brier_weight=lam)[0]
            for p in grid
        }
        best_p = max(exp_r, key=exp_r.__getitem__)
        assert math.isclose(best_p, q, abs_tol=1e-9)

    funcs = make_reward_funcs(mode="log_score", brier_weight=0.5, format_weight=0.2)
    assert funcs[0].__name__ == "log_score_calibrated_reward"
    assert math.isclose(funcs[0]([_fmt("yes", 1.0)], answer=["yes"])[0], 1.5)

    with pytest.raises(ValueError):
        make_reward_funcs(mode="nonexistent")


def test_group_brier_grouping_properness_and_pointwise_antihack() -> None:
    # Two prompts in one batch:
    # - p1 (4 rollouts): 2/4 correct -> y_bar = 0.5
    # - p2 (2 rollouts): 0/2 correct -> y_bar = 0.0
    comps = [
        _fmt("yes", 0.50),  # p1: correct, optimal p=0.5 -> 1 + 3*(1 - 0) = 4.0
        _fmt("yes", 0.90),  # p1: correct, overconf p=0.9 -> 1 + 3*(1 - 0.16) = 3.52
        _fmt("no", 0.50),   # p1: wrong, optimal p=0.5 -> 0 + 3*(1 - 0) = 3.0
        _fmt("no", 0.90),   # p1: wrong, overconf p=0.9 -> 0 + 3*(1 - 0.16) = 2.52
        _fmt("no", 0.00),   # p2: wrong, y_bar=0.0, p=0.0 -> 0 + 3*(1 - 0) = 3.0
        _fmt("no", 0.90),   # p2: wrong, y_bar=0.0, p=0.9 -> 0 + 3*(1 - 0.81) = 0.57
    ]
    scores = group_brier_calibrated_reward(
        comps,
        answer=["yes"] * 6,
        brier_weight=3.0,
        id=["p1", "p1", "p1", "p1", "p2", "p2"],
        dataset=["vqa_rad_train"] * 6,
    )
    assert scores == pytest.approx([4.0, 3.52, 3.0, 2.52, 3.0, 0.57])
    # Optimal confidence p=0.5 beats overconfident p=0.9 for BOTH y=1 and y=0 in p1
    assert scores[0] > scores[1]
    assert scores[2] > scores[3]

    # Pointwise anti-hack dominance at G=8, lambda=3.0 (< 8/(2+1/8) = 3.76):
    # flipping rollout 0 from wrong -> right must strictly increase its reward for ANY p_0 and ANY other_correct in 0..7
    for other_correct in range(8):
        for p0 in (0.0, 0.25, 0.5, 0.75, 1.0):
            others = [_fmt("yes", 0.5)] * other_correct + [_fmt("no", 0.5)] * (7 - other_correct)
            r_wrong = group_brier_calibrated_reward(
                [_fmt("no", p0)] + others, answer=["yes"] * 8, brier_weight=3.0, id=["g"] * 8
            )[0]
            r_right = group_brier_calibrated_reward(
                [_fmt("yes", p0)] + others, answer=["yes"] * 8, brier_weight=3.0, id=["g"] * 8
            )[0]
            assert r_right > r_wrong

    # Missing confidence -> y_i only; unparseable -> 0.0
    edge = group_brier_calibrated_reward(
        ["<reasoning>ok</reasoning><answer>yes</answer>", "gibberish"],
        answer=["yes", "yes"],
        brier_weight=3.0,
        id=["e1", "e1"],
    )
    assert edge == pytest.approx([1.0, 0.0])

    # Wiring through make_reward_funcs
    funcs = make_reward_funcs(mode="group_brier", brier_weight=3.0, format_weight=0.2)
    assert funcs[0].__name__ == "group_brier_calibrated_reward"
    assert funcs[0](
        comps,
        answer=["yes"] * 6,
        id=["p1", "p1", "p1", "p1", "p2", "p2"],
        dataset=["vqa_rad_train"] * 6,
    ) == pytest.approx(scores)

    with pytest.raises(ValueError, match="brier_weight"):
        group_brier_calibrated_reward([_fmt("yes", 0.5)], answer=["yes"], brier_weight=0.0)
