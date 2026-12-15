"""Tests for AutoData frontier filtering and Markdown/LaTeX paper table generation."""

from pathlib import Path

from med_vernier.filter_frontier import build_pass_counts_from_rollouts, select_frontier_ids
from med_vernier.schema import PredictionRecord, write_json, write_jsonl
from med_vernier.table import build_comparison_rows, render_latex_table, render_markdown_table


def test_select_frontier_ids_drops_zero_and_one_pass_rates() -> None:
    rollouts = [
        # p_easy: 4/4 -> drop
        *[{"id": "p_easy", "correct": True} for _ in range(4)],
        # p_hard: 0/4 -> drop
        *[{"id": "p_hard", "correct": False} for _ in range(4)],
        # p_mid1: 1/4 -> keep
        {"id": "p_mid1", "correct": True},
        *[{"id": "p_mid1", "correct": False} for _ in range(3)],
        # p_mid2: 3/4 -> keep
        *[{"id": "p_mid2", "correct": True} for _ in range(3)],
        {"id": "p_mid2", "correct": False},
    ]
    pass_counts = build_pass_counts_from_rollouts(rollouts)
    kept, report = select_frontier_ids(pass_counts)
    assert kept == ["p_mid1", "p_mid2"]
    assert report["kept_frontier"] == 2
    assert report["dropped_too_easy"] == 1
    assert report["dropped_too_hard"] == 1


def test_table_generator_markdown_and_latex(tmp_path: Path) -> None:
    base_json = tmp_path / "baseline.json"
    brier_json = tmp_path / "grpo_brier.json"

    write_json(
        base_json,
        {
            "metadata": {"arm": "base", "perturbation": "none", "severity": 0.0},
            "datasets": {"vqa_rad_test": {"accuracy": 0.50}},
            "overall": {
                "accuracy": 0.50,
                "ece": 0.22,
                "brier": 0.31,
                "auroc": 0.55,
                "selective_acc_80": 0.55,
            },
        },
    )
    write_json(
        brier_json,
        {
            "metadata": {"arm": "grpo_brier", "perturbation": "none", "severity": 0.0},
            "datasets": {"vqa_rad_test": {"accuracy": 0.90}},
            "overall": {
                "accuracy": 0.90,
                "ece": 0.05,
                "brier": 0.10,
                "auroc": 0.88,
                "selective_acc_80": 0.95,
            },
        },
    )

    # Paired predictions with 10 discordant improvements -> p < 0.01 (**)
    base_preds = [
        PredictionRecord(f"id_{i}", "vqa_rad_test", "yes", "no", 0.9, "", False, True).to_dict()
        for i in range(10)
    ]
    brier_preds = [
        PredictionRecord(f"id_{i}", "vqa_rad_test", "yes", "yes", 0.9, "", True, True).to_dict()
        for i in range(10)
    ]
    write_jsonl(tmp_path / "baseline_predictions.jsonl", base_preds)
    write_jsonl(tmp_path / "grpo_brier_predictions.jsonl", brier_preds)

    ds_names, rows = build_comparison_rows([base_json, brier_json], baseline_file=base_json)
    md = render_markdown_table(ds_names, rows)
    tex = render_latex_table(ds_names, rows)

    assert "vqa_rad_test Acc" in md
    assert "90.0%**" in md
    assert r"\toprule" in tex
    assert r"90.0\%$^{**}$" in tex
