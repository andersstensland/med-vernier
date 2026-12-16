"""Tests for AutoData frontier filtering and Markdown/LaTeX paper table generation."""

from pathlib import Path

from med_vernier.filter_frontier import (
    build_pass_counts_from_rollouts,
    select_frontier_ids,
    select_stratified_frontier_ids,
)
from med_vernier.schema import PredictionRecord, write_json, write_jsonl
from med_vernier.table import (
    build_comparison_rows,
    discover_summary_files,
    render_latex_table,
    render_markdown_table,
)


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
    assert "Macro Acc" in md
    assert "AdaECE ↓" in md
    assert "AURC ↓" in md
    assert "90.0%**" in md
    assert r"\toprule" in tex
    assert r"Macro Acc" in tex
    assert r"AdaECE" in tex
    assert r"AURC" in tex
    assert r"90.0\%$^{**}$" in tex


def test_select_stratified_frontier_ids_keeps_balanced_anchors() -> None:
    pass_counts = {
        **{f"easy_{i}": (4, 4) for i in range(10)},
        **{f"hard_{i}": (0, 4) for i in range(10)},
        **{f"mid_{i}": (2, 4) for i in range(10)},
    }
    kept, report = select_stratified_frontier_ids(
        pass_counts, anchor_fraction=0.2, seed=42
    )
    assert report["kept_frontier"] == 10
    assert report["kept_easy_anchors"] > 0
    assert report["kept_hard_anchors"] > 0
    assert abs(report["kept_easy_anchors"] - report["kept_hard_anchors"]) <= 1
    assert report["kept_total"] == len(kept)
    # Deterministic with same seed
    kept2, _ = select_stratified_frontier_ids(pass_counts, anchor_fraction=0.2, seed=42)
    assert kept == kept2


def test_table_excludes_smoke_and_report_and_applies_holm_bonferroni(tmp_path: Path) -> None:
    # Exclusion test
    for name in ("baseline.json", "grpo_brier.json", "smoke_eval.json", "frontier_report.json"):
        write_json(tmp_path / name, {"ok": True})
    found = [p.name for p in discover_summary_files(tmp_path)]
    assert found == ["baseline.json", "grpo_brier.json"]

    # Macro Acc & Holm-Bonferroni across 2 datasets
    base_json = tmp_path / "baseline.json"
    arm_json = tmp_path / "grpo_brier.json"
    write_json(
        base_json,
        {
            "metadata": {"arm": "base", "perturbation": "none", "severity": 0.0},
            "datasets": {"ds1": {"accuracy": 0.50}, "ds2": {"accuracy": 0.50}},
            "overall": {"accuracy": 0.50, "ada_ece": 0.20, "brier": 0.30, "auroc": 0.55, "aurc": 0.35},
            "macro": {"accuracy": 0.50, "ada_ece": 0.18, "brier": 0.28, "auroc": 0.56, "aurc": 0.33},
        },
    )
    write_json(
        arm_json,
        {
            "metadata": {"arm": "grpo_brier", "perturbation": "none", "severity": 0.0},
            "datasets": {"ds1": {"accuracy": 0.90}, "ds2": {"accuracy": 0.70}},
            "overall": {"accuracy": 0.80, "ada_ece": 0.05, "brier": 0.12, "auroc": 0.88, "aurc": 0.11},
            "macro": {"accuracy": 0.80, "ada_ece": 0.04, "brier": 0.11, "auroc": 0.89, "aurc": 0.10},
        },
    )

    # ds1: 6 discordant wins (raw p = 2 * 0.5^6 = 0.03125); ds2: 0 discordant (raw p = 1.0)
    # With 2 datasets, Holm-Bonferroni doubles ds1 p-value to 0.0625 -> no longer < 0.05!
    base_preds = [
        *[PredictionRecord(f"d1_{i}", "ds1", "yes", "no", 0.5, "", False, True).to_dict() for i in range(6)],
        *[PredictionRecord(f"d2_{i}", "ds2", "yes", "yes", 0.5, "", True, True).to_dict() for i in range(6)],
    ]
    arm_preds = [
        *[PredictionRecord(f"d1_{i}", "ds1", "yes", "yes", 0.9, "", True, True).to_dict() for i in range(6)],
        *[PredictionRecord(f"d2_{i}", "ds2", "yes", "yes", 0.9, "", True, True).to_dict() for i in range(6)],
    ]
    write_jsonl(tmp_path / "baseline_predictions.jsonl", base_preds)
    write_jsonl(tmp_path / "grpo_brier_predictions.jsonl", arm_preds)

    ds_names, rows = build_comparison_rows([base_json, arm_json], baseline_file=base_json)
    arm_row = [r for r in rows if r["arm"] == "grpo_brier"][0]
    assert arm_row["raw_pvalues"]["ds1"] < 0.05
    assert arm_row["pvalues"]["ds1"] >= 0.05  # Holm-Bonferroni adjusted!

    md = render_markdown_table(ds_names, rows)
    assert "90.0%*" not in md  # Adjusted p >= 0.05 suppresses false-positive star
    assert "0.040" in md  # Uses macro AdaECE
    assert "0.100" in md  # Uses macro AURC


def test_frontier_cli_excludes_contaminated_ids_before_anchor_selection(tmp_path: Path) -> None:
    from med_vernier.filter_frontier import main as frontier_main
    from med_vernier.schema import read_json

    rollouts_path = tmp_path / "rollouts.jsonl"
    contam_path = tmp_path / "contamination_report.json"
    out_path = tmp_path / "frontier.json"

    rows = [
        *[{"id": "dirty_easy", "correct": True} for _ in range(8)],
        *[{"id": "dirty_mid", "correct": i < 4} for i in range(8)],
        *[{"id": "clean_easy", "correct": True} for _ in range(8)],
        *[{"id": "clean_hard", "correct": False} for _ in range(8)],
        *[{"id": "clean_mid1", "correct": i < 4} for i in range(8)],
        *[{"id": "clean_mid2", "correct": i < 5} for i in range(8)],
    ]
    write_jsonl(rollouts_path, rows)
    write_json(
        contam_path,
        {
            "flagged_image_ids": ["dirty_easy"],
            "flagged_exact_ids": ["dirty_mid"],
            "flagged_ngram_ids": [],
        },
    )

    frontier_main(
        [
            "--rollouts",
            str(rollouts_path),
            "--exclude-ids-from",
            str(contam_path),
            "--stratified-anchor-fraction",
            "0.33",
            "--output",
            str(out_path),
            "--seed",
            "42",
        ]
    )

    payload = read_json(out_path)
    assert "dirty_easy" not in payload["frontier_ids"]
    assert "dirty_mid" not in payload["frontier_ids"]
    assert payload["report"]["total_prompts"] == 4
    assert payload["report"]["excluded_contaminated_prompts"] == 2
    assert payload["report"]["kept_frontier"] == 2
