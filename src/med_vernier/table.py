"""Generate Markdown and LaTeX (booktabs) paper comparison tables from eval JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

from .metrics import mcnemar_exact_pvalue
from .schema import PredictionRecord, read_json, read_jsonl


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "--"
    return f"{val * 100:.1f}%"


def _fmt_float(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return "--"
    return f"{val:.{digits}f}"


def _paired_pvalues(
    baseline_preds_path: Optional[Path],
    arm_preds_path: Optional[Path],
) -> dict[str, float]:
    if not baseline_preds_path or not arm_preds_path:
        return {}
    if not baseline_preds_path.exists() or not arm_preds_path.exists():
        return {}

    base_rows = [PredictionRecord.from_dict(r) for r in read_jsonl(baseline_preds_path)]
    arm_rows = [PredictionRecord.from_dict(r) for r in read_jsonl(arm_preds_path)]

    base_by_ds: dict[str, dict[str, bool]] = {}
    for r in base_rows:
        base_by_ds.setdefault(r.dataset, {})[r.id] = r.correct

    arm_by_ds: dict[str, dict[str, bool]] = {}
    for r in arm_rows:
        arm_by_ds.setdefault(r.dataset, {})[r.id] = r.correct

    pvals: dict[str, float] = {}
    for ds, b_map in base_by_ds.items():
        a_map = arm_by_ds.get(ds, {})
        common = sorted(set(b_map.keys()) & set(a_map.keys()))
        if not common:
            continue
        pvals[ds] = mcnemar_exact_pvalue(
            [b_map[i] for i in common],
            [a_map[i] for i in common],
        )
    return pvals


def build_comparison_rows(
    summary_files: list[Path],
    baseline_file: Optional[Path] = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Load arm summary JSONs and align datasets + optional McNemar p-values."""
    arms: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(summary_files):
        data = read_json(path)
        if "datasets" in data and "metadata" in data:
            arms.append((path, data))

    dataset_names: list[str] = []
    for _, data in arms:
        for ds in data["datasets"].keys():
            if ds not in dataset_names:
                dataset_names.append(ds)

    base_preds = (
        baseline_file.with_name(f"{baseline_file.stem}_predictions.jsonl")
        if baseline_file
        else None
    )

    rows: list[dict[str, Any]] = []
    for path, data in arms:
        meta = data["metadata"]
        arm_name = meta.get("arm", path.stem)
        perturb = meta.get("perturbation", "none")
        severity = meta.get("severity", 0.0)
        label = arm_name if perturb == "none" else f"{arm_name} ({perturb}@{severity:.2f})"

        arm_preds = path.with_name(f"{path.stem}_predictions.jsonl")
        pvals = (
            _paired_pvalues(base_preds, arm_preds)
            if baseline_file and path.resolve() != baseline_file.resolve()
            else {}
        )

        row: dict[str, Any] = {
            "arm": label,
            "datasets": data["datasets"],
            "overall": data.get("overall", {}),
            "pvalues": pvals,
        }
        rows.append(row)
    return dataset_names, rows


def render_markdown_table(
    dataset_names: list[str], rows: list[dict[str, Any]]
) -> str:
    headers = (
        ["Arm"]
        + [f"{ds} Acc" for ds in dataset_names]
        + ["Overall Acc", "ECE ↓", "Brier ↓", "AUROC ↑", "Sel@80% ↑"]
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        cells = [row["arm"]]
        for ds in dataset_names:
            stats = row["datasets"].get(ds)
            if not stats:
                cells.append("--")
            else:
                acc_str = _fmt_pct(stats.get("accuracy"))
                pval = row["pvalues"].get(ds)
                if pval is not None and pval < 0.01:
                    acc_str += "**"
                elif pval is not None and pval < 0.05:
                    acc_str += "*"
                cells.append(acc_str)
        ov = row["overall"]
        cells.extend(
            [
                _fmt_pct(ov.get("accuracy")),
                _fmt_float(ov.get("ece")),
                _fmt_float(ov.get("brier")),
                _fmt_float(ov.get("auroc")),
                _fmt_pct(ov.get("selective_acc_80")),
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("*McNemar exact test vs. baseline: `*` p < 0.05, `**` p < 0.01.*")
    return "\n".join(lines) + "\n"


def render_latex_table(
    dataset_names: list[str], rows: list[dict[str, Any]]
) -> str:
    col_spec = "l" + "r" * (len(dataset_names) + 5)
    escaped_ds = [ds.replace("_", r"\_") for ds in dataset_names]
    header = (
        "Arm & "
        + " & ".join(escaped_ds)
        + r" & Overall & ECE $\downarrow$ & Brier $\downarrow$ & AUROC $\uparrow$ & Sel@80\% $\uparrow$ \\"
    )
    body_lines: list[str] = []
    for row in rows:
        arm_tex = str(row["arm"]).replace("_", r"\_")
        cells = [arm_tex]
        for ds in dataset_names:
            stats = row["datasets"].get(ds)
            if not stats:
                cells.append("--")
            else:
                acc = _fmt_pct(stats.get("accuracy")).replace("%", r"\%")
                pval = row["pvalues"].get(ds)
                if pval is not None and pval < 0.01:
                    acc += r"$^{**}$"
                elif pval is not None and pval < 0.05:
                    acc += r"$^{*}$"
                cells.append(acc)
        ov = row["overall"]
        cells.extend(
            [
                _fmt_pct(ov.get("accuracy")).replace("%", r"\%"),
                _fmt_float(ov.get("ece")),
                _fmt_float(ov.get("brier")),
                _fmt_float(ov.get("auroc")),
                _fmt_pct(ov.get("selective_acc_80")).replace("%", r"\%"),
            ]
        )
        body_lines.append(" & ".join(cells) + r" \\")

    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Multimodal medical VQA accuracy and calibration across post-training arms. $^{*}p<0.05$, $^{**}p<0.01$ (exact McNemar test vs. baseline).}",
            r"\label{tab:main-results}",
            r"\end{table}",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build Markdown and LaTeX paper tables from evaluation JSON summaries."
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--baseline", default="results/baseline.json")
    parser.add_argument("--out-md", default="results/paper_table.md")
    parser.add_argument("--out-tex", default="results/paper_table.tex")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    summary_files = [
        p for p in results_dir.glob("*.json") if not p.name.endswith("_report.json")
    ]
    baseline_path = Path(args.baseline) if args.baseline else None
    if baseline_path and not baseline_path.exists():
        baseline_path = None

    dataset_names, rows = build_comparison_rows(summary_files, baseline_path)
    md = render_markdown_table(dataset_names, rows)
    tex = render_latex_table(dataset_names, rows)

    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_tex).write_text(tex, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
