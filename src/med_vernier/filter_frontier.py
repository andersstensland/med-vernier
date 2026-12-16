"""Capability-frontier prompt filtering (pass@k active curriculum).

In GRPO, prompts where all G rollouts are correct (pass@G = 1.0) or all wrong
(pass@G = 0.0) produce identically zero group advantage — wasting GPU compute.
This module selects strictly intermediate-difficulty prompts (0 < correct/k < 1).
"""

from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .contamination import load_excluded_ids
from .schema import read_jsonl, write_json


def select_frontier_ids(
    pass_counts: dict[str, tuple[int, int]],
    min_rate: float = 0.0,
    max_rate: float = 1.0,
) -> tuple[list[str], dict[str, Any]]:
    """Keep example IDs whose empirical pass rate satisfies min_rate < rate < max_rate."""
    kept: list[str] = []
    dropped_too_hard = 0
    dropped_too_easy = 0
    dropped_empty = 0

    for ex_id in sorted(pass_counts.keys()):
        correct, total = pass_counts[ex_id]
        if total <= 0:
            dropped_empty += 1
            continue
        rate = correct / total
        if rate <= min_rate:
            dropped_too_hard += 1
        elif rate >= max_rate:
            dropped_too_easy += 1
        else:
            kept.append(ex_id)

    total_items = len(pass_counts)
    report = {
        "total_prompts": total_items,
        "kept_frontier": len(kept),
        "retention_rate": round(len(kept) / total_items, 6) if total_items else 0.0,
        "dropped_too_hard": dropped_too_hard,
        "dropped_too_easy": dropped_too_easy,
        "dropped_empty": dropped_empty,
        "min_rate_exclusive": min_rate,
        "max_rate_exclusive": max_rate,
    }
    return kept, report


def select_stratified_frontier_ids(
    pass_counts: dict[str, tuple[int, int]],
    min_rate: float = 0.0,
    max_rate: float = 1.0,
    anchor_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[list[str], dict[str, Any]]:
    """Keep frontier items (min_rate < rate < max_rate) plus balanced easy/hard anchors."""
    if not (0.0 <= anchor_fraction < 1.0):
        raise ValueError(
            f"anchor_fraction must be in [0, 1), got {anchor_fraction}"
        )

    frontier: list[str] = []
    too_hard: list[str] = []
    too_easy: list[str] = []
    dropped_empty = 0

    for ex_id in sorted(pass_counts.keys()):
        correct, total = pass_counts[ex_id]
        if total <= 0:
            dropped_empty += 1
            continue
        rate = correct / total
        if rate <= min_rate:
            too_hard.append(ex_id)
        elif rate >= max_rate:
            too_easy.append(ex_id)
        else:
            frontier.append(ex_id)

    easy_anchors: list[str] = []
    hard_anchors: list[str] = []
    if anchor_fraction > 0.0 and frontier and (too_easy or too_hard):
        target_anchors = int(
            math.ceil(len(frontier) * anchor_fraction / (1.0 - anchor_fraction))
        )
        half = target_anchors // 2
        n_easy = min(len(too_easy), half)
        n_hard = min(len(too_hard), target_anchors - n_easy)
        # If one pool had fewer items than half, top up from the other pool
        if n_easy + n_hard < target_anchors:
            n_easy = min(len(too_easy), target_anchors - n_hard)
        rng = random.Random(seed)
        if n_easy > 0:
            easy_anchors = sorted(rng.sample(too_easy, n_easy))
        if n_hard > 0:
            hard_anchors = sorted(rng.sample(too_hard, n_hard))

    kept = sorted(frontier + easy_anchors + hard_anchors)
    total_items = len(pass_counts)
    report = {
        "total_prompts": total_items,
        "kept_frontier": len(frontier),
        "kept_easy_anchors": len(easy_anchors),
        "kept_hard_anchors": len(hard_anchors),
        "kept_total": len(kept),
        "retention_rate": round(len(kept) / total_items, 6) if total_items else 0.0,
        "dropped_too_hard": len(too_hard) - len(hard_anchors),
        "dropped_too_easy": len(too_easy) - len(easy_anchors),
        "dropped_empty": dropped_empty,
        "min_rate_exclusive": min_rate,
        "max_rate_exclusive": max_rate,
        "anchor_fraction": anchor_fraction,
        "seed": seed,
    }
    return kept, report


def build_pass_counts_from_rollouts(
    rows: list[dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    """Aggregate repeated rollout prediction JSONL rows into {id: (correct, total)}."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        ex_id = str(row["id"])
        counts[ex_id][1] += 1
        if bool(row.get("correct", False)):
            counts[ex_id][0] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Filter training prompts to capability-frontier items (0 < pass@k < 1)."
    )
    parser.add_argument(
        "--rollouts",
        required=True,
        help="Path to multi-sample rollout predictions JSONL.",
    )
    parser.add_argument(
        "--output",
        default="data/frontier_train_ids.json",
        help="Output JSON path containing kept IDs and filtering summary.",
    )
    parser.add_argument("--min-rate", type=float, default=0.0)
    parser.add_argument("--max-rate", type=float, default=1.0)
    parser.add_argument(
        "--stratified-anchor-fraction",
        type=float,
        default=0.0,
        help="Optional fraction of kept prompts allocated to balanced easy/hard anchors (0.0 disables).",
    )
    parser.add_argument(
        "--exclude-ids-from",
        default=None,
        help="Optional contamination_report.json or JSON list of IDs to exclude before frontier selection.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rows = read_jsonl(args.rollouts)
    excluded_prompt_count = 0
    if args.exclude_ids_from:
        excluded_ids = load_excluded_ids(args.exclude_ids_from)
        raw_prompt_ids = {str(r["id"]) for r in rows}
        rows = [r for r in rows if str(r["id"]) not in excluded_ids]
        excluded_prompt_count = len(raw_prompt_ids & excluded_ids)
    pass_counts = build_pass_counts_from_rollouts(rows)
    if args.stratified_anchor_fraction > 0.0:
        kept_ids, report = select_stratified_frontier_ids(
            pass_counts,
            min_rate=args.min_rate,
            max_rate=args.max_rate,
            anchor_fraction=args.stratified_anchor_fraction,
            seed=args.seed,
        )
    else:
        kept_ids, report = select_frontier_ids(
            pass_counts, min_rate=args.min_rate, max_rate=args.max_rate
        )
    if args.exclude_ids_from:
        report["excluded_contaminated_prompts"] = excluded_prompt_count
        report["exclude_ids_from"] = str(args.exclude_ids_from)
    payload = {"report": report, "frontier_ids": kept_ids}
    write_json(Path(args.output), payload)
    kept_n = report.get("kept_total", report["kept_frontier"])
    print(
        f"Frontier filter: kept {kept_n}/{report['total_prompts']} "
        f"({report['retention_rate']:.1%}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
