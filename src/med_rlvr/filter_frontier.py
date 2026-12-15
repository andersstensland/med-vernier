"""Capability-frontier prompt filtering (inspired by TraceMed AutoData methodology).

In GRPO, prompts where all G rollouts are correct (pass@G = 1.0) or all wrong
(pass@G = 0.0) produce identically zero group advantage — wasting GPU compute.
This module selects strictly intermediate-difficulty prompts (0 < correct/k < 1).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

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
    args = parser.parse_args(argv)

    rows = read_jsonl(args.rollouts)
    pass_counts = build_pass_counts_from_rollouts(rows)
    kept_ids, report = select_frontier_ids(
        pass_counts, min_rate=args.min_rate, max_rate=args.max_rate
    )
    payload = {"report": report, "frontier_ids": kept_ids}
    write_json(Path(args.output), payload)
    print(
        f"Frontier filter: kept {report['kept_frontier']}/{report['total_prompts']} "
        f"({report['retention_rate']:.1%}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
