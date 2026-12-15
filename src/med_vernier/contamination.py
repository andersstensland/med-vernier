"""Train-vs-eval contamination detection (exact match + N-gram word shingle overlap)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

from .schema import MedicalExample

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_for_dedup(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _example_fingerprint_text(ex: MedicalExample) -> str:
    parts = [ex.question]
    if ex.context:
        parts.append(ex.context)
    if ex.choices:
        parts.extend(str(v) for _, v in sorted(ex.choices.items()))
    return " ".join(parts)


def filter_contaminated(
    train_examples: Sequence[MedicalExample],
    eval_examples: Sequence[MedicalExample],
    ngram_n: int = 13,
) -> tuple[list[MedicalExample], dict[str, Any]]:
    """Drop any train example matching an eval example by exact question or N-gram overlap."""
    eval_exact: set[str] = set()
    eval_ngrams: set[tuple[str, ...]] = set()
    for ex in eval_examples:
        q_norm = normalize_for_dedup(ex.question)
        if q_norm:
            eval_exact.add(q_norm)
        full_text = _example_fingerprint_text(ex)
        eval_ngrams.update(word_ngrams(full_text, n=ngram_n))

    clean: list[MedicalExample] = []
    flagged_exact: list[str] = []
    flagged_ngram: list[str] = []
    removed_by_dataset: Counter[str] = Counter()

    for ex in train_examples:
        q_norm = normalize_for_dedup(ex.question)
        if q_norm and q_norm in eval_exact:
            flagged_exact.append(ex.id)
            removed_by_dataset[ex.dataset] += 1
            continue
        tr_ngrams = word_ngrams(_example_fingerprint_text(ex), n=ngram_n)
        if tr_ngrams and (tr_ngrams & eval_ngrams):
            flagged_ngram.append(ex.id)
            removed_by_dataset[ex.dataset] += 1
            continue
        clean.append(ex)

    report = {
        "ngram_n": ngram_n,
        "train_total": len(train_examples),
        "eval_total": len(eval_examples),
        "train_kept": len(clean),
        "train_removed": len(train_examples) - len(clean),
        "removed_exact_count": len(flagged_exact),
        "removed_ngram_count": len(flagged_ngram),
        "removed_by_dataset": dict(removed_by_dataset),
        "flagged_exact_ids": flagged_exact,
        "flagged_ngram_ids": flagged_ngram,
    }
    return clean, report
