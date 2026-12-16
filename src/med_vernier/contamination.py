"""Train-vs-eval contamination detection (perceptual image dHash + exact/N-gram text overlap)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from .schema import MedicalExample, read_json

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_for_dedup(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def dhash_image(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a pure-Python/PIL perceptual difference hash (dHash) as a hex string."""
    if hash_size <= 0:
        raise ValueError("hash_size must be positive")
    resample = (
        Image.Resampling.LANCZOS
        if hasattr(Image, "Resampling")
        else Image.LANCZOS  # type: ignore[attr-defined]
    )
    gray = img.convert("L").resize((hash_size + 1, hash_size), resample)
    pixels = list(
        gray.get_flattened_data()
        if hasattr(gray, "get_flattened_data")
        else gray.getdata()
    )
    bits = 0
    row_width = hash_size + 1
    for y in range(hash_size):
        row_offset = y * row_width
        for x in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_offset + x] > pixels[row_offset + x + 1] else 0)
    hex_width = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_width}x}"


def hamming_distance(h1: str, h2: str) -> int:
    """Return Hamming distance (bit differences) between two equal-length hex hashes."""
    if len(h1) != len(h2):
        raise ValueError(f"Hash length mismatch: {len(h1)} vs {len(h2)}")
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def _example_fingerprint_text(ex: MedicalExample) -> str:
    parts = [ex.question]
    if ex.context:
        parts.append(ex.context)
    if ex.choices:
        parts.extend(str(v) for _, v in sorted(ex.choices.items()))
    return " ".join(parts)


def _example_image_hashes(ex: MedicalExample, hash_size: int = 8) -> list[str]:
    imgs = (
        list(ex.images)
        if getattr(ex, "images", None)
        else ([ex.image] if ex.image is not None else [])
    )
    return [dhash_image(img, hash_size=hash_size) for img in imgs if isinstance(img, Image.Image)]


def filter_contaminated(
    train_examples: Sequence[MedicalExample],
    eval_examples: Sequence[MedicalExample],
    ngram_n: int = 13,
    image_hamming_threshold: int = 4,
    min_exact_question_words: int = 8,
    hash_size: int = 8,
) -> tuple[list[MedicalExample], dict[str, Any]]:
    """Drop train examples leaking eval items via image dHash, exact question, or N-gram overlap.

    For multimodal examples, leaks are detected via near-duplicate image hash
    (Hamming <= ``image_hamming_threshold``) OR ``(image_hash, normalized_question)``
    so short generic VQA questions (e.g. ``"is this normal?"``) on distinct images
    are not falsely purged. Text examples and long questions (>= ``min_exact_question_words``
    words) additionally use exact question matching, and all examples use N-gram
    word-shingle dedup.
    """
    eval_text_exact: set[str] = set()
    eval_long_exact: set[str] = set()
    eval_ngrams: set[tuple[str, ...]] = set()
    eval_image_hashes: set[str] = set()
    eval_image_question_pairs: set[tuple[str, str]] = set()

    for ex in eval_examples:
        q_norm = normalize_for_dedup(ex.question)
        q_words = len(q_norm.split()) if q_norm else 0
        if q_norm:
            if ex.modality == "text":
                eval_text_exact.add(q_norm)
            if q_words >= min_exact_question_words:
                eval_long_exact.add(q_norm)
        full_text = _example_fingerprint_text(ex)
        eval_ngrams.update(word_ngrams(full_text, n=ngram_n))

        if ex.modality == "multimodal":
            for img_hash in _example_image_hashes(ex, hash_size=hash_size):
                eval_image_hashes.add(img_hash)
                if q_norm:
                    eval_image_question_pairs.add((img_hash, q_norm))

    clean: list[MedicalExample] = []
    flagged_image: list[str] = []
    flagged_exact: list[str] = []
    flagged_ngram: list[str] = []
    removed_by_dataset: Counter[str] = Counter()

    for ex in train_examples:
        q_norm = normalize_for_dedup(ex.question)
        q_words = len(q_norm.split()) if q_norm else 0

        if ex.modality == "multimodal" and eval_image_hashes:
            tr_hashes = _example_image_hashes(ex, hash_size=hash_size)
            image_leak = False
            for h in tr_hashes:
                if (q_norm and (h, q_norm) in eval_image_question_pairs) or (
                    h in eval_image_hashes
                ):
                    image_leak = True
                    break
                if any(
                    hamming_distance(h, eh) <= image_hamming_threshold
                    for eh in eval_image_hashes
                ):
                    image_leak = True
                    break
            if image_leak:
                flagged_image.append(ex.id)
                removed_by_dataset[ex.dataset] += 1
                continue

        if q_norm:
            if ex.modality == "text" and (q_norm in eval_text_exact or q_norm in eval_long_exact):
                flagged_exact.append(ex.id)
                removed_by_dataset[ex.dataset] += 1
                continue
            if (
                ex.modality == "multimodal"
                and q_words >= min_exact_question_words
                and (q_norm in eval_long_exact or q_norm in eval_text_exact)
            ):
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
        "image_hamming_threshold": image_hamming_threshold,
        "min_exact_question_words": min_exact_question_words,
        "train_total": len(train_examples),
        "eval_total": len(eval_examples),
        "train_kept": len(clean),
        "train_removed": len(train_examples) - len(clean),
        "removed_image_count": len(flagged_image),
        "removed_exact_count": len(flagged_exact),
        "removed_ngram_count": len(flagged_ngram),
        "removed_by_dataset": dict(removed_by_dataset),
        "flagged_image_ids": flagged_image,
        "flagged_exact_ids": flagged_exact,
        "flagged_ngram_ids": flagged_ngram,
    }
    return clean, report


def load_excluded_ids(path: str | Path) -> set[str]:
    """Load flagged/excluded example IDs from a contamination report JSON or JSON ID list."""
    payload = read_json(Path(path))
    if isinstance(payload, list):
        return {str(x) for x in payload}
    if isinstance(payload, dict):
        excluded: set[str] = set()
        id_keys = (
            "flagged_image_ids",
            "flagged_exact_ids",
            "flagged_ngram_ids",
            "removed_ids",
            "excluded_ids",
        )
        found_any = False
        for key in id_keys:
            if key in payload:
                found_any = True
                val = payload[key]
                if isinstance(val, list):
                    excluded.update(str(x) for x in val)
        if found_any:
            return excluded
    raise ValueError(
        f"Unsupported excluded-IDs JSON format at {path}: expected a list of IDs or "
        "a contamination_report.json dict containing flagged_*_ids / excluded_ids."
    )
