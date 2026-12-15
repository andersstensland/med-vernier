"""Tests for exact-match and 13-gram train/eval contamination filtering."""

from med_vernier.contamination import filter_contaminated
from med_vernier.schema import MedicalExample


def _ex(ex_id: str, ds: str, q: str) -> MedicalExample:
    return MedicalExample(
        id=ex_id,
        dataset=ds,
        modality="text",
        question=q,
        answer="yes",
        answer_type="yesno",
    )


def test_contamination_detects_exact_and_13gram_and_keeps_clean() -> None:
    eval_q = (
        "A 62 year old patient with hypertension presents to the emergency department "
        "with acute substernal chest pain radiating to the left arm."
    )
    eval_set = [_ex("ev_1", "medqa_test", eval_q)]

    train_set = [
        # Exact match (different punctuation/case)
        _ex("tr_exact", "medqa_train", eval_q.upper() + "???"),
        # 13-gram overlap embedded inside a longer vignette
        _ex(
            "tr_ngram",
            "medqa_train",
            "In this clinical vignette: " + eval_q + " What is the next step?",
        ),
        # Completely unrelated clean item
        _ex(
            "tr_clean",
            "vqa_rad_train",
            "Is there a pneumothorax visible in the right hemithorax?",
        ),
    ]

    clean, report = filter_contaminated(train_set, eval_set, ngram_n=13)
    assert [e.id for e in clean] == ["tr_clean"]
    assert report["train_total"] == 3
    assert report["train_kept"] == 1
    assert report["train_removed"] == 2
    assert report["removed_exact_count"] == 1
    assert report["removed_ngram_count"] == 1
    assert report["flagged_exact_ids"] == ["tr_exact"]
    assert report["flagged_ngram_ids"] == ["tr_ngram"]
