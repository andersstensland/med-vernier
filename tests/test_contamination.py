"""Tests for perceptual image dHash and exact/13-gram train/eval contamination filtering."""

from PIL import Image, ImageDraw

from med_vernier.contamination import (
    dhash_image,
    filter_contaminated,
    hamming_distance,
)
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


def _patterned_image(pattern: str) -> Image.Image:
    """Create distinct high-contrast synthetic images with well-separated dHashes."""
    img = Image.new("RGB", (64, 64), color=(20, 20, 20))
    draw = ImageDraw.Draw(img)
    if pattern == "horizontal_bars":
        for x in range(0, 64, 8):
            color = (230, 230, 230) if (x // 8) % 2 == 0 else (30, 30, 30)
            draw.rectangle([x, 0, x + 7, 63], fill=color)
    elif pattern == "diagonal_box":
        draw.rectangle([4, 4, 30, 60], fill=(240, 240, 240))
        draw.ellipse([34, 10, 60, 54], fill=(160, 160, 160))
    elif pattern == "checker":
        for y in range(0, 64, 16):
            for x in range(0, 64, 16):
                if ((x // 16) + (y // 16)) % 2 == 0:
                    draw.rectangle([x, y, x + 15, y + 15], fill=(245, 245, 245))
    return img


def test_dhash_identical_near_duplicate_and_distinct() -> None:
    img_a = _patterned_image("horizontal_bars")
    img_b = _patterned_image("diagonal_box")

    h_a = dhash_image(img_a)
    h_b = dhash_image(img_b)
    assert len(h_a) == 16
    assert hamming_distance(h_a, h_a) == 0
    assert hamming_distance(h_a, h_b) > 4

    # Slight brightness tweak -> near-duplicate (Hamming <= 4)
    img_a_near = img_a.point(lambda p: min(255, int(p * 0.95) + 3))
    h_a_near = dhash_image(img_a_near)
    assert hamming_distance(h_a, h_a_near) <= 4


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


def test_multimodal_dhash_dedup_without_false_positive_short_question_purging() -> None:
    eval_img = _patterned_image("horizontal_bars")
    distinct_img = _patterned_image("diagonal_box")
    near_dup_img = eval_img.point(lambda p: min(255, int(p * 0.96) + 2))

    eval_set = [
        MedicalExample(
            id="ev_mm_1",
            dataset="vqa_rad_test",
            modality="multimodal",
            question="Is this normal?",
            answer="yes",
            answer_type="yesno",
            image=eval_img,
        ),
        MedicalExample(
            id="ev_mm_long",
            dataset="vqa_rad_test",
            modality="multimodal",
            question="Is there a right sided pleural effusion visible on this chest radiograph?",
            answer="yes",
            answer_type="yesno",
            image=_patterned_image("checker"),
        ),
    ]

    train_set = [
        # Short generic question on a DISTINCT image -> MUST BE KEPT
        MedicalExample(
            id="tr_short_distinct",
            dataset="vqa_rad_train",
            modality="multimodal",
            question="Is this normal?",
            answer="no",
            answer_type="yesno",
            image=distinct_img,
        ),
        # Near-duplicate image with a DIFFERENT question -> MUST BE REMOVED (image leak)
        MedicalExample(
            id="tr_img_leak",
            dataset="vqa_rad_train",
            modality="multimodal",
            question="Is there cardiomegaly?",
            answer="yes",
            answer_type="yesno",
            image=near_dup_img,
        ),
        # Long question (>= 8 words) matching eval exactly on a distinct image -> REMOVED (exact)
        MedicalExample(
            id="tr_long_exact",
            dataset="vqa_rad_train",
            modality="multimodal",
            question="Is there a right sided pleural effusion visible on this chest radiograph?",
            answer="yes",
            answer_type="yesno",
            image=distinct_img,
        ),
    ]

    clean, report = filter_contaminated(train_set, eval_set)
    assert [e.id for e in clean] == ["tr_short_distinct"]
    assert report["removed_image_count"] == 1
    assert report["flagged_image_ids"] == ["tr_img_leak"]
    assert report["removed_exact_count"] == 1
    assert report["flagged_exact_ids"] == ["tr_long_exact"]
