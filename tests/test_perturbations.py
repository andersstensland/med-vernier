"""Tests for deterministic clinical image & text perturbations."""

import numpy as np
from PIL import Image

from med_vernier.perturbations import apply_perturbation, degraded_image, noisy_text
from med_vernier.schema import MedicalExample


def _checkerboard(size: int = 64) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[::2, ::2] = 255
    arr[1::2, 1::2] = 255
    return Image.fromarray(arr, mode="RGB")


def test_degraded_image_preserves_size_and_identity_at_zero() -> None:
    img = _checkerboard(64)
    same = degraded_image(img, severity=0.0)
    assert same.size == img.size
    assert np.array_equal(np.asarray(same), np.asarray(img))

    deg = degraded_image(img, severity=0.5)
    assert deg.size == img.size
    assert not np.array_equal(np.asarray(deg), np.asarray(img))
    # Deterministic
    deg2 = degraded_image(img, severity=0.5)
    assert np.array_equal(np.asarray(deg), np.asarray(deg2))


def test_noisy_text_is_deterministic_and_non_empty() -> None:
    q = "Is there cardiomegaly or pleural effusion visible on this chest radiograph?"
    assert noisy_text(q, severity=0.0, seed=42, example_id="ex1") == q

    out1 = noisy_text(q, severity=0.6, seed=42, example_id="ex1")
    out2 = noisy_text(q, severity=0.6, seed=42, example_id="ex1")
    assert out1 == out2
    assert out1 != q
    assert len(out1.strip()) > 0


def test_apply_perturbation_does_not_mutate_original() -> None:
    img = _checkerboard(32)
    ex = MedicalExample(
        id="mm_1",
        dataset="vqa_rad_test",
        modality="multimodal",
        question="Is the trachea midline on this chest X-ray?",
        answer="yes",
        answer_type="yesno",
        image=img,
    )
    orig_arr = np.asarray(ex.image).copy()
    orig_q = ex.question

    p_img = apply_perturbation(ex, perturbation="degraded-image", severity=0.7, seed=42)
    p_txt = apply_perturbation(ex, perturbation="noisy-text", severity=0.7, seed=42)

    assert np.array_equal(np.asarray(ex.image), orig_arr)
    assert ex.question == orig_q
    assert not np.array_equal(np.asarray(p_img.image), orig_arr)
    assert p_txt.question != orig_q
