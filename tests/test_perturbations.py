"""Tests for deterministic clinical image & text perturbations."""

import numpy as np
from PIL import Image

from med_vernier.perturbations import (
    PERTURBATIONS,
    apply_perturbation,
    blank_image,
    contrast_shift,
    degraded_image,
    noisy_text,
    sensor_noise,
)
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


def test_new_perturbations_sensor_contrast_and_blank() -> None:
    for name in ("sensor-noise", "contrast-shift", "blank-image"):
        assert name in PERTURBATIONS

    # Smooth gradient image so contrast/gamma and sensor noise visibly change pixels
    grad = np.tile(np.linspace(20, 235, 64, dtype=np.uint8), (64, 1))
    img = Image.fromarray(np.stack([grad, grad, grad], axis=-1), mode="RGB")

    # sensor-noise: deterministic & identity at 0
    sn0 = sensor_noise(img, severity=0.0, seed=42, example_id="e1")
    assert np.array_equal(np.asarray(sn0), np.asarray(img))
    sn1 = sensor_noise(img, severity=0.5, seed=42, example_id="e1")
    sn2 = sensor_noise(img, severity=0.5, seed=42, example_id="e1")
    assert sn1.size == img.size
    assert np.array_equal(np.asarray(sn1), np.asarray(sn2))
    assert not np.array_equal(np.asarray(sn1), np.asarray(img))

    # contrast-shift: deterministic & identity at 0
    cs0 = contrast_shift(img, severity=0.0, seed=42, example_id="e1")
    assert np.array_equal(np.asarray(cs0), np.asarray(img))
    cs1 = contrast_shift(img, severity=0.6, seed=42, example_id="e1")
    cs2 = contrast_shift(img, severity=0.6, seed=42, example_id="e1")
    assert cs1.size == img.size
    assert np.array_equal(np.asarray(cs1), np.asarray(cs2))
    assert not np.array_equal(np.asarray(cs1), np.asarray(img))

    # blank-image: all-128 gray control
    blk = blank_image(img, severity=1.0)
    assert blk.size == img.size
    assert np.all(np.asarray(blk) == 128)


def test_apply_perturbation_supports_images_list_without_mutation() -> None:
    img1 = _checkerboard(32)
    img2 = _checkerboard(32)
    ex = MedicalExample(
        id="multi_1",
        dataset="medxpertqa_mm_test",
        modality="multimodal",
        question="Which lesion is present?",
        answer="A",
        answer_type="mcq",
        image=img1,
    )
    # Attach multi-image list dynamically (supports both schema with/without images field)
    setattr(ex, "images", [img1, img2])
    orig1 = np.asarray(img1).copy()
    orig2 = np.asarray(img2).copy()

    for pname in ("sensor-noise", "contrast-shift", "blank-image"):
        out = apply_perturbation(ex, perturbation=pname, severity=0.8, seed=42)
        out_imgs = getattr(out, "images")
        assert len(out_imgs) == 2
        assert np.array_equal(np.asarray(ex.image), orig1)
        assert np.array_equal(np.asarray(getattr(ex, "images")[0]), orig1)
        assert np.array_equal(np.asarray(getattr(ex, "images")[1]), orig2)
        if pname == "blank-image":
            assert np.all(np.asarray(out.image) == 128)
            assert np.all(np.asarray(out_imgs[0]) == 128)
            assert np.all(np.asarray(out_imgs[1]) == 128)
        else:
            assert not np.array_equal(np.asarray(out.image), orig1)
            assert not np.array_equal(np.asarray(out_imgs[0]), orig1)
