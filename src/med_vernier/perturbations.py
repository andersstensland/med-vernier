"""Deterministic clinical degradation perturbations for robustness evaluation.

Every perturbation is pure, non-mutating, and seeded by ``(seed, example.id)`` so
evaluation slices and multi-arm comparisons see identical degraded inputs.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import random
from dataclasses import replace
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter

from .schema import MedicalExample

PERTURBATIONS = (
    "none",
    "degraded-image",
    "sensor-noise",
    "contrast-shift",
    "blank-image",
    "noisy-text",
)

_CHAR_NOISE_RATE = 0.15
_TRUNCATION_FRACTION = 0.35
_DOWNSAMPLE_STRENGTH = 15.0
_BLUR_STRENGTH = 8.0
_SENSOR_NOISE_SIGMA = 50.0
_GAMMA_STRENGTH = 1.2
_CONTRAST_REDUCTION = 0.5
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _check_severity(severity: float) -> float:
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1], got {severity}")
    return severity


def _seed_int(seed: int, example_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{example_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _example_rng(seed: int, example_id: str) -> random.Random:
    return random.Random(_seed_int(seed, example_id))


def degraded_image(image: Image.Image, severity: float) -> Image.Image:
    """Simulate low-resolution, compressed, or motion-blurred clinical scans."""
    _check_severity(severity)
    if severity == 0.0:
        return image.copy()

    w, h = image.size
    factor = 1.0 + severity * _DOWNSAMPLE_STRENGTH
    small_w = max(1, int(round(w / factor)))
    small_h = max(1, int(round(h / factor)))

    down = image.resize((small_w, small_h), Image.Resampling.BICUBIC)
    up = down.resize((w, h), Image.Resampling.BICUBIC)
    blur_radius = severity * _BLUR_STRENGTH
    if blur_radius > 0.0:
        up = up.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return up


def sensor_noise(
    image: Image.Image,
    severity: float,
    seed: int = 42,
    example_id: str = "",
) -> Image.Image:
    """Inject deterministic zero-mean Gaussian sensor noise."""
    _check_severity(severity)
    if severity == 0.0:
        return image.copy()

    arr = np.asarray(image, dtype=np.float32)
    rng = np.random.default_rng(_seed_int(seed, f"sensor:{example_id}"))
    sigma = float(severity) * _SENSOR_NOISE_SIGMA
    noisy = arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    clipped = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode=image.mode)


def contrast_shift(
    image: Image.Image,
    severity: float,
    seed: int = 42,
    example_id: str = "",
) -> Image.Image:
    """Apply deterministic contrast compression and gamma shift."""
    _check_severity(severity)
    if severity == 0.0:
        return image.copy()

    rng = _example_rng(seed, f"contrast:{example_id}")
    sign = 1.0 if rng.random() < 0.5 else -1.0
    gamma = 2.0 ** (sign * float(severity) * _GAMMA_STRENGTH)
    contrast = 1.0 - float(severity) * _CONTRAST_REDUCTION

    arr = np.asarray(image, dtype=np.float32) / 255.0
    shifted = np.power(np.clip(arr, 0.0, 1.0), gamma)
    shifted = np.clip((shifted - 0.5) * contrast + 0.5, 0.0, 1.0)
    out = np.clip(np.rint(shifted * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode=image.mode)


def blank_image(image: Image.Image, severity: float = 1.0) -> Image.Image:
    """Zero-evidence visual control: all-gray (128) image of identical size/mode."""
    _check_severity(severity)
    if severity == 0.0:
        return image.copy()
    arr = np.full_like(np.asarray(image), 128, dtype=np.uint8)
    return Image.fromarray(arr, mode=image.mode)


def noisy_text(
    text: str, severity: float, seed: int = 42, example_id: str = ""
) -> str:
    """Inject character-level typos and trailing word truncation without emptying."""
    _check_severity(severity)
    if severity == 0.0 or not text:
        return text

    rng = _example_rng(seed, example_id)
    rate = severity * _CHAR_NOISE_RATE
    chars = list(text)
    out: list[str] = []
    i = 0
    while i < len(chars):
        ch = chars[i]
        if ch.isalpha() and rng.random() < rate:
            op = rng.randrange(3)
            if op == 0 and i + 1 < len(chars):
                # Swap adjacent characters
                out.append(chars[i + 1])
                out.append(ch)
                i += 2
                continue
            elif op == 1:
                # Delete character
                i += 1
                continue
            else:
                # Replace with random letter preserving case
                repl = rng.choice(_ALPHABET)
                out.append(repl.upper() if ch.isupper() else repl)
                i += 1
                continue
        out.append(ch)
        i += 1

    mutated = "".join(out)
    words = mutated.split()
    if len(words) > 1:
        drop = int(len(words) * severity * _TRUNCATION_FRACTION)
        keep = max(1, len(words) - drop)
        mutated = " ".join(words[:keep])
    return mutated if mutated.strip() else text


def _has_dataclass_field(obj: Any, field_name: str) -> bool:
    if not dataclasses.is_dataclass(obj):
        return False
    return any(f.name == field_name for f in dataclasses.fields(obj))


def _clone_with_updates(
    example: MedicalExample,
    *,
    image: Any,
    images: list[Any] | None,
    metadata: dict[str, Any],
    question: str | None = None,
) -> MedicalExample:
    updates: dict[str, Any] = {"image": image, "metadata": metadata}
    if question is not None:
        updates["question"] = question
    has_images_field = _has_dataclass_field(example, "images")
    if has_images_field and images is not None:
        updates["images"] = images

    if dataclasses.is_dataclass(example):
        cloned = replace(example, **updates)
    else:
        cloned = copy.copy(example)
        for k, v in updates.items():
            setattr(cloned, k, v)

    if not has_images_field and images is not None and hasattr(example, "images"):
        setattr(cloned, "images", images)
    return cloned


def _transform_images(
    example: MedicalExample,
    fn: Callable[[Image.Image, str], Image.Image],
) -> tuple[Any, list[Any] | None]:
    new_img = (
        fn(example.image, example.id)
        if example.image is not None
        else None
    )
    raw_images = getattr(example, "images", None)
    if raw_images is None:
        return new_img, None
    new_images = [
        (
            new_img
            if idx == 0 and img is example.image and new_img is not None
            else (fn(img, f"{example.id}:{idx}") if img is not None else None)
        )
        for idx, img in enumerate(raw_images)
    ]
    return new_img, new_images


def apply_perturbation(
    example: MedicalExample,
    perturbation: str = "none",
    severity: float = 0.0,
    seed: int = 42,
) -> MedicalExample:
    """Return a new perturbed MedicalExample without mutating the original."""
    if perturbation not in PERTURBATIONS:
        raise ValueError(
            f"Unknown perturbation {perturbation!r}; expected one of {PERTURBATIONS}"
        )
    _check_severity(severity)

    def _copy_img(img: Image.Image, _eid: str) -> Image.Image:
        return img.copy()

    if perturbation == "none" or severity == 0.0:
        new_img, new_images = _transform_images(example, _copy_img)
        return _clone_with_updates(
            example,
            image=new_img,
            images=new_images,
            metadata=dict(example.metadata),
        )

    new_meta = {**example.metadata, "perturbation": perturbation, "severity": severity}

    if perturbation == "degraded-image":
        new_img, new_images = _transform_images(
            example, lambda img, _eid: degraded_image(img, severity)
        )
        return _clone_with_updates(
            example, image=new_img, images=new_images, metadata=new_meta
        )

    if perturbation == "sensor-noise":
        new_img, new_images = _transform_images(
            example,
            lambda img, eid: sensor_noise(img, severity, seed=seed, example_id=eid),
        )
        return _clone_with_updates(
            example, image=new_img, images=new_images, metadata=new_meta
        )

    if perturbation == "contrast-shift":
        new_img, new_images = _transform_images(
            example,
            lambda img, eid: contrast_shift(img, severity, seed=seed, example_id=eid),
        )
        return _clone_with_updates(
            example, image=new_img, images=new_images, metadata=new_meta
        )

    if perturbation == "blank-image":
        new_img, new_images = _transform_images(
            example, lambda img, _eid: blank_image(img, severity)
        )
        return _clone_with_updates(
            example, image=new_img, images=new_images, metadata=new_meta
        )

    # noisy-text
    new_q = noisy_text(example.question, severity, seed=seed, example_id=example.id)
    new_img, new_images = _transform_images(example, _copy_img)
    return _clone_with_updates(
        example,
        question=new_q,
        image=new_img,
        images=new_images,
        metadata=new_meta,
    )
