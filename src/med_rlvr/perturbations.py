"""Deterministic clinical degradation perturbations (inspired by TraceMed §6.2).

Every perturbation is pure, non-mutating, and seeded by ``(seed, example.id)`` so
evaluation slices and multi-arm comparisons see identical degraded inputs.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import replace

from PIL import Image, ImageFilter

from .schema import MedicalExample

PERTURBATIONS = ("none", "degraded-image", "noisy-text")

_CHAR_NOISE_RATE = 0.15
_TRUNCATION_FRACTION = 0.35
_DOWNSAMPLE_STRENGTH = 3.0
_BLUR_STRENGTH = 2.0
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _check_severity(severity: float) -> float:
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1], got {severity}")
    return severity


def _example_rng(seed: int, example_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{example_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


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
    if perturbation == "none" or severity == 0.0:
        return replace(
            example,
            image=example.image.copy() if example.image is not None else None,
            metadata=dict(example.metadata),
        )

    if perturbation == "degraded-image":
        new_img = (
            degraded_image(example.image, severity)
            if example.image is not None
            else None
        )
        return replace(
            example,
            image=new_img,
            metadata={**example.metadata, "perturbation": perturbation, "severity": severity},
        )

    # noisy-text
    new_q = noisy_text(example.question, severity, seed=seed, example_id=example.id)
    return replace(
        example,
        question=new_q,
        image=example.image.copy() if example.image is not None else None,
        metadata={**example.metadata, "perturbation": perturbation, "severity": severity},
    )
