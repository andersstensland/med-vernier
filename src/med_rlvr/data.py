"""Pinned Hugging Face dataset loaders for multimodal and text medical benchmarks.

All heavy Hugging Face imports (``datasets``, ``huggingface_hub``) are lazy so
CPU-only unit tests run without them.
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image

from .prompts import build_messages
from .schema import MedicalExample

DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "vqa_rad_train": {
        "hf_id": "flaviagiammarino/vqa-rad",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "train_id",
    },
    "vqa_rad_test": {
        "hf_id": "flaviagiammarino/vqa-rad",
        "config": None,
        "split": "test",
        "revision": None,
        "modality": "multimodal",
        "role": "eval_id",
    },
    "path_vqa_train": {
        "hf_id": "flaviagiammarino/path-vqa",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "train_id",
    },
    "path_vqa_test": {
        "hf_id": "flaviagiammarino/path-vqa",
        "config": None,
        "split": "test",
        "revision": None,
        "modality": "multimodal",
        "role": "eval_id",
    },
    "medxpertqa_mm_test": {
        "hf_id": "TsinghuaC3I/MedXpertQA",
        "config": "MM",
        "split": "test",
        "revision": None,
        "modality": "multimodal",
        "role": "eval_ood",
    },
    "medqa_train": {
        "hf_id": "GBaker/MedQA-USMLE-4-options",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "text",
        "role": "train_text",
    },
    "medqa_test": {
        "hf_id": "GBaker/MedQA-USMLE-4-options",
        "config": None,
        "split": "test",
        "revision": None,
        "modality": "text",
        "role": "eval_ood_text",
    },
    "pubmedqa_test": {
        "hf_id": "qiaojin/PubMedQA",
        "config": "pqa_labeled",
        "split": "train",
        "revision": None,
        "modality": "text",
        "role": "eval_ood_text",
    },
}


def _to_rgb(image: Any) -> Optional[Image.Image]:
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)) and Path(image).exists():
        return Image.open(image).convert("RGB")
    return None


def _ensure_medxpert_images_dir(cache_dir: Path) -> Optional[Path]:
    """Download and extract MedXpertQA images.zip from HF Hub if present."""
    from huggingface_hub import hf_hub_download

    target_dir = cache_dir / "medxpertqa_mm_images"
    if target_dir.exists() and any(target_dir.iterdir()):
        return target_dir

    try:
        zip_path = hf_hub_download(
            repo_id="TsinghuaC3I/MedXpertQA",
            filename="images.zip",
            repo_type="dataset",
        )
    except Exception:
        return None

    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    return target_dir


def _resolve_medxpert_image(
    row: dict[str, Any], images_dir: Optional[Path]
) -> tuple[Optional[Image.Image], Optional[str]]:
    imgs = row.get("images") or []
    if not imgs:
        return None, None
    first = imgs[0]
    if isinstance(first, Image.Image):
        return first.convert("RGB"), None
    if isinstance(first, str) and images_dir is not None:
        candidates = [
            images_dir / first,
            images_dir / "images" / first,
        ]
        for cand in candidates:
            if cand.exists():
                return Image.open(cand).convert("RGB"), str(cand)
    return None, str(first) if isinstance(first, str) else None


def load_benchmark(
    name: str,
    limit: Optional[int] = None,
    seed: int = 42,
    closed_only: bool = True,
    cache_dir: str | Path = "data/cache",
) -> list[MedicalExample]:
    """Load a registered medical dataset into unified MedicalExample records."""
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset {name!r}; available: {sorted(DATASET_REGISTRY.keys())}"
        )
    from datasets import load_dataset

    spec = DATASET_REGISTRY[name]
    ds = load_dataset(
        spec["hf_id"],
        spec["config"],
        split=spec["split"],
        revision=spec["revision"],
    )

    examples: list[MedicalExample] = []
    medxpert_dir: Optional[Path] = None
    if name == "medxpertqa_mm_test":
        medxpert_dir = _ensure_medxpert_images_dir(Path(cache_dir))

    for idx, row in enumerate(ds):
        if name in {"vqa_rad_train", "vqa_rad_test", "path_vqa_train", "path_vqa_test"}:
            ans = str(row["answer"]).strip().lower()
            is_yesno = ans in {"yes", "no"}
            if closed_only and not is_yesno:
                continue
            examples.append(
                MedicalExample(
                    id=f"{name}_{idx}",
                    dataset=name,
                    modality="multimodal",
                    question=str(row["question"]).strip(),
                    answer=ans,
                    answer_type="yesno" if is_yesno else "short",
                    image=_to_rgb(row.get("image")),
                    metadata={"source_idx": idx},
                )
            )
        elif name == "medxpertqa_mm_test":
            img, img_path = _resolve_medxpert_image(row, medxpert_dir)
            if img is None:
                continue
            raw_opts = row.get("options") or {}
            choices = (
                {str(k).upper(): str(v) for k, v in raw_opts.items()}
                if isinstance(raw_opts, dict)
                else None
            )
            examples.append(
                MedicalExample(
                    id=str(row.get("id", f"{name}_{idx}")),
                    dataset=name,
                    modality="multimodal",
                    question=str(row["question"]).strip(),
                    answer=str(row.get("label", row.get("answer", ""))).strip().upper(),
                    answer_type="mcq",
                    choices=choices,
                    image=img,
                    image_path=img_path,
                    metadata={"medical_task": row.get("medical_task")},
                )
            )
        elif name in {"medqa_train", "medqa_test"}:
            raw_opts = row.get("options") or {}
            choices = {str(k).upper(): str(v) for k, v in raw_opts.items()}
            examples.append(
                MedicalExample(
                    id=f"{name}_{idx}",
                    dataset=name,
                    modality="text",
                    question=str(row["question"]).strip(),
                    answer=str(row.get("answer_idx", row.get("answer", ""))).strip().upper(),
                    answer_type="mcq",
                    choices=choices,
                    metadata={"meta_info": row.get("meta_info")},
                )
            )
        elif name == "pubmedqa_test":
            ctx_obj = row.get("context") or {}
            if isinstance(ctx_obj, dict) and "contexts" in ctx_obj:
                ctx_text = "\n".join(str(c) for c in ctx_obj["contexts"])
            else:
                ctx_text = str(ctx_obj)
            examples.append(
                MedicalExample(
                    id=str(row.get("pubid", f"{name}_{idx}")),
                    dataset=name,
                    modality="text",
                    question=str(row["question"]).strip(),
                    answer=str(row["final_decision"]).strip().lower(),
                    answer_type="yesno",
                    choices={"yes": "Yes", "no": "No", "maybe": "Maybe"},
                    context=ctx_text.strip(),
                    metadata={"pubid": row.get("pubid")},
                )
            )

    if limit is not None and limit < len(examples):
        rng = random.Random(seed)
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        selected = sorted(indices[:limit])
        examples = [examples[i] for i in selected]

    return examples


def get_dataset_pins(names: Sequence[str]) -> dict[str, Optional[str]]:
    return {
        name: DATASET_REGISTRY[name].get("revision")
        for name in names
        if name in DATASET_REGISTRY
    }


def build_sft_record(
    example: MedicalExample, include_confidence: bool = True
) -> dict[str, Any]:
    """Format a MedicalExample as a TRL SFTTrainer multimodal/text chat sample."""
    messages = build_messages(example, include_confidence=include_confidence)
    think = (
        "Inspect the clinical findings carefully and select the most supported answer."
    )
    if include_confidence:
        assistant_text = (
            f"<think>{think}</think>\n"
            f"<answer>{example.answer}</answer>\n"
            "<confidence>0.85</confidence>"
        )
    else:
        assistant_text = f"<think>{think}</think>\n<answer>{example.answer}</answer>"
    messages.append({"role": "assistant", "content": assistant_text})
    return {
        "id": example.id,
        "dataset": example.dataset,
        "messages": messages,
    }


def build_grpo_record(
    example: MedicalExample, include_confidence: bool = True
) -> dict[str, Any]:
    """Format a MedicalExample as a TRL GRPOTrainer prompt row."""
    messages = build_messages(example, include_confidence=include_confidence)
    row: dict[str, Any] = {
        "id": example.id,
        "dataset": example.dataset,
        "prompt": messages,
        "answer": example.answer,
        "answer_type": example.answer_type,
    }
    if example.image is not None:
        row["image"] = example.image
    return row
