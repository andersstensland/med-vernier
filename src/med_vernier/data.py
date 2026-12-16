"""Pinned Hugging Face dataset loaders and training dataset builders for medical QA.

All heavy Hugging Face imports (``datasets``, ``huggingface_hub``) are lazy so
CPU-only unit tests run without them.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image

from .contamination import dhash_image
from .prompts import build_messages, parse_response
from .schema import MedicalExample

OMNIMEDVQA_OOD_MODALITIES: frozenset[str] = frozenset(
    {
        "fundus photography",
        "dermoscopy",
        "oct",
        "optical coherence tomography",
    }
)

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
    "slake_train": {
        "hf_id": "BoKelvin/SLAKE",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "train_id",
    },
    "slake_test": {
        "hf_id": "BoKelvin/SLAKE",
        "config": None,
        "split": "test",
        "revision": None,
        "modality": "multimodal",
        "role": "eval_id",
    },
    "omnimedvqa_train": {
        "hf_id": "foreverbeliever/OmniMedVQA",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "train_id",
        "ood_modalities": sorted(OMNIMEDVQA_OOD_MODALITIES),
    },
    "omnimedvqa_id_test": {
        "hf_id": "foreverbeliever/OmniMedVQA",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "eval_id",
        "ood_modalities": sorted(OMNIMEDVQA_OOD_MODALITIES),
    },
    "omnimedvqa_ood_test": {
        "hf_id": "foreverbeliever/OmniMedVQA",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "eval_ood",
        "ood_modalities": sorted(OMNIMEDVQA_OOD_MODALITIES),
    },
    "pmc_vqa_train": {
        "hf_id": "RadGenome/PMC-VQA",
        "config": None,
        "split": "train",
        "revision": None,
        "modality": "multimodal",
        "role": "train_id",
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

_CHOICE_PREFIX_RE = re.compile(r"^[A-J]\s*[:.)]\s*", re.IGNORECASE)


def _to_rgb(image: Any) -> Optional[Image.Image]:
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)) and Path(image).exists():
        return Image.open(image).convert("RGB")
    return None


def _parse_options(raw_opts: Any) -> Optional[dict[str, str]]:
    """Normalize MCQ options from dict or list/tuple into {letter: text}."""
    if isinstance(raw_opts, dict) and raw_opts:
        return {str(k).strip().upper(): str(v).strip() for k, v in raw_opts.items() if v is not None}
    if isinstance(raw_opts, (list, tuple)) and raw_opts:
        return {
            chr(ord("A") + i): str(v).strip()
            for i, v in enumerate(raw_opts)
            if v is not None and str(v).strip()
        }
    return None


def _ensure_hf_zip_dir(
    repo_id: str,
    filename: str,
    subdir_name: str,
    cache_dir: Path,
) -> Path:
    """Download and extract a dataset zip archive from HF Hub, raising on failure."""
    from huggingface_hub import hf_hub_download

    target_dir = cache_dir / subdir_name
    if target_dir.exists() and any(target_dir.iterdir()):
        return target_dir

    try:
        zip_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download {repo_id} {filename}: {exc}"
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to extract {repo_id} {filename} to {target_dir}: {exc}"
        ) from exc

    if not any(target_dir.iterdir()):
        raise RuntimeError(
            f"{repo_id} {filename} extracted to {target_dir} but directory is empty."
        )
    return target_dir


def _ensure_medxpert_images_dir(cache_dir: Path) -> Path:
    """Download and extract MedXpertQA images.zip from HF Hub, raising on failure."""
    return _ensure_hf_zip_dir(
        "TsinghuaC3I/MedXpertQA", "images.zip", "medxpertqa_mm_images", cache_dir
    )


def _resolve_image_in_dir(
    rel_path: Optional[str],
    base_dir: Optional[Path],
    extra_subdirs: Sequence[str] = ("images", "imgs"),
) -> tuple[Optional[Image.Image], Optional[str]]:
    """Resolve a relative image filename inside an extracted archive directory."""
    if not rel_path or base_dir is None:
        return None, rel_path
    clean = str(rel_path).lstrip("/")
    candidates = [base_dir / clean]
    for sub in extra_subdirs:
        candidates.append(base_dir / sub / clean)
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return Image.open(cand).convert("RGB"), str(cand)
    return None, str(rel_path)


def _load_omnimedvqa_rows_from_dir(root_dir: Path) -> list[dict[str, Any]]:
    """Load OmniMedVQA QA rows from extracted OmniMedVQA.zip JSON files."""
    import json

    qa_roots = [
        root_dir / "QA_information" / "Open-access",
        root_dir / "OmniMedVQA" / "QA_information" / "Open-access",
        root_dir,
    ]
    json_files: list[Path] = []
    for qr in qa_roots:
        if qr.exists():
            found = sorted(qr.rglob("*.json"))
            if found:
                json_files = found
                break
    if not json_files:
        raise RuntimeError(
            f"No OmniMedVQA JSON files found under {root_dir}"
        )

    rows: list[dict[str, Any]] = []
    for jf in json_files:
        with jf.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            rows.extend(item for item in data if isinstance(item, dict))
        elif isinstance(data, dict):
            rows.append(data)
    if not rows:
        raise RuntimeError(f"OmniMedVQA JSON files under {root_dir} contained 0 rows")
    return rows


def _resolve_medxpert_images(
    row: dict[str, Any], images_dir: Optional[Path]
) -> tuple[list[Image.Image], Optional[str]]:
    """Load ALL images referenced by a MedXpertQA row."""
    raw_imgs = row.get("images") or []
    if not isinstance(raw_imgs, (list, tuple)):
        raw_imgs = [raw_imgs]

    loaded: list[Image.Image] = []
    first_path: Optional[str] = None
    for item in raw_imgs:
        if isinstance(item, Image.Image):
            loaded.append(item.convert("RGB"))
        elif isinstance(item, str) and images_dir is not None:
            candidates = [
                images_dir / item,
                images_dir / "images" / item,
            ]
            for cand in candidates:
                if cand.exists():
                    loaded.append(Image.open(cand).convert("RGB"))
                    if first_path is None:
                        first_path = str(cand)
                    break
    return loaded, first_path


def _get_column_values(ds: Any, col: str) -> Optional[list[Any]]:
    """Read a lightweight non-image column without decoding PIL image columns."""
    if hasattr(ds, "column_names"):
        if col in ds.column_names:
            return list(ds[col])
        return None
    if isinstance(ds, Sequence) and len(ds) > 0 and isinstance(ds[0], dict):
        if any(col in row for row in ds):
            return [row.get(col) for row in ds]
    return None


def _is_omnimedvqa_id_test(idx: int, dataset_tag: str = "", question: str = "") -> bool:
    """Deterministic 15% holdout for OmniMedVQA in-distribution test split."""
    key = f"{dataset_tag}:{idx}:{question}".encode("utf-8", errors="ignore")
    bucket = int(hashlib.md5(key).hexdigest()[:8], 16) % 100
    return bucket < 15


def _select_indices_before_decode(
    name: str,
    ds: Any,
    limit: Optional[int],
    seed: int,
    closed_only: bool,
) -> list[int]:
    """Compute eligible dataset indices and subsample BEFORE decoding PIL images."""
    n = len(ds)
    eligible: list[int]

    if name in {"vqa_rad_train", "vqa_rad_test", "path_vqa_train", "path_vqa_test"}:
        if closed_only:
            answers = _get_column_values(ds, "answer") or []
            eligible = [
                i
                for i, ans in enumerate(answers)
                if str(ans).strip().lower() in {"yes", "no"}
            ]
        else:
            eligible = list(range(n))
    elif name in {"slake_train", "slake_test"}:
        langs = _get_column_values(ds, "q_lang")
        answers = _get_column_values(ds, "answer") or [""] * n
        eligible = []
        for i in range(n):
            if langs is not None and str(langs[i]).strip().lower() != "en":
                continue
            if closed_only and str(answers[i]).strip().lower() not in {"yes", "no"}:
                continue
            eligible.append(i)
    elif name in {"omnimedvqa_train", "omnimedvqa_id_test", "omnimedvqa_ood_test"}:
        modalities = (
            _get_column_values(ds, "modality_type")
            or _get_column_values(ds, "modality")
            or [""] * n
        )
        sub_datasets = _get_column_values(ds, "dataset") or [""] * n
        questions = _get_column_values(ds, "question") or [""] * n
        eligible = []
        for i in range(n):
            mod_norm = str(modalities[i]).strip().lower()
            is_ood = mod_norm in OMNIMEDVQA_OOD_MODALITIES
            if name == "omnimedvqa_ood_test":
                if is_ood:
                    eligible.append(i)
            elif not is_ood:
                in_id_test = _is_omnimedvqa_id_test(
                    i, str(sub_datasets[i]), str(questions[i])
                )
                if name == "omnimedvqa_id_test" and in_id_test:
                    eligible.append(i)
                elif name == "omnimedvqa_train" and not in_id_test:
                    eligible.append(i)
    else:
        eligible = list(range(n))

    if limit is not None and limit < len(eligible):
        rng = random.Random(seed)
        shuffled = list(eligible)
        rng.shuffle(shuffled)
        return sorted(shuffled[:limit])

    return eligible


def _extract_omnimedvqa_choices_and_answer(
    row: dict[str, Any],
) -> tuple[Optional[dict[str, str]], str]:
    choices = _parse_options(row.get("options"))
    if not choices:
        letter_map: dict[str, str] = {}
        for letter in ("A", "B", "C", "D"):
            val = row.get(f"option_{letter}") or row.get(f"option_{letter.lower()}")
            if val is not None and str(val).strip():
                letter_map[letter] = str(val).strip()
        choices = letter_map or None

    raw_ans = str(row.get("gt_answer", row.get("answer", ""))).strip()
    if choices:
        upper = raw_ans.upper()
        if upper in choices:
            return choices, upper
        for k, v in choices.items():
            if v.strip().lower() == raw_ans.lower():
                return choices, k
    return choices, raw_ans.upper() if len(raw_ans) == 1 else raw_ans


def _extract_pmcvqa_choices_and_answer(
    row: dict[str, Any],
) -> tuple[Optional[dict[str, str]], str]:
    choices = _parse_options(row.get("options"))
    if not choices:
        letter_map: dict[str, str] = {}
        for letter in ("A", "B", "C", "D"):
            val = row.get(f"Choice {letter}") or row.get(f"choice_{letter.lower()}")
            if val is not None and str(val).strip():
                cleaned = _CHOICE_PREFIX_RE.sub("", str(val).strip())
                letter_map[letter] = cleaned
        choices = letter_map or None

    raw_label = str(
        row.get("Answer_label", row.get("answer_label", row.get("Answer", row.get("answer", ""))))
    ).strip()
    upper = raw_label.upper()
    if choices and upper in choices:
        return choices, upper
    if choices:
        for k, v in choices.items():
            if v.strip().lower() == raw_label.lower():
                return choices, k
    return choices, upper


def resolve_cache_dir(cache_dir: Optional[str | Path] = None) -> Path:
    """Resolve dataset extraction cache dir from explicit arg or MED_VERNIER_CACHE_DIR."""
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get("MED_VERNIER_CACHE_DIR", "data/cache"))


def load_benchmark(
    name: str,
    limit: Optional[int] = None,
    seed: int = 42,
    closed_only: bool = True,
    cache_dir: Optional[str | Path] = None,
) -> list[MedicalExample]:
    """Load a registered medical dataset into unified MedicalExample records."""
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset {name!r}; available: {sorted(DATASET_REGISTRY.keys())}"
        )
    from datasets import load_dataset

    spec = DATASET_REGISTRY[name]
    cache_path = resolve_cache_dir(cache_dir)

    medxpert_dir: Optional[Path] = None
    slake_dir: Optional[Path] = None
    omnimed_dir: Optional[Path] = None
    pmcvqa_dir: Optional[Path] = None

    if name in {"omnimedvqa_train", "omnimedvqa_id_test", "omnimedvqa_ood_test"}:
        # foreverbeliever/OmniMedVQA hosts OmniMedVQA.zip (no parquet viewer)
        omnimed_dir = _ensure_hf_zip_dir(
            spec["hf_id"], "OmniMedVQA.zip", "omnimedvqa", cache_path
        )
        ds: Any = _load_omnimedvqa_rows_from_dir(omnimed_dir)
    elif name == "pmc_vqa_train":
        # Pin train.csv to avoid schema conflict with train_2.csv
        ds = load_dataset(
            spec["hf_id"],
            data_files="train.csv",
            split=spec["split"],
            revision=spec["revision"],
        )
        pmcvqa_dir = _ensure_hf_zip_dir(
            spec["hf_id"], "images.zip", "pmc_vqa_images", cache_path
        )
    else:
        ds = load_dataset(
            spec["hf_id"],
            spec["config"],
            split=spec["split"],
            revision=spec["revision"],
        )
        if name == "medxpertqa_mm_test":
            medxpert_dir = _ensure_medxpert_images_dir(cache_path)
        elif name in {"slake_train", "slake_test"}:
            slake_dir = _ensure_hf_zip_dir(
                spec["hf_id"], "imgs.zip", "slake_images", cache_path
            )

    selected_indices = _select_indices_before_decode(
        name=name, ds=ds, limit=limit, seed=seed, closed_only=closed_only
    )

    if hasattr(ds, "select") and len(selected_indices) < len(ds):
        iter_pairs = zip(selected_indices, ds.select(selected_indices))
    else:
        iter_pairs = ((idx, ds[idx]) for idx in selected_indices)

    examples: list[MedicalExample] = []
    for idx, row in iter_pairs:
        if name in {
            "vqa_rad_train",
            "vqa_rad_test",
            "path_vqa_train",
            "path_vqa_test",
            "slake_train",
            "slake_test",
        }:
            if name in {"slake_train", "slake_test"}:
                q_lang = str(row.get("q_lang", "en")).strip().lower()
                if q_lang and q_lang != "en":
                    continue
            ans = str(row["answer"]).strip().lower()
            is_yesno = ans in {"yes", "no"}
            if closed_only and not is_yesno:
                continue
            img = _to_rgb(row.get("image"))
            img_path = str(row["img_name"]) if row.get("img_name") else None
            if img is None and slake_dir is not None and img_path:
                img, img_path = _resolve_image_in_dir(
                    img_path, slake_dir, extra_subdirs=("imgs", "images")
                )
            if name in {"slake_train", "slake_test"} and img is None:
                continue
            examples.append(
                MedicalExample(
                    id=f"{name}_{idx}",
                    dataset=name,
                    modality="multimodal",
                    question=str(row["question"]).strip(),
                    answer=ans,
                    answer_type="yesno" if is_yesno else "short",
                    image=img,
                    image_path=img_path,
                    metadata={"source_idx": idx},
                )
            )
        elif name in {"omnimedvqa_train", "omnimedvqa_id_test", "omnimedvqa_ood_test"}:
            choices, ans = _extract_omnimedvqa_choices_and_answer(row)
            img = _to_rgb(row.get("image"))
            raw_img_path = str(row["image_path"]) if row.get("image_path") else None
            img_path = raw_img_path
            if img is None and omnimed_dir is not None and raw_img_path:
                img, img_path = _resolve_image_in_dir(
                    raw_img_path,
                    omnimed_dir,
                    extra_subdirs=("OmniMedVQA", "Images", "OmniMedVQA/Images"),
                )
            if img is None:
                continue
            examples.append(
                MedicalExample(
                    id=str(row.get("question_id", f"{name}_{idx}")),
                    dataset=name,
                    modality="multimodal",
                    question=str(row["question"]).strip(),
                    answer=ans,
                    answer_type="mcq",
                    choices=choices,
                    image=img,
                    image_path=img_path,
                    metadata={
                        "source_idx": idx,
                        "modality_type": row.get("modality_type", row.get("modality")),
                        "source_dataset": row.get("dataset"),
                    },
                )
            )
        elif name == "pmc_vqa_train":
            choices, ans = _extract_pmcvqa_choices_and_answer(row)
            img = _to_rgb(row.get("image"))
            raw_fig = str(row["Figure_path"]) if row.get("Figure_path") else None
            img_path = raw_fig
            if img is None and pmcvqa_dir is not None and raw_fig:
                img, img_path = _resolve_image_in_dir(
                    raw_fig, pmcvqa_dir, extra_subdirs=("images", "figures")
                )
            if img is None:
                continue
            examples.append(
                MedicalExample(
                    id=str(row.get("index", f"{name}_{idx}")),
                    dataset=name,
                    modality="multimodal",
                    question=str(row.get("Question", row.get("question", ""))).strip(),
                    answer=ans,
                    answer_type="mcq",
                    choices=choices,
                    image=img,
                    image_path=img_path,
                    metadata={"source_idx": idx},
                )
            )
        elif name == "medxpertqa_mm_test":
            imgs, img_path = _resolve_medxpert_images(row, medxpert_dir)
            if not imgs:
                continue
            choices = _parse_options(row.get("options"))
            examples.append(
                MedicalExample(
                    id=str(row.get("id", f"{name}_{idx}")),
                    dataset=name,
                    modality="multimodal",
                    question=str(row["question"]).strip(),
                    answer=str(row.get("label", row.get("answer", ""))).strip().upper(),
                    answer_type="mcq",
                    choices=choices,
                    images=imgs,
                    image_path=img_path,
                    metadata={"medical_task": row.get("medical_task"), "source_idx": idx},
                )
            )
        elif name in {"medqa_train", "medqa_test"}:
            choices = _parse_options(row.get("options"))
            examples.append(
                MedicalExample(
                    id=f"{name}_{idx}",
                    dataset=name,
                    modality="text",
                    question=str(row["question"]).strip(),
                    answer=str(row.get("answer_idx", row.get("answer", ""))).strip().upper(),
                    answer_type="mcq",
                    choices=choices,
                    metadata={"meta_info": row.get("meta_info"), "source_idx": idx},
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
                    metadata={"pubid": row.get("pubid"), "source_idx": idx},
                )
            )

    zip_dirs: dict[str, Optional[Path]] = {
        "slake_train": slake_dir,
        "slake_test": slake_dir,
        "omnimedvqa_train": omnimed_dir,
        "omnimedvqa_id_test": omnimed_dir,
        "omnimedvqa_ood_test": omnimed_dir,
        "pmc_vqa_train": pmcvqa_dir,
        "medxpertqa_mm_test": medxpert_dir,
    }
    if name in zip_dirs and len(selected_indices) > 0 and not examples:
        raise RuntimeError(
            f"{name} loaded 0 multimodal rows despite {len(selected_indices)} selected rows; "
            f"verify extracted images under {zip_dirs[name]}."
        )

    return examples


def get_dataset_pins(names: Sequence[str]) -> dict[str, Optional[str]]:
    return {
        name: DATASET_REGISTRY[name].get("revision")
        for name in names
        if name in DATASET_REGISTRY
    }


def _example_group_key(example: MedicalExample) -> tuple[str, str]:
    """Compute a leakage-safe group key (patient/image/group) for train/val splitting."""
    meta = example.metadata or {}
    for key in ("group_id", "patient_id", "image_id", "pubid"):
        if meta.get(key) is not None:
            return (example.dataset, f"{key}:{meta[key]}")
    if example.image_path:
        return (example.dataset, f"path:{example.image_path}")
    if isinstance(example.image, Image.Image):
        return (example.dataset, f"dhash:{dhash_image(example.image)}")
    return (example.dataset, f"id:{example.id}")


def split_train_val_grouped(
    examples: Sequence[MedicalExample],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[MedicalExample], list[MedicalExample]]:
    """Split examples into (train, val) ensuring no image/patient group spans both splits."""
    if not examples or val_fraction <= 0.0:
        return list(examples), []
    if val_fraction >= 1.0:
        return [], list(examples)

    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, ex in enumerate(examples):
        grouped[_example_group_key(ex)].append(idx)

    group_keys = list(grouped.keys())
    if len(group_keys) <= 1:
        return list(examples), []

    rng = random.Random(seed)
    rng.shuffle(group_keys)

    target_val = max(1, round(len(examples) * val_fraction))
    val_indices: set[int] = set()
    for gk in group_keys:
        if len(val_indices) >= target_val:
            break
        # Never empty the training set completely
        if len(val_indices) + len(grouped[gk]) >= len(examples):
            continue
        val_indices.update(grouped[gk])

    train_out = [ex for i, ex in enumerate(examples) if i not in val_indices]
    val_out = [ex for i, ex in enumerate(examples) if i in val_indices]
    return train_out, val_out


def build_sft_record(
    example: MedicalExample,
    include_confidence: bool = True,
    think: Optional[str] = None,
    confidence: Optional[float] = None,
) -> dict[str, Any]:
    """Format a MedicalExample as a TRL SFTTrainer multimodal/text chat sample."""
    messages = build_messages(
        example, include_confidence=include_confidence, embed_pil=True
    )
    think_text = (think or "").strip() or (
        "Inspect the clinical findings carefully and select the most supported answer."
    )
    conf_val = 0.85 if confidence is None else max(0.0, min(1.0, float(confidence)))
    if include_confidence:
        assistant_text = (
            f"<reasoning>{think_text}</reasoning>\n"
            f"<answer>{example.answer}</answer>\n"
            f"<confidence>{conf_val:.2f}</confidence>"
        )
    else:
        assistant_text = f"<reasoning>{think_text}</reasoning>\n<answer>{example.answer}</answer>"
    messages.append(
        {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}
    )
    return {
        "id": example.id,
        "dataset": example.dataset,
        "messages": messages,
    }


def build_rft_sft_records(
    examples: Sequence[MedicalExample],
    rollout_rows: Sequence[dict[str, Any]],
    min_correct: int = 1,
    include_confidence: bool = True,
    conf_smoothing: float = 0.0,
) -> list[dict[str, Any]]:
    """Build rejection-sampled SFT records with verified <reasoning> traces and pass@K confidence.

    ``conf_smoothing`` applies a symmetric Beta(a, a) prior:
    ``target_conf = (c + a) / (k + 2a)`` (e.g., ``a = 0.5`` is Jeffreys smoothing,
    preventing 8/8 items from teaching overconfident ``1.00`` point masses).
    """
    if conf_smoothing < 0.0:
        raise ValueError(f"conf_smoothing must be >= 0.0, got {conf_smoothing}")
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollout_rows:
        row_id = str(row.get("id", ""))
        row_ds = str(row.get("dataset", ""))
        if row_ds:
            by_pair[(row_ds, row_id)].append(row)
        by_id[row_id].append(row)

    records: list[dict[str, Any]] = []
    for ex in examples:
        rows = by_pair.get((ex.dataset, ex.id)) or by_id.get(ex.id)
        if not rows:
            continue
        k_total = len(rows)
        correct_rows = [r for r in rows if bool(r.get("correct"))]
        c_correct = len(correct_rows)
        if c_correct < min_correct:
            continue

        valid_choices = sorted(ex.choices.keys()) if ex.choices else None
        best_think: Optional[str] = None
        fallback_think: Optional[str] = None
        for r in correct_rows:
            raw_out = str(r.get("raw_output", ""))
            parsed = parse_response(
                raw_out,
                answer_type=ex.answer_type,
                valid_choices=valid_choices,
                require_confidence=include_confidence,
            )
            candidate_think = r.get("think") or parsed.think
            if isinstance(candidate_think, str) and candidate_think.strip():
                cleaned = candidate_think.strip()
                if parsed.format_ok or bool(r.get("format_ok")):
                    best_think = cleaned
                    break
                if fallback_think is None:
                    fallback_think = cleaned
        if best_think is None:
            best_think = fallback_think

        if not best_think:
            continue

        empirical_conf = c_correct / k_total
        target_conf = (c_correct + conf_smoothing) / (k_total + 2.0 * conf_smoothing)
        rec = build_sft_record(
            ex,
            include_confidence=include_confidence,
            think=best_think,
            confidence=target_conf,
        )
        rec["pass_rate"] = empirical_conf
        rec["target_confidence"] = target_conf
        rec["n_correct"] = c_correct
        rec["n_rollouts"] = k_total
        records.append(rec)

    return records


def build_grpo_record(
    example: MedicalExample,
    include_confidence: bool = True,
    embed_pil: bool = False,
) -> dict[str, Any]:
    """Format a MedicalExample as a TRL GRPOTrainer prompt row."""
    messages = build_messages(
        example, include_confidence=include_confidence, embed_pil=embed_pil
    )
    valid_choices = sorted(example.choices.keys()) if example.choices else []
    return {
        "id": example.id,
        "dataset": example.dataset,
        "prompt": messages,
        "image": example.image,
        "answer": example.answer,
        "answer_type": example.answer_type,
        "valid_choices": valid_choices,
    }


def cap_image_pixels(img: Any, max_pixels: Optional[int]) -> Any:
    """Downscale a PIL image in aspect-ratio-preserving fashion if ``w * h > max_pixels``."""
    if max_pixels is None or int(max_pixels) <= 0:
        return img
    if not isinstance(img, Image.Image):
        return img
    w, h = img.size
    limit = int(max_pixels)
    if w <= 0 or h <= 0 or (w * h) <= limit:
        return img
    scale = math.sqrt(limit / float(w * h))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resample = (
        Image.Resampling.LANCZOS
        if hasattr(Image, "Resampling")
        else Image.LANCZOS  # type: ignore[attr-defined]
    )
    return img.resize((new_w, new_h), resample)


def _example_images_list(example: MedicalExample) -> list[Any]:
    if getattr(example, "images", None):
        return [img for img in example.images if img is not None]
    if example.image is not None:
        return [example.image]
    return []


def build_grpo_dataset(
    examples: Sequence[MedicalExample],
    include_confidence: bool = True,
    max_pixels: Optional[int] = None,
) -> Any:
    """Build a PyArrow-safe HF Dataset for GRPOTrainer with embed_pil=False prompts.

    - When ``max_pixels`` is set, pre-downscales oversized PIL images so vLLM colocate
      rollouts (which ignore post-init HF processor mutations) cannot exceed ``max_model_len``.
    - For text-only pools (no example carries an image), omits ``image``/``images`` so VLM
      GRPOTrainer multimodal checks are not tripped by an all-None Image column.
    - When any example carries >1 image (e.g. MedXpertQA-MM), emits an ``images`` column
      (``Sequence(HFImage())``) so TRL ``prepare_multimodal_messages`` image-count parity
      matches every ``{"type": "image"}`` placeholder in ``prompt``.
    - Otherwise emits singular ``image`` (``HFImage()``).
    """
    from datasets import Dataset, Image as HFImage

    rows = [
        build_grpo_record(ex, include_confidence=include_confidence, embed_pil=False)
        for ex in examples
    ]
    row_images = [
        [cap_image_pixels(img, max_pixels) for img in _example_images_list(ex)]
        for ex in examples
    ]
    has_any_image = any(bool(imgs) for imgs in row_images)
    has_multi_image = any(len(imgs) > 1 for imgs in row_images)
    columns: dict[str, list[Any]] = {
        "id": [r["id"] for r in rows],
        "dataset": [r["dataset"] for r in rows],
        "prompt": [r["prompt"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "answer_type": [r["answer_type"] for r in rows],
        "valid_choices": [r["valid_choices"] for r in rows],
    }
    if has_multi_image:
        from datasets import Sequence as HFSequence

        columns["images"] = row_images
        ds = Dataset.from_dict(columns)
        ds = ds.cast_column("images", HFSequence(HFImage()))
        return ds
    if has_any_image:
        columns["image"] = [imgs[0] if imgs else None for imgs in row_images]
        ds = Dataset.from_dict(columns)
        ds = ds.cast_column("image", HFImage())
        return ds
    return Dataset.from_dict(columns)
