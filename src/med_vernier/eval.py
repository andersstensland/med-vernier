"""Batched GPU evaluator for multimodal and text medical benchmarks."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from .contamination import load_excluded_ids
from .data import get_dataset_pins, load_benchmark
from .metrics import mcnemar_exact_pvalue, summarize_predictions
from .perturbations import PERTURBATIONS, apply_perturbation
from .prompts import build_messages, parse_response
from .rewards import is_correct
from .schema import (
    MedicalExample,
    PredictionRecord,
    RunMetadata,
    get_git_commit,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)

DEFAULT_DATASETS = [
    "vqa_rad_test",
    "path_vqa_test",
    "medxpertqa_mm_test",
    "medqa_test",
    "pubmedqa_test",
]
DEFAULT_MAX_PIXELS = 589824


def apply_max_pixels(processor: Any, max_pixels: Optional[int]) -> Any:
    """Apply ``max_pixels`` across Qwen2/3-VL fast and slow image processors.

    ``Qwen2VLImageProcessorFast`` (transformers >= 4.57 / 5.x) resolves pixel caps from
    ``image_processor.size["longest_edge"]`` and ignores standalone ``max_pixels`` mutations
    when ``min_pixels`` is unset. Always update ``size["longest_edge"]`` whenever ``size``
    is a dict in addition to setting ``max_pixels`` if present.
    """
    if processor is None or max_pixels is None:
        return processor
    px = int(max_pixels)
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        size = getattr(img_proc, "size", None)
        if isinstance(size, dict):
            img_proc.size = {**size, "longest_edge": px}
        if hasattr(img_proc, "max_pixels"):
            try:
                img_proc.max_pixels = px
            except AttributeError:
                pass
    proc_size = getattr(processor, "size", None)
    if isinstance(proc_size, dict):
        processor.size = {**proc_size, "longest_edge": px}
    if hasattr(processor, "max_pixels"):
        try:
            processor.max_pixels = px
        except AttributeError:
            pass
    return processor


def configure_processor_for_eval(
    processor: Any,
    max_pixels: Optional[int] = None,
) -> Any:
    """Configure left-padding, pad token fallback, and image ``max_pixels``."""
    tok = getattr(processor, "tokenizer", processor)
    if tok is not None:
        tok.padding_side = "left"
        if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        if (
            getattr(tok, "pad_token_id", None) is None
            and getattr(tok, "eos_token_id", None) is not None
        ):
            tok.pad_token_id = tok.eos_token_id

    if max_pixels is not None:
        apply_max_pixels(processor, max_pixels)
    return processor


def load_eval_config(path: str | Path) -> dict[str, Any]:
    """Load an evaluation YAML config (e.g. ``configs/base.yaml``)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return dict(data) if isinstance(data, dict) else {}


def _config_to_arg_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    key_map = {
        "arm": "arm",
        "model_id": "model",
        "model": "model",
        "adapter_path": "adapter",
        "adapter": "adapter",
        "eval_datasets": "datasets",
        "datasets": "datasets",
        "limit": "limit",
        "batch_size": "batch_size",
        "max_new_tokens": "max_new_tokens",
        "max_pixels": "max_pixels",
        "max_model_len": "max_model_len",
        "max_seq_length": "max_model_len",
        "gpu_memory_utilization": "gpu_memory_utilization",
        "temperature": "temperature",
        "top_p": "top_p",
        "seed": "seed",
        "data_seed": "data_seed",
        "exclude_ids_from": "exclude_ids_from",
        "perturb": "perturb",
        "perturbation": "perturb",
        "severity": "severity",
        "output": "output",
        "compare": "compare",
        "backend": "backend",
        "num_samples": "num_samples",
        "resume": "resume",
        "logprobs": "logprobs",
    }
    for cfg_key, arg_key in key_map.items():
        if cfg_key in cfg and cfg[cfg_key] is not None:
            defaults[arg_key] = cfg[cfg_key]
    if "include_confidence" in cfg:
        defaults["no_confidence"] = not bool(cfg["include_confidence"])
    if "load_in_4bit" in cfg:
        defaults["no_4bit"] = not bool(cfg["load_in_4bit"])
    return defaults


def build_eval_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a medical VLM arm.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--arm", default="base")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--exclude-ids-from", default=None)
    parser.add_argument("--perturb", choices=PERTURBATIONS, default="none")
    parser.add_argument("--severity", type=float, default=0.0)
    parser.add_argument("--no-confidence", action="store_true")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--logprobs", action="store_true")
    parser.add_argument("--output", default="results/baseline.json")
    parser.add_argument("--compare", default=None)
    return parser


def parse_eval_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse eval CLI args with optional ``--config`` YAML defaults."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)

    parser = build_eval_arg_parser()
    if pre_args.config:
        cfg = load_eval_config(pre_args.config)
        parser.set_defaults(**_config_to_arg_defaults(cfg))
    return parser.parse_args(argv)


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Append JSONL records and flush immediately for crash-safe incremental eval."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def load_completed_keys(
    preds_path: str | Path,
) -> tuple[list[PredictionRecord], set[tuple[str, str, int]]]:
    """Load previously streamed prediction records and their ``(dataset, id, sample_idx)`` keys."""
    path = Path(preds_path)
    if not path.exists():
        return [], set()
    records: list[PredictionRecord] = []
    keys: set[tuple[str, str, int]] = set()
    for row in read_jsonl(path):
        rec = PredictionRecord.from_dict(row)
        key = (rec.dataset, rec.id, int(getattr(rec, "sample_idx", 0)))
        if key not in keys:
            keys.add(key)
            records.append(rec)
    return records, keys


def _load_processor_with_fallback(
    model_id: str,
    adapter_path: Optional[str] = None,
    max_pixels: Optional[int] = DEFAULT_MAX_PIXELS,
) -> Any:
    from transformers import AutoProcessor

    processor = None
    if adapter_path:
        try:
            processor = AutoProcessor.from_pretrained(adapter_path)
        except Exception:
            processor = None
    if processor is None:
        processor = AutoProcessor.from_pretrained(model_id)
    return configure_processor_for_eval(processor, max_pixels=max_pixels)


def _load_model_and_processor(
    model_id: str,
    adapter_path: Optional[str] = None,
    load_in_4bit: bool = True,
    max_seq_length: int = 4096,
    max_pixels: Optional[int] = DEFAULT_MAX_PIXELS,
) -> tuple[Any, Any]:
    """Load Qwen3-VL / VLM with Unsloth FastVisionModel (falls back to HF Transformers)."""
    validate_adapter_base_model(model_id=model_id, adapter_path=adapter_path)
    try:
        from unsloth import FastVisionModel

        try:
            model, processor = FastVisionModel.from_pretrained(
                model_name=adapter_path or model_id,
                max_seq_length=max_seq_length,
                load_in_4bit=load_in_4bit,
            )
        except Exception:
            if not adapter_path:
                raise
            from peft import PeftModel

            model, processor = FastVisionModel.from_pretrained(
                model_name=model_id,
                max_seq_length=max_seq_length,
                load_in_4bit=load_in_4bit,
            )
            model = PeftModel.from_pretrained(model, adapter_path)
        if processor is None:
            processor = _load_processor_with_fallback(
                model_id=model_id, adapter_path=adapter_path, max_pixels=max_pixels
            )
        else:
            configure_processor_for_eval(processor, max_pixels=max_pixels)
        FastVisionModel.for_inference(model)
        return model, processor
    except ImportError:
        import torch
        from transformers import AutoModelForImageTextToText

        processor = _load_processor_with_fallback(
            model_id=model_id, adapter_path=adapter_path, max_pixels=max_pixels
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        return model, processor


_VISION_MODULE_HINTS = ("visual", "vision_tower", "merger", "multi_modal_projector")
_VISION_KEY_MARKERS = tuple(f".{h}." for h in _VISION_MODULE_HINTS)
_VISION_KEY_PREFIXES = tuple(f"{h}." for h in _VISION_MODULE_HINTS)
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def _inspect_adapter_config(adapter_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(adapter_path) / "adapter_config.json"
    if cfg_path.exists():
        return read_json(cfg_path)
    return {}


def _read_safetensors_keys(path: Path) -> Optional[list[str]]:
    """Read tensor names from a safetensors JSON header using pure stdlib (zero GPU deps)."""
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            header_bytes = fh.read(header_len)
            if len(header_bytes) < header_len:
                return None
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            return None
        return [str(k) for k in header.keys() if k != "__metadata__"]
    except (OSError, ValueError, struct.error):
        return None


def _strip_negative_lookarounds(pattern: str) -> str:
    """Remove balanced regex negative lookarounds ``(?!...)`` and ``(?<!...)``."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        if pattern.startswith("(?!", i) or pattern.startswith("(?<!", i):
            depth = 1
            i += 3 if pattern.startswith("(?!", i) else 4
            while i < n and depth > 0:
                if pattern[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if pattern[i] == "(":
                    depth += 1
                elif pattern[i] == ")":
                    depth -= 1
                i += 1
        else:
            out.append(pattern[i])
            i += 1
    return "".join(out)


def adapter_targets_vision_layers(adapter_path: str | Path) -> bool:
    """Detect whether a LoRA adapter targets vision-encoder modules.

    Inspects actual tensor keys in ``adapter_model.safetensors`` first (pure stdlib header
    read). Falls back to ``adapter_config.json["target_modules"]`` (treating ``"all-linear"``
    as vision-targeting and stripping negative lookarounds ``(?!...)``/``(?<!...)``) only
    when the safetensors file is absent or unreadable.
    """
    adapter_dir = Path(adapter_path)
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        keys = _read_safetensors_keys(st_path)
        if keys is not None:
            for key in keys:
                lowered = key.lower()
                if lowered.startswith(_VISION_KEY_PREFIXES) or any(
                    marker in lowered for marker in _VISION_KEY_MARKERS
                ):
                    return True
            return False

    adapter_cfg = _inspect_adapter_config(adapter_dir)
    targets = adapter_cfg.get("target_modules") or []
    if isinstance(targets, str):
        targets = [targets]
    for mod in targets:
        raw = str(mod).strip()
        if raw.lower() == "all-linear":
            return True
        stripped = _strip_negative_lookarounds(raw).lower()
        if any(hint in stripped for hint in _VISION_MODULE_HINTS):
            return True
    return False


def validate_adapter_base_model(
    model_id: str,
    adapter_path: Optional[str | Path],
) -> None:
    """Fail loudly if an adapter trained on ``_merged_init_model`` is evaluated on unmerged base."""
    if not adapter_path:
        return
    adapter_cfg = _inspect_adapter_config(adapter_path)
    base_model = adapter_cfg.get("base_model_name_or_path")
    if not base_model:
        return
    base_str = str(base_model).strip()
    model_str = str(model_id).strip()
    if "_merged_init_model" not in base_str:
        return
    if model_str == base_str:
        return
    try:
        if Path(model_str).exists() and Path(base_str).exists():
            if Path(model_str).resolve() == Path(base_str).resolve():
                return
    except OSError:
        pass
    raise ValueError(
        f"Adapter at {adapter_path} was trained on merged init checkpoint {base_str!r}, "
        f"which does not match --model {model_str!r}. Evaluating this adapter on an unmerged "
        "base model would silently drop the init-adapter (SFT/RFT) weights. Evaluate the "
        "saved 'final_merged_model' directory as --model without --adapter instead."
    )


def _detect_cuda_compute_capability() -> Optional[tuple[int, int]]:
    """Return ``(major, minor)`` CUDA compute capability if a GPU is available, else None."""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return int(major), int(minor)
    except Exception:
        pass
    return None


def _build_vllm_kwargs(
    model_id: str,
    adapter_path: Optional[str] = None,
    max_seq_length: int = 4096,
    max_pixels: Optional[int] = DEFAULT_MAX_PIXELS,
    max_images_per_prompt: int = 8,
    gpu_memory_utilization: Optional[float] = None,
    compute_capability: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    """Construct validated vLLM LLM(...) kwargs for multimodal VLM evaluation."""
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "max_model_len": max_seq_length,
        "trust_remote_code": True,
        "limit_mm_per_prompt": {"image": max_images_per_prompt},
    }
    if max_pixels is not None:
        llm_kwargs["mm_processor_kwargs"] = {"max_pixels": int(max_pixels)}
    if gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = float(gpu_memory_utilization)

    cc = compute_capability if compute_capability is not None else _detect_cuda_compute_capability()
    if cc is not None and cc[0] < 8:
        # Pre-Ampere GPUs (e.g. Tesla T4, SM 7.5) lack native bf16 and have tight 16 GB VRAM
        llm_kwargs["dtype"] = "half"
        llm_kwargs["enforce_eager"] = True

    if adapter_path:
        validate_adapter_base_model(model_id=model_id, adapter_path=adapter_path)
        adapter_cfg = _inspect_adapter_config(adapter_path)
        if adapter_targets_vision_layers(adapter_path):
            raise ValueError(
                f"Adapter at {adapter_path} targets vision-encoder modules which vLLM "
                "LoRA serving does not support. Use --backend hf or merge the adapter first."
            )
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = int(adapter_cfg.get("r", 32))
    return llm_kwargs


def _load_vllm_engine(
    model_id: str,
    adapter_path: Optional[str] = None,
    max_seq_length: int = 4096,
    max_pixels: Optional[int] = DEFAULT_MAX_PIXELS,
    gpu_memory_utilization: Optional[float] = None,
) -> tuple[Any, Any, Any]:
    """Lazily initialize a vLLM engine (with optional LoRA adapter) and HF processor."""
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    processor = _load_processor_with_fallback(
        model_id=model_id, adapter_path=adapter_path, max_pixels=max_pixels
    )
    llm_kwargs = _build_vllm_kwargs(
        model_id=model_id,
        adapter_path=adapter_path,
        max_seq_length=max_seq_length,
        max_pixels=max_pixels,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    lora_request = (
        LoRARequest("eval_adapter", 1, str(adapter_path)) if adapter_path else None
    )
    llm = LLM(**llm_kwargs)
    return llm, processor, lora_request


def _example_images(example: MedicalExample) -> list[Any]:
    imgs = getattr(example, "images", None)
    if imgs:
        return [img for img in imgs if img is not None]
    if example.image is not None:
        return [example.image]
    return []


def _extract_answer_logprobs(
    gen_ids: Any,
    scores: tuple[Any, ...],
    processor: Any,
    example: MedicalExample,
) -> Optional[dict[str, float]]:
    """Extract log-probabilities for candidate answers at the token right after ``<answer>``."""
    import torch

    tok = getattr(processor, "tokenizer", processor)
    if tok is None or not scores:
        return None

    ids = gen_ids.tolist() if hasattr(gen_ids, "tolist") else list(gen_ids)
    decoded_prefix = ""
    answer_pos: Optional[int] = None
    for idx, tok_id in enumerate(ids):
        piece = tok.decode([tok_id], skip_special_tokens=False)
        decoded_prefix += piece
        if "<answer>" in decoded_prefix:
            answer_pos = idx + 1
            break

    if answer_pos is None or answer_pos >= len(scores):
        return None

    # Skip leading pure-whitespace tokens (e.g. "<answer>\nA" or "<answer> A")
    while answer_pos < len(ids) and answer_pos < len(scores):
        piece = tok.decode([ids[answer_pos]], skip_special_tokens=False)
        if piece.strip():
            break
        answer_pos += 1

    if answer_pos >= len(scores):
        return None

    candidates = (
        list(example.choices.keys())
        if example.choices
        else (["yes", "no"] if example.answer_type == "yesno" else [])
    )
    if not candidates:
        return None

    step_logits = scores[answer_pos]
    log_probs = torch.log_softmax(step_logits.float(), dim=-1)
    result: dict[str, float] = {}
    for cand in candidates:
        cand_ids = tok.encode(str(cand), add_special_tokens=False)
        if cand_ids:
            result[str(cand)] = round(float(log_probs[cand_ids[0]].item()), 6)
    return result or None


def _build_gen_kwargs(max_new_tokens: int, temperature: float) -> dict[str, Any]:
    if temperature > 0.0:
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": temperature,
            "top_p": 0.9,
        }
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }


def _generate_batch(
    model: Any,
    processor: Any,
    examples: list[MedicalExample],
    include_confidence: bool,
    max_new_tokens: int,
    temperature: float,
    capture_logprobs: bool = False,
) -> list[str] | tuple[list[str], list[Optional[dict[str, float]]]]:
    """Generate completions for a homogeneous batch (multimodal or text)."""
    import torch

    texts: list[str] = []
    images: list[Any] = []
    has_images = any(bool(_example_images(ex)) for ex in examples)

    for ex in examples:
        msgs = build_messages(ex, include_confidence=include_confidence)
        prompt_str = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        texts.append(prompt_str)
        if has_images:
            ex_imgs = _example_images(ex)
            images.extend(ex_imgs)

    if has_images:
        inputs = processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
    else:
        inputs = processor(
            text=texts,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

    gen_kwargs = _build_gen_kwargs(max_new_tokens=max_new_tokens, temperature=temperature)
    if capture_logprobs:
        gen_kwargs["return_dict_in_generate"] = True
        gen_kwargs["output_scores"] = True

    with torch.inference_mode():
        output = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    if capture_logprobs:
        output_ids = output.sequences
        new_tokens = output_ids[:, prompt_len:]
        decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)
        scores = output.scores or ()
        batch_logprobs: list[Optional[dict[str, float]]] = []
        for batch_idx, ex in enumerate(examples):
            per_item_scores = tuple(step_tensor[batch_idx] for step_tensor in scores)
            batch_logprobs.append(
                _extract_answer_logprobs(new_tokens[batch_idx], per_item_scores, processor, ex)
            )
        return decoded, batch_logprobs

    new_tokens = output[:, prompt_len:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)


def _generate_batch_vllm_multi(
    llm: Any,
    processor: Any,
    examples: list[MedicalExample],
    include_confidence: bool,
    max_new_tokens: int,
    temperature: float,
    num_samples: int = 1,
    lora_request: Any = None,
    seed: Optional[int] = None,
    top_p: Optional[float] = None,
) -> list[list[str]]:
    """Generate ``num_samples`` completions per prompt via a single vLLM call (prefix-shared)."""
    from vllm import SamplingParams

    vllm_inputs: list[dict[str, Any]] = []
    for ex in examples:
        msgs = build_messages(ex, include_confidence=include_confidence)
        prompt_str = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        ex_imgs = _example_images(ex)
        if ex_imgs:
            mm_val: Any = ex_imgs[0] if len(ex_imgs) == 1 else ex_imgs
            vllm_inputs.append({"prompt": prompt_str, "multi_modal_data": {"image": mm_val}})
        else:
            vllm_inputs.append({"prompt": prompt_str})

    n = max(1, int(num_samples))
    resolved_top_p = (
        float(top_p) if top_p is not None else (0.9 if temperature > 0.0 else 1.0)
    )
    sp_kwargs: dict[str, Any] = {
        "n": n,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": resolved_top_p,
    }
    if seed is not None:
        sp_kwargs["seed"] = seed
    sampling_params = SamplingParams(**sp_kwargs)

    gen_kwargs: dict[str, Any] = {}
    if lora_request is not None:
        gen_kwargs["lora_request"] = lora_request
    outputs = llm.generate(vllm_inputs, sampling_params, **gen_kwargs)
    return [[cand.text for cand in out.outputs] if out.outputs else [""] * n for out in outputs]


def _generate_batch_vllm(
    llm: Any,
    processor: Any,
    examples: list[MedicalExample],
    include_confidence: bool,
    max_new_tokens: int,
    temperature: float,
    lora_request: Any = None,
    seed: Optional[int] = None,
    top_p: Optional[float] = None,
) -> list[str]:
    multi = _generate_batch_vllm_multi(
        llm=llm,
        processor=processor,
        examples=examples,
        include_confidence=include_confidence,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        num_samples=1,
        lora_request=lora_request,
        seed=seed,
        top_p=top_p,
    )
    return [seqs[0] if seqs else "" for seqs in multi]


def _dataset_default_chance(examples: Sequence[MedicalExample]) -> float:
    """Compute per-dataset chance baseline 1/k from answer choices (fallback 0.5)."""
    chances: list[float] = []
    for ex in examples:
        if ex.choices and len(ex.choices) > 0:
            chances.append(1.0 / len(ex.choices))
        elif ex.answer_type == "yesno":
            chances.append(0.5)
    if not chances:
        return 0.5
    return float(sum(chances) / len(chances))


def evaluate_examples(
    model: Any,
    processor: Any,
    examples: list[MedicalExample],
    batch_size: int = 8,
    include_confidence: bool = True,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    perturbation: str = "none",
    severity: float = 0.0,
    seed: int = 42,
    num_samples: int = 1,
    backend: str = "hf",
    lora_request: Any = None,
    capture_logprobs: bool = False,
    completed_keys: Optional[set[tuple[str, str, int]]] = None,
    stream_path: Optional[Path] = None,
) -> list[PredictionRecord]:
    """Run batched inference and deterministic grading over a list of examples."""
    if backend == "vllm" and capture_logprobs:
        raise ValueError(
            "--logprobs is not supported with --backend vllm; pass --backend hf to capture answer-token logprobs."
        )
    perturbed = [
        apply_perturbation(ex, perturbation=perturbation, severity=severity, seed=seed)
        for ex in examples
    ]
    records: list[PredictionRecord] = []
    done_keys = completed_keys if completed_keys is not None else set()
    n_samples = max(1, int(num_samples))

    # Fast path for vLLM multi-sample mining: generate all n_samples per prompt in one call
    # so vision encoders & prompt KV prefixes run once instead of n_samples times.
    if backend == "vllm" and n_samples > 1:
        pending_multi = [
            ex
            for ex in perturbed
            if any((ex.dataset, ex.id, k) not in done_keys for k in range(n_samples))
        ]
        for start in range(0, len(pending_multi), batch_size):
            batch = pending_multi[start : start + batch_size]
            raw_multi = _generate_batch_vllm_multi(
                llm=model,
                processor=processor,
                examples=batch,
                include_confidence=include_confidence,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                num_samples=n_samples,
                lora_request=lora_request,
                seed=seed,
                top_p=top_p,
            )
            batch_records: list[PredictionRecord] = []
            for ex, sample_texts in zip(batch, raw_multi):
                valid_choices = list(ex.choices.keys()) if ex.choices else None
                for sample_idx, raw in enumerate(sample_texts):
                    key = (ex.dataset, ex.id, sample_idx)
                    if key in done_keys:
                        continue
                    parsed = parse_response(
                        raw,
                        answer_type=ex.answer_type,
                        valid_choices=valid_choices,
                        require_confidence=include_confidence,
                    )
                    correct = is_correct(parsed.answer, ex.answer, ex.answer_type)
                    rec = PredictionRecord(
                        id=ex.id,
                        dataset=ex.dataset,
                        gold_answer=ex.answer,
                        pred_answer=parsed.answer,
                        confidence=parsed.confidence,
                        raw_output=raw,
                        correct=correct,
                        parse_ok=parsed.parse_ok,
                        format_ok=parsed.format_ok,
                        perturbation=perturbation,
                        severity=severity,
                        answer_logprobs=None,
                        sample_idx=sample_idx,
                    )
                    batch_records.append(rec)
                    done_keys.add(key)

            if stream_path is not None and batch_records:
                append_jsonl(stream_path, [r.to_dict() for r in batch_records])
            records.extend(batch_records)
        return records

    for sample_idx in range(n_samples):
        pending = [
            ex for ex in perturbed if (ex.dataset, ex.id, sample_idx) not in done_keys
        ]
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            batch_logprobs: list[Optional[dict[str, float]]] = [None] * len(batch)

            if backend == "vllm":
                raw_outputs = _generate_batch_vllm(
                    llm=model,
                    processor=processor,
                    examples=batch,
                    include_confidence=include_confidence,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    lora_request=lora_request,
                    seed=seed + sample_idx,
                    top_p=top_p,
                )
            elif capture_logprobs:
                gen_result = _generate_batch(
                    model=model,
                    processor=processor,
                    examples=batch,
                    include_confidence=include_confidence,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    capture_logprobs=True,
                )
                raw_outputs, batch_logprobs = gen_result  # type: ignore[misc]
            else:
                raw_outputs = _generate_batch(
                    model=model,
                    processor=processor,
                    examples=batch,
                    include_confidence=include_confidence,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    capture_logprobs=False,
                )  # type: ignore[assignment]

            batch_records: list[PredictionRecord] = []
            for ex, raw, logprobs in zip(batch, raw_outputs, batch_logprobs):
                valid_choices = list(ex.choices.keys()) if ex.choices else None
                parsed = parse_response(
                    raw,
                    answer_type=ex.answer_type,
                    valid_choices=valid_choices,
                    require_confidence=include_confidence,
                )
                correct = is_correct(parsed.answer, ex.answer, ex.answer_type)
                rec = PredictionRecord(
                    id=ex.id,
                    dataset=ex.dataset,
                    gold_answer=ex.answer,
                    pred_answer=parsed.answer,
                    confidence=parsed.confidence,
                    raw_output=raw,
                    correct=correct,
                    parse_ok=parsed.parse_ok,
                    format_ok=parsed.format_ok,
                    perturbation=perturbation,
                    severity=severity,
                    answer_logprobs=logprobs,
                    sample_idx=sample_idx,
                )
                batch_records.append(rec)
                done_keys.add((ex.dataset, ex.id, sample_idx))

            if stream_path is not None and batch_records:
                append_jsonl(stream_path, [r.to_dict() for r in batch_records])
            records.extend(batch_records)
    return records


def _print_comparison(
    current_summary: dict[str, Any],
    current_records: list[PredictionRecord],
    baseline_path: Path,
) -> None:
    if not baseline_path.exists():
        print(f"Baseline not found at {baseline_path}; skipping comparison.")
        return
    base_summary = read_json(baseline_path)
    base_preds_path = baseline_path.with_name(f"{baseline_path.stem}_predictions.jsonl")
    base_by_ds: dict[str, dict[str, bool]] = {}
    if base_preds_path.exists():
        for row in read_jsonl(base_preds_path):
            rec = PredictionRecord.from_dict(row)
            if int(getattr(rec, "sample_idx", 0)) == 0:
                base_by_ds.setdefault(rec.dataset, {})[rec.id] = rec.correct

    cur_by_ds: dict[str, dict[str, bool]] = {}
    for rec in current_records:
        if int(getattr(rec, "sample_idx", 0)) == 0:
            cur_by_ds.setdefault(rec.dataset, {})[rec.id] = rec.correct

    print("\n=== Comparison vs. Baseline ===")
    for ds, stats in current_summary["datasets"].items():
        b_stats = base_summary.get("datasets", {}).get(ds)
        if not b_stats:
            continue
        delta_acc = (stats["accuracy"] - b_stats["accuracy"]) * 100.0
        common = sorted(
            set(base_by_ds.get(ds, {}).keys()) & set(cur_by_ds.get(ds, {}).keys())
        )
        pval_str = ""
        if common:
            p = mcnemar_exact_pvalue(
                [base_by_ds[ds][i] for i in common],
                [cur_by_ds[ds][i] for i in common],
            )
            pval_str = f" (McNemar p={p:.4f})"
        print(
            f"  {ds:20s}: {b_stats['accuracy']*100:5.1f}% -> {stats['accuracy']*100:5.1f}% "
            f"({delta_acc:+5.1f} pp){pval_str}"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_eval_args(argv)
    validate_adapter_base_model(model_id=args.model, adapter_path=args.adapter)

    out_path = Path(args.output)
    preds_path = out_path.with_name(f"{out_path.stem}_predictions.jsonl")

    existing_records: list[PredictionRecord] = []
    completed_keys: set[tuple[str, str, int]] = set()
    if args.resume:
        existing_records, completed_keys = load_completed_keys(preds_path)
        if existing_records:
            print(
                f"Resume enabled: loaded {len(existing_records)} completed predictions "
                f"from {preds_path}"
            )
    elif preds_path.exists():
        preds_path.unlink()

    lora_request = None
    if args.backend == "vllm":
        model, processor, lora_request = _load_vllm_engine(
            model_id=args.model,
            adapter_path=args.adapter,
            max_seq_length=args.max_model_len,
            max_pixels=args.max_pixels,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    else:
        model, processor = _load_model_and_processor(
            model_id=args.model,
            adapter_path=args.adapter,
            load_in_4bit=not args.no_4bit,
            max_seq_length=args.max_model_len,
            max_pixels=args.max_pixels,
        )

    data_seed = args.data_seed if args.data_seed is not None else args.seed
    excluded_ids: set[str] = set()
    if args.exclude_ids_from:
        excluded_ids = load_excluded_ids(args.exclude_ids_from)
        print(
            f"Loaded {len(excluded_ids)} excluded IDs from {args.exclude_ids_from}"
        )

    existing_by_ds: dict[str, list[PredictionRecord]] = {}
    for rec in existing_records:
        if excluded_ids and str(rec.id) in excluded_ids:
            continue
        existing_by_ds.setdefault(rec.dataset, []).append(rec)

    all_records: list[PredictionRecord] = []
    per_dataset: dict[str, Any] = {}
    for ds_name in args.datasets:
        examples = load_benchmark(ds_name, limit=args.limit, seed=data_seed)
        if excluded_ids:
            before_n = len(examples)
            examples = [ex for ex in examples if str(ex.id) not in excluded_ids]
            print(
                f"[{ds_name}] Excluded {before_n - len(examples)}/{before_n} IDs "
                f"-> {len(examples)} remaining"
            )
        new_recs = evaluate_examples(
            model=model,
            processor=processor,
            examples=examples,
            batch_size=args.batch_size,
            include_confidence=not args.no_confidence,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            perturbation=args.perturb,
            severity=args.severity,
            seed=args.seed,
            num_samples=args.num_samples,
            backend=args.backend,
            lora_request=lora_request,
            capture_logprobs=args.logprobs,
            completed_keys=completed_keys,
            stream_path=preds_path,
        )
        ds_recs = existing_by_ds.get(ds_name, []) + new_recs
        ds_chance = _dataset_default_chance(examples)
        per_dataset[ds_name] = summarize_predictions(
            ds_recs, seed=args.seed, default_chance=ds_chance
        )
        all_records.extend(ds_recs)
        s = per_dataset[ds_name]
        print(
            f"[{ds_name}] n={s['n']} acc={s['accuracy']*100:.1f}% "
            f"parse={s['parse_rate']*100:.1f}% fmt={s['format_rate']*100:.1f}% "
            f"ece={s['ece']} brier={s['brier']}"
        )

    from .metrics import macro_summarize

    metadata = RunMetadata(
        arm=args.arm,
        model_id=args.model,
        adapter_path=args.adapter,
        seed=args.seed,
        perturbation=args.perturb,
        severity=args.severity,
        datasets=list(args.datasets),
        dataset_pins=get_dataset_pins(args.datasets),
        git_commit=get_git_commit(),
    )
    summary = {
        "metadata": metadata.to_dict(),
        "datasets": per_dataset,
        "overall": summarize_predictions(all_records, seed=args.seed),
        "macro": macro_summarize(per_dataset),
    }

    write_json(out_path, summary)
    if not preds_path.exists():
        write_jsonl(preds_path, [r.to_dict() for r in all_records])
    print(f"Saved summary -> {out_path} and predictions -> {preds_path}")

    if args.compare:
        _print_comparison(summary, all_records, Path(args.compare))


if __name__ == "__main__":
    main()
