"""Batched GPU evaluator for multimodal and text medical benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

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


def _load_model_and_processor(
    model_id: str,
    adapter_path: Optional[str] = None,
    load_in_4bit: bool = True,
    max_seq_length: int = 2048,
) -> tuple[Any, Any]:
    """Load Qwen3-VL / VLM with Unsloth FastVisionModel (falls back to HF Transformers)."""
    try:
        from unsloth import FastVisionModel

        model, processor = FastVisionModel.from_pretrained(
            model_name=adapter_path or model_id,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
        )
        FastVisionModel.for_inference(model)
        return model, processor
    except ImportError:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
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


def _generate_batch(
    model: Any,
    processor: Any,
    examples: list[MedicalExample],
    include_confidence: bool,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    """Generate completions for a homogeneous batch (multimodal or text)."""
    import torch

    texts: list[str] = []
    images: list[Any] = []
    has_images = any(ex.image is not None for ex in examples)

    for ex in examples:
        msgs = build_messages(ex, include_confidence=include_confidence)
        prompt_str = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        texts.append(prompt_str)
        if has_images:
            images.append(ex.image)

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

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = output_ids[:, prompt_len:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)


def evaluate_examples(
    model: Any,
    processor: Any,
    examples: list[MedicalExample],
    batch_size: int = 8,
    include_confidence: bool = True,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    perturbation: str = "none",
    severity: float = 0.0,
    seed: int = 42,
) -> list[PredictionRecord]:
    """Run batched inference and deterministic grading over a list of examples."""
    perturbed = [
        apply_perturbation(ex, perturbation=perturbation, severity=severity, seed=seed)
        for ex in examples
    ]
    records: list[PredictionRecord] = []

    for start in range(0, len(perturbed), batch_size):
        batch = perturbed[start : start + batch_size]
        raw_outputs = _generate_batch(
            model=model,
            processor=processor,
            examples=batch,
            include_confidence=include_confidence,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for ex, raw in zip(batch, raw_outputs):
            valid_choices = list(ex.choices.keys()) if ex.choices else None
            parsed = parse_response(
                raw,
                answer_type=ex.answer_type,
                valid_choices=valid_choices,
                require_confidence=include_confidence,
            )
            correct = is_correct(parsed.answer, ex.answer, ex.answer_type)
            records.append(
                PredictionRecord(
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
                )
            )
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
            base_by_ds.setdefault(rec.dataset, {})[rec.id] = rec.correct

    cur_by_ds: dict[str, dict[str, bool]] = {}
    for rec in current_records:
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
    parser = argparse.ArgumentParser(description="Evaluate a medical VLM arm.")
    parser.add_argument("--arm", default="base")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["vqa_rad_test", "path_vqa_test", "medqa_test", "pubmedqa_test"],
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perturb", choices=PERTURBATIONS, default="none")
    parser.add_argument("--severity", type=float, default=0.0)
    parser.add_argument("--no-confidence", action="store_true")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--output", default="results/baseline.json")
    parser.add_argument("--compare", default=None)
    args = parser.parse_args(argv)

    model, processor = _load_model_and_processor(
        model_id=args.model,
        adapter_path=args.adapter,
        load_in_4bit=not args.no_4bit,
    )

    all_records: list[PredictionRecord] = []
    per_dataset: dict[str, Any] = {}
    for ds_name in args.datasets:
        examples = load_benchmark(ds_name, limit=args.limit, seed=args.seed)
        recs = evaluate_examples(
            model=model,
            processor=processor,
            examples=examples,
            batch_size=args.batch_size,
            include_confidence=not args.no_confidence,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            perturbation=args.perturb,
            severity=args.severity,
            seed=args.seed,
        )
        per_dataset[ds_name] = summarize_predictions(recs, seed=args.seed)
        all_records.extend(recs)
        s = per_dataset[ds_name]
        print(
            f"[{ds_name}] n={s['n']} acc={s['accuracy']*100:.1f}% "
            f"parse={s['parse_rate']*100:.1f}% ece={s['ece']} brier={s['brier']}"
        )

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
    }

    out_path = Path(args.output)
    preds_path = out_path.with_name(f"{out_path.stem}_predictions.jsonl")
    write_json(out_path, summary)
    write_jsonl(preds_path, [r.to_dict() for r in all_records])
    print(f"Saved summary -> {out_path} and predictions -> {preds_path}")

    if args.compare:
        _print_comparison(summary, all_records, Path(args.compare))


if __name__ == "__main__":
    main()
