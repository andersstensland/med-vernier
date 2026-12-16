"""Arm 1: Memory-efficient LoRA SFT / Calibrated-RFT for Qwen3-VL-4B."""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from .callbacks import (
    atomic_copy_file,
    build_trainer_callbacks,
    resolve_resume_checkpoint,
    sync_final_adapter,
)
from .contamination import filter_contaminated
from .data import build_sft_record, load_benchmark
from .eval import apply_max_pixels
from .schema import read_jsonl, write_json


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_report_to(cli_value: Optional[str], cfg: dict[str, Any]) -> str:
    if cli_value is not None:
        return cli_value
    cfg_val = cfg.get("report_to")
    if cfg_val is not None:
        return str(cfg_val)
    return "wandb" if os.environ.get("WANDB_API_KEY") else "none"


def _save_resolved_config(
    cfg: dict[str, Any],
    output_dir: str | Path,
    sync_dir: Optional[str | Path] = None,
) -> Path:
    out_path = Path(output_dir) / "config_resolved.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    if sync_dir is not None:
        atomic_copy_file(out_path, Path(sync_dir) / "config_resolved.yaml")
    return out_path


def _build_sft_config(sft_config_cls: Any, sft_kwargs: dict[str, Any]) -> Any:
    """Instantiate SFTConfig across transformers 4.x/5.x (warmup_ratio -> warmup_steps)."""
    filtered = dict(sft_kwargs)
    try:
        sig = inspect.signature(sft_config_cls.__init__)
        params = sig.parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if not accepts_var_kw and "warmup_ratio" not in params and "warmup_ratio" in filtered:
            ratio = filtered.pop("warmup_ratio")
            if "warmup_steps" in params and "warmup_steps" not in filtered:
                filtered["warmup_steps"] = ratio
    except (TypeError, ValueError):
        pass
    return sft_config_cls(**filtered)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run LoRA SFT on multimodal medical VQA.")
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--sync-dir", default=None)
    parser.add_argument("--rft-rollouts", default=None)
    parser.add_argument("--rft-conf-smoothing", type=float, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--report-to", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    output_dir = args.output_dir or cfg["output_dir"]
    sync_dir = args.sync_dir or cfg.get("sync_dir")
    rft_rollouts = args.rft_rollouts or cfg.get("rft_rollouts")
    rft_conf_smoothing = (
        args.rft_conf_smoothing
        if args.rft_conf_smoothing is not None
        else float(cfg.get("rft_conf_smoothing", 0.5))
    )
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    data_seed = args.data_seed if args.data_seed is not None else int(cfg.get("data_seed", 42))
    report_to = resolve_report_to(args.report_to, cfg)
    max_steps = args.max_steps if args.max_steps is not None else int(cfg.get("max_steps", -1))
    save_total_limit = int(cfg.get("save_total_limit", 2))
    max_seq_length = int(cfg.get("max_seq_length", 2048))

    resolved_cfg = dict(cfg)
    resolved_cfg.update(
        {
            "output_dir": str(output_dir),
            "sync_dir": str(sync_dir) if sync_dir is not None else None,
            "rft_rollouts": str(rft_rollouts) if rft_rollouts is not None else None,
            "rft_conf_smoothing": rft_conf_smoothing,
            "seed": seed,
            "data_seed": data_seed,
            "report_to": report_to,
            "max_steps": max_steps,
            "max_seq_length": max_seq_length,
        }
    )
    _save_resolved_config(resolved_cfg, output_dir, sync_dir=sync_dir)

    # 1. Load train + eval pools with fixed data_seed so multi-seed runs share identical prompts
    train_examples = []
    for ds_spec in cfg["train_datasets"]:
        train_examples.extend(
            load_benchmark(
                ds_spec["name"],
                limit=ds_spec.get("limit"),
                seed=data_seed,
                closed_only=bool(ds_spec.get("closed_only", True)),
            )
        )

    eval_examples = []
    for eval_name in cfg.get("contamination_check_datasets", []):
        eval_examples.extend(load_benchmark(eval_name, seed=data_seed))

    if eval_examples:
        train_examples, contam_report = filter_contaminated(
            train_examples, eval_examples, ngram_n=13
        )
        contam_path = Path(output_dir) / "contamination_report.json"
        write_json(contam_path, contam_report)
        if sync_dir is not None:
            atomic_copy_file(contam_path, Path(sync_dir) / "contamination_report.json")
        print(
            f"Contamination filter: kept {contam_report['train_kept']}/"
            f"{contam_report['train_total']} (removed {contam_report['train_removed']})"
        )

    # 2. Lazy-import GPU training stack (Unsloth MUST precede trl/transformers)
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=cfg["model_id"],
        max_seq_length=max_seq_length,
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        use_gradient_checkpointing="unsloth",
    )

    apply_max_pixels(tokenizer, cfg.get("max_pixels"))

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=bool(cfg.get("finetune_vision_layers", False)),
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
        bias="none",
        random_state=seed,
    )

    include_conf = bool(cfg.get("include_confidence", True))
    if rft_rollouts:
        from .data import build_rft_sft_records

        rollout_rows = read_jsonl(rft_rollouts)
        sft_rows = build_rft_sft_records(
            train_examples,
            rollout_rows,
            min_correct=int(cfg.get("rft_min_correct", 1)),
            include_confidence=include_conf,
            conf_smoothing=rft_conf_smoothing,
        )
        print(
            f"Built {len(sft_rows)} Calibrated-RFT SFT records from {rft_rollouts} "
            f"(conf_smoothing={rft_conf_smoothing})"
        )
    else:
        sft_rows = [
            build_sft_record(ex, include_confidence=include_conf) for ex in train_examples
        ]

    if not sft_rows:
        raise ValueError(
            "SFT training dataset is empty (0 rows after contamination/RFT filtering). "
            "Check --rft-rollouts or train_datasets configuration."
        )

    FastVisionModel.for_training(model)
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    sft_args = _build_sft_config(
        SFTConfig,
        {
            "output_dir": output_dir,
            "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 2)),
            "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 8)),
            "learning_rate": float(cfg.get("learning_rate", 2e-4)),
            "num_train_epochs": float(cfg.get("num_train_epochs", 2.0)),
            "max_steps": max_steps,
            "max_length": max_seq_length,
            "warmup_ratio": float(cfg.get("warmup_ratio", 0.05)),
            "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
            "logging_steps": int(cfg.get("logging_steps", 10)),
            "save_steps": int(cfg.get("save_steps", 50)),
            "save_total_limit": save_total_limit,
            "bf16": use_bf16,
            "fp16": not use_bf16,
            "optim": "adamw_8bit",
            "seed": seed,
            "remove_unused_columns": False,
            "dataset_text_field": "",
            "dataset_kwargs": {"skip_prepare_dataset": True},
            "report_to": report_to,
        },
    )

    callbacks = build_trainer_callbacks(
        local_dir=output_dir,
        sync_dir=sync_dir,
        save_total_limit=save_total_limit,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=sft_rows,
        args=sft_args,
        callbacks=callbacks,
    )

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    if (
        resume_ckpt is None
        and args.resume_from_checkpoint
        and args.resume_from_checkpoint.strip().lower() == "auto"
        and sync_dir is not None
    ):
        resume_ckpt = resolve_resume_checkpoint("auto", Path(sync_dir) / "checkpoints")

    trainer.train(resume_from_checkpoint=resume_ckpt)
    final_dir = Path(output_dir) / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    synced = sync_final_adapter(final_dir, sync_dir)
    if synced is not None:
        print(f"Saved SFT adapter -> {final_dir} (synced -> {synced})")
    else:
        print(f"Saved SFT adapter -> {final_dir}")


if __name__ == "__main__":
    main()
