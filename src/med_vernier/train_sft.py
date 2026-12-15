"""Arm 1: Memory-efficient LoRA SFT for Qwen3-VL-4B on Colab Pro L4 (24GB)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from .contamination import filter_contaminated
from .data import build_sft_record, load_benchmark
from .schema import write_json


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run LoRA SFT on multimodal medical VQA.")
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    output_dir = args.output_dir or cfg["output_dir"]
    seed = int(cfg.get("seed", 42))

    # 1. Load train + eval pools and enforce zero contamination
    train_examples = []
    for ds_spec in cfg["train_datasets"]:
        train_examples.extend(
            load_benchmark(
                ds_spec["name"],
                limit=ds_spec.get("limit"),
                seed=seed,
                closed_only=bool(ds_spec.get("closed_only", True)),
            )
        )

    eval_examples = []
    for eval_name in cfg.get("contamination_check_datasets", []):
        eval_examples.extend(load_benchmark(eval_name, seed=seed))

    if eval_examples:
        train_examples, contam_report = filter_contaminated(
            train_examples, eval_examples, ngram_n=13
        )
        write_json(Path(output_dir) / "contamination_report.json", contam_report)
        print(
            f"Contamination filter: kept {contam_report['train_kept']}/"
            f"{contam_report['train_total']} (removed {contam_report['train_removed']})"
        )

    # 2. Lazy-import GPU training stack
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=cfg["model_id"],
        max_seq_length=int(cfg.get("max_seq_length", 2048)),
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=bool(cfg.get("finetune_vision_layers", True)),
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
    sft_rows = [
        build_sft_record(ex, include_confidence=include_conf) for ex in train_examples
    ]

    FastVisionModel.for_training(model)
    sft_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        num_train_epochs=float(cfg.get("num_train_epochs", 2.0)),
        max_steps=args.max_steps if args.max_steps is not None else int(cfg.get("max_steps", -1)),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 50)),
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        bf16=True,
        optim="adamw_8bit",
        seed=seed,
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=sft_rows,
        args=sft_args,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_dir = Path(output_dir) / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved SFT adapter -> {final_dir}")


if __name__ == "__main__":
    main()
