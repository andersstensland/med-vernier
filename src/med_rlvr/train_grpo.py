"""Arms 2 & 3: Binary vs. Brier-Calibrated GRPO for Qwen3-VL-4B on Colab Pro L4."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from .contamination import filter_contaminated
from .data import build_grpo_record, load_benchmark
from .rewards import make_reward_funcs
from .schema import read_json, write_json


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Binary or Brier-Calibrated GRPO on multimodal medical VQA."
    )
    parser.add_argument("--config", default="configs/grpo_brier.yaml")
    parser.add_argument("--reward-mode", choices=["binary", "brier"], default=None)
    parser.add_argument("--brier-weight", type=float, default=None)
    parser.add_argument("--frontier-ids", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    reward_mode = args.reward_mode or cfg.get("reward_mode", "brier")
    brier_weight = (
        args.brier_weight
        if args.brier_weight is not None
        else float(cfg.get("brier_weight", 0.5))
    )
    format_weight = float(cfg.get("format_weight", 0.2))
    output_dir = args.output_dir or cfg["output_dir"]
    seed = int(cfg.get("seed", 42))

    # 1. Load train pool + enforce zero contamination against eval sets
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

    # 2. Optional TraceMed AutoData-inspired capability-frontier filter
    frontier_path = args.frontier_ids or cfg.get("frontier_ids")
    if frontier_path:
        frontier_set = set(read_json(frontier_path).get("frontier_ids", []))
        before = len(train_examples)
        train_examples = [ex for ex in train_examples if ex.id in frontier_set]
        print(f"Frontier filter applied: {len(train_examples)}/{before} prompts kept")

    # 3. Lazy-import Unsloth + TRL GRPO stack
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastVisionModel

    base_source = args.init_adapter or cfg.get("init_adapter") or cfg["model_id"]
    model, processor = FastVisionModel.from_pretrained(
        model_name=base_source,
        max_seq_length=int(cfg.get("max_seq_length", 2048)),
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        fast_inference=bool(cfg.get("fast_inference", True)),
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.55)),
    )

    if not (args.init_adapter or cfg.get("init_adapter")):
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

    include_conf = reward_mode == "brier"
    grpo_rows = [
        build_grpo_record(ex, include_confidence=include_conf) for ex in train_examples
    ]
    train_dataset = Dataset.from_list(grpo_rows)

    reward_funcs = make_reward_funcs(
        mode=reward_mode,
        brier_weight=brier_weight,
        format_weight=format_weight,
    )

    grpo_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=float(cfg.get("learning_rate", 5e-6)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 4)),
        num_generations=int(cfg.get("num_generations", 4)),
        max_prompt_length=int(cfg.get("max_prompt_length", 1024)),
        max_completion_length=int(cfg.get("max_completion_length", 384)),
        max_steps=args.max_steps if args.max_steps is not None else int(cfg.get("max_steps", 400)),
        beta=float(cfg.get("kl_beta", 0.04)),
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_steps=int(cfg.get("save_steps", 50)),
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        bf16=True,
        optim="adamw_8bit",
        seed=seed,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_dataset,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_dir = Path(output_dir) / "final_adapter"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    print(f"Saved GRPO ({reward_mode}) adapter -> {final_dir}")


if __name__ == "__main__":
    main()
