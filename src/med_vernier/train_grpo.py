"""Arms 2 & 3: Binary vs. Brier-Calibrated GRPO for Qwen3-VL-4B."""

from __future__ import annotations

import argparse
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
from .data import load_benchmark
from .rewards import make_reward_funcs
from .schema import read_json, write_json

REWARD_MODES = ("binary", "brier", "bare_brier", "log_score")


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def validate_grpo_config(cfg: dict[str, Any]) -> None:
    """Reject incompatible Unsloth vLLM colocate + vision-LoRA configurations."""
    fast_inference = bool(cfg.get("fast_inference", False))
    finetune_vision = bool(cfg.get("finetune_vision_layers", False))
    if fast_inference and finetune_vision:
        raise ValueError(
            "Incompatible GRPO config: fast_inference=True cannot be combined with "
            "finetune_vision_layers=True in Unsloth vLLM colocate mode. "
            "Set finetune_vision_layers: false (recommended) or fast_inference: false."
        )


def resolve_report_to(cli_value: Optional[str], cfg: dict[str, Any]) -> str:
    if cli_value is not None:
        return cli_value
    cfg_val = cfg.get("report_to")
    if cfg_val is not None:
        return str(cfg_val)
    return "wandb" if os.environ.get("WANDB_API_KEY") else "none"


def _parse_scale_rewards(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", "none"}:
        return False
    return str(value).strip()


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


def validate_init_adapter_for_grpo(
    init_adapter: Optional[str | Path],
    fast_inference: bool,
) -> None:
    """Reject vision-LoRA init adapters under vLLM colocate fast_inference=True."""
    if not init_adapter or not fast_inference:
        return
    cfg_path = Path(init_adapter) / "adapter_config.json"
    if not cfg_path.exists():
        return
    adapter_cfg = read_json(cfg_path)
    targets = adapter_cfg.get("target_modules") or []
    if isinstance(targets, str):
        targets = [targets]
    vision_hints = ("visual", "vision_tower", "merger", "multi_modal_projector")
    if any(any(h in str(m).lower() for h in vision_hints) for m in targets):
        raise ValueError(
            f"Init adapter {init_adapter} targets vision-encoder layers, which are "
            "incompatible with fast_inference=True (vLLM colocate). Train SFT with "
            "finetune_vision_layers=False or disable fast_inference."
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Binary or Brier-Calibrated GRPO on multimodal medical VQA."
    )
    parser.add_argument("--config", default="configs/grpo_brier.yaml")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default=None)
    parser.add_argument("--brier-weight", type=float, default=None)
    parser.add_argument("--frontier-ids", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--sync-dir", default=None)
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--scale-rewards", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--report-to", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    validate_grpo_config(cfg)

    reward_mode = args.reward_mode or str(cfg.get("reward_mode", "brier"))
    brier_weight = (
        args.brier_weight
        if args.brier_weight is not None
        else float(cfg.get("brier_weight", 0.5))
    )
    format_weight = float(cfg.get("format_weight", 0.2))
    output_dir = args.output_dir or cfg["output_dir"]
    sync_dir = args.sync_dir or cfg.get("sync_dir")
    init_adapter = args.init_adapter or cfg.get("init_adapter")
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    report_to = resolve_report_to(args.report_to, cfg)
    max_steps = args.max_steps if args.max_steps is not None else int(cfg.get("max_steps", 400))
    save_total_limit = int(cfg.get("save_total_limit", 2))
    num_generations = int(cfg.get("num_generations", 4))
    generation_batch_size = int(cfg.get("generation_batch_size", num_generations))
    include_confidence = bool(cfg.get("include_confidence", True))
    scale_rewards = _parse_scale_rewards(
        args.scale_rewards if args.scale_rewards is not None else cfg.get("scale_rewards")
    )

    resolved_cfg = dict(cfg)
    resolved_cfg.update(
        {
            "reward_mode": reward_mode,
            "brier_weight": brier_weight,
            "format_weight": format_weight,
            "output_dir": str(output_dir),
            "sync_dir": str(sync_dir) if sync_dir is not None else None,
            "init_adapter": str(init_adapter) if init_adapter is not None else None,
            "seed": seed,
            "report_to": report_to,
            "max_steps": max_steps,
            "num_generations": num_generations,
            "generation_batch_size": generation_batch_size,
            "include_confidence": include_confidence,
            "scale_rewards": scale_rewards,
        }
    )
    _save_resolved_config(resolved_cfg, output_dir, sync_dir=sync_dir)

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
        contam_path = Path(output_dir) / "contamination_report.json"
        write_json(contam_path, contam_report)
        if sync_dir is not None:
            atomic_copy_file(contam_path, Path(sync_dir) / "contamination_report.json")

    # 2. Optional capability-frontier prompt filter (0 < pass@k < 1)
    frontier_path = args.frontier_ids or cfg.get("frontier_ids")
    if frontier_path:
        frontier_set = set(read_json(frontier_path).get("frontier_ids", []))
        before = len(train_examples)
        train_examples = [ex for ex in train_examples if ex.id in frontier_set]
        print(f"Frontier filter applied: {len(train_examples)}/{before} prompts kept")

    if not train_examples:
        raise ValueError(
            "GRPO training dataset is empty (0 prompts after contamination/frontier filtering). "
            "Check --frontier-ids or train_datasets configuration."
        )

    # 3. Lazy-import Unsloth + datasets + TRL GRPO stack (Unsloth MUST be first)
    from unsloth import FastVisionModel
    import torch
    from trl import GRPOConfig, GRPOTrainer

    from .data import build_grpo_dataset

    fast_inference = bool(cfg.get("fast_inference", True))
    load_in_4bit = bool(cfg.get("load_in_4bit", True))
    validate_init_adapter_for_grpo(init_adapter, fast_inference=fast_inference)

    model_source = cfg["model_id"]
    if init_adapter and fast_inference:
        # Merge SFT LoRA weights into a local merged checkpoint so Unsloth's vLLM
        # colocate engine + fresh GRPO LoRA hooks initialize cleanly.
        merged_dir = Path(output_dir) / "_merged_init_model"
        if not merged_dir.exists():
            print(f"Merging init adapter {init_adapter} -> {merged_dir} for vLLM GRPO...")
            base_m, base_p = FastVisionModel.from_pretrained(
                model_name=str(init_adapter),
                max_seq_length=int(cfg.get("max_seq_length", 2048)),
                load_in_4bit=False,
            )
            merged_dir.mkdir(parents=True, exist_ok=True)
            base_m.save_pretrained_merged(str(merged_dir), base_p, save_method="merged_16bit")
            del base_m
            torch.cuda.empty_cache()
        model_source = str(merged_dir)

    model, processor = FastVisionModel.from_pretrained(
        model_name=model_source,
        max_seq_length=int(cfg.get("max_seq_length", 2048)),
        load_in_4bit=load_in_4bit,
        fast_inference=fast_inference,
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.55)),
        use_gradient_checkpointing="unsloth",
    )

    max_pixels = cfg.get("max_pixels")
    if max_pixels is not None:
        img_proc = getattr(processor, "image_processor", None)
        if img_proc is not None and hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = int(max_pixels)

    if init_adapter and not fast_inference:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    else:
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

    FastVisionModel.for_training(model)

    train_dataset = build_grpo_dataset(
        train_examples,
        include_confidence=include_confidence,
    )

    reward_funcs = make_reward_funcs(
        mode=reward_mode,
        brier_weight=brier_weight,
        format_weight=format_weight,
        require_confidence=include_confidence,
    )

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    grpo_kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "learning_rate": float(cfg.get("learning_rate", 5e-6)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 4)),
        "num_generations": num_generations,
        "generation_batch_size": generation_batch_size,
        "max_prompt_length": int(cfg.get("max_prompt_length", 1024)),
        "max_completion_length": int(cfg.get("max_completion_length", 384)),
        "max_steps": max_steps,
        "beta": float(cfg.get("kl_beta", 0.04)),
        "logging_steps": int(cfg.get("logging_steps", 5)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "save_total_limit": save_total_limit,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "adamw_8bit",
        "seed": seed,
        "report_to": report_to,
    }
    if scale_rewards is not None:
        grpo_kwargs["scale_rewards"] = scale_rewards

    grpo_args = GRPOConfig(**grpo_kwargs)

    callbacks = build_trainer_callbacks(
        local_dir=output_dir,
        sync_dir=sync_dir,
        save_total_limit=save_total_limit,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_dataset,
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
    processor.save_pretrained(str(final_dir))
    synced = sync_final_adapter(final_dir, sync_dir)
    if synced is not None:
        print(f"Saved GRPO ({reward_mode}) adapter -> {final_dir} (synced -> {synced})")
    else:
        print(f"Saved GRPO ({reward_mode}) adapter -> {final_dir}")


if __name__ == "__main__":
    main()
