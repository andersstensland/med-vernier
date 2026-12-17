"""Arms 2 & 3: Binary vs. Brier-Calibrated GRPO for Qwen3-VL-4B."""

from __future__ import annotations

import argparse
import gc
import inspect
import math
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from .callbacks import (
    atomic_copy_file,
    build_trainer_callbacks,
    resolve_resume_checkpoint,
    sync_final_adapter,
)
from .contamination import filter_contaminated, load_excluded_ids
from .data import load_benchmark
from .eval import adapter_targets_vision_layers, apply_max_pixels
from .rewards import make_reward_funcs
from .schema import read_json, write_json

REWARD_MODES = ("binary", "brier", "bare_brier", "log_score", "group_brier")
_INIT_MERGE_MARKER = ".init_adapter_source.json"


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def validate_grpo_config(cfg: dict[str, Any]) -> None:
    """Reject incompatible Unsloth vLLM colocate + vision-LoRA configurations."""
    fast_inference = bool(cfg.get("fast_inference", True))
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


def _parse_scale_rewards(value: Any) -> Optional[str]:
    """Normalize CLI/YAML ``scale_rewards`` values to TRL 1.x strings ('group', 'batch', 'none')."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "group" if value else "none"
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"true", "1", "yes", "group"}:
        return "group"
    if text in {"false", "0", "no", "none"}:
        return "none"
    if text == "batch":
        return "batch"
    raise ValueError(
        f"Invalid --scale-rewards value {value!r}; expected one of 'group', 'batch', 'none', 'true', 'false'."
    )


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
    if adapter_targets_vision_layers(init_adapter):
        raise ValueError(
            f"Init adapter {init_adapter} targets vision-encoder layers, which are "
            "incompatible with fast_inference=True (vLLM colocate). Train SFT with "
            "finetune_vision_layers=False or disable fast_inference."
        )


def _is_merged_init_current(merged_dir: Path, init_adapter: str | Path) -> bool:
    """Return True iff ``merged_dir`` was atomically merged from the same resolved ``init_adapter``."""
    marker_path = merged_dir / _INIT_MERGE_MARKER
    if not merged_dir.is_dir() or not marker_path.is_file():
        return False
    try:
        marker = read_json(marker_path)
    except Exception:
        return False
    expected = str(Path(init_adapter).resolve())
    return isinstance(marker, dict) and marker.get("init_adapter") == expected


def _merge_lora_on_cpu(
    base_model_source: str | Path,
    adapter_dir: str | Path,
    target_dir: Path,
) -> None:
    """Merge a LoRA adapter into a clean BF16 checkpoint on CPU (0 GPU VRAM)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base_m = AutoModelForImageTextToText.from_pretrained(
        str(base_model_source),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_m = PeftModel.from_pretrained(base_m, str(adapter_dir))
    merged_m = peft_m.merge_and_unload()
    merged_m.save_pretrained(str(target_dir), safe_serialization=True)
    try:
        proc = AutoProcessor.from_pretrained(str(adapter_dir))
    except Exception:
        proc = AutoProcessor.from_pretrained(str(base_model_source))
    proc.save_pretrained(str(target_dir))
    del merged_m, peft_m, base_m, proc
    gc.collect()


def _merge_init_adapter_atomically(
    merged_dir: Path,
    init_adapter: str | Path,
    save_fn: Callable[[Path], None],
) -> Path:
    """Atomically merge ``init_adapter`` into ``merged_dir`` via ``_merged_init_model.tmp``.

    Writes a marker recording the resolved ``init_adapter`` path inside the temporary directory
    before replacing ``merged_dir``, so interrupted merges or changed ``--init-adapter`` paths
    always trigger a clean re-merge.
    """
    if _is_merged_init_current(merged_dir, init_adapter):
        return merged_dir

    resolved_init = str(Path(init_adapter).resolve())
    merged_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = merged_dir.parent / f"{merged_dir.name}.tmp"
    backup_dir = merged_dir.parent / f"{merged_dir.name}.old"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        save_fn(tmp_dir)
        write_json(tmp_dir / _INIT_MERGE_MARKER, {"init_adapter": resolved_init})
        if merged_dir.exists():
            os.replace(merged_dir, backup_dir)
        os.replace(tmp_dir, merged_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir.exists() and not merged_dir.exists():
            os.replace(backup_dir, merged_dir)
        raise
    return merged_dir


def _resolve_grpo_batch_settings(
    cfg: dict[str, Any],
    cli_num_generations: Optional[int] = None,
    cli_generation_batch_size: Optional[int] = None,
    cli_per_device_bs: Optional[int] = None,
    cli_grad_accum: Optional[int] = None,
) -> tuple[int, int, int, int]:
    """Resolve and validate ``(per_device_bs, grad_accum, num_generations, generation_batch_size)``.

    Ensures ``generation_batch_size`` is a positive multiple of ``num_generations`` and
    auto-scales ``gradient_accumulation_steps`` (when not explicitly overridden on CLI) so
    ``per_device_train_batch_size * gradient_accumulation_steps >= generation_batch_size``
    and is divisible cleanly across full generation groups.
    """
    per_device_bs = (
        int(cli_per_device_bs)
        if cli_per_device_bs is not None
        else int(cfg.get("per_device_train_batch_size", 1))
    )
    num_generations = (
        int(cli_num_generations)
        if cli_num_generations is not None
        else int(cfg.get("num_generations", 4))
    )
    if cli_generation_batch_size is not None:
        generation_batch_size = int(cli_generation_batch_size)
    elif cli_num_generations is not None:
        generation_batch_size = num_generations
    else:
        generation_batch_size = int(cfg.get("generation_batch_size", num_generations))

    if per_device_bs <= 0 or num_generations <= 0 or generation_batch_size <= 0:
        raise ValueError(
            "GRPO batch sizes and num_generations must be positive integers."
        )
    if generation_batch_size % num_generations != 0:
        raise ValueError(
            f"generation_batch_size ({generation_batch_size}) must be divisible by "
            f"num_generations ({num_generations})."
        )
    if generation_batch_size % per_device_bs != 0:
        raise ValueError(
            f"generation_batch_size ({generation_batch_size}) must be divisible by "
            f"per_device_train_batch_size ({per_device_bs})."
        )

    grad_accum = (
        int(cli_grad_accum)
        if cli_grad_accum is not None
        else int(cfg.get("gradient_accumulation_steps", 4))
    )
    if cli_grad_accum is None and (per_device_bs * grad_accum) < generation_batch_size:
        grad_accum = math.ceil(generation_batch_size / per_device_bs)

    if grad_accum <= 0:
        raise ValueError(f"gradient_accumulation_steps must be positive, got {grad_accum}")
    if (per_device_bs * grad_accum) % num_generations != 0:
        raise ValueError(
            f"per_device_train_batch_size * gradient_accumulation_steps "
            f"({per_device_bs} * {grad_accum} = {per_device_bs * grad_accum}) must be "
            f"a multiple of num_generations ({num_generations}) so optimizer steps align with full groups."
        )
    return per_device_bs, grad_accum, num_generations, generation_batch_size


def _build_grpo_config(grpo_config_cls: Any, grpo_kwargs: dict[str, Any]) -> Any:
    """Instantiate ``GRPOConfig``, dropping ``max_prompt_length`` if removed (TRL >= 0.28.0)."""
    filtered = dict(grpo_kwargs)
    try:
        sig = inspect.signature(grpo_config_cls.__init__)
        params = sig.parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if not accepts_var_kw and "max_prompt_length" not in params:
            filtered.pop("max_prompt_length", None)
    except (TypeError, ValueError):
        pass
    return grpo_config_cls(**filtered)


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
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--kl-beta", type=float, default=None)
    parser.add_argument("--per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--num-generations", type=int, default=None)
    parser.add_argument("--generation-batch-size", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--contamination-report", default=None)
    parser.add_argument("--scale-rewards", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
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
    fast_inference = bool(cfg.get("fast_inference", True))
    load_in_4bit = bool(cfg.get("load_in_4bit", True))
    validate_init_adapter_for_grpo(init_adapter, fast_inference=fast_inference)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    data_seed = args.data_seed if args.data_seed is not None else int(cfg.get("data_seed", 42))
    report_to = resolve_report_to(args.report_to, cfg)
    max_steps = args.max_steps if args.max_steps is not None else int(cfg.get("max_steps", 400))
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else float(cfg.get("learning_rate", 5e-6))
    )
    kl_beta = (
        args.kl_beta
        if args.kl_beta is not None
        else float(cfg.get("kl_beta", 0.04))
    )
    save_total_limit = int(cfg.get("save_total_limit", 2))
    (
        per_device_train_batch_size,
        gradient_accumulation_steps,
        num_generations,
        generation_batch_size,
    ) = _resolve_grpo_batch_settings(
        cfg,
        cli_num_generations=args.num_generations,
        cli_generation_batch_size=args.generation_batch_size,
        cli_per_device_bs=args.per_device_train_batch_size,
        cli_grad_accum=args.gradient_accumulation_steps,
    )
    gpu_memory_utilization = (
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else float(cfg.get("gpu_memory_utilization", 0.45))
    )
    include_confidence = bool(cfg.get("include_confidence", True))
    scale_rewards = _parse_scale_rewards(
        args.scale_rewards if args.scale_rewards is not None else cfg.get("scale_rewards")
    )
    frontier_path = args.frontier_ids or cfg.get("frontier_ids")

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
            "data_seed": data_seed,
            "report_to": report_to,
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "kl_beta": kl_beta,
            "per_device_train_batch_size": per_device_train_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "num_generations": num_generations,
            "generation_batch_size": generation_batch_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "contamination_report": str(args.contamination_report) if args.contamination_report else None,
            "frontier_ids": str(frontier_path) if frontier_path else None,
            "include_confidence": include_confidence,
            "scale_rewards": scale_rewards,
        }
    )
    _save_resolved_config(resolved_cfg, output_dir, sync_dir=sync_dir)

    # 1. Load train pool with fixed data_seed so multi-seed runs share identical prompt/frontier sets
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

    if args.contamination_report:
        excluded_ids = load_excluded_ids(args.contamination_report)
        before_c = len(train_examples)
        train_examples = [ex for ex in train_examples if str(ex.id) not in excluded_ids]
        print(
            f"Contamination filter (from {args.contamination_report}): "
            f"kept {len(train_examples)}/{before_c} (removed {before_c - len(train_examples)})"
        )
        contam_dst = Path(output_dir) / "contamination_report.json"
        atomic_copy_file(Path(args.contamination_report), contam_dst)
        if sync_dir is not None:
            atomic_copy_file(contam_dst, Path(sync_dir) / "contamination_report.json")
    else:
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

    # 2. Optional capability-frontier prompt filter (0 < pass@k < 1)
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

    model_source = cfg["model_id"]
    merged_dir: Optional[Path] = None
    if init_adapter and fast_inference:
        # Merge SFT/RFT LoRA weights onto clean BF16 base on CPU so Unsloth's vLLM
        # colocate engine + fresh GRPO LoRA hooks initialize with 0 residual VRAM.
        merged_dir = Path(output_dir) / "_merged_init_model"

        def _do_init_merge(target_dir: Path) -> None:
            print(
                f"Merging init adapter {init_adapter} onto {cfg['model_id']} "
                f"-> {merged_dir} on CPU for vLLM GRPO..."
            )
            _merge_lora_on_cpu(cfg["model_id"], init_adapter, target_dir)

        _merge_init_adapter_atomically(merged_dir, init_adapter, _do_init_merge)
        model_source = str(merged_dir)

    model, processor = FastVisionModel.from_pretrained(
        model_name=model_source,
        max_seq_length=int(cfg.get("max_seq_length", 2048)),
        load_in_4bit=load_in_4bit,
        fast_inference=fast_inference,
        gpu_memory_utilization=gpu_memory_utilization,
        use_gradient_checkpointing="unsloth",
    )

    apply_max_pixels(processor, cfg.get("max_pixels"))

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
        max_pixels=cfg.get("max_pixels"),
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
        "learning_rate": learning_rate,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_generations": num_generations,
        "generation_batch_size": generation_batch_size,
        "max_prompt_length": int(cfg.get("max_prompt_length", 1024)),
        "max_completion_length": int(cfg.get("max_completion_length", 384)),
        "max_steps": max_steps,
        "beta": kl_beta,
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

    grpo_args = _build_grpo_config(GRPOConfig, grpo_kwargs)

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

    if init_adapter and fast_inference:
        # Free GPU trainer/vLLM before merging GRPO delta LoRA onto _merged_init_model on CPU
        # to avoid post-training VRAM OOM and avoid bloating Google Drive with an ~8.9 GB copy.
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

        merged_final_dir = Path(output_dir) / "final_merged_model"
        merged_tmp_dir = Path(output_dir) / "final_merged_model.tmp"
        if merged_tmp_dir.exists():
            shutil.rmtree(merged_tmp_dir)
        merged_tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            print(
                f"Merging GRPO adapter {final_dir} onto {merged_dir} "
                f"-> {merged_final_dir} on CPU..."
            )
            _merge_lora_on_cpu(merged_dir or cfg["model_id"], final_dir, merged_tmp_dir)
            if merged_final_dir.exists():
                shutil.rmtree(merged_final_dir)
            os.replace(merged_tmp_dir, merged_final_dir)
        except Exception:
            if merged_tmp_dir.exists():
                shutil.rmtree(merged_tmp_dir, ignore_errors=True)
            raise
        print(
            f"Saved merged SFT+GRPO ({reward_mode}) model -> {merged_final_dir} "
            f"(delta adapter synced -> {synced or final_dir})"
        )


if __name__ == "__main__":
    main()
