"""CPU-only unit tests for callbacks, train_sft/train_grpo utils, and eval helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from med_vernier.callbacks import (
    AtomicDriveSyncCallback,
    JsonlLoggerCallback,
    resolve_resume_checkpoint,
    sync_final_adapter,
)
from med_vernier.eval import (
    DEFAULT_DATASETS,
    _build_gen_kwargs,
    append_jsonl,
    configure_processor_for_eval,
    evaluate_examples,
    load_completed_keys,
    parse_eval_args,
)
from med_vernier.schema import MedicalExample, PredictionRecord, read_jsonl
from med_vernier.train_grpo import (
    _parse_scale_rewards,
    resolve_report_to as grpo_resolve_report_to,
    validate_grpo_config,
)
from med_vernier.train_sft import resolve_report_to as sft_resolve_report_to


def test_resolve_resume_checkpoint_auto_and_explicit(tmp_path: Path) -> None:
    assert resolve_resume_checkpoint(None, tmp_path) is None
    assert resolve_resume_checkpoint("", tmp_path) is None
    assert resolve_resume_checkpoint("/explicit/ckpt", tmp_path) == "/explicit/ckpt"
    assert resolve_resume_checkpoint("auto", tmp_path / "missing") is None
    assert resolve_resume_checkpoint("auto", tmp_path) is None

    # Create unordered numeric steps + noise files/dirs
    (tmp_path / "checkpoint-5").mkdir()
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-25").mkdir()
    (tmp_path / "checkpoint-bad").mkdir()
    (tmp_path / "checkpoint-999").write_text("not a dir", encoding="utf-8")

    resolved = resolve_resume_checkpoint("auto", tmp_path)
    assert resolved == str(tmp_path / "checkpoint-100")


def test_jsonl_logger_callback_local_and_atomic_sync(tmp_path: Path) -> None:
    local_dir = tmp_path / "local"
    sync_dir = tmp_path / "drive"
    cb = JsonlLoggerCallback(local_dir=local_dir, sync_dir=sync_dir)

    state = SimpleNamespace(global_step=10, epoch=0.5)
    control = SimpleNamespace(should_save=False)
    ret = cb.on_log(
        args=None,
        state=state,
        control=control,
        logs={"loss": np.float32(1.25), "lr": 1e-4},
    )
    assert ret is control

    cb.on_log(
        args=None,
        state=SimpleNamespace(global_step=20, epoch=1.0),
        control=control,
        logs={"loss": 0.95},
    )

    local_rows = read_jsonl(local_dir / "train_metrics.jsonl")
    synced_rows = read_jsonl(sync_dir / "train_metrics.jsonl")
    assert len(local_rows) == 2
    assert local_rows == synced_rows
    assert local_rows[0]["step"] == 10
    assert local_rows[0]["loss"] == pytest.approx(1.25)
    assert local_rows[1]["step"] == 20
    # No leftover temporary files
    assert not list(sync_dir.glob("*.tmp*"))


def test_atomic_drive_sync_callback_copies_and_prunes(tmp_path: Path) -> None:
    local_dir = tmp_path / "local"
    sync_dir = tmp_path / "drive"
    cb = AtomicDriveSyncCallback(
        local_dir=local_dir, sync_dir=sync_dir, save_total_limit=2
    )

    for step in (25, 50, 75):
        ckpt = local_dir / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_model.safetensors").write_text(f"weights-{step}", encoding="utf-8")
        cb.on_save(
            args=SimpleNamespace(output_dir=str(local_dir)),
            state=SimpleNamespace(global_step=step),
            control=SimpleNamespace(),
        )

    remote_ckpts = sorted(p.name for p in (sync_dir / "checkpoints").iterdir() if p.is_dir())
    assert remote_ckpts == ["checkpoint-50", "checkpoint-75"]
    assert (
        sync_dir / "checkpoints" / "checkpoint-75" / "adapter_model.safetensors"
    ).read_text(encoding="utf-8") == "weights-75"

    # Also test final adapter sync
    final_dir = local_dir / "final_adapter"
    final_dir.mkdir()
    (final_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    synced_final = sync_final_adapter(final_dir, sync_dir)
    assert synced_final == sync_dir / "final_adapter"
    assert (sync_dir / "final_adapter" / "adapter_config.json").exists()


def test_validate_grpo_config_rejects_fast_inference_with_vision_lora() -> None:
    with pytest.raises(ValueError, match="fast_inference=True"):
        validate_grpo_config({"fast_inference": True, "finetune_vision_layers": True})

    # Allowed combinations
    validate_grpo_config({"fast_inference": True, "finetune_vision_layers": False})
    validate_grpo_config({"fast_inference": False, "finetune_vision_layers": True})
    validate_grpo_config({"fast_inference": False, "finetune_vision_layers": False})
    validate_grpo_config({})


def test_configure_processor_for_eval_sets_left_padding_and_max_pixels() -> None:
    tok = SimpleNamespace(
        padding_side="right",
        pad_token=None,
        pad_token_id=None,
        eos_token="<|endoftext|>",
        eos_token_id=151643,
    )
    img_proc = SimpleNamespace(max_pixels=12845056)
    processor = SimpleNamespace(tokenizer=tok, image_processor=img_proc, max_pixels=12845056)

    configure_processor_for_eval(processor, max_pixels=589824)
    assert tok.padding_side == "left"
    assert tok.pad_token == "<|endoftext|>"
    assert tok.pad_token_id == 151643
    assert img_proc.max_pixels == 589824
    assert processor.max_pixels == 589824

    # Existing pad_token is preserved
    tok2 = SimpleNamespace(
        padding_side="right",
        pad_token="<pad>",
        pad_token_id=0,
        eos_token="<eos>",
        eos_token_id=1,
    )
    configure_processor_for_eval(tok2)
    assert tok2.padding_side == "left"
    assert tok2.pad_token == "<pad>"
    assert tok2.pad_token_id == 0


def test_build_gen_kwargs_clears_sampling_params_on_greedy() -> None:
    greedy = _build_gen_kwargs(max_new_tokens=256, temperature=0.0)
    assert greedy == {
        "max_new_tokens": 256,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }
    sampled = _build_gen_kwargs(max_new_tokens=256, temperature=0.7)
    assert sampled["do_sample"] is True
    assert sampled["temperature"] == 0.7
    assert sampled["top_p"] == 0.9


def test_eval_incremental_resume_skips_completed_and_streams(tmp_path: Path) -> None:
    preds_path = tmp_path / "baseline_predictions.jsonl"
    existing = PredictionRecord(
        id="ex1",
        dataset="vqa_rad_test",
        gold_answer="yes",
        pred_answer="yes",
        confidence=0.9,
        raw_output="<think>ok</think><answer>yes</answer><confidence>0.9</confidence>",
        correct=True,
        parse_ok=True,
        format_ok=True,
        sample_idx=0,
    )
    append_jsonl(preds_path, [existing.to_dict()])
    loaded_recs, completed_keys = load_completed_keys(preds_path)
    assert len(loaded_recs) == 1
    assert ("vqa_rad_test", "ex1", 0) in completed_keys

    examples = [
        MedicalExample(
            id="ex1",
            dataset="vqa_rad_test",
            modality="text",
            question="Is this normal?",
            answer="yes",
            answer_type="yesno",
        ),
        MedicalExample(
            id="ex2",
            dataset="vqa_rad_test",
            modality="text",
            question="Is there a fracture?",
            answer="no",
            answer_type="yesno",
        ),
    ]

    called_ids: list[str] = []

    def _fake_generate_batch(model, processor, examples, **kwargs):
        called_ids.extend(ex.id for ex in examples)
        return [
            "<think>clear</think><answer>no</answer><confidence>0.8</confidence>"
            for _ in examples
        ]

    with patch("med_vernier.eval._generate_batch", side_effect=_fake_generate_batch):
        new_recs = evaluate_examples(
            model=None,
            processor=None,
            examples=examples,
            batch_size=4,
            num_samples=2,
            completed_keys=completed_keys,
            stream_path=preds_path,
        )

    # sample_idx=0: ex1 skipped, ex2 generated; sample_idx=1: both ex1 and ex2 generated
    assert called_ids == ["ex2", "ex1", "ex2"]
    assert len(new_recs) == 3

    all_rows = read_jsonl(preds_path)
    assert len(all_rows) == 4
    keys = {(r["dataset"], r["id"], r["sample_idx"]) for r in all_rows}
    assert keys == {
        ("vqa_rad_test", "ex1", 0),
        ("vqa_rad_test", "ex2", 0),
        ("vqa_rad_test", "ex1", 1),
        ("vqa_rad_test", "ex2", 1),
    }


def test_parse_eval_args_loads_yaml_config_and_allows_cli_overrides(tmp_path: Path) -> None:
    assert "medxpertqa_mm_test" in DEFAULT_DATASETS

    cfg_path = tmp_path / "eval_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "arm": "base_cfg",
                "model_id": "Qwen/Qwen3-VL-4B-Instruct",
                "backend": "vllm",
                "max_pixels": 400000,
                "eval_datasets": ["vqa_rad_test", "medxpertqa_mm_test"],
                "batch_size": 16,
                "include_confidence": False,
                "load_in_4bit": False,
                "output": "results/from_cfg.json",
            }
        ),
        encoding="utf-8",
    )

    args = parse_eval_args(["--config", str(cfg_path), "--batch-size", "4", "--resume", "--logprobs"])
    assert args.arm == "base_cfg"
    assert args.backend == "vllm"
    assert args.max_pixels == 400000
    assert args.datasets == ["vqa_rad_test", "medxpertqa_mm_test"]
    assert args.batch_size == 4  # CLI overrides YAML
    assert args.no_confidence is True
    assert args.no_4bit is True
    assert args.resume is True
    assert args.logprobs is True
    assert args.output == "results/from_cfg.json"


def test_resolve_report_to_and_scale_rewards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert sft_resolve_report_to(None, {}) == "none"
    assert grpo_resolve_report_to(None, {"report_to": "tensorboard"}) == "tensorboard"
    assert grpo_resolve_report_to("none", {"report_to": "wandb"}) == "none"

    monkeypatch.setenv("WANDB_API_KEY", "dummy-key")
    assert sft_resolve_report_to(None, {}) == "wandb"
    assert grpo_resolve_report_to(None, {}) == "wandb"

    assert _parse_scale_rewards(None) is None
    assert _parse_scale_rewards("false") is False
    assert _parse_scale_rewards("true") is True
    assert _parse_scale_rewards("group") == "group"
