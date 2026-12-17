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


def test_jsonl_logger_callback_preserves_synced_history_on_resume(tmp_path: Path) -> None:
    """Resuming on a fresh local VM must restore prior synced metrics before appending."""
    sync_dir = tmp_path / "drive"
    cb1 = JsonlLoggerCallback(local_dir=tmp_path / "vm1", sync_dir=sync_dir)
    control = SimpleNamespace(should_save=False)
    cb1.on_log(args=None, state=SimpleNamespace(global_step=5, epoch=0.1), control=control, logs={"loss": 1.0})
    cb1.on_log(args=None, state=SimpleNamespace(global_step=10, epoch=0.2), control=control, logs={"loss": 0.8})

    # Simulate fresh Colab VM with empty local_dir resuming against same sync_dir
    vm2_local = tmp_path / "vm2"
    cb2 = JsonlLoggerCallback(local_dir=vm2_local, sync_dir=sync_dir)
    cb2.on_log(args=None, state=SimpleNamespace(global_step=15, epoch=0.3), control=control, logs={"loss": 0.6})

    synced_rows = read_jsonl(sync_dir / "train_metrics.jsonl")
    assert [r["step"] for r in synced_rows] == [5, 10, 15]
    assert read_jsonl(vm2_local / "train_metrics.jsonl") == synced_rows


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
    # fast_inference defaults to True, so omitting it with finetune_vision_layers=True must fail
    with pytest.raises(ValueError, match="fast_inference=True"):
        validate_grpo_config({"finetune_vision_layers": True})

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
        raw_output="<reasoning>ok</reasoning><answer>yes</answer><confidence>0.9</confidence>",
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
            "<reasoning>clear</reasoning><answer>no</answer><confidence>0.8</confidence>"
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
    assert _parse_scale_rewards("false") == "none"
    assert _parse_scale_rewards(False) == "none"
    assert _parse_scale_rewards("none") == "none"
    assert _parse_scale_rewards("true") == "group"
    assert _parse_scale_rewards(True) == "group"
    assert _parse_scale_rewards("group") == "group"
    assert _parse_scale_rewards("batch") == "batch"
    with pytest.raises(ValueError, match="scale-rewards"):
        _parse_scale_rewards("invalid_mode")


def test_build_vllm_kwargs_multi_image_max_pixels_and_vision_guard(tmp_path: Path) -> None:
    from med_vernier.eval import _build_vllm_kwargs
    from med_vernier.schema import write_json

    kwargs = _build_vllm_kwargs(
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        adapter_path=None,
        max_seq_length=2048,
        max_pixels=589824,
    )
    assert kwargs["limit_mm_per_prompt"] == {"image": 8}
    assert kwargs["mm_processor_kwargs"] == {"max_pixels": 589824}
    assert "enable_lora" not in kwargs

    # Language-only LoRA adapter is allowed
    lang_adapter = tmp_path / "lang_adapter"
    lang_adapter.mkdir()
    write_json(
        lang_adapter / "adapter_config.json",
        {"r": 16, "target_modules": ["q_proj", "v_proj", "gate_proj"]},
    )
    kwargs_lora = _build_vllm_kwargs(
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        adapter_path=str(lang_adapter),
        max_pixels=589824,
    )
    assert kwargs_lora["enable_lora"] is True
    assert kwargs_lora["max_lora_rank"] == 16

    # Vision-layer LoRA adapter must be rejected for vLLM
    vis_adapter = tmp_path / "vis_adapter"
    vis_adapter.mkdir()
    write_json(
        vis_adapter / "adapter_config.json",
        {"r": 16, "target_modules": ["q_proj", "visual.blocks.0.attn.qkv"]},
    )
    with pytest.raises(ValueError, match="vision-encoder"):
        _build_vllm_kwargs(
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            adapter_path=str(vis_adapter),
        )


def test_vllm_logprobs_guard_raises_value_error() -> None:
    ex = MedicalExample(
        id="ex1",
        dataset="vqa_rad_test",
        modality="text",
        question="Is this normal?",
        answer="yes",
        answer_type="yesno",
    )
    with pytest.raises(ValueError, match="--logprobs is not supported with --backend vllm"):
        evaluate_examples(
            model=None,
            processor=None,
            examples=[ex],
            backend="vllm",
            capture_logprobs=True,
        )


def test_validate_init_adapter_for_grpo_rejects_vision_lora(tmp_path: Path) -> None:
    from med_vernier.schema import write_json
    from med_vernier.train_grpo import validate_init_adapter_for_grpo

    # Missing path must fail fast before loading base model + vLLM
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_init_adapter_for_grpo(missing, fast_inference=True)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_init_adapter_for_grpo(missing, fast_inference=False)
    validate_init_adapter_for_grpo(None, fast_inference=True)

    vis_dir = tmp_path / "sft_vis"
    vis_dir.mkdir()
    write_json(
        vis_dir / "adapter_config.json",
        {"r": 16, "target_modules": ["q_proj", "vision_tower.proj"]},
    )
    with pytest.raises(ValueError, match="vision-encoder"):
        validate_init_adapter_for_grpo(vis_dir, fast_inference=True)
    # Allowed when fast_inference=False
    validate_init_adapter_for_grpo(vis_dir, fast_inference=False)


def test_resolve_image_in_dir_and_omnimedvqa_loader(tmp_path: Path) -> None:
    from PIL import Image
    from med_vernier.data import _load_omnimedvqa_rows_from_dir, _resolve_image_in_dir
    from med_vernier.schema import write_json

    imgs_dir = tmp_path / "imgs" / "xmlab1"
    imgs_dir.mkdir(parents=True)
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(imgs_dir / "source.jpg")

    img, resolved = _resolve_image_in_dir("xmlab1/source.jpg", tmp_path)
    assert img is not None and img.size == (16, 16)
    assert resolved and resolved.endswith("source.jpg")

    qa_dir = tmp_path / "QA_information" / "Open-access"
    qa_dir.mkdir(parents=True)
    write_json(
        qa_dir / "sample.json",
        {"question_id": "q1", "question": "What modality?", "gt_answer": "CT", "option_A": "CT", "option_B": "MRI"},
    )
    rows = _load_omnimedvqa_rows_from_dir(tmp_path)
    assert len(rows) == 1 and rows[0]["question_id"] == "q1"


def test_table_paired_pvalues_filters_sample_idx_zero(tmp_path: Path) -> None:
    from med_vernier.schema import PredictionRecord, write_jsonl
    from med_vernier.table import _paired_pvalues

    base_p = tmp_path / "base_predictions.jsonl"
    arm_p = tmp_path / "arm_predictions.jsonl"
    # sample_idx=0: all identical (p = 1.0); sample_idx=1: discordant (must be ignored!)
    write_jsonl(
        base_p,
        [
            PredictionRecord(f"id_{i}", "vqa_rad_test", "yes", "yes", 0.8, "", True, True, sample_idx=0).to_dict()
            for i in range(10)
        ]
        + [
            PredictionRecord(f"id_{i}", "vqa_rad_test", "yes", "no", 0.8, "", False, True, sample_idx=1).to_dict()
            for i in range(10)
        ],
    )
    write_jsonl(
        arm_p,
        [
            PredictionRecord(f"id_{i}", "vqa_rad_test", "yes", "yes", 0.8, "", True, True, sample_idx=0).to_dict()
            for i in range(10)
        ]
        + [
            PredictionRecord(f"id_{i}", "vqa_rad_test", "yes", "yes", 0.8, "", True, True, sample_idx=1).to_dict()
            for i in range(10)
        ],
    )
    pvals = _paired_pvalues(base_p, arm_p)
    assert pvals["vqa_rad_test"] == 1.0


def _write_fake_safetensors(path: Path, keys: list[str]) -> None:
    import json
    import struct

    header = {
        k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys
    }
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00\x00")


def test_adapter_targets_vision_layers_safetensors_and_regex_fallback(tmp_path: Path) -> None:
    from med_vernier.eval import adapter_targets_vision_layers
    from med_vernier.schema import write_json

    # 1. Safetensors header with vision keys overrides short leaf-name target_modules
    vis_st = tmp_path / "vis_st"
    vis_st.mkdir()
    write_json(vis_st / "adapter_config.json", {"target_modules": ["qkv", "proj"]})
    _write_fake_safetensors(
        vis_st / "adapter_model.safetensors",
        [
            "base_model.model.visual.blocks.0.attn.qkv.lora_A.weight",
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        ],
    )
    assert adapter_targets_vision_layers(vis_st) is True

    # 2. Safetensors header with language-only keys returns False even if config mentions vision
    lang_st = tmp_path / "lang_st"
    lang_st.mkdir()
    write_json(lang_st / "adapter_config.json", {"target_modules": "all-linear"})
    _write_fake_safetensors(
        lang_st / "adapter_model.safetensors",
        ["base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"],
    )
    assert adapter_targets_vision_layers(lang_st) is False

    # 3. Fallback (no safetensors): negative lookahead/lookbehind must NOT false-positive
    neg_regex = tmp_path / "neg_regex"
    neg_regex.mkdir()
    write_json(
        neg_regex / "adapter_config.json",
        {"target_modules": r"^(?!.*(?:visual|vision_tower|merger)).*(?<!multi_modal_projector)q_proj$"},
    )
    assert adapter_targets_vision_layers(neg_regex) is False

    # 4. Fallback (no safetensors): "all-linear" is treated as vision-targeting
    all_lin = tmp_path / "all_lin"
    all_lin.mkdir()
    write_json(all_lin / "adapter_config.json", {"target_modules": "all-linear"})
    assert adapter_targets_vision_layers(all_lin) is True


def test_apply_max_pixels_updates_qwen3_vl_size_longest_edge() -> None:
    from med_vernier.eval import apply_max_pixels

    # Qwen3-VL Qwen2VLImageProcessorFast on transformers 5.x (no max_pixels attr)
    orig_size = {"shortest_edge": 65536, "longest_edge": 16777216}
    img_proc_fast = SimpleNamespace(size=orig_size)
    proc_fast = SimpleNamespace(image_processor=img_proc_fast)

    apply_max_pixels(proc_fast, 589824)
    assert img_proc_fast.size == {"shortest_edge": 65536, "longest_edge": 589824}
    assert orig_size["longest_edge"] == 16777216  # did not mutate original dict in place

    # Transformers 4.57 variant with both size dict and max_pixels attribute
    img_proc_457 = SimpleNamespace(
        size={"shortest_edge": 65536, "longest_edge": 16777216},
        max_pixels=None,
    )
    proc_457 = SimpleNamespace(image_processor=img_proc_457)
    apply_max_pixels(proc_457, 400000)
    assert img_proc_457.size == {"shortest_edge": 65536, "longest_edge": 400000}
    assert img_proc_457.max_pixels == 400000

    # Transformers 5.18+ variant where max_pixels is a read-only @property backed by size
    class _ReadOnlyMaxPixelsImgProc:
        def __init__(self) -> None:
            self.size = {"shortest_edge": 65536, "longest_edge": 16777216}

        @property
        def max_pixels(self) -> int:
            return self.size["longest_edge"]

    img_proc_ro = _ReadOnlyMaxPixelsImgProc()
    proc_ro = SimpleNamespace(image_processor=img_proc_ro)
    apply_max_pixels(proc_ro, 589824)
    assert img_proc_ro.size == {"shortest_edge": 65536, "longest_edge": 589824}
    assert img_proc_ro.max_pixels == 589824


def test_build_sft_config_maps_warmup_ratio_for_transformers_5x() -> None:
    from med_vernier.train_sft import _build_sft_config

    class _OldSFTConfig:
        def __init__(self, output_dir: str, warmup_ratio: float = 0.0) -> None:
            self.output_dir = output_dir
            self.warmup_ratio = warmup_ratio

    class _NewSFTConfig:
        def __init__(self, output_dir: str, warmup_steps: float = 0.0) -> None:
            self.output_dir = output_dir
            self.warmup_steps = warmup_steps

    old_cfg = _build_sft_config(_OldSFTConfig, {"output_dir": "/tmp/run", "warmup_ratio": 0.05})
    assert old_cfg.warmup_ratio == 0.05

    new_cfg = _build_sft_config(_NewSFTConfig, {"output_dir": "/tmp/run", "warmup_ratio": 0.05})
    assert new_cfg.warmup_steps == 0.05
    assert not hasattr(new_cfg, "warmup_ratio")


def test_dataset_default_chance_and_vllm_multi_sample_resume(tmp_path: Path) -> None:
    from med_vernier.eval import _dataset_default_chance

    mcq4 = [
        MedicalExample(
            id="q1",
            dataset="medqa_test",
            modality="text",
            question="Q?",
            answer="A",
            answer_type="mcq",
            choices={"A": "1", "B": "2", "C": "3", "D": "4"},
        )
    ]
    mcq10 = [
        MedicalExample(
            id="m1",
            dataset="medxpertqa_mm_test",
            modality="multimodal",
            question="Q?",
            answer="A",
            answer_type="mcq",
            choices={chr(ord("A") + i): str(i) for i in range(10)},
        )
    ]
    yesno = [
        MedicalExample(
            id="v1",
            dataset="vqa_rad_test",
            modality="multimodal",
            question="Normal?",
            answer="yes",
            answer_type="yesno",
        )
    ]
    assert _dataset_default_chance(mcq4) == pytest.approx(0.25)
    assert _dataset_default_chance(mcq10) == pytest.approx(0.10)
    assert _dataset_default_chance(yesno) == pytest.approx(0.50)

    preds_path = tmp_path / "vllm_multi_predictions.jsonl"
    done = {("medqa_test", "q1", 0)}
    calls: list[int] = []

    def _fake_vllm_multi(llm, processor, examples, num_samples=1, **kwargs):
        calls.append(num_samples)
        return [
            [
                f"<reasoning>sample {k}</reasoning><answer>A</answer><confidence>0.80</confidence>"
                for k in range(num_samples)
            ]
            for _ in examples
        ]

    with patch("med_vernier.eval._generate_batch_vllm_multi", side_effect=_fake_vllm_multi):
        recs = evaluate_examples(
            model=None,
            processor=None,
            examples=mcq4,
            batch_size=8,
            num_samples=4,
            backend="vllm",
            completed_keys=done,
            stream_path=preds_path,
        )

    assert calls == [4]
    assert [r.sample_idx for r in recs] == [1, 2, 3]
    assert all(r.format_ok and r.parse_ok for r in recs)


def test_build_grpo_config_guards_max_prompt_length_for_trl_028() -> None:
    from med_vernier.train_grpo import _build_grpo_config

    class _OldGRPOConfig:
        def __init__(self, output_dir: str, max_prompt_length: int = 512) -> None:
            self.output_dir = output_dir
            self.max_prompt_length = max_prompt_length

    class _NewGRPOConfig:
        def __init__(self, output_dir: str) -> None:
            self.output_dir = output_dir

    old_cfg = _build_grpo_config(
        _OldGRPOConfig, {"output_dir": "/tmp/run", "max_prompt_length": 1024}
    )
    assert old_cfg.max_prompt_length == 1024

    new_cfg = _build_grpo_config(
        _NewGRPOConfig, {"output_dir": "/tmp/run", "max_prompt_length": 1024}
    )
    assert new_cfg.output_dir == "/tmp/run"
    assert not hasattr(new_cfg, "max_prompt_length")


def test_validate_adapter_base_model_catches_merged_init_mismatch(tmp_path: Path) -> None:
    from med_vernier.eval import _build_vllm_kwargs, validate_adapter_base_model
    from med_vernier.schema import write_json

    adapter_dir = tmp_path / "grpo_adapter"
    adapter_dir.mkdir()
    merged_base = tmp_path / "run1" / "_merged_init_model"
    write_json(
        adapter_dir / "adapter_config.json",
        {
            "r": 16,
            "target_modules": ["q_proj", "v_proj"],
            "base_model_name_or_path": str(merged_base),
        },
    )

    with pytest.raises(ValueError, match="final_merged_model"):
        validate_adapter_base_model("Qwen/Qwen3-VL-4B-Instruct", adapter_dir)

    with pytest.raises(ValueError, match="final_merged_model"):
        _build_vllm_kwargs("Qwen/Qwen3-VL-4B-Instruct", adapter_path=str(adapter_dir))

    # Matching _merged_init_model path is allowed
    validate_adapter_base_model(str(merged_base), adapter_dir)

    # Normal HF base model (including Unsloth 4-bit alias) is allowed
    normal_adapter = tmp_path / "sft_adapter"
    normal_adapter.mkdir()
    write_json(
        normal_adapter / "adapter_config.json",
        {"base_model_name_or_path": "unsloth/qwen3-vl-4b-instruct-unsloth-bnb-4bit"},
    )
    validate_adapter_base_model("Qwen/Qwen3-VL-4B-Instruct", normal_adapter)


def test_merge_init_adapter_atomically_marker_and_remerge(tmp_path: Path) -> None:
    from med_vernier.train_grpo import _merge_init_adapter_atomically

    merged_dir = tmp_path / "_merged_init_model"
    init_a = tmp_path / "sft_a"
    init_b = tmp_path / "sft_b"
    init_a.mkdir()
    init_b.mkdir()

    calls: list[str] = []

    def _fake_save(tag: str):
        def _fn(target: Path) -> None:
            calls.append(tag)
            (target / "weights.bin").write_text(tag, encoding="utf-8")

        return _fn

    # First merge creates merged_dir with marker
    _merge_init_adapter_atomically(merged_dir, init_a, _fake_save("a1"))
    assert calls == ["a1"]
    assert (merged_dir / "weights.bin").read_text(encoding="utf-8") == "a1"
    assert not (tmp_path / "_merged_init_model.tmp").exists()

    # Re-running with same init_adapter skips merge
    _merge_init_adapter_atomically(merged_dir, init_a, _fake_save("a2"))
    assert calls == ["a1"]

    # Changing init_adapter triggers clean re-merge
    _merge_init_adapter_atomically(merged_dir, init_b, _fake_save("b1"))
    assert calls == ["a1", "b1"]
    assert (merged_dir / "weights.bin").read_text(encoding="utf-8") == "b1"

    # Missing marker (simulating interrupted merge) triggers re-merge
    (merged_dir / ".init_adapter_source.json").unlink()
    _merge_init_adapter_atomically(merged_dir, init_b, _fake_save("b2"))
    assert calls == ["a1", "b1", "b2"]
    assert (merged_dir / "weights.bin").read_text(encoding="utf-8") == "b2"


def test_eval_max_model_len_default_and_override() -> None:
    from med_vernier.eval import _build_vllm_kwargs

    default_args = parse_eval_args([])
    assert default_args.max_model_len == 4096
    kwargs = _build_vllm_kwargs(model_id="Qwen/Qwen3-VL-4B-Instruct")
    assert kwargs["max_model_len"] == 4096

    override_args = parse_eval_args(["--max-model-len", "8192"])
    assert override_args.max_model_len == 8192


def test_resolve_cache_dir_uses_env_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from med_vernier.data import resolve_cache_dir

    monkeypatch.delenv("MED_VERNIER_CACHE_DIR", raising=False)
    assert resolve_cache_dir() == Path("data/cache")

    monkeypatch.setenv("MED_VERNIER_CACHE_DIR", "/content/drive/MyDrive/med-vernier/data/extracted_cache")
    assert resolve_cache_dir() == Path("/content/drive/MyDrive/med-vernier/data/extracted_cache")
    assert resolve_cache_dir("/tmp/custom_cache") == Path("/tmp/custom_cache")


def test_load_excluded_ids_and_vllm_turing_and_eval_flags(tmp_path: Path) -> None:
    from med_vernier.contamination import load_excluded_ids
    from med_vernier.eval import _build_vllm_kwargs
    from med_vernier.schema import write_json

    report_path = tmp_path / "contamination_report.json"
    write_json(
        report_path,
        {
            "flagged_image_ids": ["img_1", "img_2"],
            "flagged_exact_ids": ["txt_1"],
            "flagged_ngram_ids": ["ng_1", "img_2"],
        },
    )
    assert load_excluded_ids(report_path) == {"img_1", "img_2", "txt_1", "ng_1"}

    list_path = tmp_path / "ids.json"
    write_json(list_path, ["a", "b"])
    assert load_excluded_ids(list_path) == {"a", "b"}

    bad_path = tmp_path / "bad.json"
    write_json(bad_path, {"unexpected": 123})
    with pytest.raises(ValueError, match="Unsupported excluded-IDs"):
        load_excluded_ids(bad_path)

    args = parse_eval_args(
        [
            "--exclude-ids-from",
            str(report_path),
            "--data-seed",
            "42",
            "--seed",
            "137",
            "--gpu-memory-utilization",
            "0.85",
            "--top-p",
            "0.95",
        ]
    )
    assert args.exclude_ids_from == str(report_path)
    assert args.data_seed == 42
    assert args.seed == 137
    assert args.gpu_memory_utilization == pytest.approx(0.85)
    assert args.top_p == pytest.approx(0.95)

    t4_kwargs = _build_vllm_kwargs(
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        gpu_memory_utilization=0.85,
        compute_capability=(7, 5),
    )
    assert t4_kwargs["dtype"] == "half"
    assert t4_kwargs["enforce_eager"] is True
    assert t4_kwargs["gpu_memory_utilization"] == pytest.approx(0.85)

    l4_kwargs = _build_vllm_kwargs(
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        compute_capability=(8, 9),
    )
    assert "dtype" not in l4_kwargs
    assert "enforce_eager" not in l4_kwargs


def test_eval_main_excludes_contaminated_ids_and_uses_data_seed(tmp_path: Path) -> None:
    from med_vernier import eval as eval_mod
    from med_vernier.schema import write_json

    report_path = tmp_path / "contamination_report.json"
    write_json(report_path, {"flagged_image_ids": ["drop_me"], "flagged_exact_ids": [], "flagged_ngram_ids": []})
    out_json = tmp_path / "mine.json"

    examples = [
        MedicalExample(id="keep_me", dataset="vqa_rad_train", modality="text", question="Q1?", answer="yes", answer_type="yesno"),
        MedicalExample(id="drop_me", dataset="vqa_rad_train", modality="text", question="Q2?", answer="no", answer_type="yesno"),
    ]
    seen_data_seeds: list[int] = []
    seen_eval_ids: list[str] = []

    def _fake_load_benchmark(name: str, limit=None, seed: int = 42, **kwargs):
        seen_data_seeds.append(seed)
        return list(examples)

    def _fake_eval_examples(model, processor, examples, **kwargs):
        seen_eval_ids.extend(ex.id for ex in examples)
        return [
            PredictionRecord(ex.id, ex.dataset, ex.answer, "yes", 0.8, "<reasoning>ok</reasoning><answer>yes</answer><confidence>0.80</confidence>", True, True, True)
            for ex in examples
        ]

    with (
        patch.object(eval_mod, "_load_vllm_engine", return_value=(None, None, None)),
        patch.object(eval_mod, "load_benchmark", side_effect=_fake_load_benchmark),
        patch.object(eval_mod, "evaluate_examples", side_effect=_fake_eval_examples),
    ):
        eval_mod.main(
            [
                "--backend",
                "vllm",
                "--datasets",
                "vqa_rad_train",
                "--seed",
                "137",
                "--data-seed",
                "42",
                "--exclude-ids-from",
                str(report_path),
                "--output",
                str(out_json),
            ]
        )

    assert seen_data_seeds == [42]
    assert seen_eval_ids == ["keep_me"]


def test_resolve_grpo_batch_settings_aligns_g8_and_rejects_invalid() -> None:
    from med_vernier.train_grpo import _resolve_grpo_batch_settings

    yaml_cfg = {
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "num_generations": 4,
        "generation_batch_size": 4,
    }
    # Default L4 G=4 stays (1, 4, 4, 4)
    assert _resolve_grpo_batch_settings(yaml_cfg) == (1, 4, 4, 4)

    # Raising --num-generations 8 auto-aligns generation_batch_size=8 and grad_accum=8
    assert _resolve_grpo_batch_settings(yaml_cfg, cli_num_generations=8) == (1, 8, 8, 8)

    # Explicit A100 G=8 with bs=1, grad_accum=8 passes
    assert _resolve_grpo_batch_settings(
        yaml_cfg,
        cli_num_generations=8,
        cli_generation_batch_size=8,
        cli_grad_accum=8,
    ) == (1, 8, 8, 8)

    # Explicit bs=2, grad_accum=4, G=8 -> 2*4=8 passes
    assert _resolve_grpo_batch_settings(
        yaml_cfg,
        cli_num_generations=8,
        cli_generation_batch_size=8,
        cli_per_device_bs=2,
        cli_grad_accum=4,
    ) == (2, 4, 8, 8)

    # Explicitly misaligned grad_accum=4 with bs=1 and G=8 is rejected
    with pytest.raises(ValueError, match="multiple of num_generations"):
        _resolve_grpo_batch_settings(
            yaml_cfg, cli_num_generations=8, cli_grad_accum=4
        )

    # Non-divisible generation_batch_size is rejected
    with pytest.raises(ValueError, match="divisible by num_generations"):
        _resolve_grpo_batch_settings(
            yaml_cfg, cli_num_generations=8, cli_generation_batch_size=12
        )


def test_resolve_init_adapter_lora_dims_and_warm_start(tmp_path: Path) -> None:
    import sys
    from types import ModuleType
    from med_vernier.schema import write_json
    from med_vernier.train_grpo import (
        _load_init_adapter_weights,
        _resolve_init_adapter_lora_dims,
    )

    assert _resolve_init_adapter_lora_dims(None, 16, 16) == (16, 16)
    ad = tmp_path / "rft_adapter"
    ad.mkdir()
    write_json(ad / "adapter_config.json", {"r": 32, "lora_alpha": 64})
    assert _resolve_init_adapter_lora_dims(ad, 16, 16) == (32, 64)

    class _FakeParam:
        def __init__(self, val: float) -> None:
            self.val = val
        def detach(self): return self
        def float(self): return self
        def pow(self, _p: int): return _FakeParam(self.val ** 2)
        def sum(self): return self
        def item(self) -> float: return self.val

    class _FakeModel:
        def __init__(self, b_val: float = 0.0) -> None:
            self._params = {"layer.0.lora_A.default.weight": _FakeParam(1.0), "layer.0.lora_B.default.weight": _FakeParam(b_val)}
        def named_parameters(self):
            return list(self._params.items())

    fake_peft = ModuleType("peft")
    fake_peft.load_peft_weights = lambda _p: {"layer.0.lora_A.weight": 1.0, "layer.0.lora_B.weight": 0.5}

    def _fake_set(model, weights, adapter_name="default"):
        assert adapter_name == "default"
        model._params["layer.0.lora_B.default.weight"].val = weights["layer.0.lora_B.weight"]
        return SimpleNamespace(unexpected_keys=[])

    fake_peft.set_peft_model_state_dict = _fake_set
    with patch.dict(sys.modules, {"peft": fake_peft}):
        m = _FakeModel(0.0)
        assert _load_init_adapter_weights(m, ad) == 2

    # Unexpected keys must raise
    fake_peft.set_peft_model_state_dict = lambda *_a, **_kw: SimpleNamespace(unexpected_keys=["bad.key"], missing_keys=[])
    with patch.dict(sys.modules, {"peft": fake_peft}):
        with pytest.raises(RuntimeError, match="Unexpected LoRA keys"):
            _load_init_adapter_weights(_FakeModel(0.5), ad)

    # Missing base-model keys are normal in PEFT and must NOT raise
    fake_peft.set_peft_model_state_dict = lambda *_a, **_kw: SimpleNamespace(
        unexpected_keys=[], missing_keys=["base_model.model.layers.0.self_attn.q_proj.weight"]
    )
    with patch.dict(sys.modules, {"peft": fake_peft}):
        assert _load_init_adapter_weights(_FakeModel(0.5), ad) == 2

    # Missing LoRA keys must raise
    fake_peft.set_peft_model_state_dict = lambda *_a, **_kw: SimpleNamespace(
        unexpected_keys=[], missing_keys=["base_model.model.layers.0.mlp.gate_proj.lora_A.default.weight"]
    )
    with patch.dict(sys.modules, {"peft": fake_peft}):
        with pytest.raises(RuntimeError, match="Missing LoRA keys"):
            _load_init_adapter_weights(_FakeModel(0.5), ad)

    # Zero lora_B norm after load must raise
    fake_peft.set_peft_model_state_dict = lambda *_a, **_kw: SimpleNamespace(unexpected_keys=[], missing_keys=[])
    with patch.dict(sys.modules, {"peft": fake_peft}):
        with pytest.raises(RuntimeError, match="lora_B norm is 0.0"):
            _load_init_adapter_weights(_FakeModel(0.0), ad)


def test_train_grpo_records_resolved_init_adapter_lora_dims_in_config(tmp_path: Path) -> None:
    from med_vernier import train_grpo as grpo_mod
    from med_vernier.schema import write_json

    init_dir = tmp_path / "rft_r32"
    init_dir.mkdir()
    write_json(
        init_dir / "adapter_config.json",
        {"r": 32, "lora_alpha": 64, "target_modules": ["q_proj", "v_proj"]},
    )

    cfg_path = tmp_path / "grpo.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_id": "Qwen/Qwen3-VL-4B-Instruct",
                "output_dir": str(tmp_path / "out"),
                "lora_r": 16,
                "lora_alpha": 16,
                "fast_inference": True,
                "finetune_vision_layers": False,
                "train_datasets": [{"name": "vqa_rad_train", "closed_only": True}],
            }
        ),
        encoding="utf-8",
    )

    # Stop right after _save_resolved_config by returning an empty dataset (raises ValueError before GPU import)
    with patch.object(grpo_mod, "load_benchmark", return_value=[]):
        with pytest.raises(ValueError, match="GRPO training dataset is empty"):
            grpo_mod.main(
                [
                    "--config",
                    str(cfg_path),
                    "--init-adapter",
                    str(init_dir),
                    "--output-dir",
                    str(tmp_path / "out"),
                    "--sync-dir",
                    str(tmp_path / "sync"),
                ]
            )

    saved_local = yaml.safe_load((tmp_path / "out" / "config_resolved.yaml").read_text(encoding="utf-8"))
    saved_sync = yaml.safe_load((tmp_path / "sync" / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert saved_local == saved_sync
    assert saved_local["lora_r"] == 32
    assert saved_local["lora_alpha"] == 64
    assert saved_local["init_adapter"] == str(init_dir)
