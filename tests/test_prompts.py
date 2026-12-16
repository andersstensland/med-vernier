"""Tests for prompt building, XML parsing, schema sync, and SFT/GRPO data helpers."""

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from med_vernier.data import (
    DATASET_REGISTRY,
    _parse_options,
    _resolve_medxpert_images,
    _select_indices_before_decode,
    build_grpo_record,
    build_rft_sft_records,
    build_sft_record,
    split_train_val_grouped,
)
from med_vernier.prompts import build_messages, build_prompt_text, parse_response
from med_vernier.schema import MedicalExample, PredictionRecord


def _gradient_img(offset: int = 0) -> Image.Image:
    img = Image.new("RGB", (32, 32))
    px = img.load()
    for y in range(32):
        for x in range(32):
            px[x, y] = ((x * 8 + offset) % 256, (y * 8 + offset) % 256, (x + y + offset) % 256)
    return img


def test_parse_strict_yesno_with_confidence() -> None:
    text = "<reasoning>Left lower lobe consolidation visible.</reasoning>\n<answer>Yes</answer>\n<confidence>0.82</confidence>"
    parsed = parse_response(text, answer_type="yesno", require_confidence=True)
    assert parsed.parse_ok is True
    assert parsed.format_ok is True
    assert parsed.confidence_ok is True
    assert parsed.answer == "yes"
    assert parsed.confidence == 0.82
    assert "consolidation" in (parsed.think or "")


def test_parse_enforces_reasoning_tag_and_strict_order() -> None:
    # Legacy <think> tag is rejected for format_ok (Qwen3-VL-Instruct suppresses token 151667)
    legacy = "<think>Left lower lobe consolidation.</think>\n<answer>yes</answer>\n<confidence>0.80</confidence>"
    p_legacy = parse_response(legacy, answer_type="yesno", require_confidence=True)
    assert p_legacy.parse_ok is True
    assert p_legacy.confidence_ok is True
    assert p_legacy.think is None
    assert p_legacy.format_ok is False

    # Post-hoc rationalization (answer before reasoning) fails format_ok
    out_of_order = "<answer>yes</answer>\n<reasoning>Post-hoc rationale.</reasoning>\n<confidence>0.80</confidence>"
    p_order = parse_response(out_of_order, answer_type="yesno", require_confidence=True)
    assert p_order.parse_ok is True
    assert p_order.format_ok is False


def test_parse_mcq_variants_and_percentage_confidence() -> None:
    text = "<reasoning>Classic presentation.</reasoning><answer>Option B.</answer><confidence>75%</confidence>"
    parsed = parse_response(
        text, answer_type="mcq", valid_choices=["A", "B", "C", "D"]
    )
    assert parsed.parse_ok is True
    assert parsed.answer == "B"
    assert parsed.confidence == 0.75
    assert parsed.format_ok is True


def test_parse_rejects_out_of_range_confidence_and_invalid_choice() -> None:
    bad_choice = "<reasoning>Guessing.</reasoning><answer>Z</answer><confidence>0.5</confidence>"
    p1 = parse_response(
        bad_choice, answer_type="mcq", valid_choices=["A", "B", "C", "D"]
    )
    assert p1.parse_ok is False
    assert p1.answer is None

    bad_conf = "<reasoning>Reason.</reasoning><answer>no</answer><confidence>150%</confidence>"
    p2 = parse_response(bad_conf, answer_type="yesno", require_confidence=True)
    assert p2.parse_ok is True
    assert p2.confidence is None
    assert p2.format_ok is False


def test_parse_missing_tags_never_silently_passes() -> None:
    p = parse_response("The answer is probably yes.", answer_type="yesno")
    assert p.parse_ok is False
    assert p.format_ok is False
    assert p.answer is None


def test_schema_medical_example_image_sync_and_prediction_record_fields() -> None:
    img1 = Image.new("RGB", (16, 16), color=(10, 20, 30))
    img2 = Image.new("RGB", (16, 16), color=(40, 50, 60))

    # Single image -> populates images[0]
    ex_single = MedicalExample(
        id="s1",
        dataset="vqa_rad_test",
        modality="multimodal",
        question="Normal?",
        answer="yes",
        answer_type="yesno",
        image=img1,
    )
    assert ex_single.images == [img1]

    # Multi-image -> populates image = images[0]
    ex_multi = MedicalExample(
        id="m1",
        dataset="medxpertqa_mm_test",
        modality="multimodal",
        question="Compare scans.",
        answer="A",
        answer_type="mcq",
        images=[img1, img2],
    )
    assert ex_multi.image is img1
    assert ex_multi.images == [img1, img2]

    # PredictionRecord answer_logprobs + sample_idx roundtrip
    rec = PredictionRecord(
        id="p1",
        dataset="medqa_test",
        gold_answer="A",
        pred_answer="A",
        confidence=0.9,
        raw_output="<reasoning>ok</reasoning><answer>A</answer><confidence>0.90</confidence>",
        correct=True,
        parse_ok=True,
        format_ok=True,
        answer_logprobs={"A": -0.1, "B": -2.5},
        sample_idx=3,
    )
    restored = PredictionRecord.from_dict(rec.to_dict())
    assert restored.answer_logprobs == {"A": -0.1, "B": -2.5}
    assert restored.sample_idx == 3

    # Backwards-compatible from_dict without new fields
    legacy = rec.to_dict()
    legacy.pop("answer_logprobs")
    legacy.pop("sample_idx")
    restored_legacy = PredictionRecord.from_dict(legacy)
    assert restored_legacy.answer_logprobs is None
    assert restored_legacy.sample_idx == 0


def test_build_messages_uniform_list_dict_multimodal_and_text() -> None:
    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    mm_ex = MedicalExample(
        id="vqa_1",
        dataset="vqa_rad_test",
        modality="multimodal",
        question="Is there a pleural effusion?",
        answer="yes",
        answer_type="yesno",
        image=img,
    )
    msgs = build_messages(mm_ex, include_confidence=True, embed_pil=True)
    assert len(msgs) == 2
    assert isinstance(msgs[0]["content"], list)
    assert msgs[0]["content"][0]["type"] == "text"
    assert isinstance(msgs[1]["content"], list)
    assert msgs[1]["content"][0] == {"type": "image", "image": img}
    assert msgs[1]["content"][1]["type"] == "text"

    # embed_pil=False emits PyArrow/GRPO-safe image placeholders
    msgs_no_pil = build_messages(mm_ex, include_confidence=True, embed_pil=False)
    assert msgs_no_pil[0]["content"][0]["type"] == "text"
    assert msgs_no_pil[1]["content"][0] == {"type": "image"}
    assert "image" not in msgs_no_pil[1]["content"][0]
    assert msgs_no_pil[1]["content"][1]["type"] == "text"

    # Text-only also uses uniform list[dict] content blocks
    txt_ex = MedicalExample(
        id="medqa_1",
        dataset="medqa_test",
        modality="text",
        question="A 54-year-old man presents with chest pain.",
        answer="A",
        answer_type="mcq",
        choices={"A": "Aspirin", "B": "Amoxicillin", "C": "Insulin", "D": "Folate"},
    )
    txt_msgs = build_messages(txt_ex, include_confidence=False)
    assert isinstance(txt_msgs[0]["content"], list)
    assert txt_msgs[0]["content"][0]["type"] == "text"
    assert isinstance(txt_msgs[1]["content"], list)
    assert len(txt_msgs[1]["content"]) == 1
    assert txt_msgs[1]["content"][0]["type"] == "text"
    assert "A. Aspirin" in build_prompt_text(txt_ex, include_confidence=False)


def test_build_messages_multi_image_support() -> None:
    img1 = Image.new("RGB", (32, 32), color=(10, 10, 10))
    img2 = Image.new("RGB", (32, 32), color=(200, 200, 200))
    ex = MedicalExample(
        id="mx_multi",
        dataset="medxpertqa_mm_test",
        modality="multimodal",
        question="Compare the pre- and post-contrast MRI slices.",
        answer="B",
        answer_type="mcq",
        choices={"A": "Glioma", "B": "Meningioma"},
        images=[img1, img2],
    )
    msgs_pil = build_messages(ex, include_confidence=True, embed_pil=True)
    assert len(msgs_pil[1]["content"]) == 3
    assert msgs_pil[1]["content"][0] == {"type": "image", "image": img1}
    assert msgs_pil[1]["content"][1] == {"type": "image", "image": img2}
    assert msgs_pil[1]["content"][2]["type"] == "text"

    msgs_no_pil = build_messages(ex, include_confidence=True, embed_pil=False)
    assert msgs_no_pil[1]["content"][:2] == [{"type": "image"}, {"type": "image"}]


def test_build_prompt_text_no_duplicate_options_for_medxpertqa() -> None:
    ex = MedicalExample(
        id="mx_1",
        dataset="medxpertqa_mm_test",
        modality="multimodal",
        question=(
            "Which lesion is shown?\n"
            "Answer Choices: (A) Cyst (B) Abscess (C) Hemangioma (D) Lipoma"
        ),
        answer="C",
        answer_type="mcq",
        choices={"A": "Cyst", "B": "Abscess", "C": "Hemangioma", "D": "Lipoma"},
    )
    prompt = build_prompt_text(ex, include_confidence=True)
    assert "Answer Choices:" in prompt
    assert "Options:\n" not in prompt


def test_build_sft_record_and_rft_sft_records() -> None:
    img = Image.new("RGB", (16, 16), color=(100, 100, 100))
    ex1 = MedicalExample(
        id="ex_1",
        dataset="vqa_rad_train",
        modality="multimodal",
        question="Is there cardiomegaly?",
        answer="yes",
        answer_type="yesno",
        image=img,
    )
    ex2 = MedicalExample(
        id="ex_2",
        dataset="vqa_rad_train",
        modality="multimodal",
        question="Is there a fracture?",
        answer="no",
        answer_type="yesno",
        image=img,
    )

    sft_rec = build_sft_record(ex1, include_confidence=True, think="Cardiothoracic ratio > 0.5.", confidence=0.75)
    assert len(sft_rec["messages"]) == 3
    assistant_msg = sft_rec["messages"][2]
    assert assistant_msg["role"] == "assistant"
    assert isinstance(assistant_msg["content"], list)
    assert assistant_msg["content"][0]["type"] == "text"
    assert "<reasoning>Cardiothoracic ratio > 0.5.</reasoning>" in assistant_msg["content"][0]["text"]
    assert "<confidence>0.75</confidence>" in assistant_msg["content"][0]["text"]

    # RFT: ex_1 has 3/4 correct -> confidence 0.75; prefers format_ok rollout; ex_2 has 0/4 -> excluded
    rollouts = [
        {"id": "ex_1", "dataset": "vqa_rad_train", "correct": False, "raw_output": "<reasoning>Wrong.</reasoning><answer>no</answer>"},
        {"id": "ex_1", "dataset": "vqa_rad_train", "correct": True, "raw_output": "<reasoning>Missing conf trace.</reasoning><answer>yes</answer>"},
        {"id": "ex_1", "dataset": "vqa_rad_train", "correct": True, "raw_output": "<reasoning>Enlarged cardiac silhouette.</reasoning><answer>yes</answer><confidence>0.90</confidence>"},
        {"id": "ex_1", "dataset": "vqa_rad_train", "correct": True, "raw_output": "<reasoning>Big heart.</reasoning><answer>yes</answer>"},
        {"id": "ex_2", "dataset": "vqa_rad_train", "correct": False, "raw_output": "<reasoning>Maybe fracture.</reasoning><answer>yes</answer>"},
        {"id": "ex_2", "dataset": "vqa_rad_train", "correct": False, "raw_output": "<reasoning>Maybe fracture.</reasoning><answer>yes</answer>"},
    ]
    rft_records = build_rft_sft_records([ex1, ex2], rollouts, min_correct=1, include_confidence=True)
    assert len(rft_records) == 1
    assert rft_records[0]["id"] == "ex_1"
    assert rft_records[0]["pass_rate"] == pytest.approx(0.75)
    assert rft_records[0]["n_correct"] == 3
    assert rft_records[0]["n_rollouts"] == 4
    asst_text = rft_records[0]["messages"][2]["content"][0]["text"]
    assert "<reasoning>Enlarged cardiac silhouette.</reasoning>" in asst_text
    assert "<confidence>0.75</confidence>" in asst_text

    # Jeffreys Beta(0.5, 0.5) smoothing: 8/8 -> (8.5/9) = 0.94, 4/8 -> 0.50, 1/8 -> (1.5/9) = 0.17
    ex_all = MedicalExample(id="ex_8of8", dataset="vqa_rad_train", modality="multimodal", question="Q?", answer="yes", answer_type="yesno", image=img)
    ex_one = MedicalExample(id="ex_1of8", dataset="vqa_rad_train", modality="multimodal", question="Q?", answer="yes", answer_type="yesno", image=img)
    k8_rollouts = [
        *[
            {"id": "ex_8of8", "dataset": "vqa_rad_train", "correct": True, "raw_output": "<reasoning>Clear.</reasoning><answer>yes</answer><confidence>0.95</confidence>"}
            for _ in range(8)
        ],
        {"id": "ex_1of8", "dataset": "vqa_rad_train", "correct": True, "raw_output": "<reasoning>Subtle.</reasoning><answer>yes</answer><confidence>0.55</confidence>"},
        *[
            {"id": "ex_1of8", "dataset": "vqa_rad_train", "correct": False, "raw_output": "<reasoning>Wrong.</reasoning><answer>no</answer><confidence>0.80</confidence>"}
            for _ in range(7)
        ],
    ]
    smoothed = build_rft_sft_records(
        [ex_all, ex_one], k8_rollouts, min_correct=1, include_confidence=True, conf_smoothing=0.5
    )
    assert len(smoothed) == 2
    assert smoothed[0]["pass_rate"] == pytest.approx(1.0)
    assert smoothed[0]["target_confidence"] == pytest.approx(8.5 / 9.0)
    assert "<confidence>0.94</confidence>" in smoothed[0]["messages"][2]["content"][0]["text"]
    assert smoothed[1]["pass_rate"] == pytest.approx(0.125)
    assert smoothed[1]["target_confidence"] == pytest.approx(1.5 / 9.0)
    assert "<confidence>0.17</confidence>" in smoothed[1]["messages"][2]["content"][0]["text"]
    with pytest.raises(ValueError, match="conf_smoothing"):
        build_rft_sft_records([ex_all], k8_rollouts, conf_smoothing=-0.1)


def test_cap_image_pixels_downscales_oversized_images_preserving_aspect() -> None:
    from med_vernier.data import cap_image_pixels

    small = Image.new("RGB", (512, 512), color=(10, 20, 30))
    assert cap_image_pixels(small, 589824) is small

    huge = Image.new("RGB", (2400, 1600), color=(40, 50, 60))
    capped = cap_image_pixels(huge, 589824)
    w, h = capped.size
    assert w * h <= 589824
    assert w * h > 550000
    assert abs((w / h) - (2400 / 1600)) < 0.02
    assert cap_image_pixels(huge, None) is huge


def test_split_train_val_grouped_prevents_image_leakage() -> None:
    # 5 distinct images, 3 questions each = 15 examples
    examples: list[MedicalExample] = []
    for g in range(5):
        img = _gradient_img(offset=g * 47)
        for q_idx in range(3):
            examples.append(
                MedicalExample(
                    id=f"g{g}_q{q_idx}",
                    dataset="vqa_rad_train",
                    modality="multimodal",
                    question=f"Question {q_idx} on image {g}?",
                    answer="yes",
                    answer_type="yesno",
                    image=img,
                    image_path=f"img_{g}.png",
                )
            )
    train_ex, val_ex = split_train_val_grouped(examples, val_fraction=0.2, seed=42)
    assert len(train_ex) + len(val_ex) == len(examples)
    assert len(val_ex) >= 3
    train_paths = {e.image_path for e in train_ex}
    val_paths = {e.image_path for e in val_ex}
    assert train_paths.isdisjoint(val_paths)


def test_registry_new_datasets_and_helpers(tmp_path: Path) -> None:
    for ds_name in (
        "slake_train",
        "slake_test",
        "omnimedvqa_train",
        "omnimedvqa_id_test",
        "omnimedvqa_ood_test",
        "pmc_vqa_train",
    ):
        assert ds_name in DATASET_REGISTRY

    # _parse_options supports both dict and list
    assert _parse_options({"a": "One", "b": "Two"}) == {"A": "One", "B": "Two"}
    assert _parse_options(["Alpha", "Beta", "Gamma"]) == {"A": "Alpha", "B": "Beta", "C": "Gamma"}

    # _resolve_medxpert_images loads ALL images in row["images"]
    p1 = tmp_path / "img1.png"
    p2 = tmp_path / "img2.png"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(p1)
    Image.new("RGB", (8, 8), color=(4, 5, 6)).save(p2)
    imgs, first_path = _resolve_medxpert_images({"images": ["img1.png", "img2.png"]}, tmp_path)
    assert len(imgs) == 2
    assert first_path == str(p1)

    # _select_indices_before_decode subsamples without decoding images
    class _LazyDataset:
        column_names = ["answer", "image"]

        def __init__(self, answers: list[str]) -> None:
            self._answers = answers
            self.decoded: list[int] = []

        def __len__(self) -> int:
            return len(self._answers)

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, str):
                if key == "answer":
                    return self._answers
                raise AssertionError(f"Should not read heavy column {key!r}")
            self.decoded.append(key)
            return {"answer": self._answers[key], "image": None}

    lazy = _LazyDataset(["yes", "no", "maybe", "yes", "no", "yes"])
    selected = _select_indices_before_decode(
        "vqa_rad_train", lazy, limit=2, seed=42, closed_only=True
    )
    assert len(selected) == 2
    assert all(lazy._answers[i] in {"yes", "no"} for i in selected)
    assert lazy.decoded == []

    # build_grpo_record emits embed_pil=False prompt and list[str] valid_choices
    ex = MedicalExample(
        id="g1",
        dataset="medqa_train",
        modality="text",
        question="Q?",
        answer="A",
        answer_type="mcq",
        choices={"A": "x", "B": "y"},
    )
    grpo_row = build_grpo_record(ex, include_confidence=True)
    assert grpo_row["valid_choices"] == ["A", "B"]
    assert grpo_row["prompt"][0]["content"][0]["type"] == "text"


def test_medxpert_images_failure_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types
    from med_vernier.data import _ensure_medxpert_images_dir

    fake_hub = types.SimpleNamespace(
        hf_hub_download=lambda **kwargs: (_ for _ in ()).throw(OSError("network error"))
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    with pytest.raises(RuntimeError, match="Failed to download"):
        _ensure_medxpert_images_dir(tmp_path)


def test_build_grpo_dataset_schema_and_image_cast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from med_vernier.data import build_grpo_dataset

    class _FakeHFImage:
        pass

    class _FakeDataset:
        def __init__(self, cols: dict[str, list[Any]]) -> None:
            self.cols = cols
            self.cast_calls: list[tuple[str, Any]] = []

        @classmethod
        def from_dict(cls, cols: dict[str, list[Any]]) -> "_FakeDataset":
            return cls(cols)

        def cast_column(self, col: str, feature: Any) -> "_FakeDataset":
            self.cast_calls.append((col, feature))
            return self

    fake_datasets = types.SimpleNamespace(Dataset=_FakeDataset, Image=_FakeHFImage)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    img = Image.new("RGB", (16, 16), color=(12, 34, 56))
    mm_ex = MedicalExample(
        id="mm1",
        dataset="vqa_rad_train",
        modality="multimodal",
        question="Is this normal?",
        answer="yes",
        answer_type="yesno",
        image=img,
    )
    txt_ex = MedicalExample(
        id="tx1",
        dataset="medqa_train",
        modality="text",
        question="Select treatment.",
        answer="A",
        answer_type="mcq",
        choices={"A": "Drug A", "B": "Drug B"},
    )

    ds = build_grpo_dataset([mm_ex, txt_ex], include_confidence=True)
    assert set(ds.cols.keys()) == {
        "id",
        "dataset",
        "prompt",
        "image",
        "answer",
        "answer_type",
        "valid_choices",
    }
    assert ds.cols["valid_choices"] == [[], ["A", "B"]]
    assert ds.cols["prompt"][0][1]["content"][0] == {"type": "image"}
    assert ds.cols["image"][0] is img
    assert ds.cols["image"][1] is None
    assert len(ds.cast_calls) == 1
    assert ds.cast_calls[0][0] == "image"
    assert isinstance(ds.cast_calls[0][1], _FakeHFImage)


def test_build_grpo_dataset_multi_image_uses_images_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from med_vernier.data import build_grpo_dataset

    class _FakeHFImage:
        pass

    class _FakeHFSequence:
        def __init__(self, feature: Any) -> None:
            self.feature = feature

    class _FakeDataset:
        def __init__(self, cols: dict[str, list[Any]]) -> None:
            self.cols = cols
            self.cast_calls: list[tuple[str, Any]] = []

        @classmethod
        def from_dict(cls, cols: dict[str, list[Any]]) -> "_FakeDataset":
            return cls(cols)

        def cast_column(self, col: str, feature: Any) -> "_FakeDataset":
            self.cast_calls.append((col, feature))
            return self

    fake_datasets = types.SimpleNamespace(
        Dataset=_FakeDataset, Image=_FakeHFImage, Sequence=_FakeHFSequence
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    img1 = Image.new("RGB", (16, 16), color=(10, 20, 30))
    img2 = Image.new("RGB", (16, 16), color=(40, 50, 60))
    multi_ex = MedicalExample(
        id="mx1",
        dataset="medxpertqa_mm_test",
        modality="multimodal",
        question="Compare both scans.",
        answer="A",
        answer_type="mcq",
        choices={"A": "Same", "B": "Different"},
        images=[img1, img2],
    )
    single_ex = MedicalExample(
        id="sq1",
        dataset="vqa_rad_train",
        modality="multimodal",
        question="Is this normal?",
        answer="yes",
        answer_type="yesno",
        image=img1,
    )
    txt_ex = MedicalExample(
        id="tx1",
        dataset="medqa_train",
        modality="text",
        question="Q?",
        answer="A",
        answer_type="mcq",
        choices={"A": "x", "B": "y"},
    )

    ds = build_grpo_dataset([multi_ex, single_ex, txt_ex], include_confidence=True)
    assert "images" in ds.cols
    assert "image" not in ds.cols
    assert ds.cols["images"] == [[img1, img2], [img1], []]
    # Placeholder parity matches image counts (2, 1, 0)
    placeholder_counts = [
        sum(1 for item in prompt[1]["content"] if item.get("type") == "image")
        for prompt in ds.cols["prompt"]
    ]
    assert placeholder_counts == [2, 1, 0]
    assert len(ds.cast_calls) == 1
    assert ds.cast_calls[0][0] == "images"
    assert isinstance(ds.cast_calls[0][1], _FakeHFSequence)
    assert isinstance(ds.cast_calls[0][1].feature, _FakeHFImage)


def test_zip_backed_datasets_raise_runtime_error_on_zero_resolved_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types
    from med_vernier.data import _get_column_values, load_benchmark

    # _get_column_values checks any(col in row for row in ds) when ds[0] lacks col
    assert _get_column_values([{"a": 1}, {"a": 2, "modality": "CT"}], "modality") == [
        None,
        "CT",
    ]

    empty_img_dir = tmp_path / "empty_imgs"
    empty_img_dir.mkdir()

    fake_datasets = types.SimpleNamespace(
        load_dataset=lambda *a, **kw: [
            {"question": "Q?", "answer": "yes", "q_lang": "en", "img_name": "missing.jpg"}
        ]
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setattr("med_vernier.data._ensure_hf_zip_dir", lambda *a, **kw: empty_img_dir)

    with pytest.raises(RuntimeError, match="slake_train loaded 0 multimodal rows"):
        load_benchmark("slake_train", cache_dir=tmp_path)

    # Also verify pmc_vqa_train and omnimedvqa_train guards
    fake_pmc = types.SimpleNamespace(
        load_dataset=lambda *a, **kw: [
            {
                "Question": "What is shown?",
                "Choice A": "A: Normal",
                "Choice B": "B: Abnormal",
                "Answer_label": "A",
                "Figure_path": "missing_fig.jpg",
            }
        ]
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_pmc)
    with pytest.raises(RuntimeError, match="pmc_vqa_train loaded 0 multimodal rows"):
        load_benchmark("pmc_vqa_train", cache_dir=tmp_path)

    monkeypatch.setattr(
        "med_vernier.data._load_omnimedvqa_rows_from_dir",
        lambda _dir: [
            {
                "question_id": "q1",
                "question": "Modality?",
                "gt_answer": "CT",
                "option_A": "CT",
                "option_B": "MRI",
                "modality_type": "CT",
                "image_path": "missing_omni.png",
            }
        ],
    )
    with pytest.raises(RuntimeError, match="omnimedvqa_train loaded 0 multimodal rows"):
        load_benchmark("omnimedvqa_train", cache_dir=tmp_path)
