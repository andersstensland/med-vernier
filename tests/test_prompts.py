"""Tests for prompt building and deterministic XML response parsing."""

from PIL import Image

from med_vernier.prompts import build_messages, build_prompt_text, parse_response
from med_vernier.schema import MedicalExample


def test_parse_strict_yesno_with_confidence() -> None:
    text = "<think>Left lower lobe consolidation visible.</think>\n<answer>Yes</answer>\n<confidence>0.82</confidence>"
    parsed = parse_response(text, answer_type="yesno", require_confidence=True)
    assert parsed.parse_ok is True
    assert parsed.format_ok is True
    assert parsed.confidence_ok is True
    assert parsed.answer == "yes"
    assert parsed.confidence == 0.82
    assert "consolidation" in (parsed.think or "")


def test_parse_mcq_variants_and_percentage_confidence() -> None:
    text = "<think>Classic presentation.</think><answer>Option B.</answer><confidence>75%</confidence>"
    parsed = parse_response(
        text, answer_type="mcq", valid_choices=["A", "B", "C", "D"]
    )
    assert parsed.parse_ok is True
    assert parsed.answer == "B"
    assert parsed.confidence == 0.75
    assert parsed.format_ok is True


def test_parse_rejects_out_of_range_confidence_and_invalid_choice() -> None:
    bad_choice = "<think>Guessing.</think><answer>Z</answer><confidence>0.5</confidence>"
    p1 = parse_response(
        bad_choice, answer_type="mcq", valid_choices=["A", "B", "C", "D"]
    )
    assert p1.parse_ok is False
    assert p1.answer is None

    bad_conf = "<think>Reason.</think><answer>no</answer><confidence>150%</confidence>"
    p2 = parse_response(bad_conf, answer_type="yesno", require_confidence=True)
    assert p2.parse_ok is True
    assert p2.confidence is None
    assert p2.format_ok is False


def test_parse_missing_tags_never_silently_passes() -> None:
    p = parse_response("The answer is probably yes.", answer_type="yesno")
    assert p.parse_ok is False
    assert p.format_ok is False
    assert p.answer is None


def test_build_messages_multimodal_and_text() -> None:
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
    msgs = build_messages(mm_ex, include_confidence=True)
    assert len(msgs) == 2
    assert isinstance(msgs[1]["content"], list)
    assert msgs[1]["content"][0]["type"] == "image"
    assert msgs[1]["content"][0]["image"] is img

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
    assert isinstance(txt_msgs[1]["content"], str)
    assert "A. Aspirin" in build_prompt_text(txt_ex, include_confidence=False)
