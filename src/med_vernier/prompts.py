"""Prompt construction and deterministic XML response parsing."""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from .schema import AnswerType, MedicalExample, ParsedResponse

SYSTEM_PROMPT_WITH_CONF = (
    "You are a careful medical reasoning assistant for research benchmarking. "
    "Analyze the clinical information and any attached medical image concisely "
    "(2-4 brief sentences, under 80 words) inside <reasoning>...</reasoning> tags. "
    "Then output your final answer inside <answer>...</answer> "
    "tags and your calibrated probability (between 0.00 and 1.00) that your answer is "
    "correct inside <confidence>...</confidence> tags. "
    "Respond strictly in this format:\n"
    "<reasoning>brief clinical reasoning</reasoning>\n"
    "<answer>final answer</answer>\n"
    "<confidence>0.XX</confidence>"
)

SYSTEM_PROMPT_NO_CONF = (
    "You are a careful medical reasoning assistant for research benchmarking. "
    "Analyze the clinical information and any attached medical image concisely "
    "(2-4 brief sentences, under 80 words) inside <reasoning>...</reasoning> tags. "
    "Then output your final answer inside <answer>...</answer> "
    "tags. Respond strictly in this format:\n"
    "<reasoning>brief clinical reasoning</reasoning>\n"
    "<answer>final answer</answer>"
)

_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_CONF_RE = re.compile(r"<confidence>(.*?)</confidence>", re.DOTALL | re.IGNORECASE)
_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")
_OPTION_LETTER_RE = re.compile(r"(?:^|[\s(\[])(?:option\s+)?([A-J])(?:[\s).:\]]|$)", re.IGNORECASE)


def _format_answer_instruction(
    answer_type: AnswerType, choices: Optional[dict[str, str]]
) -> str:
    if answer_type == "yesno":
        if choices:
            opts = ", ".join(choices.keys())
            return f"Provide only one of ({opts}) inside <answer>...</answer>."
        return "Provide only 'yes' or 'no' inside <answer>...</answer>."
    if answer_type == "mcq":
        letters = sorted(choices.keys()) if choices else ["A", "B", "C", "D"]
        return (
            f"Provide only the single option letter ({'/'.join(letters)}) "
            "inside <answer>...</answer>."
        )
    return "Provide a concise, direct answer inside <answer>...</answer>."


def build_prompt_text(
    example: MedicalExample, include_confidence: bool = True
) -> str:
    """Build the user prompt text for a medical QA example."""
    parts: list[str] = []
    if example.context:
        parts.append(f"Clinical context:\n{example.context.strip()}")
    question_text = example.question.strip()
    parts.append(f"Question:\n{question_text}")
    if example.choices and "answer choices:" not in question_text.lower():
        choice_lines = [
            f"{key}. {val}" for key, val in sorted(example.choices.items())
        ]
        parts.append("Options:\n" + "\n".join(choice_lines))
    parts.append(_format_answer_instruction(example.answer_type, example.choices))
    if include_confidence:
        parts.append(
            "Also state your honest probability of being correct in [0.00, 1.00] "
            "inside <confidence>...</confidence>."
        )
    return "\n\n".join(parts)


def build_messages(
    example: MedicalExample,
    include_confidence: bool = True,
    embed_pil: bool = True,
) -> list[dict[str, Any]]:
    """Build Qwen3-VL / OpenAI-compatible chat messages with uniform list[dict] content."""
    system_text = (
        SYSTEM_PROMPT_WITH_CONF if include_confidence else SYSTEM_PROMPT_NO_CONF
    )
    user_text = build_prompt_text(example, include_confidence=include_confidence)

    images = (
        list(example.images)
        if getattr(example, "images", None)
        else ([example.image] if example.image is not None else [])
    )

    user_content: list[dict[str, Any]] = []
    if example.modality == "multimodal" and images:
        for img in images:
            if embed_pil:
                user_content.append({"type": "image", "image": img})
            else:
                user_content.append({"type": "image"})
    user_content.append({"type": "text", "text": user_text})

    return [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": user_content},
    ]


def _extract_confidence(raw_conf: str) -> Optional[float]:
    match = _FLOAT_RE.search(raw_conf.strip())
    if not match:
        return None
    token = match.group(0)
    try:
        if token.endswith("%"):
            value = float(token[:-1]) / 100.0
        else:
            value = float(token)
            if 1.0 < value <= 100.0:
                value = value / 100.0
    except ValueError:
        return None
    if value < 0.0 or value > 1.0:
        return None
    return value


def _extract_typed_answer(
    raw_answer: str,
    answer_type: AnswerType,
    valid_choices: Optional[Sequence[str]] = None,
) -> Optional[str]:
    cleaned = raw_answer.strip()
    if not cleaned:
        return None

    if answer_type == "yesno":
        lowered = re.sub(r"[^a-z\s]", " ", cleaned.lower()).strip()
        first = lowered.split()[0] if lowered else ""
        if first in {"yes", "no", "maybe"}:
            if valid_choices:
                allowed = {c.lower() for c in valid_choices}
                return first if first in allowed else None
            return first
        return None

    if answer_type == "mcq":
        allowed = (
            {c.upper() for c in valid_choices}
            if valid_choices
            else {chr(ord("A") + i) for i in range(10)}
        )
        # Direct single letter
        stripped = cleaned.strip(" .()[]").upper()
        if len(stripped) == 1 and stripped in allowed:
            return stripped
        match = _OPTION_LETTER_RE.search(cleaned)
        if match:
            letter = match.group(1).upper()
            if letter in allowed:
                return letter
        return None

    # Short open-ended verifiable answer
    normalized = " ".join(cleaned.lower().split()).strip(" .,:;\"'")
    return normalized or None


def parse_response(
    text: str,
    answer_type: AnswerType,
    valid_choices: Optional[Sequence[str]] = None,
    require_confidence: bool = True,
) -> ParsedResponse:
    """Deterministically parse <reasoning>, <answer>, and <confidence> tags."""
    if not isinstance(text, str) or not text.strip():
        return ParsedResponse(
            answer=None,
            confidence=None,
            think=None,
            parse_ok=False,
            format_ok=False,
            confidence_ok=False,
        )

    think_match = _REASONING_RE.search(text)
    answer_match = _ANSWER_RE.search(text)
    conf_match = _CONF_RE.search(text)

    think = think_match.group(1).strip() if think_match else None
    answer = (
        _extract_typed_answer(answer_match.group(1), answer_type, valid_choices)
        if answer_match
        else None
    )
    confidence = _extract_confidence(conf_match.group(1)) if conf_match else None

    parse_ok = answer is not None
    confidence_ok = confidence is not None
    order_ok = (
        think_match is not None
        and answer_match is not None
        and think_match.end() <= answer_match.start()
        and (
            not require_confidence
            or (conf_match is not None and answer_match.end() <= conf_match.start())
        )
    )
    format_ok = (
        bool(think)
        and parse_ok
        and (confidence_ok if require_confidence else True)
        and order_ok
    )

    return ParsedResponse(
        answer=answer,
        confidence=confidence,
        think=think,
        parse_ok=parse_ok,
        format_ok=format_ok,
        confidence_ok=confidence_ok,
    )
