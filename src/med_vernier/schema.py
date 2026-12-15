"""Core data schemas, JSONL I/O, and reproducibility provenance helpers."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

Modality = Literal["multimodal", "text"]
AnswerType = Literal["yesno", "mcq", "short"]


@dataclass
class MedicalExample:
    """Unified schema for multimodal and text-only verifiable medical QA."""

    id: str
    dataset: str
    modality: Modality
    question: str
    answer: str
    answer_type: AnswerType
    choices: Optional[dict[str, str]] = None
    context: Optional[str] = None
    image: Any = None  # PIL.Image.Image when loaded in memory
    images: list[Any] = field(default_factory=list)
    image_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.images is None:
            self.images = []
        else:
            self.images = list(self.images)
        if self.images and self.image is None:
            self.image = self.images[0]
        elif self.image is not None and not self.images:
            self.images = [self.image]

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize without raw PIL image bytes."""
        return {
            "id": self.id,
            "dataset": self.dataset,
            "modality": self.modality,
            "question": self.question,
            "answer": self.answer,
            "answer_type": self.answer_type,
            "choices": self.choices,
            "context": self.context,
            "image_path": self.image_path,
            "metadata": self.metadata,
        }


@dataclass
class ParsedResponse:
    """Deterministic parse of a model completion."""

    answer: Optional[str]
    confidence: Optional[float]
    think: Optional[str]
    parse_ok: bool
    format_ok: bool
    confidence_ok: bool


@dataclass
class PredictionRecord:
    """Single evaluated example prediction with calibration & parse flags."""

    id: str
    dataset: str
    gold_answer: str
    pred_answer: Optional[str]
    confidence: Optional[float]
    raw_output: str
    correct: bool
    parse_ok: bool
    format_ok: bool = False
    perturbation: str = "none"
    severity: float = 0.0
    answer_logprobs: Optional[dict[str, float]] = None
    sample_idx: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionRecord":
        raw_logprobs = data.get("answer_logprobs")
        answer_logprobs = (
            {str(k): float(v) for k, v in raw_logprobs.items()}
            if isinstance(raw_logprobs, dict)
            else None
        )
        return cls(
            id=str(data["id"]),
            dataset=str(data["dataset"]),
            gold_answer=str(data["gold_answer"]),
            pred_answer=data.get("pred_answer"),
            confidence=None if data.get("confidence") is None else float(data["confidence"]),
            raw_output=str(data.get("raw_output", "")),
            correct=bool(data["correct"]),
            parse_ok=bool(data["parse_ok"]),
            format_ok=bool(data.get("format_ok", False)),
            perturbation=str(data.get("perturbation", "none")),
            severity=float(data.get("severity", 0.0)),
            answer_logprobs=answer_logprobs,
            sample_idx=int(data.get("sample_idx", 0)),
        )


@dataclass
class RunMetadata:
    """Provenance metadata attached to every evaluation summary."""

    arm: str
    model_id: str
    adapter_path: Optional[str]
    seed: int
    perturbation: str
    severity: float
    datasets: list[str]
    dataset_pins: dict[str, Optional[str]] = field(default_factory=dict)
    git_commit: str = "unknown"
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_git_commit(cwd: Optional[Path] = None) -> str:
    """Return short HEAD git SHA or 'unknown' if not in a git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
