"""Checkpoint resume, JSONL metric logging, and atomic Drive sync callbacks.

Pure Python at import time; ``transformers.TrainerCallback`` is imported lazily
inside :func:`build_trainer_callbacks` so CPU-only tests run fast without GPU
dependencies.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def _checkpoint_step(path: Path) -> Optional[int]:
    match = _CKPT_RE.match(path.name)
    if not match:
        return None
    return int(match.group(1))


def resolve_resume_checkpoint(
    resume_arg: Optional[str],
    checkpoint_root: str | Path,
) -> Optional[str]:
    """Resolve ``--resume-from-checkpoint`` (including ``'auto'``).

    When ``resume_arg == 'auto'``, scans ``checkpoint_root`` for ``checkpoint-*``
    subdirectories and returns the path to the highest-step checkpoint, or
    ``None`` if none exist.
    """
    if resume_arg is None:
        return None
    cleaned = str(resume_arg).strip()
    if not cleaned:
        return None
    if cleaned.lower() != "auto":
        return cleaned

    root = Path(checkpoint_root)
    if not root.is_dir():
        return None

    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        step = _checkpoint_step(child)
        if step is not None:
            candidates.append((step, child))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return str(candidates[-1][1])


def atomic_copy_file(src: str | Path, dst: str | Path) -> Path:
    """Copy a file atomically via a temporary sibling file and ``os.replace``."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def atomic_copy_dir(src: str | Path, dst: str | Path) -> Path:
    """Copy a directory atomically via a temp sibling directory and rename."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    backup_path = dst_path.parent / f".{dst_path.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        shutil.copytree(src_path, tmp_path)
        if dst_path.exists():
            os.replace(dst_path, backup_path)
        os.replace(tmp_path, dst_path)
        if backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)
    except Exception:
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)
        if backup_path.exists() and not dst_path.exists():
            os.replace(backup_path, dst_path)
        raise
    return dst_path


def sync_final_adapter(
    final_dir: str | Path,
    sync_dir: Optional[str | Path],
) -> Optional[Path]:
    """Atomically mirror a saved ``final_adapter`` directory to ``sync_dir``."""
    if sync_dir is None:
        return None
    src = Path(final_dir)
    if not src.is_dir():
        return None
    dst = Path(sync_dir) / src.name
    return atomic_copy_dir(src, dst)


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    return str(value)


class JsonlLoggerCallback:
    """Append step-level training metrics to JSONL and mirror atomically."""

    def __init__(
        self,
        local_dir: str | Path,
        sync_dir: Optional[str | Path] = None,
        filename: str = "train_metrics.jsonl",
    ) -> None:
        self.local_dir = Path(local_dir)
        self.sync_dir = Path(sync_dir) if sync_dir is not None else None
        self.filename = filename

    @property
    def local_path(self) -> Path:
        return self.local_dir / self.filename

    def log_record(self, record: dict[str, Any]) -> None:
        payload = {str(k): _to_jsonable(v) for k, v in record.items()}
        payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        self.local_dir.mkdir(parents=True, exist_ok=True)
        if self.sync_dir is not None and not self.local_path.exists():
            synced_path = self.sync_dir / self.filename
            if synced_path.is_file() and synced_path.resolve() != self.local_path.resolve():
                shutil.copy2(synced_path, self.local_path)
        with self.local_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fh.flush()
        if self.sync_dir is not None:
            atomic_copy_file(self.local_path, self.sync_dir / self.filename)

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        if not logs:
            return control
        record: dict[str, Any] = {
            "step": getattr(state, "global_step", None),
            "epoch": getattr(state, "epoch", None),
        }
        record.update(logs)
        self.log_record(record)
        return control


class AtomicDriveSyncCallback:
    """Atomically sync ``checkpoint-*`` dirs to ``sync_dir/checkpoints/`` and prune."""

    def __init__(
        self,
        local_dir: str | Path,
        sync_dir: Optional[str | Path],
        save_total_limit: int = 2,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.sync_dir = Path(sync_dir) if sync_dir is not None else None
        self.save_total_limit = int(save_total_limit)

    @property
    def remote_checkpoints_dir(self) -> Optional[Path]:
        if self.sync_dir is None:
            return None
        return self.sync_dir / "checkpoints"

    def _prune_remote(self, remote_root: Path) -> None:
        if self.save_total_limit <= 0 or not remote_root.is_dir():
            return
        ckpts: list[tuple[int, Path]] = []
        for child in remote_root.iterdir():
            if not child.is_dir():
                continue
            step = _checkpoint_step(child)
            if step is not None:
                ckpts.append((step, child))
        ckpts.sort(key=lambda pair: pair[0])
        while len(ckpts) > self.save_total_limit:
            _, oldest = ckpts.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)

    def sync_checkpoint(self, checkpoint_dir: str | Path) -> Optional[Path]:
        if self.sync_dir is None:
            return None
        src = Path(checkpoint_dir)
        if not src.is_dir():
            return None
        remote_root = self.sync_dir / "checkpoints"
        remote_root.mkdir(parents=True, exist_ok=True)
        dst = atomic_copy_dir(src, remote_root / src.name)
        self._prune_remote(remote_root)
        return dst

    def on_save(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> Any:
        if self.sync_dir is None:
            return control
        base_dir = Path(getattr(args, "output_dir", None) or self.local_dir)
        step = getattr(state, "global_step", None)
        ckpt_dir: Optional[Path] = None
        if step is not None:
            candidate = base_dir / f"checkpoint-{step}"
            if candidate.is_dir():
                ckpt_dir = candidate
        if ckpt_dir is None:
            latest = resolve_resume_checkpoint("auto", base_dir)
            if latest is not None:
                ckpt_dir = Path(latest)
        if ckpt_dir is not None:
            self.sync_checkpoint(ckpt_dir)
        return control


def build_trainer_callbacks(
    local_dir: str | Path,
    sync_dir: Optional[str | Path] = None,
    save_total_limit: int = 2,
) -> list[Any]:
    """Build Hugging Face ``TrainerCallback`` instances lazily."""
    from transformers import TrainerCallback

    class _HFJsonlLoggerCallback(JsonlLoggerCallback, TrainerCallback):
        pass

    class _HFAtomicDriveSyncCallback(AtomicDriveSyncCallback, TrainerCallback):
        pass

    callbacks: list[Any] = [_HFJsonlLoggerCallback(local_dir=local_dir, sync_dir=sync_dir)]
    if sync_dir is not None:
        callbacks.append(
            _HFAtomicDriveSyncCallback(
                local_dir=local_dir,
                sync_dir=sync_dir,
                save_total_limit=save_total_limit,
            )
        )
    return callbacks
