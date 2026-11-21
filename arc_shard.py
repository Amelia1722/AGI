"""Portable paths, task-list sharding, and per-shard result emission.

Every experiment script here was written for one machine at one scale: a hard
coded `D:\\AI\\AGI` root and a single sequential pass over ~200 ARC tasks. On a
Colab instance with 8-12 vCPUs the same work should run sharded, and the rows
should land on disk so a disconnect costs one shard instead of the night.

Environment variables (all optional)

  ARC_ROOT        project root; defaults to this file's directory
  ARC_TASK_LIMIT  keep only the first N tasks after sorting (0 = no limit)
  ARC_TASK_SHARD  "i/n" - keep tasks whose sorted index is congruent to i mod n
  ARC_ROW_OUT     directory for per-shard JSONL rows (created on demand)

Example

  ARC_TASK_SHARD=3/8 ARC_ROW_OUT=runs/loo python loo_arc_training.py

With ARC_TASK_SHARD unset and ARC_ROW_OUT unset the behaviour is exactly the
old sequential behaviour, so local reruns stay comparable.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


def root() -> Path:
    """Project root, overridable for Colab / Drive layouts."""
    configured = os.environ.get("ARC_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent


def cache_dir() -> Path:
    return root() / ".arc_agi_cache"


def revision() -> Path:
    return next(cache_dir().iterdir())


def portability_note() -> dict[str, Any]:
    """Metadata to record with every run so shards can be compared."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "root": str(root()),
        "shard": os.environ.get("ARC_TASK_SHARD", "1/1"),
        "limit": os.environ.get("ARC_TASK_LIMIT", "script-default"),
    }


def limit(default: int | None = None) -> int | None:
    raw = os.environ.get("ARC_TASK_LIMIT")
    if raw is None or raw == "":
        return default
    value = int(raw)
    return None if value <= 0 else value


def shard() -> tuple[int, int]:
    raw = os.environ.get("ARC_TASK_SHARD", "")
    if not raw:
        return 0, 1
    index, _, count = raw.partition("/")
    numerator, denominator = int(index), int(count or 1)
    if denominator < 1 or not 0 <= numerator < denominator:
        raise ValueError(f"ARC_TASK_SHARD must be i/n with 0 <= i < n, not {raw!r}")
    return numerator, denominator


def select(paths: Iterable[Path], default_limit: int | None = None) -> list[Path]:
    """Apply ARC_TASK_LIMIT and ARC_TASK_SHARD to an already sorted task list."""
    ordered = list(paths)
    cap = limit(default_limit)
    if cap is not None:
        ordered = ordered[:cap]
    index, count = shard()
    if count > 1:
        ordered = [path for position, path in enumerate(ordered) if position % count == index]
    return ordered


def emit(name: str, rows: Sequence[dict[str, Any]]) -> Path | None:
    """Append per-task rows to `<ARC_ROW_OUT>/<name>.<shard>.jsonl`."""
    configured = os.environ.get("ARC_ROW_OUT")
    if not configured:
        return None
    directory = Path(configured)
    directory.mkdir(parents=True, exist_ok=True)
    index, count = shard()
    tag = f"shard{index}of{count}"
    path = directory / f"{name}.{tag}.jsonl"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({**row, "_tag": tag, "_at": stamp}) + "\n")
    return path


def row_signature(rows: Sequence[dict[str, Any]]) -> str:
    """Stable digest so a merged run can be checked against a local rerun."""
    payload = json.dumps(sorted(rows, key=lambda row: str(row.get("task", ""))))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
