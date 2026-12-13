"""Read-Only Frozen External Benchmark Loaders for Phase M2-v5 (Domain A -> Domain B OOD).

Reuses ONLY existing immutable external benchmarks (zero new synthetic toy puzzles):
- Domain A (Train): BIG-Bench `list_functions` (`data/external_benchmarks/manifest_r2_lf.json`,
  immutable SHA-12 `be63d38f5953`).
- Domain B (Completely Unseen Cross-Domain Sealed OOD): 1D-ARC (`data/external_benchmarks/manifest_r2.json`,
  immutable SHA-12 `d7865fba8825`, 9 unseen spatial categories x 6 tasks = 54 sealed holdout tasks).

Both sealed holdout loaders raise `PermissionError` unless `allow_sealed_eval=True`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST_LF_PATH = Path("data/external_benchmarks/manifest_r2_lf.json")
MANIFEST_LF_SHA12 = "be63d38f5953"

MANIFEST_1DARC_PATH = Path("data/external_benchmarks/manifest_r2.json")
MANIFEST_1DARC_SHA12 = "d7865fba8825"


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _parse_int_list(raw: Any) -> list[int]:
    if isinstance(raw, list):
        if raw and isinstance(raw[0], list):
            return [int(v) for v in raw[0]]
        return [int(v) for v in raw]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            return [int(tok.strip()) for tok in inner.split(",") if tok.strip()]
    raise ValueError(f"Unsupported integer list format: {raw!r}")


def load_list_functions_tasks(
    split: str = "train",
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
) -> list[dict[str, Any]]:
    """Load frozen BIG-Bench `list_functions` tasks (`train` or sealed `holdout`)."""
    if split not in ("train", "holdout"):
        raise ValueError(f"Unsupported split: {split!r}")
    if split == "holdout" and not allow_sealed_eval:
        raise PermissionError("Sealed list_functions holdout blocked unless allow_sealed_eval=True")
    if _sha12(MANIFEST_LF_PATH) != MANIFEST_LF_SHA12:
        raise RuntimeError(f"Immutable manifest hash mismatch: {MANIFEST_LF_PATH}")

    manifest = json.loads(MANIFEST_LF_PATH.read_text(encoding="utf-8"))
    b = manifest["benchmark"]
    items = list(b["train_items"] if split == "train" else b["holdout_items"])
    if limit is not None:
        items = items[: int(limit)]

    base_dir = MANIFEST_LF_PATH.parent
    tasks: list[dict[str, Any]] = []
    for item in items:
        rel = item.get("rel_path") or f"list_functions_r2/{item['file']}"
        fpath = base_dir / rel
        if not fpath.exists():
            # Fallback direct path lookup
            fpath = base_dir / "list_functions_r2" / Path(rel).name
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if "examples" in data:
            exs = data["examples"]
            parsed = [(_parse_int_list(e["input"]), _parse_int_list(e["target"])) for e in exs]
            n_tr = int(b.get("train_examples_per_task", 8))
            n_ev = int(b.get("test_examples_per_task", 8))
            train_pairs = parsed[:n_tr]
            eval_pairs = parsed[n_tr : n_tr + n_ev]
        else:
            train_pairs = [(_parse_int_list(p[0]), _parse_int_list(p[1])) for p in data["train"]]
            eval_pairs = [(_parse_int_list(p[0]), _parse_int_list(p[1])) for p in data["eval"]]

        tasks.append(
            {
                "task_id": str(item.get("name") or fpath.stem),
                "domain": "list_functions",
                "split": split,
                "train_pairs": train_pairs,
                "eval_pairs": eval_pairs,
            }
        )
    return tasks


def load_1d_arc_tasks(
    split: str = "holdout",
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
) -> list[dict[str, Any]]:
    """Load frozen 1D-ARC tasks (`train` or sealed `holdout` across 9 unseen spatial categories)."""
    if split not in ("train", "holdout"):
        raise ValueError(f"Unsupported split: {split!r}")
    if split == "holdout" and not allow_sealed_eval:
        raise PermissionError("Sealed 1D-ARC holdout blocked unless allow_sealed_eval=True")
    if _sha12(MANIFEST_1DARC_PATH) != MANIFEST_1DARC_SHA12:
        raise RuntimeError(f"Immutable manifest hash mismatch: {MANIFEST_1DARC_PATH}")

    manifest = json.loads(MANIFEST_1DARC_PATH.read_text(encoding="utf-8"))
    b = manifest["benchmarks"]["1d_arc"]
    raw_items = list(b["train_items"] if split == "train" else b["holdout_items"])
    if limit is not None:
        # Stratified round-robin across all categories so every unseen category is represented equally
        by_cat: dict[str, list[dict[str, Any]]] = {}
        cat_order: list[str] = []
        for it in raw_items:
            c = str(it["category"])
            if c not in by_cat:
                by_cat[c] = []
                cat_order.append(c)
            by_cat[c].append(it)
        items = []
        idx = 0
        while len(items) < int(limit):
            added = False
            for c in cat_order:
                if idx < len(by_cat[c]) and len(items) < int(limit):
                    items.append(by_cat[c][idx])
                    added = True
            if not added:
                break
            idx += 1
    else:
        items = raw_items

    base_dir = MANIFEST_1DARC_PATH.parent
    tasks: list[dict[str, Any]] = []
    for item in items:
        rel = item.get("rel_path") or f"1d_arc/dataset/{item['category']}/{item['file']}"
        fpath = base_dir / rel
        if not fpath.exists():
            matches = list((base_dir / "1d_arc").rglob(item["file"]))
            if not matches:
                raise FileNotFoundError(f"1D-ARC task file not found: {item['file']}")
            fpath = matches[0]
        data = json.loads(fpath.read_text(encoding="utf-8"))
        train_pairs = [(_parse_int_list(p["input"]), _parse_int_list(p["output"])) for p in data["train"]]
        eval_pairs = [(_parse_int_list(p["input"]), _parse_int_list(p["output"])) for p in data["test"]]
        tasks.append(
            {
                "task_id": f"{item['category']}__{Path(item['file']).stem}",
                "domain": "1d_arc",
                "category": str(item["category"]),
                "split": split,
                "train_pairs": train_pairs,
                "eval_pairs": eval_pairs,
            }
        )
    return tasks
