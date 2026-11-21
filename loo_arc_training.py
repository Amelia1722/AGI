"""Is leave-one-demo-out a usable filter on real ARC tasks?

Population : ARC training split, first 200 task ids in sorted order.
Solver     : the v11 seed fitter only (no LLM, no library).
Labels     : the training split's own test outputs, used only for scoring.

Pre-registered
  success  among full-fit tasks: AUROC(loo rate vs test correct) >= 0.75,
           and at threshold 0.5 precision improves by >= 0.15 while keeping
           >= 50% of the full-fit population
  failure  AUROC <= 0.65 -> LOO is not usable as an ARC filter
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cmn_sr_v10 as v10
import cmn_sr_v11 as v11

import arc_shard

ROOT = arc_shard.root()
CACHE = arc_shard.cache_dir()
REV = arc_shard.revision()
TRAIN = REV / "training"
LIMIT = 200


def load_task(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    demos = [
        (
            np.asarray(pair["input"], dtype=np.int64),
            np.asarray(pair["output"], dtype=np.int64),
        )
        for pair in data["train"]
    ]
    tests = [
        (
            np.asarray(pair["input"], dtype=np.int64),
            np.asarray(pair["output"], dtype=np.int64),
        )
        for pair in data["test"]
    ]
    return demos, tests


def apply_op(op, grid: np.ndarray) -> np.ndarray | None:
    try:
        if op.op == "tile_transforms":
            fy, fx, pattern = op.args
            return v11.tile_transform(grid, int(fy), int(fx), json.loads(str(pattern)))
        if op.op == "region_classifier":
            return v11.classify_regions(grid, json.loads(str(op.args[0])))
    except Exception:
        return None
    return None


def fit_op(demos):
    for op in v10.learned_structures(demos):
        outs = [apply_op(op, x) for x, _ in demos]
        if all(o is not None and np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
            return op
    return None


def same(a, b) -> bool:
    return (
        a is not None
        and b is not None
        and a.shape == b.shape
        and bool(np.array_equal(a, b))
    )


def auroc(scores, labels) -> float | None:
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main() -> None:
    paths = arc_shard.select(sorted(TRAIN.glob("*.json")), LIMIT)
    rows = []
    for path in paths:
        demos, tests = load_task(path)
        op = fit_op(demos)
        if op is None:
            rows.append({"task": path.stem, "k": len(demos), "fit": False})
            continue
        correct = all(same(apply_op(op, x), y) for x, y in tests)
        hits = 0
        for index in range(len(demos)):
            subset = demos[:index] + demos[index + 1 :]
            sub_op = fit_op(subset) if subset else None
            if sub_op is not None and same(apply_op(sub_op, demos[index][0]), demos[index][1]):
                hits += 1
        rows.append(
            {
                "task": path.stem,
                "k": len(demos),
                "fit": True,
                "loo": hits / len(demos),
                "hits": hits,
                "correct": correct,
            }
        )

    fitted = [r for r in rows if r["fit"]]
    arc_shard.emit("loo_arc_training", rows)
    print(json.dumps({"shard": arc_shard.portability_note()}), flush=True)
    print(
        json.dumps(
            {
                "tasks": len(rows),
                "full_fit": len(fitted),
                "coverage": round(len(fitted) / len(rows), 3),
                "base_precision": round(float(np.mean([r["correct"] for r in fitted])), 3)
                if fitted
                else None,
            }
        )
    )
    scores = [r["loo"] for r in fitted]
    labels = [bool(r["correct"]) for r in fitted]
    print(
        json.dumps(
            {
                "auroc": round(auroc(scores, labels), 3)
                if auroc(scores, labels) is not None
                else None,
                "n_pos": sum(labels),
                "n_neg": len(labels) - sum(labels),
            }
        )
    )
    larger = [r for r in fitted if r["k"] >= 3]
    scores3 = [r["loo"] for r in larger]
    labels3 = [bool(r["correct"]) for r in larger]
    print(
        json.dumps(
            {
                "k_ge_3_n": len(larger),
                "k_ge_3_pos": sum(labels3),
                "auroc_k_ge_3": round(auroc(scores3, labels3), 3)
                if auroc(scores3, labels3) is not None
                else None,
            }
        )
    )
    print("threshold  kept  coverage  precision")
    for threshold in (0.4, 0.5, 0.6, 0.75, 0.8, 0.99):
        kept = [r for r in fitted if r["loo"] >= threshold - 1e-9]
        precision = float(np.mean([r["correct"] for r in kept])) if kept else float("nan")
        print(
            f"{threshold:>9} {len(kept):>5}  {len(kept)/max(1,len(fitted)):>8.2f}  {precision:>9.3f}"
        )
    print("\nloo distribution among full-fit tasks")
    for value in sorted({r["loo"] for r in fitted}):
        part = [r for r in fitted if r["loo"] == value]
        print(
            f"  loo={value:.2f}  n={len(part):>3}  correct={sum(r['correct'] for r in part):>3}"
        )


if __name__ == "__main__":
    main()
