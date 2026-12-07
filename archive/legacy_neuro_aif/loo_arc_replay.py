"""Replay the v11 seed fitter with leave-one-demo-out on the 10 ARC tasks.

No LLM, no test outputs used for any decision. Test outcomes are read only
after the LOO numbers are computed, for comparison.

For each task:
  full_fit   the seed fitter produces a program matching all demos
  loo        fraction of folds where a program fitted on the other demos
             predicts the held-out demo
  test       known evaluation outcome from the saved v11 report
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


def load_examples(task_id: str):
    task = json.loads((REV / "evaluation" / f"{task_id}.json").read_text(encoding="utf-8"))
    return [
        (np.asarray(pair["input"], dtype=np.int64), np.asarray(pair["output"], dtype=np.int64))
        for pair in task["train"]
    ]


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


def same(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool(np.array_equal(a, b))


def fit_op(demos):
    for op in v10.learned_structures(demos):
        outs = [apply_op(op, x) for x, _ in demos]
        if all(same(o, y) for o, (_, y) in zip(outs, demos)):
            return op
    return None


def fits(demos) -> bool:
    return fit_op(demos) is not None


def loo(demos) -> tuple[int, int]:
    hits = 0
    for index in range(len(demos)):
        subset = demos[:index] + demos[index + 1 :]
        if not subset:
            continue
        op = fit_op(subset)
        if op is not None and same(apply_op(op, demos[index][0]), demos[index][1]):
            hits += 1
    return hits, len(demos)


def main() -> None:
    report = json.loads((ROOT / "cmn_sr_v11_results.json").read_text(encoding="utf-8"))
    outcomes = {t["task_id"]: t for t in report["tasks"]}
    print(f"{'task':<10} {'k':>2} {'full_fit':>8} {'loo':>7} {'test':>5} {'source':<18} note")
    for task_id in report["task_ids"]:
        demos = load_examples(task_id)
        full = fits(demos)
        hits, total = loo(demos)
        row = outcomes[task_id]
        note = "k=2: LOO uses a single demo" if len(demos) == 2 else ""
        print(
            f"{task_id:<10} {len(demos):>2} {str(full):>8} "
            f"{hits}/{total:<4} {str(bool(row['success'])):>5} "
            f"{row['source']:<18} {note}"
        )


if __name__ == "__main__":
    main()
