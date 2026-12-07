"""Error analysis of the region classifier on the frozen 300 ARC tasks.

Population : tasks where a region_classifier fits all demos.
Labels     : whether the same program matches every test output (scoring only).

Features tested as precision filters
  loo        fraction of held-out demos predicted after refitting on the rest
  depth      split depth of the fitted tree
  n_feat     distinct features used by the tree
  k          number of demos
  regions    total colour regions across demos
  colours    distinct colours in the demos
  cells      grid area

Pre-registered: AUROC >= 0.75 adopt, <= 0.60 reject.
CPU only. No LLM.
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


def load(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    demos = [
        (np.asarray(p["input"], dtype=np.int64), np.asarray(p["output"], dtype=np.int64))
        for p in data["train"]
    ]
    tests = [
        (np.asarray(p["input"], dtype=np.int64), np.asarray(p["output"], dtype=np.int64))
        for p in data["test"]
    ]
    return demos, tests


def apply_op(op, grid):
    try:
        if op.op == "tile_transforms":
            fy, fx, pattern = op.args
            return v11.tile_transform(grid, int(fy), int(fx), json.loads(str(pattern)))
        if op.op == "region_classifier":
            return v11.classify_regions(grid, json.loads(str(op.args[0])))
    except Exception:
        return None
    return None


def fit_region(demos):
    for op in v10.learned_structures(demos):
        if op.op != "region_classifier":
            continue
        outs = [apply_op(op, x) for x, _ in demos]
        if all(o is not None and np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
            return op
    return None


def fit_any(demos):
    for op in v10.learned_structures(demos):
        outs = [apply_op(op, x) for x, _ in demos]
        if all(o is not None and np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
            return op
    return None


def same(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool(np.array_equal(a, b))


def tree_depth(tree) -> int:
    if not isinstance(tree, dict):
        return 0
    return 1 + max(tree_depth(tree["left"]), tree_depth(tree["right"]))


def tree_features(tree, acc: set[int]) -> set[int]:
    if not isinstance(tree, dict):
        return acc
    acc.add(int(tree["feature"]))
    tree_features(tree["left"], acc)
    tree_features(tree["right"], acc)
    return acc


def loo_rate(demos) -> float:
    hits = 0
    for index in range(len(demos)):
        subset = demos[:index] + demos[index + 1 :]
        if not subset:
            continue
        op = fit_any(subset)
        if op is not None and same(apply_op(op, demos[index][0]), demos[index][1]):
            hits += 1
    return hits / len(demos)


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main() -> None:
    paths = arc_shard.select(sorted((REV / "training").glob("*.json"))[100:])
    rows = []
    for path in paths:
        demos, tests = load(path)
        op = fit_region(demos)
        if op is None:
            continue
        tree = json.loads(str(op.args[0]))
        correct = all(same(apply_op(op, x), y) for x, y in tests)
        rows.append(
            {
                "task": path.stem,
                "correct": bool(correct),
                "loo": loo_rate(demos),
                "depth": tree_depth(tree),
                "n_feat": len(tree_features(tree, set())),
                "k": len(demos),
                "regions": sum(len(v10.color_regions(a)) for a, _ in demos),
                "colours": len({int(v) for a, _ in demos for v in np.unique(a)}),
                "cells": int(np.mean([a.size for a, _ in demos])),
            }
        )
    print(f"region fits n={len(rows)}  correct={sum(r['correct'] for r in rows)}")
    arc_shard.emit("region_error_analysis", rows)
    print(f"{'task':<10} {'ok':>4} {'loo':>5} {'depth':>5} {'feat':>4} {'k':>2} {'reg':>4} {'col':>4} {'cells':>5}")
    for r in sorted(rows, key=lambda r: (r["correct"], r["loo"])):
        print(
            f"{r['task']:<10} {int(r['correct']):>4} {r['loo']:>5.2f} {r['depth']:>5} "
            f"{r['n_feat']:>4} {r['k']:>2} {r['regions']:>4} {r['colours']:>4} {r['cells']:>5}"
        )
    labels = [r["correct"] for r in rows]
    print("\nAUROC (higher = better precision filter)")
    for key in ("loo", "depth", "n_feat", "k", "regions", "colours", "cells"):
        value = auroc([float(r[key]) for r in rows], labels)
        print(f"  {key:<9} {value:.3f}" if value is not None else f"  {key:<9} n/a")

    print("\nthreshold tradeoff (region fits)")
    print("  t     kept  correct  precision  coverage")
    for threshold in (0.0, 0.25, 0.33, 0.5, 0.6, 0.67, 0.75, 1.0):
        kept = [r for r in rows if r["loo"] >= threshold - 1e-9]
        if not kept:
            continue
        correct = sum(r["correct"] for r in kept)
        print(
            f"  {threshold:<5} {len(kept):>4}  {correct:>7}  "
            f"{correct/len(kept):>9.3f}  {len(kept)/len(rows):>8.3f}"
        )


if __name__ == "__main__":
    main()
