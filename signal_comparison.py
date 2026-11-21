"""Compare candidate precision signals on both populations.

  A) the 26 ARC region fits          (real, n small, in-sample threshold)
  B) synthetic region tasks          (fresh, n large, known rules)

Signals
  loo        held-out demo prediction rate after refitting
  depth      tree depth                (lower should be better)
  n_feat     distinct features         (lower should be better)
  extrap     share of query regions outside the demo feature range of used features
  disagree   share of LOO refits whose query output differs from the full fit
  k          number of demos

Adoption rule: AUROC >= 0.75 on BOTH populations.
CPU only. No LLM.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cmn_sr_v10 as v10
import loo_filter_confirm as synth
import region_error_analysis as arc

REV = arc.REV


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


def extrapolation(demos, query, tree) -> float:
    used = tree_features(tree, set())
    demo_feats = [
        v10.region_features(a, region) for a, _ in demos for region in v10.color_regions(a)
    ]
    query_feats = [v10.region_features(query, region) for region in v10.color_regions(query)]
    if not demo_feats or not query_feats or not used:
        return 0.0
    arr = np.asarray(demo_feats, dtype=np.float64)
    low, high = arr.min(axis=0), arr.max(axis=0)
    outside = 0
    for feats in query_feats:
        if any(
            feats[i] < low[i] - 1e-9 or feats[i] > high[i] + 1e-9 for i in used
        ):
            outside += 1
    return outside / len(query_feats)


def disagreement(demos, query, full_prediction, fit_region, apply_op, same) -> float:
    mismatches = 0
    folds = 0
    for index in range(len(demos)):
        subset = demos[:index] + demos[index + 1 :]
        folds += 1
        op = fit_region(subset) if subset else None
        if op is None:
            mismatches += 1
            continue
        if not same(apply_op(op, query), full_prediction):
            mismatches += 1
    return mismatches / folds if folds else 0.0


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate(records, fit_region, apply_op, same, label: str) -> None:
    print(f"\n### {label}  n={len(records)}  correct={sum(r['correct'] for r in records)}")
    labels = [r["correct"] for r in records]
    for key in ("loo", "depth", "n_feat", "extrap", "disagree", "k"):
        value = auroc([float(r[key]) for r in records], labels)
        print(f"  {key:<9} {value:.3f}" if value is not None else f"  {key:<9} n/a")


def arc_records():
    rows = []
    for path in sorted((REV / "training").glob("*.json"))[100:]:
        demos, tests = arc.load(path)
        op = arc.fit_region(demos)
        if op is None:
            continue
        tree = json.loads(str(op.args[0]))
        full = arc.apply_op(op, arc.load(path)[1][0][0])
        query = tests[0][0]
        rows.append(
            {
                "correct": all(arc.same(arc.apply_op(op, x), y) for x, y in tests),
                "loo": arc.loo_rate(demos),
                "depth": tree_depth(tree),
                "n_feat": len(tree_features(tree, set())),
                "extrap": extrapolation(demos, query, tree),
                "disagree": disagreement(
                    demos, query, full, arc.fit_region, arc.apply_op, arc.same
                ),
                "k": len(demos),
            }
        )
    return rows


def synth_records():
    rng = np.random.default_rng(20251117)
    rows = []
    for index in range(180):
        size = 6 if index % 2 == 0 else 7
        rule = synth.RULES[index % len(synth.RULES)]
        demos = []
        for _ in range(3):
            grid = synth.make_grid(rng, size)
            demos.append((grid, synth.apply_rule(grid, rule)))
        query = synth.make_grid(rng, size)
        target = synth.apply_rule(query, rule)
        op = synth.fit_region(demos)
        if op is None:
            continue
        tree = json.loads(str(op.args[0]))
        full = synth.apply_op(op, query)
        rows.append(
            {
                "correct": synth.same(full, target),
                "loo": synth.loo_rate(demos),
                "depth": tree_depth(tree),
                "n_feat": len(tree_features(tree, set())),
                "extrap": extrapolation(demos, query, tree),
                "disagree": disagreement(
                    demos, query, full, synth.fit_region, synth.apply_op, synth.same
                ),
                "k": len(demos),
            }
        )
    return rows


def main() -> None:
    evaluate(arc_records(), arc.fit_region, arc.apply_op, arc.same, "ARC region fits")
    evaluate(synth_records(), synth.fit_region, synth.apply_op, synth.same, "synthetic region tasks")


if __name__ == "__main__":
    main()
