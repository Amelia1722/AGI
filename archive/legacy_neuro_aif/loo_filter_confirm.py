"""Out-of-sample confirmation of the LOO precision filter on synthetic region tasks.

Rules are split into two kinds:
  FEATURE   largest / smallest / border-touching   (expressible by the 9 features)
  POSITION  top-left / bottom-right region         (not expressible -> overfit)

For every task: fit a region_classifier on demos, compute the LOO rate, and score
the query against the known rule. Then apply the frozen threshold.

Pre-registered: at threshold 0.75, precision >= 0.90 and coverage >= 0.20,
and AUROC(loo) >= 0.75.
CPU only. No LLM. No ARC data.
"""
from __future__ import annotations

import json

import numpy as np

import cmn_sr_v10 as v10
import cmn_sr_v11 as v11

TASKS = 180
THRESHOLD = 0.75
RULES = ("largest", "smallest", "border", "topleft", "bottomright")


def apply_rule(grid: np.ndarray, rule: str) -> np.ndarray:
    out = grid.copy()
    regions = v10.color_regions(grid)
    if not regions:
        return out
    chosen: list = []
    if rule == "largest":
        chosen = [max(regions, key=lambda r: len(r.cells))]
    elif rule == "smallest":
        chosen = [min(regions, key=lambda r: len(r.cells))]
    elif rule == "border":
        h, w = grid.shape
        chosen = [
            r
            for r in regions
            if any(row in (0, h - 1) or col in (0, w - 1) for row, col in r.cells)
        ]
    elif rule == "topleft":
        chosen = [min(regions, key=lambda r: min(r.cells))]
    elif rule == "bottomright":
        chosen = [max(regions, key=lambda r: max(r.cells))]
    colour = 4 if rule == "border" else 3
    for region in chosen:
        for row, col in region.cells:
            out[row, col] = colour
    return out


def make_grid(rng: np.random.Generator, size: int) -> np.ndarray:
    for _ in range(30):
        grid = np.zeros((size, size), dtype=np.int64)
        for colour in range(1, 5):
            for _ in range(20):
                h = int(rng.integers(1, 3))
                w = int(rng.integers(1, 3))
                r = int(rng.integers(0, size - h + 1))
                c = int(rng.integers(0, size - w + 1))
                if (grid[r : r + h, c : c + w] != 0).any():
                    continue
                grid[r : r + h, c : c + w] = colour
                break
        if len(v10.color_regions(grid)) >= 3:
            return grid
    return grid


def apply_op(op, grid):
    try:
        return v11.classify_regions(grid, json.loads(str(op.args[0])))
    except Exception:
        return None


def fit_region(demos):
    for op in v10.learned_structures(demos):
        if op.op != "region_classifier":
            continue
        outs = [apply_op(op, x) for x, _ in demos]
        if all(o is not None and np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
            return op
    return None


def same(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool(np.array_equal(a, b))


def loo_rate(demos) -> float:
    hits = 0
    for index in range(len(demos)):
        subset = demos[:index] + demos[index + 1 :]
        op = fit_region(subset) if subset else None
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
    rng = np.random.default_rng(20251116)
    rows = []
    for index in range(TASKS):
        size = 6 if index % 2 == 0 else 7
        rule = RULES[index % len(RULES)]
        demos = []
        for _ in range(3):
            grid = make_grid(rng, size)
            demos.append((grid, apply_rule(grid, rule)))
        query = make_grid(rng, size)
        target = apply_rule(query, rule)
        op = fit_region(demos)
        if op is None:
            continue
        rows.append(
            {
                "rule": rule,
                "correct": same(apply_op(op, query), target),
                "loo": loo_rate(demos),
                "fit": True,
            }
        )
    labels = [r["correct"] for r in rows]
    scores = [r["loo"] for r in rows]
    kept = [r for r in rows if r["loo"] >= THRESHOLD - 1e-9]
    print(
        json.dumps(
            {
                "tasks": TASKS,
                "fit": len(rows),
                "base_precision": round(float(np.mean(labels)), 3),
                "auroc": round(auroc(scores, labels), 3)
                if auroc(scores, labels) is not None
                else None,
                "kept": len(kept),
                "coverage": round(len(kept) / len(rows), 3),
                "precision_at_0.75": round(
                    float(np.mean([r["correct"] for r in kept])), 3
                )
                if kept
                else None,
            }
        )
    )
    print("per rule")
    for rule in RULES:
        part = [r for r in rows if r["rule"] == rule]
        if not part:
            continue
        print(
            f"  {rule:<12} n={len(part):>3} correct={sum(r['correct'] for r in part):>3} "
            f"mean_loo={np.mean([r['loo'] for r in part]):.3f}"
        )


if __name__ == "__main__":
    main()
