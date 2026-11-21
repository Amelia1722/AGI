"""Steps 1-3 on one synthetic generator, CPU (+tiny GPU ridge), no LLM.

True rule classes
  TILE            tile_transform over dihedral variants        (inside H)
  LOCAL_POSITION  recolour the component at the top-left cell  (outside H)
  COMPOSE         tile 2x2 then swap colours 1<->2             (outside H)

Solver H = the v10/v11 seed fitter (tile pattern + region tree).

Measures
  S1  demo fit vs query identification, per true class
  S2  calibration of the v11 ridge confidence (AUROC, Brier, selective accuracy)
  S3  leave-one-demo-out: does a demo-fit program predict an unseen demo?
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cmn_sr_v10 as v10
import cmn_sr_v11 as v11

N = 2
TASKS_PER_CLASS = 120
SEED = 20251114


def bg_of(grid: np.ndarray) -> int:
    return int(np.bincount(grid.ravel(), minlength=10).argmax())


def variants(grid: np.ndarray) -> list[np.ndarray]:
    return [
        grid,
        *(np.rot90(grid, k) for k in (1, 2, 3)),
        grid[:, ::-1],
        grid[::-1, :],
        grid.T,
        grid.T[::-1, ::-1],
        np.full_like(grid, bg_of(grid)),
    ]


def render_tile(grid: np.ndarray, pattern: tuple[int, ...]) -> np.ndarray:
    tiles = variants(grid)
    rows = [
        np.concatenate([tiles[pattern[r * N + c]] for c in range(N)], axis=1)
        for r in range(N)
    ]
    return np.concatenate(rows, axis=0)


def top_left_component(grid: np.ndarray) -> np.ndarray:
    out = grid.copy()
    background = bg_of(grid)
    cells = [
        (int(r), int(c))
        for r, c in zip(*np.nonzero(grid != background))
    ]
    if not cells:
        return out
    start = min(cells)
    colour = int(grid[start])
    todo, seen = [start], {start}
    while todo:
        r, c = todo.pop()
        out[r, c] = 3
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < grid.shape[0]
                and 0 <= nc < grid.shape[1]
                and (nr, nc) not in seen
                and grid[nr, nc] == colour
            ):
                seen.add((nr, nc))
                todo.append((nr, nc))
    return out


def swap(grid: np.ndarray) -> np.ndarray:
    out = grid.copy()
    out[grid == 1] = 2
    out[grid == 2] = 1
    return out


def sample_input(rng: np.random.Generator, size: int) -> np.ndarray:
    density = float(rng.choice((0.12, 0.25, 0.45)))
    mask = rng.random((size, size)) < density
    return np.where(mask, rng.integers(1, 5, size=(size, size)), 0).astype(np.int64)


def true_output(cls: str, grid: np.ndarray, pattern: tuple[int, ...]) -> np.ndarray:
    if cls == "TILE":
        return render_tile(grid, pattern)
    if cls == "LOCAL_POSITION":
        return top_left_component(grid)
    return swap(render_tile(grid, pattern))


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


def fit(demos):
    ops = v10.learned_structures(demos)
    for op in ops:
        outs = [apply_op(op, x) for x, _ in demos]
        if all(o is not None and np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
            return op, outs
    return None, None


def same(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool(np.array_equal(a, b))


def auroc(scores, labels) -> float | None:
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def brier(scores, labels) -> float:
    return float(np.mean([(s - float(l)) ** 2 for s, l in zip(scores, labels)]))


def selective(scores, labels, coverage=0.4):
    order = np.argsort(scores)[::-1]
    keep = order[: max(1, int(len(order) * coverage))]
    return float(np.mean([labels[i] for i in keep]))


def main() -> None:
    rng = np.random.default_rng(SEED)
    pooled: list[dict] = []
    for cls in ("TILE", "LOCAL_POSITION", "COMPOSE"):
        rows = []
        for _ in range(TASKS_PER_CLASS):
            size = int(rng.choice((3, 4)))
            pattern = tuple(int(v) for v in rng.integers(0, 9, size=4))
            demos = []
            for _ in range(3):
                x = sample_input(rng, size)
                if cls == "COMPOSE":
                    x[0, 0], x[-1, -1] = 1, 2
                elif not x.any():
                    x[0, 0] = int(rng.integers(1, 5))
                demos.append((x, true_output(cls, x, pattern)))
            query = sample_input(rng, size)
            if cls == "COMPOSE":
                query[0, 0], query[-1, -1] = 1, 2
            elif not query.any():
                query[0, 0] = int(rng.integers(1, 5))
            target = true_output(cls, query, pattern)
            op, _ = fit(demos)
            row = {
                "fit": op is not None,
                "correct": False,
                "loo_fit": False,
                "loo_correct": False,
                "confidence": None,
            }
            if op is not None:
                pred = apply_op(op, query)
                row["correct"] = same(pred, target)
                try:
                    world = v11.WorldModelImagination(demos, "cuda")
                    if pred is not None:
                        row["confidence"] = world.confidence([query], [pred])
                except Exception:
                    row["confidence"] = None
            loo_op, _ = fit(demos[:-1])
            if loo_op is not None:
                row["loo_fit"] = True
                row["loo_correct"] = same(apply_op(loo_op, demos[-1][0]), demos[-1][1])
            rows.append(row)

        fitted = [r for r in rows if r["fit"]]
        confident = [r for r in fitted if r["confidence"] is not None]
        pooled.extend(confident)
        scores = [r["confidence"] for r in confident]
        labels = [bool(r["correct"]) for r in confident]
        print(
            f"\n### {cls}  n={len(rows)}  fit={len(fitted)/len(rows):.2f}  "
            f"loo_fit={sum(r['loo_fit'] for r in rows)/len(rows):.2f}"
        )
        print(
            json.dumps(
                {
                    "query_acc_given_fit": round(
                        sum(r["correct"] for r in fitted) / len(fitted), 3
                    )
                    if fitted
                    else None,
                    "loo_acc_given_fit": round(
                        sum(r["loo_correct"] for r in fitted) / len(fitted), 3
                    )
                    if fitted
                    else None,
                    "confidence_n": len(confident),
                    "auroc": round(auroc(scores, labels), 3) if auroc(scores, labels) is not None else None,
                    "brier": round(brier(scores, labels), 4) if confident else None,
                    "base_rate": round(float(np.mean(labels)), 3) if labels else None,
                    "selective_acc_at_40": round(selective(scores, labels), 3) if labels else None,
                }
            )
        )

    print("\n### pooled (all classes, fitted candidates only)")
    scores = [r["confidence"] for r in pooled]
    labels = [bool(r["correct"]) for r in pooled]
    base = float(np.mean(labels)) if labels else None
    print(
        json.dumps(
            {
                "n": len(pooled),
                "base_rate": round(base, 3) if base is not None else None,
                "auroc": round(auroc(scores, labels), 3)
                if auroc(scores, labels) is not None
                else None,
                "brier": round(brier(scores, labels), 4) if labels else None,
                "constant_brier": round(base * (1 - base), 4) if base is not None else None,
                "selective_acc_at_40": round(selective(scores, labels), 3)
                if labels
                else None,
                "mean_conf_correct": round(
                    float(np.mean([s for s, l in zip(scores, labels) if l])), 3
                )
                if any(labels)
                else None,
                "mean_conf_wrong": round(
                    float(np.mean([s for s, l in zip(scores, labels) if not l])), 3
                )
                if any(not l for l in labels)
                else None,
            }
        )
    )


if __name__ == "__main__":
    main()
