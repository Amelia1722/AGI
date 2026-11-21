"""Confirmatory test: does leave-one-demo-out accuracy separate rules
that are inside the fitter's hypothesis class from rules outside it?

Pre-registered before running
  classes      TILE (inside H) vs TOP_LEFT / BOTTOM_RIGHT / CENTER (outside H)
  n            300 per class, 3 demos + 1 query, grids 3x3 or 5x5
  primary      LOO(TILE) - LOO(out) >= 0.30 for every out class,
               95% bootstrap CI of the difference excludes 0
  secondary    query accuracy difference >= 0.30
  exclusion    held-out demo is trivial (input all background, or output == input)
  failure      any out class difference < 0.30, or any CI includes 0

CPU only. No LLM. No ARC data. No test outputs.
"""
from __future__ import annotations

import json

import numpy as np

import cmn_sr_v10 as v10
import cmn_sr_v11 as v11

N = 2
TASKS_PER_CLASS = 300
SEED = 20251115
BOOTSTRAP = 2000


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


def recolor_component(grid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    out = grid.copy()
    background = bg_of(grid)
    if grid[start] == background:
        return out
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


def anchor(cls: str, grid: np.ndarray) -> tuple[int, int] | None:
    background = bg_of(grid)
    cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(grid != background))]
    if not cells:
        return None
    if cls == "TOP_LEFT":
        return min(cells)
    if cls == "BOTTOM_RIGHT":
        return max(cells)
    h, w = grid.shape
    candidate = (h // 2, w // 2)
    return candidate if grid[candidate] != background else None


def true_output(cls: str, grid: np.ndarray, pattern: tuple[int, ...]) -> np.ndarray:
    if cls == "TILE":
        return render_tile(grid, pattern)
    start = anchor(cls, grid)
    return grid.copy() if start is None else recolor_component(grid, start)


def sample_input(rng: np.random.Generator, size: int) -> np.ndarray:
    density = float(rng.choice((0.15, 0.3, 0.5)))
    mask = rng.random((size, size)) < density
    grid = np.where(mask, rng.integers(1, 5, size=(size, size)), 0).astype(np.int64)
    if not grid.any():
        grid[0, 0] = int(rng.integers(1, 5))
    return grid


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


def trivial(x: np.ndarray, y: np.ndarray) -> bool:
    return len(np.unique(x)) == 1 or same(x, y)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_diff(a: list[float], b: list[float], rng: np.random.Generator):
    if not a or not b:
        return (float("nan"), float("nan"))
    arr_a, arr_b = np.asarray(a), np.asarray(b)
    draws = [
        float(
            rng.choice(arr_a, len(arr_a), replace=True).mean()
            - rng.choice(arr_b, len(arr_b), replace=True).mean()
        )
        for _ in range(BOOTSTRAP)
    ]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return (float(lo), float(hi))


def main() -> None:
    rng = np.random.default_rng(SEED)
    results: dict[str, dict[str, list[float]]] = {}
    for cls in ("TILE", "TOP_LEFT", "BOTTOM_RIGHT", "CENTER"):
        query_hits: list[float] = []
        loo_hits: list[float] = []
        loo_hits_nontrivial: list[float] = []
        for _ in range(TASKS_PER_CLASS):
            size = int(rng.choice((3, 5)))
            pattern = tuple(int(v) for v in rng.integers(0, 9, size=4))
            demos = []
            for _ in range(3):
                x = sample_input(rng, size)
                if cls == "CENTER":
                    x[size // 2, size // 2] = int(rng.integers(1, 5))
                demos.append((x, true_output(cls, x, pattern)))
            query = sample_input(rng, size)
            if cls == "CENTER":
                query[size // 2, size // 2] = int(rng.integers(1, 5))
            target = true_output(cls, query, pattern)
            op = fit(demos)
            if op is None:
                continue
            query_hits.append(1.0 if same(apply_op(op, query), target) else 0.0)
            loo_op = fit(demos[:-1])
            if loo_op is None:
                continue
            hit = 1.0 if same(apply_op(loo_op, demos[-1][0]), demos[-1][1]) else 0.0
            loo_hits.append(hit)
            if not trivial(demos[-1][0], demos[-1][1]):
                loo_hits_nontrivial.append(hit)
        results[cls] = {
            "query": query_hits,
            "loo": loo_hits,
            "loo_nontrivial": loo_hits_nontrivial,
        }
        lo, hi = wilson(int(sum(query_hits)), len(query_hits))
        line = (
            f"{cls:<13} fit_ok={len(query_hits):>3}  "
            f"query={np.mean(query_hits):.3f} [{lo:.2f},{hi:.2f}]"
        )
        if loo_hits:
            llo, lhi = wilson(int(sum(loo_hits)), len(loo_hits))
            line += f"  loo={np.mean(loo_hits):.3f} [{llo:.2f},{lhi:.2f}]"
        if loo_hits_nontrivial:
            nlo, nhi = wilson(
                int(sum(loo_hits_nontrivial)), len(loo_hits_nontrivial)
            )
            line += (
                f"  loo_nontrivial={np.mean(loo_hits_nontrivial):.3f}"
                f" [{nlo:.2f},{nhi:.2f}]"
            )
        print(line)

    print("\ndifference vs TILE (bootstrap 95% CI, 2000 draws)")
    base = results["TILE"]["loo"]
    for cls in ("TOP_LEFT", "BOTTOM_RIGHT", "CENTER"):
        lo, hi = bootstrap_diff(results[cls]["loo"], base, rng)
        print(
            json.dumps(
                {
                    "comparison": f"{cls} - TILE",
                    "loo_diff": round(
                        float(np.mean(results[cls]["loo"]) - np.mean(base)), 3
                    ),
                    "ci": [round(lo, 3), round(hi, 3)],
                    "passes_0.30_rule": bool(
                        float(np.mean(base) - np.mean(results[cls]["loo"])) >= 0.30
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
