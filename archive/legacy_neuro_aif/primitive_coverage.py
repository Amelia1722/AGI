"""First generative program family for same-canvas ADD tasks.

Primitives (enumerated, demo-verified, test outputs only for scoring):
  fill_bbox   fill each object's bounding box
  connect     draw straight lines between same-colour cells
  extend      extend cells to the grid border
  mirror      reflect non-background content across an axis
  flood_fill  fill enclosed background regions

Combined with the existing v10/v11 seed programs for a union coverage figure.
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


def bg_of(grid: np.ndarray) -> int:
    return int(np.bincount(grid.ravel(), minlength=10).argmax())


_COMPONENT_CACHE: dict[tuple[tuple[int, ...], bytes], list[list[tuple[int, int]]]] = {}


def components(grid: np.ndarray) -> list[list[tuple[int, int]]]:
    key = (grid.shape, grid.tobytes())
    cached = _COMPONENT_CACHE.get(key)
    if cached is not None:
        return cached
    bg = bg_of(grid)
    h, w = grid.shape
    seen: set[tuple[int, int]] = set()
    result: list[list[tuple[int, int]]] = []
    for r, c in zip(*np.nonzero(grid != bg)):
        start = (int(r), int(c))
        if start in seen:
            continue
        stack, cells = [start], []
        seen.add(start)
        while stack:
            cr, cc = stack.pop()
            cells.append((cr, cc))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen and grid[nr, nc] != bg:
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        result.append(cells)
    _COMPONENT_CACHE[key] = result
    return result


def p_fill_bbox(grid: np.ndarray, selector: str, fill: int | None) -> np.ndarray:
    out = grid.copy()
    objects = components(grid)
    if not objects:
        return out
    if selector == "largest":
        objects = [max(objects, key=len)]
    elif selector.startswith("color"):
        colour = int(selector[5:])
        objects = [o for o in objects if int(grid[o[0]]) == colour]
    for cells in sorted(objects, key=len, reverse=True):
        rows = [r for r, _ in cells]
        cols = [c for _, c in cells]
        if fill is None:
            colours = [int(grid[r, c]) for r, c in cells]
            value = int(np.bincount(colours, minlength=10).argmax())
        else:
            value = fill
        out[min(rows) : max(rows) + 1, min(cols) : max(cols) + 1] = value
    return out


def p_connect(grid: np.ndarray, colour: int, axis: str, line: int | None) -> np.ndarray:
    out = grid.copy()
    positions = [(int(r), int(c)) for r, c in zip(*np.nonzero(grid == colour))][:40]
    value = colour if line is None else line
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            (r1, c1), (r2, c2) = positions[i], positions[j]
            if r1 == r2 and axis in ("h", "both"):
                out[r1, min(c1, c2) : max(c1, c2) + 1] = value
            if c1 == c2 and axis in ("v", "both"):
                out[min(r1, r2) : max(r1, r2) + 1, c1] = value
    return out


def p_extend(grid: np.ndarray, direction: str) -> np.ndarray:
    out = grid.copy()
    bg = bg_of(grid)
    for r, c in zip(*np.nonzero(grid != bg)):
        r, c = int(r), int(c)
        value = int(grid[r, c])
        if direction in ("up", "all"):
            out[:r, c] = value
        if direction in ("down", "all"):
            out[r + 1 :, c] = value
        if direction in ("left", "all"):
            out[r, :c] = value
        if direction in ("right", "all"):
            out[r, c + 1 :] = value
    return out


def p_mirror(grid: np.ndarray, axis: str, mode: str) -> np.ndarray:
    bg = bg_of(grid)
    out = grid.copy()
    if axis in ("v", "both"):
        flipped = out[:, ::-1]
        out = np.where(out == bg, flipped, out) if mode == "bg" else flipped
    if axis in ("h", "both"):
        flipped = out[::-1, :]
        out = np.where(out == bg, flipped, out) if mode == "bg" else flipped
    return out


def p_flood_fill(grid: np.ndarray, colour: int) -> np.ndarray:
    bg = bg_of(grid)
    if colour == bg:
        return grid.copy()
    h, w = grid.shape
    out = grid.copy()
    seen: set[tuple[int, int]] = set()
    for r in range(h):
        for c in range(w):
            if grid[r, c] != bg or (r, c) in seen:
                continue
            stack, region, touches = [(r, c)], [], False
            seen.add((r, c))
            while stack:
                cr, cc = stack.pop()
                region.append((cr, cc))
                if cr in (0, h - 1) or cc in (0, w - 1):
                    touches = True
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and (nr, nc) not in seen
                        and grid[nr, nc] == bg
                    ):
                        seen.add((nr, nc))
                        stack.append((nr, nc))
            if not touches:
                for cr, cc in region:
                    out[cr, cc] = colour
    return out


SELECTORS = ["all", "largest"] + [f"color{c}" for c in range(1, 10)]


def primitives():
    programs = []
    for selector in SELECTORS:
        for fill in [None] + list(range(10)):
            programs.append(
                (
                    "fill_bbox",
                    lambda g, s=selector, f=fill: p_fill_bbox(g, s, f),
                )
            )
    for colour in range(1, 10):
        for axis in ("h", "v", "both"):
            for line in (None, 0):
                programs.append(
                    (
                        "connect",
                        lambda g, c=colour, a=axis, l=line: p_connect(g, c, a, l),
                    )
                )
    for direction in ("up", "down", "left", "right", "all"):
        programs.append(
            ("extend", lambda g, d=direction: p_extend(g, d))
        )
    for axis in ("v", "h", "both"):
        for mode in ("bg", "all"):
            programs.append(
                ("mirror", lambda g, a=axis, m=mode: p_mirror(g, a, m))
            )
    for colour in range(1, 10):
        programs.append(("flood_fill", lambda g, c=colour: p_flood_fill(g, c)))
    return programs


def seed_programs(demos):
    result = []
    for op in v10.learned_structures(demos):
        if op.op == "tile_transforms":
            fy, fx, pattern = op.args
            result.append(
                (
                    "v10_tile",
                    lambda g, y=int(fy), x=int(fx), p=json.loads(str(pattern)): v11.tile_transform(
                        g, y, x, p
                    ),
                )
            )
        elif op.op == "region_classifier":
            tree = json.loads(str(op.args[0]))
            result.append(
                ("v10_region", lambda g, t=tree: v11.classify_regions(g, t))
            )
    return result


def same(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool(np.array_equal(a, b))


def safe(program, grid):
    try:
        return program(grid)
    except Exception:
        return None


def evaluate(paths):
    stats = {"tasks": 0, "seed_fit": 0, "prim_fit": 0, "union_fit": 0,
             "any_correct": 0, "first_correct": 0}
    families: dict[str, list[int]] = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        demos = [
            (np.asarray(p["input"], dtype=np.int64), np.asarray(p["output"], dtype=np.int64))
            for p in data["train"]
        ]
        tests = [
            (np.asarray(p["input"], dtype=np.int64), np.asarray(p["output"], dtype=np.int64))
            for p in data["test"]
        ]
        stats["tasks"] += 1
        seed = seed_programs(demos)
        prim = primitives()
        seed_fit = [p for p in seed if all(same(safe(p[1], x), y) for x, y in demos)]
        prim_fit = [p for p in prim if all(same(safe(p[1], x), y) for x, y in demos)]
        union = seed_fit + prim_fit
        stats["seed_fit"] += bool(seed_fit)
        stats["prim_fit"] += bool(prim_fit)
        stats["union_fit"] += bool(union)
        if union:
            correct = [
                all(same(safe(p[1], x), y) for x, y in tests) for p in union
            ]
            stats["any_correct"] += any(correct)
            stats["first_correct"] += bool(correct[0])
            family = union[0][0]
            families.setdefault(family, [0, 0])
            families[family][0] += 1
            families[family][1] += int(correct[0])
    return stats, families


def main() -> None:
    stats, families = evaluate(arc_shard.select(sorted((REV / "training").glob("*.json"))))
    print(json.dumps(stats))
    print("first-fit family -> tasks, first-program test correct")
    for name, (count, correct) in sorted(families.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:<12} {count:>3}  {correct:>3}")


if __name__ == "__main__":
    main()
