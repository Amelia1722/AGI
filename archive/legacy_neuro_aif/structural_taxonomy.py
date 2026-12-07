"""Classify same-shape ARC tasks by what changes between input and output.

  IN_PLACE          the non-background mask is unchanged (recolour only)
  OBJECT_TRANSLATED connected components keep their shape (moved / duplicated)
  STRUCTURAL        the mask itself changes (draw, fill, erase, connect, split)
  MIXED             different demo pairs belong to different classes

Also reports how many tasks in each class satisfy the v10 region precondition.
CPU only. No LLM.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cmn_sr_v10 as v10

import arc_shard

ROOT = arc_shard.root()
CACHE = arc_shard.cache_dir()
REV = arc_shard.revision()


def load(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        (np.asarray(p["input"], dtype=np.int64), np.asarray(p["output"], dtype=np.int64))
        for p in data["train"]
    ]


def components_any(grid: np.ndarray) -> list[list[tuple[int, int]]]:
    bg = v10.background(grid)
    h, w = grid.shape
    seen: set[tuple[int, int]] = set()
    comps: list[list[tuple[int, int]]] = []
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
                if (
                    0 <= nr < h
                    and 0 <= nc < w
                    and (nr, nc) not in seen
                    and grid[nr, nc] != bg
                ):
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        comps.append(cells)
    return comps


def shape_multiset(grid: np.ndarray) -> list[tuple[tuple[int, int], ...]]:
    result = []
    for cells in components_any(grid):
        rs = [r for r, _ in cells]
        cs = [c for _, c in cells]
        r0, c0 = min(rs), min(cs)
        result.append(tuple(sorted((r - r0, c - c0) for r, c in cells)))
    return sorted(result)


def classify(pairs) -> str:
    labels = set()
    for a, b in pairs:
        if a.shape != b.shape:
            return "NOT_SAME"
        mask_equal = np.array_equal(a != v10.background(a), b != v10.background(b))
        if mask_equal:
            labels.add("IN_PLACE")
        elif shape_multiset(a) == shape_multiset(b):
            labels.add("OBJECT_TRANSLATED")
        else:
            labels.add("STRUCTURAL")
    return labels.pop() if len(labels) == 1 else "MIXED"


def region_possible(pairs) -> bool:
    try:
        for a, b in pairs:
            for region in v10.color_regions(a):
                colours = {int(b[r, c]) for r, c in region.cells}
                if len(colours) != 1:
                    return False
    except Exception:
        return False
    return True


def main() -> None:
    for split in ("training", "evaluation"):
        rows = []
        for path in sorted((REV / split).glob("*.json")):
            pairs = load(path)
            if any(a.shape != b.shape for a, b in pairs):
                continue
            rows.append(
                {
                    "task": path.stem,
                    "class": classify(pairs),
                    "region": region_possible(pairs),
                }
            )
        print(f"\n### {split} same-shape tasks n={len(rows)}")
        print(f"{'class':<18} {'n':>4} {'share':>7} {'region_ok':>10}")
        for label in ("IN_PLACE", "OBJECT_TRANSLATED", "STRUCTURAL", "MIXED"):
            part = [r for r in rows if r["class"] == label]
            if not part:
                continue
            print(
                f"{label:<18} {len(part):>4} {len(part)/len(rows):>7.2f} "
                f"{sum(r['region'] for r in part):>10}"
            )


if __name__ == "__main__":
    main()
