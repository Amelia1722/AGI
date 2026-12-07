"""Why does the seed fitter fail to cover ARC tasks?

Every task is classified by what the v10/v11 DSL can express:
  SAME    output shape == input shape            -> region classifier branch
  SCALED  output shape is an integer multiple    -> tile branch
  OTHER   anything else                          -> DSL cannot express it at all

Within SAME / SCALED we also compute the branch precondition:
  region_possible  every input colour region is monochrome in the output
  tile_possible    every output tile is a dihedral variant of the input

CPU only. No LLM. Test outputs are used only for the final fit check.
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
    pairs = [
        (np.asarray(p["input"], dtype=np.int64), np.asarray(p["output"], dtype=np.int64))
        for p in data["train"]
    ]
    return pairs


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


def fit(demos):
    for op in v10.learned_structures(demos):
        outs = [apply_op(op, x) for x, _ in demos]
        if all(o is not None and np.array_equal(o, y) for o, (_, y) in zip(outs, demos)):
            return op.op
    return None


def shape_class(demos) -> str:
    if all(a.shape == b.shape for a, b in demos):
        return "SAME"
    scaled = True
    for a, b in demos:
        if b.shape[0] % a.shape[0] or b.shape[1] % a.shape[1]:
            scaled = False
            break
    if scaled:
        ratios = {(b.shape[0] // a.shape[0], b.shape[1] // a.shape[1]) for a, b in demos}
        if len(ratios) == 1 and next(iter(ratios)) != (1, 1):
            return "SCALED"
    return "OTHER"


def region_possible(demos) -> bool:
    try:
        for a, b in demos:
            if a.shape != b.shape:
                return False
            for region in v10.color_regions(a):
                colours = {int(b[r, c]) for r, c in region.cells}
                if len(colours) != 1:
                    return False
    except Exception:
        return False
    return True


def tile_possible(demos) -> bool:
    try:
        ratios = {
            (b.shape[0] // a.shape[0], b.shape[1] // a.shape[1])
            for a, b in demos
            if b.shape[0] % a.shape[0] == 0 and b.shape[1] % a.shape[1] == 0
        }
        if len(ratios) != 1:
            return False
        fy, fx = next(iter(ratios))
        if not (1 <= fy <= 10 and 1 <= fx <= 10 and fy * fx > 1):
            return False
        for row in range(fy):
            for col in range(fx):
                possible = set(range(9))
                for a, b in demos:
                    variants = v10.dihedral(a) + [np.full_like(a, v10.background(a))]
                    h, w = a.shape
                    tile = b[row * h : (row + 1) * h, col * w : (col + 1) * w]
                    possible &= {
                        i for i, cand in enumerate(variants) if np.array_equal(cand, tile)
                    }
                if not possible:
                    return False
    except Exception:
        return False
    return True


def main() -> None:
    for split in ("training", "evaluation"):
        paths = sorted((REV / split).glob("*.json"))
        rows = []
        for path in paths:
            demos = load(path)
            cls = shape_class(demos)
            rows.append(
                {
                    "task": path.stem,
                    "shape": cls,
                    "region_possible": region_possible(demos) if cls == "SAME" else False,
                    "tile_possible": tile_possible(demos) if cls == "SCALED" else False,
                    "fit": fit(demos),
                }
            )
        print(f"\n### {split}  n={len(rows)}")
        print(f"{'shape':<8} {'n':>4} {'precond_ok':>10} {'fit':>4}  fit_by_branch")
        for shape in ("SAME", "SCALED", "OTHER"):
            part = [r for r in rows if r["shape"] == shape]
            if not part:
                continue
            pre = sum(
                (r["region_possible"] if shape == "SAME" else r["tile_possible"])
                for r in part
            )
            fits = sum(1 for r in part if r["fit"])
            by_branch: dict[str, int] = {}
            for r in part:
                if r["fit"]:
                    by_branch[r["fit"]] = by_branch.get(r["fit"], 0) + 1
            print(f"{shape:<8} {len(part):>4} {pre:>10} {fits:>4}  {by_branch}")
        pre_ok = [r for r in rows if r["region_possible"] or r["tile_possible"]]
        print(
            json.dumps(
                {
                    "fit_rate": round(sum(1 for r in rows if r["fit"]) / len(rows), 3),
                    "precondition_rate": round(len(pre_ok) / len(rows), 3),
                    "fit_given_precondition": round(
                        sum(1 for r in pre_ok if r["fit"]) / len(pre_ok), 3
                    )
                    if pre_ok
                    else None,
                }
            )
        )


if __name__ == "__main__":
    main()
