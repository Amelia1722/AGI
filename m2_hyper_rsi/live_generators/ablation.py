"""Paired post-selection factorial ablation of the two edits. No candidate promotion."""

from __future__ import annotations
from pathlib import Path
import sys
import random
import time
from statistics import mean
from dataclasses import asdict
from typing import Any
from trial_m1 import ROOT, Edit, render, evaluate, freeze
from arena import Arena, load, save, digest


def contrast(values: list[float]) -> dict[str, float]:
    p, t, w, b = values
    return dict(
        tenure=t - p,
        order=w - p,
        both=b - p,
        interaction=b - t - w + p,
        extra_order=b - t,
        extra_tenure=b - w,
    )


def run(out: Path) -> None:
    a = Arena(ROOT, "azr")
    base = a.pool[-1]
    chosen = Edit(**load(out / "lock.json")["winners"]["expression"])
    if chosen.sample or not chosen.tenure or not chosen.weight:
        raise ValueError("two edits required")
    edits = [Edit(), Edit(tenure=chosen.tenure), Edit(weight=chosen.weight), chosen]
    names = ["parent", "tenure", "order", "both"]
    seeds = [1523, 1543, 1559]
    codes = [render(base, g) for g in edits]
    freeze(
        out,
        "ablation_plan",
        dict(
            names=names,
            seeds=seeds,
            tasks=[2, 3],
            budget=5.0,
            edits=[asdict(g) for g in edits],
            hashes=[digest(c.encode()) for c in codes],
            criterion="diagnostic only. Compare both to each isolated change; split by task. No pooling with selection or previous confirmation.",
        ),
    )
    if len(load(out / "confirm.json")) != 36:
        raise ValueError("wait for confirmation")
    path = out / "ablation_rows.json"
    rows: list[dict[str, Any]] = load(path) if path.exists() else []
    start = time.monotonic()
    for seed in seeds:
        for task in (2, 3):
            order = list(range(4))
            random.Random(seed + task).shuffle(order)
            for i in order:
                if any(
                    (r["task"], r["seed"], r["idx"]) == (task, seed, i) for r in rows
                ):
                    continue
                r = evaluate(a, codes[i], task, seed, 5.0)
                rows.append(dict(idx=i, name=names[i], **r))
                save(path, rows)
            print(seed, task, len(rows), round(time.monotonic() - start, 1), flush=True)
    grid = {(r["task"], r["seed"], r["idx"]): r for r in rows}
    if len(rows) != 24 or any(
        r["code"] != digest(codes[r["idx"]].encode()) for r in rows
    ):
        raise ValueError("ledger")
    cases = []
    for task in (2, 3):
        diffs = [contrast([grid[task, s, i]["score"] for i in range(4)]) for s in seeds]
        avg = {k: mean(d[k] for d in diffs) for k in diffs[0]}
        print(task, avg)
        cases.append(
            dict(
                task=task,
                changes=diffs,
                means=avg,
                violations={
                    names[i]: [grid[task, s, i]["violations"] for s in seeds]
                    for i in range(4)
                },
            )
        )
    save(
        out / "ablation.json",
        dict(cases=cases, elapsed=sum(r["elapsed"] for r in rows), runs=len(rows)),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
