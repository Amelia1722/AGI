from __future__ import annotations
import sys
import random
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "D:/AI/AGI/m2_hyper_rsi/graph_v2")
from arena import Arena, save, load, digest


def collect(out: Path, seed: int) -> None:
    arena = Arena(Path("D:/AI/AGI"), "symbolic")
    from r3i_proto_i2_train8 import evaluate_train8_world_with_trace

    path = out / f"symbolic_{seed}.json"
    records: list[dict[str, Any]] = load(path) if path.exists() else []
    ids = {(r["task"], r["idx"]) for r in records}
    if len(ids) != len(records) or any(
        r["seed"] != seed or r["code_hash"] != digest(arena.pool[r["idx"]].encode())
        for r in records
    ):
        raise ValueError("cache mismatch")
    for t, task in enumerate(arena.tasks):
        order = list(range(len(arena.pool)))
        random.Random(seed + t).shuffle(order)
        for i in order:
            if (t, i) in ids:
                continue
            start = time.monotonic()
            r = evaluate_train8_world_with_trace(
                arena.pool[i], task, seed=seed, time_budget_sec=5.0
            )
            if not r["ok"]:
                raise RuntimeError(str(r)[:450])
            j = r["judge"]
            cal = r["trace"]["calibration"]
            records.append(
                dict(
                    task=t,
                    idx=i,
                    seed=seed,
                    code_hash=digest(arena.pool[i].encode()),
                    score=float(j["score"]),
                    acc=float(j["top1_acc"]),
                    overconf=float(j["overconf_rate"]),
                    ece=float(cal["ece"]),
                    brier=float(cal["brier"]),
                    wall_ms=r["wall_ms"],
                    elapsed=time.monotonic() - start,
                )
            )
            save(path, records)
        print(seed, len(records), flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    seeds = (211, 223)
    plan = dict(
        seeds=seeds,
        split="Train8 symbolic, leave one pair of tasks out; fit only on 6 other Train rows from 211. 223 confirmation only.",
        budgets=[2, 3],
        seconds=5,
        arms=[
            "joint optimal fixed subset on support",
            "fixed similarity",
            "synthesized similarity",
            "synthesized without observation",
        ],
        metrics="confirmation mean; delta vs fixed and masked after removing largest win; log changed paths. Not a formal unseen test.",
        root=6,
    )
    save(folder / "plan.json", plan)
    for s in seeds:
        collect(folder, s)
