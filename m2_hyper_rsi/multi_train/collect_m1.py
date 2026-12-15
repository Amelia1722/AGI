from __future__ import annotations
import sys
from pathlib import Path
from typing import Any
from random import Random
import time

ROOT = Path("D:/AI/AGI")
sys.path.insert(0, str(ROOT / "m2_hyper_rsi/graph_v2"))
from arena import Arena, load, save, digest  # noqa: E402


def collect(out: Path) -> None:
    a = Arena(ROOT, "azr")
    from r3e_evolve_retry1 import _eval_r3e_instance, audit_genome_ast

    ids = [digest(s.encode()) for s in a.pool]
    if ids != load(out / "design.json")["hashes"]:
        raise ValueError("candidate mismatch")
    for s in a.pool:
        if not audit_genome_ast(s, max_lines=550)[0]:
            raise ValueError("AST")
    plan = dict(
        ids=ids,
        train="Hard4 seed17",
        domain="AZR4 Train",
        seeds=[1013, 1031],
        seconds=0.65,
        timeout=5.15,
        arms=[
            "fixed",
            "disagreement",
            "sequential",
            "graph",
            "refute",
            "library",
            "evolve",
            "learned",
        ],
        budget="parent 15 plus 3 distinct observations. independent seed confirms visible best. paired masked observations for each arm.",
        primary="mean confirmed gain vs sequential and fixed on four Train tasks. Require both positive and positive masked delta with action change, no worst regression vs parent, diagnostic only. No promotion.",
        rollback="unchanged v_rsi_r1",
        source=digest((out / "matrix.json").read_bytes()),
    )
    planpath = out / "plan.json"
    if planpath.exists() and load(planpath) != plan:
        raise ValueError("plan")
    if not planpath.exists():
        save(planpath, plan)
    path = out / "measurements.json"
    rows: list[dict[str, Any]] = load(path) if path.exists() else []
    done = {(r["seed"], r["task"], r["idx"]) for r in rows}
    start = time.monotonic()
    for seed in (1013, 1031):
        for task in range(4):
            order = list(range(16))
            Random(seed + task).shuffle(order)
            for idx in order:
                if (seed, task, idx) in done:
                    continue
                code = a.pool[idx]
                begin = time.monotonic()
                result = _eval_r3e_instance(
                    code,
                    a.tasks[task],
                    time_budget_sec=0.65,
                    seed=seed,
                    hard_timeout_sec=5.15,
                )
                if not result["ok"]:
                    raise RuntimeError(str(result)[:500])
                j = result["judge"]
                rows.append(
                    dict(
                        seed=seed,
                        task=task,
                        idx=idx,
                        score=j["score"],
                        violations=j["violations"],
                        feasible=j["feasible"],
                        elapsed=time.monotonic() - begin,
                        code_hash=ids[idx],
                        wall_ms=result["wall_ms"],
                    )
                )
                save(path, rows)
            print(seed, task, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
