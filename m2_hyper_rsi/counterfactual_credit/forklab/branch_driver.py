from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "forkdata"
sys.path.insert(0, str(HERE.parent / "online"))
from source import base
from rules import compact
from interface import once
from probe import batch, persist, ROOT
from arena import load, digest, Arena
from runner import sha
from experiment_train import gpu
from trial_m1 import freeze

Row = dict[str, Any]


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def split(c: str) -> str:
    return once(
        c,
        "if mode == 0 else max(2, int(len(scan)",
        "if duration == 0 else max(2, int(len(scan)",
    )


MODE = "            mode = max(range(2),key=lambda j: credit[j]/uses[j]+(step**0.5)/uses[j]) if repair else 0"


def generate(parent: str, offset: int, order: tuple[int, ...] = (0, 1, 2, 3)) -> str:
    c = split(base(parent))
    if parent == "training":
        c = once(
            c,
            "        prev_c = cur_cost\n        if time.perf_counter() < t_end: run_tabu",
            "        if time.perf_counter() < t_end: run_tabu",
        )
    c = once(
        c,
        "def solve(problem: dict, time_budget_sec: float, seed: int) -> list[int]:",
        "def branch(problem, time_budget_sec, seed, action, record):",
    )
    c = once(
        c,
        "    def run_tabu(",
        """    states = []
    def run_tabu(""",
    )
    c = once(
        c,
        MODE,
        MODE
        + f"""
            duration = mode
            if repair and step == {offset + 1}:
                states.append((tuple(x),tuple(tuple(r) for r in tabu),rng.getstate(),tuple(traj_x),traj_key,cur_cost,cur_viol,best_viol,stag,tuple(credit),tuple(uses),tuple(neq_w),tuple(le_w),tuple(ad_w)))
                record.extend([round(cur_viol*10000),round(traj_key[0]*10000),stag,step,uses[1],round(sum(credit)*10000)+1000000000,int(fast_neq)])
            if repair and step > {offset}:
                mode, duration = (action//2,action%2) if step <= {offset + 8} else (0,0)""",
    )
    c = once(
        c,
        "            if cur_viol <= 1e-9:\n                check_best(); fs += 1;",
        f"""            if repair and step in ({offset + 8},{offset + 32}):
                record.extend([round(cur_viol*10000),round(traj_key[0]*10000)])
                if step == {offset + 32}: return
            if cur_viol <= 1e-9:
                check_best(); fs += 1;""",
    )
    c = once(
        c,
        "        if repair:\n            for arr in",
        """        if repair and states:
            while len(record)<11: record.extend([round(cur_viol*10000),round(traj_key[0]*10000)])
        if repair:
            for arr in""",
    )
    c = once(
        c,
        "        if restarts == 0:",
        "        if restarts > 0: break\n        if restarts == 0:",
    )
    marker = "            run_tabu(max(1600, 25 * n) if best_viol > 0.0 else max(160, 4 * n), True)"
    c = once(c, marker, marker + "\n            return states")
    c = once(
        c,
        "        if time.perf_counter() < t_end: greedy_polish()\n        if cur_viol <= 1e-9: add_elite(cur_cost, x)\n        if time.perf_counter() < t_end: run_tabu",
        "        return states\n        if cur_viol <= 1e-9: add_elite(cur_cost, x)\n        if time.perf_counter() < t_end: run_tabu",
    )
    c = (
        c[: c.index("        return states\n        if cur_viol <= 1e-9: add_elite")]
        + f"""        return states
    return states
def solve(problem, time_budget_sec, seed):
    snapshots, logs = [], []
    for action in {order}:
        data = []
        snapshots.append(branch(problem,time_budget_sec,seed,action,data))
        logs.append(data)
    if any(v!=snapshots[0] for v in snapshots): raise ValueError("divergent prefix")
    if not snapshots[0]: raise ValueError("TRACE=[0]")
    raise ValueError("TRACE=" + str([1]+logs[0][:7]+[v for a in logs for v in a[7:]]))
"""
    )
    return compact(c)


def collect(
    parent: str, seeds: list[int], offsets: list[int], name: str, reverse: bool = False
) -> list[Row]:
    file = OUT / (name + ".json")
    rows: list[Row] = load(file) if file.exists() else []
    Arena(ROOT, "azr")
    from r3e_evolve_retry1 import audit_genome_ast

    with ProcessPoolExecutor(max_workers=4) as ex:
        for off in offsets:
            c = generate(parent, off, (3, 2, 1, 0) if reverse else (0, 1, 2, 3))
            check(audit_genome_ast(c, max_lines=550)[0], "AST")
            for seed in seeds:
                got = [r for r in rows if r["seed"] == seed and r["offset"] == off]
                if not got:
                    mb = gpu()
                    check(mb <= 9216, "gpu")
                    got = [
                        dict(offset=off, gpu=mb, **r) for r in batch(ex, seed, c, True)
                    ]
                    rows.extend(got)
                    persist(file, rows)
                check([r["task"] for r in got] == list(range(4)), "coverage")
                for r in got:
                    check(
                        r["hash"] == digest(c.encode())
                        and (r["counts"] == [0] or len(r["counts"]) == 24),
                        "format",
                    )
            print(
                name, off, len(rows), sum(r["counts"] != [0] for r in rows), flush=True
            )
    return rows


if __name__ == "__main__":
    from dataset import CHECK, OFFSETS

    freeze(
        OUT,
        "compat",
        dict(
            driver=sha(HERE / "branch_driver.py"),
            note="Remove extra prev_c assignment from discarded post-repair suffix of second parent only. Model frozen.",
        ),
    )
    collect("training", CHECK, OFFSETS, "validation")
