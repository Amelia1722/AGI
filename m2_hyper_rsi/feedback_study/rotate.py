from __future__ import annotations
from iterative import SEEDS, load, trial, save, OUT, ProcessPoolExecutor
from graph import Plan


def permute(plan: Plan) -> Plan:
    states = sorted(plan)
    return {s: plan[states[(i + 1) % len(states)]] for i, s in enumerate(states)}


def run(pair: tuple[str, int]) -> None:
    d, s = pair
    name = f"next_{d}_{s}_rotate"
    if (OUT / (name + ".json")).exists():
        load(name)
        return
    save(name, trial(d, s, "rotate", permute(load("edits")["plans"]["edit2"])))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, [(d, s) for d in ("I", "E") for s in SEEDS]))
