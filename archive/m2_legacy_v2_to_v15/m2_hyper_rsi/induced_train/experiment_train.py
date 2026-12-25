from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
import random
from typing import Any
from induce import (
    Evidence,
    validate,
    choose,
    utility,
    compile_edit,
    genome,
    pool,
    features,
)

ROOT = Path("D:/AI/AGI")
sys.path.insert(0, str(ROOT / "m2_hyper_rsi/live_generators"))
from trial_m1 import Edit, render, freeze  # noqa: E402
from arena import Arena, save, load, digest  # noqa: E402

FIT = (2017, 2027)
CHECK = (2039, 2053, 2063, 2069, 2081)
ARMS = ("diverse", "induced")
Row = dict[str, Any]


def gpu() -> int:
    mb = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    )
    if mb > 9216:
        raise RuntimeError("VRAM")
    return mb


def run_one(task: int, seed: int, code: str) -> Row:
    a = Arena(ROOT, "azr")
    from r3e_evolve_retry1 import _eval_r3e_instance

    t = time.monotonic()
    r = _eval_r3e_instance(
        code, a.tasks[task], time_budget_sec=5.0, seed=seed, hard_timeout_sec=9.5
    )
    if not r["ok"]:
        raise RuntimeError(str(r)[:300])
    j = validate(r["judge"])
    return dict(
        task=task,
        seed=seed,
        elapsed=time.monotonic() - t,
        wall_ms=r["wall_ms"],
        evidence=asdict(j),
        code=digest(code.encode()),
    )


def corpus(out: Path) -> tuple[str, list[str]]:
    p = out / "prior"
    lock = load(p / "lock.json")
    if lock["fit"] != digest((p / "fit.json").read_bytes()) or lock["plan"] != digest(
        (p / "plan.json").read_bytes()
    ):
        raise ValueError("archive")
    base = Arena(ROOT, "azr").pool[-1]
    if digest(base.encode()) != load(p / "plan.json")["parent"]:
        raise ValueError("base")
    data = []
    for r in load(p / "fit.json"):
        code = render(base, Edit(**r["edit"]))
        if digest(code.encode()) != r["code"]:
            raise ValueError("prior code")
        data.append(genome(code))
    cs = pool(data)
    if cs[0] != genome(base):
        raise ValueError("parent")
    save(out / "library.json", [asdict(c) for c in cs])
    return base, [base] + [compile_edit(base, c) for c in cs[1:]]


def step0() -> None:
    a = Evidence(-40.0, 5, 3.0, False, 23.0)
    b = Evidence(10.0, 0, 0.0, True, 15.0)
    for old, new, key in [
        (a, a, "score"),
        (a, a, "violations"),
        (a, a, "violation_mag"),
        (b, b, "cost"),
    ]:
        row = asdict(new)
        row[key] += 1
        if utility(old, validate(row)) == utility(old, new):
            raise ValueError("unread " + key)
    for field in asdict(a):
        row = asdict(a)
        del row[field]
        try:
            validate(row)
        except KeyError:
            continue
        raise ValueError("missing field")
    x = [
        frozenset(["a"]),
        frozenset(["b"]),
        frozenset(["b", "q"]),
        frozenset(["a", "q"]),
    ]
    if choose(x, {0: 0.0, 1: 1.0}, True)[0] == choose(x, {0: 0.0, 1: -1.0}, True)[0]:
        raise ValueError("wiring")


def main(out: Path) -> None:
    step0()
    base, codes = corpus(out)
    x = [features(genome(z)) for z in codes]
    plan: Row = dict(
        source=digest((out / "prior/fit.json").read_bytes()),
        hashes=[digest(c.encode()) for c in codes],
        engine=[
            digest(f.read_bytes())
            for f in (Path(__file__), Path(__file__).with_name("induce.py"))
        ],
        arms=ARMS,
        fit=FIT,
        confirmation=CHECK,
        rounds=10,
        seconds=5.0,
        primary="paired mean independent Train4 gain over diverse and M1 > 1 point each. No task mean drop >1 vs M1, no feasibility loss. Require action change with real evidence. Never promote. Abort on crash, missing channel or VRAM. Roll back to unchanged parent.",
        budget="10 candidate rounds incl parent x 4 tasks x 2 seeds, confirm winner and parent x 4 tasks x 5 seeds, each arm. Matched wall cap and number.",
    )
    freeze(out, "plan", plan)
    print("pool", len(codes), flush=True)
    from r3e_evolve_retry1 import audit_genome_ast

    path = out / "runs.json"
    runs: list[Row] = load(path) if path.exists() else []
    start = time.monotonic()

    def measure(label: str, arm: str, index: int, seeds: tuple[int, ...]) -> list[Row]:
        code = codes[index]
        if not audit_genome_ast(code, max_lines=550)[0]:
            raise ValueError("ast")
        rows = []
        for seed in seeds:
            found = [
                r
                for r in runs
                if (r["phase"], r["arm"], r["idx"], r["seed"])
                == (label, arm, index, seed)
            ]
            if not found:
                usage = gpu()
                batch = [executor.submit(run_one, t, seed, code) for t in range(4)]
                found = [
                    dict(phase=label, arm=arm, idx=index, gpu=usage, **f.result())
                    for f in batch
                ]
                runs.extend(found)
                save(path, runs)
            if [r["task"] for r in found] != list(range(4)) or any(
                r["code"] != plan["hashes"][index] for r in found
            ):
                raise ValueError("resume")
            rows.extend(found)
        return rows

    history: dict[str, dict[int, float]] = {a: {} for a in ARMS}
    refs: dict[str, list[Row]] = {}
    trace: list[Row] = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        for epoch in range(10):
            arms = list(ARMS)
            random.Random(301 + epoch).shuffle(arms)
            for arm in arms:
                h = history[arm]
                i = 0
                masked = 0
                tree: dict[str, Any] = {}
                if h:
                    i, node = choose(x, h, arm == "induced")
                    tree = asdict(node)
                    masked = choose(x, {k: 0.0 for k in h}, arm == "induced")[0]
                rows = measure("fit", arm, i, FIT)
                if not epoch:
                    refs[arm] = rows
                gain = mean(
                    utility(Evidence(**a["evidence"]), Evidence(**b["evidence"]))
                    for a, b in zip(refs[arm], rows, strict=True)
                )
                h[i] = gain
                trace.append(
                    dict(
                        epoch=epoch,
                        arm=arm,
                        idx=i,
                        masked=masked,
                        gain=gain,
                        policy=tree,
                    )
                )
                save(out / "trace.json", trace)
            print(
                epoch,
                [(r["arm"], r["idx"], round(r["gain"], 3)) for r in trace[-2:]],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        winners = {arm: max(h, key=h.__getitem__) for arm, h in history.items()}
        freeze(
            out,
            "lock",
            dict(
                winners=winners,
                trace=digest((out / "trace.json").read_bytes()),
                plan=digest((out / "plan.json").read_bytes()),
            ),
        )
        print("locked", winners, flush=True)
        for s in CHECK:
            order = [(a, p) for a in ARMS for p in ("winner", "baseline")]
            random.Random(s).shuffle(order)
            for arm, phase in order:
                measure(phase, arm, winners[arm] if phase == "winner" else 0, (s,))
            print(
                "confirm", s, len(runs), round(time.monotonic() - start, 1), flush=True
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
