from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import sys
import time
from statistics import mean
from typing import Any
from collect_m1 import ROOT
from arena import load, save, digest, Arena
from methods import Bank, Row, Hist, State, view, decide, fit, graph


def negative_checks() -> dict[str, bool]:
    bank = (tuple(map(float, range(16))),)
    a = view(bank, ((15, 0.0), (7, 1.0)))
    b = view(bank, ((15, 0.0), (7, -1.0)))
    dead = (("branch", 0, 1), ("sub", 1, 0))
    active = (("sub", 1, 0), ("branch", 0, 4))

    def changes(p: tuple[tuple[str, int, int], ...]) -> bool:
        return graph(a, p)[0] != graph(b, p)[0]

    return dict(
        dead_rejected=not changes(dead) and 4 not in graph(a, dead)[1],
        live_changes=changes(active),
        empty_memory=not view(bank, ((15, 0.0),)).hist[1:],
    )


def replay(
    arm: str, state: State, bank: Bank, visible: Row, mask: bool
) -> dict[str, Any]:
    h: Hist = ((15, visible[15]),)
    trace = []
    start = time.process_time_ns()
    for _ in range(3):
        inputs = tuple((i, visible[15] if mask else y) for i, y in h)
        i, read = decide(arm, state, view(bank, inputs))
        if i in dict(h):
            raise ValueError("duplicate")
        trace.append(dict(inputs=inputs, pick=i, read=read))
        h += ((i, visible[i]),)
    chosen = max(h, key=lambda x: x[1])[0]
    return dict(
        trace=trace,
        ids=list(dict(h)),
        selected=chosen,
        cpu_ms=(time.process_time_ns() - start) / 1e6,
    )


def run(out: Path) -> None:
    checks = negative_checks()
    if not all(checks.values()):
        raise ValueError("negative controls")
    plan = load(out / "plan.json")
    if digest((out / "matrix.json").read_bytes()) != plan["source"]:
        raise ValueError("source")
    src = [
        r for r in load(out / "matrix.json") if r["group"] == "hard" and r["seed"] == 17
    ]

    def matrix(rows: list[dict[str, Any]]) -> Bank:
        if len(rows) != 64 or any(
            r["code_hash"] != plan["ids"][r["idx"]] for r in rows
        ):
            raise ValueError("matrix")
        d = {(r["task"], r["idx"]): float(r["score"]) for r in rows}
        return tuple(tuple(d[t, i] for i in range(16)) for t in range(4))

    bank = matrix(src)
    start = time.monotonic()
    state, archive = fit(bank)
    saved = dict(
        policy=asdict(state),
        archive=archive,
        plan=digest((out / "plan.json").read_bytes()),
        methods=digest(Path(__file__).with_name("methods.py").read_bytes()),
        checks=checks,
    )
    lock = out / "policies.json"
    if lock.exists():
        import json

        if load(lock) != json.loads(json.dumps(saved)):
            raise ValueError("lock")
    else:
        save(lock, saved)
    print("fit seconds", time.monotonic() - start, state, flush=True)
    records = load(out / "measurements.json")
    observed, confirmed = [
        matrix([r for r in records if r["seed"] == s]) for s in plan["seeds"]
    ]
    cases = []
    for t, row in enumerate(observed):
        item = {}
        for arm in plan["arms"]:
            for mask in (False, True):
                r = replay(arm, state, bank, row, mask)
                item[arm + ("_off" if mask else "")] = r
        cases.append(item)
    save(out / "decisions.json", cases)
    # The selector has no target row argument. Confirmation is attached after all decisions.
    report = {}
    for arm in plan["arms"]:
        details = []
        for t, case in enumerate(cases):
            a, b = case[arm], case[arm + "_off"]
            v = confirmed[t]
            sel = a["selected"]
            found = max(v[i] for i in a["ids"])
            details.append(
                dict(
                    task=t,
                    selected=sel,
                    confirmed=v[sel],
                    gain=v[sel] - v[15],
                    vs_fixed=v[sel] - v[case["fixed"]["selected"]],
                    vs_sequential=v[sel] - v[case["sequential"]["selected"]],
                    masked_delta=v[sel] - v[b["selected"]],
                    changed=a["ids"] != b["ids"],
                    missed=max(v) - found,
                    selection_loss=found - v[sel],
                    cpu_ms=a["cpu_ms"],
                    budget_calls=len(a["ids"]) + 1,
                )
            )
        metrics = {
            k: mean(float(d[k]) for d in details)
            for k in details[0]
            if k not in ("task", "selected")
        }
        worst = min(d["gain"] for d in details)
        screen = (
            all(
                metrics[k] > 0
                for k in ("vs_fixed", "vs_sequential", "masked_delta", "changed")
            )
            and worst >= 0
        )
        report[arm] = dict(means=metrics, worst=worst, screen=screen, tasks=details)
        print(
            arm,
            *[
                round(metrics[k], 3)
                for k in (
                    "gain",
                    "vs_fixed",
                    "vs_sequential",
                    "masked_delta",
                    "changed",
                    "missed",
                    "selection_loss",
                )
            ],
            screen,
        )
    failures = []
    code = Arena(ROOT, "azr").pool
    for t, v in enumerate(confirmed):
        i = min(range(16), key=v.__getitem__)
        row = next(
            r for r in records if r["idx"] == i and r["task"] == t and r["seed"] == 1031
        )
        failures.append(
            dict(
                record=row,
                parent=v[15],
                best=max(v),
                exception=None,
                functions=[
                    (n, line.strip())
                    for n, line in enumerate(code[i].splitlines(), 1)
                    if any(
                        "def " + f + "(" in line
                        for f in load(out / "design.json")["keys"]
                    )
                ],
            )
        )
    save(
        out / "summary.json",
        dict(
            arms=report,
            failures=failures,
            checks=checks,
            formal_pass=False,
            unique_runs=len(records),
            elapsed=sum(r["elapsed"] for r in records),
            external_calls=0,
            prompts=0,
            scope="Train replay only. Shared measured grid. No formal OOD or live M1 evolution. CPU, budget per arm 4 observations plus 1 confirmation/task.",
            lock=digest(lock.read_bytes()),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
