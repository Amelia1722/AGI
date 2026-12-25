from __future__ import annotations
from pathlib import Path
from typing import Any
from statistics import mean
from dataclasses import asdict
import sys
from trial_m1 import ROOT, Edit, render, TEST
from arena import load, save, digest, Arena


def summarize(out: Path) -> None:
    a = Arena(ROOT, "azr")
    base = a.pool[-1]
    lock = load(out / "lock.json")
    for k in ("plan", "fit"):
        if lock[k] != digest((out / (k + ".json")).read_bytes()):
            raise ValueError(k)
    train = load(out / "fit.json")
    test = load(out / "confirm.json")
    winners = {"parent": Edit()} | {k: Edit(**d) for k, d in lock["winners"].items()}
    for r in train + test:
        if digest(render(base, Edit(**r["edit"])).encode()) != r["code"]:
            raise ValueError("hash")
    grid = {(r["code"], r["task"], r["seed"]): r for r in test}
    codes = {arm: digest(render(base, g).encode()) for arm, g in winners.items()}
    if (
        len(test) != len(grid)
        or len(grid) != 12 * len(set(codes.values()))
        or len(train) != 68
    ):
        raise ValueError("incomplete")
    report: dict[str, Any] = {}
    for arm, code in codes.items():
        cases = []
        for t in range(4):
            x = [grid[code, t, s] for s in TEST]
            y = [grid[codes["parent"], t, s] for s in TEST]
            deltas = [i["score"] - j["score"] for i, j in zip(x, y, strict=True)]
            cases.append(
                dict(
                    task=t,
                    deltas=deltas,
                    mean=mean(deltas),
                    scores=[r["score"] for r in x],
                    violations=[r["violations"] for r in x],
                    feasible=sum(r["feasible"] for r in x),
                )
            )
        screen = (
            min(c["mean"] for c in cases[2:]) > 0
            and min(c["mean"] for c in cases[:2]) >= -1
        )
        report[arm] = dict(
            code=code,
            cases=cases,
            hard=mean(c["mean"] for c in cases[2:]),
            screen=screen,
            edit=asdict(winners[arm]),
        )
        print(
            arm,
            [round(c["mean"], 3) for c in cases],
            screen,
            [c["violations"] for c in cases[2:]],
        )
    losses = sorted(
        [r for r in train if r["arm"] != "parent"], key=lambda r: r["score"]
    )
    failed: dict[str, Any] = {}
    for r in losses:
        if r["code"] in failed:
            continue
        lines = render(base, Edit(**r["edit"])).splitlines()
        failed[r["code"]] = dict(
            row=r,
            exception=None,
            edited=[
                (i, s)
                for i, s in enumerate(lines, 1)
                if "focus =" in s or "tabu[bi][ov]" in s or "k = ((" in s
            ],
        )
        if len(failed) == 3:
            break
    save(
        out / "analysis.json",
        dict(
            results=report,
            fit_trace=lock["trace"],
            failures=failed,
            unique_generated=len(set(r["code"] for r in train)) - 1,
            fit_runs=len(train),
            confirm_runs=len(test),
            seconds=[sum(r["elapsed"] for r in rows) for rows in [train, test]],
            external_calls=0,
            prompts=0,
            formal_pass=False,
            scope="AZR Train only. Fixed grammar designed by Codex. Common identity across arms shares confirmation. No unseen tasks or second-order claim.",
        ),
    )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
