from __future__ import annotations
from bench import ids, make, load, key, files, Row, verify_and_score, ALL, ROOT, EDITS
from methods import fit, METHODS
from judge import compare, metrics, decide, leaders
from continuous import STAGES, task, seq, P
from follow import register, FINAL
from select2 import stats, evaluate, pick, freeze
from collections import Counter
import json, sys
from pathlib import Path
import numpy as np


def show(name: str, d: Row) -> None:
    print(
        name,
        {
            k: round(x, 4) if isinstance(x, float) else x
            for k, x in d.items()
            if k != "choices"
        },
        flush=True,
    )


def continuous_results() -> Row:
    frozen = load("survivor")
    rows = [load(f"continuous_{i}") for i in seq("fresh")]

    def constant(m: str, n: int = 80) -> list[str]:
        return [m] * n

    chosen = frozen["winner"]
    global_arm = P[frozen["model"]["global_id"]]
    old = [pick(frozen["initial"], chosen, r["z"]) for r in rows]
    out = {
        m: stats(rows, constant(m), constant("parent"))
        for m in [*P, "repeat", "winner"]
    }
    out["vs_old"] = stats(rows, constant("winner"), old)
    out["vs_global"] = stats(rows, constant("winner"), constant(global_arm))
    for k in ("gaussian", "flat"):
        out[k] = stats(rows[:32], constant(k, 32), constant("parent", 32))
    for k, v in out.items():
        show(k, v)
    a = out["winner"]
    passed = a["eligible"] and a["lower"] > 0
    return dict(
        winner=chosen,
        result=out,
        g2=evaluate(frozen["model"], "fresh"),
        g1=evaluate(frozen["initial"], "fresh"),
        passed=passed,
    )


def learned() -> Row:
    reg = load("preregister")
    assert reg == register()
    rows = [load(f"learned_{i}") for i in FINAL]
    n = len(rows)
    base = ["original"] * n
    active = ["learned"] * n
    shared = ["original" if r["g2"] == "parent" else "learned" for r in rows]
    old = [
        "learned"
        if r["g1"] == r["g2"]
        else "original"
        if r["g1"] == "parent"
        else "old"
        for r in rows
    ]
    d = dict(
        direct=stats(rows, active, base),
        control=stats(rows, base, base),
        shared=stats(rows, shared, base),
        vs_previous=stats(rows, active, old),
    )
    for k, v in d.items():
        show(k, v)
    report = d["direct"]
    return dict(
        result=d,
        rule=reg["rule"],
        counts=dict(Counter(r["g2"] for r in rows)),
        changed=sum(r["g1"] != r["g2"] for r in rows),
        passed=report["eligible"] and report["lower"] > 0,
    )


def audit() -> Row:
    for x in [
        load("design")["src"],
        load("policies")["src"],
        load("judge"),
        load("continuous_plan"),
        load("survivor")["src"],
    ]:
        assert files(list(x)) == x
    assert key(fit()) == key(load("policies")["model"])
    assert key(freeze()) == key(load("survivor"))
    count = 0
    times = []
    overhead = []
    seen = set()
    warm = 0

    def check(q: Row, row: Row) -> None:
        nonlocal count, warm
        if "parts" in row:
            assert row["v"] == max(row["parts"], key=lambda p: p["v"]["score"])["v"]
            for p in row["parts"]:
                check(q, p)
            return
        count += 1
        assert verify_and_score(q, row["x"]) == row["v"]
        times.append(row["elapsed"])
        overhead.append(row["elapsed"] - row.get("budget", 1.5))
        for x in [row.get("before"), *row.get("stats", {}).values()]:
            if x is not None:
                assert verify_and_score(q, x)["valid_format"]
                warm += 1

    for file in sorted(ROOT.glob("*.json")):
        row = load(file.stem)
        if not isinstance(row, dict) or "arms" not in row:
            continue
        i = row["i"]
        q = make(i) if file.stem.startswith("trial_") else task(i)
        assert key(q) == row["q"] and key(q) not in seen
        seen.add(key(q))
        for m, arm in row["arms"].items():
            if m == "winner":
                f = load("survivor")
                assert arm["recipe"] == pick(f["model"], f["winner"], row["z"])
            if m == "learned":
                assert arm["recipe"] == row["g2"]
            check(q, arm)
    assert len(seen) == 432
    part1: Row = {}
    for stage in ["screen", "confirm"]:
        out = load(stage)
        raw = compare(
            [load(f"trial_{i}") for i in ids(stage)], load("policies")["model"]
        )
        assert key(raw) == key(dict(data=out["data"], choices=out["choices"]))
        assert key(metrics(raw)) == key(out["metrics"])
        part1[stage] = dict(metrics=out["metrics"], leaders=out["leaders"])
    assert leaders(part1["screen"]["metrics"]) == part1["screen"]["leaders"]
    assert (
        decide(part1["screen"]["leaders"], part1["confirm"]["metrics"])
        == part1["confirm"]["leaders"]
    )
    p2 = continuous_results()
    p3 = learned()
    return dict(
        stage="M2 competing hypotheses",
        rfc_version="Train only",
        total_wall_sec=sum(times),
        wall_definition="sum of concurrent solver calls; excludes post-processing and warmup",
        invariants=dict(external_api_calls=0, sealed_holdout_touched=False),
        all_emitted_prompts=[],
        go_nogo_judgment=dict(
            formal=False,
            adaptive_split=False,
            continuous=p2["passed"],
            routing=p3["passed"],
        ),
        instances=len(seen),
        verified=count,
        intermediates=warm,
        over_requested=sum(t > 0 for t in overhead),
        max_over_seconds=max(overhead),
        phase1=part1,
        phase2=p2,
        followup=p3,
    )


if __name__ == "__main__":
    r = audit()
    r["sha256"] = key(r)
    print(
        r["sha256"],
        r["verified"],
        r["intermediates"],
        r["total_wall_sec"],
        r["over_requested"],
        r["max_over_seconds"],
    )
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf-8") as fp:
            json.dump(r, fp, indent=2)
