"""Read-only replay of frozen decisions and counterfactual policies."""

from __future__ import annotations
from collections import Counter
from statistics import mean
from typing import Any
import numpy as np
from learn import ARMS, FIT, TEST, grid, choose, fit, features
from collect import OUT, HERE, check, generate
from runner import sha
from arena import load, digest
from probe import instrument, LIMIT
from trial_m1 import freeze
from induce import validate

Row = dict[str, Any]
Grid = dict[tuple[int, int, str], Row]
Key = tuple[int, int]


def verify_model(g: Grid, m: Row) -> None:
    # Independent dual ridge identity, same row order.
    x = np.asarray([features(g[s, t, "first"]) for s in FIT for t in range(4)])
    y = np.asarray(
        [
            [g[s, t, a]["score"] - g[s, t, "first"]["score"] for a in ARMS]
            for s in FIT
            for t in range(4)
        ]
    ).clip(min=0)
    z = (x - x.mean(0)) / x.std(0).clip(min=1e-6)
    w = z.T @ np.linalg.solve(z @ z.T + 4 * np.eye(len(z)), y - y.mean(0))
    for actual, expected in [
        (m["mu"], x.mean(0)),
        (m["sd"], x.std(0).clip(min=1e-6)),
        (m["weights"], w),
        (m["bias"], y.mean(0)),
    ]:
        check(np.allclose(actual, expected, rtol=1e-10, atol=1e-10), "ridge")
    check(m["fixed"] == ARMS[int(np.argmax(y.mean(0)))], "fixed")


def compare(g: Grid, m: Row, q: Grid, p: dict[Key, str]) -> Row:
    keys = [(s, t) for s in TEST for t in range(4)]

    def diff(k: Key, a: str) -> float:
        return float(q[*k, a]["score"] - q[*k, "first"]["score"])

    def value(k: Key, a: str) -> float:
        return max(0.0, diff(k, a))

    def feasible(k: Key, a: str) -> float:
        return float(q[*k, a if diff(k, a) > 0 else "first"]["feasible"])

    loo = [fit(g, t) for t in range(4)]
    controls = {a: [a] * len(keys) for a in ["first", *ARMS]}
    binary = {}
    for f in (True, False):
        cases = [
            (s, t) for s in FIT for t in range(4) if g[s, t, "first"]["feasible"] == f
        ]
        binary[f] = max(
            ARMS,
            key=lambda a: mean(
                max(0.0, g[*k, a]["score"] - g[*k, "first"]["score"]) for k in cases
            ),
        )
    controls["binary"] = [binary[q[*k, "first"]["feasible"]] for k in keys]
    controls["fixed"] = controls[m["fixed"]]
    controls["learned"] = [p[k] for k in keys]
    controls["oracle"] = [max(ARMS, key=lambda a: diff(k, a)) for k in keys]
    controls["leave_task_out"] = [choose(loo[t], q[s, t, "first"]) for s, t in keys]
    controls["shift_task"] = [p[s, (t + 1) % 4] for s, t in keys]
    controls["shift_seed"] = [
        p[TEST[(TEST.index(s) + 1) % len(TEST)], t] for s, t in keys
    ]
    for i in range(4):
        controls["mask" + str(i)] = [choose(m, q[*k, "first"], i) for k in keys]
    info: dict[str, Row] = {}
    for name, actions in controls.items():
        raw = [diff(k, a) for k, a in zip(keys, actions, strict=True)]
        info[name] = dict(
            raw=mean(raw),
            wins=sum(x > 0 for x in raw),
            losses=sum(x < 0 for x in raw),
            gains=[max(x, 0.0) for x in raw],
            feasible=sum(feasible(k, a) for k, a in zip(keys, actions, strict=True)),
            changes=sum(a != p[k] for k, a in zip(keys, actions, strict=True)),
            choices=actions,
        )
    info["uniform"] = dict(
        gains=[mean(value(k, a) for a in ARMS) for k in keys],
        feasible=sum(mean(feasible(k, a) for a in ARMS) for k in keys),
    )
    for v in info.values():
        v["mean"] = mean(v["gains"])
        v["task"] = [mean(v["gains"][t::4]) for t in range(4)]
        v["seed"] = [mean(v["gains"][i : i + 4]) for i in range(0, len(keys), 4)]
    info["restart"] = {
        "mean": mean(
            max(0.0, q[v, t, "first"]["score"] - q[s, t, "first"]["score"])
            for s, t in keys
            for v in TEST
            if s != v
        )
    }
    tests = {}
    u = info["learned"]
    for a in ("archive", "fixed", "uniform"):
        c = info[a]
        margin = u["mean"] - c["mean"]
        floor = min(x - y for x, y in zip(u["task"], c["task"], strict=True))
        wins = sum(x > y for x, y in zip(u["seed"], c["seed"], strict=True))
        tests[a] = dict(
            margin=margin,
            worst=floor,
            wins=wins,
            passed=margin > 1
            and floor >= -1
            and wins >= 5
            and u["feasible"] >= c["feasible"],
        )
    return dict(
        first=mean(q[*k, "first"]["score"] for k in keys),
        counts=dict(Counter(p.values())),
        table=info,
        tests=tests,
        passed=all(v["passed"] for v in tests.values()),
    )


def replay() -> Row:
    proto = load(OUT / "protocol.json")
    for f, h in proto["locked"].items():
        check(sha(HERE / f) == h, "source")
    a, b = generate(False), generate(True)
    check(
        a == proto["training"]
        and b == proto["transfer"]
        and proto["fit"] == FIT
        and proto["test"] == TEST
        and not set(FIT) & set(TEST),
        "protocol",
    )
    smoke = load(OUT / "smoke.json")
    check(len(smoke) == 24, "smoke")
    spreads = {}
    for arm, code in [("wall", a["first"]), ("work", instrument(a["first"], LIMIT))]:
        spans = []
        for t in range(4):
            group = [r for r in smoke if r["arm"] == arm and r["task"] == t]
            check(
                [r["rep"] for r in group] == [0, 1, 2]
                and all(
                    r["hash"] == digest(code.encode()) and r["seed"] == 732401
                    for r in group
                ),
                "repeat",
            )
            scores = [validate(r["evidence"]).score for r in group]
            spans.append(max(scores) - min(scores))
        spreads[arm] = spans
    g = grid("fit", FIT, a)
    state = load(OUT / "model.json")
    check(state["fit"] == sha(OUT / "fit.json"), "fit")
    m = state["model"]
    verify_model(g, m)
    q = grid("anchor", TEST, {"first": b["first"]})
    locked = load(OUT / "picks.json")
    check(
        locked["model"] == sha(OUT / "model.json")
        and locked["anchor"] == sha(OUT / "anchor.json"),
        "picks",
    )
    p = {(s, t): choose(m, q[s, t, "first"]) for s in TEST for t in range(4)}
    check(
        locked["picks"] == [dict(seed=s, task=t, arm=v) for (s, t), v in p.items()],
        "decision",
    )
    q.update(grid("follow", TEST, {n: b[n] for n in ARMS}))
    results = compare(g, m, q, p)
    rows = [
        r
        for f in ("smoke", "fit", "anchor", "follow")
        for r in load(OUT / (f + ".json"))
    ]
    check(len(rows) == 304 and max(r["gpu"] for r in rows) <= 9216, "budget")
    return dict(
        stage="M2 paired conditional editing",
        rfc_version="Train diagnostic",
        invariants=dict(
            external_ai_calls=0,
            EvalLeakZero="empty",
            r2f_holdout_touched=False,
            peak_sampled_gpu=max(r["gpu"] for r in rows),
        ),
        all_emitted_prompts=[],
        go_nogo_judgment=dict(formal=False, screen=results["passed"]),
        spreads=spreads,
        fixed=m["fixed"],
        total=len(rows),
        worker_seconds=sum(r["elapsed"] for r in rows),
        results=results,
        files={f.name: sha(f) for f in OUT.glob("*.json") if f.name != "report.json"},
    )


if __name__ == "__main__":
    report = replay()
    freeze(OUT, "report", report)
    print(report["fixed"], report["results"]["tests"])
    for k, r in report["results"]["table"].items():
        print(
            k,
            round(r["mean"], 3),
            round(r.get("raw", 0), 3),
            r.get("changes"),
            r.get("wins"),
            r.get("losses"),
            r.get("feasible"),
        )
