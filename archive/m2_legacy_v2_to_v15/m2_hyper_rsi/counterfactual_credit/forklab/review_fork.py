from __future__ import annotations
from statistics import mean
from collections import Counter
from itertools import product
import numpy as np
from policy import panel, predict, features, gains, usable
from dataset import FIT, TEST, CHECK, OFFSETS
from forks import OUT, HERE, check, generate, Row
from branch_driver import generate as other

from runner import sha
from arena import load, digest
from induce import validate
from route import code


def read(name: str) -> Row:
    r: Row = load(OUT / (name + ".json"))
    return r


def rows(name: str) -> list[Row]:
    r: list[Row] = load(OUT / (name + ".json"))
    return r


def verify_data(name: str, seeds: list[int], offsets: list[int]) -> list[Row]:
    data = rows(name)
    index = {(r["seed"], r["task"], r["offset"]): r for r in data}
    check(len(index) == len(data) == 4 * len(seeds) * len(offsets), "grid")
    for off in offsets:
        c = (
            other("training", off)
            if name == "validation"
            else generate(
                "transfer", off, (3, 2, 1, 0) if name == "smoke1" else (0, 1, 2, 3)
            )
        )
        for s, t in product(seeds, range(4)):
            r = index[s, t, off]
            v = r["counts"]
            check(r["hash"] == digest(c.encode()), "hash")
            if v == [0]:
                continue
            check(
                len(v) == 24 and v[0] == 1 and v[4] == off + 1 and v[1] >= v[2],
                "header",
            )
            for j in range(8, 24, 4):
                a, b, cost, d = v[j : j + 4]
                check(v[2] >= b >= d and a >= b and cost >= d, "minimum")
    return data


def model_check(values: list[list[int]], m: Row, h: int) -> None:
    x = np.array([features(v) for v in values])
    z = (x - x.mean(0)) / x.std(0).clip(min=0.001)
    y = np.array([gains(v, h) for v in values])
    # Dual ridge prediction via Gram matrix, independent of the production solve.
    gram = z @ z.T
    predicted = y.mean(0) + gram @ np.linalg.solve(
        gram + 8 * np.eye(len(y)), y - y.mean(0)
    )
    check(
        bool(
            np.allclose(
                predicted, [predict(m, v) for v in values], atol=1e-10, rtol=1e-10
            )
        ),
        "ridge",
    )
    check(int(np.argmax(y.mean(0))) == m["fixed"], "fixed")


def best(v: list[float]) -> int:
    return max(range(4), key=lambda i: v[i])


def summarize(q: list[Row], m: Row) -> Row:
    items = [r for r in q if r["counts"][0] and r["counts"][1] > 0]
    vals = [r["counts"] for r in items]
    picks = {k: [best(predict(m[k], v)) for v in vals] for k in ["short", "long"]}
    picks["fixed"] = [m["long"]["fixed"]] * len(vals)
    report: Row = dict(
        n=len(vals),
        by_task=dict(Counter(str(r["task"]) for r in items)),
        actions={k: dict(Counter(map(str, v))) for k, v in picks.items()},
    )
    for h in [8, 32]:
        mat = [gains(v, h) for v in vals]
        effect = [mean(y[i] for y in mat) for i in range(4)]
        stats = {
            k: mean(y[i] for y, i in zip(mat, p, strict=True)) for k, p in picks.items()
        }
        report[str(h)] = dict(
            **stats,
            each=effect,
            oracle=mean(map(max, mat)),
            uniform=mean(effect),
            informative=sum(max(y) > min(y) for y in mat),
            rank=(effect[2] + effect[3] - effect[0] - effect[1]) / 2,
            tenure=(effect[1] + effect[3] - effect[0] - effect[2]) / 2,
            interaction=effect[3] - effect[2] - effect[1] + effect[0],
        )
    report["disjoint_optima"] = sum(
        not any(
            a == max(gains(v, 8)) and b == max(gains(v, 32))
            for a, b in zip(gains(v, 8), gains(v, 32), strict=True)
        )
        for v in vals
    )
    report["changes"] = sum(
        i != j for i, j in zip(picks["short"], picks["long"], strict=True)
    )
    return report


def offline() -> Row:
    plan = read("design")
    check(
        plan["fit"] == FIT
        and plan["test"] == TEST
        and plan["check"] == CHECK
        and plan["offsets"] == OFFSETS,
        "plan",
    )
    check(len(set(FIT + TEST + CHECK)) == len(FIT + TEST + CHECK), "seeds")
    m = read("learner")
    for f, h in {
        **plan["sources"],
        **m["files"],
        "branch_driver.py": read("compat")["driver"],
    }.items():
        check(sha(HERE / f) == h, "file")
    a, b = [verify_data("smoke" + str(i), [917001], [0, 32, 128]) for i in range(2)]
    for x, y in zip(a, b, strict=True):
        v = y["counts"]
        check(
            x["counts"] == v[:8] + [z for j in (20, 16, 12, 8) for z in v[j : j + 4]],
            "order",
        )
    fit = verify_data("fit", FIT, OFFSETS)
    check(m["fit"] == sha(OUT / "fit.json"), "training hash")
    for h, k in [(8, "short"), (32, "long")]:
        model_check(usable(fit), m[k], h)
    valid = verify_data("validation", CHECK, OFFSETS)
    return dict(
        smoke=len(usable(a)), fit=summarize(fit, m), validation=summarize(valid, m)
    )


def live() -> Row:
    m = read("learner")
    solvers = panel(m["short"], m["long"])
    check(solvers == read("solvers") == read("test_code"), "code")
    data = rows("test")
    index = {(r["arm"], r["pair"], r["task"]): r for r in data}
    check(len(data) == len(index) == 4 * len(TEST) * len(solvers), "coverage")
    table: dict[str, Row] = {}
    for arm, src in solvers.items():
        values = []
        for s, t in product(TEST, range(4)):
            r = index[arm, s, t]
            check(
                r["hash"] == digest(src.encode())
                and r["seed"] == s + 10000 * int(arm == "restart"),
                "identity",
            )
            values.append(validate(r["evidence"]))
        scores = [v.score for v in values]
        table[arm] = dict(
            mean=mean(scores),
            seed=[mean(scores[i : i + 4]) for i in range(0, len(scores), 4)],
            task=[mean(scores[i::4]) for i in range(4)],
            feasible=sum(v.feasible for v in values),
            seconds=sum(r["elapsed"] for r in data if r["arm"] == arm),
        )
    tests = {}
    a = table["online"]
    for k, r in table.items():
        if k == "online":
            continue
        diff = a["mean"] - r["mean"]
        delta = [x - y for x, y in zip(a["task"], r["task"], strict=True)]
        wins = sum(x > y for x, y in zip(a["seed"], r["seed"], strict=True))
        tests[k] = dict(
            diff=diff,
            tasks=delta,
            wins=wins,
            passed=diff > 1
            and min(delta) >= -1
            and wins >= 5
            and a["feasible"] >= r["feasible"],
        )
    return dict(
        table=table, tests=tests, passed=all(v["passed"] for v in tests.values())
    )


def route() -> list[list[int]]:
    result = []
    rs = rows("route")
    check([r["task"] for r in rs] == [0, 1, 2, 3], "route")
    for r in rs:
        v = r["counts"]
        check(
            r["hash"] == digest(code().encode())
            and r["seed"] == 921013
            and len(v) == 10
            and sum(v[:4]) == sum(v[4:8]) >= max(v[8:]),
            "route identity",
        )
        result.append(v)
    return result


if __name__ == "__main__":
    print(offline())
