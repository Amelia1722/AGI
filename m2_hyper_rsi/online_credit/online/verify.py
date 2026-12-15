from __future__ import annotations
from statistics import mean
from dataclasses import asdict
from math import sqrt
from itertools import product
from meta import INIT, DEV, EVAL, DIRECTIONS, candidates, final
from experiment import FIT, TEST, original, offspring, panel, check
from source import OUT, HERE, SOURCE, Row, diagnostic
from rules import ROOTS, Rule, build
from runner import sha
from arena import load, digest
from induce import validate


def read(f: str) -> Row:
    d: Row = load(OUT / (f + ".json"))
    return d


def stage(name: str, seeds: list[int], codes: dict[str, str]) -> dict[str, Row]:
    check(read(name + "_code") == codes, "program")
    rows: list[Row] = load(OUT / (name + ".json"))
    g = {(r["arm"], r["pair"], r["task"]): r for r in rows}
    check(len(g) == len(rows) == 4 * len(codes) * len(seeds), "grid")
    result = {}
    for a, c in codes.items():
        data = []
        for s, t in product(seeds, range(4)):
            r = g[a, s, t]
            check(
                r["hash"] == digest(c.encode())
                and r["seed"] == s + 10000 * int(a == "restart"),
                "provenance",
            )
            check(0 < r["elapsed"] and r["gpu"] <= 9216, "budget")
            data.append(validate(r["evidence"]))
        score = [v.score for v in data]
        result[a] = dict(
            avg=mean(score),
            task=[mean(score[i::4]) for i in range(4)],
            seed=[mean(score[i : i + 4]) for i in range(0, len(score), 4)],
            feas=sum(v.feasible for v in data),
            score=score,
            seconds=sum(r["elapsed"] for r in rows if r["arm"] == a),
        )
    return result


def comparison(table: dict[str, Row], a: str, b: str) -> Row:
    x, y = table[a], table[b]
    d = [u - v for u, v in zip(x["task"], y["task"], strict=True)]
    wins = sum(u > v for u, v in zip(x["seed"], y["seed"], strict=True))
    diff = x["avg"] - y["avg"]
    return dict(
        diff=diff,
        tasks=d,
        wins=wins,
        passed=diff > 1 and min(d) >= -1 and wins >= 5 and x["feas"] >= y["feas"],
    )


def screen(table: dict[str, Row], winner: str) -> Row:
    tests = {n: comparison(table, winner, n) for n in table if n != winner}
    return dict(tests=tests, passed=all(r["passed"] for r in tests.values()))


def locked(name: str) -> None:
    for k, h in read(name)["locked"].items():
        check(sha(HERE / k) == h, "lock")


def diagnostics() -> Row:
    summary = {}
    for p in ["training", "transfer"]:
        for tag, code in [
            ("probe", diagnostic(p)),
            ("trajectory", build(p, Rule(True, True), trace=True)),
        ]:
            rows = load(OUT / (tag + "_" + p + ".json"))
            check([r["task"] for r in rows] == list(range(4)), "trace")
            for r in rows:
                check(
                    r["hash"] == digest(code.encode())
                    and r["seed"] == (873701 if tag == "probe" else 873703),
                    "trace identity",
                )
                v = r["counts"]
                if tag == "probe":
                    check(len(v) == 10 and sum(v[2:4]) == sum(v[4:6]), "counts")
                else:
                    check(
                        v[1] + v[2] == v[0] and len(v) == 6 + 6 * min(v[0], 5), "record"
                    )
            summary[tag + "_" + p] = [
                r["counts"][: 10 if tag == "probe" else 6] for r in rows
            ]
    return summary


def first() -> Row:
    locked("plan")
    check(read("plan")["source"] == sha(SOURCE), "source")
    rs = stage("roots", FIT, original())
    k = max(ROOTS, key=lambda a: rs[a]["avg"])
    rules = offspring(load(OUT / "roots.json"))
    check(
        read("birth")
        == dict(
            parent=k,
            roots=sha(OUT / "roots.json"),
            children={n: asdict(r) for n, r in rules.items()},
        ),
        "lineage",
    )
    cs = stage("children", FIT, {n: build("transfer", v) for n, v in rules.items()})
    w = max(cs, key=lambda a: cs[a]["avg"])
    check(
        read("pick") == dict(parent=k, winner=w, children=sha(OUT / "children.json")),
        "pick",
    )
    ts = stage("test", TEST, panel(rules[w], ROOTS[k]))
    return dict(
        roots=rs,
        children=cs,
        parent=k,
        child=w,
        table=ts,
        screen=screen(ts, "child"),
        f3_credit=comparison(ts, "f3", "off"),
        f3_restart=comparison(ts, "f3", "restart"),
    )


def second() -> Row:
    locked("meta_plan")
    w = INIT
    states = []
    for i, seeds in enumerate(DEV):
        label = "es" + str(i)
        stats = stage(label, seeds, candidates(w))
        d = [stats[f"{j}p"]["avg"] - stats[f"{j}m"]["avg"] for j in range(4)]
        # Orthogonal directions: normalized gradient = H^T d/(2 ||d||)
        norm = sqrt(sum(v * v for v in d))
        w = tuple(
            round(x + 0.175 * sum(a * b for a, b in zip(col, d, strict=True)) / norm, 8)
            for x, col in zip(w, zip(*DIRECTIONS), strict=True)
        )
        state = read(label + "_state")
        check(
            state == dict(weights=list(w), deltas=d, hash=sha(OUT / (label + ".json"))),
            "gradient",
        )
        states.append(state)
    table = stage("meta_test", EVAL, final(w))
    return dict(states=states, table=table, screen=screen(table, "learned"))


if __name__ == "__main__":
    print(diagnostics())
    f = first()
    for table in ["roots", "children", "table"]:
        print(table, {k: round(v["avg"], 3) for k, v in f[table].items()})
    print(f["screen"], f["f3_credit"], f["f3_restart"])
