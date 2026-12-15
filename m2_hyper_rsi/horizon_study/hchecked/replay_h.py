from __future__ import annotations
from statistics import mean
from dataclasses import asdict
from typing import Any
import hashlib
import json
import random
import numpy as np
from baseline import HERE, OUT, OLD, REP, DEV, TRANSFER, replicate, check
from bridge import packet, PACK
from hmodel import learn, panel
from mechanism import source
from arena import load, digest
from runner import sha
from induce import validate

Row = dict[str, Any]


def read(name: str) -> Row:
    v: Row = load(OUT / (name + ".json"))
    return v


def rows(name: str) -> list[Row]:
    v: list[Row] = load(OUT / (name + ".json"))
    return v


def verify_gate() -> Row:
    original = HERE.parent / "horizon"
    reg = read("registration")
    ext = read("extension")
    for f, h in {**reg["locked"], **ext["locked"]}.items():
        check(sha(original / f) == h, "historical source")
    check(
        sha(OLD / "solvers.json") == reg["source"]
        and sha(PACK / "contracts.py") == ext["contract"],
        "archive",
    )
    check(
        reg["rep"] == REP
        and reg["dev"] == DEV
        and reg["transfer"] == TRANSFER
        and len(set(REP + DEV + TRANSFER + [s + 10000 for s in REP])) == 28,
        "split",
    )
    g = read("gate")
    check(g == learn() and sha(OUT / "gate.json") == ext["gate"], "fit")
    x = np.asarray([s["x"] for s in g["samples"]])
    y = np.asarray([s["delta"] for s in g["samples"]])
    z = (x - x.mean(0)) / x.std(0).clip(min=0.001)
    gram = z @ z.T
    out = gram @ np.linalg.solve(gram + 8 * np.eye(len(x)), y - y.mean()) + y.mean()
    check(
        bool(
            np.allclose(
                out, x @ np.asarray(g["coef"]) + g["intercept"], atol=1e-11, rtol=1e-11
            )
        ),
        "dual fit",
    )
    return dict(
        total=len(y),
        positive=int(sum(y > 0)),
        negative=int(sum(y < 0)),
        nonzero=int(sum(y != 0)),
        different=sum(s["short"] != s["long"] for s in g["samples"]),
        predicted_long=int(sum(out > 0)),
    )


def compare(a: Row, b: Row, minimum: int) -> Row:
    paired = [x - y for x, y in zip(a["seed"], b["seed"], strict=True)]
    t = [x - y for x, y in zip(a["task"], b["task"], strict=True)]
    wins = sum(x > 0 for x in paired)
    return dict(
        margin=mean(paired),
        wins=wins,
        task=t,
        seed=paired,
        leave_one_out=[mean(paired[:i] + paired[i + 1 :]) for i in range(len(paired))],
        passed=mean(paired) > 1
        and wins >= minimum
        and min(t) >= -1
        and a["feasible"] >= b["feasible"],
    )


def ledger(stage: str, src: dict[str, str], data: list[Row], seeds: list[int]) -> int:
    entries = rows(stage + "_ledger")
    last = "0" * 64
    i = 0
    for s in seeds:
        order = list(src)
        random.Random(s).shuffle(order)
        for name in order:
            group = [r for r in data if r["pair"] == s and r["arm"] == name]
            payload = asdict(packet(name + "/" + str(s), group, src[name]))
            raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            h = hashlib.sha256((last + "|" + raw).encode()).hexdigest()[:16]
            check(
                entries[i]
                == dict(
                    record_id=f"rec_{i:04d}_{h}",
                    prev_hash=last,
                    hash=h,
                    record=json.loads(raw),
                ),
                "ledger",
            )
            last = h
            i += 1
    check(len(entries) == i, "budget")
    return i


def stage_result(stage: str) -> Row:
    seeds = {"rep": REP, "dev": DEV, "transfer": TRANSFER}[stage]
    src = replicate() if stage == "rep" else panel(read("gate"), stage == "transfer")
    check(read(stage + "_code") == src, "render")
    data = rows(stage)
    g = {(r["arm"], r["pair"], r["task"]): r for r in data}
    check(len(g) == len(data) == len(seeds) * 4 * len(src), "grid")
    parts: dict[str, Row] = {}
    for k, c in src.items():
        scores = []
        feasible = 0
        for s in seeds:
            for t in range(4):
                r = g[k, s, t]
                check(
                    r["hash"] == digest(c.encode())
                    and r["seed"] == s + 10000 * int(k == "restart")
                    and r["gpu"] <= 9216,
                    "identity",
                )
                v = validate(r["evidence"])
                scores.append(v.score)
                feasible += int(v.feasible)
        parts[k] = dict(
            avg=mean(scores),
            task=[mean(scores[i::4]) for i in range(4)],
            seed=[mean(scores[i : i + 4]) for i in range(0, len(scores), 4)],
            feasible=feasible,
            seconds=sum(r["elapsed"] for r in data if r["arm"] == k),
        )
    key = "short" if stage == "rep" else "adaptive"
    tests = {
        k: compare(parts[key], v, 6 if stage == "rep" else 5)
        for k, v in parts.items()
        if k != key
    }
    contrasts = (
        {}
        if stage == "rep"
        else {
            a + "-" + b: compare(parts[a], parts[b], 5)
            for a, b in [
                ("decay", "stale"),
                ("gate", "short"),
                ("decay", "short"),
                ("short", "uniform"),
            ]
        }
    )
    return dict(
        arms=parts,
        tests=tests,
        contrasts=contrasts,
        passed=all(v["passed"] for v in tests.values()),
        ledger=0 if stage == "rep" else ledger(stage, src, data, seeds),
    )


def routes() -> Row:
    data = rows("routes")
    check(len(data) == 32, "diagnostic")
    summary: Row = {}
    for st in ["dev", "transfer"]:
        summary[st] = {}
        for a in ["stale", "decay", "gate", "adaptive"]:
            rs = [r for r in data if r["stage"] == st and r["arm"] == a]
            check([r["task"] for r in rs] == [0, 1, 2, 3], "trace grid")
            h = digest(source(st, a).encode())
            for r in rs:
                c = r["counts"]
                check(
                    r["hash"] == h
                    and r["seed"] == 974003
                    and len(c) == 9
                    and sum(c[:2]) == sum(c[2:6]) >= max(c[6:]),
                    "trace",
                )
            summary[st][a] = [
                sum(col) for col in zip(*(r["counts"] for r in rs), strict=True)
            ]
    return summary


if __name__ == "__main__":
    print(verify_gate())
    for stage in ["rep", "dev", "transfer"]:
        r = stage_result(stage)
        print(stage, r["passed"], r["ledger"])
        for k, v in r["arms"].items():
            print(
                k,
                round(v["avg"], 4),
                v["feasible"],
                round(v["seconds"], 2),
                [round(t, 2) for t in v["task"]],
            )
        for k, v in {**r["tests"], **r["contrasts"]}.items():
            print(k, round(v["margin"], 4), v["wins"], round(min(v["task"]), 3))
