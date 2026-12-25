"""Train-only CPU experiment. Example: python -B experiment.py --out NEW_DIR"""

from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, pvariance
from dataclasses import asdict
from typing import Any
import json
import random
import time
from arena import Arena, load, save, digest
from policy import Bank, History, Node, Policy, choose, synthesize


def plan(
    arm: str, policy: Policy, bank: Bank, h: History
) -> tuple[int, dict[str, object]]:
    root, y = h[0]
    if arm == "fixed":
        p = Policy(Node("gain"), "mean")
    elif arm == "hand":
        ids = [i for i in range(len(bank[0])) if i not in dict(h)]
        if len(h) == 1:
            i = max(
                ids,
                key=lambda k: (
                    pvariance(row[k] - row[root] for row in bank),
                    mean(row[k] - row[root] for row in bank),
                ),
            )
            return i, dict(method="variance")
        dist = [sum(abs(row[i] - row[root] - (s - y)) for i, s in h) for row in bank]
        near = [row for row, d in zip(bank, dist) if d == min(dist)]
        i = max(
            ids,
            key=lambda k: (
                mean(row[k] - row[root] for row in near),
                mean(row[k] - row[root] for row in bank),
            ),
        )
        return i, dict(method="nearest", distances=dist)
    elif arm in ("evolved", "masked"):
        p = policy
        if arm == "masked":
            h = tuple((i, y) for i, _ in h)
    else:
        raise ValueError(arm)
    decision = choose(p, bank, h)
    return decision.chosen, asdict(decision)


def source_bank(a: Arena, out: Path) -> Bank:
    f = out / "m2_source.json"
    rows: list[dict[str, Any]] = load(f) if f.exists() else []
    expected: list[tuple[int, int]] = []
    for t in range(4):
        order = list(range(16))
        random.Random(537 + t).shuffle(order)
        expected.extend((t, i) for i in order)
    pairs = {(r["task"], r["idx"]) for r in rows}
    if len(pairs) != len(rows) or not pairs.issubset(expected):
        raise ValueError("bad source rows")
    for r in rows:
        if r["seed"] != 113 or r["code_hash"] != digest(a.pool[r["idx"]].encode()):
            raise ValueError("bank mismatch")
    for t, i in expected:
        if (t, i) not in pairs:
            rows.append(a.run(t, i, 113))
            save(f, rows)
    lookup = {(r["task"], r["idx"]): float(r["score"]) for r in rows}
    return tuple(tuple(lookup[t, i] for i in range(16)) for t in range(4))


def compare(a: Arena, bank: Bank, p: Policy, out: Path, targets: range) -> None:
    log = out / (a.domain + "_runs.json")
    runs: list[dict[str, Any]] = load(log) if log.exists() else []
    cache = {(r["task"], r["idx"], r["seed"]): r for r in runs}
    if len(cache) != len(runs) or any(
        r["code_hash"] != digest(a.pool[r["idx"]].encode()) for r in runs
    ):
        raise ValueError("bad cache")

    def score(t: int, i: int, seed: int) -> float:
        key = t, i, seed
        if key not in cache:
            r = a.run(t, i, seed)
            runs.append(r)
            save(log, runs)
            cache[key] = r
        return float(cache[key]["score"])

    if a.domain == "symbolic":
        bank = tuple(
            tuple(score(t, i, 113) for i in range(len(a.pool))) for t in range(4)
        )
    arms = ["fixed", "hand", "evolved", "masked"]
    cases: list[dict[str, Any]] = []
    for t in targets:
        root = len(a.pool) - 1
        paths: dict[str, History] = {k: ((root, score(t, root, 137)),) for k in arms}
        trace = []
        for stage in range(2):
            order = arms.copy()
            random.Random(865 + t * 5 + stage).shuffle(order)
            for k in order:
                i, details = plan(k, p, bank, paths[k])
                if i in dict(paths[k]):
                    raise ValueError("duplicate probe")
                val = score(t, i, 137)
                trace.append(
                    dict(
                        arm=k,
                        step=stage,
                        observed=paths[k],
                        decision=i,
                        details=details,
                    )
                )
                paths[k] += ((i, val),)
        selected = {k: max(paths[k], key=lambda item: item[1])[0] for k in arms}
        selected["original"] = root
        selected["prefix"] = max(paths["evolved"][:2], key=lambda item: item[1])[0]
        final = {k: score(t, i, 151) for k, i in selected.items()}
        cases.append(
            dict(task=t, paths=paths, trace=trace, selected=selected, confirmed=final)
        )
        save(out / (a.domain + "_cases.json"), cases)
        print(a.domain, t, selected, final, flush=True)
    summary = {
        k: dict(
            confirmed=mean(c["confirmed"][k] for c in cases),
            deltas=[c["confirmed"][k] - c["confirmed"]["original"] for c in cases],
        )
        for k in cases[0]["confirmed"]
    }
    save(
        out / (a.domain + "_summary.json"),
        dict(
            stats=summary,
            runs=len(runs),
            elapsed=sum(r["elapsed"] for r in runs),
            budget_per_arm=3,
            seconds_per_probe=5,
            confirmation_seed=151,
            source=bank,
        ),
    )
    print(summary, flush=True)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/AI/AGI"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    bank = source_bank(Arena(args.root, "source"), out)
    start = time.monotonic()
    policy, trace = synthesize(bank)
    lock = dict(
        policy=asdict(policy),
        source_hash=digest((out / "m2_source.json").read_bytes()),
        policy_engine=digest(Path(__file__).with_name("policy.py").read_bytes()),
        controller=digest(Path(__file__).read_bytes()),
        arena=digest(Path(__file__).with_name("arena.py").read_bytes()),
    )
    if (out / "lock.json").exists() and load(out / "lock.json") != json.loads(
        json.dumps(lock)
    ):
        raise ValueError("changed policy or data: start a fresh directory")
    save(out / "lock.json", lock)
    save(out / "evolution.json", dict(trace=trace, elapsed=time.monotonic() - start))
    print(policy, trace[-1], flush=True)
    compare(Arena(args.root, "azr"), bank, policy, out, range(4))
    compare(Arena(args.root, "symbolic"), bank, policy, out, range(4, 8))


if __name__ == "__main__":
    main()
