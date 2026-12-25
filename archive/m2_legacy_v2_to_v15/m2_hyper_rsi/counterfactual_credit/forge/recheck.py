from __future__ import annotations
import sys
import json
from statistics import mean
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import importlib
from runner import hashed, sha, data, screen
from interface import Trial, Editor
from arena import load, digest
from probe import persist
from induce import validate

Row = dict[str, Any]


def redact(t: Trial, field: str) -> Trial:
    zeros = (0.0,) * 8
    if field == "gains":
        return replace(t, gains=zeros)
    if field == "counts":
        return replace(t, counts=zeros)
    return replace(t, magnitudes=zeros)


def check(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def verify(out: Path, name: str, alt: bool) -> Row:
    folder = out / (("transfer_" if alt else "train_") + name)
    init = load(folder / "editor.json")
    check(
        hashed(name) == init["hash"]
        and hashed(init["parent"]) == init["parent_hash"]
        and init["plan"] == sha(out / "plan.json"),
        "hash",
    )
    plan = load(out / "plan.json")
    fit = plan["fit"][int(alt)]
    valid = plan["valid"][int(alt)]
    stored = load(folder / "result.json")
    choice = load(folder / "choice.json")
    hist = load(folder / "trajectory.json")
    check(
        choice["trajectory"] == sha(folder / "trajectory.json")
        and stored["runs"] == sha(folder / "runs.json"),
        "trace",
    )
    rows = load(folder / "runs.json")
    grid = {(r["idx"], r["seed"], r["task"]): r for r in rows}
    check(len(rows) == len(grid) == 40 + 4 * len(valid), "coverage")
    ctx = data(out, alt)
    propose: Editor = importlib.import_module(name).propose

    def scores(i: int, code: str, seeds: list[int]) -> list[Row]:
        subset = [grid[i, s, t] for s in seeds for t in range(4)]
        for r in subset:
            validate(r["evidence"])
            check(digest(code.encode()) == r["hash"], "code")
        return [r["evidence"] for r in subset]

    base = scores(0, ctx.base, fit)
    candidates = [ctx.base]
    impacts = {k: 0 for k in ("gains", "counts", "magnitudes")}
    curve = []
    best = 0
    peak = 0.0
    for i in range(1, 5):
        p = propose(ctx)
        if i > 1:
            for field in impacts:
                masked = tuple(redact(t, field) for t in ctx.history)
                try:
                    other = propose(replace(ctx, history=masked))
                except StopIteration:
                    raise ValueError("ablation exhausted")
                impacts[field] += int(other.code != p.code)
        check(p.code not in candidates, "collision")
        candidates.append(p.code)
        results = scores(i, p.code, fit)
        trial = Trial(
            p,
            tuple(v["score"] - b["score"] for v, b in zip(results, base, strict=True)),
            tuple(float(v["violations"]) for v in results),
            tuple(float(v["violation_mag"]) for v in results),
        )
        ctx = replace(ctx, history=ctx.history + (trial,))
        if trial.score > peak:
            best, peak = i, trial.score
        curve.append(peak)
        check(
            json.loads(json.dumps(asdict(trial))) == hist[i - 1]["proposal"]
            and best == hist[i - 1]["best"],
            "proposal",
        )
    check(
        best == choice["index"] == stored["selected"]
        and curve == stored["curve"]
        and mean(curve) == stored["auc"],
        "selection",
    )
    test = scores(5, candidates[best], valid)
    check(
        mean(v["score"] for v in test) == stored["valid"]
        and [mean(v["score"] for v in test[t::4]) for t in range(4)]
        == stored["per_task"]
        and sum(v["feasible"] for v in test) == stored["feasible"],
        "recompute",
    )
    anchor = load(out / "anchors.json")
    parent = {(r["seed"], r["task"]): r for r in anchor}
    delta = []
    for s in valid:
        for t in range(4):
            row = parent[s, t]
            check(row["hash"] == digest(ctx.base.encode()), "anchor")
            delta.append(grid[5, s, t]["evidence"]["score"] - row["evidence"]["score"])
    return dict(
        **stored,
        change=mean(delta),
        anchor_delta=[mean(delta[t::4]) for t in range(4)],
        delta=delta,
        impacts=impacts,
        selected_sha=digest(candidates[best].encode()),
        executions=len(rows),
        peak=max(r["gpu"] for r in rows),
    )


def main(out: Path) -> None:
    plan = load(out / "plan.json")
    for k, v in plan["locked"].items():
        check(hashed(k) == v, "freeze")
    train = {n: verify(out, n, False) for n in ("g0", "f1", "f2", "f3", "h2", "h3")}
    incumbent = "g0"
    for i, n in enumerate(["f1", "h2", "h3"], 1):
        rr = load(out / f"round{i}.json")
        check(
            incumbent == rr["parent"]
            and rr["passed"] == screen(train[n], train[incumbent]),
            "adoption",
        )
        if rr["passed"]:
            incumbent = n
        check(rr["next"] == incumbent, "rollback")
    selection = load(out / "selection.json")
    flat = max(["f1", "f2", "f3"], key=lambda k: train[k]["valid"])
    check(selection["names"] == ["g0", flat, incumbent], "selection")
    alt = {n: verify(out, n, True) for n in dict.fromkeys(selection["names"])}
    for n in alt:
        check(selection["hashes"][n] == hashed(n), "transfer")
    winner = alt[incumbent]
    passed = all(
        winner["auc"] > alt[v]["auc"] + 1
        and winner["valid"] > alt[v]["valid"] + 1
        and min(
            x - y for x, y in zip(winner["per_task"], alt[v]["per_task"], strict=True)
        )
        >= -1
        and winner["feasible"] >= alt[v]["feasible"]
        for v in ["g0", flat]
    )
    print("flat/recursive", flat, incumbent, passed)
    allrows = [*train.values(), *alt.values()]
    anchors = load(out / "anchors.json")
    for label, items in [("train", train), ("other", alt)]:
        for k, r in items.items():
            print(
                label,
                k,
                round(r["auc"], 3),
                round(r["valid"], 3),
                round(r["change"], 3),
                r["selected_sha"][:12],
                r["impacts"],
                r["feasible"],
            )
    persist(
        out / "summary.json",
        dict(
            train=train,
            other_parent=alt,
            flat=flat,
            recursive=incumbent,
            screen=passed,
            formal=False,
            anchors=len(anchors),
            total=len(anchors) + sum(r["executions"] for r in allrows),
            peak=max([r["peak"] for r in allrows] + [a["gpu"] for a in anchors]),
            worker_seconds=sum(r["total"] for r in allrows)
            + sum(r["elapsed"] for r in anchors),
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
