"""Verify the entire causal trace without invoking the solver."""

from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import sys
from statistics import mean
from typing import Any
from search import ARMS, CHECK, FIT, ROUNDS, prepare, select, synth
from probe import LIMIT, instrument, rewrite, persist
from induce import validate, utility
from arena import load, digest

Row = dict[str, Any]


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def audit(out: Path) -> None:
    def sha(file: str) -> str:
        return str(digest((out / (file + ".json")).read_bytes()))

    base, sites, counts, active = prepare(out)
    data = load(out / "runs.json")
    plan = load(out / "plan.json")
    paths = load(out / "paths.json")
    lock = load(out / "lock.json")
    check(
        sha("paths") == lock["paths"]
        and sha("plan") == lock["plan"]
        and sha("profile") == plan["profile"],
        "chain",
    )
    check(
        plan["sites"] == [dict(asdict(s), parts=list(s.parts)) for s in sites]
        and active == plan["active"],
        "sites",
    )
    for k, v in plan["files"].items():
        check(digest(Path(__file__).with_name(k).read_bytes()) == v, k)
    ledger = {(r["stage"], r["name"], r["task"], r["seed"]): r for r in data}
    check(len(data) == len(ledger) == 272, "coverage")
    duplicates: dict[tuple[str, int, int], list[Row]] = defaultdict(list)
    for r in data:
        validate(r["evidence"])
        duplicates[r["hash"], r["task"], r["seed"]].append(r["evidence"])
    dup = [v for v in duplicates.values() if len(v) > 1]
    mismatch = sum(any(a != v[0] for a in v[1:]) for v in dup)
    candidates = {"parent": base}

    def read(name: str, stage: str, raw: str) -> list[Row]:
        code = raw if stage == "wall" else instrument(raw, LIMIT)
        h = digest(code.encode())
        entries = [
            ledger[stage, name, t, s]
            for s in (FIT if stage == "fit" else CHECK)
            for t in range(4)
        ]
        check(all(r["hash"] == h for r in entries), "code")
        return entries

    refs = read("parent", "fit", base)
    wiring: Row = {}
    winners = {"parent": base}
    for arm in ARMS:
        hist: list[Row] = []
        edits: dict[int, str] = {}
        champion = base
        best = 0.0
        impact = {k: 0 for k in ["feedback", "loss", "coverage"]}
        for n, r in enumerate(paths[arm]):
            policy = arm == "adaptive"
            idx = select(active, counts, refs, hist, policy)
            check(
                idx == r["site"]
                and r["neutral"] == select(active, counts, refs, hist, False),
                "decision",
            )
            changes = [
                select(active, counts, refs, [dict(z, gain=0.0) for z in hist], policy),
                select(
                    active,
                    counts,
                    [
                        dict(z, evidence=dict(z["evidence"], violation_mag=0.0))
                        for z in refs
                    ],
                    hist,
                    policy,
                ),
                select(active, [[1] * len(sites) for _ in counts], refs, hist, policy),
            ]
            for k, c in zip(impact, changes, strict=True):
                impact[k] += int(c != idx)
            expr = synth(sites[idx], sum(v["site"] == idx for v in hist))
            delta = edits | {idx: expr}
            raw = rewrite(base, sites, delta)
            check(
                expr == r["expr"]
                and r["changes"] == {str(i): v for i, v in delta.items()},
                "delta",
            )
            check(
                digest(champion.encode()) == r["parent"]
                and digest(raw.encode()) == r["code"],
                "generation",
            )
            candidates[arm + str(n)] = raw
            measured = read(arm + str(n), "fit", raw)
            reward = mean(
                utility(validate(a["evidence"]), validate(b["evidence"]))
                for a, b in zip(refs, measured, strict=True)
            )
            check(reward == r["gain"] and (reward > best) == r["accepted"], "fitness")
            if reward > best:
                champion, best, edits = raw, reward, delta
            hist.append(r)
        check(len(hist) == ROUNDS and champion == lock["codes"][arm], "winner")
        winners[arm] = champion
        wiring[arm] = dict(
            ablation=impact,
            site_ids=[r["site"] for r in hist],
            accepted=[i for i, r in enumerate(hist) if r["accepted"]],
            changes=sum(r["neutral"] != r["site"] for r in hist),
            fit_seconds=sum(
                r["elapsed"]
                for r in data
                if r["stage"] == "fit" and r["name"].startswith(arm)
            ),
        )
    results: Row = {}
    for stage in ("work", "wall"):
        scores = {arm: read(arm, stage, raw) for arm, raw in winners.items()}
        info: Row = {}
        for arm, rows in scores.items():
            details = []
            for t in range(4):
                vals = [r["evidence"] for r in rows if r["task"] == t]
                diffs = [
                    r["score"] - ledger[stage, "parent", t, s]["evidence"]["score"]
                    for r, s in zip(vals, CHECK, strict=True)
                ]
                details.append(
                    dict(
                        task=t,
                        mean_delta=mean(diffs),
                        deltas=diffs,
                        feasible=sum(r["feasible"] for r in vals),
                        mean_violations=mean(r["violations"] for r in vals),
                        mean_mag=mean(r["violation_mag"] for r in vals),
                    )
                )
            info[arm] = dict(
                tasks=details,
                avg=mean(d["mean_delta"] for d in details),
                seconds=sum(r["elapsed"] for r in rows),
            )
        delta = info["adaptive"]["avg"] - info["balanced"]["avg"]
        gate = (
            delta > 1
            and info["adaptive"]["avg"] > 1
            and all(
                a["mean_delta"] >= -1 and a["feasible"] >= b["feasible"]
                for a, b in zip(
                    info["adaptive"]["tasks"], info["parent"]["tasks"], strict=True
                )
            )
        )
        results[stage] = dict(arms=info, delta=delta, passed=gate)
        print(stage, delta, gate)
        for arm, v in info.items():
            print(
                arm,
                v["avg"],
                [round(t["mean_delta"], 3) for t in v["tasks"]],
                [t["feasible"] for t in v["tasks"]],
            )
    print(wiring, len(dup), mismatch)
    persist(out / "candidates.json", candidates)
    persist(
        out / "review.json",
        dict(
            wiring=wiring,
            results=results,
            unique=len(set(candidates.values())),
            runs=len(data),
            duplicate_groups=len(dup),
            inconsistent=mismatch,
            screen=all(r["passed"] for r in results.values())
            and wiring["adaptive"]["changes"] > 0
            and mismatch == 0,
            formal=False,
            hashes={
                k: sha(k)
                for k in ("candidates", "runs", "lock", "profile", "plan", "paths")
            },
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
