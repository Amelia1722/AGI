"""Offline two-phase public comparison. Pilot cannot enter the official driver."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import fmean, pstdev
from time import perf_counter
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "scripts.m2_b1"

from . import host_r3h as host
from .ir_spec import (
    B1B_FROZEN_LIMITS,
    BudgetLedger,
    IRProgram,
    OpsLimitExceeded,
    measure_ir_structure,
)
from .search_arms import (
    ARMS,
    AST,
    DAG,
    ENUM,
    FEEDBACK,
    OE,
    RANDOM,
    SA,
    CANDIDATES,
    Candidate,
    Pruning,
    checked,
    false_pruning_rate,
    proposals,
)
from .wiring_audit import Trace, audit, search, inspect_trace

OUT = host.ROOT / "sandbox_outputs/m2_b1"
SEEDS = (0, 1, 2)
FLOOR = 30.459233333333334
FOLDS = ((0, 1, 2, 3), (4, 5, 6, 7))
Report = dict[str, Any]


def support_slice(offset: int) -> tuple[list[host.World], int]:
    # Stop exactly at the fourth closing brace from this offset. No read-ahead.
    objects: list[host.World] = []
    with host.TRAIN.open("rb", buffering=0) as stream:
        if offset:
            stream.seek(offset)
        else:
            while line := stream.readline():
                if line.strip() == b'"worlds": [':
                    break
            else:
                raise ValueError("unknown split format")
        buf = bytearray()
        depth = 0
        in_string = escape = False
        while len(objects) < 4:
            ch = stream.read(1)
            if not ch:
                raise ValueError("truncated split")
            if not depth and ch != b"{":
                continue
            buf.extend(ch)
            if escape:
                escape = False
            elif in_string and ch == b"\\":
                escape = True
            elif ch == b'"':
                in_string = not in_string
            elif not in_string:
                depth += int(ch == b"{") - int(ch == b"}")
            if not depth:
                objects.append(json.loads(buf))
                buf.clear()
        end = stream.tell()
    if len({w["world_id"] for w in objects}) != 4:
        raise ValueError("split mismatch")
    return objects, end


def support_prefix() -> list[host.World]:
    return support_slice(0)[0]


def write_once(name: str, data: Report) -> bytes:
    raw = host.canonical(data)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / name).open("xb") as f:
        f.write(raw)
    return raw


def verify_parity(ledger: BudgetLedger, worlds: Sequence[host.World], n: int = 128) -> None:
    expected = n * sum(w["budget"] for w in worlds)
    if ledger.attempted_interventions != expected or ledger.succeeded_interventions != expected:
        raise RuntimeError("INTERVENTION_BUDGET_MISMATCH")
    if (
        len(worlds) != 4
        or ledger.synthesized_candidates != n
        or ledger.invalid_candidates != 0
        or ledger.skipped_or_cached_evals != 0
        or ledger.actual_world_evals != 4 * n
        or ledger.internal_probe_calls != 0
    ):
        raise RuntimeError("PARITY_BROKEN")


def structure(p: IRProgram) -> Report:
    stats = measure_ir_structure(p)
    return {**stats, "sharing_ratio": stats["N_tree"] / max(1, stats["N_uniq"])}


@dataclass
class Evaluation:
    worlds: Sequence[host.World]
    ledger: BudgetLedger
    cap: int | None = None
    progress: list[Report] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)

    def __call__(self, c: Candidate) -> float:
        l = self.ledger
        l.synthesized_candidates += 1
        try:
            p = checked(c.program)
            if p != c.program or host.digest(host.canonical(asdict(p))) != c.sha:
                raise ValueError("noncanonical")
        except ValueError as exc:
            l.invalid_candidates += 1
            raise ValueError("GENERATOR_INVALID_CANDIDATE") from exc
        l.duplicate_candidates += int(c.sha in self.seen)
        self.seen.add(c.sha)
        start = l.total_ir_ops
        values: list[float] = []
        for w in self.worlds:
            limits = B1B_FROZEN_LIMITS
            if self.cap is not None:
                limits = replace(
                    limits, B_ops_world=min(limits.B_ops_world, self.cap - l.total_ir_ops)
                )
            before = l.attempted_interventions, l.succeeded_interventions
            try:
                value = host.evaluate(p, w, 0, l, limits).score
            except OpsLimitExceeded as exc:
                if self.cap is not None and limits.B_ops_world < B1B_FROZEN_LIMITS.B_ops_world:
                    raise
                raise RuntimeError("PARITY_BROKEN") from exc
            if (l.attempted_interventions - before[0], l.succeeded_interventions - before[1]) != (
                w["budget"],
            ) * 2:
                raise RuntimeError("INTERVENTION_BUDGET_MISMATCH")
            values.append(value)
        score = fmean(values)
        self.progress.append(
            {
                "j": c.j,
                "sha256": c.sha,
                **structure(p),
                "ir_ops": l.total_ir_ops - start,
                "total_ir_ops": l.total_ir_ops,
                "best": max(score, self.progress[-1]["best"]) if self.progress else score,
            }
        )
        return score


def execute_trial(
    arm: str,
    fold: int,
    seed: int,
    worlds: Sequence[host.World],
    count: int,
    condition: str = "NORMAL",
) -> tuple[Trace, Report]:
    ledger = BudgetLedger(arm, fold, seed)
    ev = Evaluation(worlds, ledger)
    pruning = Pruning()
    try:
        trace = search(arm, seed, count, ev, ledger, pruning, condition)
    except OpsLimitExceeded as exc:
        raise RuntimeError("PARITY_BROKEN") from exc
    if arm != OE:
        verify_parity(ledger, worlds, count)
    elif ledger.actual_world_evals != count * 4:
        raise RuntimeError("PARITY_BROKEN")
    diag = BudgetLedger(arm, fold, seed)
    rate = false_pruning_rate(pruning, diag)
    return trace, dict(
        ledger={**asdict(ledger), "actual_env_interventions": ledger.succeeded_interventions},
        snapshots=[asdict(s) for s in trace.snapshots] if condition == "NORMAL" else [],
        progress=ev.progress,
        pruned=pruning.removed,
        audited_pairs=len(pruning.pairs),
        false_pruning_rate=rate,
        posthoc_ledger=asdict(diag),
    )


def cost_trial(
    arm: str, fold: int, seed: int, worlds: Sequence[host.World], cap: int
) -> tuple[Candidate | None, Report]:
    if cap <= 0 or arm not in (ENUM, OE):
        raise ValueError("invalid cost comparison")
    ledger = BudgetLedger(arm, fold, seed)
    ev = Evaluation(worlds, ledger, cap)
    pruning = Pruning()
    best: Candidate | None = None
    high = float("-inf")
    stream = proposals(arm, seed, ledger, pruning, cap)
    discarded = False
    while ledger.total_ir_ops < cap:
        try:
            c = next(stream)
            score = ev(c)
        except OpsLimitExceeded:
            discarded = True
            break
        if score > high:
            best, high = c, score
    diag = BudgetLedger(arm, fold, seed)
    return best, dict(
        cap=cap,
        ledger=asdict(ledger),
        progress=ev.progress,
        complete_candidates=len(ev.progress),
        discarded=discarded,
        false_pruning_rate=false_pruning_rate(pruning, diag),
        pruned=pruning.removed,
        audited_pairs=len(pruning.pairs),
        posthoc_ledger=asdict(diag),
    )


def query(c: Candidate, worlds: Sequence[host.World]) -> list[list[float]]:
    return [
        [host.evaluate(c.program, w, s, limits=B1B_FROZEN_LIMITS).score for s in SEEDS]
        for w in worlds
    ]


def pilot() -> Report:
    start = perf_counter()
    host.audit_b1_non_contact()
    support = support_prefix()
    clone = deepcopy(support)
    overhead = perf_counter() - start
    estimates = overhead
    timings: Report = {}
    for arm in ARMS:
        begin = perf_counter()
        trace, report = execute_trial(arm, 0, 0, support, 16)
        explored = perf_counter()
        query(trace.best, clone)
        scored = perf_counter()
        if arm in FEEDBACK:
            inspect_trace(trace, 0)
        replayed = perf_counter()
        # Isolated abort path: hard zero-op meter, no transition or objective call.
        try:
            host.evaluate(
                trace.best.program, support[0], 0, limits=replace(B1B_FROZEN_LIMITS, B_ops_world=0)
            )
        except OpsLimitExceeded:
            pass
        else:
            raise RuntimeError("abort path not exercised")
        end = perf_counter()
        search_seconds = explored - begin
        query_seconds = scored - explored
        abort_seconds = end - replayed
        replay_seconds = replayed - scored
        # One comparison, three diagnostic conditions, extra matched-cost enumeration.
        # Nonadaptive arms share identical diagnostic scores; use three runs as upper allowance.
        runs = 4 + int(arm in (ENUM, OE))
        estimates += 6 * (
            8 * runs * search_seconds
            + query_seconds * (1 + int(arm in (ENUM, OE)))
            + 15 * replay_seconds
            + abort_seconds
        )
        timings[arm] = dict(
            seconds=end - begin,
            search_seconds=search_seconds,
            query_proxy_seconds=query_seconds,
            abort_seconds=abort_seconds,
            replay_seconds=replay_seconds,
            ledger=report["ledger"],
            pruned=report["pruned"],
            audited_pairs=report["audited_pairs"],
            false_pruning_rate=report["false_pruning_rate"],
            posthoc_ledger=report["posthoc_ledger"],
        )
    return dict(
        arms=timings,
        elapsed_seconds=perf_counter() - start,
        setup_seconds=overhead,
        estimated_minutes=estimates / 60,
        time_gate="PILOT_TIME_GATE_EXCEEDED" if estimates > 1800 else "PASS",
        track1_parity=True,
        B_ops_total=timings[ENUM]["ledger"]["total_ir_ops"] * 8,
        false_pruning_rate=timings[OE]["false_pruning_rate"],
    )


def aggregate(
    rows: Sequence[Sequence[Sequence[float]]], ops: int, size: float, eligible: bool
) -> Report:
    if len(rows) != 8 or any(len(w) != 3 or any(len(s) != 3 for s in w) for w in rows):
        raise ValueError("incomplete query grid")
    per_seed = [[fmean(s) for s in w] for w in rows]
    means = [fmean(w) for w in per_seed]
    sd = [pstdev(w) for w in per_seed]
    return dict(
        Q_w=means,
        sigma_w=sd,
        Q_mean=fmean(means),
        mean_sd=fmean(sd),
        worst=min(means),
        total_ir_ops=ops,
        N_uniq=size,
        eligible=eligible,
    )


def select(stats: Report) -> str:
    strong, random = stats[SA], stats[RANDOM]
    if (
        not strong["eligible"]
        or not random["eligible"]
        or strong["Q_mean"] < random["Q_mean"] + 1
        or strong["Q_mean"] <= FLOOR
    ):
        return "WEAK_BASELINE_INVALID"
    pool = [
        a
        for a in CANDIDATES
        if stats[a]["eligible"]
        and stats[a]["Q_mean"] >= random["Q_mean"] + 2
        and stats[a]["Q_mean"] >= strong["Q_mean"] - 1
        and stats[a]["Q_mean"] > FLOOR
    ]
    if not pool:
        return "NO_SURVIVING_SYNTHESIS_ARM"
    peak = max(stats[a]["Q_mean"] for a in pool)

    def key(arm: str) -> tuple[float, ...]:
        s = stats[arm]
        return (
            s["mean_sd"],
            -s["worst"],
            s["total_ir_ops"],
            s["N_uniq"],
            (DAG, AST, ENUM).index(arm),
        )

    return min((a for a in pool if peak - stats[a]["Q_mean"] <= 0.50), key=key)


def hashes() -> dict[str, str]:
    paths = [*host.HERE.glob("*.py"), host.TRAIN, host.ARENA, OUT / "b1b_pilot_report.json"]
    return {p.name: host.digest(p.read_bytes()) for p in paths}


def official() -> Report:
    before = hashes()
    calibration = json.loads((OUT / "b1b_pilot_report.json").read_bytes())
    if calibration["time_gate"] != "PASS" or not calibration["track1_parity"]:
        raise RuntimeError("pilot gate")
    cap = int(calibration["B_ops_total"])
    manifest = write_once(
        "b1b_manifest.json",
        dict(
            hashes=before,
            folds=FOLDS,
            seeds=SEEDS,
            limits=asdict(B1B_FROZEN_LIMITS),
            floor=FLOOR,
            B_ops_total=cap,
            arms=ARMS,
        ),
    )
    host.audit_b1_non_contact()
    chosen: dict[tuple[str, int, int], Candidate] = {}
    reports: Report = {}
    frozen: Report = {}
    # The two complementary supports are isolated. No query capability is passed into search.
    offset = 0
    for fold in range(2):
        support, offset = support_slice(offset)
        for arm in ARMS:
            for seed in SEEDS:
                trace, record = execute_trial(arm, fold, seed, support, 128)
                chosen[arm, fold, seed] = trace.best
                reports[f"{arm}/{fold}/{seed}"] = record
                if arm in (ENUM, OE):
                    best, record_b = cost_trial(arm, fold, seed, support, cap)
                    reports[f"{arm}_2b/{fold}/{seed}"] = record_b
                    if best is not None:
                        chosen[arm + "_2b", fold, seed] = best
    for (arm, fold, seed), c in chosen.items():
        frozen[f"{arm}/{fold}/{seed}"] = {"ir": asdict(c.program), "sha256": c.sha, "j": c.j}
    locked = write_once("b1b_phase1_frozen.json", frozen)
    if (OUT / "b1b_phase1_frozen.json").read_bytes() != locked:
        raise RuntimeError("freeze mismatch")
    worlds = host.load_worlds()
    dev: Report = {}
    for (arm, fold, seed), c in chosen.items():
        name = f"{arm}/{fold}/{seed}"
        if host.digest(host.canonical(asdict(c.program))) != frozen[name]["sha256"]:
            raise RuntimeError("candidate mismatch")
        dev[name] = query(c, [worlds[i] for i in FOLDS[1 - fold]])
    audits: Report = {}
    stats: Report = {}
    for arm in ARMS:
        diagnostic: Report = {}

        def isolated(k: int, d: str) -> Trace:
            fold, seed = divmod(k, 3)
            trial, record = execute_trial(arm, fold, seed, [worlds[i] for i in FOLDS[fold]], 128, d)
            diagnostic[f"{k}/{d}"] = {"budget": record["ledger"], "snapshots": record["snapshots"]}
            return trial

        result = audit(arm, isolated)
        audits[arm] = {
            **asdict(result),
            "cells": [{**asdict(c), "status": c.status} for c in result.cells],
            "diagnostic_ledgers": diagnostic,
        }
        rows = [[dev[f"{arm}/{1 - i // 4}/{s}"][i % 4] for s in SEEDS] for i in range(8)]
        ops = sum(
            reports[f"{arm}/{f}/{s}"]["ledger"]["total_ir_ops"] for f in range(2) for s in SEEDS
        )
        size = fmean(chosen[arm, f, s].size for f in range(2) for s in SEEDS)
        stats[arm] = aggregate(rows, ops, size, result.eligible)
    cost_stats: Report = {}
    for arm in (ENUM + "_2b", OE + "_2b"):
        keys = [(arm, f, s) for f in range(2) for s in SEEDS]
        if all(key in chosen for key in keys):
            grid = [[dev[f"{arm}/{1 - i // 4}/{s}"][i % 4] for s in SEEDS] for i in range(8)]
            ops = sum(reports[f"{arm}/{f}/{s}"]["ledger"]["total_ir_ops"] for _, f, s in keys)
            cost_stats[arm] = aggregate(grid, ops, fmean(chosen[key].size for key in keys), False)
        else:
            cost_stats[arm] = {"status": "NO_COMPLETE_CANDIDATE"}
    host.verify_integrity_hashes(before, hashes())
    if (OUT / "b1b_manifest.json").read_bytes() != manifest or (
        OUT / "b1b_phase1_frozen.json"
    ).read_bytes() != locked:
        raise RuntimeError("integrity mismatch")
    return dict(
        summary=stats,
        selection=select(stats),
        tracks=reports,
        dev=dev,
        wiring=audits,
        track2_reference_only=True,
        track2b=cost_stats,
        integrity_verified=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "run"), required=True)
    args = parser.parse_args()
    sys.addaudithook(host.guard_contact)
    if args.mode == "pilot":
        report = pilot()
        write_once("b1b_pilot_report.json", report)
        print(json.dumps(report))
        return int(report["time_gate"] != "PASS")
    report = official()
    write_once("b1b_official_report.json", report)
    print(report["selection"])
    return int(report["selection"] not in CANDIDATES)


if __name__ == "__main__":
    raise SystemExit(main())
