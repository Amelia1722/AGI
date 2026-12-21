from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.m2_core import ir_spec as ir, runtime as rt, selection, wiring_audit as wa
from scripts.m2_b1_sym.adapters import CONSTANTS, REF, REF_CONTROL_IR
from scripts.m2_b2 import b2_selection as sel, isolation as iso, macro_search as ms
from scripts.m2_b2.b2_selection import Data

type Envs = dict[str, iso.GuardedAdapter]
type Traces = dict[str, list[rt.Episode]]


def references(envs: Envs, seeds: tuple[int, ...], costs: ir.BudgetLedger) -> Data:
    refs: Data = {}
    for e, a in envs.items():
        rows = [[a.baseline(s, k, costs) for s in seeds] for k in (*CONSTANTS[e], None)]
        base = selection.baseline(rows)
        b = REF_CONTROL_IR(e)
        raw = [rt.evaluate(b, a, s, costs).reward for s in seeds]
        refs[e] = dict(base=base, rows=rows, constant=max(map(fmean, rows[:-1])),
                       random=fmean(rows[-1]), raw=raw, score=selection.scale(fmean(raw), base, REF[e]))
    return refs


def trial(arm: str, a: iso.GuardedAdapter, seed: int, ledger: rt.SearchLedger,
          n: int | None = None) -> Data:
    if n is None:
        n = iso.CANDIDATES
    seeds = iso.SUPPORT_SEEDS
    costs = rt.SearchLedger()
    try:
        search = wa.search if arm in (sel.RANDOM, sel.SA) else ms.search
        trace = search(arm, a, seeds, seed, costs, n=n)
        rt.parity(costs, n, len(seeds))
        costs.check_balance()
        if costs.evaluated_candidates != n or len(trace.candidates) != n:
            raise ir.Fault("PARITY_BROKEN")
        return dict(ir=asdict(trace.best), sha256=ms.fingerprint(trace.best),
                    hashes=list(map(ms.fingerprint, trace.candidates)), selected=trace.selected,
                    ledger=asdict(costs), macro={k: dict(v) for k,v in trace.books.counts.items()}
                    if isinstance(trace, ms.Trace) and arm != sel.STATIC else {})
    finally:
        ledger.merge(costs)


def pilot(envs: Envs, ledger: rt.SearchLedger, report: Data) -> None:
    report.update(track1_parity=False, time_gate="NOT_RUN", trials={})
    start = perf_counter()
    for arm in sel.ARMS:
        for e,a in envs.items():
            row = trial(arm, a, iso.SEARCH_SEEDS[0], ledger, n=iso.PILOT_CANDIDATES)
            report["trials"][f"{arm}/{e}"] = row["ledger"]
    rt.parity(ledger, len(sel.ARMS)*len(sel.ENVS)*iso.PILOT_CANDIDATES, len(iso.SUPPORT_SEEDS))
    estimate = (perf_counter()-start)*iso.PILOT_FACTOR*len(iso.SEARCH_SEEDS)*4
    report.update(track1_parity=True, estimated_seconds=estimate,
                  time_gate="PASS" if estimate <= 1800 else "PILOT_TIME_GATE_EXCEEDED")


def check_total(costs: rt.SearchLedger) -> None:
    expected_candidates = len(sel.ARMS) * len(sel.ENVS) * len(iso.SEARCH_SEEDS) * iso.CANDIDATES
    rt.parity(costs, expected_candidates, len(iso.SUPPORT_SEEDS))
    costs.check_balance()
    if costs.evaluated_candidates != expected_candidates or costs.oe_probe_calls:
        raise ir.Fault("PARITY_BROKEN")


def phase_one(envs: Envs, guard: iso.Guard, payload: Data, report: Data,
              search: rt.SearchLedger, audit: ir.BudgetLedger) -> Data:
    frozen: Data = {}
    report.update(wiring={}, trials={}, macro_trials={}, macro_totals={})
    crn: dict[tuple[str,int],list[str]] = {}
    for arm in sel.ARMS:
        expected: dict[tuple[str,int],Data] = {}
        for e,a in envs.items():
            for s in iso.SEARCH_SEEDS:
                key = f"{arm}/{e}/{s}"
                row = trial(arm, a, s, search)
                if crn.setdefault((e,s), row["hashes"][:iso.BATCH]) != row["hashes"][:iso.BATCH]:
                    raise ir.Fault("PARITY_BROKEN")
                expected[e,s] = frozen[key] = row
                report["trials"][key] = row["ledger"]
                if row["macro"]:
                    report["macro_trials"][key] = row["macro"]
            if arm in (sel.ABL, sel.EVO):
                report["macro_totals"][f"{arm}/{e}"] = {
                    k: {metric: sum(expected[e,s]["macro"][k][metric] for s in iso.SEARCH_SEEDS)
                        for metric in ms.METRICS} for k in ms.MACROS}
        report["wiring"][arm] = ms.audit(arm, envs, iso.SUPPORT_SEEDS, iso.SEARCH_SEEDS,
                                         audit, expected, sel.OSC)
    check_total(search)
    prereg = report["prereg_hash"]
    if ir.digest(ir.canonical(iso.payload())) != prereg:
        raise ir.Fault(iso.MISMATCH)
    manifest = dict(prereg_payload=payload, prereg_hash=prereg, wiring=report["wiring"],
                    calib_report_sha256=report["calib_report_sha256"],
                    pilot_report_sha256=report["pilot_report_sha256"],
                    best={k:v["sha256"] for k,v in frozen.items()})
    mh = report["manifest_sha256"] = iso.save(iso.MAN, manifest)
    fh = report["phase1_frozen_sha256"] = iso.save(iso.FRO, dict(
        manifest_sha256=mh, prereg_hash=prereg, candidates=frozen))
    report["phase1"] = "FROZEN"
    if any(not report["wiring"][arm]["eligible"] for arm in sel.CONTROLS):
        raise ir.Fault("BASELINE_INELIGIBLE")
    if not report["wiring"][sel.EVO]["eligible"]:
        raise ir.Fault("SYNTHESIS_ARM_INELIGIBLE")
    return guard.unlock(mh, fh, prereg)


def unpack(data: Data) -> ir.Block:
    return ir.Block(tuple(ir.Node(n["op"], tuple(n["args"]), n["literal"],
                                  unpack(n["body"]) if n["body"] else None) for n in data["nodes"]),
                    tuple(data["outputs"]), data["inputs"])


def causal(envs: Envs, frozen: Data, traces: Traces, costs: ir.BudgetLedger, report: Data) -> None:
    means: Data = {}
    pairs: Data = {}
    for e,a in envs.items():
        ref = report["references"][e]
        means[e] = {}
        for i,mode in enumerate(selection.MODES):
            rows: list[tuple[float,float | None]] = []
            for s in iso.SEARCH_SEEDS:
                key = f"{sel.EVO}/{e}/{s}"
                normal = traces[key]
                if i < 2:
                    rows.append((fmean(x.reward for x in normal)-ref["constant" if i == 0 else "random"], None))
                    continue
                b = unpack(frozen[key]["ir"])
                ds = []
                for j,q in enumerate(iso.QUERY_SEEDS):
                    donor = rt.donors(normal, j, a.max_steps) if i == 4 else ()
                    alt = rt.evaluate(b, a, q, costs, True, mode, donor)
                    ds.append(rt.differences(normal[j], alt))
                pairs[key+"/"+mode] = ds
                rows.append((fmean(x for x,y in ds), fmean(y for x,y in ds)))
            means[e][mode] = (fmean(x for x,y in rows), None if i < 2 else
                              fmean(y for x,y in rows if y is not None))
    report.update(sel.causal(means), causal=dict(means=means, pairs=pairs))


def evaluation_counts() -> tuple[int, int]:
    refs = len(sel.ENVS) * 6 * len(iso.QUERY_SEEDS)
    per_arm = len(sel.ENVS) * len(iso.SEARCH_SEEDS) * len(iso.QUERY_SEEDS)
    expected_query_evals = refs + len(sel.ARMS) * per_arm
    return expected_query_evals, expected_query_evals + 4 * per_arm


def phase_two(envs: Envs, frozen: Data, costs: ir.BudgetLedger, report: Data) -> None:
    report.update(phase2="STARTED", stats={}, query={})
    refs = report["references"] = references(envs, iso.QUERY_SEEDS, costs)
    traces: Traces = {}
    for arm in sel.ARMS:
        scores: dict[str,list[float]] = {e: [] for e in envs}
        for e,a in envs.items():
            for s in iso.SEARCH_SEEDS:
                key = f"{arm}/{e}/{s}"
                b = ir.validate(unpack(frozen[key]["ir"]))
                episodes = [rt.evaluate(b,a,q,costs,True) for q in iso.QUERY_SEEDS]
                raw = [ep.reward for ep in episodes]
                value = selection.scale(fmean(raw), refs[e]["base"], REF[e])
                report["query"][key] = dict(raw_reward=raw, score=value)
                scores[e].append(value)
                if arm == sel.EVO:
                    traces[key] = episodes
        report["stats"][arm] = sel.summarize(scores, report["wiring"][arm]["eligible"])
    expected_query_evals, expected_causal_evals = evaluation_counts()
    if not costs.actual_episode_evals == costs.actual_env_resets == expected_query_evals:
        raise ir.Fault("PARITY_BROKEN")
    report.update(phase2="DONE", paired=sel.paired(report["stats"]))
    winner = sel.select(report["stats"])
    report.update(winner=winner, selection_result="WINNER_SELECTED", comparison_validity="VALID")
    try:
        causal(envs, frozen, traces, costs, report)
        if not costs.actual_episode_evals == costs.actual_env_resets == expected_causal_evals:
            raise ir.Fault("CAUSAL_AUDIT_ERROR")
    except ir.Fault as exc:
        if str(exc) != "CAUSAL_AUDIT_ERROR":
            raise
        report["exception"] = type(exc).__name__
        sel.fail(report, "CAUSAL_AUDIT_ERROR")


def execute(mode: str, cal: str | None, pilot_hash: str | None) -> int:
    guard = iso.Guard(mode)
    name = {"calib": iso.CAL, "pilot": iso.PIL, "run": iso.REP}[mode]
    report = sel.initial()
    search = rt.SearchLedger()
    audit, calibration, refs = ir.BudgetLedger(), ir.BudgetLedger(), ir.BudgetLedger()
    try:
        for path in ((iso.REP, iso.MAN, iso.FRO) if mode == "run" else (name,)):
            iso.safe(iso.OUT/path)
            if (iso.OUT/path).exists():
                raise ir.Fault(iso.VIOLATION)
        payload = iso.payload()
        prereg = report["prereg_hash"] = ir.digest(ir.canonical(payload))
        envs = {e: iso.GuardedAdapter(e, guard) for e in sel.ENVS}
        if mode == "calib":
            values = references(envs, iso.CALIB_SEEDS, calibration)
            if not calibration.actual_episode_evals == calibration.actual_env_resets == len(sel.ENVS)*6*len(iso.CALIB_SEEDS):
                raise ir.Fault("PARITY_BROKEN")
            report.update(references=values, headroom_status="HEADROOM_CONFIRMED"
                          if min(x["score"] for x in values.values()) >= 50 else "HEADROOM_MARGINAL")
        else:
            iso.preflight(mode, prereg, cal, pilot_hash)
            report.update(calib_report_sha256=cal)
            if mode == "pilot":
                pilot(envs, search, report)
            else:
                report.update(pilot_report_sha256=pilot_hash, phase1="STARTED", phase2="NOT_RUN")
                frozen = phase_one(envs, guard, payload, report, search, audit)
                phase_two(envs, frozen, refs, report)
    except Exception as exc:
        code = str(exc)
        report["exception"] = type(exc).__name__
        sel.fail(report, code if isinstance(exc, ir.Fault) and code in sel.B2_ERRORS else "RUNTIME_INTERNAL_ERROR")
    finally:
        report["ledgers"] = dict(search_ledger=asdict(search), calibration_ledger=asdict(calibration),
                                 wiring_audit_ledger=asdict(audit), reference_and_causal_ledger=asdict(refs))
        if mode == "run":
            report["b2_overall_status"] = sel.overall(report)
        try:
            print(name, iso.save(name, report), report["primary_error"])
        except (OSError, ir.Fault) as exc:
            print(iso.VIOLATION, exc, file=sys.stderr)
            raise SystemExit(1) from exc
    return int(not (report["primary_error"] == "NONE" and
                   (report.get("b2_overall_status") == "B2_PASS" or
                    report.get("headroom_status") == "HEADROOM_CONFIRMED" or report.get("time_gate") == "PASS")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("calib","pilot","run"), required=True)
    parser.add_argument("--expected-calib-sha256")
    parser.add_argument("--expected-pilot-sha256")
    args = parser.parse_args()
    sys.exit(execute(args.mode, args.expected_calib_sha256, args.expected_pilot_sha256))
