# ruff: noqa: E402 -- activate the guard before importing the runtime.
from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.m2_b1_sym.isolation import (
    CAL,
    CODE,
    FRO,
    MAN,
    OUT,
    PIL,
    REP,
    Guard,
    Violation,
    audit_sources,
)


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("calib", "pilot", "run"), required=True)
    p.add_argument("--expected-calib-sha256")
    p.add_argument("--expected-pilot-sha256")
    return p.parse_args()


if __name__ == "__main__":
    cli = arguments()
    active_guard = Guard(cli.mode)
    try:
        active_guard.install()
    except Violation:
        sys.exit("ISOLATION_VIOLATION")

from scripts.m2_b1_sym.adapters import (
    BOUNDS,
    DT,
    OSCILLATOR,
    CALIB_SEEDS,
    CONSTANTS,
    ENV_INDEX,
    LIMITS,
    QUERY_SEEDS,
    RANDOM_ACT_SEED_BASE,
    REF,
    REF_CONTROL_IR,
    SEARCH_SEEDS,
    SUPPORT_SEEDS,
    Adapter,
)
from scripts.m2_core import selection as sel
from scripts.m2_core.ir_spec import (
    Block,
    BudgetLedger,
    Fault,
    InvalidCandidateFault,
    Node,
    canonical,
    digest,
    measure_ir_structure,
    validate,
)
from scripts.m2_core.meta_policy import (
    ARMS,
    ENUM,
    OE,
    OE_AUDIT_PROBE_SEED,
    OE_SEARCH_PROBE_SEED,
    RANDOM,
    SA,
    Decision,
    Policy,
    lower,
    probes,
)
from scripts.m2_core.runtime import (
    BATCH_SIZE, TRACK1_CANDIDATES, TRACK1_ROUNDS, Episode, Ledgers, SearchLedger,
    differences, donors, evaluate,
)
from scripts.m2_core.wiring_audit import audit, search

Data = dict[str, Any]
TRACK1 = ARMS[:5]
PILOT_CANDIDATES = 16
PILOT_FACTOR = TRACK1_CANDIDATES // PILOT_CANDIDATES
T2B = (ENUM + "_2b", OE + "_2b")
T2 = (OE, *T2B)
MISMATCH = "PREREQ_MISSING_OR_HASH_MISMATCH"
GATE = "PREREQ_GATE_FAILED"
FATAL = ("ISOLATION_VIOLATION", "ENV_NON_FINITE")


def validate_seeds() -> None:
    groups = (CALIB_SEEDS, SUPPORT_SEEDS, QUERY_SEEDS, SEARCH_SEEDS)
    if tuple(map(len, groups)) != (16, 8, 16, 3) or any(
        type(s) is not int for group in groups for s in group
    ) or len(set().union(*groups)) != 43:
        raise Fault("PARITY_BROKEN")


def registration(g: Guard) -> Data:
    validate_seeds()
    audit_sources()
    source = {
        p.parent.name + "/" + p.name: digest(p.read_bytes())
        for folder in CODE
        for p in sorted(folder.glob("*.py"))
    }
    return dict(
        version="b1_sym_v1",
        normalization=dict(calib="base_cal", phase2="base_query",
                           formula="100*(mean_reward-base)/(ref-base)",
                           base="max_mean_constant_or_random", random_range=(-4.0, 4.0)),
        dt=DT,
        stateful_envs=(OSCILLATOR,),
        track1=TRACK1,
        track2=T2,
        python=sys.version.split()[0],
        dependencies=g.hashes,
        source=source,
        env=ENV_INDEX,
        steps=LIMITS,
        bounds=BOUNDS,
        refs=REF,
        actions=CONSTANTS,
        seeds=dict(
            support=SUPPORT_SEEDS,
            calibration=CALIB_SEEDS,
            query=QUERY_SEEDS,
            search=SEARCH_SEEDS,
            random=RANDOM_ACT_SEED_BASE,
            oe=[OE_SEARCH_PROBE_SEED, OE_AUDIT_PROBE_SEED],
        ),
        limits=[48, 4096, 200000],
        batch=BATCH_SIZE,
        iterations=[PILOT_CANDIDATES // BATCH_SIZE, TRACK1_ROUNDS],
        track2_evaluated_limit=TRACK1_CANDIDATES,
        track2b_ops_multiplier=PILOT_FACTOR,
        pilot_seconds=1800,
        thresholds=[50, 3, 5, -1, 1],
        order=sel.ORDER,
        errors=sel.ERRORS,
        controls=sel.MODES,
        arms=ARMS,
    )


def read_checked(path: Path, h: str | None) -> Data:
    try:
        raw = path.read_bytes()
        if h != digest(raw):
            raise Fault(MISMATCH)
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise Fault(MISMATCH)
        return result
    except Violation:
        raise
    except (OSError, ValueError) as exc:
        raise Fault(MISMATCH) from exc


def check_caps(pilot: Data) -> dict[str, int]:
    try:
        caps = pilot["B_ops_total_by_env"]
        arms = pilot["arms"][ENUM]
        if (
            not isinstance(caps, dict)
            or not isinstance(arms, dict)
            or set(caps) != set(ENV_INDEX)
            or set(arms) != set(ENV_INDEX)
        ):
            raise Fault(GATE)
        for e, cap in caps.items():
            raw = arms[e]["ledger"]["total_ir_ops"]
            if (
                type(raw) is not int
                or type(cap) is not int
                or raw <= 0
                or cap <= 0
                or cap != PILOT_FACTOR * raw
            ):
                raise Fault(GATE)
        return dict(caps)
    except (KeyError, TypeError) as exc:
        raise Fault(GATE) from exc


def preflight(
    out: Path,
    prereg: str,
    cal_hash: str | None,
    pilot_hash: str | None = None,
    run: bool = True,
) -> dict[str, int]:
    cal = read_checked(out / CAL, cal_hash)
    if cal.get("prereg_hash") != prereg:
        raise Fault(MISMATCH)
    if run:
        p = read_checked(out / PIL, pilot_hash)
        if p.get("prereg_hash") != prereg or p.get("calib_report_sha256") != cal_hash:
            raise Fault(MISMATCH)
    counts = cal.get("calibration_ledger")
    if (not isinstance(counts, dict) or counts.get("actual_episode_evals") != 192
            or counts.get("actual_env_resets") != 192
            or cal.get("primary_error") != "NONE"
            or cal.get("headroom_status") != "HEADROOM_CONFIRMED"):
        raise Fault(GATE)
    if not run:
        return {}
    seconds = p.get("estimated_seconds")
    if (p.get("primary_error") != "NONE" or p.get("time_gate") != "PASS"
            or p.get("track1_parity") is not True or type(seconds) not in (int, float)
            or not 0 <= seconds <= 1800):
        raise Fault(GATE)
    return check_caps(p)


def references(a: Adapter, seeds: tuple[int, ...], costs: BudgetLedger) -> Data:
    rows = [[a.baseline(s, k, costs) for s in seeds] for k in (*CONSTANTS[a.e], None)]
    base = sel.baseline(rows)
    sel.scale(base, base, REF[a.e])
    return dict(
        rows=rows,
        base=base,
        constant=max(map(fmean, rows[:-1])),
        random=fmean(rows[-1]),
    )


def reference_score(a: Adapter, seeds: tuple[int, ...], costs: BudgetLedger, base: float) -> Data:
    b = REF_CONTROL_IR(a.e)
    raw = [evaluate(b, a, s, costs).reward for s in seeds]
    return dict(
        raw=raw,
        score=sel.scale(fmean(raw), base, REF[a.e]),
        structure=measure_ir_structure(b),
        sha256=digest(canonical(asdict(b))),
    )


def reachable(arm: str, a: Adapter, costs: BudgetLedger) -> bool:
    found: set[str] = set()
    axes: set[int] = set()
    slots: set[int] = set()
    for seed in SEARCH_SEEDS:
        p = Policy(arm, a.obs_dim, seed, probes(a) if arm == OE else (), costs)
        for _ in range(4):
            for g in p.batch(Decision(), []):
                b = lower(g)
                found.update(n.op for n in b.nodes)
                slots.update(i for i, j in enumerate(b.outputs[:6]) if i != j)
                for node in b.nodes:
                    if node.op == "vec_get" and node.args[0] == 6:
                        axes.add(int(b.nodes[node.args[1] - 8].literal))
                if "if_else" in found and len(axes) > 1 and len(slots) >= 2:
                    return True
    return False


def calibration(
    adapters: dict[str, Adapter], costs: BudgetLedger, result: Data
) -> None:
    result["headroom_status"] = "SYNTAX_OR_EXEC_FAIL"
    grammar = {
        arm: {e: reachable(arm, a, costs) for e, a in adapters.items()} for arm in ARMS
    }
    result["grammar"] = grammar
    if not all(all(r.values()) for r in grammar.values()):
        return
    try:
        values = {e: references(a, CALIB_SEEDS, costs) for e, a in adapters.items()}
        for e, a in adapters.items():
            values[e]["control"] = reference_score(a, CALIB_SEEDS, costs, values[e]["base"])
    except Fault as exc:
        if str(exc) in ("INVALID_SCALE_DENOMINATOR", "ENV_NON_FINITE"):
            result["headroom_status"] = "SCALE_INVALID"
        raise
    if costs.actual_episode_evals != 192 or costs.actual_env_resets != 192:
        raise Fault("PARITY_BROKEN")
    scores = {e: v["control"]["score"] for e, v in values.items()}
    low = min(scores.values())
    result.update(
        references=values,
        S_cal=scores,
        headroom_status="HEADROOM_CONFIRMED"
        if low >= 50
        else "HEADROOM_MARGINAL"
        if low > 0
        else "HEADROOM_NONE",
    )


def pilot(adapters: dict[str, Adapter], result: Data) -> None:
    result.update(arms={}, track1_parity=False, time_gate="NOT_RUN")
    estimate = 0.0
    for arm in ARMS:
        rows = result["arms"][arm] = {}
        for e, a in adapters.items():
            costs, proxy = SearchLedger(), BudgetLedger()
            start = perf_counter()
            try:
                t = search(arm, a, SUPPORT_SEEDS, 0, costs, PILOT_CANDIDATES)
                middle = perf_counter()
                for seed in SUPPORT_SEEDS * 2:
                    evaluate(t.best, a, seed, proxy, True)
                end = perf_counter()
                if proxy.actual_episode_evals != 16 or proxy.actual_env_resets != 16:
                    raise Fault("PARITY_BROKEN")
            finally:
                rows[e] = dict(ledger=asdict(costs), query_proxy=asdict(proxy))
            # Main, three audit trajectories, and both capped enumeration variants.
            estimate += 3 * (
                (middle - start) * PILOT_FACTOR * (4 + int(arm in (ENUM, OE)))
                + (end - middle) * (1 + int(arm in (ENUM, OE)) + 4 / 6)
            )
            rows[e].update(search_seconds=middle - start, proxy_seconds=end - middle)
    result["B_ops_total_by_env"] = {
        e: PILOT_FACTOR * result["arms"][ENUM][e]["ledger"]["total_ir_ops"] for e in adapters
    }
    check_caps(result)
    result.update(
        track1_parity=True,
        estimated_seconds=estimate,
        time_gate="PASS" if estimate <= 1800 else "PILOT_TIME_GATE_EXCEEDED",
    )


def label(arm: str, e: str, s: int) -> str:
    return f"{arm}/{e}/{s}"


def missing(reason: str) -> Data:
    return dict(
        has_candidate=False,
        candidate_status="MISSING",
        failure_reason=reason,
        ir=None,
        sha256=None,
        j=None,
    )


def phase_one(
    adapters: dict[str, Adapter], caps: dict[str, int], ledgers: Ledgers, result: Data
) -> Data:
    frozen: Data = {}
    result.update(trials={}, oe={})
    for arm in (*TRACK1, *T2):
        for e, a in adapters.items():
            for seed in SEARCH_SEEDS:
                name = label(arm, e, seed)
                costs = SearchLedger()
                try:
                    t = search(
                        arm.removesuffix("_2b"),
                        a,
                        SUPPORT_SEEDS,
                        seed,
                        costs,
                        cap=caps[e] if arm in T2B else None,
                    )
                    ir = asdict(t.best)
                    frozen[name] = dict(
                        has_candidate=True,
                        candidate_status="FROZEN",
                        failure_reason=None,
                        ir=ir,
                        sha256=digest(canonical(ir)),
                        j=t.selected,
                    )
                    if arm in (OE, OE + "_2b"):
                        result["oe"][name] = t.pruning.audit(a, ledgers.oe_audit_ledger)
                except Fault as exc:
                    if arm in TRACK1 or str(exc) in FATAL:
                        raise
                    frozen[name] = missing(str(exc))
                finally:
                    costs.check_balance()
                    result["trials"][name] = asdict(costs)
                    ledgers.search_ledger.merge(costs)
    return frozen


def wiring(
    adapters: dict[str, Adapter], frozen: Data, costs: BudgetLedger, result: Data
) -> dict[str, bool]:
    eligible: dict[str, bool] = {}
    result["wiring"] = {}
    for arm in ARMS:
        entries = {
            (e, s): frozen[label(arm, e, s)]["sha256"]
            for e in adapters
            for s in SEARCH_SEEDS
        }
        try:
            if not all(entries.values()):
                raise Fault("NO_COMPLETE_CANDIDATE")
            row = audit(arm, adapters, SUPPORT_SEEDS, SEARCH_SEEDS, costs, entries)
        except Fault as exc:
            if arm != OE or str(exc) in FATAL:
                raise
            row = dict(
                wiring="NOT_RUN", effect="NOT_RUN", eligible=False, error=str(exc)
            )
        result["wiring"][arm] = row
        eligible[arm] = row["eligible"]
        if arm in (SA, RANDOM) and not eligible[arm]:
            raise Fault("BASELINE_INELIGIBLE")
    sel.check_controls(eligible)
    return eligible


def unpack(ir: Data) -> Block:
    return Block(
        tuple(
            Node(
                n["op"],
                tuple(n["args"]),
                n["literal"],
                unpack(n["body"]) if n["body"] else None,
            )
            for n in ir["nodes"]
        ),
        tuple(ir["outputs"]),
        ir["inputs"],
    )


def thaw(row: Data) -> Block:
    if digest(canonical(row["ir"])) != row["sha256"]:
        raise Fault(MISMATCH)
    return validate(unpack(row["ir"]))


def assess(
    row: Data, a: Adapter, base: float, costs: BudgetLedger
) -> tuple[Data, list[Episode]]:
    if not row["has_candidate"]:
        return dict(query_status="NOT_RUN", raw_reward=None, score=None), []
    b = thaw(row)
    episodes = [evaluate(b, a, s, costs, True) for s in QUERY_SEEDS]
    raw = [t.reward for t in episodes]
    return dict(
        query_status="OK",
        raw_reward=raw,
        score=sel.scale(fmean(raw), base, REF[a.e]),
        size=measure_ir_structure(b)["N_uniq"],
    ), episodes


def summarize(arm: str, rows: Data, trials: Data, eligible: bool) -> Data:
    items = [label(arm, e, s) for e in ENV_INDEX for s in SEARCH_SEEDS]
    if any(rows[i]["query_status"] != "OK" for i in items) or (
        arm == OE and not eligible
    ):
        if arm in TRACK1:
            raise Fault("PARITY_BROKEN")
        return dict(Q_e=None, sigma_e=None, Q_mean=None, worst=None, eligible=False)
    return sel.aggregate(
        {e: [rows[label(arm, e, s)]["score"] for s in SEARCH_SEEDS] for e in ENV_INDEX},
        sum(trials[i]["total_ir_ops"] for i in items),
        fmean(rows[i]["size"] for i in items),
        eligible,
    )


def track2(stats: Data) -> Data:
    out: Data = {}
    for k, x, y in (("track2a", OE, ENUM), ("track2b", OE + "_2b", ENUM + "_2b")):
        a, b = stats[x]["Q_mean"], stats[y]["Q_mean"]
        valid = a is not None and b is not None
        out[k + "_status"] = "VALID" if valid else "INVALID"
        out[k + "_difference"] = a - b if valid else None
    return out


def query(
    adapters: dict[str, Adapter],
    frozen: Data,
    costs: BudgetLedger,
    result: Data,
    eligible: dict[str, bool],
) -> dict[str, list[Episode]]:
    refs = {e: references(a, QUERY_SEEDS, costs) for e, a in adapters.items()}
    result["references"] = refs
    for e, a in adapters.items():
        refs[e]["control"] = reference_score(a, QUERY_SEEDS, costs, refs[e]["base"])
    traces: dict[str, list[Episode]] = {}
    rows = result["query"] = {}
    stats = result["stats"] = {}
    for arm in (*TRACK1, *T2):
        for e, a in adapters.items():
            for s in SEARCH_SEEDS:
                k = label(arm, e, s)
                try:
                    rows[k], traces[k] = assess(frozen[k], a, refs[e]["base"], costs)
                except Fault as exc:
                    if arm in TRACK1 or str(exc) in (*FATAL, MISMATCH):
                        raise
                    rows[k] = dict(
                        query_status="INVALID_EXECUTION",
                        raw_reward=None,
                        score=None,
                        error=str(exc),
                    )
        stats[arm] = summarize(arm, rows, result["trials"], eligible.get(arm, False))
    result.update(track2(stats))
    return traces


def causal(
    winner: str,
    adapters: dict[str, Adapter],
    frozen: Data,
    traces: dict[str, list[Episode]],
    costs: BudgetLedger,
    result: Data,
) -> None:
    means: Data = {}
    pairs: Data = {}
    for e, a in adapters.items():
        means[e] = {}
        ref = result["references"][e]
        for i, mode in enumerate(sel.MODES):
            by_seed = []
            for s in SEARCH_SEEDS:
                k = label(winner, e, s)
                normal = traces[k]
                if i < 2:
                    by_seed.append(
                        (
                            fmean(ep.reward for ep in normal)
                            - ref["constant" if i == 0 else "random"],
                            None,
                        )
                    )
                    continue
                block = thaw(frozen[k])
                deltas = []
                for q, seed in enumerate(QUERY_SEEDS):
                    donor = donors(normal, q, a.max_steps) if i == 4 else ()
                    alt = evaluate(block, a, seed, costs, True, mode, donor)
                    deltas.append(differences(normal[q], alt))
                pairs[k + "/" + mode] = deltas
                by_seed.append(
                    (fmean(v[0] for v in deltas), fmean(v[1] for v in deltas))
                )
            means[e][mode] = (
                fmean(v[0] for v in by_seed),
                None if i < 2 else fmean(v[1] for v in by_seed),
            )
    result["causal"] = dict(means=means, pairs=pairs)
    result["closed_loop_status"], result["state_contribution_status"] = (
        sel.causal_status(means, stateful_envs=(OSCILLATOR,))
    )


def run(
    g: Guard,
    registration_data: Data,
    cal_hash: str | None,
    pilot_hash: str | None,
    result: Data,
    ledgers: Ledgers,
    stack: ExitStack,
) -> None:
    prereg = digest(canonical(registration_data))
    caps = preflight(g.out, prereg, cal_hash, pilot_hash)
    g.close_inputs()
    adapters = open_envs(stack)
    probe_hashes = {
        e: [digest(canonical(probes(a, flag))) for flag in (False, True)]
        for e, a in adapters.items()
    }
    manifest = dict(
        prereg_hash=prereg,
        registration=registration_data,
        calib_report_sha256=cal_hash,
        pilot_report_sha256=pilot_hash,
        B_ops_total_by_env=caps,
        probe_hashes=probe_hashes,
        expected_match=True,
    )
    result["manifest_sha256"] = g.save(MAN, canonical(manifest))
    result["phase1"] = "STARTED"
    frozen = phase_one(adapters, caps, ledgers, result)
    result["phase1_frozen_sha256"] = g.save(
        FRO,
        canonical(dict(manifest_sha256=result["manifest_sha256"], candidates=frozen)),
    )
    result["phase1"] = "FROZEN"
    eligible = wiring(adapters, frozen, ledgers.wiring_audit_ledger, result)
    result["phase2"] = "STARTED"
    traces = query(
        adapters, frozen, ledgers.reference_and_causal_ledger, result, eligible
    )
    result["phase2"] = "DONE"
    winner = sel.select(result["stats"])
    result.update(
        selection_result="WINNER_SELECTED", winner=winner, comparison_validity="VALID"
    )
    causal(
        winner, adapters, frozen, traces, ledgers.reference_and_causal_ledger, result
    )


def open_envs(stack: ExitStack) -> dict[str, Adapter]:
    return {e: Adapter(e) for e in ENV_INDEX}


def main(g: Guard, cal_hash: str | None = None, pilot_hash: str | None = None) -> int:
    result = sel.initial()
    result.update(
        manifest_sha256=None,
        phase1_frozen_sha256=None,
        phase1="NOT_RUN",
        phase2="NOT_RUN",
        track2a_status="NOT_RUN",
        track2b_status="NOT_RUN",
    )
    ledgers = Ledgers()
    mode = g.mode
    try:
        g.verify()
        reg = registration(g)
        result["prereg_hash"] = digest(canonical(reg))
        with ExitStack() as stack:
            if mode == "calib":
                calibration(open_envs(stack), ledgers.calibration_ledger, result)
            elif mode == "pilot":
                preflight(g.out, result["prereg_hash"], cal_hash, run=False)
                result["calib_report_sha256"] = cal_hash
                g.close_inputs()
                pilot(open_envs(stack), result)
            else:
                run(g, reg, cal_hash, pilot_hash, result, ledgers, stack)
    except InvalidCandidateFault:
        sel.fail(result, "GENERATOR_INVALID_CANDIDATE")
    except Fault as exc:
        sel.fail(
            result,
            str(exc) if str(exc) in sel.ERRORS else "GENERATOR_INVALID_CANDIDATE",
        )
    except Violation:
        sel.fail(result, "ISOLATION_VIOLATION")
    if mode == "calib":
        result["calibration_ledger"] = asdict(ledgers.calibration_ledger)
    if mode == "run":
        result["ledgers"] = asdict(ledgers)
    try:
        g.verify()
        for name, k in ((MAN, "manifest_sha256"), (FRO, "phase1_frozen_sha256")):
            if result[k]:
                g.confirm(name, result[k])
    except (Violation, OSError):
        sel.fail(result, "ISOLATION_VIOLATION")
    name = {"calib": CAL, "pilot": PIL, "run": REP}[mode]
    h = g.save(name, canonical(result))
    print(mode.upper() + "_REPORT_SHA256=" + h)
    return int(
        result["primary_error"] != "NONE"
        or (mode == "calib" and result.get("headroom_status") != "HEADROOM_CONFIRMED")
        or (mode == "pilot" and result.get("time_gate") != "PASS")
    )


if __name__ == "__main__":
    try:
        if not OUT.exists():
            OUT.mkdir()
        sys.exit(
            main(active_guard, cli.expected_calib_sha256, cli.expected_pilot_sha256)
        )
    except Violation:
        sys.exit("ISOLATION_VIOLATION")
