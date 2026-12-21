from __future__ import annotations

from dataclasses import asdict, dataclass, field
from random import Random
from statistics import fmean
from typing import Any

from .ir_spec import Block, BudgetLedger, Fault, InvalidCandidateFault, OpsLimitExceeded, canonical, digest
from .meta_policy import (
    FEEDBACK,
    OE,
    Decision,
    Genome,
    Policy,
    Pruning,
    lower,
    probes,
    rank,
)
from .runtime import (
    BATCH_SIZE, TRACK1_CANDIDATES, TRACK1_ROUNDS, DomainAdapter, SearchLedger, evaluate, parity,
)

CONTROLS = ("CONST", "SHUFFLE")
Scores = tuple[float, ...]


@dataclass
class TrueScoreStore:
    _raw: list[float] = field(default_factory=list)

    def add(self, x: float) -> None:
        self._raw.append(x)

    def values(self) -> Scores:
        return tuple(self._raw)

    def signal(self, condition: str) -> Scores:
        return transform(self.values(), condition)


def transform(s: Scores, condition: str) -> Scores:
    if condition == "NORMAL":
        return s
    if condition == "CONST":
        return (0.0,) * len(s)
    if condition != "SHUFFLE":
        raise ValueError(condition)
    winner = rank(s)[0]
    for k in range(1, len(s)):
        shifted = s[k:] + s[:k]
        if rank(shifted)[0] != winner:
            return shifted
    return s


@dataclass(frozen=True)
class Snapshot:
    truth: Scores
    state: Decision
    u: float
    actual: Decision
    rng_state: object
    history_genomes: tuple[Genome, ...]
    actual_next_batch: tuple[Genome, ...]


@dataclass
class Trace:
    candidates: list[Block]
    truth: Scores
    selected: int
    snapshots: list[Snapshot]
    ledger: BudgetLedger
    pruning: Pruning

    @property
    def best(self) -> Block:
        return self.candidates[self.selected]


def search(
    arm: str,
    adapter: DomainAdapter,
    seeds: tuple[int, ...],
    seed: int,
    ledger: BudgetLedger,
    n: int = TRACK1_CANDIDATES,
    condition: str = "NORMAL",
    cap: int | None = None,
) -> Trace:
    if not seeds:
        raise Fault("PARITY_BROKEN")
    policy = Policy(
        arm, adapter.obs_dim, seed, probes(adapter) if arm == OE else (), ledger
    )
    policy.pruning.cap = cap
    rng = Random(10000 + seed)
    state = Decision()
    history: list[Genome] = []
    blocks: list[Block] = []
    store = TrueScoreStore()
    snaps: list[Snapshot] = []
    pending: tuple[Scores, Decision, float, Decision] | None = None
    for start in range(0, n, BATCH_SIZE):
        if cap is not None and ledger.total_ir_ops >= cap:
            break
        if pending is not None:
            rng_state = policy.r.getstate()
            prior = tuple(history)
        try:
            batch = policy.batch(state, history)
        except InvalidCandidateFault:
            ledger.invalid_candidates += 1
            raise
        except OpsLimitExceeded:
            if cap is None or ledger.total_ir_ops < cap:
                raise
            break
        if pending is not None:
            snaps.append(Snapshot(*pending, rng_state, prior, tuple(batch)))
        for g in batch:
            try:
                b = lower(g)
                rewards = []
                for s in seeds:
                    limit = (
                        200000
                        if cap is None
                        else min(200000, cap - ledger.total_ir_ops)
                    )
                    if limit <= 0:
                        raise OpsLimitExceeded()
                    rewards.append(evaluate(b, adapter, s, ledger, limit=limit).reward)
            except OpsLimitExceeded:
                if cap is None or ledger.total_ir_ops < cap:
                    raise
                break
            except InvalidCandidateFault:
                ledger.invalid_candidates += 1
                raise
            if isinstance(ledger, SearchLedger):
                ledger.evaluated_candidates += 1
                ledger.unfinished_candidates -= 1
            history.append(g)
            blocks.append(b)
            store.add(fmean(rewards))
        if len(history) < start + BATCH_SIZE:
            break
        if start + BATCH_SIZE < n and arm in FEEDBACK:
            u = rng.random()
            nxt = policy.decide(store.signal(condition), state, u)
            pending = (store.values(), state, u, nxt)
            state = nxt
    if isinstance(ledger, SearchLedger):
        ledger.check_balance()
        if (cap is None or ledger.total_ir_ops < cap or len(blocks) == n) and (
            ledger.evaluated_candidates != n or ledger.unfinished_candidates != 0
        ):
            raise Fault("PARITY_BROKEN")
    if cap is None and arm != OE:
        parity(ledger, n, len(seeds))
    if not blocks:
        raise Fault("NO_COMPLETE_CANDIDATE")
    return Trace(
        blocks,
        store.values(),
        rank(store.signal(condition))[0],
        snaps,
        ledger,
        policy.pruning,
    )


def informative_case(scores: Scores, control: str, width: int = 1) -> bool:
    other = transform(scores, control)
    return scores != other and rank(scores)[:width] != rank(other)[:width]


def cell(valid: int, diff: int, mismatch: bool = False) -> str:
    if mismatch or (valid and not diff):
        return "CELL_FAIL"
    return "CELL_PASS" if valid else "CELL_INCONCLUSIVE"


def aggregate_cells(cells: list[dict[str, Any]]) -> str:
    codes = {c["status"] for c in cells}
    if "CELL_FAIL" in codes:
        return "WIRING_FAIL"
    return (
        "WIRING_INCONCLUSIVE"
        if not codes or "CELL_INCONCLUSIVE" in codes
        else "WIRING_PASS"
    )


def inspect_trace(
    arm: str, t: Trace, adapter: DomainAdapter, seed: int, wiring_audit_ledger: BudgetLedger
) -> list[dict[str, Any]]:
    if wiring_audit_ledger is t.ledger:
        raise Fault("PARITY_BROKEN")
    policy = Policy(arm, adapter.obs_dim, seed, (), wiring_audit_ledger)
    cells = []

    def replay(snap: Snapshot, decision: Decision) -> tuple[Genome, ...]:
        policy.r.setstate(snap.rng_state)
        return tuple(policy.batch(decision, list(snap.history_genomes)))

    if arm in FEEDBACK:
        failure = [dict(process="SEARCH_WIRING", control="NORMAL", informative_count=0,
                        diff_count=0, status="CELL_FAIL")]
        if len(t.snapshots) != TRACK1_ROUNDS - 1:
            return failure
        for index, snap in enumerate(t.snapshots, 1):
            if (len(snap.history_genomes) != index * BATCH_SIZE
                    or policy.decide(snap.truth, snap.state, snap.u) != snap.actual
                    or replay(snap, snap.actual) != snap.actual_next_batch):
                return failure
    for control in CONTROLS:
        if arm in FEEDBACK:
            valid = diff = 0
            for snap in t.snapshots:
                s = snap.truth
                normal = snap.actual
                alt = policy.decide(transform(s, control), snap.state, snap.u)
                alternative = replay(snap, alt)
                if informative_case(
                    s, control, len(normal.parents) if normal.incumbent < 0 else 1
                ):
                    valid += 1
                    diff += int(
                        (normal.parents, normal.sigma) != (alt.parents, alt.sigma)
                        and alternative != snap.actual_next_batch
                    )
            cells.append(
                dict(
                    process="SEARCH_WIRING",
                    control=control,
                    informative_count=valid,
                    diff_count=diff,
                    status=cell(valid, diff),
                )
            )
        valid = int(informative_case(t.truth, control))
        diff = int(t.selected != rank(transform(t.truth, control))[0])
        cells.append(
            dict(
                process="FINAL_WIRING",
                control=control,
                informative_count=valid,
                diff_count=diff,
                status=cell(valid, diff, t.selected != rank(t.truth)[0]),
            )
        )
    return cells


def effects(data: dict[str, list[Trace]], feedback: bool) -> dict[str, Any]:
    metrics = ("S_final", "S_best_gen") if feedback else ("S_final",)
    means = {
        k: {
            "S_final": fmean(t.truth[t.selected] for t in ts),
            "S_best_gen": fmean(max(t.truth) for t in ts),
        }
        for k, ts in data.items()
    }
    checks = {
        m + "/" + c: means["NORMAL"][m] > means[c][m] for m in metrics for c in CONTROLS
    }
    return dict(means=means, checks=checks, passed=all(checks.values()))


def audit(
    arm: str,
    adapters: dict[str, DomainAdapter],
    seeds: tuple[int, ...],
    search_seeds: tuple[int, ...],
    ledger: BudgetLedger,
    expected: dict[tuple[str, int], str] | None = None,
) -> dict[str, Any]:
    data: dict[str, dict[str, list[Trace]]] = {}
    cells = []
    for e, a in adapters.items():
        data[e] = {k: [] for k in ("NORMAL", *CONTROLS)}
        for seed in search_seeds:
            for k in ("NORMAL",) if arm in FEEDBACK else ("NORMAL", *CONTROLS):
                costs = BudgetLedger()
                try:
                    t = search(arm, a, seeds, seed, costs, condition=k)
                finally:
                    ledger.merge(costs)
                data[e][k].append(t)
            t = data[e]["NORMAL"][-1]
            mismatch = (
                expected is not None
                and digest(canonical(asdict(t.best))) != expected[e, seed]
            )
            if arm not in FEEDBACK:
                mismatch |= any(
                    t.candidates != data[e][c][-1].candidates for c in CONTROLS
                )
            for row in inspect_trace(arm, t, a, seed, ledger):
                if mismatch:
                    row["status"] = "CELL_FAIL"
                cells.append(dict(env=e, seed=seed, **row))
                if row["control"] == "NORMAL" and row["status"] == "CELL_FAIL":
                    return dict(wiring="WIRING_FAIL", cells=cells, effect="NOT_RUN", eligible=False)
    wiring = aggregate_cells(cells)
    if wiring != "WIRING_PASS":
        return dict(wiring=wiring, cells=cells, effect="NOT_RUN", eligible=False)
    if arm in FEEDBACK:
        for e, a in adapters.items():
            for c in CONTROLS:
                for seed in search_seeds:
                    costs = BudgetLedger()
                    try:
                        data[e][c].append(
                            search(arm, a, seeds, seed, costs, condition=c)
                        )
                    finally:
                        ledger.merge(costs)
    results = {e: effects(rows, arm in FEEDBACK) for e, rows in data.items()}
    ok = all(r["passed"] for r in results.values())
    return dict(
        wiring=wiring,
        cells=cells,
        effect="EFFECT_PASS" if ok else "EFFECT_FAIL",
        eligible=ok,
        by_env=results,
    )
