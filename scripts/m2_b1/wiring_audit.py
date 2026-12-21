"""Counterfactual decision checks are independent of full trajectory effects."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from random import Random
from statistics import fmean
from typing import Callable, Iterable, Sequence

from .ir_spec import BudgetLedger
from .search_arms import (
    AST,
    BATCH,
    DAG,
    FEEDBACK,
    SA,
    Candidate,
    Decision,
    Pruning,
    Scores,
    Snapshot,
    Ranked,
    decide,
    proposals,
    ranking,
)

CONDITIONS = ("NORMAL", "CONST", "SHUFFLE")
CONTROLS = CONDITIONS[1:]
SEARCH = "SEARCH_WIRING"
FINAL = "FINAL_WIRING"
Evaluator = Callable[[Candidate], float]
Policy = Callable[[Snapshot, Scores], Decision]


@dataclass
class TrueScoreStore:
    _values: dict[int, float] = field(default_factory=dict)

    def put(self, c: Candidate, value: float) -> None:
        if c.j in self._values:
            raise ValueError("repeated evaluation slot")
        self._values[c.j] = value

    def scores(self) -> Scores:
        return tuple(self._values[i] for i in range(len(self._values)))


def transform(s: Scores, condition: str, gp: bool = False) -> Scores:
    if condition == "NORMAL":
        return s
    if condition == "CONST":
        return (0.0,) * len(s)
    if condition != "SHUFFLE":
        raise ValueError(condition)
    original = ranking(s)
    fallback = s
    for k in range(1, len(s)):
        shifted = s[-k:] + s[:-k]
        if shifted == s:
            continue
        rank = ranking(shifted)
        if rank[0] != original[0]:
            return shifted
        if gp and fallback == s and rank != original:
            fallback = shifted
    return fallback


def informative_case(
    s: Scores, d: str, arm: str, process: str, parent: float | None = None
) -> bool:
    if max(s) - min(s) <= 1e-9:
        return False
    gp = arm in (AST, DAG) and process == SEARCH
    changed = transform(s, d, gp)
    before, after = ranking(s), ranking(changed)
    if gp:
        return before != after
    if before[0] != after[0]:
        return True
    return (
        d == "CONST"
        and process == SEARCH
        and arm == SA
        and parent is not None
        and s[before[0]] != parent
    )


def select_id(scores: Scores) -> int:
    return ranking(scores)[0]


@dataclass(frozen=True)
class Trace:
    arm: str
    candidates: tuple[Candidate, ...]
    snapshots: tuple[Snapshot, ...]
    truth: Scores
    selected: int

    @property
    def best(self) -> Candidate:
        return self.candidates[self.selected]


def search(
    arm: str,
    seed: int,
    count: int,
    evaluate: Evaluator,
    ledger: BudgetLedger,
    pruned: Pruning,
    condition: str = "NORMAL",
    policy: Policy = decide,
) -> Trace:
    if count <= 0 or count % BATCH:
        raise ValueError("incomplete batch")
    stream = proposals(arm, seed, ledger, pruned)
    rng = Random(seed)
    state = rng.getstate()
    parents: tuple[Ranked, ...] = ()
    candidates: list[Candidate] = []
    saved: list[Snapshot] = []
    store = TrueScoreStore()
    batch = tuple(next(stream) for _ in range(BATCH))
    for r in range(1, count // BATCH + 1):
        for c in batch:
            store.put(c, evaluate(c))
            candidates.append(c)
        if r == count // BATCH:
            break
        if arm not in FEEDBACK:
            batch = tuple(next(stream) for _ in range(BATCH))
            continue
        raw = store.scores()[-BATCH:]
        snapshot = Snapshot(arm, r, batch, parents, state, raw)
        saved.append(snapshot)
        # The policy never sees the store or the unmodified score field.
        step = policy(replace(snapshot, raw=()), transform(raw, condition, arm in (AST, DAG)))
        parents, batch, state = step.parents, step.batch, step.rng_state
    truth = store.scores()
    winner = select_id(transform(truth, condition))
    return Trace(arm, tuple(candidates), tuple(saved), truth, winner)


@dataclass(frozen=True)
class Cell:
    trial: int
    control: str
    process: str
    informative_count: int
    diff_count: int
    mismatch: bool = False

    @property
    def status(self) -> str:
        if self.mismatch:
            return "CELL_FAIL"
        if not self.informative_count:
            return "CELL_INCONCLUSIVE"
        return "CELL_PASS" if self.diff_count else "CELL_FAIL"


def aggregate_cells(cells: Iterable[Cell]) -> str:
    states = {cell.status for cell in cells}
    if "CELL_FAIL" in states:
        return "WIRING_FAIL"
    if not states or "CELL_INCONCLUSIVE" in states:
        return "WIRING_INCONCLUSIVE"
    return "WIRING_PASS"


def inspect_trace(
    trace: Trace, trial: int, policy: Policy = decide, sequences: Sequence[tuple[str, ...]] = ()
) -> list[Cell]:
    cells: list[Cell] = []
    for d in CONTROLS:
        if trace.arm in FEEDBACK:
            informative = diff = 0
            for snap in trace.snapshots:
                parent = snap.parents[0].score if snap.parents else None
                if not informative_case(snap.raw, d, trace.arm, SEARCH, parent):
                    continue
                informative += 1
                view = replace(snap, raw=())
                actual = policy(view, snap.raw)
                changed = policy(view, transform(snap.raw, d, trace.arm in (AST, DAG)))
                diff += int(actual.observable() != changed.observable())
            cells.append(Cell(trial, d, SEARCH, informative, diff))
        valid = informative_case(trace.truth, d, trace.arm, FINAL)
        shifted = select_id(transform(trace.truth, d))
        mismatch = trace.arm not in FEEDBACK and (
            len(sequences) != 3
            or any(seq != tuple(c.sha for c in trace.candidates) for seq in sequences)
        )
        cells.append(
            Cell(trial, d, FINAL, int(valid), int(valid and shifted != trace.selected), mismatch)
        )
    return cells


@dataclass(frozen=True)
class Audit:
    wiring: str
    effect: str
    cells: tuple[Cell, ...]
    means: dict[str, dict[str, float]]

    @property
    def eligible(self) -> bool:
        return self.wiring == "WIRING_PASS" and self.effect == "EFFECT_PASS"


def audit(arm: str, run: Callable[[int, str], Trace]) -> Audit:
    normal = [run(k, "NORMAL") for k in range(6)]
    data = {"NORMAL": normal}
    cells: list[Cell] = []
    if arm not in FEEDBACK:
        # Verify the ordered candidate lists without additional objective calls.
        for d in CONTROLS:
            data[d] = []
            for k, t in enumerate(normal):
                stream = proposals(arm, k % 3, BudgetLedger(), Pruning())
                candidates = tuple(next(stream) for _ in range(128))
                data[d].append(
                    replace(t, candidates=candidates, selected=select_id(transform(t.truth, d)))
                )
    for k, t in enumerate(normal):
        sequences = [tuple(c.sha for c in trials[k].candidates) for trials in data.values()]
        cells.extend(inspect_trace(t, k, sequences=sequences))
    wiring = aggregate_cells(cells)
    if wiring != "WIRING_PASS":
        return Audit(
            wiring,
            "EFFECT_INCONCLUSIVE" if wiring == "WIRING_INCONCLUSIVE" else "NOT_RUN",
            tuple(cells),
            {},
        )
    if arm in FEEDBACK:
        for d in CONTROLS:
            data[d] = [run(k, d) for k in range(6)]
    means = {
        d: {
            "S_final": fmean(t.truth[t.selected] for t in trials),
            "S_best_gen": fmean(max(t.truth) for t in trials),
        }
        for d, trials in data.items()
    }
    metrics = ("S_final", "S_best_gen") if arm in FEEDBACK else ("S_final",)
    ok = all(means["NORMAL"][m] > means[d][m] for d in CONTROLS for m in metrics)
    return Audit(wiring, "EFFECT_PASS" if ok else "EFFECT_FAIL", tuple(cells), means)
