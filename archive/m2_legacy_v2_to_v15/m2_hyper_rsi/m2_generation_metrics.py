"""Offline paired trajectory measurements. No experiment, promotion or phase authorization."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
from statistics import mean


@dataclass(frozen=True)
class Trace:
    block: str
    editor: str
    solver: str
    random_stream: str
    tasks: tuple[str, ...]
    # Row 0 is the common starting solver. Each later row is a precommitted checkpoint.
    outcomes: tuple[tuple[bool, ...], ...]
    cumulative: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Plan:
    editors: tuple[str, str]
    blocks: tuple[str, ...]
    primitives: tuple[str, ...]
    increment: tuple[int, ...]
    rounds: int
    task_count: int
    target: int


@dataclass(frozen=True)
class Contrast:
    before: float
    after: float
    wins: int
    losses: int
    ties: int
    p_two_sided: float


def _unique(names: tuple[str, ...]) -> bool:
    return bool(names) and len(set(names)) == len(names) and all(
        isinstance(name, str) and bool(name.strip()) for name in names
    )


def _validate(plan: Plan) -> None:
    if (len(plan.editors) != 2 or not all(map(_unique, (plan.editors, plan.blocks, plan.primitives)))
            or len(plan.increment) != len(plan.primitives)
            or any(type(v) is not int or v <= 0 for v in
                   (*plan.increment, plan.rounds, plan.task_count, plan.target))
            or not 1 < plan.target <= plan.task_count):
        raise ValueError("Invalid fixed plan")


def _score(plan: Plan, trace: Trace) -> tuple[float, int, int]:
    if (not trace.solver.strip() or not trace.random_stream.strip()
            or not _unique(trace.tasks) or len(trace.tasks) != plan.task_count
            or len(trace.outcomes) != plan.rounds + 1 or len(trace.cumulative) != plan.rounds + 1):
        raise ValueError("Incomplete trajectory")
    for k, (row, costs) in enumerate(zip(trace.outcomes, trace.cumulative, strict=True)):
        if len(row) != plan.task_count or any(type(x) is not bool for x in row):
            raise ValueError("Invalid or missing outcome")
        # Early stopping is inadmissible. Never impute a missing checkpoint.
        if any(type(x) is not int for x in costs) or costs != tuple(k * v for v in plan.increment):
            raise ValueError("Unequal primitive consumption")
    initial = trace.outcomes[0]
    if not 0 < sum(initial) < plan.target:
        raise ValueError("Need prior successes and an initially unmet target")
    counts = [sum(row) for row in trace.outcomes]
    sustained = 1 + max(i for i, count in enumerate(counts) if count < plan.target)
    preserved = all(all(row[i] for i, ok in enumerate(initial) if ok) for row in trace.outcomes[1:])
    return (counts[-1] - counts[0]) / plan.task_count, sustained, int(preserved)


def _contrast(old: tuple[float, ...], new: tuple[float, ...], direction: int) -> Contrast:
    diffs = [direction * (b - a) for a, b in zip(old, new, strict=True)]
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return Contrast(mean(old), mean(new), wins, losses, len(diffs) - n, min(1.0, 2 * tail / 2**n))


def compare(plan: Plan, pairs: tuple[tuple[Trace, Trace], ...]) -> dict[str, Contrast]:
    """Require disjoint blocks. Independence and unseen provenance still require external audit."""
    _validate(plan)
    if len(pairs) != len(plan.blocks):
        raise ValueError("Missing or extra block")
    seen: set[str] = set()
    streams: set[str] = set()
    scores: list[tuple[tuple[float, int, int], tuple[float, int, int]]] = []
    for block, (a, b) in zip(plan.blocks, pairs, strict=True):
        if (a.block != block or b.block != block or (a.editor, b.editor) != plan.editors
                or a.tasks != b.tasks or a.solver != b.solver or a.random_stream != b.random_stream
                or seen.intersection(a.tasks) or a.random_stream in streams):
            raise ValueError("Unpaired or reused block")
        left, right = _score(plan, a), _score(plan, b)
        if a.outcomes[0] != b.outcomes[0]:
            raise ValueError("Starting outcomes differ")
        seen.update(a.tasks)
        streams.add(a.random_stream)
        scores.append((left, right))
    return {
        key: _contrast(tuple(a[i] for a, _ in scores), tuple(b[i] for _, b in scores), direction)
        for i, (key, direction) in enumerate((("gain", 1), ("sustained_round", -1), ("no_regression", 1)))
    }
