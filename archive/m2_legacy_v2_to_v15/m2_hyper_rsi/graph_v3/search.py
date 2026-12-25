"""Cross-fitted program search over observation-dependent candidate acquisition rules."""

from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache
from math import isfinite
from typing import Callable, Literal
from statistics import mean

Vector = tuple[float, ...]
Row = tuple[Vector, ...]
Table = tuple[Row, ...]
Utility = Literal["improvement", "value", "best"]


@dataclass(frozen=True)
class Rule:
    fields: tuple[int, ...]
    neighbors: int
    utility: Utility


@dataclass(frozen=True)
class PathResult:
    probes: tuple[int, ...]
    winner: int

    def value(self, row: Row) -> float:
        return row[self.winner][0]


def validate(table: Table) -> None:
    if len(table) < 2 or len(table[0]) < 3 or not table[0][0]:
        raise ValueError("size")
    for r in table:
        if len(r) != len(table[0]) or any(
            len(v) != len(table[0][0]) or not all(map(isfinite, v)) for v in r
        ):
            raise ValueError("telemetry")


@lru_cache(8192)
def fixed(table: Table, budget: int) -> tuple[int, ...]:
    root = len(table[0]) - 1
    return (root,) + max(
        combinations(range(root), budget - 1),
        key=lambda ids: sum(max(r[i][0] for i in (*ids, root)) for r in table),
    )


@lru_cache(8192)
def distance(table: Table, index: int, obs: Vector, fields: tuple[int, ...]) -> Vector:
    result = [0.0] * len(table)
    for f in fields:
        xs = [r[index][f] for r in table]
        span = max(xs) - min(xs)
        if span > 1e-10:
            for j, x in enumerate(xs):
                result[j] += abs(x - obs[f]) / span
    return tuple(result)


@lru_cache(8192)
def rewards(
    table: Table, seen: tuple[int, ...], utility: Utility
) -> tuple[Vector, ...]:
    result = []
    for r in table:
        prev = max(r[i][0] for i in seen)
        top = max(v[0] for v in r)
        if utility == "improvement":
            result.append(tuple(max(0.0, v[0] - prev) for v in r))
        elif utility == "best":
            result.append(tuple(float(v[0] == top and top > prev) for v in r))
        elif utility == "value":
            result.append(tuple(v[0] for v in r))
        else:
            raise ValueError("utility")
    return tuple(result)


def next_probe(
    table: Table, hist: tuple[tuple[int, Vector], ...], rule: Rule, mask: bool = False
) -> int:
    ids = tuple(i for i, _ in hist)
    if not hist or len(set(ids)) != len(hist) or rule.neighbors < 1 or not rule.fields:
        raise ValueError("invalid path")
    # The masked arm uses identical utility and candidate exclusion with uniform support.
    ds = [0.0] * len(table)
    if not mask:
        for i, v in hist:
            for j, d in enumerate(distance(table, i, v, rule.fields)):
                ds[j] += d
    threshold = sorted(ds)[min(len(table), rule.neighbors) - 1]
    local = [j for j, d in enumerate(ds) if d <= threshold]
    scores = rewards(table, ids, rule.utility)
    return max(
        (i for i in range(len(table[0])) if i not in ids),
        key=lambda i: (sum(scores[j][i] for j in local), sum(s[i] for s in scores)),
    )


def execute(
    table: Table,
    observe: Callable[[int], Vector],
    budget: int,
    rule: Rule | None,
    mask: bool = False,
) -> PathResult:
    if budget not in (2, 3):
        raise ValueError("budget")
    root = len(table[0]) - 1
    hist: tuple[tuple[int, Vector], ...] = ((root, observe(root)),)
    for k in range(1, budget):
        i = (
            fixed(table, budget)[k]
            if rule is None
            else next_probe(table, hist, rule, mask)
        )
        hist += ((i, observe(i)),)
    return PathResult(tuple(i for i, v in hist), max(hist, key=lambda x: x[1][0])[0])


def space(width: int) -> tuple[Rule, ...]:
    modes: tuple[Utility, ...] = ("improvement", "value", "best")
    return tuple(
        Rule(fs, k, mode)
        for n in (1, 2, 3)
        for fs in combinations(range(width), n)
        for k in (1, 2, 3)
        for mode in modes
    )


def synthesize(support: Table, budget: int) -> tuple[Rule, float]:
    validate(support)
    if len(support) != 6:
        raise ValueError("three paired folds required")

    def objective(rule: Rule) -> tuple[float, float, int]:
        results = []
        for t, row in enumerate(support):
            start = t // 2 * 2
            train = support[:start] + support[start + 2 :]
            final = execute(train, row.__getitem__, budget, rule)
            base = execute(train, row.__getitem__, budget, None)
            results.append(final.value(row) - base.value(row))
        return sum(results) - max(results), sum(results), -len(rule.fields)

    best = max(space(len(support[0][0])), key=objective)
    return best, objective(best)[0]


def ceiling(table: Table, budget: int) -> dict[str, object]:
    def gaps(b: Table) -> Vector:
        ids = fixed(b, budget)
        return tuple(max(v[0] for v in row) - max(row[i][0] for i in ids) for row in b)

    diff = gaps(table)
    return dict(
        best_fixed=fixed(table, budget),
        gap=diff,
        avg=mean(diff),
        min_total_after_one_removed=min(
            sum(gaps(table[:i] + table[i + 1 :])) for i in range(len(table))
        ),
    )
