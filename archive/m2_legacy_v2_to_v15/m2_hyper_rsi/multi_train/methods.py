"""Numeric evidence only. No access to the evaluator, task ids, target table or solver code."""

from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations, product
from random import Random
from statistics import mean, pvariance
from math import isfinite
from typing import Callable
import numpy as np

Row = tuple[float, ...]
Bank = tuple[Row, ...]
Hist = tuple[tuple[int, float], ...]
Program = tuple[tuple[str, int, int], ...]
Rule = tuple[int, int, int, int, int]
Macro = tuple[int, int, float]


@dataclass(frozen=True)
class State:
    graph: Program
    library: tuple[Macro, ...]
    rules: Rule
    weights: Row


@dataclass(frozen=True)
class View:
    free: tuple[int, ...]
    best: int
    gains: Bank
    errors: Row
    avg: Row
    spread: Row
    conditional: Row
    delta: float
    hist: Hist


def view(bank: Bank, h: Hist) -> View:
    if (
        not h
        or not bank
        or len(set(i for i, _ in h)) != len(h)
        or any(not 0 <= i < 16 or not isfinite(v) for i, v in h)
    ):
        raise ValueError("history")
    root, y = h[0]
    g = tuple(tuple(x - r[root] for x in r) for r in bank)
    err = tuple(sum(abs(r[i] - (v - y)) for i, v in h) / len(h) for r in g)
    weights = [1 / (1 + x) for x in err]
    cols = list(zip(*g, strict=True))
    return View(
        tuple(i for i in range(16) if i not in dict(h)),
        max(h, key=lambda x: x[1])[0],
        g,
        err,
        tuple(map(mean, cols)),
        tuple(map(pvariance, cols)),
        tuple(sum(a * b for a, b in zip(c, weights)) / sum(weights) for c in cols),
        h[-1][1] - y,
        h,
    )


def best(v: View, key: Callable[[int], float]) -> int:
    return max(v.free, key=lambda i: (key(i), v.avg[i], -i))


# Finite typed graph. Registers 0..2 are score vectors, 3 is a Boolean.
def graph(v: View, program: Program) -> tuple[int, tuple[int, ...]]:
    values: list[Row | bool] = [v.avg, v.spread, v.conditional, v.delta > 0]
    deps: list[set[int]] = [{i} for i in range(4)]
    for op, a, b in program:
        if min(a, b) < 0 or max(a, b) >= len(values):
            raise ValueError("edge")
        x, y = values[a], values[b]
        if isinstance(x, bool) or isinstance(y, bool):
            raise ValueError("port")
        used = deps[a] | deps[b]
        if op == "branch":
            z = x if values[3] else y
            used = deps[a if values[3] else b] | {3}
        elif op == "add":
            z = tuple(i + j for i, j in zip(x, y))
        elif op == "sub":
            z = tuple(i - j for i, j in zip(x, y))
        else:
            raise ValueError("operation")
        values.append(z)
        deps.append(used | {len(values) - 1})
    result = values[-1]
    if isinstance(result, bool):
        raise ValueError("output")
    return best(v, result.__getitem__), tuple(sorted(deps[-1]))


def refute(v: View) -> tuple[int, tuple[int, ...]]:
    # Approximate version space, never assert a logical contradiction from a noisy score.
    tolerance = mean(abs(x) for r in v.gains for x in r) / len(v.hist)
    keep = tuple(i for i, x in enumerate(v.errors) if x <= min(v.errors) + tolerance)
    rows = [v.gains[i] for i in keep]
    if len(keep) > 1 and len(v.hist) < 3:
        return best(v, lambda j: pvariance(r[j] for r in rows)), keep
    return best(v, lambda j: min(r[j] - max(r) for r in rows)), keep


def mine(bank: Bank) -> tuple[Macro, ...]:
    # Recurrent partial AST assignments in elite solvers vs bottom quartile.
    motifs = []
    for a, b in combinations(range(4), 2):
        mask = (1 << a) | (1 << b)
        for val in range(16):
            if val & mask != val:
                continue
            effects = []
            for r in bank:
                ids = sorted(range(16), key=r.__getitem__)
                effects.append(
                    sum((i & mask) == val for i in ids[-4:])
                    - sum((i & mask) == val for i in ids[:4])
                )
            if sum(x > 0 for x in effects) >= 2 and sum(effects) > 0:
                motifs.append((mask, val, float(sum(effects))))
    return tuple(motifs)


def splice(v: View, lib: tuple[Macro, ...]) -> int:
    votes = {i: 0.0 for i in v.free}
    for mask, val, weight in lib:
        child = (v.best & ~mask) | val
        if child in votes:
            votes[child] += weight
    return best(v, votes.__getitem__)


def execute(v: View, rule: Rule) -> int:
    # Evolved branch and terminal instruction sequence in a bounded DSL.
    test, yes, no, tail, fallback = rule
    flag = (v.delta > 0, v.best == v.hist[0][0], v.delta < 0, len(v.hist) == 1)[test]
    op = tail if len(v.hist) == 3 else yes if flag else no
    funcs = (
        v.avg.__getitem__,
        v.spread.__getitem__,
        v.conditional.__getitem__,
        lambda i: float((i ^ v.best).bit_count()),
        lambda i: min(r[i] for r in v.gains),
    )
    return max(v.free, key=lambda i: (funcs[op](i), funcs[fallback](i), -i))


def features(v: View, i: int) -> Row:
    dist = (v.best ^ i).bit_count()
    return (
        1.0,
        v.avg[i],
        v.conditional[i],
        v.spread[i] ** 0.5,
        float(dist),
        v.delta * dist,
        v.conditional[i] * v.delta,
        v.spread[i] ** 0.5 / len(v.hist),
    )


def decide(arm: str, state: State, v: View) -> tuple[int, object]:
    if arm == "fixed":
        return best(v, v.avg.__getitem__), "prior"
    if arm == "disagreement":
        return best(v, v.spread.__getitem__), "variance"
    if arm == "sequential":
        return min(
            v.free, key=lambda i: ((i ^ v.best).bit_count(), -v.avg[i], i)
        ), v.best
    if arm == "graph":
        return graph(v, state.graph)
    if arm == "refute":
        return refute(v)
    if arm == "library":
        return splice(v, state.library), v.best
    if arm == "evolve":
        return execute(v, state.rules), state.rules
    if arm == "learned":
        return best(
            v,
            lambda i: sum(
                x * y for x, y in zip(features(v, i), state.weights, strict=True)
            ),
        ), state.weights
    raise ValueError(arm)


def fit(bank: Bank) -> tuple[State, list[Rule]]:
    # All fitting occurs on source only. Cross-fit the regression and policy search.
    cases = []
    x = []
    y = []
    for t, r in enumerate(bank):
        support = bank[:t] + bank[t + 1 :]
        for root in (0, 7, 15):
            first = ((root, r[root]),)
            cases.append((support, r, first))
            for j in range(16):
                if j == root:
                    continue
                v = view(support, first + ((j, r[j]),))
                for i in v.free:
                    x.append(features(v, i))
                    y.append(r[i] - r[root])
    mat = np.asarray(x)
    coef = np.linalg.solve(mat.T @ mat + np.eye(mat.shape[1]), mat.T @ np.asarray(y))

    def reward(fn: Callable[[View], int]) -> float:
        total = 0.0
        for support, row, start in cases:
            h: Hist = start
            for _ in range(3):
                i = fn(view(support, h))
                h += ((i, row[i]),)
                total += max(z for _, z in h) - h[0][1]
        return total

    programs = [
        (("branch", a, b), (op, 4, c))
        for a, b, c, op in product(range(3), range(3), range(3), ("add", "sub"))
        if a != b
    ]

    def score_graph(p: Program) -> float:
        return reward(lambda v: graph(v, p)[0])

    def score_rule(q: Rule) -> float:
        return reward(lambda v: execute(v, q))

    prog = max(programs, key=score_graph)
    rng = Random(187)
    archive: list[Rule] = [(0, 0, 0, 0, 0)]
    for _ in range(6):
        pool = archive.copy()
        for _ in range(12):
            u = list(rng.choice(archive))
            loc = rng.randrange(5)
            u[loc] = rng.randrange(4 if loc == 0 else 5)
            pool.append((u[0], u[1], u[2], u[3], u[4]))
        archive = sorted(dict.fromkeys(pool), key=score_rule, reverse=True)[:5]
    return State(prog, mine(bank), archive[0], tuple(map(float, coef))), archive
