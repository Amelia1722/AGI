"""Pure, bounded graph synthesis. Inputs are numeric records, never task IDs or solver text."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from operator import add, mul, sub
from random import Random

Row = tuple[float, ...]
Bank = tuple[Row, ...]
History = tuple[tuple[int, float], ...]
OPS: dict[str, Callable[[float, float], float]] = {
    "add": add,
    "sub": sub,
    "mul": mul,
    "min": min,
    "max": max,
    "discount": lambda a, b: a / (1 + abs(b)),
}
LEAVES = ("gain", "error", "residual", "contrast", "distance")


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    args: tuple[Node, ...] = ()


def compile_dag(tree: Node) -> tuple[Node, ...]:
    ordered: dict[Node, None] = {}

    def visit(node: Node, depth: int) -> None:
        if (
            depth > 6
            or node.op not in (*LEAVES, *OPS)
            or len(node.args) != (2 if node.op in OPS else 0)
        ):
            raise ValueError("invalid graph")
        for arg in node.args:
            visit(arg, depth + 1)
        ordered[node] = None

    visit(tree, 0)
    if len(ordered) > 18:
        raise ValueError("graph budget")
    return tuple(ordered)


@dataclass(frozen=True)
class Policy:
    vote: Node
    reduce: str


@dataclass(frozen=True)
class Decision:
    chosen: int
    order: tuple[int, ...]
    values: Row
    nodes: int


def check(bank: Bank, hist: History) -> None:
    if not bank or not hist or not bank[0]:
        raise ValueError("empty")
    width = len(bank[0])
    if any(len(row) != width or not all(map(isfinite, row)) for row in bank):
        raise ValueError("bad source")
    if len(set(i for i, _ in hist)) != len(hist) or len(hist) >= width:
        raise ValueError("duplicate or exhausted")
    if any(i < 0 or i >= width or not isfinite(y) for i, y in hist):
        raise ValueError("bad observations")


@lru_cache(maxsize=2048)
def features(bank: Bank, hist: History) -> tuple[tuple[Row, ...], ...]:
    check(bank, hist)
    ref, y = hist[0]
    records = []
    for row in bank:
        diffs = [((row[i] - row[ref]) - (s - y)) for i, s in hist[1:]] or [0.0]
        err = sum(map(abs, diffs)) / len(diffs)
        residual = sum(diffs) / len(diffs)
        records.append(
            tuple(
                (
                    v - row[ref],
                    err,
                    residual,
                    v - max(row[i] for i, _ in hist),
                    min(abs(v - row[i]) for i, _ in hist),
                )
                for v in row
            )
        )
    return tuple(records)


def choose(policy: Policy, bank: Bank, hist: History) -> Decision:
    graph = compile_dag(policy.vote)
    data = features(bank, hist)
    if policy.reduce not in ("mean", "min", "max", "spread"):
        raise ValueError("bad reduction")
    scores = []
    for i in range(len(bank[0])):
        votes = []
        for row in data:
            memo: dict[Node, float] = {}
            for n in graph:
                if n.args:
                    a, b = n.args
                    v = OPS[n.op](memo[a], memo[b])
                else:
                    v = row[i][LEAVES.index(n.op)]
                if not isfinite(v):
                    raise ValueError("nonfinite")
                memo[n] = max(-1e6, min(1e6, v))
            votes.append(memo[policy.vote])
        scores.append(
            {
                "mean": sum(votes) / len(votes),
                "min": min(votes),
                "max": max(votes),
                "spread": max(votes) - min(votes),
            }[policy.reduce]
        )
    seen = {i for i, _ in hist}
    order = tuple(
        sorted(
            (i for i in range(len(scores)) if i not in seen), key=lambda i: -scores[i]
        )
    )
    return Decision(order[0], order, tuple(scores), len(graph))


def modify(tree: Node, target: Node, replacement: Node) -> Node:
    if tree == target:
        return replacement
    return Node(tree.op, tuple(modify(x, target, replacement) for x in tree.args))


def child(p: Policy, donor: Policy, rng: Random) -> Policy:
    site = rng.choice(compile_dag(p.vote))
    branch = rng.choice((*compile_dag(donor.vote), *(Node(k) for k in LEAVES)))
    pair = (site, branch) if rng.random() < 0.5 else (branch, site)
    replacement = branch if rng.random() < 0.25 else Node(rng.choice(tuple(OPS)), pair)
    reduction = (
        p.reduce if rng.random() < 0.7 else rng.choice(("mean", "max", "min", "spread"))
    )
    return Policy(modify(p.vote, site, replacement), reduction)


def synthesize(bank: Bank, seed: int = 331) -> tuple[Policy, list[dict[str, object]]]:
    if len(bank) < 3 or len(bank[0]) < 4:
        raise ValueError("insufficient source")
    rng = Random(seed)
    parent = Policy(Node("gain"), "mean")
    frontier = [parent]
    trace: list[dict[str, object]] = []
    origin: dict[Policy, tuple[Policy, Policy]] = {}

    @lru_cache(maxsize=None)
    def fitness(p: Policy) -> tuple[float, float, int]:
        gains = []
        first = []
        for t, row in enumerate(bank):
            support = bank[:t] + bank[t + 1 :]
            # Vary the starting solver to avoid learning only an incumbent-specific edit.
            for root in (len(row) - 1, 0, len(row) // 2):
                hist: History = ((root, row[root]),)
                for _ in range(2):
                    i = choose(p, support, hist).chosen
                    hist += ((i, row[i]),)
                gains.append(max(s for _, s in hist) - row[root])
                first.append(max(0.0, hist[1][1] - row[root]))
        return (sum(gains), sum(first), -len(compile_dag(p.vote)))

    for generation in range(6):
        population = dict.fromkeys(frontier)
        for _ in range(64):
            a, b = rng.choice(frontier), rng.choice(frontier)
            c = child(a, b, rng)
            try:
                compile_dag(c.vote)
            except ValueError:
                continue
            population[c] = None
            if c != parent:
                origin.setdefault(c, (a, b))
        ranked = sorted(population, key=fitness, reverse=True)
        frontier = ranked[:6] + rng.sample(ranked[6:], min(4, len(ranked) - 6))
        trace.append(
            dict(
                generation=generation,
                evaluated=len(population),
                best=repr(frontier[0]),
                objective=fitness(frontier[0]),
                baseline=fitness(parent),
                parents=repr(origin.get(frontier[0])),
            )
        )
    return frontier[0], trace
