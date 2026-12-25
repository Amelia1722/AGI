"""Train-only synthesis from observed executable subtrees and online induction of a search tree."""

from __future__ import annotations
import ast
from dataclasses import dataclass
from statistics import mean
import random
from typing import Any


@dataclass(frozen=True)
class Candidate:
    rank: str
    duration: str


@dataclass(frozen=True)
class Evidence:
    score: float
    violations: int
    violation_mag: float
    feasible: bool
    cost: float


def validate(j: dict[str, Any]) -> Evidence:
    import math

    data = {k: j[k] for k in Evidence.__annotations__}
    if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in data.values()):
        raise ValueError("invalid channel")
    if type(data["feasible"]) is not bool or data["feasible"] != (
        data["violations"] == 0
    ):
        raise ValueError("feasibility")
    if data["violation_mag"] < 0:
        raise ValueError("magnitude")
    return Evidence(**data)


def sites(code: str) -> tuple[ast.expr, ast.expr]:
    f = next(
        n
        for n in ast.walk(ast.parse(code))
        if isinstance(n, ast.FunctionDef) and n.name == "run_tabu"
    )
    (rank,) = [
        n.body
        for n in ast.walk(f)
        if isinstance(n, ast.IfExp)
        and isinstance(n.body, ast.Tuple)
        and len(n.body.elts) == 2
        and isinstance(n.orelse, ast.Tuple)
        and len(n.orelse.elts) == 3
    ]
    (tenure,) = [
        n.body
        for n in ast.walk(f)
        if isinstance(n, ast.IfExp)
        and ast.unparse(n.test) == "repair"
        and isinstance(n.body, (ast.BinOp, ast.Call))
        and "randint" in ast.unparse(n.orelse)
    ]
    return rank, tenure


def genome(code: str) -> Candidate:
    a, b = sites(code)
    return Candidate(ast.unparse(a), ast.unparse(b))


def compile_edit(base: str, c: Candidate) -> str:
    lines = base.splitlines(True)
    for node, txt in zip(sites(base), (c.rank, c.duration), strict=True):
        if node.lineno != node.end_lineno:
            raise ValueError("line")
        s = lines[node.lineno - 1]
        lines[node.lineno - 1] = s[: node.col_offset] + txt + s[node.end_col_offset :]
    new = "".join(lines)
    if genome(new) != c or len(lines) > 550:
        raise ValueError("roundtrip")
    return new


def pool(corpus: list[Candidate]) -> list[Candidate]:
    # Use real ranked expressions and subtrees from prior repairs, including failures.
    parts = sorted(
        {
            ast.unparse(v)
            for c in corpus
            for node in [ast.parse(c.rank, mode="eval").body]
            if isinstance(node, ast.Tuple)
            for v in node.elts
        }
    )
    times = sorted({c.duration for c in corpus})
    rng = random.Random(811)
    generated = set(corpus)
    for _ in range(240):
        x, y, z = rng.sample(parts, 3)
        value = ast.unparse(ast.parse(f"(({x}) + ({y}), {z})", mode="eval").body)
        generated.add(Candidate(value, rng.choice(times)))
    return [corpus[0]] + sorted(
        generated - {corpus[0]}, key=lambda c: (c.rank, c.duration)
    )


def features(c: Candidate) -> frozenset[str]:
    return frozenset(
        f"{p}:{ast.dump(n)}"
        for p, txt in enumerate([c.rank, c.duration])
        for n in ast.walk(ast.parse(txt, mode="eval"))
        if isinstance(n, ast.expr)
    )


def utility(old: Evidence, new: Evidence) -> float:
    # Signed, bounded independent components discourage exchanging count for severity.
    from math import tanh

    return (
        tanh((new.score - old.score) / 10)
        + tanh((old.violations - new.violations) / 3)
        + tanh((old.violation_mag - new.violation_mag) / 3)
        + int(new.feasible)
        - int(old.feasible)
        + float(old.feasible and new.feasible)
        * tanh((old.cost - new.cost) / (1 + abs(old.cost)))
    ) / 5


@dataclass(frozen=True)
class Tree:
    value: float
    split: str = ""
    left: Tree | None = None
    right: Tree | None = None


def learn(x: list[frozenset[str]], y: dict[int, float]) -> Tree:
    avg = mean(y.values())
    if len(y) < 2:
        return Tree(avg)
    best = 0.0
    key = ""
    for f in sorted(set().union(*(x[i] for i in y))):
        a = [s for i, s in y.items() if f in x[i]]
        if not a or len(a) == len(y):
            continue
        gain = len(a) * (mean(a) - avg) ** 2 * len(y) / (len(y) - len(a))
        if gain > best + 1.0e-10:
            best, key = gain, f
    if not key:
        return Tree(avg)
    return Tree(
        avg,
        key,
        learn(x, {i: v for i, v in y.items() if key in x[i]}),
        learn(x, {i: v for i, v in y.items() if key not in x[i]}),
    )


def infer(node: Tree, z: frozenset[str]) -> float:
    if not node.split:
        return node.value
    child = node.left if node.split in z else node.right
    if child is None:
        raise ValueError("tree")
    return infer(child, z)


def choose(
    x: list[frozenset[str]], y: dict[int, float], adaptive: bool
) -> tuple[int, Tree]:
    tree = learn(x, y) if adaptive else Tree(0.0)

    def score(i: int) -> float:
        dist = min(1 - len(x[i] & x[j]) / len(x[i] | x[j]) for j in y)
        return dist + infer(tree, x[i])

    return max((i for i in range(len(x)) if i not in y), key=score), tree
