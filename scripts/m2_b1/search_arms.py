"""Shared typed term algebra, six proposal policies and immutable decision replay."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from random import Random
from typing import Any, NamedTuple

from .host_r3h import canonical, digest
from .ir_spec import (
    B1B_FROZEN_LIMITS,
    INPUTS,
    OPS,
    Block,
    BudgetLedger,
    Builder,
    CostModel,
    Event,
    IRProgram,
    Value,
    execute,
    measure_ir_structure,
    normalize_ir_program,
    validate_ir_program,
)

RANDOM, SA, AST, DAG, ENUM, OE = ARMS = (
    "BASE_RANDOM_IR",
    "BASE_STRONG_HC_SA",
    "ARM_AST_GP",
    "ARM_DAG_GP",
    "ARM_ENUM_NO_OE",
    "ARM_ENUM_OE",
)
FEEDBACK = (SA, AST, DAG)
CANDIDATES = (AST, DAG, ENUM)
BATCH = 8
BINARY = ("add", "sub", "mul", "safe_div", "max", "min")
UNARY = ("abs", "safe_sqrt", "safe_log")
Scores = tuple[float, ...]


def ranking(scores: Scores) -> tuple[int, ...]:
    return tuple(sorted(range(len(scores)), key=lambda i: (-scores[i], i)))


def checked(program: IRProgram) -> IRProgram:
    try:
        result = normalize_ir_program(program)
        validate_ir_program(result, B1B_FROZEN_LIMITS)
        return result
    except (IndexError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("GENERATOR_INVALID_CANDIDATE") from exc


@dataclass(frozen=True, slots=True, eq=False)
class Term:
    op: str
    args: tuple[Term, ...] = ()
    data: int | float = 0

    def _key(self) -> tuple[str, tuple[Term, ...], type, int | float]:
        return self.op, self.args, type(self.data), self.data

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Term) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    @property
    def kind(self) -> str:
        if self.op == "input":
            return INPUTS[0][int(self.data)]
        if self.op == "literal":
            return "I" if type(self.data) is int else "S"
        if self.op in ("field", "reduce"):
            return "S"
        if self.op == "row":
            return "V"
        if self.op == "item":
            return "S"
        if self.op == "let":
            return self.args[0].kind
        return OPS[self.op][1]

    def emit(self, b: Builder, part: int) -> int:
        if self.op == "input":
            return int(self.data)
        if self.op == "literal":
            return b.const(self.data)
        log = len(INPUTS[part]) - 1
        if self.op == "item":
            return b("val", log, b.const(int(self.data)))
        if self.op == "row":
            j = b.const(int(self.data))
            return b("obs", log, b("iadd", b("len", log), j) if self.data < 0 else j)
        if self.op == "field":
            row = b("isub", b("len", log), b.const(1))
            return b("vec_get", b("obs", log, row), b.const(int(self.data)))
        if self.op == "reduce":
            col = b.const(int(self.data))
            return b.fold(
                log, b.const(0.0), lambda f, i, a: f("add", a, f("vec_get", f("obs", log, i), col))
            )
        return b(self.op, *(a.emit(b, part) for a in self.args))


def terminals(part: int) -> tuple[Term, ...]:
    values = tuple(Term("literal", data=float(x)) for x in range(-3, 4))
    inputs = tuple(Term("input", data=i) for i in range(4))
    if part == 2:
        index = Term("input", data=10)
        reads = tuple(Term("vec_get", (Term("input", data=i), index)) for i in range(4, 8))
        return values + inputs + reads + (Term("float", (index,)), Term("item", data=0))
    return (
        values
        + inputs
        + tuple(Term("field", data=i) for i in range(4))
        + tuple(Term("reduce", data=i) for i in range(2))
    )


def paths(t: Term) -> Iterator[tuple[tuple[int, ...], Term]]:
    yield (), t
    for i, child in enumerate(t.args):
        for path, x in paths(child):
            yield (i, *path), x


def graft(t: Term, path: tuple[int, ...], new: Term) -> Term:
    if not path:
        return new
    j = path[0]
    return replace(t, args=t.args[:j] + (graft(t.args[j], path[1:], new),) + t.args[j + 1 :])


def redirect(t: Term, old: Term, new: Term) -> Term:
    if t == old and t.kind == old.kind == new.kind:
        return new
    return replace(t, args=tuple(redirect(a, old, new) for a in t.args))


def fresh(rng: Random, p: int) -> Term:
    leaves = terminals(p)
    # Uniform over the finite initial scalar grammar, not over unbounded syntax.
    n = len(leaves)
    slot = rng.randrange(n + len(UNARY) * n + len(BINARY) * n * n)
    if slot < n:
        return leaves[slot]
    slot -= n
    if slot < len(UNARY) * n:
        return Term(UNARY[slot // n], (leaves[slot % n],))
    k, xy = divmod(slot - len(UNARY) * n, n * n)
    return Term(BINARY[k], (leaves[xy // n], leaves[xy % n]))


Genes = tuple[tuple[Term, ...], ...]


def vectors() -> tuple[Term, ...]:
    return tuple(Term("input", data=i) for i in range(4, 8)) + tuple(
        Term("row", data=j) for j in (0, 1, -1, -2)
    )


def initial(rng: Random) -> Genes:
    step = Term("input", data=10)
    ints = tuple(Term("literal", data=i) for i in range(16))
    idx = rng.choice((step, *ints, *(Term("iadd", (step, k)) for k in ints)))
    return (
        (idx, rng.choice(terminals(0)), rng.choice(vectors()), fresh(rng, 0)),
        (fresh(rng, 1), rng.choice(vectors()), rng.choice(terminals(1))),
        (fresh(rng, 2), fresh(rng, 2)),
    )


def lower(genes: Genes) -> IRProgram:
    blocks: list[Block] = []
    for p, roots in enumerate(genes):
        b = Builder(len(INPUTS[p]))
        values = [t.emit(b, p) for t in roots]
        if p == 0:
            idx, state, vector, value = values
            outputs = (state, 1, 2, 3, vector, *range(5, 10), b("to_var_idx", idx, 11), value)
        elif p == 1:
            outputs = (values[0], values[2], 2, 3, values[1], *range(5, 10))
        else:
            outputs = tuple(values)
        blocks.append(b.finish(*outputs))
    return checked(IRProgram(*blocks))


@dataclass(frozen=True, slots=True)
class Candidate:
    j: int
    genes: Genes
    program: IRProgram
    sha: str
    size: int


def candidate(j: int, genes: Genes) -> Candidate:
    program = lower(genes)
    return Candidate(
        j,
        genes,
        program,
        digest(canonical(asdict(program))),
        measure_ir_structure(program)["N_uniq"],
    )


def _cost_bound(t: Term) -> int:
    return {"input": 0, "field": 6, "reduce": 6, "row": 4, "item": 2}.get(t.op, 1) + sum(
        _cost_bound(x) for x in t.args
    )


def edit(rng: Random, parent: Genes, arm: str, donor: Genes | None = None) -> Genes:
    p = rng.randrange(3)
    roots = parent[p]
    sites = [(i, path, x) for i, t in enumerate(roots) for path, x in paths(t)]
    # AST sites are occurrences; DAG sites are unique vertices, or incoming edges.
    edge = arm == DAG and rng.random() < 0.45
    if arm == DAG and not edge:
        sites = list({x: (i, path, x) for i, path, x in sites}.values())
    i, path, old = rng.choice(sites)
    pool = [x for t in roots for _, x in paths(t) if x.kind == old.kind and x != old]
    if donor is not None:
        pool = [x for t in donor[p] for _, x in paths(t) if x.kind == old.kind]
    action = rng.randrange(5)
    if pool and (edge or donor is not None or action == 0):
        new = rng.choice(pool)
        if arm == AST:
            new = Term("let", (new,))
    elif old.kind == "I":
        new = Term("literal", data=rng.randrange(32))
    elif old.kind == "V":
        new = rng.choice(vectors() if p != 2 else vectors()[:4])
    elif old.op == "literal" and action == 1:
        new = Term("literal", data=float(old.data) + rng.gauss(0, 0.5))
    elif old.op in BINARY + UNARY and action == 2:
        group = BINARY if old.op in BINARY else UNARY
        new = replace(old, op=rng.choice([op for op in group if op != old.op]))
    elif action == 3:
        new = Term(rng.choice(BINARY), (old, rng.choice(terminals(p))))
    else:
        children = [x for x in old.args if x.kind == "S"]
        new = rng.choice(children or list(terminals(p)))
    # A typed production is selected before lowering, with no retry or score probe.
    if arm == DAG and not edge:
        changed = tuple(redirect(t, old, new) for t in roots)
    else:
        changed = roots[:i] + (graft(roots[i], path, new),) + roots[i + 1 :]
    if sum(map(_cost_bound, changed)) > B1B_FROZEN_LIMITS.parts[p] - 1:
        # Only a contraction fits the remaining tree allocation.
        leaf = (
            Term("input", data=4)
            if old.kind == "V"
            else Term("literal", data=0 if old.kind == "I" else 0.0)
        )
        changed = roots[:i] + (graft(roots[i], path, leaf),) + roots[i + 1 :]
    return parent[:p] + (changed,) + parent[p + 1 :]


def probe_inputs(part: int, audit: bool) -> tuple[tuple[Value, ...], ...]:
    rng = Random(14019 if audit else 733)
    result: list[tuple[Value, ...]] = []
    for j in range(8):
        vec = tuple(rng.uniform(-5, 5) for _ in range(5))
        log = tuple(Event(0, k, vec[k], vec) for k in range(j % 5 + 1))
        state: tuple[Value, ...] = (*vec[:4], vec, vec, vec, vec, (vec,), (vec,))
        result.append((*state, j, 5, (-5.0, 5.0), log) if part == 0 else (*state, j, log))
    return tuple(result)


def signature(
    term: Term, part: int, ledger: BudgetLedger, audit: bool = False, cap: int | None = None
) -> tuple[str, int, tuple[float, ...]]:
    b = Builder(len(INPUTS[part]))
    block = b.finish(term.emit(b, part))
    samples: list[float] = []
    for inputs in probe_inputs(part, audit):
        meter = CostModel(ledger, 200000 if cap is None else cap - ledger.total_ir_ops)
        ledger.internal_probe_calls += 1
        (value,) = execute(block, inputs, meter)
        if not isinstance(value, (int, float)):
            raise TypeError("expected numeric expression")
        samples.append(round(float(value), 6) or 0.0)
    return term.kind, part, tuple(samples)


@dataclass
class Pruning:
    pairs: list[tuple[int, Term, Term]] = field(default_factory=list)
    removed: int = 0

    def record(self, p: int, x: Term, y: Term) -> None:
        self.removed += 1
        if len(self.pairs) < 32:
            self.pairs.append((p, x, y))


def false_pruning_rate(pruned: Pruning, ledger: BudgetLedger) -> float | None:
    if not pruned.pairs:
        return None
    return sum(
        signature(x, p, ledger, True) != signature(y, p, ledger, True) for p, x, y in pruned.pairs
    ) / len(pruned.pairs)


def enumerate_terms(
    part: int, oe: bool, ledger: BudgetLedger, pruned: Pruning, cap: int | None = None
) -> Iterator[Term]:
    bank: dict[int, list[Term]] = {}
    seen: dict[tuple[str, int, tuple[float, ...]], Term] = {}
    atoms = terminals(part)
    for size in range(1, 20):
        bank[size] = []

        def productions() -> Iterator[Term]:
            yield from (x for x in atoms if max(1, _cost_bound(x)) == size)
            if size > 1:
                for x, op in product(bank[size - 1], UNARY):
                    yield Term(op, (x,))
                for left in range(1, size - 1):
                    for a, b, op in product(bank[left], bank[size - 1 - left], BINARY):
                        yield Term(op, (a, b))

        for expr in productions():
            if oe:
                key = signature(expr, part, ledger, cap=cap)
                if key in seen:
                    pruned.record(part, seen[key], expr)
                    continue
                seen[key] = expr
            bank[size].append(expr)
            yield expr


def proposals(
    arm: str, seed: int, ledger: BudgetLedger, pruned: Pruning, cap: int | None = None
) -> Iterator[Candidate]:
    rng = Random(seed)
    streams = [enumerate_terms(p, arm == OE, ledger, pruned, cap) for p in range(3)]
    j = 0
    while True:
        genes = initial(rng)
        if arm in (OE, ENUM):
            genes = tuple(roots[:-1] + (next(streams[p]),) for p, roots in enumerate(genes))
        yield candidate(j, genes)
        j += 1


class Ranked(NamedTuple):
    item: Candidate
    score: float


@dataclass(frozen=True)
class Snapshot:
    arm: str
    round_no: int
    batch: tuple[Candidate, ...]
    parents: tuple[Ranked, ...]
    rng_state: tuple[Any, ...]
    raw: Scores


@dataclass(frozen=True)
class Decision:
    parents: tuple[Ranked, ...]
    selected: tuple[int, ...]
    accepted: bool
    batch: tuple[Candidate, ...]
    rng_state: tuple[Any, ...]

    def observable(self) -> tuple[object, ...]:
        return (
            self.accepted,
            self.selected,
            tuple(x.item.j for x in self.parents),
            tuple(x.sha for x in self.batch),
        )


def decide(snap: Snapshot, signal: Scores) -> Decision:
    rng = Random(0)
    rng.setstate(snap.rng_state)
    scored = tuple(Ranked(c, s) for c, s in zip(snap.batch, signal, strict=True))
    start = snap.batch[-1].j + 1
    ids: list[int] = []
    children: list[Candidate] = []
    parents: tuple[Ranked, ...]
    if snap.arm == SA:

        def fitness(x: Ranked) -> float:
            return x.score - 0.002 * x.item.size

        # Size affects annealing acceptance only; ties always use generation order.
        best = scored[ranking(signal)[0]]
        old = snap.parents[0] if snap.parents else None
        temp = 6.0 * (0.78 ** ((snap.round_no - 1) % 4))
        draw = rng.random()
        accepted = old is None or draw < math.exp(min(0.0, (fitness(best) - fitness(old)) / temp))
        parent = best if accepted or old is None else old
        restart = snap.round_no % 4 == 0
        parents = () if restart else (parent,)
        if not restart:
            ids.append(parent.item.j)
        for j in range(BATCH):
            genes = initial(rng) if restart else edit(rng, parent.item.genes, SA)
            children.append(candidate(start + j, genes))
    else:
        population = scored + snap.parents

        def order(x: Ranked) -> tuple[float, int]:
            return -x.score, x.item.j

        parents = tuple(sorted(population, key=order)[:2])
        accepted = False

        def tournament() -> Genes:
            winner = min(rng.sample(population, 3), key=order)
            ids.append(winner.item.j)
            return winner.item.genes

        for j in range(BATCH):
            base = tournament()
            donor = tournament() if snap.arm == AST and rng.random() < 0.5 else None
            children.append(candidate(start + j, edit(rng, base, snap.arm, donor)))
    return Decision(parents, tuple(ids), accepted, tuple(children), rng.getstate())
