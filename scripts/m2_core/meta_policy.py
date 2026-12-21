from __future__ import annotations

from dataclasses import dataclass, field
from math import exp
from random import Random
from typing import Any, Iterator, Protocol

from .ir_spec import (
    INPUTS,
    Block,
    BudgetLedger,
    CostModel,
    InvalidCandidateFault, SizeLimitExceeded,
    Node,
    execute,
    validate,
)
from .runtime import BATCH_SIZE, DomainAdapter, SearchLedger

RANDOM, SA, AST, DAG, ENUM, OE = (
    "BASE_RANDOM_IR",
    "BASE_STRONG_HC_SA",
    "ARM_AST_GP",
    "ARM_DAG_GP",
    "ARM_ENUM_NO_OE",
    "ARM_ENUM_OE",
)
ARMS = (RANDOM, SA, AST, DAG, ENUM, OE)
FEEDBACK = (SA, AST, DAG)
OE_SEARCH_PROBE_SEED, OE_AUDIT_PROBE_SEED = 314159, 271828


@dataclass(frozen=True, eq=False)
class Term:
    op: str
    kind: str
    args: tuple[Term, ...] = ()
    data: int | float | bool | None = None

    def key(self) -> tuple[Any, ...]:
        return self.op, self.kind, self.args, type(self.data), self.data

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Term) and self.key() == o.key()

    def __hash__(self) -> int:
        return hash(self.key())


Genome = tuple[Term, ...]


def inp(i: int) -> Term:
    return Term("input", INPUTS[i], data=i)


def num(x: float) -> Term:
    return Term("S", "S", data=float(x))


def integer(i: int) -> Term:
    return Term("I", "I", data=i)


def term(op: str, *args: Term) -> Term:
    kind = (
        "B"
        if op in ("lt", "gt")
        else "V"
        if op == "vec_set"
        else args[-1].kind
        if op in ("let", "if_else")
        else "S"
    )
    return Term(op, kind, args)


def axis(i: int, v: int = 6) -> Term:
    return term("vec_get", inp(v), integer(i))


def genome(action: Term) -> Genome:
    return tuple(inp(i) for i in range(6)) + (action,)


def lower(g: Genome) -> Block:
    nodes: list[Node] = []
    ids: dict[Term, int] = {}

    def visit(x: Term) -> int:
        if x.op == "input":
            if (
                x.args or type(x.data) is not int
                or not 0 <= x.data < len(INPUTS)
                or INPUTS[x.data] != x.kind
            ):
                raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
            return x.data
        if x not in ids:
            args = tuple(visit(a) for a in x.args)
            nodes.append(Node(x.op, args, x.data))
            ids[x] = len(INPUTS) + len(nodes) - 1
        return ids[x]

    out = tuple(visit(x) for x in g)
    return validate(Block(tuple(nodes), out))


def redirect(g: Genome, src: Term, dst: Term) -> Genome:
    if src.kind != dst.kind:
        raise TypeError("redirect type")

    def replace(x: Term) -> Term:
        return (
            dst if x == src else Term(x.op, x.kind, tuple(map(replace, x.args)), x.data)
        )

    return tuple(map(replace, g))


def grow(r: Random, d: int, depth: int = 0) -> Term:
    if not depth:
        k = r.randrange(20)
        if k < 12:
            return axis(r.randrange(d))
        if k < 16:
            return num(r.choice((-3,-2,-1,-0.5,0,0.5,1,2,3)))
        if k < 18:
            return inp(r.randrange(4))
        if k == 18:
            return axis(r.randrange(d), r.randrange(4,6))
        return term("to_s", inp(7))

    def child() -> Term:
        return grow(r, d, depth - 1)

    op = r.choice(
        ("add", "sub", "mul", "max", "min", "safe_div", "abs", "let", "if_else")
    )
    if op == "if_else":
        return term(
            op, term(r.choice(("lt", "gt")), child(), child()), child(), child()
        )
    if op in ("abs", "let"):
        return term(op, child())
    return term(op, child(), child())


def fresh(r: Random, d: int) -> Genome:
    a = grow(r, d, r.randint(1, 2))
    g = list(genome(a))
    for i in r.sample(range(6), r.randint(0, 3)):
        x = r.choice((a, grow(r, d, 1)))
        g[i] = x if i < 4 else term("vec_set", inp(i), integer(r.randrange(d)), x)
    return tuple(g)


def paths(x: Term) -> Iterator[tuple[tuple[int, ...], Term]]:
    yield (), x
    for i, y in enumerate(x.args):
        for p, t in paths(y):
            yield (i, *p), t


def splice(x: Term, p: tuple[int, ...], y: Term) -> Term:
    if not p:
        return y
    i = p[0]
    return Term(
        x.op,
        x.kind,
        (*x.args[:i], splice(x.args[i], p[1:], y), *x.args[i + 1 :]),
        x.data,
    )


def active_slots(g: Genome) -> set[int]:
    visited: set[int] = set()
    pending = [6]
    while pending:
        for _, x in paths(g[pending.pop()]):
            if x.op == "input" and type(x.data) is int and 0 <= x.data < 6 and x.data not in visited:
                visited.add(x.data)
                pending.append(x.data)
    return visited


def wrap_s(x: Term, r: Random, d: int) -> Term:
    return term(r.choice(("add","sub","mul","min","max")), x, grow(r,d,0))


BINARY = ("add","sub","mul","min","max","safe_div")


def mutate(x: Term, r: Random, d: int, mate: Genome | None) -> Term:
    if x.kind == "V":
        return term("vec_set",inp(r.randrange(4,7)),integer(r.randrange(d)),grow(r,d,1))
    if x.kind == "B":
        u = r.random()
        if u < .5:
            return term("gt" if x.op == "lt" else "lt", *x.args)
        if u < .8:
            return term(x.op,x.args[1],x.args[0])
        return term(r.choice(("lt","gt")),grow(r,d,1),grow(r,d,1))
    if mate is not None and r.random() < .35:
        return r.choice([z for root in mate for _,z in paths(root) if z.kind == "S"])
    u = r.random()
    if u < .25:
        if x.op == "S":
            if type(x.data) is not float:
                raise InvalidCandidateFault()
            op,k = r.choice((("mul",-1.),("mul",.5),("mul",2.),("add",-1.),("add",-.5),("add",.5),("add",1.)))
            value = x.data*k if op == "mul" else x.data+k
            return num(max(-1e6,min(1e6,value)))
        if x.op in BINARY:
            if r.random() < .5:
                return term(r.choice([op for op in BINARY if op != x.op]),*x.args)
            return term(x.op,x.args[1],x.args[0])
        if x.op in ("abs","let"):
            return term("abs" if x.op=="let" else "let",*x.args)
        return wrap_s(x,r,d)
    if u < .45:
        same = [c for c in x.args if c.kind=="S"]
        return r.choice(same) if same else wrap_s(x,r,d)
    if u < .70:
        return wrap_s(x,r,d)
    return grow(r,d,r.randint(0,2))


def edit(g: Genome, r: Random, d: int, dag: bool=False, mate: Genome | None=None) -> Genome:
    active = active_slots(g)
    u = r.random()
    if u < (.75 if active else .9):
        i = 6
    elif active and u < .95:
        i = r.choice(sorted(active))
    else:
        i = r.randrange(6)
    p,x = r.choice([(p,t) for p,t in paths(g[i]) if t.kind in ("S","V","B")])
    y = mutate(x,r,d,mate)

    def change(z: Term) -> Genome:
        if dag:
            return redirect(g,x,z)
        return (*g[:i],splice(g[i],p,z),*g[i+1:])

    r0 = change(y)
    try:
        lower(r0)
        return r0
    except SizeLimitExceeded:
        pass
    same = [c for c in x.args if c.kind == x.kind]
    shrunk = same[0] if same else {"S":inp(0),"V":inp(4),"B":term("lt",inp(0),inp(1))}[x.kind]
    r1 = (*g[:i],splice(g[i],p,shrunk),*g[i+1:])
    try:
        lower(r1)
        return r1
    except SizeLimitExceeded:
        pass
    r2 = (*g[:i],inp(i if i<6 else 0),*g[i+1:])
    lower(r2)
    return r2


def scalar_constants(g: Genome) -> dict[Term, None]:
    return dict.fromkeys(
        t for root in g for _, t in paths(root)
        if t.op == "S" and isinstance(t.data, float)
    )


def perturb(g: Genome, r: Random, sigma: float) -> Genome:
    replacements = {
        t: num(max(-1e6, min(1e6, t.data + r.gauss(0.0, sigma))))
        for t in scalar_constants(g) if isinstance(t.data, float)
    }
    if not replacements:
        return g

    def visit(t: Term) -> Term:
        if not t.args:
            return replacements.get(t, t)
        return Term(t.op, t.kind, tuple(map(visit, t.args)), t.data)

    return tuple(map(visit, g))


def enumerate_terms(d: int, seed: int) -> Iterator[Genome]:
    # Diagonal enumeration over terminals, operator and state productions.
    atoms = [axis((i + seed) % d) for i in range(d)] + [
        num(-1),
        num(1),
        inp(0),
        axis(0, 4),
        term("to_s", inp(7)),
    ]
    for level in range(1, 10000):
        for i, a in enumerate(atoms):
            b = atoms[(i + level) % len(atoms)]
            c = axis((i + 1 + seed) % d)
            shared = term("let", term("add", a, c))
            test = term(("lt", "gt")[(level + i) % 2], a, c)
            branch = term("if_else", test, shared, b)
            yield genome(branch)
            yield (
                shared,
                branch,
                inp(2),
                inp(3),
                term("vec_set", inp(4), integer(0), a),
                term("vec_set", inp(5), integer(1), c),
                term("add", branch, inp(1)),
            )
            yield genome(term("sub",num(0),a))
            yield genome(term("sub",num(0),shared))
            for op in BINARY:
                yield genome(term(op, a, b))
                yield genome(term(op, shared, b))
        atoms.append(term("sub", atoms[level % len(atoms)], atoms[0]))


def probes(adapter: DomainAdapter, audit: bool = False) -> tuple[tuple[Any, ...], ...]:
    r = Random(OE_AUDIT_PROBE_SEED if audit else OE_SEARCH_PROBE_SEED)

    def vec() -> tuple[float, ...]:
        return tuple(r.uniform(-2, 2) for _ in range(adapter.obs_dim))

    return tuple(
        (
            *(r.uniform(-2, 2) for _ in range(4)),
            vec(),
            vec(),
            tuple(r.uniform(*b) for b in adapter.bounds),
            t,
        )
        for t in (0, 1, 2, 5, 10, 25, 50, 100) * (2 if audit else 1)
    )


def fingerprint(
    b: Block,
    points: tuple[tuple[Any, ...], ...],
    ledger: BudgetLedger,
    cap: int | None = None,
) -> tuple[float, ...]:
    values: list[float] = []
    for point in points:
        ledger.oe_probe_calls += 1
        y = execute(
            b,
            point,
            CostModel(ledger, 200000 if cap is None else cap - ledger.total_ir_ops),
        )
        values.extend((*y[:4], *y[4], *y[5], y[6]))
    return tuple(values)


@dataclass
class Pruning:
    cap: int | None = None
    seen: dict[tuple[float, ...], tuple[int, Block]] = field(default_factory=dict)
    pairs: list[tuple[int, int, Block, Block]] = field(default_factory=list)

    def prune(
        self,
        i: int,
        b: Block,
        points: tuple[tuple[Any, ...], ...],
        ledger: BudgetLedger,
    ) -> bool:
        key = fingerprint(b, points, ledger, self.cap)
        if key not in self.seen:
            self.seen[key] = (i, b)
            return False
        j, prior = self.seen[key]
        self.pairs.append((j, i, prior, b))
        return True

    def audit(self, adapter: DomainAdapter, costs: BudgetLedger) -> dict[str, Any]:
        subset = self.pairs[:32]
        points = probes(adapter, True)
        bad = sum(
            any(
                abs(x - y) > 1e-6
                for x, y in zip(
                    fingerprint(a, points, costs), fingerprint(b, points, costs)
                )
            )
            for _, _, a, b in subset
        )
        return dict(
            pruned=len(self.pairs),
            indices=[(i, j) for i, j, _, _ in subset],
            M=len(subset),
            audit_probe_16_mismatch_rate=bad / len(subset) if subset else None,
        )


@dataclass(frozen=True)
class Decision:
    parents: tuple[int, ...] = ()
    incumbent: int = -1
    sigma: float = 1.0
    best_score: float = -float("inf")


def rank(scores: tuple[float, ...]) -> tuple[int, ...]:
    return tuple(sorted(range(len(scores)), key=lambda j: (-scores[j], j)))


class MetaSearchPolicy(Protocol):
    def batch(self, state: Decision, history: list[Genome]) -> list[Genome]: ...
    def decide(
        self, scores: tuple[float, ...], old: Decision, u: float
    ) -> Decision: ...


class Policy:
    def __init__(
        self,
        arm: str,
        d: int,
        seed: int,
        points: tuple[tuple[Any, ...], ...],
        ledger: BudgetLedger,
    ):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.d, self.r, self.points, self.ledger = (
            arm,
            d,
            Random(seed),
            points,
            ledger,
        )
        self.enum = enumerate(enumerate_terms(d, seed))
        self.pruning = Pruning()

    def batch(self, state: Decision, history: list[Genome]) -> list[Genome]:
        out: list[Genome] = []
        while len(out) < BATCH_SIZE:
            if self.arm in (ENUM, OE):
                i, g = next(self.enum)
            self.ledger.synthesized_candidates += 1
            if isinstance(self.ledger, SearchLedger):
                self.ledger.unfinished_candidates += 1
            if self.arm in (ENUM, OE):
                if self.arm == OE and self.pruning.prune(i, lower(g), self.points, self.ledger):
                    if isinstance(self.ledger, SearchLedger):
                        self.ledger.pruned_candidates += 1
                        self.ledger.unfinished_candidates -= 1
                    continue
            elif self.arm == RANDOM or not state.parents or (self.arm != SA and len(out) >= 6):
                g = fresh(self.r, self.d)
            else:
                mate = None
                if self.arm == SA:
                    parent = history[state.parents[0]]
                else:
                    x, y = self.r.choices(state.parents, k=2)
                    parent, mate = history[x], history[y]
                if len(out) < 4 or not scalar_constants(parent):
                    parent = edit(parent, self.r, self.d, self.arm == DAG, mate)
                g = perturb(parent, self.r, state.sigma)
            out.append(g)
        return out

    def decide(self, scores: tuple[float, ...], old: Decision, u: float) -> Decision:
        if self.arm not in FEEDBACK:
            return Decision()
        ids = rank(scores)
        best = scores[ids[0]]
        sigma = 1.0
        if old.best_score != -float("inf"):
            successes = sum(s > old.best_score for s in scores[-BATCH_SIZE:])
            sigma = min(3.0, max(0.02, old.sigma * exp(0.6 * (successes / BATCH_SIZE - 0.2))))
        if self.arm != SA:
            return Decision(ids[:4], sigma=sigma, best_score=best)
        j = next(i for i in ids if i >= len(scores) - BATCH_SIZE)
        if scores[j] > old.best_score:
            return Decision((j,), j, sigma, scores[j])
        return Decision(old.parents, old.incumbent, sigma, old.best_score)
