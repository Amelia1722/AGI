"""Typed SSA blocks. A fold body sees preceding bindings and its index/accumulator."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Callable, NamedTuple, NewType, TypeAlias, cast

Scalar = float
Int = int
Bool = bool
VarIdx = NewType("VarIdx", int)
Vec: TypeAlias = tuple[float, ...]
Mat: TypeAlias = tuple[Vec, ...]


class Event(NamedTuple):
    kind: int
    key: int
    val: float
    obs: Vec


Log: TypeAlias = tuple[Event, ...]
Value: TypeAlias = float | int | bool | Vec | Mat | Log
MAX_LOG_LEN = MAX_FOLD_LEN = 256
MAX_FOLD_DEPTH = 2
STATE = ("S",) * 4 + ("V",) * 4 + ("M",) * 2
INPUTS = (STATE + ("I", "I", "V", "L"), STATE + ("I", "L"), STATE + ("I", "L"))
OUTPUTS = (STATE + ("X", "S"), STATE, ("S", "S"))


class ModelState(NamedTuple):
    scalars: tuple[float, ...]
    vectors: tuple[Vec, ...]
    matrices: tuple[Mat, ...]

    def flat(self) -> tuple[Value, ...]:
        return self.scalars + self.vectors + self.matrices


@dataclass(slots=True)
class BudgetLedger:
    arm: str = ""
    fold: int = 0
    seed: int = 0
    synthesized_candidates: int = 0
    invalid_candidates: int = 0
    duplicate_candidates: int = 0
    skipped_or_cached_evals: int = 0
    actual_world_evals: int = 0
    attempted_interventions: int = 0
    succeeded_interventions: int = 0
    internal_probe_calls: int = 0
    total_ir_ops: int = 0
    total_fold_iters: int = 0
    log_truncated_count: int = 0


class OpsLimitExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    parts: tuple[int, int, int] = (48, 112, 48)
    tree: int = 416
    B_ops_world: int = 200_000


@dataclass
class CostModel:
    ledger: BudgetLedger
    B_ops_world: int = 200_000
    used: int = 0

    def charge(self, cost: int) -> None:
        if cost < 0 or self.used + cost > self.B_ops_world:
            raise OpsLimitExceeded("world operation limit")
        self.used += cost
        self.ledger.total_ir_ops += cost


def scalar(x: float) -> float:
    return max(-1e6, min(1e6, float(x))) if math.isfinite(x) else 0.0


def safe_div(a: float, b: float) -> float:
    return 0.0 if abs(b) < 1e-9 else scalar(a / b)


def safe_sqrt(x: float) -> float:
    return 0.0 if x <= 0 else scalar(math.sqrt(x))


def safe_log(x: float) -> float:
    return scalar(math.log(max(x, 1e-9)))


def to_var_idx(i: int, n: int) -> VarIdx:
    if n < 1:
        raise ValueError("empty index domain")
    return VarIdx(abs(i) % n)


def bounded_log(events: Log, ledger: BudgetLedger) -> Log:
    ledger.log_truncated_count += max(0, len(events) - MAX_LOG_LEN)
    return events[:MAX_LOG_LEN]


def dimension(n: int) -> int:
    if not 0 <= n <= 64:
        raise ValueError("dimension")
    return n


def vec_get(v: Vec, i: int) -> float:
    return v[i] if 0 <= i < len(v) else 0.0


def mat_get(m: Mat, i: int, j: int) -> float:
    return vec_get(m[i], j) if 0 <= i < len(m) else 0.0


def vec_set(v: Vec, i: int, x: float) -> Vec:
    return v[:i] + (scalar(x),) + v[i + 1 :] if 0 <= i < len(v) else v


def mat_set(m: Mat, i: int, j: int, x: float) -> Mat:
    if not (0 <= i < len(m) and 0 <= j < len(m[i])):
        return m
    return m[:i] + (vec_set(m[i], j, x),) + m[i + 1 :]


def event(log: Log, i: int) -> Event:
    return log[i] if 0 <= i < len(log) else Event(0, 0, 0.0, ())


# Types: S scalar, I integer, X valid index, B boolean, V vector, M matrix, L log.
OPS: dict[str, tuple[str, str, Callable[..., Value]]] = {
    "add": ("SS", "S", operator.add),
    "sub": ("SS", "S", operator.sub),
    "mul": ("SS", "S", operator.mul),
    "safe_div": ("SS", "S", safe_div),
    "abs": ("S", "S", abs),
    "safe_sqrt": ("S", "S", safe_sqrt),
    "safe_log": ("S", "S", safe_log),
    "min": ("SS", "S", min),
    "max": ("SS", "S", max),
    "clip": ("SSS", "S", lambda x, a, b: max(a, min(x, b))),
    "iadd": ("II", "I", operator.add),
    "isub": ("II", "I", operator.sub),
    "imul": ("II", "I", operator.mul),
    "idiv": ("II", "I", lambda a, b: a // b if b else 0),
    "mod": ("II", "I", lambda a, b: a % b if b else 0),
    "float": ("I", "S", float),
    "to_var_idx": ("II", "X", to_var_idx),
    "lt": ("SS", "B", operator.lt),
    "le": ("SS", "B", operator.le),
    "eq": ("SS", "B", operator.eq),
    "ieq": ("II", "B", operator.eq),
    "ilt": ("II", "B", operator.lt),
    "and": ("BB", "B", operator.and_),
    "or": ("BB", "B", operator.or_),
    "not": ("B", "B", operator.not_),
    "vec_zeros": ("I", "V", lambda n: (0.0,) * dimension(n)),
    "mat_zeros": ("II", "M", lambda r, c: ((0.0,) * dimension(c),) * dimension(r)),
    "vec_get": ("VI", "S", vec_get),
    "vec_set": ("VIS", "V", vec_set),
    "mat_get": ("MII", "S", mat_get),
    "mat_set": ("MIIS", "M", mat_set),
    "kind": ("LI", "I", lambda l, i: event(l, i).kind),
    "key": ("LI", "I", lambda l, i: event(l, i).key),
    "val": ("LI", "S", lambda l, i: event(l, i).val),
    "obs": ("LI", "V", lambda l, i: event(l, i).obs),
}


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    args: tuple[int, ...] = ()
    literal: int | float | bool | None = None
    body: Block | None = None


@dataclass(frozen=True, slots=True)
class Block:
    nodes: tuple[Node, ...]
    outputs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class IRProgram:
    step_body: Block
    summarize: Block
    predict_query: Block

    def parts(self) -> tuple[Block, Block, Block]:
        return self.step_body, self.summarize, self.predict_query


class Builder:
    """Lexical SSA indices. Reusing an index is a let binding."""

    def __init__(self, inputs: int):
        self.inputs = inputs
        self.nodes: list[Node] = []
        self.ids: dict[Node, int] = {}

    def emit(self, node: Node) -> int:
        if node not in self.ids:
            self.ids[node] = self.inputs + len(self.nodes)
            self.nodes.append(node)
        return self.ids[node]

    def __call__(self, op: str, *args: int) -> int:
        return self.emit(Node(op, args))

    def const(self, x: int | float | bool) -> int:
        return self.emit(Node({int: "I", float: "S", bool: "B"}[type(x)], literal=x))

    def fold(self, seq: int, init: int, fn: Callable[[Builder, int, int], int]) -> int:
        start = self.inputs + len(self.nodes)
        child = Builder(start + 2)
        result = fn(child, start, start + 1)
        if start != self.inputs + len(self.nodes):
            raise ValueError("outer binding changed inside fold")
        return self.emit(Node("fold", (seq, init), body=child.finish(result)))

    def finish(self, *outputs: int) -> Block:
        return Block(tuple(self.nodes), tuple(outputs))


def _infer(block: Block, env: list[str], depth: int) -> tuple[str, ...]:
    if depth > MAX_FOLD_DEPTH:
        raise ValueError("fold depth")
    for node in block.nodes:
        op = node.op
        if any(type(i) is not int or not 0 <= i < len(env) for i in node.args):
            raise ValueError("SSA order")
        sig = "".join(env[i] for i in node.args)
        if op != "fold" and node.body is not None:
            raise ValueError("unexpected block")
        if op in ("S", "B", "I"):
            if sig or type(node.literal) is not {"S": float, "I": int, "B": bool}[op]:
                raise ValueError("literal")
            if op == "I" and abs(cast(int, node.literal)) > 2**63 - 1:
                raise ValueError("integer overflow")
            out = op
        elif node.literal is not None:
            raise ValueError("unexpected literal")
        elif (
            op == "fold" and len(sig) == 2 and sig[0] in "IVML" and sig[1] in "SIBVM" and node.body
        ):
            out = sig[1]
            if _infer(node.body, env + ["I", out], depth + 1) != (out,):
                raise ValueError("accumulator")
        elif op == "if_else" and len(sig) == 3 and sig[0] == "B" and sig[1] == sig[2]:
            out = sig[1]
        elif op == "let" and len(sig) == 1:
            out = sig
        elif op == "len" and sig in ("V", "M", "L"):
            out = "I"
        elif op in OPS and OPS[op][0] == sig:
            out = OPS[op][1]
        else:
            raise ValueError(f"invalid operation {op}({sig})")
        env.append(out)
    if any(type(i) is not int or not 0 <= i < len(env) for i in block.outputs):
        raise ValueError("output index")
    return tuple(env[i] for i in block.outputs)


def _sizes(block: Block, sizes: list[int]) -> tuple[int, int]:
    count = len(block.nodes)
    for node in block.nodes:
        size = 1 + sum(sizes[i] for i in node.args)
        if node.body:
            inner, expanded = _sizes(node.body, sizes + [0, 0])
            count += inner
            size += expanded
        sizes.append(size)
    return count, sum(sizes[i] for i in block.outputs)


def measure_ir_structure(prog: IRProgram) -> dict[str, int]:
    stats = [_sizes(b, [0] * len(t)) for b, t in zip(prog.parts(), INPUTS)]
    return dict(
        step_body=stats[0][0],
        summarize=stats[1][0],
        predict_query=stats[2][0],
        N_uniq=sum(n for n, _ in stats),
        N_tree=sum(s for _, s in stats),
    )


def validate_ir_program(prog: IRProgram, limits: Limits = Limits()) -> None:
    for part, inputs, expected in zip(prog.parts(), INPUTS, OUTPUTS):
        if _infer(part, list(inputs), 0) != expected:
            raise ValueError("part output types")
    stats = measure_ir_structure(prog)
    if (
        any(stats[k] > n for k, n in zip(("step_body", "summarize", "predict_query"), limits.parts))
        or stats["N_tree"] > limits.tree
    ):
        raise ValueError(f"structure limit {stats}")


B1B_FROZEN_LIMITS = Limits((48, 144, 48), 32768, 200000)


def _canonical_block(block: Block, inputs: int) -> Block:
    # Intern symbolic bindings before lowering. Fold locals have lexical (depth, slot)
    # identities, so dead outer bindings cannot influence child indices.
    entries: list[tuple[int, Node, int | None]] = []
    index: dict[tuple[int, Node, type, int | None], int] = {}

    def intern(level: int, node: Node, body: int | None = None) -> int:
        key = (level, node, type(node.literal), body)
        if key not in index:
            index[key] = len(entries)
            entries.append((level, node, body))
        return index[key]

    def read(part: Block, level: int, env: list[int]) -> tuple[int, ...]:
        for item in part.nodes:
            args = tuple(env[i] for i in item.args)
            if item.op == "let":
                env.append(args[0])
                continue
            body = None
            if item.body is not None:
                locals_ = [intern(level + 1, Node("slot", (j,))) for j in range(2)]
                (body,) = read(item.body, level + 1, env + locals_)
            env.append(intern(level, Node(item.op, args, item.literal), body))
        return tuple(env[i] for i in part.outputs)

    initial = [intern(0, Node("slot", (i,))) for i in range(inputs)]
    roots = read(block, 0, initial.copy())

    def lower(level: int, ids: dict[int, int], offset: int, outputs: tuple[int, ...]) -> Block:
        nodes: list[Node] = []
        seen: set[int] = set()

        def visit(key: int) -> None:
            if key in ids or key in seen:
                return
            seen.add(key)
            depth, node, body = entries[key]
            if node.op == "slot":
                return
            for arg in node.args:
                visit(arg)
            if body is not None:
                visit(body)
            if depth != level:
                return
            pos = offset + len(nodes)
            child = None
            if body is not None:
                links = ids.copy()
                for j in range(2):
                    links[intern(level + 1, Node("slot", (j,)))] = pos + j
                child = lower(level + 1, links, pos + 2, (body,))
            ids[key] = pos
            nodes.append(Node(node.op, tuple(ids[i] for i in node.args), node.literal, child))

        for root in outputs:
            visit(root)
        return Block(tuple(nodes), tuple(ids[k] for k in outputs))

    return lower(0, {key: i for i, key in enumerate(initial)}, inputs, roots)


def normalize_ir_program(prog: IRProgram) -> IRProgram:
    parts: list[Block] = []
    for part, inputs, expected in zip(prog.parts(), INPUTS, OUTPUTS):
        if _infer(part, list(inputs), 0) != expected:
            raise ValueError("part output types")
        parts.append(_canonical_block(part, len(inputs)))
    return IRProgram(*parts)


def _volume(x: Value) -> int:
    if not isinstance(x, tuple):
        return 1
    return len(x) * (len(x[0]) if x and isinstance(x[0], tuple) else 1)


def execute(block: Block, inputs: tuple[Value, ...], meter: CostModel) -> tuple[Value, ...]:
    """Run a validated block; if_else selects between already evaluated SSA values."""
    env = list(inputs)
    for node in block.nodes:
        op = node.op
        args = tuple(env[i] for i in node.args)
        if op == "fold":
            seq, acc = args
            n = seq if isinstance(seq, int) else len(cast(Vec | Mat | Log, seq))
            if not 0 <= n <= MAX_FOLD_LEN or node.body is None:
                raise ValueError("fold length")
            meter.charge(_volume(acc))
            for i in range(n):
                meter.charge(1)
                meter.ledger.total_fold_iters += 1
                (acc,) = execute(node.body, (*env, i, acc), meter)
            env.append(acc)
            continue
        cost = 1
        if op == "vec_zeros":
            cost = dimension(cast(int, args[0]))
        elif op == "mat_zeros":
            cost = dimension(cast(int, args[0])) * dimension(cast(int, args[1]))
        elif op == "vec_set":
            v, i, _ = cast(tuple[Vec, int, float], args)
            if 0 <= i < len(v):
                cost = len(v)
        elif op == "mat_set":
            mat, i, j, _ = cast(tuple[Mat, int, int, float], args)
            if 0 <= i < len(mat) and 0 <= j < len(mat[i]):
                cost = _volume(mat)
        meter.charge(cost)
        value: Value
        if node.literal is not None:
            value = node.literal
        elif op == "if_else":
            value = args[1] if args[0] else args[2]
        elif op == "let":
            value = args[0]
        elif op == "len":
            value = len(cast(Vec | Mat | Log, args[0]))
        else:
            value = OPS[op][2](*args)
        if type(value) is float:
            value = scalar(value)
        if type(value) is int and abs(value) > 2**63 - 1:
            raise ValueError("integer overflow")
        env.append(value)
    return tuple(env[i] for i in block.outputs)
