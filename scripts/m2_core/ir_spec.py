from __future__ import annotations

import hashlib
import json
import math
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

Kind = Literal["S", "I", "B", "V", "M", "L"]
Scalar, Int, Bool, Vec, Mat, Log = "SIBVML"
INPUTS = "SSSSVVVI"
OUTPUTS = "SSSSVVS"
N_UNIQ, N_TREE, B_OPS_EPISODE = 48, 4096, 200000


class Fault(ValueError):
    pass


class InvalidCandidateFault(Fault):
    def __init__(self, message: str = "GENERATOR_INVALID_CANDIDATE") -> None:
        super().__init__("GENERATOR_INVALID_CANDIDATE")


class SizeLimitExceeded(InvalidCandidateFault):
    pass


class OpsLimitExceeded(Fault):
    def __init__(self) -> None:
        super().__init__("PARITY_BROKEN")


@dataclass
class BudgetLedger:
    synthesized_candidates: int = 0
    invalid_candidates: int = 0
    skipped_or_cached_evals: int = 0
    actual_episode_evals: int = 0
    actual_env_resets: int = 0
    internal_probe_calls: int = 0
    attempted_steps: int = 0
    succeeded_steps: int = 0
    total_ir_ops: int = 0
    oe_probe_calls: int = 0

    def merge(self, other: BudgetLedger) -> None:
        for k, v in vars(other).items():
            setattr(self, k, getattr(self, k) + v)


@dataclass
class CostModel:
    ledger: BudgetLedger = field(default_factory=BudgetLedger)
    limit: int = B_OPS_EPISODE
    used: int = 0

    def charge(self, n: int = 1) -> None:
        if self.used + n > min(self.limit, B_OPS_EPISODE):
            raise OpsLimitExceeded()
        self.used += n
        self.ledger.total_ir_ops += n


@dataclass(frozen=True, eq=False)
class Node:
    op: str
    args: tuple[int, ...] = ()
    literal: int | float | bool | None = None
    body: Block | None = None

    def key(self) -> tuple[Any, ...]:
        return self.op, self.args, type(self.literal), self.literal, self.body

    def __hash__(self) -> int:
        return hash(self.key())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Node) and self.key() == other.key()


@dataclass(frozen=True)
class Block:
    nodes: tuple[Node, ...]
    outputs: tuple[int, ...]
    inputs: str = INPUTS


def _canonical_block(block: Block) -> Block:
    ids = list(range(len(block.inputs)))
    nodes: list[Node] = []
    seen: dict[tuple[Any, ...], int] = {}
    for node in block.nodes:
        if any(type(i) is not int or not 0 <= i < len(ids) for i in node.args):
            raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
        args = tuple(ids[i] for i in node.args)
        body = _canonical_block(node.body) if node.body else None
        key = (node.op, args, type(node.literal), node.literal, body)
        if key not in seen:
            seen[key] = len(block.inputs) + len(nodes)
            nodes.append(Node(node.op, args, node.literal, body))
        ids.append(seen[key])
    if any(type(i) is not int or not 0 <= i < len(ids) for i in block.outputs):
        raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
    return Block(tuple(nodes), tuple(ids[i] for i in block.outputs), block.inputs)


def scalar(x: float) -> float:
    if not math.isfinite(x):
        raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
    return float(max(-1e12, min(1e12, x)))


def safe_div(x: float, y: float) -> float:
    return x / y if abs(y) > 1e-9 else 0.0


def set_at(v: tuple[float, ...], i: int, x: float) -> tuple[float, ...]:
    return v[:i] + (x,) + v[i + 1 :] if 0 <= i < len(v) else v


OPS: dict[str, tuple[str, str, Callable[..., Any]]] = {
    "add": ("SS", "S", operator.add),
    "mul": ("SS", "S", operator.mul),
    "sub": ("SS", "S", operator.sub),
    "safe_div": ("SS", "S", safe_div),
    "max": ("SS", "S", max),
    "min": ("SS", "S", min),
    "abs": ("S", "S", abs),
    "safe_sqrt": ("S", "S", lambda x: math.sqrt(max(0.0, x))),
    "safe_log": ("S", "S", lambda x: math.log(max(1e-9, x))),
    "iadd": ("II", "I", operator.add),
    "isub": ("II", "I", operator.sub),
    "to_s": ("I", "S", float),
    "lt": ("SS", "B", operator.lt),
    "gt": ("SS", "B", operator.gt),
    "vec_get": ("VI", "S", lambda v, i: v[i] if 0 <= i < len(v) else 0.0),
    "vec_set": ("VIS", "V", set_at),
    "vec_zeros": ("I", "V", lambda n: (0.0,) * max(0, min(256, n))),
    "len": ("V", "I", len),
}


def _inspect(block: Block, depth: int, measure: bool) -> dict[str, Any]:
    if not isinstance(block, Block) or type(block.inputs) is not str or type(block.nodes) is not tuple or type(block.outputs) is not tuple or depth > 2 or any(t not in "SIBVML" for t in block.inputs):
        raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
    types = block.inputs
    sizes = [1] * len(types)
    count = len(block.nodes)
    for n in block.nodes:
        if not isinstance(n, Node) or type(n.op) is not str or type(n.args) is not tuple:
            raise InvalidCandidateFault()
        if any(type(i) is not int or not 0 <= i < len(types) for i in n.args):
            raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
        sig = "".join(types[i] for i in n.args)
        op = n.op
        size = 1 + sum(sizes[i] for i in n.args) if measure else 0
        if op != "fold" and n.body is not None:
            raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
        if op in ("S", "I", "B"):
            if (
                sig
                or type(n.literal) is not {"S": float, "I": int, "B": bool}[op]
                or abs(n.literal) > 1e12
                or not math.isfinite(n.literal)
            ):
                raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
            t = op
        elif n.literal is not None:
            raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
        elif op == "let" and len(sig) == 1:
            t = sig
        elif op == "if_else" and len(sig) == 3 and sig[0] == "B" and sig[1] == sig[2]:
            t = sig[1]
        elif op == "fold" and sig == "VS" and isinstance(n.body, Block) and n.body.inputs == "SSI":
            stats = _inspect(n.body, depth + 1, measure)
            if stats["types"] != "S":
                raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
            count += stats["N_uniq"]
            size += stats["N_tree"]
            t = "S"
        elif op in OPS and sig == OPS[op][0]:
            t = OPS[op][1]
        else:
            raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
        sizes.append(size)
        types += t
    if any(type(i) is not int or not 0 <= i < len(types) for i in block.outputs):
        raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
    return dict(
        N_uniq=count,
        N_tree=sum(sizes[i] for i in block.outputs),
        types="".join(types[i] for i in block.outputs),
    )


def measure_ir_structure(block: Block, depth: int = 0) -> dict[str, Any]:
    return _inspect(block, depth, True)


def validate(block: Block) -> Block:
    if (not isinstance(block, Block) or block.inputs != INPUTS
        or type(block.outputs) is not tuple or len(block.outputs) != len(OUTPUTS)
        or _inspect(block, 0, False)["types"] != OUTPUTS):
        raise InvalidCandidateFault()
    b = _canonical_block(block)
    stats = measure_ir_structure(b)
    if stats["N_uniq"] > N_UNIQ or stats["N_tree"] > N_TREE:
        raise SizeLimitExceeded()
    return b


def execute(block: Block, inputs: tuple[Any, ...], meter: CostModel) -> tuple[Any, ...]:
    vals = list(inputs)
    for n in block.nodes:
        if not isinstance(n, Node) or type(n.op) is not str or type(n.args) is not tuple:
            raise InvalidCandidateFault()
        meter.charge()
        a = [vals[i] for i in n.args]
        if n.literal is not None:
            x = n.literal
        elif n.op == "let":
            x = a[0]
        elif n.op == "if_else":
            x = a[1] if a[0] else a[2]
        elif n.op == "fold":
            assert n.body
            x = a[1]
            for i, y in enumerate(a[0]):
                meter.charge()
                x = execute(n.body, (x, y, i), meter)[0]
        else:
            x = OPS[n.op][2](*a)
            if type(x) is float:
                x = scalar(x)
            elif type(x) is int:
                x = max(-(10**12), min(10**12, x))
        vals.append(x)
    return tuple(vals[i] for i in block.outputs)


def canonical(data: Any) -> bytes:
    return json.dumps(
        data, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
