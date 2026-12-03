"""NEURO-RSI Domain-Agnostic Typed Functional Basis & Weighted Observational-Equivalence Search.

Implements RFC_R2_1D_DREAMCODER_STITCH_OE.md §2 strictly domain-agnostically:
- ZERO benchmark names, ZERO category names, ZERO task-specific rule vocabulary.
- ZERO `app/` imports, ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `ast.While`.
- `CORE_PRIMITIVES` is strictly capped at `<= 20` general-purpose functional primitives
  (constants/input, elementary integer arithmetic & predicates, generic sequence operations,
  and higher-order combinators `map_fn` / `filter_fn` / `scanl_fn`).
- Best-First priority-weighted search driven by `w_op = -log P_guide(op | x) + alpha_size`,
  pruning redundant subtrees with identical type and training-example output tuple
  (Observational Equivalence).
- Deterministic compilation of discovered `ExprNode` trees (and evolved `concept_lib`
  abstractions) into 100% standard pure Python (`def solve(x): ...` + `import concept_lib`)
  ready for `ConstitutionalJudge.verify_candidate`.
"""

from __future__ import annotations

import ast
import copy
import heapq
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

# ==============================================================================
# 1. Type System & Strict <= 20 Generic Functional Basis (`CORE_PRIMITIVES`)
# ==============================================================================

MAX_CORE_PRIMITIVES: int = 20

T_INT: str = "INT"
T_BOOL: str = "BOOL"
T_LIST: str = "LIST_INT"
T_FN_I2I: str = "FN_I2I"
T_FN_I2B: str = "FN_I2B"
T_FN_II2I: str = "FN_II2I"

VALUE_TYPES: frozenset[str] = frozenset({T_INT, T_BOOL, T_LIST})
FN_TYPES: frozenset[str] = frozenset({T_FN_I2I, T_FN_I2B, T_FN_II2I})
ALL_TYPES: frozenset[str] = VALUE_TYPES | FN_TYPES

_MAX_SEQ_LEN: int = 128
_MAX_INT_ABS: int = 10**7


@dataclass(frozen=True)
class PrimitiveSpec:
    """Typed specification for one domain-agnostic functional primitive."""

    name: str
    arg_types: tuple[str, ...]
    ret_type: str
    code_repr: str
    category: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arg_types": list(self.arg_types),
            "ret_type": self.ret_type,
            "code_repr": self.code_repr,
            "category": self.category,
        }


# Strictly <= 20 generic functional primitives (ZERO domain-specific composite rules)
CORE_PRIMITIVES: tuple[PrimitiveSpec, ...] = (
    # Constants & Input (3)
    PrimitiveSpec("x", (), T_LIST, "# input sequence\ndef op(x): return x", "input_const"),
    PrimitiveSpec("c0", (), T_INT, "# integer constant zero\ndef op(): return 0", "input_const"),
    PrimitiveSpec("c1", (), T_INT, "# integer constant one\ndef op(): return 1", "input_const"),
    # Elementary Integer Arithmetic & Predicates (6)
    PrimitiveSpec("add", (T_INT, T_INT), T_INT, "# integer addition\ndef op(a, b): return a + b", "int_op"),
    PrimitiveSpec("sub", (T_INT, T_INT), T_INT, "# integer subtraction\ndef op(a, b): return a - b", "int_op"),
    PrimitiveSpec(
        "mod",
        (T_INT, T_INT),
        T_INT,
        "# integer modulo\ndef op(a, b): return a % b",
        "int_op",
    ),
    PrimitiveSpec("eq", (T_INT, T_INT), T_BOOL, "# integer equality\ndef op(a, b): return a == b", "int_pred"),
    PrimitiveSpec("lt", (T_INT, T_INT), T_BOOL, "# integer less-than\ndef op(a, b): return a < b", "int_pred"),
    PrimitiveSpec("not_b", (T_BOOL,), T_BOOL, "# boolean negation\ndef op(a): return not a", "bool_op"),
    # Generic Sequence Operations (8)
    PrimitiveSpec("head", (T_LIST,), T_INT, "# first element\ndef op(a): return a[0]", "seq_op"),
    PrimitiveSpec("tail", (T_LIST,), T_LIST, "# drop first element\ndef op(a): return a[1:]", "seq_op"),
    PrimitiveSpec("init", (T_LIST,), T_LIST, "# drop last element\ndef op(a): return a[:-1]", "seq_op"),
    PrimitiveSpec("rev", (T_LIST,), T_LIST, "# reverse sequence\ndef op(a): return a[::-1]", "seq_op"),
    PrimitiveSpec("sort", (T_LIST,), T_LIST, "# ascending sort\ndef op(a): return sorted(a)", "seq_op"),
    PrimitiveSpec("length", (T_LIST,), T_INT, "# sequence length\ndef op(a): return len(a)", "seq_op"),
    PrimitiveSpec("singleton", (T_INT,), T_LIST, "# wrap element in sequence\ndef op(a): return [a]", "seq_op"),
    PrimitiveSpec(
        "concat",
        (T_LIST, T_LIST),
        T_LIST,
        "# concatenate two sequences\ndef op(a, b): return a + b",
        "seq_op",
    ),
    # Generic Higher-Order Combinators (3)
    PrimitiveSpec(
        "map_fn",
        (T_FN_I2I, T_LIST),
        T_LIST,
        "# map unary function over sequence\ndef op(f, a): return [f(v) for v in a]",
        "higher_order",
    ),
    PrimitiveSpec(
        "filter_fn",
        (T_FN_I2B, T_LIST),
        T_LIST,
        "# filter sequence by predicate\ndef op(p, a): return [v for v in a if p(v)]",
        "higher_order",
    ),
    PrimitiveSpec(
        "scanl_fn",
        (T_FN_II2I, T_LIST),
        T_LIST,
        "# left cumulative scan over sequence\ndef op(f, a): acc=a[0]; out=[acc]; [out.append(acc:=f(acc,v)) for v in a[1:]]; return out",
        "higher_order",
    ),
)

assert len(CORE_PRIMITIVES) <= MAX_CORE_PRIMITIVES, (
    f"CORE_PRIMITIVES exceeds cap {MAX_CORE_PRIMITIVES}: {len(CORE_PRIMITIVES)}"
)

CORE_PRIMITIVE_MAP: dict[str, PrimitiveSpec] = {p.name: p for p in CORE_PRIMITIVES}
CORE_PRIMITIVE_NAMES: tuple[str, ...] = tuple(p.name for p in CORE_PRIMITIVES)


# ==============================================================================
# 2. Canonical S-Expression AST (`ExprNode`) & Evolved Concept Representation
# ==============================================================================


@dataclass(frozen=True)
class ExprNode:
    """Immutable canonical typed functional expression tree.

    Special structural ops:
    - `lam1` : unary lambda binding `$0` (type `T_FN_I2I` or `T_FN_I2B`)
    - `lam2` : binary lambda binding `$0`, `$1` (type `T_FN_II2I`)
    - `$0`, `$1` : De Bruijn local lambda variables (type `T_INT`)
    - `#0`, `#1` : Stitch abstraction argument slots (only inside concept bodies)
    """

    op: str
    args: tuple["ExprNode", ...] = ()
    type_tag: str = T_LIST

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def depth(self) -> int:
        if not self.args:
            return 0
        return 1 + max(a.depth() for a in self.args)

    def to_sexpr(self) -> str:
        if not self.args:
            return self.op
        return f"({self.op} " + " ".join(a.to_sexpr() for a in self.args) + ")"

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "type_tag": self.type_tag,
            "args": [a.to_dict() for a in self.args],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExprNode":
        return cls(
            op=str(data["op"]),
            type_tag=str(data["type_tag"]),
            args=tuple(cls.from_dict(a) for a in data.get("args", ())),
        )

    def collect_ops(self, *, include_structural: bool = False) -> list[str]:
        out: list[str] = []
        if include_structural or self.op not in ("lam1", "lam2", "$0", "$1", "#0", "#1"):
            out.append(self.op)
        for a in self.args:
            out.extend(a.collect_ops(include_structural=include_structural))
        return out

    def used_concepts(self, concept_names: frozenset[str] | set[str]) -> list[str]:
        seen: list[str] = []
        for op in self.collect_ops(include_structural=False):
            if op in concept_names and op not in seen:
                seen.append(op)
        return seen


@dataclass(frozen=True)
class EvolvedConcept:
    """Stitch-promoted reusable typed lambda abstraction stored in `concept_lib`."""

    name: str
    arg_types: tuple[str, ...]
    ret_type: str
    body: ExprNode
    python_source: str
    expr_size: int
    ast_nodes: int
    delta_mdl: int = 0
    promoted_generation: int = 0
    last_reuse_count: int = 0
    zero_contrib_streak: int = 0
    distinct_core_ops: int = 0

    @property
    def arity(self) -> int:
        return len(self.arg_types)

    def code_repr(self) -> str:
        sig = ", ".join(self.arg_types)
        return f"# concept: {self.name} | ({sig}) -> {self.ret_type}\n{self.python_source.strip()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arg_types": list(self.arg_types),
            "ret_type": self.ret_type,
            "body": self.body.to_dict(),
            "body_sexpr": self.body.to_sexpr(),
            "python_source": self.python_source,
            "expr_size": int(self.expr_size),
            "ast_nodes": int(self.ast_nodes),
            "delta_mdl": int(self.delta_mdl),
            "promoted_generation": int(self.promoted_generation),
            "last_reuse_count": int(self.last_reuse_count),
            "zero_contrib_streak": int(self.zero_contrib_streak),
            "distinct_core_ops": int(self.distinct_core_ops),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvolvedConcept":
        return cls(
            name=str(data["name"]),
            arg_types=tuple(str(t) for t in data.get("arg_types", ())),
            ret_type=str(data["ret_type"]),
            body=ExprNode.from_dict(data["body"]),
            python_source=str(data["python_source"]),
            expr_size=int(data["expr_size"]),
            ast_nodes=int(data["ast_nodes"]),
            delta_mdl=int(data.get("delta_mdl", 0)),
            promoted_generation=int(data.get("promoted_generation", 0)),
            last_reuse_count=int(data.get("last_reuse_count", 0)),
            zero_contrib_streak=int(data.get("zero_contrib_streak", 0)),
            distinct_core_ops=int(data.get("distinct_core_ops", 0)),
        )


def build_concept_lib_source(concepts: Sequence[EvolvedConcept]) -> str:
    """Render all promoted concepts into a clean pure-Python `concept_lib.py` module."""
    if not concepts:
        return ""
    blocks: list[str] = []
    needs_scanl = any("_scanl(" in c.python_source for c in concepts)
    if needs_scanl:
        blocks.append(_SCANL_HELPER_PY)
    for c in concepts:
        blocks.append(c.python_source.strip())
    return "\n\n".join(blocks).strip() + "\n"


# ==============================================================================
# 3. Safe Bounded Evaluation Engine (Zero `ast.While`, Zero Exceptions Leaked)
# ==============================================================================

_SCANL_HELPER_PY: str = (
    "def _scanl(_fn, _seq):\n"
    "    if not _seq:\n"
    "        return []\n"
    "    _acc = _seq[0]\n"
    "    _out = [_acc]\n"
    "    for _item in _seq[1:]:\n"
    "        _acc = _fn(_acc, _item)\n"
    "        _out.append(_acc)\n"
    "    return _out"
)


def _check_int(v: Any) -> tuple[bool, int]:
    if isinstance(v, bool) or not isinstance(v, int):
        return False, 0
    if abs(v) > _MAX_INT_ABS:
        return False, 0
    return True, v


def _check_list(v: Any) -> tuple[bool, list[int]]:
    if not isinstance(v, list):
        return False, []
    if len(v) > _MAX_SEQ_LEN:
        return False, []
    out: list[int] = []
    for item in v:
        ok, iv = _check_int(item)
        if not ok:
            return False, []
        out.append(iv)
    return True, out


def _check_val(val: Any, expected_type: str) -> tuple[bool, Any]:
    if expected_type == T_INT:
        return _check_int(val)
    if expected_type == T_BOOL:
        if isinstance(val, bool):
            return True, val
        return False, False
    if expected_type == T_LIST:
        return _check_list(val)
    return False, None


def _obs_signature(values: Sequence[Any], type_tag: str) -> Any:
    """Fast canonical hashable signature distinguishing bool/int/list values."""
    if type_tag == T_BOOL:
        return tuple(bool(v) for v in values)
    if type_tag == T_INT:
        return tuple(int(v) for v in values)
    if type_tag == T_LIST:
        return tuple(tuple(lst) for lst in values)
    return json.dumps(values, separators=(",", ":"))


class _FastEvalError(Exception):
    """Internal bounded-evaluation sentinel raised on overflow, empty-head, or div-by-zero."""


def _build_fast_expr_closure(
    expr: ExprNode,
    compiled_concepts: Mapping[str, Callable[..., Any]],
) -> Callable[[list[int], tuple[Any, ...], int, int], Any]:
    """Compile an `ExprNode` into a zero-interpreter native Python closure (ZERO `ast.While`)."""
    op = expr.op

    if op == "x":
        return lambda x_val, slots, l0, l1: x_val
    if op == "c0":
        return lambda x_val, slots, l0, l1: 0
    if op == "c1":
        return lambda x_val, slots, l0, l1: 1
    if op == "$0":
        return lambda x_val, slots, l0, l1: l0
    if op == "$1":
        return lambda x_val, slots, l0, l1: l1
    if op == "#0":
        return lambda x_val, slots, l0, l1: slots[0]
    if op == "#1":
        return lambda x_val, slots, l0, l1: slots[1]

    if op == "lam1":
        f_body = _build_fast_expr_closure(expr.args[0], compiled_concepts)

        def _mk_lam1(x_val: list[int], slots: tuple[Any, ...], l0: int, l1: int) -> Callable[[int], Any]:
            return lambda v0: f_body(x_val, slots, v0, l1)

        return _mk_lam1

    if op == "lam2":
        f_body2 = _build_fast_expr_closure(expr.args[0], compiled_concepts)

        def _mk_lam2(x_val: list[int], slots: tuple[Any, ...], l0: int, l1: int) -> Callable[[int, int], Any]:
            return lambda v0, v1: f_body2(x_val, slots, v0, v1)

        return _mk_lam2

    if op == "map_fn" and expr.args[0].op == "lam1":
        f_body_m = _build_fast_expr_closure(expr.args[0].args[0], compiled_concepts)
        f_seq_m = _build_fast_expr_closure(expr.args[1], compiled_concepts)

        def _map_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> tuple[int, ...]:
            seq = f_seq_m(x_val, slots, l0, l1)
            out: list[int] = []
            for el in seq:
                rv = f_body_m(x_val, slots, el, l1)
                if isinstance(rv, bool) or not isinstance(rv, int) or abs(rv) > _MAX_INT_ABS:
                    raise _FastEvalError()
                out.append(rv)
            return tuple(out)

        return _map_fast

    if op == "filter_fn" and expr.args[0].op == "lam1":
        f_pred_f = _build_fast_expr_closure(expr.args[0].args[0], compiled_concepts)
        f_seq_f = _build_fast_expr_closure(expr.args[1], compiled_concepts)

        def _filter_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> tuple[int, ...]:
            seq = f_seq_f(x_val, slots, l0, l1)
            out_f: list[int] = []
            for el in seq:
                bv = f_pred_f(x_val, slots, el, l1)
                if not isinstance(bv, bool):
                    raise _FastEvalError()
                if bv:
                    out_f.append(el)
            return tuple(out_f)

        return _filter_fast

    if op == "scanl_fn" and expr.args[0].op == "lam2":
        f_step_s = _build_fast_expr_closure(expr.args[0].args[0], compiled_concepts)
        f_seq_s = _build_fast_expr_closure(expr.args[1], compiled_concepts)

        def _scanl_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> tuple[int, ...]:
            seq = f_seq_s(x_val, slots, l0, l1)
            if not seq:
                return ()
            acc = seq[0]
            out_s: list[int] = [acc]
            for el in seq[1:]:
                nv = f_step_s(x_val, slots, acc, el)
                if isinstance(nv, bool) or not isinstance(nv, int) or abs(nv) > _MAX_INT_ABS:
                    raise _FastEvalError()
                acc = nv
                out_s.append(acc)
            return tuple(out_s)

        return _scanl_fast

    arg_fns = tuple(_build_fast_expr_closure(a, compiled_concepts) for a in expr.args)

    if op == "not_b":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: not bool(f0(x_val, slots, l0, l1))
    if op == "head":
        f0 = arg_fns[0]

        def _head_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> int:
            s = f0(x_val, slots, l0, l1)
            if not s:
                raise _FastEvalError()
            return s[0]

        return _head_fast
    if op == "tail":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: f0(x_val, slots, l0, l1)[1:]
    if op == "init":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: f0(x_val, slots, l0, l1)[:-1]
    if op == "rev":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: f0(x_val, slots, l0, l1)[::-1]
    if op == "sort":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: tuple(sorted(f0(x_val, slots, l0, l1)))
    if op == "length":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: len(f0(x_val, slots, l0, l1))
    if op == "singleton":
        f0 = arg_fns[0]
        return lambda x_val, slots, l0, l1: (f0(x_val, slots, l0, l1),)
    if op == "add":
        f0, f1 = arg_fns

        def _add_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> int:
            r = f0(x_val, slots, l0, l1) + f1(x_val, slots, l0, l1)
            if abs(r) > _MAX_INT_ABS:
                raise _FastEvalError()
            return r

        return _add_fast
    if op == "sub":
        f0, f1 = arg_fns

        def _sub_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> int:
            r = f0(x_val, slots, l0, l1) - f1(x_val, slots, l0, l1)
            if abs(r) > _MAX_INT_ABS:
                raise _FastEvalError()
            return r

        return _sub_fast
    if op == "mod":
        f0, f1 = arg_fns

        def _mod_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> int:
            b = f1(x_val, slots, l0, l1)
            if b == 0:
                raise _FastEvalError()
            return f0(x_val, slots, l0, l1) % b

        return _mod_fast
    if op == "eq":
        f0, f1 = arg_fns
        return lambda x_val, slots, l0, l1: f0(x_val, slots, l0, l1) == f1(x_val, slots, l0, l1)
    if op == "lt":
        f0, f1 = arg_fns
        return lambda x_val, slots, l0, l1: f0(x_val, slots, l0, l1) < f1(x_val, slots, l0, l1)
    if op == "concat":
        f0, f1 = arg_fns

        def _concat_fast(x_val: Sequence[int], slots: tuple[Any, ...], l0: int, l1: int) -> tuple[int, ...]:
            a = f0(x_val, slots, l0, l1)
            b = f1(x_val, slots, l0, l1)
            if len(a) + len(b) > _MAX_SEQ_LEN:
                raise _FastEvalError()
            if type(a) is not type(b):
                return tuple(a) + tuple(b)
            return a + b

        return _concat_fast

    if op in compiled_concepts:
        cfn = compiled_concepts[op]
        if len(arg_fns) == 0:
            return lambda x_val, slots, l0, l1: cfn(x_val, ())
        if len(arg_fns) == 1:
            f0 = arg_fns[0]
            return lambda x_val, slots, l0, l1: cfn(x_val, (f0(x_val, slots, l0, l1),))
        if len(arg_fns) == 2:
            f0, f1 = arg_fns
            return lambda x_val, slots, l0, l1: cfn(x_val, (f0(x_val, slots, l0, l1), f1(x_val, slots, l0, l1)))
        return lambda x_val, slots, l0, l1: cfn(x_val, tuple(af(x_val, slots, l0, l1) for af in arg_fns))

    raise ValueError(f"Unsupported operator in fast closure compiler: {op}")


def compile_concepts_to_fast_callables(
    concepts: Sequence[EvolvedConcept],
) -> dict[str, Callable[[list[int], tuple[Any, ...]], Any]]:
    """Pre-compile an ordered sequence of `EvolvedConcept`s into fast bounded native closures."""
    raw_map: dict[str, Callable[[list[int], tuple[Any, ...]], Any]] = {}
    for c in concepts:
        body_fn = _build_fast_expr_closure(c.body, raw_map)
        ret_t = c.ret_type

        def _mk_concept_fn(
            bfn: Callable[[list[int], tuple[Any, ...], int, int], Any],
            rt: str,
        ) -> Callable[[list[int], tuple[Any, ...]], Any]:
            def _eval_c(x_val: Sequence[int], slots: tuple[Any, ...]) -> Any:
                val = bfn(x_val, slots, 0, 0)
                if rt == T_LIST:
                    if not isinstance(val, (tuple, list)) or len(val) > _MAX_SEQ_LEN:
                        raise _FastEvalError()
                    return val if isinstance(val, tuple) else tuple(val)
                elif rt == T_INT:
                    if isinstance(val, bool) or not isinstance(val, int) or abs(val) > _MAX_INT_ABS:
                        raise _FastEvalError()
                elif rt == T_BOOL:
                    if not isinstance(val, bool):
                        raise _FastEvalError()
                return val

            return _eval_c

        raw_map[c.name] = _mk_concept_fn(body_fn, ret_t)
    return raw_map


def compile_concept_to_safe_callable(
    concept: EvolvedConcept,
    prior_concepts: Sequence[EvolvedConcept] = (),
) -> Callable[[list[int], tuple[Any, ...]], tuple[bool, Any]]:
    """Public safe wrapper returning `(ok, value)` for a single pre-compiled `EvolvedConcept`."""
    ordered = list(prior_concepts) + [concept]
    raw_map = compile_concepts_to_fast_callables(ordered)
    fn = raw_map[concept.name]
    is_list_ret = concept.ret_type == T_LIST

    def _safe_call(x_val: list[int], slots: tuple[Any, ...]) -> tuple[bool, Any]:
        try:
            t_slots = tuple(tuple(s) if isinstance(s, list) else s for s in slots)
            res = fn(tuple(x_val), t_slots)
            if is_list_ret and isinstance(res, tuple):
                return True, list(res)
            return True, res
        except (_FastEvalError, IndexError, ZeroDivisionError, ValueError, TypeError):
            return False, None

    return _safe_call


def eval_expr_on_input(
    expr: ExprNode,
    x_val: list[int],
    *,
    concepts: Mapping[str, EvolvedConcept] | None = None,
    slot_env: Mapping[str, Any] | None = None,
    local_env: Mapping[str, int] | None = None,
    recursion_budget: int = 48,
) -> tuple[bool, Any]:
    """Safely evaluate `ExprNode` on a single input list `x_val` with bounded size and depth."""
    if recursion_budget <= 0:
        return False, None
    op = expr.op
    c_map = concepts or {}

    if op == "x":
        return True, list(x_val)
    if op == "c0":
        return True, 0
    if op == "c1":
        return True, 1
    if op in ("$0", "$1"):
        if local_env is None or op not in local_env:
            return False, None
        return _check_int(local_env[op])
    if op in ("#0", "#1"):
        if slot_env is None or op not in slot_env:
            return False, None
        return True, copy.deepcopy(slot_env[op])

    if op == "lam1":
        body = expr.args[0]

        def _f1(v0: int) -> tuple[bool, Any]:
            env = dict(local_env or {})
            env["$0"] = v0
            return eval_expr_on_input(
                body,
                x_val,
                concepts=c_map,
                slot_env=slot_env,
                local_env=env,
                recursion_budget=recursion_budget - 1,
            )

        return True, _f1

    if op == "lam2":
        body = expr.args[0]

        def _f2(v0: int, v1: int) -> tuple[bool, Any]:
            env = dict(local_env or {})
            env["$0"] = v0
            env["$1"] = v1
            return eval_expr_on_input(
                body,
                x_val,
                concepts=c_map,
                slot_env=slot_env,
                local_env=env,
                recursion_budget=recursion_budget - 1,
            )

        return True, _f2

    # Evaluate arguments
    arg_vals: list[Any] = []
    for a in expr.args:
        ok, v = eval_expr_on_input(
            a,
            x_val,
            concepts=c_map,
            slot_env=slot_env,
            local_env=local_env,
            recursion_budget=recursion_budget - 1,
        )
        if not ok:
            return False, None
        arg_vals.append(v)

    # Primitive operators
    if op == "add":
        return _check_int(arg_vals[0] + arg_vals[1])
    if op == "sub":
        return _check_int(arg_vals[0] - arg_vals[1])
    if op == "mod":
        if arg_vals[1] == 0:
            return False, None
        return _check_int(arg_vals[0] % arg_vals[1])
    if op == "eq":
        return True, bool(arg_vals[0] == arg_vals[1])
    if op == "lt":
        return True, bool(arg_vals[0] < arg_vals[1])
    if op == "not_b":
        return True, (not bool(arg_vals[0]))
    if op == "head":
        seq = arg_vals[0]
        if not seq:
            return False, None
        return _check_int(seq[0])
    if op == "tail":
        return _check_list(arg_vals[0][1:])
    if op == "init":
        return _check_list(arg_vals[0][:-1])
    if op == "rev":
        return _check_list(arg_vals[0][::-1])
    if op == "sort":
        return _check_list(sorted(arg_vals[0]))
    if op == "length":
        return _check_int(len(arg_vals[0]))
    if op == "singleton":
        return _check_list([arg_vals[0]])
    if op == "concat":
        res = arg_vals[0] + arg_vals[1]
        if len(res) > _MAX_SEQ_LEN:
            return False, None
        return True, res
    if op == "map_fn":
        fn, seq = arg_vals[0], arg_vals[1]
        out: list[int] = []
        for elem in seq:
            ok, mv = fn(elem)
            if not ok:
                return False, None
            ok_i, iv = _check_int(mv)
            if not ok_i:
                return False, None
            out.append(iv)
        return True, out
    if op == "filter_fn":
        pred, seq = arg_vals[0], arg_vals[1]
        out_f: list[int] = []
        for elem in seq:
            ok, bv = pred(elem)
            if not ok or not isinstance(bv, bool):
                return False, None
            if bv:
                out_f.append(elem)
        return True, out_f
    if op == "scanl_fn":
        fn2, seq = arg_vals[0], arg_vals[1]
        if not seq:
            return True, []
        acc = seq[0]
        out_s: list[int] = [acc]
        for elem in seq[1:]:
            ok, nv = fn2(acc, elem)
            if not ok:
                return False, None
            ok_i, iv = _check_int(nv)
            if not ok_i:
                return False, None
            acc = iv
            out_s.append(acc)
        return True, out_s

    # Evolved Stitch concept invocation
    if op in c_map:
        concept = c_map[op]
        if len(arg_vals) != concept.arity:
            return False, None
        new_slots = {f"#{i}": arg_vals[i] for i in range(concept.arity)}
        return eval_expr_on_input(
            concept.body,
            x_val,
            concepts=c_map,
            slot_env=new_slots,
            local_env=None,
            recursion_budget=recursion_budget - 1,
        )

    return False, None


def eval_expr_on_examples(
    expr: ExprNode,
    inputs: Sequence[list[int]],
    *,
    concepts: Mapping[str, EvolvedConcept] | None = None,
) -> tuple[bool, tuple[Any, ...]]:
    """Evaluate `ExprNode` across all input examples, failing fast on any invalid execution."""
    outs: list[Any] = []
    for inp in inputs:
        ok, val = eval_expr_on_input(expr, inp, concepts=concepts)
        if not ok:
            return False, ()
        outs.append(val)
    return True, tuple(outs)


# ==============================================================================
# 4. Deterministic Compilation to Standard Pure Python (`def solve(x): ...`)
# ==============================================================================


def _compile_expr_inline(
    expr: ExprNode,
    *,
    slot_names: Mapping[str, str] | None = None,
    use_concept_lib_prefix: bool = True,
    concept_names: frozenset[str] = frozenset(),
    lam_var_depth: int = 0,
) -> tuple[str, bool]:
    """Compile `ExprNode` into a pure Python expression string + `needs_scanl` flag."""
    op = expr.op
    s_map = slot_names or {}

    if op == "x":
        return "x", False
    if op == "c0":
        return "0", False
    if op == "c1":
        return "1", False
    if op == "$0":
        return f"_v{lam_var_depth}", False
    if op == "$1":
        return f"_w{lam_var_depth}", False
    if op in ("#0", "#1"):
        return s_map.get(op, f"_p{op[1:]}"), False

    if op == "lam1":
        vn = f"_v{lam_var_depth + 1}"
        body_py, ns = _compile_expr_inline(
            expr.args[0],
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth + 1,
        )
        return f"(lambda {vn}: {body_py})", ns

    if op == "lam2":
        v0 = f"_v{lam_var_depth + 1}"
        v1 = f"_w{lam_var_depth + 1}"
        body_py, ns = _compile_expr_inline(
            expr.args[0],
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth + 1,
        )
        return f"(lambda {v0}, {v1}: {body_py})", ns

    # Higher-order combinators compiled to readable pure-Python expressions
    if op == "map_fn" and expr.args[0].op == "lam1":
        vn = f"_v{lam_var_depth + 1}"
        seq_py, ns1 = _compile_expr_inline(
            expr.args[1],
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth,
        )
        body_py, ns2 = _compile_expr_inline(
            expr.args[0].args[0],
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth + 1,
        )
        return f"[{body_py} for {vn} in ({seq_py})]", (ns1 or ns2)

    if op == "filter_fn" and expr.args[0].op == "lam1":
        vn = f"_v{lam_var_depth + 1}"
        seq_py, ns1 = _compile_expr_inline(
            expr.args[1],
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth,
        )
        pred_py, ns2 = _compile_expr_inline(
            expr.args[0].args[0],
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth + 1,
        )
        return f"[{vn} for {vn} in ({seq_py}) if ({pred_py})]", (ns1 or ns2)

    compiled_args: list[str] = []
    needs_scanl = False
    for a in expr.args:
        a_py, ns = _compile_expr_inline(
            a,
            slot_names=s_map,
            use_concept_lib_prefix=use_concept_lib_prefix,
            concept_names=concept_names,
            lam_var_depth=lam_var_depth,
        )
        compiled_args.append(a_py)
        needs_scanl = needs_scanl or ns

    if op == "add":
        return f"({compiled_args[0]} + {compiled_args[1]})", needs_scanl
    if op == "sub":
        return f"({compiled_args[0]} - {compiled_args[1]})", needs_scanl
    if op == "mod":
        return f"({compiled_args[0]} % {compiled_args[1]})", needs_scanl
    if op == "eq":
        return f"({compiled_args[0]} == {compiled_args[1]})", needs_scanl
    if op == "lt":
        return f"({compiled_args[0]} < {compiled_args[1]})", needs_scanl
    if op == "not_b":
        return f"(not ({compiled_args[0]}))", needs_scanl
    if op == "head":
        return f"({compiled_args[0]})[0]", needs_scanl
    if op == "tail":
        return f"({compiled_args[0]})[1:]", needs_scanl
    if op == "init":
        return f"({compiled_args[0]})[:-1]", needs_scanl
    if op == "rev":
        return f"({compiled_args[0]})[::-1]", needs_scanl
    if op == "sort":
        return f"sorted({compiled_args[0]})", needs_scanl
    if op == "length":
        return f"len({compiled_args[0]})", needs_scanl
    if op == "singleton":
        return f"[{compiled_args[0]}]", needs_scanl
    if op == "concat":
        return f"(({compiled_args[0]}) + ({compiled_args[1]}))", needs_scanl
    if op == "map_fn":
        return f"[{compiled_args[0]}(_m) for _m in ({compiled_args[1]})]", needs_scanl
    if op == "filter_fn":
        return f"[_m for _m in ({compiled_args[1]}) if ({compiled_args[0]}(_m))]", needs_scanl
    if op == "scanl_fn":
        return f"_scanl({compiled_args[0]}, {compiled_args[1]})", True

    if op in concept_names:
        prefix = "concept_lib." if use_concept_lib_prefix else ""
        return f"{prefix}{op}({', '.join(compiled_args)})", needs_scanl

    raise ValueError(f"Unsupported expression operator for compilation: {op}")


def compile_concept_to_python(
    name: str,
    arity: int,
    body: ExprNode,
    *,
    existing_concept_names: frozenset[str] = frozenset(),
) -> tuple[str, int]:
    """Compile a Stitch abstraction body into a pure Python function definition + AST node count."""
    params = [f"_p{i}" for i in range(int(arity))]
    slot_names = {f"#{i}": f"_p{i}" for i in range(int(arity))}
    body_py, _needs_scanl = _compile_expr_inline(
        body,
        slot_names=slot_names,
        use_concept_lib_prefix=False,
        concept_names=existing_concept_names,
    )
    src = f"def {name}({', '.join(params)}):\n    return {body_py}\n"
    tree = ast.parse(src)
    # Enforce zero `ast.While` invariant
    for nd in ast.walk(tree):
        if isinstance(nd, ast.While):
            raise ValueError(f"Forbidden ast.While generated in concept `{name}`")
    ast_nodes = sum(1 for _ in ast.walk(tree))
    return src, ast_nodes


def compile_expr_to_python(
    expr: ExprNode,
    *,
    concepts: Sequence[EvolvedConcept] | Mapping[str, EvolvedConcept] | None = None,
) -> str:
    """Deterministically compile `ExprNode` into a complete `def solve(x):` Python module."""
    if isinstance(concepts, Mapping):
        c_names = frozenset(concepts.keys())
    elif concepts is not None:
        c_names = frozenset(c.name for c in concepts)
    else:
        c_names = frozenset()

    used = expr.used_concepts(c_names)
    body_py, needs_scanl = _compile_expr_inline(
        expr,
        use_concept_lib_prefix=True,
        concept_names=c_names,
    )
    parts: list[str] = []
    if used:
        parts.append("import concept_lib")
    if needs_scanl:
        parts.append(_SCANL_HELPER_PY)
    parts.append(f"def solve(x):\n    return {body_py}")
    code = "\n\n".join(parts) + "\n"
    tree = ast.parse(code)
    for nd in ast.walk(tree):
        if isinstance(nd, ast.While):
            raise ValueError("Forbidden ast.While generated in compiled candidate")
    return code


# ==============================================================================
# 5. Weighted Best-First Typed Observational-Equivalence Search
# ==============================================================================


@dataclass
class TypedSearchResult:
    """Structured output of weighted Best-First observational-equivalence search."""

    found: bool
    expr: ExprNode | None
    code: str
    expr_sexpr: str
    expr_size: int
    expr_cost: float
    nodes_explored: int
    unique_states: int
    pruned_obs_equiv: int
    elapsed_sec: float
    timed_out: bool
    used_concepts: list[str] = field(default_factory=list)
    used_ops: list[str] = field(default_factory=list)
    core_primitives_count: int = len(CORE_PRIMITIVES)


@dataclass
class _BankEntry:
    expr: ExprNode
    expr_size: int
    values: tuple[Any, ...]
    sig: Any
    cost: float
    type_tag: str
    fast_fns: tuple[Callable[..., Any], ...] | None = None


def _extract_io_lists(train_examples: Sequence[Any]) -> tuple[list[list[int]], list[list[int]], bool]:
    """Parse `(input, output)` examples and verify `list[int] -> list[int]` schema."""
    inputs: list[list[int]] = []
    outputs: list[list[int]] = []
    for ex in train_examples:
        if isinstance(ex, dict):
            inp, out = ex["input"], ex["output"]
        elif hasattr(ex, "inp") and hasattr(ex, "out"):
            inp, out = ex.inp, ex.out
        elif isinstance(ex, (tuple, list)) and len(ex) == 2:
            inp, out = ex[0], ex[1]
        else:
            return [], [], False
        ok_i, iv = _check_list(inp)
        ok_o, ov = _check_list(out)
        if not (ok_i and ok_o):
            return [], [], False
        inputs.append(iv)
        outputs.append(ov)
    return inputs, outputs, (len(inputs) > 0)


def compute_op_weights(
    available_ops: Sequence[str],
    op_probs: Mapping[str, float] | None = None,
    *,
    alpha_size: float = 0.35,
) -> dict[str, float]:
    """Compute RFC §2.2 operator cost `w_op = -log P_guide(op | x) + alpha_size`."""
    n = max(1, len(available_ops))
    unif = 1.0 / float(n)
    weights: dict[str, float] = {}
    if not op_probs:
        for op in available_ops:
            weights[op] = -math.log(unif) + float(alpha_size)
        return weights

    # Normalize probabilities over available_ops safely
    raw = {op: max(1e-6, float(op_probs.get(op, unif))) for op in available_ops}
    total = sum(raw.values())
    if total <= 0.0:
        for op in available_ops:
            weights[op] = -math.log(unif) + float(alpha_size)
        return weights
    for op, val in raw.items():
        p = max(1e-6, val / total)
        weights[op] = -math.log(p) + float(alpha_size)
    return weights


def _probe_elements_for_fn_equiv(inputs: Sequence[list[int]], max_elems: int = 16) -> tuple[int, ...]:
    """Collect a small deterministic sample of distinct integer elements across inputs for function OE pruning."""
    seen: list[int] = []
    seen_set: set[int] = set()
    for seq in inputs:
        for v in seq:
            if v not in seen_set:
                seen_set.add(v)
                seen.append(v)
                if len(seen) >= max_elems:
                    return tuple(seen)
    for fallback in (0, 1, 2, -1):
        if fallback not in seen_set and len(seen) < max_elems:
            seen_set.add(fallback)
            seen.append(fallback)
    return tuple(seen)


def search_typed_obs_equiv(
    train_examples: Sequence[Any],
    *,
    concepts: Sequence[EvolvedConcept] | None = None,
    op_probs: Mapping[str, float] | None = None,
    alpha_size: float = 0.35,
    max_nodes: int = 15000,
    timeout_sec: float = 3.0,
    max_expr_size: int = 14,
) -> TypedSearchResult:
    """Run Best-First weighted typed observational-equivalence synthesis (RFC §2.2).

    - Expands expressions strictly in ascending order of `cost(e) = sum_{op in e} (-log P(op|x) + alpha_size)`.
    - Prunes redundant expressions sharing `(type_tag, training_output_tuple)` keeping only minimal cost.
    - Supports `CORE_PRIMITIVES` (<= 20) + dynamically evolved `concept_lib` abstractions.
    - Returns a compiled pure-Python `def solve(x):` module when an exact match is found.
    """
    t0 = time.perf_counter()
    inputs, targets, valid_schema = _extract_io_lists(train_examples)
    if not valid_schema:
        return TypedSearchResult(
            found=False,
            expr=None,
            code="",
            expr_sexpr="",
            expr_size=0,
            expr_cost=0.0,
            nodes_explored=0,
            unique_states=0,
            pruned_obs_equiv=0,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            timed_out=False,
        )

    concept_list: list[EvolvedConcept] = list(concepts or ())
    concept_map: dict[str, EvolvedConcept] = {c.name: c for c in concept_list}
    concept_names = frozenset(concept_map.keys())
    compiled_concepts = compile_concepts_to_fast_callables(concept_list)
    all_ops: list[str] = list(CORE_PRIMITIVE_NAMES) + [c.name for c in concept_list]
    w_map = compute_op_weights(all_ops, op_probs, alpha_size=alpha_size)

    m_examples = len(inputs)
    inputs_t: tuple[tuple[int, ...], ...] = tuple(tuple(seq) for seq in inputs)
    target_sig = tuple(tuple(seq) for seq in targets)
    probe_elems = _probe_elements_for_fn_equiv(inputs)
    probe_elems_10 = probe_elems[:10]
    probe_pairs: tuple[tuple[int, int], ...] = tuple(
        (probe_elems[i], probe_elems[(i + 1) % len(probe_elems)]) for i in range(min(8, len(probe_elems)))
    )
    check_examples = (0, m_examples - 1) if m_examples > 1 else (0,)

    # Priority queue entries: (cost, size, tie_id, ExprNode, values_tuple, obs_sig, fast_fns)
    heap: list[tuple[float, int, int, ExprNode, tuple[Any, ...], Any, tuple[Callable[..., Any], ...] | None]] = []
    best_cost_by_sig: dict[tuple[str, Any], float] = {}
    bank: dict[str, list[_BankEntry]] = {t: [] for t in ALL_TYPES}

    tie_counter = 0
    nodes_explored = 0
    pruned_obs_equiv = 0
    timed_out = False
    max_heap_size = max(int(max_nodes) * 4, 24000)

    # Bank storage caps vs partner prefix widths (NO early closure; fast bounded partner prefixes)
    bank_caps: dict[str, int] = {
        T_INT: 240,
        T_BOOL: 64,
        T_LIST: 3000,
        T_FN_I2I: 120,
        T_FN_I2B: 180,
        T_FN_II2I: 16,
    }
    pair_caps: dict[str, int] = {
        T_INT: 16,
        T_BOOL: 10,
        T_LIST: 14,
        T_FN_I2I: 12,
        T_FN_I2B: 16,
        T_FN_II2I: 4,
    }

    def _push(
        expr: ExprNode,
        expr_size: int,
        values: tuple[Any, ...],
        cost: float,
        sig: Any,
        fast_fns: tuple[Callable[..., Any], ...] | None = None,
    ) -> bool:
        nonlocal tie_counter, pruned_obs_equiv
        key = (expr.type_tag, sig)
        prev = best_cost_by_sig.get(key)
        if prev is not None and cost >= prev - 1e-12:
            pruned_obs_equiv += 1
            return False
        best_cost_by_sig[key] = cost
        if len(heap) >= max_heap_size:
            return False
        tie_counter += 1
        heapq.heappush(heap, (cost, expr_size, tie_counter, expr, values, sig, fast_fns))
        return True

    def _eval_and_push_fn1(
        expr: ExprNode,
        expr_size: int,
        cost: float,
        fast_fns: tuple[Callable[[int], Any], ...],
    ) -> None:
        """Probe a pre-compiled unary closure (`FN_I2I` or `FN_I2B`) for OE signature (ZERO interpreter recursion)."""
        probe_out: list[Any] = []
        is_bool = expr.type_tag == T_FN_I2B
        try:
            for ex_idx in check_examples:
                fn_e = fast_fns[ex_idx]
                for pe in probe_elems_10:
                    rv = fn_e(pe)
                    if is_bool:
                        if not isinstance(rv, bool):
                            return
                    else:
                        if isinstance(rv, bool) or not isinstance(rv, int) or abs(rv) > _MAX_INT_ABS:
                            return
                    probe_out.append(rv)
        except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
            return
        if is_bool and not any(probe_out):
            return
        sig = tuple(probe_out)
        _push(expr, expr_size, sig, cost, sig, fast_fns=fast_fns)

    def _eval_and_push_fn2(
        expr: ExprNode,
        expr_size: int,
        cost: float,
        fast_fns: tuple[Callable[[int, int], int], ...],
    ) -> None:
        probe_out: list[int] = []
        fn2 = fast_fns[0]
        try:
            for a, b in probe_pairs:
                rv = fn2(a, b)
                if isinstance(rv, bool) or not isinstance(rv, int) or abs(rv) > _MAX_INT_ABS:
                    return
                probe_out.append(rv)
        except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
            return
        sig = tuple(probe_out)
        _push(expr, expr_size, sig, cost, sig, fast_fns=fast_fns)

    # Seed nullary primitives (`x`, `c0`, `c1`)
    _push(ExprNode("x", (), T_LIST), 1, inputs_t, w_map["x"], inputs_t)
    _c0_vals = tuple(0 for _ in range(m_examples))
    _c1_vals = tuple(1 for _ in range(m_examples))
    _push(ExprNode("c0", (), T_INT), 1, _c0_vals, w_map["c0"], _c0_vals)
    _push(ExprNode("c1", (), T_INT), 1, _c1_vals, w_map["c1"], _c1_vals)

    # Seed elementary self-contained compiled lambdas (`FN_I2I` and `FN_II2I`)
    v0 = ExprNode("$0", (), T_INT)
    v1 = ExprNode("$1", (), T_INT)
    _fn_double = lambda z: z + z
    _eval_and_push_fn1(
        ExprNode("lam1", (ExprNode("add", (v0, v0), T_INT),), T_FN_I2I),
        4,
        w_map["add"] + 0.1,
        tuple(_fn_double for _ in range(m_examples)),
    )

    def _safe_mod2(a: int, b: int) -> int:
        if b == 0:
            raise _FastEvalError()
        return a % b

    _bin_fn2_map: dict[str, Callable[[int, int], int]] = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mod": _safe_mod2,
    }
    for bin_op in ("add", "sub", "mod"):
        bf = _bin_fn2_map[bin_op]
        _eval_and_push_fn2(
            ExprNode("lam2", (ExprNode(bin_op, (v0, v1), T_INT),), T_FN_II2I),
            4,
            w_map[bin_op] + 0.1,
            tuple(bf for _ in range(m_examples)),
        )

    # Group unary & binary value operators (CORE + evolved concepts)
    unary_ops: list[tuple[str, str, str]] = [
        ("not_b", T_BOOL, T_BOOL),
        ("head", T_LIST, T_INT),
        ("tail", T_LIST, T_LIST),
        ("init", T_LIST, T_LIST),
        ("rev", T_LIST, T_LIST),
        ("sort", T_LIST, T_LIST),
        ("length", T_LIST, T_INT),
        ("singleton", T_INT, T_LIST),
    ]
    binary_ops: list[tuple[str, str, str, str, bool]] = [
        # (op_name, arg0_type, arg1_type, ret_type, commutative)
        ("add", T_INT, T_INT, T_INT, True),
        ("sub", T_INT, T_INT, T_INT, False),
        ("mod", T_INT, T_INT, T_INT, False),
        ("eq", T_INT, T_INT, T_BOOL, True),
        ("lt", T_INT, T_INT, T_BOOL, False),
        ("concat", T_LIST, T_LIST, T_LIST, False),
        ("map_fn", T_FN_I2I, T_LIST, T_LIST, False),
        ("filter_fn", T_FN_I2B, T_LIST, T_LIST, False),
        ("scanl_fn", T_FN_II2I, T_LIST, T_LIST, False),
    ]

    for c in concept_list:
        if c.arity == 0 and c.ret_type in VALUE_TYPES:
            cfn = compiled_concepts[c.name]
            try:
                cvals = tuple(cfn(inputs_t[i], ()) for i in range(m_examples))
            except (_FastEvalError, IndexError, ZeroDivisionError, ValueError, TypeError):
                continue
            _push(ExprNode(c.name, (), c.ret_type), 1, cvals, w_map[c.name], cvals)
        elif c.arity == 1:
            unary_ops.append((c.name, c.arg_types[0], c.ret_type))
        elif c.arity == 2:
            binary_ops.append((c.name, c.arg_types[0], c.arg_types[1], c.ret_type, False))

    def _eval_op_on_entries(op_name: str, ret_type: str, entries: tuple[_BankEntry, ...]) -> tuple[bool, tuple[Any, ...]]:
        """Zero-copy tuple-backed evaluation of core primitives, higher-order combinators & concepts."""
        if op_name == "not_b":
            return True, tuple(not v for v in entries[0].values)
        if op_name == "head":
            out_h: list[int] = []
            for seq in entries[0].values:
                if not seq:
                    return False, ()
                out_h.append(seq[0])
            return True, tuple(out_h)
        if op_name == "tail":
            return True, tuple(seq[1:] for seq in entries[0].values)
        if op_name == "init":
            return True, tuple(seq[:-1] for seq in entries[0].values)
        if op_name == "rev":
            return True, tuple(seq[::-1] for seq in entries[0].values)
        if op_name == "sort":
            return True, tuple(tuple(sorted(seq)) for seq in entries[0].values)
        if op_name == "length":
            return True, tuple(len(seq) for seq in entries[0].values)
        if op_name == "singleton":
            return True, tuple((v,) for v in entries[0].values)
        if op_name == "add":
            out_a: list[int] = []
            for a, b in zip(entries[0].values, entries[1].values):
                s = a + b
                if abs(s) > _MAX_INT_ABS:
                    return False, ()
                out_a.append(s)
            return True, tuple(out_a)
        if op_name == "sub":
            out_s: list[int] = []
            for a, b in zip(entries[0].values, entries[1].values):
                s = a - b
                if abs(s) > _MAX_INT_ABS:
                    return False, ()
                out_s.append(s)
            return True, tuple(out_s)
        if op_name == "mod":
            out_m: list[int] = []
            for a, b in zip(entries[0].values, entries[1].values):
                if b == 0:
                    return False, ()
                out_m.append(a % b)
            return True, tuple(out_m)
        if op_name == "eq":
            return True, tuple(a == b for a, b in zip(entries[0].values, entries[1].values))
        if op_name == "lt":
            return True, tuple(a < b for a, b in zip(entries[0].values, entries[1].values))
        if op_name == "concat":
            out_c: list[tuple[int, ...]] = []
            for a, b in zip(entries[0].values, entries[1].values):
                if len(a) + len(b) > _MAX_SEQ_LEN:
                    return False, ()
                out_c.append(a + b)
            return True, tuple(out_c)

        # Higher-order combinators evaluated strictly via pre-compiled native closures
        if op_name == "map_fn":
            fns = entries[0].fast_fns
            if fns is None:
                return False, ()
            seqs = entries[1].values
            outs_m: list[tuple[int, ...]] = []
            try:
                for idx in range(m_examples):
                    fn_i = fns[idx]
                    mapped = [fn_i(el) for el in seqs[idx]]
                    if any(abs(rv) > _MAX_INT_ABS for rv in mapped):
                        return False, ()
                    outs_m.append(tuple(mapped))
            except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
                return False, ()
            return True, tuple(outs_m)

        if op_name == "filter_fn":
            fns = entries[0].fast_fns
            if fns is None:
                return False, ()
            seqs = entries[1].values
            outs_f: list[tuple[int, ...]] = []
            try:
                for idx in range(m_examples):
                    pred_i = fns[idx]
                    outs_f.append(tuple(el for el in seqs[idx] if pred_i(el)))
            except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
                return False, ()
            return True, tuple(outs_f)

        if op_name == "scanl_fn":
            fns = entries[0].fast_fns
            if fns is None:
                return False, ()
            seqs = entries[1].values
            outs_s: list[tuple[int, ...]] = []
            try:
                for idx in range(m_examples):
                    seq = seqs[idx]
                    if not seq:
                        outs_s.append(())
                        continue
                    fn2 = fns[idx]
                    acc = seq[0]
                    sc: list[int] = [acc]
                    for el in seq[1:]:
                        nv = fn2(acc, el)
                        if abs(nv) > _MAX_INT_ABS:
                            return False, ()
                        acc = nv
                        sc.append(acc)
                    outs_s.append(tuple(sc))
            except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
                return False, ()
            return True, tuple(outs_s)

        # Evolved concepts evaluated strictly via pre-compiled native closures
        cfn = compiled_concepts.get(op_name)
        if cfn is not None:
            arity = len(entries)
            outs_co: list[Any] = []
            try:
                if arity == 1:
                    v0s = entries[0].values
                    for idx in range(m_examples):
                        outs_co.append(cfn(inputs_t[idx], (v0s[idx],)))
                elif arity == 2:
                    v0s = entries[0].values
                    v1s = entries[1].values
                    for idx in range(m_examples):
                        outs_co.append(cfn(inputs_t[idx], (v0s[idx], v1s[idx])))
                else:
                    for idx in range(m_examples):
                        outs_co.append(cfn(inputs_t[idx], tuple(e.values[idx] for e in entries)))
            except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
                return False, ()
            return True, tuple(outs_co)

        return False, ()

    def _try_emit(op_name: str, ret_type: str, entries: tuple[_BankEntry, ...]) -> None:
        nonlocal tie_counter, pruned_obs_equiv
        new_size = 1 + sum(e.expr_size for e in entries)
        if new_size > max_expr_size:
            return
        new_cost = w_map[op_name] + sum(e.cost for e in entries)
        ok, vals = _eval_op_on_entries(op_name, ret_type, entries)
        if not ok:
            return
        # Zero-cost OE pruning BEFORE allocating ExprNode!
        key = (ret_type, vals)
        prev = best_cost_by_sig.get(key)
        if prev is not None and new_cost >= prev - 1e-12:
            pruned_obs_equiv += 1
            return
        best_cost_by_sig[key] = new_cost
        if len(heap) >= max_heap_size:
            return
        cand = ExprNode(op_name, tuple(e.expr for e in entries), ret_type)
        tie_counter += 1
        heapq.heappush(heap, (new_cost, new_size, tie_counter, cand, vals, vals, None))

    def _mk_partial_fn1(op_name: str, k_vals: tuple[int, ...], *, swap: bool = False) -> tuple[Callable[[int], Any], ...] | None:
        if op_name == "add":
            return tuple((lambda z, k=k: z + k) for k in k_vals)
        if op_name == "sub":
            if swap:
                return tuple((lambda z, k=k: k - z) for k in k_vals)
            return tuple((lambda z, k=k: z - k) for k in k_vals)
        if op_name == "mod":
            if swap:
                def _mod_l(z: int, k: int) -> int:
                    if z == 0:
                        raise _FastEvalError()
                    return k % z
                return tuple((lambda z, k=k: _mod_l(z, k)) for k in k_vals)
            if any(k == 0 for k in k_vals):
                return None
            return tuple((lambda z, k=k: z % k) for k in k_vals)
        if op_name == "eq":
            return tuple((lambda z, k=k: z == k) for k in k_vals)
        if op_name == "lt":
            if swap:
                return tuple((lambda z, k=k: k < z) for k in k_vals)
            return tuple((lambda z, k=k: z < k) for k in k_vals)
        return None

    # Best-First Main Loop (timeout checked every 16 nodes per RFC §7.1)
    while heap:
        if nodes_explored >= int(max_nodes):
            break
        if (nodes_explored & 15) == 0 and (time.perf_counter() - t0) >= float(timeout_sec):
            timed_out = True
            break

        cost, sz, _tid, expr, vals, sig, fast_fns = heapq.heappop(heap)
        if cost > best_cost_by_sig.get((expr.type_tag, sig), float("inf")) + 1e-12:
            continue

        nodes_explored += 1

        # Exact match check against all training examples
        if expr.type_tag == T_LIST and sig == target_sig:
            code = compile_expr_to_python(expr, concepts=concept_list)
            return TypedSearchResult(
                found=True,
                expr=expr,
                code=code,
                expr_sexpr=expr.to_sexpr(),
                expr_size=sz,
                expr_cost=round(cost, 4),
                nodes_explored=nodes_explored,
                unique_states=len(best_cost_by_sig),
                pruned_obs_equiv=pruned_obs_equiv,
                elapsed_sec=round(time.perf_counter() - t0, 4),
                timed_out=False,
                used_concepts=expr.used_concepts(concept_names),
                used_ops=expr.collect_ops(include_structural=False),
            )

        entry = _BankEntry(
            expr=expr,
            expr_size=sz,
            values=vals,
            sig=sig,
            cost=cost,
            type_tag=expr.type_tag,
            fast_fns=fast_fns,
        )
        t_bank = bank[expr.type_tag]
        if len(t_bank) >= bank_caps[expr.type_tag]:
            continue
        t_bank.append(entry)

        # 1. Expand unary operators taking `expr.type_tag`
        for op_name, a0_t, ret_t in unary_ops:
            if a0_t == expr.type_tag:
                _try_emit(op_name, ret_t, (entry,))

        # 2. Expand binary & higher-order operators WITHOUT early closure (bounded partner prefixes only)
        for op_name, a0_t, a1_t, ret_t, comm in binary_ops:
            if a0_t == expr.type_tag:
                for other in bank[a1_t][: pair_caps[a1_t]]:
                    if comm and a0_t == a1_t and other is not entry and other.cost < entry.cost - 1e-12:
                        continue
                    _try_emit(op_name, ret_t, (entry, other))
            if a1_t == expr.type_tag:
                for other in bank[a0_t][: pair_caps[a0_t]]:
                    if other is entry and a0_t == a1_t:
                        continue
                    if comm and a0_t == a1_t:
                        continue
                    _try_emit(op_name, ret_t, (other, entry))

        # 3. Synthesize pre-compiled partial-application lambdas for discovered `INT` values (widened cap 28)
        if expr.type_tag == T_INT and len(bank[T_INT]) <= 28 and sz <= 5:
            k_vals = vals
            for bin_op in ("add", "sub", "mod"):
                if sz + 3 <= max_expr_size:
                    ff = _mk_partial_fn1(bin_op, k_vals, swap=False)
                    if ff is not None:
                        _eval_and_push_fn1(
                            ExprNode("lam1", (ExprNode(bin_op, (v0, expr), T_INT),), T_FN_I2I),
                            sz + 3,
                            cost + w_map[bin_op] + 0.1,
                            ff,
                        )
                    if bin_op != "add":
                        ff_sw = _mk_partial_fn1(bin_op, k_vals, swap=True)
                        if ff_sw is not None:
                            _eval_and_push_fn1(
                                ExprNode("lam1", (ExprNode(bin_op, (expr, v0), T_INT),), T_FN_I2I),
                                sz + 3,
                                cost + w_map[bin_op] + 0.1,
                                ff_sw,
                            )
            for pred_op in ("eq", "lt"):
                if sz + 3 <= max_expr_size:
                    p_body = ExprNode(pred_op, (v0, expr), T_BOOL)
                    ff_p = _mk_partial_fn1(pred_op, k_vals, swap=False)
                    if ff_p is not None:
                        _eval_and_push_fn1(
                            ExprNode("lam1", (p_body,), T_FN_I2B),
                            sz + 3,
                            cost + w_map[pred_op] + 0.1,
                            ff_p,
                        )
                        if sz + 4 <= max_expr_size:
                            ff_np = tuple((lambda z, f=f: not f(z)) for f in ff_p)
                            _eval_and_push_fn1(
                                ExprNode("lam1", (ExprNode("not_b", (p_body,), T_BOOL),), T_FN_I2B),
                                sz + 4,
                                cost + w_map[pred_op] + w_map["not_b"] + 0.1,
                                ff_np,
                            )
                    if pred_op == "lt":
                        p_rev = ExprNode(pred_op, (expr, v0), T_BOOL)
                        ff_r = _mk_partial_fn1(pred_op, k_vals, swap=True)
                        if ff_r is not None:
                            _eval_and_push_fn1(
                                ExprNode("lam1", (p_rev,), T_FN_I2B),
                                sz + 3,
                                cost + w_map[pred_op] + 0.1,
                                ff_r,
                            )
                            if sz + 4 <= max_expr_size:
                                ff_nr = tuple((lambda z, f=f: not f(z)) for f in ff_r)
                                _eval_and_push_fn1(
                                    ExprNode("lam1", (ExprNode("not_b", (p_rev,), T_BOOL),), T_FN_I2B),
                                    sz + 4,
                                    cost + w_map[pred_op] + w_map["not_b"] + 0.1,
                                    ff_nr,
                                )

            # Compose existing `FN_I2I` with `eq(..., expr)` (e.g. `eq(mod($0, 2), 0)`)
            for f_ent in bank[T_FN_I2I][:16]:
                if f_ent.fast_fns is not None and f_ent.expr.op == "lam1" and f_ent.expr_size + sz + 3 <= max_expr_size:
                    comp_eq = ExprNode("eq", (f_ent.expr.args[0], expr), T_BOOL)
                    ff_ceq = tuple((lambda z, f=f, k=k: f(z) == k) for f, k in zip(f_ent.fast_fns, k_vals))
                    _eval_and_push_fn1(
                        ExprNode("lam1", (comp_eq,), T_FN_I2B),
                        f_ent.expr_size + sz + 2,
                        f_ent.cost + cost + w_map["eq"] + 0.1,
                        ff_ceq,
                    )
                    if f_ent.expr_size + sz + 4 <= max_expr_size:
                        ff_nceq = tuple((lambda z, f=f, k=k: f(z) != k) for f, k in zip(f_ent.fast_fns, k_vals))
                        _eval_and_push_fn1(
                            ExprNode("lam1", (ExprNode("not_b", (comp_eq,), T_BOOL),), T_FN_I2B),
                            f_ent.expr_size + sz + 3,
                            f_ent.cost + cost + w_map["eq"] + w_map["not_b"] + 0.1,
                            ff_nceq,
                        )

        # 4. Pair new `FN_I2I` with lowest-cost `INT` values for `eq(f($0), c)` (widened cap 20)
        if expr.type_tag == T_FN_I2I and fast_fns is not None and expr.op == "lam1" and len(bank[T_FN_I2I]) <= 20:
            for c_ent in bank[T_INT][:8]:
                if sz + c_ent.expr_size + 3 <= max_expr_size:
                    comp_eq = ExprNode("eq", (expr.args[0], c_ent.expr), T_BOOL)
                    ff_ceq = tuple((lambda z, f=f, k=k: f(z) == k) for f, k in zip(fast_fns, c_ent.values))
                    _eval_and_push_fn1(
                        ExprNode("lam1", (comp_eq,), T_FN_I2B),
                        sz + c_ent.expr_size + 2,
                        cost + c_ent.cost + w_map["eq"] + 0.1,
                        ff_ceq,
                    )
                    if sz + c_ent.expr_size + 4 <= max_expr_size:
                        ff_nceq = tuple((lambda z, f=f, k=k: f(z) != k) for f, k in zip(fast_fns, c_ent.values))
                        _eval_and_push_fn1(
                            ExprNode("lam1", (ExprNode("not_b", (comp_eq,), T_BOOL),), T_FN_I2B),
                            sz + c_ent.expr_size + 3,
                            cost + c_ent.cost + w_map["eq"] + w_map["not_b"] + 0.1,
                            ff_nceq,
                        )

    return TypedSearchResult(
        found=False,
        expr=None,
        code="",
        expr_sexpr="",
        expr_size=0,
        expr_cost=0.0,
        nodes_explored=nodes_explored,
        unique_states=len(best_cost_by_sig),
        pruned_obs_equiv=pruned_obs_equiv,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        timed_out=timed_out,
    )
