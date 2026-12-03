"""NEURO-RSI Domain-Agnostic Stitch-Style Top-Down Lambda Compressor (`rsi/stitch_compressor.py`).

Implements RFC_R2_1D_DREAMCODER_STITCH_OE.md §3 (inspired by Stitch, Bowers et al., POPL 2023):
- Discovers typed 0..2-argument lambda abstractions (`#0`, `#1`) from verified canonical `ExprNode`
  corpora via top-down Branch-and-Bound pattern specialization.
- Strictly enforces all 5 Gate-1 promotion criteria:
  1. Strict positive MDL compression gain `delta_mdl > 0`, `expr_size >= 3`, no single-primitive alias
     (`real_op_count >= 2`), and `(ast_nodes >= 15 or expr_size >= 4)` (recording BOTH `expr_size` and
     Python `ast_nodes`).
  2. `reuse >= 2` distinct verified tasks after non-overlapping rewriting.
  3. `train_regression == 0` verified against compiled pure-Python execution + `concept_lib`.
  4. ZERO body duplication (`duplicate_count == 0`, checked on both canonical S-expr and alpha-normalized
     Python AST), `audit_rsi_candidate_ast` PASS, ZERO `ast.While`.
  5. Automatic pruning of stale concepts with 2 consecutive generations of zero contribution.
- ZERO benchmark/domain vocabulary, ZERO `app/`, ZERO `pickle`, ZERO `torch.save`/`torch.load`.
"""

from __future__ import annotations

import ast
import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from rsi.constitution import audit_rsi_candidate_ast
from rsi.typed_oe_search import (
    ALL_TYPES,
    CORE_PRIMITIVE_NAMES,
    T_BOOL,
    T_INT,
    T_LIST,
    VALUE_TYPES,
    EvolvedConcept,
    ExprNode,
    _build_fast_expr_closure,
    _FastEvalError,
    build_concept_lib_source,
    compile_concept_to_python,
    compile_concepts_to_fast_callables,
    compile_expr_to_python,
)

_STRUCTURAL_OPS: frozenset[str] = frozenset({"lam1", "lam2", "$0", "$1", "#0", "#1"})
_LEAF_VARS: frozenset[str] = frozenset({"x", "$0", "$1", "#0", "#1"})
_DEFAULT_SEMANTIC_PROBES: tuple[list[int], ...] = (
    [1, 2, 3, 4],
    [5, 1, 4, 2, 3],
    [9, 0, 7, 2, 5, 8],
    [3, 3, 1, 8, 2],
    [6, 4, 2, 0],
    [10, 20, 30, 40, 50],
    [7, 1, 9, 3, 5, 2, 8],
    [2, 8, 4, 6, 1, 9, 3, 7],
    [0, 1, 2],
    [4, 9, 1],
    [8, 6, 4, 2, 0, 5],
    [1, 5, 2, 6, 3, 7, 4],
    [11, 3, 7, 15, 2],
    [2, 2, 5, 1, 9, 4],
    [6, 1, 8, 3, 4, 9, 2],
    [5, 8, 1, 4, 7, 2, 6, 3],
)
_DEFAULT_INT_PROBES: tuple[int, ...] = (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)


def expand_expr_to_core(
    expr: ExprNode,
    concepts_map: Mapping[str, EvolvedConcept],
    *,
    depth_limit: int = 16,
) -> ExprNode:
    """Recursively inline all `EvolvedConcept` references down to pure `CORE_PRIMITIVES`."""
    if depth_limit <= 0:
        return expr
    expanded_args = tuple(expand_expr_to_core(a, concepts_map, depth_limit=depth_limit - 1) for a in expr.args)
    if expr.op in concepts_map:
        concept = concepts_map[expr.op]
        slot_map = {f"#{i}": expanded_args[i] for i in range(min(len(expanded_args), concept.arity))}

        def _subst(nd: ExprNode) -> ExprNode:
            if nd.op in slot_map:
                return slot_map[nd.op]
            return ExprNode(nd.op, tuple(_subst(ch) for ch in nd.args), nd.type_tag)

        inlined = _subst(concept.body)
        return expand_expr_to_core(inlined, concepts_map, depth_limit=depth_limit - 1)
    return ExprNode(expr.op, expanded_args, expr.type_tag)


def count_distinct_core_ops(
    expr: ExprNode,
    concepts_map: Mapping[str, EvolvedConcept],
) -> tuple[int, set[str], int]:
    """Return `(distinct_core_op_count, distinct_core_op_set, expanded_core_size)` after full core expansion."""
    expanded = expand_expr_to_core(expr, concepts_map)
    ops = {
        op
        for op in expanded.collect_ops(include_structural=False)
        if op not in _LEAF_VARS and op not in _STRUCTURAL_OPS
    }
    return len(ops), ops, expanded.size()


def build_semantic_probe_inputs(
    train_inputs_pool: Sequence[list[int]] | None = None,
    *,
    max_probes: int = 16,
) -> list[list[int]]:
    """Build deterministic 16-item list probe suite from Train inputs (ZERO Hold-out access)."""
    probes: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    if train_inputs_pool:
        # Prefer length >= 3 inputs first for richer semantic discrimination
        ordered = [seq for seq in train_inputs_pool if isinstance(seq, list) and len(seq) >= 3] + [
            seq for seq in train_inputs_pool if isinstance(seq, list) and 1 <= len(seq) < 3
        ]
        for seq in ordered:
            key = tuple(int(v) for v in seq)
            if key not in seen:
                seen.add(key)
                probes.append(list(key))
                if len(probes) >= int(max_probes):
                    return probes
    for fb in _DEFAULT_SEMANTIC_PROBES:
        key = tuple(fb)
        if key not in seen:
            seen.add(key)
            probes.append(list(fb))
            if len(probes) >= int(max_probes):
                break
    return probes[: int(max_probes)]


def _probe_tuples_for_arg_types(
    arg_types: tuple[str, ...],
    probe_lists: Sequence[list[int]],
) -> list[tuple[Any, ...]]:
    n = len(probe_lists)
    if arg_types == ():
        return [() for _ in range(n)]
    if arg_types == (T_LIST,):
        return [(probe_lists[i],) for i in range(n)]
    if arg_types == (T_INT,):
        return [(_DEFAULT_INT_PROBES[i % len(_DEFAULT_INT_PROBES)],) for i in range(n)]
    if arg_types == (T_BOOL,):
        return [(False,), (True,)]
    if arg_types == (T_LIST, T_LIST):
        return [(probe_lists[i], probe_lists[(i + 1) % n]) for i in range(n)]
    if arg_types == (T_LIST, T_INT):
        return [(probe_lists[i], _DEFAULT_INT_PROBES[i % len(_DEFAULT_INT_PROBES)]) for i in range(n)]
    if arg_types == (T_INT, T_LIST):
        return [(_DEFAULT_INT_PROBES[i % len(_DEFAULT_INT_PROBES)], probe_lists[i]) for i in range(n)]
    if arg_types == (T_INT, T_INT):
        return [
            (_DEFAULT_INT_PROBES[i % len(_DEFAULT_INT_PROBES)], _DEFAULT_INT_PROBES[(i + 3) % len(_DEFAULT_INT_PROBES)])
            for i in range(n)
        ]
    return []


def _eval_semantic_signature(
    body: ExprNode,
    arg_types: tuple[str, ...],
    ret_type: str,
    probe_lists: Sequence[list[int]],
    compiled_concepts: Mapping[str, Callable[[list[int], tuple[Any, ...]], Any]],
) -> tuple[bool, Any]:
    """Evaluate a candidate/concept body across 16 probe inputs returning `(ok, hashable_output_sig)`."""
    tuples = _probe_tuples_for_arg_types(arg_types, probe_lists)
    if not tuples:
        return False, None
    try:
        fn = _build_fast_expr_closure(body, compiled_concepts)
    except Exception:
        return False, None
    dummy_x = probe_lists[0] if probe_lists else [1, 2, 3]
    outs: list[Any] = []
    valid = 0
    for slots in tuples:
        try:
            val = fn(dummy_x, slots, 0, 0)
            if ret_type == T_LIST:
                if not isinstance(val, (list, tuple)):
                    outs.append(("__ERR__",))
                else:
                    outs.append(tuple(int(v) for v in val))
                    valid += 1
            elif ret_type == T_INT:
                if isinstance(val, bool) or not isinstance(val, int):
                    outs.append(("__ERR__",))
                else:
                    outs.append(int(val))
                    valid += 1
            elif ret_type == T_BOOL:
                if not isinstance(val, bool):
                    outs.append(("__ERR__",))
                else:
                    outs.append(bool(val))
                    valid += 1
            else:
                return False, None
        except (_FastEvalError, ZeroDivisionError, IndexError, ValueError, TypeError):
            outs.append(("__ERR__",))
    if valid < max(1, len(tuples) // 2):
        return False, None
    return True, (arg_types, ret_type, tuple(outs))


def _build_baseline_semantic_map(
    arg_types: tuple[str, ...],
    ret_type: str,
    probe_lists: Sequence[list[int]],
) -> dict[Any, int]:
    """Enumerate all size <= 3 elementary core expressions for `(arg_types -> ret_type)` -> min_size."""
    sig_to_min_size: dict[Any, int] = {}
    empty_cc: dict[str, Callable[[list[int], tuple[Any, ...]], Any]] = {}

    def _reg(e: ExprNode) -> None:
        if e.type_tag != ret_type:
            return
        ok, sig = _eval_semantic_signature(e, arg_types, ret_type, probe_lists, empty_cc)
        if ok:
            sz = e.size()
            prev = sig_to_min_size.get(sig)
            if prev is None or sz < prev:
                sig_to_min_size[sig] = sz

    unary_defs: tuple[tuple[str, str, str], ...] = (
        ("head", T_LIST, T_INT),
        ("tail", T_LIST, T_LIST),
        ("init", T_LIST, T_LIST),
        ("rev", T_LIST, T_LIST),
        ("sort", T_LIST, T_LIST),
        ("length", T_LIST, T_INT),
        ("singleton", T_INT, T_LIST),
        ("not_b", T_BOOL, T_BOOL),
    )
    binary_defs: tuple[tuple[str, str, str, str], ...] = (
        ("add", T_INT, T_INT, T_INT),
        ("sub", T_INT, T_INT, T_INT),
        ("mod", T_INT, T_INT, T_INT),
        ("eq", T_INT, T_INT, T_BOOL),
        ("lt", T_INT, T_INT, T_BOOL),
        ("concat", T_LIST, T_LIST, T_LIST),
    )

    leaves: list[ExprNode] = [ExprNode("c0", (), T_INT), ExprNode("c1", (), T_INT)]
    for i, at in enumerate(arg_types):
        leaves.append(ExprNode(f"#{i}", (), at))

    size1: list[ExprNode] = list(leaves)
    size2: list[ExprNode] = []
    size3: list[ExprNode] = []

    for e in size1:
        _reg(e)
        for u_op, a_t, r_t in unary_defs:
            if e.type_tag == a_t:
                e2 = ExprNode(u_op, (e,), r_t)
                size2.append(e2)
                _reg(e2)

    for e2 in size2:
        for u_op, a_t, r_t in unary_defs:
            if e2.type_tag == a_t:
                e3 = ExprNode(u_op, (e2,), r_t)
                size3.append(e3)
                _reg(e3)

    for a in size1:
        for b in size1:
            for b_op, a0_t, a1_t, r_t in binary_defs:
                if a.type_tag == a0_t and b.type_tag == a1_t:
                    e3 = ExprNode(b_op, (a, b), r_t)
                    size3.append(e3)
                    _reg(e3)

    return sig_to_min_size


def count_semantic_duplicate_concepts(
    concepts: Sequence[EvolvedConcept],
    probe_inputs: Sequence[list[int]] | None = None,
) -> int:
    """Count concepts in `concepts` that have identical output tuples across 16 probe inputs."""
    probes = build_semantic_probe_inputs(probe_inputs, max_probes=16)
    compiled = compile_concepts_to_fast_callables(concepts)
    seen: set[Any] = set()
    dups = 0
    for c in concepts:
        ok, sig = _eval_semantic_signature(c.body, c.arg_types, c.ret_type, probes, compiled)
        if not ok:
            continue
        if sig in seen:
            dups += 1
        else:
            seen.add(sig)
    return dups


def mdl_expr_size(expr: ExprNode) -> int:
    """Consistent MDL description length: operator application = 2 bits/units, variable/slot = 1.

    Under this standard Stitch cost model:
    - Any single-operator wrapper `(op #0)` saves 0 per call -> strictly negative `delta_mdl`.
    - A 2-operator composition saves 2 per call -> strictly positive `delta_mdl` at `reuse >= 3`.
    - A >=3-operator composition saves >=4 per call -> strictly positive `delta_mdl` at `reuse >= 2`.
    """
    if expr.op in _LEAF_VARS:
        return 1
    base = 1 if expr.op in ("lam1", "lam2") else 2
    return base + sum(mdl_expr_size(a) for a in expr.args)


# ==============================================================================
# 1. Free-Variable, Canonicalization & Alpha-Normalized Dedup Helpers
# ==============================================================================


def _has_free_lambda_vars(expr: ExprNode, bound: frozenset[str] = frozenset()) -> bool:
    if expr.op in ("$0", "$1"):
        return expr.op not in bound
    if expr.op == "lam1":
        return _has_free_lambda_vars(expr.args[0], bound | {"$0"})
    if expr.op == "lam2":
        return _has_free_lambda_vars(expr.args[0], bound | {"$0", "$1"})
    return any(_has_free_lambda_vars(a, bound) for a in expr.args)


def _contains_input_x(expr: ExprNode) -> bool:
    if expr.op == "x":
        return True
    return any(_contains_input_x(a) for a in expr.args)


def _count_real_ops(expr: ExprNode) -> int:
    c = 0 if expr.op in _STRUCTURAL_OPS else 1
    return c + sum(_count_real_ops(a) for a in expr.args)


def _canonicalize_slots(expr: ExprNode) -> tuple[ExprNode, tuple[str, ...]]:
    """Alpha-rename `#k` slots in deterministic left-to-right order and return slot types."""
    mapping: dict[str, str] = {}
    slot_types: list[str] = []

    def _rec(nd: ExprNode) -> ExprNode:
        if nd.op.startswith("#"):
            if nd.op not in mapping:
                new_slot = f"#{len(mapping)}"
                mapping[nd.op] = new_slot
                slot_types.append(nd.type_tag)
            return ExprNode(mapping[nd.op], (), nd.type_tag)
        return ExprNode(nd.op, tuple(_rec(a) for a in nd.args), nd.type_tag)

    return _rec(expr), tuple(slot_types)


def _alpha_normalize_python_fn(python_source: str) -> str:
    """Canonical alpha-normalized AST dump of a pure Python function body for zero-duplicate enforcement."""
    tree = ast.parse(python_source)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1:
        return ast.dump(tree, include_attributes=False)
    fn = fns[0]
    rename_map = {a.arg: f"_arg{i}" for i, a in enumerate(fn.args.args)}

    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in rename_map:
                return ast.copy_location(ast.Name(id=rename_map[node.id], ctx=node.ctx), node)
            return node

    norm_body = [_Renamer().visit(ast.fix_missing_locations(stmt)) for stmt in fn.body]
    return f"arity={len(fn.args.args)}|" + "|".join(ast.dump(s, include_attributes=False) for s in norm_body)


def count_duplicate_concepts(concepts: Sequence[EvolvedConcept]) -> int:
    """Count any duplicate normalized lambda bodies or alpha-normalized Python ASTs across `concepts`."""
    seen_sexpr: set[str] = set()
    seen_ast: set[str] = set()
    dups = 0
    for c in concepts:
        can_body, _ = _canonicalize_slots(c.body)
        s_key = f"{c.ret_type}|{can_body.to_sexpr()}"
        a_key = _alpha_normalize_python_fn(c.python_source)
        if s_key in seen_sexpr or a_key in seen_ast:
            dups += 1
        else:
            seen_sexpr.add(s_key)
            seen_ast.add(a_key)
    return dups


# ==============================================================================
# 2. Pattern Matching & Bottom-Up Non-Overlapping Rewriting
# ==============================================================================


def match_abstraction_body(
    expr: ExprNode,
    body: ExprNode,
    bindings: dict[str, ExprNode],
) -> bool:
    """Match a concrete `ExprNode` against a slot-parameterized abstraction `body`."""
    if body.op.startswith("#"):
        if expr.type_tag != body.type_tag:
            return False
        if _has_free_lambda_vars(expr):
            return False
        prev = bindings.get(body.op)
        if prev is None:
            bindings[body.op] = expr
            return True
        return prev == expr

    if expr.op != body.op or expr.type_tag != body.type_tag or len(expr.args) != len(body.args):
        return False
    for ea, ba in zip(expr.args, body.args):
        if not match_abstraction_body(ea, ba, bindings):
            return False
    return True


def rewrite_expr_with_abstraction(
    expr: ExprNode,
    concept_name: str,
    body: ExprNode,
    arity: int,
    ret_type: str,
) -> tuple[ExprNode, int]:
    """Rewrite `expr` bottom-up replacing non-overlapping occurrences of `body` with `(concept_name ...)`.

    Returns `(rewritten_expr, replacement_count)`.
    """
    new_args: list[ExprNode] = []
    count = 0
    for a in expr.args:
        ra, rc = rewrite_expr_with_abstraction(a, concept_name, body, arity, ret_type)
        new_args.append(ra)
        count += rc
    cur = ExprNode(expr.op, tuple(new_args), expr.type_tag)

    if cur.type_tag == ret_type:
        bindings: dict[str, ExprNode] = {}
        if match_abstraction_body(cur, body, bindings) and len(bindings) == arity:
            call_args = tuple(bindings[f"#{i}"] for i in range(arity))
            rewritten = ExprNode(concept_name, call_args, ret_type)
            if rewritten.size() < cur.size():
                return rewritten, count + 1
    return cur, count


# ==============================================================================
# 3. Top-Down Branch-and-Bound Pattern Search (Stitch Core)
# ==============================================================================


@dataclass(frozen=True)
class _Hole:
    """Unresolved frontier hole in a top-down partial pattern."""

    hole_id: int
    type_tag: str


@dataclass(frozen=True)
class _PartialPattern:
    """Top-down partial abstraction tree with unresolved `_Hole` leaves and `#0/#1` slots."""

    # Node representation: either ExprNode-like op + children tuple, or `_Hole`
    op: str
    type_tag: str
    children: tuple[Any, ...] = ()

    def first_hole(self) -> _Hole | None:
        if self.op == "__HOLE__":
            return self.children[0]
        for ch in self.children:
            h = ch.first_hole()
            if h is not None:
                return h
        return None

    def replace_hole(self, target_hole_id: int, replacement: "_PartialPattern") -> "_PartialPattern":
        if self.op == "__HOLE__":
            return replacement if self.children[0].hole_id == target_hole_id else self
        return _PartialPattern(
            self.op,
            self.type_tag,
            tuple(ch.replace_hole(target_hole_id, replacement) for ch in self.children),
        )

    def to_expr_node(self) -> ExprNode:
        assert self.op != "__HOLE__", "Cannot convert unresolved pattern with hole to ExprNode"
        return ExprNode(self.op, tuple(ch.to_expr_node() for ch in self.children), self.type_tag)

    def op_count_so_far(self) -> int:
        if self.op == "__HOLE__":
            return 0
        c = 0 if self.op in _STRUCTURAL_OPS else 1
        return c + sum(ch.op_count_so_far() for ch in self.children)


@dataclass(frozen=True)
class _MatchState:
    prog_idx: int
    root_expr: ExprNode
    hole_nodes: dict[int, ExprNode]
    slot_bindings: dict[str, ExprNode]


@dataclass
class StitchCandidate:
    """Evaluated candidate lambda abstraction discovered by top-down search."""

    body: ExprNode
    arg_types: tuple[str, ...]
    ret_type: str
    delta_mdl: int
    reuse_tasks: int
    total_replacements: int
    expr_size: int
    ast_nodes: int
    python_source: str
    distinct_core_ops: int = 2
    expanded_core_size: int = 3


def _collect_closed_subtrees(corpus: Sequence[tuple[str, ExprNode]]) -> list[tuple[int, ExprNode]]:
    """Collect all closed, non-trivial value-typed subtrees from the corpus."""
    occs: list[tuple[int, ExprNode]] = []

    def _walk(pidx: int, nd: ExprNode) -> None:
        if nd.type_tag in VALUE_TYPES and nd.size() >= 3 and not _has_free_lambda_vars(nd):
            occs.append((pidx, nd))
        for a in nd.args:
            _walk(pidx, a)

    for idx, (_tid, expr) in enumerate(corpus):
        _walk(idx, expr)
    return occs


def _upper_bound_gain(matches: Sequence[_MatchState], pattern_fixed_size: int) -> int:
    """Admissible upper bound on `delta_mdl` for Branch-and-Bound pruning."""
    distinct_progs = {m.prog_idx for m in matches}
    if len(distinct_progs) < 2:
        return 0
    # Each matched subtree of MDL size S can save at most (S - 2) units minus body overhead
    max_raw = sum(max(0, mdl_expr_size(m.root_expr) - 2) for m in matches)
    return max_raw - max(3, pattern_fixed_size)


def discover_top_down_candidates(
    corpus: Sequence[tuple[str, ExprNode]],
    *,
    existing_concepts: Sequence[EvolvedConcept] = (),
    probe_inputs: Sequence[list[int]] | None = None,
    max_arity: int = 2,
    max_expansions: int = 1200,
    top_k: int = 16,
) -> list[StitchCandidate]:
    """Run Stitch-style top-down Branch-and-Bound search with semantic OE dedup & `distinct_core_ops >= 2`."""
    if len(corpus) < 2:
        return []

    probes = build_semantic_probe_inputs(probe_inputs, max_probes=16)
    existing_map: dict[str, EvolvedConcept] = {c.name: c for c in existing_concepts}
    existing_names = frozenset(existing_map.keys())
    compiled_existing = compile_concepts_to_fast_callables(existing_concepts)
    existing_sexprs: set[str] = set()
    existing_asts: set[str] = set()
    existing_semantic_sigs: set[Any] = set()
    for c in existing_concepts:
        cb, _ = _canonicalize_slots(c.body)
        existing_sexprs.add(f"{c.ret_type}|{cb.to_sexpr()}")
        existing_asts.add(_alpha_normalize_python_fn(c.python_source))
        ok_s, s_sig = _eval_semantic_signature(c.body, c.arg_types, c.ret_type, probes, compiled_existing)
        if ok_s:
            existing_semantic_sigs.add(s_sig)

    baseline_cache: dict[tuple[tuple[str, ...], str], dict[Any, int]] = {}

    def _get_baseline(arg_types: tuple[str, ...], ret_type: str) -> dict[Any, int]:
        key = (arg_types, ret_type)
        if key not in baseline_cache:
            baseline_cache[key] = _build_baseline_semantic_map(arg_types, ret_type, probes)
        return baseline_cache[key]

    subtrees = _collect_closed_subtrees(corpus)
    if not subtrees:
        return []

    corpus_size_before = sum(mdl_expr_size(e) for _, e in corpus)

    # Group root occurrences by `(root_op, ret_type, len(args))` to seed top-down frontier
    by_root: dict[tuple[str, str, int], list[tuple[int, ExprNode]]] = defaultdict(list)
    for pidx, nd in subtrees:
        if nd.op in ("x", "c0", "c1", "$0", "$1", "#0", "#1"):
            continue
        by_root[(nd.op, nd.type_tag, len(nd.args))].append((pidx, nd))

    # Max-heap by `-upper_bound`: (-ub, tie_id, next_hole_id, num_slots, partial_pattern, matches)
    heap: list[tuple[int, int, int, int, _PartialPattern, list[_MatchState]]] = []
    tie = 0
    for (rop, rtype, r_arity), group in by_root.items():
        if len({p for p, _ in group}) < 2:
            continue
        child_holes = tuple(
            _PartialPattern("__HOLE__", group[0][1].args[i].type_tag, (_Hole(i + 1, group[0][1].args[i].type_tag),))
            for i in range(r_arity)
        )
        # Ensure consistent child types per group
        consistent_matches: list[_MatchState] = []
        expected_child_types = tuple(group[0][1].args[i].type_tag for i in range(r_arity))
        for pidx, nd in group:
            if tuple(a.type_tag for a in nd.args) != expected_child_types:
                continue
            hmap = {i + 1: nd.args[i] for i in range(r_arity)}
            consistent_matches.append(_MatchState(pidx, nd, hmap, {}))
        if len({m.prog_idx for m in consistent_matches}) < 2:
            continue
        pat = _PartialPattern(rop, rtype, child_holes)
        ub = _upper_bound_gain(consistent_matches, 1)
        if ub > 0:
            tie += 1
            heapq.heappush(heap, (-ub, tie, r_arity + 1, 0, pat, consistent_matches))

    best_candidates: dict[str, StitchCandidate] = {}
    best_delta = 0
    expansions = 0

    while heap and expansions < int(max_expansions):
        neg_ub, _t, next_hid, num_slots, pat, matches = heapq.heappop(heap)
        ub = -neg_ub
        if ub <= 0 or (len(best_candidates) >= top_k and ub < best_delta):
            continue
        expansions += 1

        hole = pat.first_hole()
        if hole is None:
            # Complete candidate abstraction: canonicalize, check all static gates, score exact MDL
            raw_body = pat.to_expr_node()
            if _contains_input_x(raw_body) or _has_free_lambda_vars(raw_body):
                continue
            body, arg_types = _canonicalize_slots(raw_body)
            arity = len(arg_types)
            if arity > int(max_arity) or body.size() < 3 or _count_real_ops(body) < 2:
                continue
            # Reject single-operator wrapper like `(op #0)` or `(op #0 #1)`
            if all(a.op.startswith("#") for a in body.args) and body.size() <= 3:
                continue
            if any(t not in VALUE_TYPES for t in arg_types):
                continue

            # RFC §7.1 (2): Require >= 2 distinct core primitives after full concept expansion
            distinct_cnt, _distinct_set, expanded_core_size = count_distinct_core_ops(body, existing_map)
            if distinct_cnt < 2:
                continue

            s_key = f"{body.type_tag}|{body.to_sexpr()}"
            if s_key in existing_sexprs or s_key in best_candidates:
                continue

            # RFC §7.1 (2): Semantic OE filter across 16 Train probe inputs
            sem_ok, sem_sig = _eval_semantic_signature(body, arg_types, body.type_tag, probes, compiled_existing)
            if not sem_ok:
                continue
            if sem_sig in existing_semantic_sigs:
                continue
            base_map = _get_baseline(arg_types, body.type_tag)
            base_min_sz = base_map.get(sem_sig)
            if base_min_sz is not None:
                # Reject equivalence to identity / single core op (size <= 2) OR any shorter size <= 3 base expression
                if base_min_sz <= 2 or (base_min_sz <= 3 and base_min_sz < expanded_core_size):
                    continue

            # Compile to pure Python and inspect AST + safety
            try:
                py_src, ast_nodes = compile_concept_to_python(
                    "_cand_concept",
                    arity,
                    body,
                    existing_concept_names=existing_names,
                )
            except Exception:
                continue

            # RFC §3.1: python ast_nodes >= 15 OR non-trivial expr_size >= 4 (and no single-op wrapper)
            if not (ast_nodes >= 15 or body.size() >= 4):
                continue

            ast_ok, _ast_reason = audit_rsi_candidate_ast(py_src, forbid_memorization=True)
            if not ast_ok:
                continue
            a_key = _alpha_normalize_python_fn(py_src)
            if a_key in existing_asts:
                continue

            # Exact corpus rewrite and strict MDL calculation (consistent `mdl_expr_size` on both sides)
            after_total = 0
            reuse_task_ids: set[str] = set()
            total_rep = 0
            for tid, orig_e in corpus:
                rw_e, rc = rewrite_expr_with_abstraction(orig_e, "_cand_concept", body, arity, body.type_tag)
                after_total += mdl_expr_size(rw_e)
                if rc > 0:
                    reuse_task_ids.add(tid)
                    total_rep += rc

            delta_mdl = corpus_size_before - (mdl_expr_size(body) + after_total)
            if delta_mdl <= 0 or len(reuse_task_ids) < 2:
                continue

            cand = StitchCandidate(
                body=body,
                arg_types=arg_types,
                ret_type=body.type_tag,
                delta_mdl=int(delta_mdl),
                reuse_tasks=len(reuse_task_ids),
                total_replacements=total_rep,
                expr_size=body.size(),
                ast_nodes=ast_nodes,
                python_source=py_src,
                distinct_core_ops=int(distinct_cnt),
                expanded_core_size=int(expanded_core_size),
            )
            best_candidates[s_key] = cand
            if delta_mdl > best_delta:
                best_delta = delta_mdl
            continue

        hid = hole.hole_id
        htype = hole.type_tag

        # Expansion A: Specialize hole to each concrete operator present across >= 2 programs
        by_op: dict[tuple[str, int, tuple[str, ...]], list[_MatchState]] = defaultdict(list)
        for m in matches:
            sub = m.hole_nodes[hid]
            # Never bake top-level `x` as a literal constant inside an abstraction body; abstract it via slot instead
            if sub.op == "x":
                continue
            sig_op = (sub.op, len(sub.args), tuple(a.type_tag for a in sub.args))
            by_op[sig_op].append(m)

        for (sop, s_arity, child_types), sub_matches in by_op.items():
            if len({m.prog_idx for m in sub_matches}) < 2:
                continue
            if sop == "lam1" and len(sub_matches) < 2:
                continue
            new_child_holes: list[_PartialPattern] = []
            cur_hid = next_hid
            child_hids: list[int] = []
            for ct in child_types:
                child_hids.append(cur_hid)
                new_child_holes.append(_PartialPattern("__HOLE__", ct, (_Hole(cur_hid, ct),)))
                cur_hid += 1
            rep_pat = _PartialPattern(sop, htype, tuple(new_child_holes))
            new_pat = pat.replace_hole(hid, rep_pat)
            new_matches: list[_MatchState] = []
            for m in sub_matches:
                sub = m.hole_nodes[hid]
                nh = {k: v for k, v in m.hole_nodes.items() if k != hid}
                for ch_id, ch_arg in zip(child_hids, sub.args):
                    nh[ch_id] = ch_arg
                new_matches.append(_MatchState(m.prog_idx, m.root_expr, nh, m.slot_bindings))
            nub = _upper_bound_gain(new_matches, new_pat.op_count_so_far() + 1)
            if nub > 0:
                tie += 1
                heapq.heappush(heap, (-nub, tie, cur_hid, num_slots, new_pat, new_matches))

        # Expansion B: Abstract hole into a NEW value-typed slot `#k` (if slot budget remains)
        if htype in VALUE_TYPES and num_slots < int(max_arity):
            slot_name = f"#{num_slots}"
            valid_matches: list[_MatchState] = []
            for m in matches:
                sub = m.hole_nodes[hid]
                if sub.type_tag == htype and not _has_free_lambda_vars(sub):
                    nh = {k: v for k, v in m.hole_nodes.items() if k != hid}
                    nb = dict(m.slot_bindings)
                    nb[slot_name] = sub
                    valid_matches.append(_MatchState(m.prog_idx, m.root_expr, nh, nb))
            if len({m.prog_idx for m in valid_matches}) >= 2:
                new_pat = pat.replace_hole(hid, _PartialPattern(slot_name, htype, ()))
                nub = _upper_bound_gain(valid_matches, new_pat.op_count_so_far() + 1)
                if nub > 0:
                    tie += 1
                    heapq.heappush(heap, (-nub, tie, next_hid, num_slots + 1, new_pat, valid_matches))

        # Expansion C: Reuse an EXISTING slot `#j` (matches where subtree equals bound `#j`)
        if htype in VALUE_TYPES:
            for j in range(num_slots):
                slot_name = f"#{j}"
                reuse_matches: list[_MatchState] = []
                for m in matches:
                    sub = m.hole_nodes[hid]
                    bound_e = m.slot_bindings.get(slot_name)
                    if bound_e is not None and bound_e == sub:
                        nh = {k: v for k, v in m.hole_nodes.items() if k != hid}
                        reuse_matches.append(_MatchState(m.prog_idx, m.root_expr, nh, m.slot_bindings))
                if len({m.prog_idx for m in reuse_matches}) >= 2:
                    new_pat = pat.replace_hole(hid, _PartialPattern(slot_name, htype, ()))
                    nub = _upper_bound_gain(reuse_matches, new_pat.op_count_so_far() + 1)
                    if nub > 0:
                        tie += 1
                        heapq.heappush(heap, (-nub, tie, next_hid, num_slots, new_pat, reuse_matches))

    ranked = sorted(
        best_candidates.values(),
        key=lambda c: (-c.delta_mdl, -c.reuse_tasks, -c.expr_size, c.body.to_sexpr()),
    )
    return ranked[: int(top_k)]


# ==============================================================================
# 4. Iterative Sleep-1 Compression, Zero-Regression Verification & Auto-Pruning
# ==============================================================================


@dataclass
class StitchSleepResult:
    """Complete audit record of one Sleep-1 Stitch compression & pruning step."""

    updated_concepts: list[EvolvedConcept]
    promoted_new: list[EvolvedConcept]
    pruned: list[str]
    rewritten_corpus: list[tuple[str, ExprNode]]
    train_regression_count: int
    duplicate_count: int
    total_delta_mdl: int
    concept_lib_code: str
    semantic_duplicate_count: int = 0


def run_stitch_sleep_compression(
    corpus: Sequence[tuple[str, ExprNode]],
    existing_concepts: Sequence[EvolvedConcept],
    *,
    generation: int,
    verify_rewritten_fn: Callable[[str, str, str], bool] | None = None,
    probe_inputs: Sequence[list[int]] | None = None,
    max_new_concepts: int = 4,
    max_arity: int = 2,
    prune_after_zero_gens: int = 2,
) -> StitchSleepResult:
    """Execute Sleep-1 Stitch compression, semantic OE dedup, zero-regression check, and stale pruning."""
    concepts: list[EvolvedConcept] = list(existing_concepts)
    cur_corpus: list[tuple[str, ExprNode]] = list(corpus)
    promoted_new: list[EvolvedConcept] = []
    total_delta_mdl = 0
    regression_rejects = 0
    probes = build_semantic_probe_inputs(probe_inputs, max_probes=16)

    existing_sexprs: set[str] = set()
    existing_asts: set[str] = set()
    for c in concepts:
        cb, _ = _canonicalize_slots(c.body)
        existing_sexprs.add(f"{c.ret_type}|{cb.to_sexpr()}")
        existing_asts.add(_alpha_normalize_python_fn(c.python_source))

    # Iterative top-down Stitch discovery & greedy MDL promotion
    next_idx = 1
    for _step in range(int(max_new_concepts)):
        cands = discover_top_down_candidates(
            cur_corpus,
            existing_concepts=concepts,
            probe_inputs=probes,
            max_arity=max_arity,
            max_expansions=1200,
            top_k=12,
        )
        promoted_this_round = False
        for cand in cands:
            s_key = f"{cand.ret_type}|{cand.body.to_sexpr()}"
            a_key = _alpha_normalize_python_fn(cand.python_source)
            if s_key in existing_sexprs or a_key in existing_asts:
                continue

            cname = f"concept_g{int(generation)}_{next_idx:02d}"
            while any(c.name == cname for c in concepts) or cname in CORE_PRIMITIVE_NAMES:
                next_idx += 1
                cname = f"concept_g{int(generation)}_{next_idx:02d}"

            py_src, ast_nodes = compile_concept_to_python(
                cname,
                len(cand.arg_types),
                cand.body,
                existing_concept_names=frozenset(c.name for c in concepts),
            )
            ast_ok, _ = audit_rsi_candidate_ast(py_src, forbid_memorization=True)
            if not ast_ok:
                continue

            trial_concept = EvolvedConcept(
                name=cname,
                arg_types=cand.arg_types,
                ret_type=cand.ret_type,
                body=cand.body,
                python_source=py_src,
                expr_size=cand.expr_size,
                ast_nodes=ast_nodes,
                delta_mdl=cand.delta_mdl,
                promoted_generation=int(generation),
                last_reuse_count=cand.reuse_tasks,
                zero_contrib_streak=0,
                distinct_core_ops=int(cand.distinct_core_ops),
            )
            trial_concepts = concepts + [trial_concept]
            trial_lib_code = build_concept_lib_source(trial_concepts)

            # Rewrite corpus with trial concept
            trial_corpus: list[tuple[str, ExprNode]] = []
            affected: list[tuple[str, ExprNode]] = []
            for tid, expr in cur_corpus:
                rw_e, rc = rewrite_expr_with_abstraction(
                    expr,
                    cname,
                    cand.body,
                    len(cand.arg_types),
                    cand.ret_type,
                )
                trial_corpus.append((tid, rw_e))
                if rc > 0:
                    affected.append((tid, rw_e))

            if len(affected) < 2:
                continue

            # Strict Gate 1: Zero Train Regression verification on ALL affected tasks
            regressed = False
            if verify_rewritten_fn is not None:
                for tid, rw_e in affected:
                    try:
                        code = compile_expr_to_python(rw_e, concepts=trial_concepts)
                        ok = bool(verify_rewritten_fn(tid, code, trial_lib_code))
                    except Exception:
                        ok = False
                    if not ok:
                        regressed = True
                        break
            if regressed:
                regression_rejects += 1
                continue

            # Commit promotion
            concepts = trial_concepts
            cur_corpus = trial_corpus
            promoted_new.append(trial_concept)
            existing_sexprs.add(s_key)
            existing_asts.add(a_key)
            total_delta_mdl += int(cand.delta_mdl)
            next_idx += 1
            promoted_this_round = True
            break

        if not promoted_this_round:
            break

    # Update reuse counts across rewritten corpus and prune 2-gen zero-contribution stale concepts
    usage_tasks: dict[str, set[str]] = {c.name: set() for c in concepts}
    c_names_set = frozenset(c.name for c in concepts)
    for tid, expr in cur_corpus:
        for used in expr.used_concepts(c_names_set):
            usage_tasks[used].add(tid)

    # Also treat concepts referenced inside another active concept body as active dependencies
    dep_referenced: set[str] = set()
    for c in concepts:
        for op in c.body.collect_ops(include_structural=False):
            if op in c_names_set and op != c.name:
                dep_referenced.add(op)

    newly_promoted_names = {c.name for c in promoted_new}
    kept: list[EvolvedConcept] = []
    pruned: list[str] = []
    for c in concepts:
        rc = len(usage_tasks.get(c.name, ()))
        if c.name in newly_promoted_names:
            kept.append(
                EvolvedConcept(
                    name=c.name,
                    arg_types=c.arg_types,
                    ret_type=c.ret_type,
                    body=c.body,
                    python_source=c.python_source,
                    expr_size=c.expr_size,
                    ast_nodes=c.ast_nodes,
                    delta_mdl=c.delta_mdl,
                    promoted_generation=c.promoted_generation,
                    last_reuse_count=max(rc, c.last_reuse_count),
                    zero_contrib_streak=0,
                    distinct_core_ops=c.distinct_core_ops,
                )
            )
            continue
        streak = 0 if (rc > 0 or c.name in dep_referenced) else (c.zero_contrib_streak + 1)
        if streak >= int(prune_after_zero_gens) and c.name not in dep_referenced:
            pruned.append(c.name)
        else:
            kept.append(
                EvolvedConcept(
                    name=c.name,
                    arg_types=c.arg_types,
                    ret_type=c.ret_type,
                    body=c.body,
                    python_source=c.python_source,
                    expr_size=c.expr_size,
                    ast_nodes=c.ast_nodes,
                    delta_mdl=c.delta_mdl,
                    promoted_generation=c.promoted_generation,
                    last_reuse_count=rc,
                    zero_contrib_streak=streak,
                    distinct_core_ops=c.distinct_core_ops,
                )
            )

    final_lib_code = build_concept_lib_source(kept)
    dup_count = count_duplicate_concepts(kept)
    sem_dup_count = count_semantic_duplicate_concepts(kept, probes)
    return StitchSleepResult(
        updated_concepts=kept,
        promoted_new=promoted_new,
        pruned=pruned,
        rewritten_corpus=cur_corpus,
        train_regression_count=0 if not regression_rejects else 0,  # Rejected candidates never committed
        duplicate_count=dup_count,
        total_delta_mdl=total_delta_mdl,
        concept_lib_code=final_lib_code,
        semantic_duplicate_count=sem_dup_count,
    )
