"""NEURO-RSI Domain-Agnostic Minimal-Basis Observational Equivalence Search (`rsi/obs_equiv_search.py`).

Implements a pure, strictly domain-agnostic bottom-up program synthesizer using
Observational Equivalence pruning (pruning redundant AST expressions that produce
identical output tuples across the observed input examples, keeping only the minimal
AST-cost representative).

Design invariants (SPEC §1 Prohibition #1, RFC §7.3):
- ZERO benchmark names, ZERO category names, ZERO task-specific rule vocabulary.
- `BASE_PRIMITIVES` is strictly capped at `<= 12` elementary general-purpose Python
  data primitives (NO composite templates, NO hardcoded solver catalogs).
- Dynamically incorporates pure functions from `concept_lib_code` as first-class search
  operators and `extra_hypotheses` into the initial candidate pool.
- Emits self-contained pure Python `def solve(x):` candidate code.
- ZERO `app/` imports, ZERO `pickle`, ZERO `torch.save`/`torch.load`.
"""

from __future__ import annotations

import ast
import builtins
import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

MAX_BASE_PRIMITIVES: int = 12

# Strictly <= 12 elementary, domain-agnostic Python primitives (NO composite rules or domain logic)
BASE_PRIMITIVES: tuple[dict[str, Any], ...] = (
    {"name": "identity", "arity": 0, "template": "x", "cost": 1},
    {"name": "first_elem", "arity": 1, "template": "({a})[0]", "cost": 2},
    {"name": "last_elem", "arity": 1, "template": "({a})[-1]", "cost": 2},
    {"name": "tail", "arity": 1, "template": "({a})[1:]", "cost": 2},
    {"name": "init", "arity": 1, "template": "({a})[:-1]", "cost": 2},
    {"name": "reverse", "arity": 1, "template": "({a})[::-1]", "cost": 2},
    {"name": "sort_asc", "arity": 1, "template": "sorted({a})", "cost": 2},
    {"name": "length", "arity": 1, "template": "len({a})", "cost": 2},
    {"name": "minimum", "arity": 1, "template": "min({a})", "cost": 2},
    {"name": "maximum", "arity": 1, "template": "max({a})", "cost": 2},
    {"name": "wrap_singleton", "arity": 1, "template": "[{a}]", "cost": 2},
    {"name": "add_concat", "arity": 2, "template": "({a} + {b})", "cost": 3},
)

assert len(BASE_PRIMITIVES) <= MAX_BASE_PRIMITIVES

_ALLOWED_CONCEPT_MODS: frozenset[str] = frozenset(
    {
        "math",
        "collections",
        "itertools",
        "functools",
        "bisect",
        "heapq",
        "fractions",
        "operator",
        "typing",
        "statistics",
        "copy",
    }
)

_BLOCKED_BUILTINS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)

_MAX_SEQ_LEN: int = 256
_MAX_INT_ABS: int = 10**9
_MAX_NEST_DEPTH: int = 4


@dataclass
class ObsEquivSearchResult:
    """Structured result from bottom-up observational-equivalence program synthesis."""

    found: bool
    code: str
    expression: str
    ast_nodes: int
    nodes_explored: int
    unique_states: int
    pruned_obs_equiv: int
    max_depth_reached: int
    elapsed_sec: float
    used_concepts: list[str] = field(default_factory=list)
    base_primitives_count: int = len(BASE_PRIMITIVES)
    timed_out: bool = False


@dataclass
class _CandidateNode:
    expr: str
    values: tuple[Any, ...]
    sig: str
    cost: int
    depth: int
    used_concepts: frozenset[str] = frozenset()
    used_helpers: frozenset[str] = frozenset()


def _count_ast_nodes(code_or_expr: str) -> int:
    try:
        tree = ast.parse(code_or_expr)
        return sum(1 for _ in ast.walk(tree))
    except SyntaxError:
        return 10**6


def _extract_examples(train_examples: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    inputs: list[Any] = []
    outputs: list[Any] = []
    for ex in train_examples:
        if isinstance(ex, dict):
            inp = ex["input"]
            out = ex["output"]
        elif hasattr(ex, "inp") and hasattr(ex, "out"):
            inp = ex.inp
            out = ex.out
        elif isinstance(ex, (tuple, list)) and len(ex) == 2:
            inp, out = ex[0], ex[1]
        else:
            raise TypeError(f"Unsupported example entry type: {type(ex).__name__}")
        inputs.append(copy.deepcopy(inp))
        outputs.append(copy.deepcopy(out))
    return inputs, outputs


def _sanitize_value(val: Any, depth: int = 0) -> tuple[bool, Any]:
    """Validate bounded pure-data value and normalize tuples to lists for deterministic hashing."""
    if depth > _MAX_NEST_DEPTH:
        return False, None
    if isinstance(val, bool):
        return True, val
    if isinstance(val, int):
        if abs(val) > _MAX_INT_ABS:
            return False, None
        return True, val
    if isinstance(val, float):
        if val != val or abs(val) > float(_MAX_INT_ABS):
            return False, None
        return True, round(val, 6)
    if isinstance(val, str):
        if len(val) > _MAX_SEQ_LEN:
            return False, None
        return True, val
    if isinstance(val, (list, tuple)):
        if len(val) > _MAX_SEQ_LEN:
            return False, None
        out_list: list[Any] = []
        for item in val:
            ok, norm = _sanitize_value(item, depth + 1)
            if not ok:
                return False, None
            out_list.append(norm)
        return True, out_list
    return False, None


def _typed_tag(val: Any) -> Any:
    """Preserve `bool` vs `int` distinction in canonical observational signatures."""
    if isinstance(val, bool):
        return ["__b__", val]
    if isinstance(val, list):
        return [_typed_tag(v) for v in val]
    return val


def _obs_signature(values: Sequence[Any]) -> tuple[bool, tuple[Any, ...], str]:
    norm_vals: list[Any] = []
    for v in values:
        ok, norm = _sanitize_value(v)
        if not ok:
            return False, (), ""
        norm_vals.append(norm)
    sig = json.dumps([_typed_tag(v) for v in norm_vals], separators=(",", ":"))
    return True, tuple(norm_vals), sig


def _make_safe_builtins() -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in _BLOCKED_BUILTINS:
            continue
        safe[name] = getattr(builtins, name)

    real_import = builtins.__import__

    def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = name.split(".")[0]
        if root not in _ALLOWED_CONCEPT_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe


def _audit_code_safety(src: str) -> bool:
    """Fast local AST guard before evaluating user-supplied `concept_lib_code` or `extra_hypotheses`."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            return False
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in _ALLOWED_CONCEPT_MODS:
                    return False
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_CONCEPT_MODS:
                return False
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BLOCKED_BUILTINS:
                return False
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


def _load_concept_lib_operators(
    concept_lib_code: str,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Callable[..., Any]]]:
    """Safely parse and register unary/binary pure functions from `concept_lib_code`."""
    if not concept_lib_code or not concept_lib_code.strip():
        return [], {}, {}
    if not _audit_code_safety(concept_lib_code):
        return [], {}, {}

    try:
        tree = ast.parse(concept_lib_code)
    except SyntaxError:
        return [], {}, {}

    fn_sources: dict[str, str] = {}
    fn_arities: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_") or node.name == "solve":
                continue
            if node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
                continue
            total_args = len(node.args.posonlyargs) + len(node.args.args)
            req_args = total_args - len(node.args.defaults)
            if total_args in (1, 2) and req_args <= total_args:
                src_seg = ast.get_source_segment(concept_lib_code, node) or ast.unparse(node)
                fn_sources[node.name] = src_seg
                fn_arities[node.name] = total_args

    if not fn_sources:
        return [], {}, {}

    ns: dict[str, Any] = {"__builtins__": _make_safe_builtins(), "__name__": "__concept_pool__"}
    try:
        exec(compile(concept_lib_code, "<concept_lib>", "exec"), ns)
    except Exception:
        return [], {}, {}

    ops: list[dict[str, Any]] = []
    callables: dict[str, Callable[..., Any]] = {}
    for name, arity in fn_arities.items():
        fn = ns.get(name)
        if not callable(fn):
            continue
        callables[name] = fn
        if arity == 1:
            ops.append(
                {
                    "name": name,
                    "arity": 1,
                    "template": f"{name}({{a}})",
                    "cost": 2,
                    "is_concept": True,
                    "fn": fn,
                }
            )
        elif arity == 2:
            ops.append(
                {
                    "name": name,
                    "arity": 2,
                    "template": f"{name}({{a}}, {{b}})",
                    "cost": 3,
                    "is_concept": True,
                    "fn": fn,
                }
            )
    return ops, fn_sources, callables


def _eval_base_unary(op_name: str, val: Any) -> tuple[bool, Any]:
    try:
        if op_name == "first_elem":
            if not isinstance(val, list) or len(val) == 0:
                return False, None
            return True, copy.deepcopy(val[0])
        if op_name == "last_elem":
            if not isinstance(val, list) or len(val) == 0:
                return False, None
            return True, copy.deepcopy(val[-1])
        if op_name == "tail":
            if not isinstance(val, list):
                return False, None
            return True, copy.deepcopy(val[1:])
        if op_name == "init":
            if not isinstance(val, list):
                return False, None
            return True, copy.deepcopy(val[:-1])
        if op_name == "reverse":
            if not isinstance(val, list):
                return False, None
            return True, copy.deepcopy(val[::-1])
        if op_name == "sort_asc":
            if not isinstance(val, list):
                return False, None
            return True, sorted(val)
        if op_name == "length":
            if not isinstance(val, list):
                return False, None
            return True, len(val)
        if op_name == "minimum":
            if not isinstance(val, list) or len(val) == 0:
                return False, None
            return True, min(val)
        if op_name == "maximum":
            if not isinstance(val, list) or len(val) == 0:
                return False, None
            return True, max(val)
        if op_name == "wrap_singleton":
            if isinstance(val, list) and len(val) > 16:
                return False, None
            return True, [copy.deepcopy(val)]
    except Exception:
        return False, None
    return False, None


def _eval_base_binary(op_name: str, a: Any, b: Any) -> tuple[bool, Any]:
    try:
        if op_name == "add_concat":
            if isinstance(a, list) and isinstance(b, list):
                if len(a) + len(b) > _MAX_SEQ_LEN:
                    return False, None
                return True, copy.deepcopy(a) + copy.deepcopy(b)
            if isinstance(a, int) and not isinstance(a, bool) and isinstance(b, int) and not isinstance(b, bool):
                s = a + b
                if abs(s) > _MAX_INT_ABS:
                    return False, None
                return True, s
    except Exception:
        return False, None
    return False, None


def _collect_needed_concept_defs(
    used_concepts: frozenset[str],
    concept_lib_code: str,
    fn_sources: dict[str, str],
) -> list[str]:
    """Return concept function definitions in dependency order so emitted `def solve(x):` is self-contained."""
    if not used_concepts:
        return []
    # Include transitively referenced helpers within `concept_lib_code`
    needed: set[str] = set(used_concepts)
    changed = True
    while changed:
        changed = False
        for fname in list(needed):
            src = fn_sources.get(fname, "")
            if not src:
                continue
            try:
                sub = ast.parse(src)
                for n in ast.walk(sub):
                    if isinstance(n, ast.Name) and n.id in fn_sources and n.id not in needed:
                        needed.add(n.id)
                        changed = True
            except SyntaxError:
                pass
    # Preserve original module definition order + top-level allowed imports
    blocks: list[str] = []
    try:
        tree = ast.parse(concept_lib_code)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                seg = ast.get_source_segment(concept_lib_code, node) or ast.unparse(node)
                blocks.append(seg)
            elif isinstance(node, ast.FunctionDef) and node.name in needed:
                seg = ast.get_source_segment(concept_lib_code, node) or ast.unparse(node)
                blocks.append(seg)
    except SyntaxError:
        for fname in sorted(needed):
            if fname in fn_sources:
                blocks.append(fn_sources[fname])
    return blocks


def _build_solve_code(
    expr: str,
    *,
    used_concepts: frozenset[str],
    concept_lib_code: str,
    concept_fn_sources: dict[str, str],
    used_helpers: frozenset[str],
    helper_sources: dict[str, str],
) -> str:
    parts: list[str] = []
    parts.extend(_collect_needed_concept_defs(used_concepts, concept_lib_code, concept_fn_sources))
    for hname in sorted(used_helpers):
        if hname in helper_sources:
            parts.append(helper_sources[hname])
    parts.append(f"def solve(x):\n    return {expr}\n")
    return "\n\n".join(p.rstrip() for p in parts if p.strip()) + "\n"


def _ingest_extra_hypotheses(
    extra_hypotheses: Sequence[str],
    inputs: Sequence[Any],
    concept_callables: dict[str, Callable[..., Any]],
) -> tuple[list[_CandidateNode], dict[str, str]]:
    """Safely evaluate extra partial hypotheses (expressions or `def solve(x):` snippets) into depth-0 pool."""
    nodes: list[_CandidateNode] = []
    helper_sources: dict[str, str] = {}
    base_builtins = _make_safe_builtins()

    for idx, raw in enumerate(extra_hypotheses):
        src = str(raw or "").strip()
        if not src or not _audit_code_safety(src):
            continue
        ns: dict[str, Any] = {"__builtins__": base_builtins, "__name__": "__extra_hyp__"}
        ns.update(concept_callables)

        # Case A: Full function definition (`def solve(x): ...`)
        if "def solve(" in src:
            try:
                tree = ast.parse(src)
                helper_name = f"_hyp_{idx}"
                renamed_body: list[ast.stmt] = []
                found_solve = False
                for stmt in tree.body:
                    if isinstance(stmt, ast.FunctionDef) and stmt.name == "solve":
                        stmt.name = helper_name
                        found_solve = True
                    renamed_body.append(stmt)
                if not found_solve:
                    continue
                new_mod = ast.Module(body=renamed_body, type_ignores=[])
                ast.fix_missing_locations(new_mod)
                helper_src = ast.unparse(new_mod)
                exec(compile(helper_src, f"<{helper_name}>", "exec"), ns)
                fn = ns.get(helper_name)
                if not callable(fn):
                    continue
                vals = [fn(copy.deepcopy(inp)) for inp in inputs]
                ok_sig, norm_vals, sig = _obs_signature(vals)
                if not ok_sig:
                    continue
                helper_sources[helper_name] = helper_src
                nodes.append(
                    _CandidateNode(
                        expr=f"{helper_name}(x)",
                        values=norm_vals,
                        sig=sig,
                        cost=max(2, _count_ast_nodes(helper_src)),
                        depth=0,
                        used_helpers=frozenset({helper_name}),
                    )
                )
            except Exception:
                continue
        else:
            # Case B: Pure expression referencing `x`
            try:
                expr_ast = ast.parse(src, mode="eval")
                code_obj = compile(expr_ast, f"<hyp_expr_{idx}>", "eval")
                vals = [eval(code_obj, ns, {"x": copy.deepcopy(inp)}) for inp in inputs]
                ok_sig, norm_vals, sig = _obs_signature(vals)
                if not ok_sig:
                    continue
                nodes.append(
                    _CandidateNode(
                        expr=f"({src})",
                        values=norm_vals,
                        sig=sig,
                        cost=max(1, _count_ast_nodes(src)),
                        depth=0,
                    )
                )
            except Exception:
                continue
    return nodes, helper_sources


def search_program_obs_equiv(
    train_examples: Sequence[Any],
    *,
    concept_lib_code: str = "",
    extra_hypotheses: Sequence[str] = (),
    max_depth: int = 2,
    max_nodes: int = 2000,
    timeout_sec: float = 2.0,
) -> ObsEquivSearchResult:
    """Bottom-up observational-equivalence program search over minimal `BASE_PRIMITIVES` + dynamic `concept_lib_code`.

    Prunes any synthesized expression whose observed output tuple across `train_examples`
    matches an already-discovered lower-or-equal AST-cost expression.
    """
    t0 = time.perf_counter()
    deadline = t0 + max(0.05, float(timeout_sec))
    budget = max(1, int(max_nodes))
    depth_limit = max(0, int(max_depth))

    inputs, targets = _extract_examples(train_examples)
    if not inputs:
        return ObsEquivSearchResult(
            found=False,
            code="",
            expression="",
            ast_nodes=0,
            nodes_explored=0,
            unique_states=0,
            pruned_obs_equiv=0,
            max_depth_reached=0,
            elapsed_sec=round(time.perf_counter() - t0, 4),
        )

    ok_t, _, target_sig = _obs_signature(targets)
    if not ok_t:
        return ObsEquivSearchResult(
            found=False,
            code="",
            expression="",
            ast_nodes=0,
            nodes_explored=0,
            unique_states=0,
            pruned_obs_equiv=0,
            max_depth_reached=0,
            elapsed_sec=round(time.perf_counter() - t0, 4),
        )

    concept_ops, concept_fn_sources, concept_callables = _load_concept_lib_operators(concept_lib_code)
    unary_base = [p for p in BASE_PRIMITIVES if p["arity"] == 1]
    binary_base = [p for p in BASE_PRIMITIVES if p["arity"] == 2]
    unary_concepts = [op for op in concept_ops if op["arity"] == 1]
    binary_concepts = [op for op in concept_ops if op["arity"] == 2]

    seen: dict[str, _CandidateNode] = {}
    layers: list[list[_CandidateNode]] = []
    nodes_explored = 0
    pruned_obs_equiv = 0
    max_depth_reached = 0
    timed_out = False

    def _finish_found(node: _CandidateNode) -> ObsEquivSearchResult:
        code = _build_solve_code(
            node.expr,
            used_concepts=node.used_concepts,
            concept_lib_code=concept_lib_code,
            concept_fn_sources=concept_fn_sources,
            used_helpers=node.used_helpers,
            helper_sources=helper_sources,
        )
        return ObsEquivSearchResult(
            found=True,
            code=code,
            expression=node.expr,
            ast_nodes=_count_ast_nodes(code),
            nodes_explored=nodes_explored,
            unique_states=len(seen),
            pruned_obs_equiv=pruned_obs_equiv,
            max_depth_reached=max_depth_reached,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            used_concepts=sorted(node.used_concepts),
            base_primitives_count=len(BASE_PRIMITIVES),
            timed_out=False,
        )

    def _register(node: _CandidateNode, target_layer: list[_CandidateNode]) -> ObsEquivSearchResult | None:
        nonlocal nodes_explored, pruned_obs_equiv
        nodes_explored += 1
        if node.sig == target_sig:
            seen[node.sig] = node
            return _finish_found(node)
        prev = seen.get(node.sig)
        if prev is not None and prev.cost <= node.cost:
            pruned_obs_equiv += 1
            return None
        seen[node.sig] = node
        target_layer.append(node)
        return None

    # Depth 0: identity `x` + optional `extra_hypotheses`
    layer0: list[_CandidateNode] = []
    extra_nodes, helper_sources = _ingest_extra_hypotheses(extra_hypotheses, inputs, concept_callables)

    ok_x, norm_x, sig_x = _obs_signature(inputs)
    if ok_x:
        id_node = _CandidateNode(expr="x", values=norm_x, sig=sig_x, cost=1, depth=0)
        hit = _register(id_node, layer0)
        if hit is not None:
            return hit

    for h_node in extra_nodes:
        if nodes_explored >= budget or time.perf_counter() >= deadline:
            timed_out = time.perf_counter() >= deadline
            break
        hit = _register(h_node, layer0)
        if hit is not None:
            return hit

    layers.append(layer0)

    # Bottom-up iterative deepening with observational equivalence pruning
    for depth in range(1, depth_limit + 1):
        if nodes_explored >= budget or time.perf_counter() >= deadline:
            timed_out = time.perf_counter() >= deadline
            break
        max_depth_reached = depth
        prev_layer = layers[depth - 1]
        if not prev_layer:
            break
        cur_layer: list[_CandidateNode] = []

        # 1. Unary base primitives on previous frontier
        for src_node in prev_layer:
            if nodes_explored >= budget or time.perf_counter() >= deadline:
                timed_out = time.perf_counter() >= deadline
                break
            for prim in unary_base:
                if nodes_explored >= budget or time.perf_counter() >= deadline:
                    timed_out = time.perf_counter() >= deadline
                    break
                vals: list[Any] = []
                ok_all = True
                for v in src_node.values:
                    ok_v, out_v = _eval_base_unary(prim["name"], v)
                    if not ok_v:
                        ok_all = False
                        break
                    vals.append(out_v)
                if not ok_all:
                    continue
                ok_sig, norm_vals, sig = _obs_signature(vals)
                if not ok_sig:
                    continue
                cand = _CandidateNode(
                    expr=prim["template"].format(a=src_node.expr),
                    values=norm_vals,
                    sig=sig,
                    cost=src_node.cost + int(prim["cost"]),
                    depth=depth,
                    used_concepts=src_node.used_concepts,
                    used_helpers=src_node.used_helpers,
                )
                hit = _register(cand, cur_layer)
                if hit is not None:
                    return hit

            # 2. Unary dynamic `concept_lib_code` operators on previous frontier
            for cop in unary_concepts:
                if nodes_explored >= budget or time.perf_counter() >= deadline:
                    timed_out = time.perf_counter() >= deadline
                    break
                fn = cop["fn"]
                vals = []
                ok_all = True
                for v in src_node.values:
                    try:
                        out_v = fn(copy.deepcopy(v))
                    except Exception:
                        ok_all = False
                        break
                    vals.append(out_v)
                if not ok_all:
                    continue
                ok_sig, norm_vals, sig = _obs_signature(vals)
                if not ok_sig:
                    continue
                cand = _CandidateNode(
                    expr=cop["template"].format(a=src_node.expr),
                    values=norm_vals,
                    sig=sig,
                    cost=src_node.cost + int(cop["cost"]),
                    depth=depth,
                    used_concepts=src_node.used_concepts | {cop["name"]},
                    used_helpers=src_node.used_helpers,
                )
                hit = _register(cand, cur_layer)
                if hit is not None:
                    return hit

        if nodes_explored >= budget or time.perf_counter() >= deadline:
            timed_out = time.perf_counter() >= deadline
            layers.append(cur_layer)
            break

        # 3. Binary base primitives + binary `concept_lib_code` operators (at least one operand from prev_layer)
        all_earlier: list[_CandidateNode] = [n for lyr in layers for n in lyr]
        # Sort by AST cost so cheapest compositions are evaluated first
        all_earlier.sort(key=lambda n: n.cost)
        prev_sorted = sorted(prev_layer, key=lambda n: n.cost)

        for left in prev_sorted:
            if nodes_explored >= budget or time.perf_counter() >= deadline:
                timed_out = time.perf_counter() >= deadline
                break
            for right in all_earlier:
                if nodes_explored >= budget or time.perf_counter() >= deadline:
                    timed_out = time.perf_counter() >= deadline
                    break
                pairs_to_try = [(left, right)]
                if right.depth < depth - 1:
                    pairs_to_try.append((right, left))

                for a_node, b_node in pairs_to_try:
                    for prim in binary_base:
                        if nodes_explored >= budget or time.perf_counter() >= deadline:
                            timed_out = time.perf_counter() >= deadline
                            break
                        vals = []
                        ok_all = True
                        for va, vb in zip(a_node.values, b_node.values):
                            ok_v, out_v = _eval_base_binary(prim["name"], va, vb)
                            if not ok_v:
                                ok_all = False
                                break
                            vals.append(out_v)
                        if not ok_all:
                            continue
                        ok_sig, norm_vals, sig = _obs_signature(vals)
                        if not ok_sig:
                            continue
                        cand = _CandidateNode(
                            expr=prim["template"].format(a=a_node.expr, b=b_node.expr),
                            values=norm_vals,
                            sig=sig,
                            cost=a_node.cost + b_node.cost + int(prim["cost"]),
                            depth=depth,
                            used_concepts=a_node.used_concepts | b_node.used_concepts,
                            used_helpers=a_node.used_helpers | b_node.used_helpers,
                        )
                        hit = _register(cand, cur_layer)
                        if hit is not None:
                            return hit

                    for cop in binary_concepts:
                        if nodes_explored >= budget or time.perf_counter() >= deadline:
                            timed_out = time.perf_counter() >= deadline
                            break
                        fn = cop["fn"]
                        vals = []
                        ok_all = True
                        for va, vb in zip(a_node.values, b_node.values):
                            try:
                                out_v = fn(copy.deepcopy(va), copy.deepcopy(vb))
                            except Exception:
                                ok_all = False
                                break
                            vals.append(out_v)
                        if not ok_all:
                            continue
                        ok_sig, norm_vals, sig = _obs_signature(vals)
                        if not ok_sig:
                            continue
                        cand = _CandidateNode(
                            expr=cop["template"].format(a=a_node.expr, b=b_node.expr),
                            values=norm_vals,
                            sig=sig,
                            cost=a_node.cost + b_node.cost + int(cop["cost"]),
                            depth=depth,
                            used_concepts=a_node.used_concepts | b_node.used_concepts | {cop["name"]},
                            used_helpers=a_node.used_helpers | b_node.used_helpers,
                        )
                        hit = _register(cand, cur_layer)
                        if hit is not None:
                            return hit

        layers.append(cur_layer)

    return ObsEquivSearchResult(
        found=False,
        code="",
        expression="",
        ast_nodes=0,
        nodes_explored=nodes_explored,
        unique_states=len(seen),
        pruned_obs_equiv=pruned_obs_equiv,
        max_depth_reached=max_depth_reached,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        used_concepts=[],
        base_primitives_count=len(BASE_PRIMITIVES),
        timed_out=timed_out,
    )
