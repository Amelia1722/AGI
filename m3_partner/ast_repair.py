"""Domain-Independent Python AST Counterexample-Guided Repair Generator (`ast_repair.py`).

Generates generic 1-edit Python AST repair candidates from ANY single initial draft function
(ZERO task IDs, ZERO domain vocabulary, ZERO pre-authored solution lists):
  - `compare_op`      : Boundary comparison flips (`<` <-> `<=`, `>` <-> `>=`, `==` <-> `!=`)
  - `bool_const`      : Boolean constant flips (`True` <-> `False`, e.g., `last=True` <-> `last=False`)
  - `bool_op`         : Boolean combinator flips (`and` <-> `or`)
  - `arith_const`     : Off-by-one integer constant shifts (`0` <-> `1`, `- 1` <-> `+ 0`, `+ 1` <-> `- 1`)
  - `builtin_swap`    : Dual builtin/method swaps (`min` <-> `max`, `pop()` <-> `pop(0)`)
  - `empty_guard`     : Early guard when first sequence argument is empty (`IndexError` / `ZeroDivisionError`)
  - `sort_guard`      : Canonical sorting of unsorted sequence inputs before sweep/interval iteration

Also extracts neutral counterexample diagnostic tags (`diagnose_counterexamples`) so that
`AutonomousPartnerV1` + `IdleAutonomousExplorer`'s verified repair-prior knowledge can rank
the EXACT SAME generic AST candidate pool within an identical evaluation budget!
"""
from __future__ import annotations

import ast
import copy
from typing import Any


def _unparse(tree: ast.AST) -> str:
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def generate_ast_repair_candidates(code: str) -> list[dict[str, Any]]:
    """Produce deduplicated generic 1-edit AST repair mutations with mutation-family tags."""
    try:
        base_tree = ast.parse(code)
    except SyntaxError:
        return []

    seen: set[str] = {code.strip()}
    out: list[dict[str, Any]] = []

    def _add(family: str, detail: str, tree: ast.AST) -> None:
        try:
            src = _unparse(tree)
        except Exception:
            return
        key = src.strip()
        if key and key not in seen:
            seen.add(key)
            out.append({"family": family, "detail": detail, "code": src})

    # 1. Compare operator boundary mutations (< <-> <=, > <-> >=, == <-> !=)
    cmp_swaps: dict[type[ast.cmpop], list[type[ast.cmpop]]] = {
        ast.Lt: [ast.LtE],
        ast.LtE: [ast.Lt],
        ast.Gt: [ast.GtE],
        ast.GtE: [ast.Gt],
        ast.Eq: [ast.NotEq],
        ast.NotEq: [ast.Eq],
    }
    cmp_nodes = [n for n in ast.walk(base_tree) if isinstance(n, ast.Compare)]
    for c_idx in range(len(cmp_nodes)):
        n_ops = len(cmp_nodes[c_idx].ops)
        for o_idx in range(n_ops):
            op_t = type(cmp_nodes[c_idx].ops[o_idx])
            for repl_t in cmp_swaps.get(op_t, []):
                t_copy = copy.deepcopy(base_tree)
                c_nodes2 = [n for n in ast.walk(t_copy) if isinstance(n, ast.Compare)]
                c_nodes2[c_idx].ops[o_idx] = repl_t()
                _add("compare_op", f"{op_t.__name__}->{repl_t.__name__}", t_copy)

    # 2. Boolean constant flips (True <-> False) & keyword arg flips (e.g. last=True <-> last=False)
    bool_nodes = [
        n for n in ast.walk(base_tree) if isinstance(n, ast.Constant) and isinstance(n.value, bool)
    ]
    for b_idx in range(len(bool_nodes)):
        t_copy = copy.deepcopy(base_tree)
        b_nodes2 = [
            n for n in ast.walk(t_copy) if isinstance(n, ast.Constant) and isinstance(n.value, bool)
        ]
        b_nodes2[b_idx].value = not bool(b_nodes2[b_idx].value)
        _add("bool_const", f"flip_bool_{b_idx}", t_copy)

    # 3. Boolean operator flips (and <-> or)
    bop_nodes = [n for n in ast.walk(base_tree) if isinstance(n, ast.BoolOp)]
    for idx in range(len(bop_nodes)):
        t_copy = copy.deepcopy(base_tree)
        bop2 = [n for n in ast.walk(t_copy) if isinstance(n, ast.BoolOp)]
        bop2[idx].op = ast.Or() if isinstance(bop2[idx].op, ast.And) else ast.And()
        _add("bool_op", f"flip_boolop_{idx}", t_copy)

    # 4. Off-by-one integer & BinOp +/- 1 mutations (e.g. len(arr) - 1 -> len(arr), range(1, n) -> range(0, n))
    bin_nodes = [
        n
        for n in ast.walk(base_tree)
        if isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.Add, ast.Sub))
        and isinstance(n.right, ast.Constant)
        and type(n.right.value) is int
        and n.right.value == 1
    ]
    for idx in range(len(bin_nodes)):
        # Variant A: replace `x - 1` or `x + 1` with `x` (change right const 1 -> 0)
        t_copy = copy.deepcopy(base_tree)
        bn2 = [
            n
            for n in ast.walk(t_copy)
            if isinstance(n, ast.BinOp)
            and isinstance(n.op, (ast.Add, ast.Sub))
            and isinstance(n.right, ast.Constant)
            and type(n.right.value) is int
            and n.right.value == 1
        ]
        bn2[idx].right = ast.Constant(value=0)
        _add("arith_const", f"drop_unit_offset_{idx}", t_copy)

        # Variant B: flip +1 <-> -1
        t_copy2 = copy.deepcopy(base_tree)
        bn3 = [
            n
            for n in ast.walk(t_copy2)
            if isinstance(n, ast.BinOp)
            and isinstance(n.op, (ast.Add, ast.Sub))
            and isinstance(n.right, ast.Constant)
            and type(n.right.value) is int
            and n.right.value == 1
        ]
        bn3[idx].op = ast.Add() if isinstance(bn3[idx].op, ast.Sub) else ast.Sub()
        _add("arith_const", f"flip_sign_offset_{idx}", t_copy2)

    # 5. Dual builtin/method swaps (min <-> max, pop() <-> pop(0))
    call_nodes = [n for n in ast.walk(base_tree) if isinstance(n, ast.Call)]
    for idx, c in enumerate(call_nodes):
        if isinstance(c.func, ast.Name) and c.func.id in ("min", "max"):
            t_copy = copy.deepcopy(base_tree)
            cn2 = [n for n in ast.walk(t_copy) if isinstance(n, ast.Call)]
            assert isinstance(cn2[idx].func, ast.Name)
            cn2[idx].func.id = "max" if cn2[idx].func.id == "min" else "min"
            _add("builtin_swap", f"min_max_{idx}", t_copy)
        elif isinstance(c.func, ast.Attribute) and c.func.attr == "pop":
            t_copy = copy.deepcopy(base_tree)
            cn2 = [n for n in ast.walk(t_copy) if isinstance(n, ast.Call)]
            if len(cn2[idx].args) == 0:
                cn2[idx].args = [ast.Constant(value=0)]
                _add("builtin_swap", f"pop_to_pop0_{idx}", t_copy)
            elif len(cn2[idx].args) == 1 and isinstance(cn2[idx].args[0], ast.Constant) and cn2[idx].args[0].value == 0:
                cn2[idx].args = []
                _add("builtin_swap", f"pop0_to_pop_{idx}", t_copy)

    # 6. Empty-sequence guard at entry of first top-level FunctionDef (returns [] or 0)
    fns = [n for n in base_tree.body if isinstance(n, ast.FunctionDef) and len(n.args.args) >= 1]
    if fns:
        arg0 = fns[0].args.args[0].arg
        for ret_node, tag in [(ast.List(elts=[], ctx=ast.Load()), "ret_empty_list"), (ast.Constant(value=0), "ret_zero")]:
            t_copy = copy.deepcopy(base_tree)
            fn0 = [n for n in t_copy.body if isinstance(n, ast.FunctionDef)][0]
            guard = ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=arg0, ctx=ast.Load())),
                body=[ast.Return(value=ret_node)],
                orelse=[],
            )
            fn0.body.insert(0, guard)
            _add("empty_guard", tag, t_copy)

        # 7. Canonical sort guard on first argument (`arg0 = sorted(arg0)`)
        t_sort = copy.deepcopy(base_tree)
        fn_s = [n for n in t_sort.body if isinstance(n, ast.FunctionDef)][0]
        sort_stmt = ast.Assign(
            targets=[ast.Name(id=arg0, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Name(id="sorted", ctx=ast.Load()),
                args=[ast.Name(id=arg0, ctx=ast.Load())],
                keywords=[],
            ),
        )
        fn_s.body.insert(0, sort_stmt)
        _add("sort_guard", "sort_first_arg", t_sort)

    return out


def diagnose_counterexamples(
    counterexamples: list[dict[str, Any]],
    error_str: str = "",
) -> list[str]:
    """Extract neutral, domain-independent diagnostic tags from observed counterexamples."""
    tags: list[str] = []
    err_low = str(error_str or "").lower()
    if "indexerror" in err_low or "zerodivisionerror" in err_low:
        tags.append("runtime_empty_or_bounds")

    for ce in counterexamples:
        ce_err = str(ce.get("error", "")).lower()
        args = ce.get("args") or []
        expected = ce.get("expected")
        got = str(ce.get("got", ""))

        if "indexerror" in ce_err or "zerodivisionerror" in ce_err:
            if any(isinstance(a, (list, str)) and len(a) == 0 for a in args):
                tags.append("empty_input_crash")
            else:
                tags.append("index_out_of_bounds")
            continue

        # Check if input contained empty sequence and result mismatched
        if any(isinstance(a, (list, str)) and len(a) == 0 for a in args):
            tags.append("empty_input_mismatch")

        # Check if expected/got are booleans -> bool_op / bool_const / compare_op
        if isinstance(expected, bool):
            tags.append("bool_polarity_mismatch")

        # Check if input list was unsorted (e.g. list of ints or list of pairs)
        if args and isinstance(args[0], list) and len(args[0]) >= 2:
            a0 = args[0]
            try:
                if a0 != sorted(a0):
                    tags.append("unsorted_input_mismatch")
            except TypeError:
                pass

        # Check if output is integer off by 1 from expected
        if isinstance(expected, int) and not isinstance(expected, bool):
            try:
                got_int = int(got)
                if abs(got_int - expected) == 1:
                    tags.append("off_by_one_int")
            except ValueError:
                pass

        # Check if expected is list with same elements/different order or wrong boundary length
        if isinstance(expected, list):
            tags.append("sequence_boundary_or_order")

    # Preserve deterministic order, deduplicated
    dedup: list[str] = []
    for t in tags:
        if t not in dedup:
            dedup.append(t)
    return dedup
