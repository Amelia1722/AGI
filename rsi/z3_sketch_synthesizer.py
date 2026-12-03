"""NEURO-RSI Phase R2 Stage R2-C — Domain-Agnostic Z3 Program Sketch Synthesizer (`rsi/z3_sketch_synthesizer.py`).

Implements RFC_R2C_SKETCH_Z3_CEGIS.md §2:
- Generic symbolic hole protocol: `HOLE_0`, `HOLE_1`, ..., `HOLE_K` with strict hard cap
  `1 <= num_holes <= min(8, max(1, len(train_examples) - 1))` to prevent memorization/overfitting.
- Executes real Z3 inside `.venv_solvers` via OS-isolated `ToolExecutionProtocol(..., use_solver_venv=True)`
  (`timeout_sec <= 3.0`, `max_memory_mb = 512`, `allow_network = False`), symbolically evaluating
  Python sketches (including `concept_lib` helpers, arithmetic, comparisons, branches, fixed/concrete loops,
  tuples/lists, and modular arithmetic) strictly over visible `train_examples` ONLY (`EvalLeak == 0`).
- Replaces all `HOLE_k` with concrete integer literals via AST transformation, producing 100% pure Python
  (`0` remaining `HOLE_` identifiers, `0` `z3` imports) verified by `audit_rsi_candidate_ast`.
- Transparent pass-through when a candidate contains `0` holes.
- Deterministic AST sketch abstractor `abstract_program_to_sketch` converting non-trivial integer constants
  into `HOLE_0..K` and accepting only sketches whose Z3 concretization restores functional equivalence.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO benchmark/domain vocabulary.
"""

from __future__ import annotations

import ast
import copy
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.constitution import audit_rsi_candidate_ast
from rsi.task_protocol import ExamplePair

_HOLE_NAME_RE = re.compile(r"^HOLE_(\d+)$")


@dataclass
class SketchSynthesisResult:
    """Result of Z3 hole-filling synthesis on one candidate Python sketch."""

    ok: bool
    status: str  # "PASSTHROUGH" | "SAT" | "UNSAT" | "TOO_MANY_HOLES" | "TIMEOUT" | "AST_REJECTED" | "ERROR"
    concrete_code: str
    num_holes: int
    hole_names: list[str] = field(default_factory=list)
    hole_values: dict[str, int] = field(default_factory=dict)
    max_holes_allowed: int = 0
    z3_used: bool = False
    visible_passed: int = 0
    visible_total: int = 0
    error: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "status": str(self.status),
            "num_holes": int(self.num_holes),
            "hole_names": list(self.hole_names),
            "hole_values": dict(self.hole_values),
            "max_holes_allowed": int(self.max_holes_allowed),
            "z3_used": bool(self.z3_used),
            "visible_passed": int(self.visible_passed),
            "visible_total": int(self.visible_total),
            "error": str(self.error),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
        }


def compute_max_holes(num_train_examples: int) -> int:
    """RFC_R2C §2.1 strict hard cap: `min(8, max(1, len(train_examples) - 1))`."""
    return min(8, max(1, int(num_train_examples) - 1))


def find_sketch_holes(code: str) -> list[str]:
    """Return sorted unique `HOLE_k` identifiers referenced in Python source via AST walk."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _HOLE_NAME_RE.match(node.id):
            found.add(node.id)
    return sorted(found, key=lambda s: int(s.split("_")[1]))


def substitute_holes_in_ast(code: str, hole_values: dict[str, int]) -> str:
    """Deterministically replace every `HOLE_k` AST Name node with its concrete integer literal."""
    tree = ast.parse(code)

    class _HoleReplacer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in hole_values and isinstance(node.ctx, ast.Load):
                val = int(hole_values[node.id])
                if val < 0:
                    return ast.copy_location(
                        ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-val)),
                        node,
                    )
                return ast.copy_location(ast.Constant(value=val), node)
            return node

    replaced = _HoleReplacer().visit(tree)
    ast.fix_missing_locations(replaced)
    return ast.unparse(replaced).strip() + "\n"


def _has_any_hole_or_z3(code: str) -> tuple[bool, str]:
    """Verify concrete code contains ZERO remaining `HOLE_*` identifiers and ZERO `z3` references."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return True, f"syntax_error:{exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if _HOLE_NAME_RE.match(node.id) or node.id == "z3":
                return True, f"forbidden_identifier:{node.id}"
        elif isinstance(node, ast.Import):
            for al in node.names:
                if al.name.split(".")[0] == "z3":
                    return True, "forbidden_import:z3"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "z3":
                return True, "forbidden_import:z3"
    return False, ""


# ==============================================================================
# Isolated `.venv_solvers` Real-Z3 Symbolic Sketch Execution Worker
# ==============================================================================

_Z3_SKETCH_WORKER = r"""
import ast, builtins, contextlib, io, json, sys, time, types
import z3

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re",
}

def _z3_abs(x):
    if isinstance(x, z3.ExprRef):
        return z3.If(x >= 0, x, -x)
    return builtins.abs(x)

def _z3_min(*args):
    vals = args[0] if len(args) == 1 else args
    vals = list(vals)
    if not vals:
        raise ValueError("min() arg is empty")
    cur = vals[0]
    for v in vals[1:]:
        if isinstance(cur, z3.ExprRef) or isinstance(v, z3.ExprRef):
            cur = z3.If(cur <= v, cur, v)
        else:
            cur = cur if cur <= v else v
    return cur

def _z3_max(*args):
    vals = args[0] if len(args) == 1 else args
    vals = list(vals)
    if not vals:
        raise ValueError("max() arg is empty")
    cur = vals[0]
    for v in vals[1:]:
        if isinstance(cur, z3.ExprRef) or isinstance(v, z3.ExprRef):
            cur = z3.If(cur >= v, cur, v)
        else:
            cur = cur if cur >= v else v
    return cur

def _z3_sum(iterable, start=0):
    acc = start
    for item in iterable:
        acc = acc + item
    return acc

def _z3_if(cond, then_fn, else_fn):
    if isinstance(cond, z3.BoolRef):
        a = then_fn()
        b = else_fn()
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
            out = [z3.If(cond, x, y) for x, y in zip(a, b)]
            return tuple(out) if isinstance(a, tuple) else out
        return z3.If(cond, a, b)
    return then_fn() if cond else else_fn()

def _lift_symbolic_ifexp(src):
    tree = ast.parse(src)
    class _IfExpLifter(ast.NodeTransformer):
        def visit_IfExp(self, node):
            self.generic_visit(node)
            return ast.Call(
                func=ast.Name(id="_z3_if", ctx=ast.Load()),
                args=[
                    node.test,
                    ast.Lambda(args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=node.body),
                    ast.Lambda(args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=node.orelse),
                ],
                keywords=[],
            )
    tree = _IfExpLifter().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)

def _make_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input",
        "breakpoint", "globals", "locals", "vars", "setattr", "delattr",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    safe["abs"] = _z3_abs
    safe["min"] = _z3_min
    safe["max"] = _z3_max
    safe["sum"] = _z3_sum

    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root == "concept_lib" and concept_mod is not None:
            return concept_mod
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe

def _build_eq_constraints(sym_out, exp_out):
    if isinstance(exp_out, bool):
        return None
    if isinstance(exp_out, int):
        if isinstance(sym_out, z3.ArithRef):
            return [sym_out == z3.IntVal(exp_out)]
        if isinstance(sym_out, int) and not isinstance(sym_out, bool):
            return [z3.BoolVal(sym_out == exp_out)]
        return None
    if isinstance(exp_out, (list, tuple)):
        if not isinstance(sym_out, (list, tuple)) or len(sym_out) != len(exp_out):
            return None
        cs = []
        for s_el, e_el in zip(sym_out, exp_out):
            sub = _build_eq_constraints(s_el, e_el)
            if sub is None:
                return None
            cs.extend(sub)
        return cs
    return None

def _input_complexity(inp):
    if isinstance(inp, int):
        return abs(inp)
    if isinstance(inp, (list, tuple)):
        return len(inp) * 10 + sum(_input_complexity(v) for v in inp)
    return 100

def _find_divisor_holes(src, hole_names):
    div_holes = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return div_holes
    for nd in ast.walk(tree):
        if isinstance(nd, ast.BinOp) and isinstance(nd.op, (ast.Mod, ast.FloorDiv)):
            if isinstance(nd.right, ast.Name) and nd.right.id in hole_names:
                div_holes.add(nd.right.id)
    return div_holes

def _verify_concrete_model(sketch_code, concept_lib_code, hole_values, cases, entrypoint):
    safe_b = _make_builtins(None)
    concept_mod = None
    if concept_lib_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": safe_b, "__name__": "concept_lib"}
        exec(compile(concept_lib_code, "<concept_lib>", "exec"), c_ns)
        for k, v in c_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        sys.modules["concept_lib"] = concept_mod
    ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__concrete_verify__", "_z3_if": _z3_if}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
        for k, v in vars(concept_mod).items():
            if not k.startswith("__"):
                ns[k] = v
    for k, v in hole_values.items():
        ns[k] = int(v)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(sketch_code, "<concrete>", "exec"), ns)
    fn = ns.get(entrypoint)
    if not callable(fn):
        return 0
    ok_cnt = 0
    for c in cases:
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = fn(json.loads(json.dumps(c["inp"])))
            if got == c["out"] and type(got) is not bool:
                ok_cnt += 1
        except Exception:
            pass
    return ok_cnt

def _main():
    t0 = time.perf_counter()
    payload = json.loads(sys.stdin.read())
    sketch_code = payload["sketch_code"]
    concept_lib_code = payload.get("concept_lib_code") or ""
    cases = payload["cases"]
    hole_names = payload["hole_names"]
    entrypoint = payload.get("entrypoint", "solve")
    solver_timeout_ms = int(payload.get("solver_timeout_ms", 1600))

    try:
        lifted_sketch = _lift_symbolic_ifexp(sketch_code)
        lifted_clib = _lift_symbolic_ifexp(concept_lib_code) if concept_lib_code.strip() else ""
    except Exception as exc:
        print(json.dumps({"ok": False, "status": "ERROR", "error": f"lift_error:{type(exc).__name__}:{str(exc)[:140]}"}))
        return

    z3_holes = {h: z3.Int(h) for h in hole_names}
    div_holes = _find_divisor_holes(sketch_code, set(hole_names))

    safe_b0 = _make_builtins(None)
    concept_mod = None
    if lifted_clib.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": safe_b0, "__name__": "concept_lib", "_z3_if": _z3_if}
        buf_c = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf_c), contextlib.redirect_stderr(buf_c):
                exec(compile(lifted_clib, "<concept_lib>", "exec"), c_ns)
        except Exception as exc:
            print(json.dumps({"ok": False, "status": "ERROR", "error": f"concept_lib_exec:{type(exc).__name__}:{str(exc)[:140]}"}))
            return
        for k, v in c_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        sys.modules["concept_lib"] = concept_mod

    ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__sketch__", "_z3_if": _z3_if}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
        for k, v in vars(concept_mod).items():
            if not k.startswith("__"):
                ns[k] = v
    for h, sym in z3_holes.items():
        ns[h] = sym

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(lifted_sketch, "<sketch>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "status": "ERROR", "error": f"sketch_load:{type(exc).__name__}:{str(exc)[:140]}"}))
        return

    fn = ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({"ok": False, "status": "ERROR", "error": f"missing_entrypoint:{entrypoint}"}))
        return

    # Sort examples by input magnitude so smallest-degree symbolic constraints come first
    indexed_cases = sorted(enumerate(cases), key=lambda pair: _input_complexity(pair[1]["inp"]))
    per_case_constraints = []
    for _, c in indexed_cases:
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                sym_out = fn(json.loads(json.dumps(c["inp"])))
        except Exception as exc:
            print(json.dumps({"ok": False, "status": "ERROR", "error": f"symbolic_eval:{type(exc).__name__}:{str(exc)[:140]}"}))
            return
        eqs = _build_eq_constraints(sym_out, c["out"])
        if eqs is None:
            print(json.dumps({"ok": False, "status": "ERROR", "error": "non_integer_or_shape_mismatch_output"}))
            return
        per_case_constraints.append(eqs)

    def _extract_model(mdl):
        out = {}
        for h in hole_names:
            val = mdl.eval(z3_holes[h], model_completion=True)
            if z3.is_int_value(val):
                out[h] = int(val.as_long())
            else:
                out[h] = 0
        return out

    # Pass 1: Direct full-suite Z3 SMT solve
    solver = z3.Solver()
    solver.set("timeout", solver_timeout_ms)
    for dh in div_holes:
        solver.add(z3_holes[dh] > 0)
    for eqs in per_case_constraints:
        for eq in eqs:
            solver.add(eq)

    chk = solver.check()
    if chk == z3.sat:
        hv = _extract_model(solver.model())
        v_ok = _verify_concrete_model(sketch_code, concept_lib_code, hv, cases, entrypoint)
        if v_ok == len(cases):
            print(json.dumps({
                "ok": True,
                "status": "SAT",
                "hole_values": hv,
                "visible_passed": v_ok,
                "visible_total": len(cases),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }))
            return
        # If subtle mod/sign edge differed, fall through to Pass 2 CEGIS
    elif chk == z3.unsat:
        print(json.dumps({
            "ok": False,
            "status": "UNSAT",
            "error": "z3_unsat_on_visible_examples",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }))
        return

    # Pass 2: Smallest-degree bounded-integer inner CEGIS (handles high-degree modular recurrences cleanly)
    sub_n = min(len(per_case_constraints), max(len(hole_names) + 2, 4))
    sub_solver = z3.Solver()
    sub_solver.set("timeout", max(400, solver_timeout_ms // 2))
    for h in hole_names:
        if h in div_holes:
            sub_solver.add(z3_holes[h] > 0, z3_holes[h] <= 65536)
        else:
            sub_solver.add(z3_holes[h] >= -1000, z3_holes[h] <= 1000)
    for eqs in per_case_constraints[:sub_n]:
        for eq in eqs:
            sub_solver.add(eq)

    for _ in range(4):
        if (time.perf_counter() - t0) > 2.4:
            break
        c2 = sub_solver.check()
        if c2 != z3.sat:
            break
        hv = _extract_model(sub_solver.model())
        v_ok = _verify_concrete_model(sketch_code, concept_lib_code, hv, cases, entrypoint)
        if v_ok == len(cases):
            print(json.dumps({
                "ok": True,
                "status": "SAT",
                "hole_values": hv,
                "visible_passed": v_ok,
                "visible_total": len(cases),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }))
            return
        # Block spurious small-subset model and retry
        sub_solver.add(z3.Or([z3_holes[h] != z3.IntVal(hv[h]) for h in hole_names]))

    print(json.dumps({
        "ok": False,
        "status": "TIMEOUT" if chk == z3.unknown else "UNSAT",
        "error": f"z3_failed_status:{chk}",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }))

_main()
"""


def solve_sketch_with_z3(
    executor: ToolExecutionProtocol,
    sketch_code: str,
    train_examples: Sequence[ExamplePair],
    *,
    concept_lib_code: str = "",
    entrypoint: str = "solve",
    timeout_sec: float = 3.0,
    max_memory_mb: int = 512,
) -> SketchSynthesisResult:
    """Fill `HOLE_0..K` in `sketch_code` using real Z3 in `.venv_solvers` strictly over visible `train_examples`.

    - Transparently passes through 0-hole concrete Python code (still AST-checked).
    - Enforces hard cap `num_holes <= min(8, max(1, len(train_examples) - 1))`.
    - Returns pure Python code with ZERO `HOLE_*` and ZERO `z3` imports, audited by `audit_rsi_candidate_ast`.
    """
    t0 = time.perf_counter()
    src = str(sketch_code or "").strip()
    max_holes = compute_max_holes(len(train_examples))
    if not src:
        return SketchSynthesisResult(
            ok=False,
            status="ERROR",
            concrete_code="",
            num_holes=0,
            max_holes_allowed=max_holes,
            error="empty_sketch",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    holes = find_sketch_holes(src)
    # 0-hole transparent pass-through
    if not holes:
        ok_ast, reason_ast = audit_rsi_candidate_ast(
            src, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
        )
        if not ok_ast:
            return SketchSynthesisResult(
                ok=False,
                status="AST_REJECTED",
                concrete_code="",
                num_holes=0,
                max_holes_allowed=max_holes,
                error=f"ast_shield:{reason_ast}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        return SketchSynthesisResult(
            ok=True,
            status="PASSTHROUGH",
            concrete_code=src,
            num_holes=0,
            hole_names=[],
            hole_values={},
            max_holes_allowed=max_holes,
            z3_used=False,
            visible_total=len(train_examples),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Hard cap against over-parameterized memorization sketches
    if len(holes) > max_holes:
        return SketchSynthesisResult(
            ok=False,
            status="TOO_MANY_HOLES",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            max_holes_allowed=max_holes,
            error=f"num_holes={len(holes)}>max_holes={max_holes}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Pre-audit sketch AST (replacing holes with dummy int 1) so unsafe sketches never enter Z3 worker!
    dummy_concrete = substitute_holes_in_ast(src, {h: 1 for h in holes})
    ok_pre, reason_pre = audit_rsi_candidate_ast(
        dummy_concrete, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
    )
    if not ok_pre:
        return SketchSynthesisResult(
            ok=False,
            status="AST_REJECTED",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            max_holes_allowed=max_holes,
            error=f"sketch_ast_shield:{reason_pre}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    cases = [{"inp": e.inp, "out": e.out} for e in train_examples]
    res = executor.execute_python_json(
        _Z3_SKETCH_WORKER,
        payload={
            "sketch_code": src,
            "concept_lib_code": concept_lib_code,
            "cases": cases,
            "hole_names": holes,
            "entrypoint": entrypoint,
            "solver_timeout_ms": int(min(2200, max(500, float(timeout_sec) * 650.0))),
        },
        policy=SandboxPolicy(
            timeout_sec=float(min(3.0, timeout_sec)),
            max_memory_mb=int(min(512, max_memory_mb)),
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=True,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res.timed_out:
        return SketchSynthesisResult(
            ok=False,
            status="TIMEOUT",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            max_holes_allowed=max_holes,
            z3_used=True,
            visible_total=len(cases),
            error="z3_subprocess_timeout",
            elapsed_ms=dt_ms,
        )
    if not res.ok or not res.parsed_json:
        return SketchSynthesisResult(
            ok=False,
            status="ERROR",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            max_holes_allowed=max_holes,
            z3_used=True,
            visible_total=len(cases),
            error=str(res.stderr or "z3_worker_error")[:180],
            elapsed_ms=dt_ms,
        )

    pj = dict(res.parsed_json)
    if not pj.get("ok"):
        return SketchSynthesisResult(
            ok=False,
            status=str(pj.get("status") or "UNSAT"),
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            max_holes_allowed=max_holes,
            z3_used=True,
            visible_total=len(cases),
            error=str(pj.get("error") or "z3_unsat")[:180],
            elapsed_ms=dt_ms,
        )

    hole_values = {str(k): int(v) for k, v in (pj.get("hole_values") or {}).items()}
    if set(hole_values.keys()) != set(holes):
        return SketchSynthesisResult(
            ok=False,
            status="ERROR",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            max_holes_allowed=max_holes,
            z3_used=True,
            error="incomplete_hole_assignment",
            elapsed_ms=dt_ms,
        )

    # Deterministically bake integer literals into AST -> 100% pure Python (0 HOLE, 0 z3)
    concrete = substitute_holes_in_ast(src, hole_values)
    bad_rem, bad_reason = _has_any_hole_or_z3(concrete)
    if bad_rem:
        return SketchSynthesisResult(
            ok=False,
            status="AST_REJECTED",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            hole_values=hole_values,
            max_holes_allowed=max_holes,
            z3_used=True,
            error=bad_reason,
            elapsed_ms=dt_ms,
        )

    ok_post, reason_post = audit_rsi_candidate_ast(
        concrete, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
    )
    if not ok_post:
        return SketchSynthesisResult(
            ok=False,
            status="AST_REJECTED",
            concrete_code="",
            num_holes=len(holes),
            hole_names=holes,
            hole_values=hole_values,
            max_holes_allowed=max_holes,
            z3_used=True,
            error=f"post_ast_shield:{reason_post}",
            elapsed_ms=dt_ms,
        )

    return SketchSynthesisResult(
        ok=True,
        status="SAT",
        concrete_code=concrete,
        num_holes=len(holes),
        hole_names=holes,
        hole_values=hole_values,
        max_holes_allowed=max_holes,
        z3_used=True,
        visible_passed=int(pj.get("visible_passed", len(cases))),
        visible_total=int(pj.get("visible_total", len(cases))),
        elapsed_ms=dt_ms,
    )


# ==============================================================================
# Deterministic AST Sketch Abstractor (`abstract_program_to_sketch`)
# ==============================================================================


def _signed_int_literal(node: ast.AST) -> int | None:
    """Extract integer value from `Constant(int)` or `UnaryOp(USub, Constant(int))` (excluding bool)."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return int(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -int(node.operand.value)
    return None


def _is_structural_constant(node: ast.AST, parent: ast.AST | None, val: int) -> bool:
    """Identify structural indices/sentinels (0, 1, parity mod 2, bit masks) that should NOT become holes."""
    # Subscript index like `s[0]`, `s[1]`, `s[1][2]`, `x[0]`
    if isinstance(parent, ast.Subscript) and parent.slice is node:
        return True
    if isinstance(parent, ast.Slice):
        return True
    # Comparison guards like `x % 2 == 0`, `m > 1`, `s[0] > 0`, `m == 1`
    if isinstance(parent, ast.Compare):
        return True
    # Parity test `x % 2` inside a Compare or If/IfExp test
    if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Mod) and parent.right is node and val == 2:
        return True
    # Bitwise ops `rem & 1`, `rem >>= 1`
    if isinstance(parent, (ast.BinOp, ast.AugAssign)) and isinstance(parent.op, (ast.BitAnd, ast.RShift, ast.LShift)):
        return True
    # Dict literal sentinel `{0: 1}`
    if isinstance(parent, ast.Dict):
        return True
    # `range(...)` / `enumerate(...)` start/step
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id in ("range", "enumerate"):
        return True
    # Default keyword args or 0/1 initializers (e.g. `total = 0`, `init_state = 0`, identity tuple `(1, 0, 0, 1)`)
    if val in (0, 1):
        return True
    return False


def abstract_program_to_sketch(
    code: str,
    train_examples: Sequence[ExamplePair],
    *,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    entrypoint: str = "solve",
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Deterministically abstract non-trivial integer constants into `HOLE_0..K` and verify exact Z3 restoration.

    Only returns `abstracted=True` if the resulting sketch has `1 <= num_holes <= max_holes` AND real Z3
    restores a 100% pure Python program matching all `train_examples`!
    """
    src = str(code or "").strip()
    max_holes = compute_max_holes(len(train_examples))
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "abstracted": False,
            "sketch_code": src,
            "num_holes": 0,
            "reason": f"syntax_error:{exc}",
            "z3_verification": None,
        }

    # Build parent map for structural context awareness
    parent_map: dict[ast.AST, ast.AST] = {}
    for par in ast.walk(tree):
        for ch in ast.iter_child_nodes(par):
            parent_map[ch] = par

    # Pass 1: Abstract non-trivial integer constants (`abs(val) >= 2`, excluding structural indices/guards/mod 2)
    def _build_abstracted_ast(allow_arith_one: bool) -> tuple[str, list[str], dict[str, int]]:
        clone = copy.deepcopy(tree)
        c_parent: dict[ast.AST, ast.AST] = {}
        for par in ast.walk(clone):
            for ch in ast.iter_child_nodes(par):
                c_parent[ch] = par

        hole_list: list[str] = []
        orig_vals: dict[str, int] = {}

        class _Abstractor(ast.NodeTransformer):
            def _maybe_hole(self, node: ast.AST) -> ast.AST | None:
                if len(hole_list) >= max_holes:
                    return None
                val = _signed_int_literal(node)
                if val is None:
                    return None
                par = c_parent.get(node)
                # Avoid double-visiting the inner Constant of a UnaryOp(USub, Constant)
                if isinstance(par, ast.UnaryOp) and isinstance(par.op, ast.USub):
                    return None
                if _is_structural_constant(node, par, val):
                    if not (
                        allow_arith_one
                        and val == 1
                        and isinstance(par, ast.BinOp)
                        and isinstance(par.op, (ast.Add, ast.Sub))
                    ):
                        return None
                h_name = f"HOLE_{len(hole_list)}"
                hole_list.append(h_name)
                orig_vals[h_name] = val
                return ast.copy_location(ast.Name(id=h_name, ctx=ast.Load()), node)

            def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
                rep = self._maybe_hole(node)
                if rep is not None:
                    return rep
                return self.generic_visit(node)

            def visit_Constant(self, node: ast.Constant) -> ast.AST:
                rep = self._maybe_hole(node)
                if rep is not None:
                    return rep
                return node

        new_tree = _Abstractor().visit(clone)
        ast.fix_missing_locations(new_tree)
        return ast.unparse(new_tree).strip() + "\n", hole_list, orig_vals

    sketch_code, hole_names, orig_vals = _build_abstracted_ast(allow_arith_one=False)
    if not hole_names:
        # Pass 2: if a program only has additive offset `1` (e.g. `(idx + 1) * val`), allow abstracting 1 additive offset
        sketch_code, hole_names, orig_vals = _build_abstracted_ast(allow_arith_one=True)

    if not hole_names:
        return {
            "abstracted": False,
            "sketch_code": src,
            "num_holes": 0,
            "hole_names": [],
            "original_values": {},
            "reason": "no_nontrivial_numeric_constants",
            "z3_verification": None,
        }

    # Verify via real Z3 in `.venv_solvers` that the sketch restores an exact visible-passing concrete program
    z3_res = solve_sketch_with_z3(
        executor,
        sketch_code,
        train_examples,
        concept_lib_code=concept_lib_code,
        entrypoint=entrypoint,
        timeout_sec=timeout_sec,
    )
    if not z3_res.ok or z3_res.status != "SAT":
        return {
            "abstracted": False,
            "sketch_code": src,
            "candidate_sketch_code": sketch_code,
            "num_holes": len(hole_names),
            "hole_names": hole_names,
            "original_values": orig_vals,
            "reason": f"z3_restore_failed:{z3_res.status}:{z3_res.error}",
            "z3_verification": z3_res.to_dict(),
        }

    return {
        "abstracted": True,
        "sketch_code": sketch_code,
        "restored_concrete_code": z3_res.concrete_code,
        "num_holes": len(hole_names),
        "hole_names": hole_names,
        "original_values": orig_vals,
        "restored_values": dict(z3_res.hole_values),
        "reason": "ok",
        "z3_verification": z3_res.to_dict(),
    }
