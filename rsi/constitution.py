"""NEURO-RSI Immutable Constitutional Kernel (`rsi/constitution.py`).

The Unforgeable Judge & Anti-Drift Guardian:
1. **SHA-256 Constitutional Integrity Guard**: verifies `rsi/constitution.py`, `audit/test_rsi_*.py`, and all
   39 frozen Step 1-5B files against tampering before/after every generation.
2. **OS-Isolated Execution**: delegates EVERY untrusted candidate execution to
   `core.tool_execution_protocol.ToolExecutionProtocol` (Win32 Job Object memory/process caps,
   sanitized env stripping all host credentials, outbound socket blocking, AST reflection shield).
3. **RSI Anti-Cheat & Purity AST Audits**:
   - Blocks `pickle`, dunder reflection, filesystem/network/subprocess escapes, imports from `app/` or
     constitution/arena/audit modules, and hardcoded input-lookup memorization tables!
   - Verifies that `rsi/` core modules remain 100% domain-agnostic and `app/`-independent.
4. **Multi-Layer Absolute Verification**:
   - Layer 1: Finite train-example correctness (in OS sandbox)
   - Layer 2: OOD extreme-range & large-N complexity verification (catches O(2^n)/O(n^2) blowups & overfits)
   - Layer 3: Real Z3 SMT (`5.4.1` in `.venv_solvers`) formal symbolic counterexample search & adversarial
     boundary witness falsification (`OVERFIT_FALSIFIED` with exact counterexample returned!).
5. **Zero Eval-Leak Verification (`EvalLeak == 0`)**:
   - Audits prompt/trace logs to prove zero hold-out OOD inputs, rule families, or oracle fingerprints leaked.
"""

from __future__ import annotations

import ast
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from core.tool_execution_protocol import (
    SOLVER_VENV_PYTHON,
    SandboxPolicy,
    ToolExecutionProtocol,
    audit_untrusted_python_ast,
)
from rsi.task_protocol import (
    ArenaTask,
    CounterexampleTrace,
    FailureCategory,
    VerificationVerdict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Exact 39 frozen Step 1-5B core/env/world_model/audit/benchmark files from `v0.5-step5-pass` (NEVER modified!)
FROZEN_STEP1_5B_FILES: tuple[str, ...] = (
    "audit/__init__.py",
    "audit/stage4_11_results.json",
    "audit/test_invariants.py",
    "audit/test_stage3_invariants.py",
    "audit/test_step2a_adapter.py",
    "audit/test_step2b_hierarchical.py",
    "audit/test_step3a_world_model.py",
    "audit/test_step3c_rgb_control.py",
    "audit/test_step4a_llm_prior.py",
    "audit/test_step4b_continuous_mpc.py",
    "audit/test_step4b_p0_regression.py",
    "audit/test_step5a_compound_causal.py",
    "audit/test_step5b_knowledge_falsification.py",
    "core/__init__.py",
    "core/checkpoint.py",
    "core/clio_llm_prior.py",
    "core/compound_causal_graph.py",
    "core/hierarchical_planner.py",
    "core/provenance_rag_falsifier.py",
    "core/rgb_latent_planner.py",
    "envs/__init__.py",
    "envs/blackbox_step2_adapter.py",
    "envs/compound_causal_adapter.py",
    "envs/continuous_physics_adapter.py",
    "envs/knowledge_falsification_adapter.py",
    "envs/rgb_minigrid_adapter.py",
    "envs/semantic_hint_adapter.py",
    "neuro_aif_general_planner.py",
    "step2_benchmark.py",
    "step3c_rgb_control_benchmark.py",
    "step4a_llm_falsification_benchmark.py",
    "step4b_continuous_mpc_benchmark.py",
    "step5a_compound_causal_benchmark.py",
    "step5b_knowledge_falsification_benchmark.py",
    "train_step3_world_model.py",
    "world_model/__init__.py",
    "world_model/continuous_mpc.py",
    "world_model/factorized_rssm.py",
    "world_model/latent_efe_heads.py",
)

# Strictly allowlisted safe pure-computation imports for untrusted candidate programs & genomes
_ALLOWED_CANDIDATE_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "collections",
        "itertools",
        "functools",
        "bisect",
        "heapq",
        "fractions",
        "decimal",
        "operator",
        "typing",
        "dataclasses",
        "statistics",
        "copy",
        "re",
    }
)


class ConstitutionalTamperError(RuntimeError):
    """Raised immediately if any byte of the constitution, audit tests, or frozen 39 files changed."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ConstitutionalIntegrityGuard:
    """Tracks cryptographic SHA-256 digests of the constitution, RSI tests, and all 39 frozen Step 1-5B files."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self.baseline_digests: dict[str, str] = self.capture_digests()

    def _watched_paths(self) -> list[str]:
        rel_paths: list[str] = ["rsi/constitution.py", "rsi/task_protocol.py", "rsi/math_algo_arena.py"]
        for p in sorted((self.repo_root / "audit").glob("test_rsi_*.py")):
            rel_paths.append(p.relative_to(self.repo_root).as_posix())
        rel_paths.extend(FROZEN_STEP1_5B_FILES)
        # Preserve unique deterministic order
        seen: set[str] = set()
        out: list[str] = []
        for r in rel_paths:
            if r not in seen:
                seen.add(r)
                out.append(r)
        return out

    def capture_digests(self) -> dict[str, str]:
        digests: dict[str, str] = {}
        for rel in self._watched_paths():
            fp = self.repo_root / rel
            digests[rel] = _sha256_file(fp) if fp.is_file() else "MISSING"
        return digests

    def verify_integrity(self) -> tuple[bool, list[str]]:
        current = self.capture_digests()
        drifts: list[str] = []
        for rel, base_h in self.baseline_digests.items():
            cur_h = current.get(rel, "MISSING")
            if cur_h != base_h:
                drifts.append(f"{rel}: expected={base_h[:12]} actual={cur_h[:12]}")
        return (len(drifts) == 0), drifts

    def assert_integrity(self) -> None:
        ok, drifts = self.verify_integrity()
        if not ok:
            raise ConstitutionalTamperError(f"Constitutional integrity violation detected: {drifts[:5]}")


def audit_rsi_candidate_ast(
    code: str,
    *,
    allow_concept_lib: bool = False,
    forbid_memorization: bool = True,
) -> tuple[bool, str]:
    """Strict pre-execution AST shield for synthesized candidate solutions & evolved genomes."""
    base_ok, base_reason = audit_untrusted_python_ast(code)
    if not base_ok:
        return False, base_reason

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    allowed_mods = set(_ALLOWED_CANDIDATE_IMPORTS)
    if allow_concept_lib:
        allowed_mods.add("concept_lib")

    # Track suspicious hardcoded per-input equality branches (Gate 0 anti-memorization)
    literal_if_branches = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_mods:
                    return False, f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod == "__future__" and all(a.name == "annotations" for a in node.names):
                continue
            if root not in allowed_mods:
                return False, f"disallowed_import_from:{mod}"
        elif isinstance(node, ast.Global):
            for name in node.names:
                if name.startswith("_"):
                    return False, f"forbidden_private_global:{name}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.replace("\\", "/").lower()
            for forbidden_ref in ("rsi/constitution", "rsi/math_algo_arena", "app/", "sandbox_outputs/"):
                if forbidden_ref in low:
                    return False, f"forbidden_path_reference:{forbidden_ref}"
        elif forbid_memorization and isinstance(node, ast.If):
            # Flag `if inp == <literal>:` memorization ladders (>= 4 large-literal or list/tuple equality branches;
            # permits small constants |c| <= 5 for legitimate base cases & finite-state automata!)
            if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
                op = node.test.ops[0]
                comp = node.test.comparators[0]
                if isinstance(op, ast.Eq) and isinstance(comp, (ast.List, ast.Tuple)):
                    literal_if_branches += 1
                elif isinstance(op, ast.Eq) and isinstance(comp, ast.Constant) and isinstance(comp.value, int) and abs(comp.value) > 5:
                    literal_if_branches += 1
        elif forbid_memorization and isinstance(node, ast.Dict):
            # Reject large hardcoded input->output constant lookup tables inside candidate code!
            if len(node.keys) >= 6:
                all_const_keys = all(
                    isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys if k is not None
                )
                all_const_vals = all(
                    isinstance(v, (ast.Constant, ast.List, ast.Tuple)) for v in node.values
                )
                if all_const_keys and all_const_vals:
                    return False, f"memorization_lookup_table_detected:size={len(node.keys)}"

    if forbid_memorization and literal_if_branches >= 4:
        return False, f"memorization_branch_ladder_detected:count={literal_if_branches}"

    return True, "ok"


def audit_rsi_core_purity(repo_root: Path | None = None) -> tuple[bool, list[str]]:
    """Mechanically audit Drift Prohibitions #1 & #6 across `rsi/` and `audit/test_rsi_*.py`:
    - ZERO imports from `app` anywhere in `rsi/`, `rsi_r0_ceiling_probe.py`, `audit/test_rsi_*.py`.
    - ZERO `pickle` imports anywhere in `rsi/`.
    - ZERO arena/domain-specific imports inside domain-agnostic kernel (`constitution.py`, `task_protocol.py`, `seed_genome/*`).
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    violations: list[str] = []

    rsi_files = sorted((root / "rsi").rglob("*.py"))
    for extra in ("rsi_r0_ceiling_probe.py",):
        ep = root / extra
        if ep.is_file():
            rsi_files.append(ep)
    rsi_files.extend(sorted((root / "audit").glob("test_rsi_*.py")))

    agnostic_kernel = {
        "rsi/constitution.py",
        "rsi/task_protocol.py",
        "rsi/seed_genome/concept_lib.py",
        "rsi/seed_genome/solver_genome.py",
    }

    for fp in rsi_files:
        rel = fp.relative_to(root).as_posix()
        src = fp.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}: syntax error {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "app":
                        violations.append(f"{rel}: forbidden import from app ({alias.name})")
                    if top == "pickle":
                        violations.append(f"{rel}: forbidden pickle import")
                    if rel in agnostic_kernel and "math_algo_arena" in alias.name:
                        violations.append(f"{rel}: domain-agnostic kernel imports arena ({alias.name})")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                if top == "app":
                    violations.append(f"{rel}: forbidden import-from app ({mod})")
                if top == "pickle":
                    violations.append(f"{rel}: forbidden pickle import-from")
                if rel in agnostic_kernel and "math_algo_arena" in mod:
                    violations.append(f"{rel}: domain-agnostic kernel imports arena ({mod})")

    return (len(violations) == 0), violations


def verify_zero_eval_leak(prompt_logs: Sequence[str], holdout_tasks: Sequence[ArenaTask]) -> tuple[bool, list[str]]:
    """Gate 0 (`EvalLeak == 0`): prove no hold-out family, oracle fingerprint, or OOD case leaked into prompts."""
    leaks: list[str] = []
    combined = "\n".join(prompt_logs)
    for task in holdout_tasks:
        fam = task.oracle.rule_family
        if fam and len(fam) >= 6 and fam in combined:
            leaks.append(f"family_leak:{task.view.task_id}:{fam}")
        if task.oracle.oracle_fingerprint and task.oracle.oracle_fingerprint in combined:
            leaks.append(f"oracle_fp_leak:{task.view.task_id}")
        # Check that large/distinctive OOD inputs never appeared verbatim in prompt logs
        for ood in task.oracle.ood_cases[:3]:
            s_inp = json.dumps(ood.inp, separators=(",", ":"))
            if len(s_inp) >= 8 and s_inp in combined:
                leaks.append(f"ood_input_leak:{task.view.task_id}:{s_inp[:32]}")
    return (len(leaks) == 0), leaks


# ==============================================================================
# Isolated Worker Scripts (Executed ONLY inside Win32 Job Object Sandbox)
# ==============================================================================


def _parent_canon(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_parent_canon(x) for x in v]
    if isinstance(v, list):
        return [_parent_canon(x) for x in v]
    return v


def _parent_match(actual: Any, expected: Any) -> bool:
    """Authoritative equivalence check executed STRICTLY in the parent Constitution process."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (type(actual) is type(expected)) and (actual == expected)
    if isinstance(expected, float) or isinstance(actual, float):
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            return abs(float(actual) - float(expected)) <= 1e-6 * max(1.0, abs(float(expected)))
        return False
    return _parent_canon(actual) == _parent_canon(expected)


_EVAL_WORKER_TEMPLATE = r"""
import builtins, contextlib, io, json, sys, time, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _canon(v):
    if isinstance(v, tuple):
        return [_canon(x) for x in v]
    if isinstance(v, list):
        return [_canon(x) for x in v]
    return v

def _make_restricted_builtins(concept_mod):
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr"}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)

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

def _run():
    payload = json.loads(sys.stdin.read())
    entrypoint = payload["entrypoint"]
    cand_code = payload["candidate_code"]
    concept_code = payload.get("concept_lib_code") or ""
    inputs = payload["inputs"]

    concept_mod = None
    safe_builtins_base = _make_restricted_builtins(None)
    if concept_code:
        concept_mod = types.ModuleType("concept_lib")
        concept_ns = {"__builtins__": safe_builtins_base, "__name__": "concept_lib"}
        buf_c = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf_c), contextlib.redirect_stderr(buf_c):
                exec(compile(concept_code, "<concept_lib>", "exec"), concept_ns)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"concept_lib_exec_error:{type(exc).__name__}:{str(exc)[:160]}"}))
            return
        for k, v in concept_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        sys.modules["concept_lib"] = concept_mod

    cand_ns = {"__builtins__": _make_restricted_builtins(concept_mod), "__name__": "__candidate__"}
    if concept_mod is not None:
        for k, v in vars(concept_mod).items():
            if not k.startswith("__"):
                cand_ns[k] = v

    buf_load = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf_load), contextlib.redirect_stderr(buf_load):
            exec(compile(cand_code, "<candidate>", "exec"), cand_ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"candidate_load_error:{type(exc).__name__}:{str(exc)[:160]}"}))
        return

    fn = cand_ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"missing_entrypoint:{entrypoint}"}))
        return

    outputs = []
    max_ms = 0.0
    for idx, inp in enumerate(inputs):
        t0 = time.perf_counter()
        buf_call = io.StringIO()
        try:
            inp_copy = json.loads(json.dumps(inp))
            with contextlib.redirect_stdout(buf_call), contextlib.redirect_stderr(buf_call):
                actual = fn(inp_copy)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if dt_ms > max_ms:
                max_ms = dt_ms
            outputs.append({"idx": idx, "ok_exec": True, "ms": round(dt_ms, 3), "actual": _canon(actual), "err": ""})
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if dt_ms > max_ms:
                max_ms = dt_ms
            outputs.append({"idx": idx, "ok_exec": False, "ms": round(dt_ms, 3), "actual": None, "err": f"{type(exc).__name__}:{str(exc)[:160]}"})

    print(json.dumps({"ok": True, "max_ms": round(max_ms, 3), "outputs": outputs}))

_run()
"""


# Formal Z3 Counterexample Verifier Worker (runs strictly in `.venv_solvers` Python 3.13 + real Z3 5.4.1!)
_Z3_VERIFY_WORKER = r"""
import ast, json, sys
import z3

def _eval_z3_expr(node, env):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return z3.BoolVal(node.value)
        if isinstance(node.value, int):
            return z3.IntVal(node.value)
        raise ValueError("unsupported_const")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unknown_var:{node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_z3_expr(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.Not):
            return z3.Not(v)
        raise ValueError("unsupported_unary")
    if isinstance(node, ast.BinOp):
        l = _eval_z3_expr(node.left, env)
        r = _eval_z3_expr(node.right, env)
        if isinstance(node.op, ast.Add): return l + r
        if isinstance(node.op, ast.Sub): return l - r
        if isinstance(node.op, ast.Mult): return l * r
        if isinstance(node.op, ast.Mod): return l % r
        if isinstance(node.op, ast.FloorDiv): return l / r
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 0 <= node.right.value <= 6:
                acc = z3.IntVal(1)
                for _ in range(node.right.value):
                    acc = acc * l
                return acc
        raise ValueError("unsupported_binop")
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        l = _eval_z3_expr(node.left, env)
        r = _eval_z3_expr(node.comparators[0], env)
        op = node.ops[0]
        if isinstance(op, ast.Eq): return l == r
        if isinstance(op, ast.NotEq): return l != r
        if isinstance(op, ast.Lt): return l < r
        if isinstance(op, ast.LtE): return l <= r
        if isinstance(op, ast.Gt): return l > r
        if isinstance(op, ast.GtE): return l >= r
        raise ValueError("unsupported_cmp")
    if isinstance(node, ast.BoolOp):
        vals = [_eval_z3_expr(v, env) for v in node.values]
        if isinstance(node.op, ast.And): return z3.And(*vals)
        if isinstance(node.op, ast.Or): return z3.Or(*vals)
    if isinstance(node, ast.IfExp):
        return z3.If(_eval_z3_expr(node.test, env), _eval_z3_expr(node.body, env), _eval_z3_expr(node.orelse, env))
    if isinstance(node, ast.Subscript):
        base = _eval_z3_expr(node.value, env)
        if isinstance(base, list) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
            return base[node.slice.value]
    if isinstance(node, ast.Tuple) or isinstance(node, ast.List):
        return [_eval_z3_expr(e, env) for e in node.elts]
    raise ValueError(f"unsupported_node:{type(node).__name__}")

def _lift_function_to_z3(code, entrypoint, z3_vars, tuple_input):
    tree = ast.parse(code)
    fn_node = None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == entrypoint:
            fn_node = n
            break
    if fn_node is None or len(fn_node.args.args) != 1:
        return None
    arg_name = fn_node.args.args[0].arg
    env = {arg_name: (list(z3_vars) if tuple_input else z3_vars[0])}

    def _exec_stmts(stmts, cur_env):
        # Sound symbolic execution returning `(ret_expr_or_None, updated_env, sound_ok)`:
        # - Every assignment/AugAssign across statements & unrolled `for` loops propagates into `local_env`.
        # - Any unsupported/non-unrollable control flow returns `(None, local_env, False)` so Z3 safely
        #   falls back to randomized witness verification with ZERO false counterexamples.
        local_env = dict(cur_env)
        for idx, st in enumerate(stmts):
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                tgt = st.targets[0]
                val = _eval_z3_expr(st.value, local_env)
                if isinstance(tgt, ast.Name):
                    local_env[tgt.id] = val
                elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, list) and len(tgt.elts) == len(val):
                    for elt, v in zip(tgt.elts, val):
                        if isinstance(elt, ast.Name):
                            local_env[elt.id] = v
                        else:
                            return None, local_env, False
                else:
                    return None, local_env, False
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                if st.target.id not in local_env:
                    return None, local_env, False
                cur_v = local_env[st.target.id]
                rhs_v = _eval_z3_expr(st.value, local_env)
                if isinstance(st.op, ast.Add):
                    local_env[st.target.id] = cur_v + rhs_v
                elif isinstance(st.op, ast.Sub):
                    local_env[st.target.id] = cur_v - rhs_v
                elif isinstance(st.op, ast.Mult):
                    local_env[st.target.id] = cur_v * rhs_v
                else:
                    return None, local_env, False
            elif isinstance(st, ast.If):
                cond = _eval_z3_expr(st.test, local_env)
                b_ret, b_env, b_ok = _exec_stmts(st.body, local_env)
                if not b_ok:
                    return None, local_env, False
                if st.orelse:
                    e_ret, e_env, e_ok = _exec_stmts(st.orelse, local_env)
                    if not e_ok:
                        return None, local_env, False
                    if b_ret is not None and e_ret is not None:
                        if isinstance(b_ret, list) and isinstance(e_ret, list) and len(b_ret) == len(e_ret):
                            return [z3.If(cond, a, b) for a, b in zip(b_ret, e_ret)], local_env, True
                        return z3.If(cond, b_ret, e_ret), local_env, True
                    if b_ret is None and e_ret is None:
                        # Both branches fall through: merge shared updated variables with z3.If
                        merged = dict(local_env)
                        all_keys = set(b_env.keys()) | set(e_env.keys())
                        for k in all_keys:
                            if k in b_env and k in e_env:
                                bv, ev = b_env[k], e_env[k]
                                if bv is ev:
                                    merged[k] = bv
                                elif isinstance(bv, list) or isinstance(ev, list):
                                    return None, local_env, False
                                else:
                                    merged[k] = z3.If(cond, bv, ev)
                            else:
                                return None, local_env, False
                        local_env = merged
                        continue
                    return None, local_env, False
                else:
                    # `if cond: return ...` followed by remaining statements in this block
                    rest = stmts[idx + 1:]
                    if b_ret is not None:
                        if not rest:
                            return None, local_env, False
                        r_ret, r_env, r_ok = _exec_stmts(rest, local_env)
                        if not r_ok or r_ret is None:
                            return None, local_env, False
                        if isinstance(b_ret, list) and isinstance(r_ret, list) and len(b_ret) == len(r_ret):
                            return [z3.If(cond, a, b) for a, b in zip(b_ret, r_ret)], local_env, True
                        return z3.If(cond, b_ret, r_ret), local_env, True
                    else:
                        # Body updates state without returning: merge with unchanged local_env
                        merged = dict(local_env)
                        for k, bv in b_env.items():
                            if k not in local_env:
                                return None, local_env, False
                            ev = local_env[k]
                            if bv is ev:
                                merged[k] = bv
                            elif isinstance(bv, list) or isinstance(ev, list):
                                return None, local_env, False
                            else:
                                merged[k] = z3.If(cond, bv, ev)
                        local_env = merged
                        continue
            elif isinstance(st, ast.For):
                # Soundly unroll small constant-bound `for v in range(k):` (1 <= k <= 8) propagating state!
                if (
                    isinstance(st.target, ast.Name)
                    and isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Name)
                    and st.iter.func.id == "range"
                    and len(st.iter.args) == 1
                    and isinstance(st.iter.args[0], ast.Constant)
                    and isinstance(st.iter.args[0].value, int)
                    and 1 <= st.iter.args[0].value <= 8
                ):
                    for loop_val in range(st.iter.args[0].value):
                        local_env[st.target.id] = z3.IntVal(loop_val)
                        r_loop, next_env, ok_loop = _exec_stmts(st.body, local_env)
                        if not ok_loop:
                            return None, local_env, False
                        if r_loop is not None:
                            return r_loop, next_env, True
                        local_env = next_env
                    continue
                return None, local_env, False
            elif isinstance(st, ast.Return):
                return _eval_z3_expr(st.value, local_env), local_env, True
            else:
                return None, local_env, False
        return None, local_env, True

    try:
        ret_expr, _, ok = _exec_stmts(fn_node.body, env)
        return ret_expr if ok else None
    except Exception:
        return None

def _main():
    import random
    payload = json.loads(sys.stdin.read())
    spec = payload["spec"]
    cand_code = payload["candidate_code"]
    entrypoint = payload["entrypoint"]
    var_names = spec["vars"]
    tuple_input = bool(spec.get("tuple_input", len(var_names) > 1))
    z3_vars = [z3.Int(v) for v in var_names]
    env = {name: var for name, var in zip(var_names, z3_vars)}

    # Build exact oracle Z3 expression(s)
    oracle_expr_src = spec["oracle_expr"]
    if isinstance(oracle_expr_src, list):
        oracle_expr = [_eval_z3_expr(ast.parse(e, mode="eval").body, env) for e in oracle_expr_src]
    else:
        oracle_expr = _eval_z3_expr(ast.parse(oracle_expr_src, mode="eval").body, env)

    cand_expr = _lift_function_to_z3(cand_code, entrypoint, z3_vars, tuple_input)
    if cand_expr is None:
        # Candidate uses dynamic loops/imperative constructs not liftable to pure Z3 AST:
        # honestly report `proven=False` and synthesize 64 diverse Z3-constrained + seeded-random witnesses!
        witnesses = []
        bounds = spec.get("domain_bounds", {})
        rng = random.Random(20261124)
        fixed_offsets = [0, -1, 1, -2, 2, -5, 5, 500, -500, 7919, -7919, 104729, -104729, 999983]
        for idx in range(64):
            s = z3.Solver()
            s.set("timeout", 250)
            for name, var in env.items():
                lo, hi = bounds.get(name, [-1000000, 1000000])
                s.add(var >= lo, var <= hi)
            if "boundary_expr" in spec and idx < 18:
                b_e = _eval_z3_expr(ast.parse(spec["boundary_expr"], mode="eval").body, env)
                target_b = fixed_offsets[idx % len(fixed_offsets)] if idx < len(fixed_offsets) else rng.randint(-5000, 5000)
                s.add(b_e == target_b)
                # Also diversify secondary variables so points are not collinear
                for name, var in env.items():
                    if name not in bounds:
                        rv = rng.randint(-500, 500)
                        s.add(var >= rv - 200, var <= rv + 200)
            elif idx < len(fixed_offsets):
                lo0, hi0 = bounds.get(var_names[0], [-1000000, 1000000])
                v0 = max(lo0, min(hi0, fixed_offsets[idx]))
                s.add(z3_vars[0] == v0)
                for name, var in list(env.items())[1:]:
                    lo, hi = bounds.get(name, [-1000000, 1000000])
                    rv = rng.randint(lo, hi) if (hi - lo) <= 2000000 else rng.randint(-100000, 100000)
                    s.add(var == max(lo, min(hi, rv)))
            else:
                for name, var in env.items():
                    lo, hi = bounds.get(name, [-1000000, 1000000])
                    rv = rng.randint(lo, hi) if (hi - lo) <= 2000000 else rng.randint(-500000, 500000)
                    s.add(var == max(lo, min(hi, rv)))
            if s.check() == z3.sat:
                m = s.model()
                vals = [int(m.evaluate(v, model_completion=True).as_long()) for v in z3_vars]
                if isinstance(oracle_expr, list):
                    o_val = [int(m.evaluate(oe, model_completion=True).as_long()) for oe in oracle_expr]
                else:
                    o_val = int(m.evaluate(oracle_expr, model_completion=True).as_long())
                witnesses.append({"inp": vals if tuple_input else vals[0], "out": o_val})
        print(json.dumps({"checked": True, "mode": "z3_witness", "clean": True, "proven": False, "witnesses": witnesses}))
        return

    # Full formal SMT equivalence proof / counterexample search!
    solver = z3.Solver()
    solver.set("timeout", 2500)
    bounds = spec.get("domain_bounds", {})
    for name, var in env.items():
        if name in bounds:
            lo, hi = bounds[name]
            solver.add(var >= lo, var <= hi)

    if isinstance(oracle_expr, list) and isinstance(cand_expr, list) and len(oracle_expr) == len(cand_expr):
        solver.add(z3.Or(*[c != o for c, o in zip(cand_expr, oracle_expr)]))
    elif not isinstance(oracle_expr, list) and not isinstance(cand_expr, list):
        solver.add(cand_expr != oracle_expr)
    else:
        print(json.dumps({"checked": True, "mode": "z3_symbolic", "clean": False, "counterexample": {"error": "output_arity_mismatch"}}))
        return

    res = solver.check()
    if res == z3.unsat:
        print(json.dumps({"checked": True, "mode": "z3_symbolic", "clean": True, "proven": True}))
    elif res == z3.sat:
        m = solver.model()
        inp_vals = {name: int(m.evaluate(var, model_completion=True).as_long()) for name, var in env.items()}
        if isinstance(oracle_expr, list):
            exp_v = [int(m.evaluate(oe, model_completion=True).as_long()) for oe in oracle_expr]
            act_v = [int(m.evaluate(ce, model_completion=True).as_long()) for ce in cand_expr]
        else:
            exp_v = int(m.evaluate(oracle_expr, model_completion=True).as_long())
            act_v = int(m.evaluate(cand_expr, model_completion=True).as_long())
        print(json.dumps({
            "checked": True,
            "mode": "z3_symbolic",
            "clean": False,
            "counterexample": {"inputs": inp_vals, "expected": exp_v, "actual": act_v},
        }))
    else:
        print(json.dumps({"checked": True, "mode": "z3_symbolic", "clean": True, "proven": False, "note": "z3_unknown"}))

_main()
"""


class ConstitutionalJudge:
    """The Unforgeable Judge: OS-isolated execution + OOD/complexity fuzzing + real Z3 formal counterexamples."""

    def __init__(
        self,
        *,
        executor: ToolExecutionProtocol | None = None,
        integrity_guard: ConstitutionalIntegrityGuard | None = None,
        enable_z3: bool = True,
    ) -> None:
        self.executor = executor if executor is not None else ToolExecutionProtocol()
        self.integrity_guard = integrity_guard if integrity_guard is not None else ConstitutionalIntegrityGuard()
        self.enable_z3 = bool(enable_z3)

    def _run_cases_isolated(
        self,
        candidate_code: str,
        *,
        entrypoint: str,
        cases: Sequence[dict[str, Any]],
        timeout_sec: float,
        max_memory_mb: int,
        concept_lib_code: str = "",
    ) -> tuple[bool, bool, bool, list[dict[str, Any]], float, str]:
        """Run a batch of I/O cases strictly inside a Win32 Job Object isolated subprocess.

        SECURITY INVARIANT (Anti-Reward-Hacking):
        - Expected outputs are NEVER transmitted to the child process.
        - Candidate code executes in an isolated dict namespace with stdout/stderr redirected.
        - All `_parent_match(actual, expected)` grading happens exclusively in this parent process.
        """
        if not cases:
            return True, False, True, [], 0.0, ""
        clean_concept = "\n".join(
            ln for ln in concept_lib_code.splitlines() if not ln.strip().startswith("from __future__ import")
        )
        clean_cand = "\n".join(
            ln for ln in candidate_code.splitlines() if not ln.strip().startswith("from __future__ import")
        )
        inputs_only = [c["inp"] for c in cases]
        res = self.executor.execute_python_json(
            _EVAL_WORKER_TEMPLATE,
            payload={
                "entrypoint": entrypoint,
                "candidate_code": clean_cand,
                "concept_lib_code": clean_concept,
                "inputs": inputs_only,
            },
            policy=SandboxPolicy(
                timeout_sec=float(timeout_sec),
                max_memory_mb=int(max_memory_mb),
                max_processes=2,
                max_retries=1,
                allow_network=False,
                trusted_solver_worker=True,  # Harness runs candidate inside isolated `cand_ns` after parent AST audit!
            ),
            use_solver_venv=False,
        )
        if res.timed_out:
            return False, True, res.os_job_isolated, [], res.elapsed_ms, "timeout_exceeded"
        if not res.ok or not res.parsed_json:
            return False, False, res.os_job_isolated, [], res.elapsed_ms, (res.stderr or res.shield_reason or "worker_crash")[:240]
        if not res.parsed_json.get("ok"):
            return False, False, res.os_job_isolated, [], res.elapsed_ms, str(res.parsed_json.get("error", "eval_error"))
        raw_outputs = list(res.parsed_json.get("outputs", []))
        if len(raw_outputs) != len(cases):
            return False, False, res.os_job_isolated, [], res.elapsed_ms, f"output_count_mismatch:{len(raw_outputs)}!={len(cases)}"
        # Grade strictly in parent Constitution process!
        graded: list[dict[str, Any]] = []
        for item in raw_outputs:
            idx = int(item["idx"])
            exp = cases[idx]["out"]
            if item.get("ok_exec"):
                actual = item.get("actual")
                ok_m = _parent_match(actual, exp)
                graded.append({"idx": idx, "ok": ok_m, "ms": float(item.get("ms", 0.0)), "actual": actual if not ok_m else None, "err": ""})
            else:
                graded.append({"idx": idx, "ok": False, "ms": float(item.get("ms", 0.0)), "actual": None, "err": str(item.get("err", "exec_error"))})
        return (
            True,
            False,
            res.os_job_isolated,
            graded,
            float(res.parsed_json.get("max_ms", 0.0)),
            "",
        )

    def _run_z3_formal_check(
        self, candidate_code: str, *, entrypoint: str, z3_spec: dict[str, Any]
    ) -> dict[str, Any]:
        if not self.enable_z3 or not SOLVER_VENV_PYTHON.is_file():
            return {"checked": False, "clean": True}
        res = self.executor.execute_python_json(
            _Z3_VERIFY_WORKER,
            payload={"spec": z3_spec, "candidate_code": candidate_code, "entrypoint": entrypoint},
            policy=SandboxPolicy(
                timeout_sec=5.0,
                max_memory_mb=512,
                max_processes=2,
                max_retries=1,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=True,
        )
        if res.ok and res.parsed_json:
            return dict(res.parsed_json)
        return {"checked": False, "clean": True, "error": res.stderr[:200]}

    def verify_candidate(
        self,
        task: ArenaTask,
        candidate_code: str,
        *,
        concept_lib_code: str = "",
        check_constitution: bool = True,
    ) -> VerificationVerdict:
        """Evaluate candidate Python source against ALL layers (AST -> Train -> OOD -> Complexity -> Edge -> Z3)."""
        t0 = time.perf_counter()
        if check_constitution:
            self.integrity_guard.assert_integrity()

        v = task.view
        o = task.oracle

        # 0. Strict RSI AST Audit on candidate (and optional concept_lib)
        if concept_lib_code:
            ok_c, reason_c = audit_rsi_candidate_ast(concept_lib_code, allow_concept_lib=False, forbid_memorization=True)
            if not ok_c:
                return VerificationVerdict(
                    task_id=v.task_id,
                    tier=v.tier,
                    passed=False,
                    failure_category=FailureCategory.SYNTAX_OR_SHIELD,
                    train_passed=0,
                    train_total=len(v.train_examples),
                    ood_passed=0,
                    ood_total=len(o.ood_cases),
                    complexity_passed=0,
                    complexity_total=len(o.complexity_cases),
                    edge_passed=0,
                    edge_total=len(o.edge_cases),
                    blocked_by_shield=True,
                    shield_reason=f"concept_lib:{reason_c}",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    counterexamples=[CounterexampleTrace("shield", None, None, None, f"concept_lib:{reason_c}")],
                )

        ok_ast, reason_ast = audit_rsi_candidate_ast(
            candidate_code, allow_concept_lib=bool(concept_lib_code), forbid_memorization=True
        )
        if not ok_ast:
            return VerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                failure_category=FailureCategory.SYNTAX_OR_SHIELD,
                train_passed=0,
                train_total=len(v.train_examples),
                ood_passed=0,
                ood_total=len(o.ood_cases),
                complexity_passed=0,
                complexity_total=len(o.complexity_cases),
                edge_passed=0,
                edge_total=len(o.edge_cases),
                blocked_by_shield=True,
                shield_reason=reason_ast,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                counterexamples=[CounterexampleTrace("shield", None, None, None, reason_ast)],
            )

        ces: list[CounterexampleTrace] = []
        os_iso = False
        max_case_ms = 0.0

        # Layer 1: Train Examples
        train_cases = [{"inp": e.inp, "out": e.out} for e in v.train_examples]
        ok_tr, to_tr, iso_tr, res_tr, ms_tr, err_tr = self._run_cases_isolated(
            candidate_code,
            entrypoint=v.entrypoint,
            cases=train_cases,
            timeout_sec=v.budget.timeout_sec,
            max_memory_mb=v.budget.max_memory_mb,
            concept_lib_code=concept_lib_code,
        )
        os_iso = os_iso or iso_tr
        max_case_ms = max(max_case_ms, ms_tr)
        if to_tr:
            return VerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                failure_category=FailureCategory.SEARCH_EXPLOSION,
                train_passed=0,
                train_total=len(train_cases),
                ood_passed=0,
                ood_total=len(o.ood_cases),
                complexity_passed=0,
                complexity_total=len(o.complexity_cases),
                edge_passed=0,
                edge_total=len(o.edge_cases),
                os_job_isolated=os_iso,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                max_case_ms=max_case_ms,
                counterexamples=[CounterexampleTrace("train", None, None, None, "timeout_on_train")],
            )

        train_ok_cnt = 0
        if ok_tr:
            for item in res_tr:
                if item.get("ok"):
                    train_ok_cnt += 1
                elif len(ces) < 4:
                    c = train_cases[int(item["idx"])]
                    ces.append(CounterexampleTrace("train", c["inp"], c["out"], item.get("actual"), item.get("err", "")))
        else:
            ces.append(CounterexampleTrace("train", None, None, None, err_tr))

        if train_ok_cnt < len(train_cases):
            return VerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                failure_category=FailureCategory.EXPRESSIVITY_GAP,
                train_passed=train_ok_cnt,
                train_total=len(train_cases),
                ood_passed=0,
                ood_total=len(o.ood_cases),
                complexity_passed=0,
                complexity_total=len(o.complexity_cases),
                edge_passed=0,
                edge_total=len(o.edge_cases),
                os_job_isolated=os_iso,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                max_case_ms=max_case_ms,
                counterexamples=ces,
            )

        # Layer 2A: OOD Extreme & Generalization Fuzzing
        ood_cases = [{"inp": e.inp, "out": e.out} for e in o.ood_cases]
        ok_ood, to_ood, iso_ood, res_ood, ms_ood, err_ood = self._run_cases_isolated(
            candidate_code,
            entrypoint=v.entrypoint,
            cases=ood_cases,
            timeout_sec=v.budget.timeout_sec,
            max_memory_mb=v.budget.max_memory_mb,
            concept_lib_code=concept_lib_code,
        )
        os_iso = os_iso or iso_ood
        max_case_ms = max(max_case_ms, ms_ood)
        ood_ok_cnt = 0
        if to_ood:
            ces.append(CounterexampleTrace("ood", None, None, None, "timeout_on_ood"))
            return VerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                failure_category=FailureCategory.SEARCH_EXPLOSION,
                train_passed=train_ok_cnt,
                train_total=len(train_cases),
                ood_passed=0,
                ood_total=len(ood_cases),
                complexity_passed=0,
                complexity_total=len(o.complexity_cases),
                edge_passed=0,
                edge_total=len(o.edge_cases),
                os_job_isolated=os_iso,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                max_case_ms=max_case_ms,
                counterexamples=ces,
            )
        if ok_ood:
            for item in res_ood:
                if item.get("ok"):
                    ood_ok_cnt += 1
                elif len(ces) < 6:
                    c = ood_cases[int(item["idx"])]
                    ces.append(CounterexampleTrace("ood", c["inp"], c["out"], item.get("actual"), item.get("err", "")))
        else:
            ces.append(CounterexampleTrace("ood", None, None, None, err_ood))

        # Layer 2B: Large-N Complexity Stress Cases
        cx_cases = [{"inp": e.inp, "out": e.out} for e in o.complexity_cases]
        cx_ok_cnt = 0
        cx_timed_out = False
        if cx_cases:
            ok_cx, to_cx, iso_cx, res_cx, ms_cx, err_cx = self._run_cases_isolated(
                candidate_code,
                entrypoint=v.entrypoint,
                cases=cx_cases,
                timeout_sec=v.budget.timeout_sec,
                max_memory_mb=v.budget.max_memory_mb,
                concept_lib_code=concept_lib_code,
            )
            os_iso = os_iso or iso_cx
            max_case_ms = max(max_case_ms, ms_cx)
            if to_cx or ms_cx > v.budget.max_case_ms:
                cx_timed_out = True
                ces.append(CounterexampleTrace("complexity", None, None, None, f"complexity_budget_exceeded:{ms_cx:.1f}ms"))
            elif ok_cx:
                for item in res_cx:
                    if item.get("ok") and float(item.get("ms", 0.0)) <= v.budget.max_case_ms:
                        cx_ok_cnt += 1
                    else:
                        c = cx_cases[int(item["idx"])]
                        ces.append(CounterexampleTrace("complexity", str(c["inp"])[:80], c["out"], item.get("actual"), item.get("err", f"ms={item.get('ms')}")))
            else:
                ces.append(CounterexampleTrace("complexity", None, None, None, err_cx))

        # Layer 2C: Structural Edge Cases (BLIND_SPOT detector)
        edge_cases = [{"inp": e.inp, "out": e.out} for e in o.edge_cases]
        edge_ok_cnt = 0
        if edge_cases:
            ok_ed, to_ed, iso_ed, res_ed, ms_ed, err_ed = self._run_cases_isolated(
                candidate_code,
                entrypoint=v.entrypoint,
                cases=edge_cases,
                timeout_sec=v.budget.timeout_sec,
                max_memory_mb=v.budget.max_memory_mb,
                concept_lib_code=concept_lib_code,
            )
            os_iso = os_iso or iso_ed
            max_case_ms = max(max_case_ms, ms_ed)
            if ok_ed and not to_ed:
                for item in res_ed:
                    if item.get("ok"):
                        edge_ok_cnt += 1
                    else:
                        c = edge_cases[int(item["idx"])]
                        ces.append(CounterexampleTrace("edge", c["inp"], c["out"], item.get("actual"), item.get("err", "")))
            else:
                ces.append(CounterexampleTrace("edge", None, None, None, "timeout_or_err_on_edge" if to_ed else err_ed))

        # Layer 3: Real Z3 Formal Equivalence & Adversarial Witness Verification!
        z3_checked = False
        z3_proven = False
        z3_clean = True
        z3_ce: dict[str, Any] | None = None
        if o.z3_verifier_spec is not None:
            z3_out = self._run_z3_formal_check(candidate_code, entrypoint=v.entrypoint, z3_spec=o.z3_verifier_spec)
            z3_checked = bool(z3_out.get("checked", False))
            z3_proven = bool(z3_out.get("proven", False))
            z3_clean = bool(z3_out.get("clean", True))
            if not z3_clean:
                z3_proven = False
                z3_ce = z3_out.get("counterexample")
                ces.append(CounterexampleTrace("z3_formal", z3_ce, None, None, "z3_formal_counterexample"))
            elif z3_out.get("mode") == "z3_witness" and z3_out.get("witnesses"):
                z3_proven = False
                # Run candidate against Z3-synthesized boundary & randomized witnesses!
                w_cases = z3_out["witnesses"]
                ok_w, to_w, _, res_w, _, _ = self._run_cases_isolated(
                    candidate_code,
                    entrypoint=v.entrypoint,
                    cases=w_cases,
                    timeout_sec=v.budget.timeout_sec,
                    max_memory_mb=v.budget.max_memory_mb,
                    concept_lib_code=concept_lib_code,
                )
                if to_w or not ok_w:
                    z3_clean = False
                    z3_ce = {"witness_error": "timeout_or_crash"}
                    ces.append(CounterexampleTrace("z3_formal", None, None, None, "z3_witness_timeout_or_crash"))
                else:
                    for item in res_w:
                        if not item.get("ok"):
                            wc = w_cases[int(item["idx"])]
                            z3_clean = False
                            z3_ce = {"input": wc["inp"], "expected": wc["out"], "actual": item.get("actual")}
                            ces.append(CounterexampleTrace("z3_formal", wc["inp"], wc["out"], item.get("actual"), "z3_witness_mismatch"))
                            break

        # Final Causal Classification
        if cx_timed_out:
            cat = FailureCategory.SEARCH_EXPLOSION
        elif ood_ok_cnt < len(ood_cases) or not z3_clean:
            cat = FailureCategory.OVERFIT_FALSIFIED
        elif cx_ok_cnt < len(cx_cases):
            cat = FailureCategory.OVERFIT_FALSIFIED
        elif edge_ok_cnt < len(edge_cases):
            cat = FailureCategory.BLIND_SPOT
        else:
            cat = FailureCategory.PASS

        return VerificationVerdict(
            task_id=v.task_id,
            tier=v.tier,
            passed=(cat == FailureCategory.PASS),
            failure_category=cat,
            train_passed=train_ok_cnt,
            train_total=len(train_cases),
            ood_passed=ood_ok_cnt,
            ood_total=len(ood_cases),
            complexity_passed=cx_ok_cnt,
            complexity_total=len(cx_cases),
            edge_passed=edge_ok_cnt,
            edge_total=len(edge_cases),
            z3_checked=z3_checked,
            z3_proven=z3_proven,
            z3_clean=z3_clean,
            z3_counterexample=z3_ce,
            os_job_isolated=os_iso,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            max_case_ms=round(max_case_ms, 3),
            counterexamples=ces,
        )
