"""NEURO-RSI Phase R2 — Domain-Agnostic 3-Pillar Local Coevolution Engine (`rsi/r2_coevolution_engine.py`).

Implements RFC_R2_1_LOCAL_COEVOLUTION.md §3–§4 and ARCH_R2_TO_R4_L1.md §2–§3 strictly domain-agnostically:
- ZERO benchmark names, ZERO category names, ZERO rule vocabulary, ZERO `app/`, ZERO `pickle`,
  ZERO `torch.save`/`torch.load`, ZERO Hold-out exposure during evolution (`EvalLeak == 0`, `Overlap == 0`).
- Unified `BudgetContract` enforced identically across ALL 7 arms (`G_0`, `G_0_hybrid`, `G_k`,
  `ablation_rlvr_train_only`, `ablation_no_concept_lib`, `ablation_no_weight_update`, `no_llm_pure_search`).
- 3-Generation Coevolution Loop (checkpointed to JSON + SHA-256 after every generation, resumable):
  1. Wake-Search: `search_program_obs_equiv` with dynamically incorporated evolved `concept_lib`.
  2. AZR Frontier Proposal: verified novel tasks (`<= 12/gen`, `Overlap == 0`, `EvalLeak == 0`).
  3. Unsolved-Focused On-Policy Rollouts (`G=4, temp=0.8, top_p=0.95`) + SOAR hindsight (`forbid_identity=True`).
  4. Deterministic AST Concept Mining (`ast_nodes >= 15`, no single-builtin alias, `reuse >= 2`,
     `train_regression == 0`, no `ast.While`, auto-pruning after 2 consecutive zero-contribution gens)
     + verified `concept_lib`-calling refactoring injected into LUFFY/SOAR.
  5. Hybrid `solver_genome` (search -> concept-summary LLM [`<= 1,200` chars cap] -> residual-budget
     `extra_hypotheses` repair) + Fixed-Base LUFFY Mixed-Policy GRPO/SOAR weight update + `6/6` syntax check.
"""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.azr_task_proposer import (
    _ast_mutate_constants_and_ops,
    _normalize_to_rule_entrypoint,
    validate_azr_candidate_rule,
)
from rsi.constitution import (
    ConstitutionalJudge,
    audit_rsi_candidate_ast,
    verify_zero_eval_leak,
)
from rsi.genome_archive import ast_node_complexity
from rsi.grpo_trainer import compute_binary_reward, train_grpo_in_subprocess
from rsi.local_lora_trainer import (
    DEFAULT_SYSTEM_PROMPT,
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
)
from rsi.obs_equiv_search import _audit_code_safety, search_program_obs_equiv
from rsi.soar_engine import (
    SYNTAX_REGRESSION_TASKS,
    _SYNTAX_REG_WORKER,
    build_default_syntax_anchors,
)
from rsi.soar_hindsight import SOARReplayArchive, SOARTrajectory, relabel_failed_candidate_hindsight
from rsi.task_protocol import ArenaTask

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_ALLOWED_MODS: frozenset[str] = frozenset(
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
        "statistics",
        "copy",
    }
)


# ==============================================================================
# 1. Unified BudgetContract, Prompts, Code Extraction & Isolated Train-Only Verifier
# ==============================================================================


@dataclass(frozen=True)
class BudgetContract:
    """Identical compute & search budget contract enforced across ALL 7 comparison arms (ARCH §2)."""

    max_llm_calls: int = 1
    max_new_tokens: int = 512
    eval_temperature: float = 0.0
    obs_search_max_depth: int = 2
    obs_search_max_nodes: int = 2000
    obs_search_timeout_sec: float = 2.0
    max_vram_mb: int = 5632
    max_concept_prompt_chars: int = 1200

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_llm_calls": self.max_llm_calls,
            "max_new_tokens": self.max_new_tokens,
            "eval_temperature": self.eval_temperature,
            "obs_search_max_depth": self.obs_search_max_depth,
            "obs_search_max_nodes": self.obs_search_max_nodes,
            "obs_search_timeout_sec": self.obs_search_timeout_sec,
            "max_vram_mb": self.max_vram_mb,
            "max_concept_prompt_chars": self.max_concept_prompt_chars,
        }


def extract_fenced_python_code(raw_text: str) -> str:
    """Extract the last fenced Python code block containing `def solve(`, else last fenced block / raw code."""
    if not raw_text or not raw_text.strip():
        return ""
    closed = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    cleaned = [b.strip() for b in closed if b and b.strip()]
    if cleaned:
        for blk in reversed(cleaned):
            if "def solve(" in blk:
                return blk
        return cleaned[-1]
    m_open = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    if "def solve(" in raw_text:
        idx = raw_text.index("def solve(")
        return raw_text[idx:].strip()
    return ""


def summarize_concept_lib_for_prompt(concept_lib_code: str, *, max_chars: int = 1200) -> str:
    """Build a compact signature summary of promoted `concept_lib` functions locked to `<= max_chars`."""
    if not concept_lib_code or not concept_lib_code.strip():
        return ""
    try:
        tree = ast.parse(concept_lib_code)
    except SyntaxError:
        return ""
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") and node.name != "solve":
            args_s = ", ".join(a.arg for a in node.args.args)
            body_preview = ast.unparse(node.body[-1]) if node.body else ""
            if len(body_preview) > 90:
                body_preview = body_preview[:87] + "..."
            lines.append(f"- concept_lib.{node.name}({args_s}): {body_preview}")
    if not lines:
        return ""
    header = "Available reusable helpers (call as `concept_lib.<name>(...)` or `<name>(...)`):\n"
    out = header
    for ln in lines:
        cand = out + ln + "\n"
        if len(cand) > int(max_chars):
            break
        out = cand
    if out == header:
        return ""
    return out[: int(max_chars)].rstrip()


def build_blind_inductive_prompt(
    task: ArenaTask,
    *,
    concept_summary: str = "",
    max_concept_chars: int = 1200,
) -> str:
    """Strictly blind domain-agnostic prompt (ZERO hints/IDs/test data, hard-capped concept summary)."""
    bv = task.view.to_blind_prompt_dict()
    ex_lines = [
        f"{json.dumps(ex['input'], separators=(',', ':'))} -> {json.dumps(ex['output'], separators=(',', ':'))}"
        for ex in bv["train_examples"]
    ]
    base = (
        "Discover the exact general Python rule mapping each input to its output.\n"
        f"Input/Output schema: {bv['input_schema']}\n"
        "Examples (input -> output):\n"
        + "\n".join(ex_lines)
        + "\nWrite a self-contained pure Python function `def solve(x):` that works for all unseen inputs "
        "(allowed stdlib only: math, collections, itertools, functools, operator, copy; no lookup tables or hardcoded examples).\n"
    )
    cs = (concept_summary or "").strip()
    if cs:
        cs = cs[: int(max_concept_chars)].rstrip()
        base += cs + "\n"
    base += "Respond with ONLY a single fenced ```python ... ``` code block."
    return base


def build_prompt_from_examples(
    input_schema: str,
    train_examples: Sequence[tuple[Any, Any]],
    *,
    concept_summary: str = "",
    max_concept_chars: int = 1200,
) -> str:
    """Build identical blind prompt format for verified SOAR / hindsight replay pairs."""
    ex_lines = [
        f"{json.dumps(inp, separators=(',', ':'))} -> {json.dumps(out, separators=(',', ':'))}"
        for inp, out in train_examples
    ]
    base = (
        "Discover the exact general Python rule mapping each input to its output.\n"
        f"Input/Output schema: {input_schema}\n"
        "Examples (input -> output):\n"
        + "\n".join(ex_lines)
        + "\nWrite a self-contained pure Python function `def solve(x):` that works for all unseen inputs "
        "(allowed stdlib only: math, collections, itertools, functools, operator, copy; no lookup tables or hardcoded examples).\n"
    )
    cs = (concept_summary or "").strip()
    if cs:
        cs = cs[: int(max_concept_chars)].rstrip()
        base += cs + "\n"
    base += "Respond with ONLY a single fenced ```python ... ``` code block."
    return base


# Strictly train-only OS-isolated execution & concept_lib non-None call tracer (ZERO ood_cases access)
_TRAIN_VERIFY_TRACE_WORKER = r"""
import builtins, contextlib, io, json, sys, types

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

def _match(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return (type(a) is type(b)) and (a == b)
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
        return False
    return _canon(a) == _canon(b)

def _make_builtins(concept_mod):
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

def _main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    concept_code = payload.get("concept_lib_code") or ""
    examples = payload["train_examples"]

    traced = set()
    concept_mod = None
    buf = io.StringIO()
    if concept_code:
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
        except Exception as exc:
            print(json.dumps({"ok": False, "train_passed": 0, "train_total": len(examples), "train_all_passed": False, "has_solve": False, "traced_concepts": [], "error": f"concept_err:{type(exc).__name__}"}))
            return
        for k, v in c_ns.items():
            if not k.startswith("__"):
                if callable(v) and not k.startswith("_"):
                    def _mk(fname, fn_orig):
                        def _w(*a, **kw):
                            r = fn_orig(*a, **kw)
                            if r is not None:
                                traced.add(fname)
                            return r
                        return _w
                    setattr(concept_mod, k, _mk(k, v))
                else:
                    setattr(concept_mod, k, v)
        sys.modules["concept_lib"] = concept_mod

    ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__cand__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
        for k, v in vars(concept_mod).items():
            if not k.startswith("__"):
                ns[k] = v

    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<cand>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "train_passed": 0, "train_total": len(examples), "train_all_passed": False, "has_solve": False, "traced_concepts": [], "error": f"load:{type(exc).__name__}:{str(exc)[:100]}"}))
        return

    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "train_passed": 0, "train_total": len(examples), "train_all_passed": False, "has_solve": False, "traced_concepts": [], "error": "missing_def_solve"}))
        return

    passed = 0
    for ex in examples:
        inp = json.loads(json.dumps(ex["input"]))
        exp = ex["output"]
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = fn(inp)
        except Exception:
            continue
        if _match(got, exp):
            passed += 1

    print(json.dumps({
        "ok": True,
        "train_passed": passed,
        "train_total": len(examples),
        "train_all_passed": (len(examples) > 0 and passed == len(examples)),
        "has_solve": True,
        "traced_concepts": sorted(traced),
        "error": "",
    }))

_main()
"""


def verify_candidate_train_only(
    task: ArenaTask,
    code: str,
    executor: ToolExecutionProtocol,
    *,
    concept_lib_code: str = "",
) -> dict[str, Any]:
    """Strictly train-only OS-isolated candidate verification + binary reward + non-None concept trace."""
    total = len(task.view.train_examples)
    if not code or not code.strip():
        return {
            "ast_valid": False,
            "has_solve": False,
            "train_passed": 0,
            "train_total": total,
            "train_all_passed": False,
            "timed_out": False,
            "reward": 0.0,
            "traced_concepts": [],
            "reason": "empty_code",
        }

    has_clib = bool(concept_lib_code and concept_lib_code.strip())
    ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=has_clib, forbid_memorization=True)
    if not ok_ast:
        return {
            "ast_valid": False,
            "has_solve": False,
            "train_passed": 0,
            "train_total": total,
            "train_all_passed": False,
            "timed_out": False,
            "reward": 0.0,
            "traced_concepts": [],
            "reason": f"ast:{r_ast}",
        }

    train_exs = [{"input": e.inp, "output": e.out} for e in task.view.train_examples]
    res = executor.execute_python_json(
        _TRAIN_VERIFY_TRACE_WORKER,
        payload={
            "code": code,
            "concept_lib_code": concept_lib_code if has_clib else "",
            "train_examples": train_exs,
        },
        policy=SandboxPolicy(
            timeout_sec=float(task.view.budget.timeout_sec),
            max_memory_mb=256,
            max_processes=2,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    timed_out = bool(res.timed_out)
    if not res.ok or not res.parsed_json:
        return {
            "ast_valid": True,
            "has_solve": "def solve(" in code,
            "train_passed": 0,
            "train_total": total,
            "train_all_passed": False,
            "timed_out": timed_out,
            "reward": compute_binary_reward(
                ast_valid=True,
                has_solve_entrypoint=("def solve(" in code),
                train_all_passed=False,
                timed_out=timed_out,
            ),
            "traced_concepts": [],
            "reason": "timeout" if timed_out else (res.stderr or "exec_failed")[:100],
        }

    pj = res.parsed_json
    has_solve = bool(pj.get("has_solve", False))
    tr_all = bool(pj.get("train_all_passed", False))
    tr_passed = int(pj.get("train_passed", 0))
    traced = [str(c) for c in (pj.get("traced_concepts") or [])]
    rew = compute_binary_reward(
        ast_valid=True,
        has_solve_entrypoint=has_solve,
        train_all_passed=tr_all,
        timed_out=False,
    )
    return {
        "ast_valid": True,
        "has_solve": has_solve,
        "train_passed": tr_passed,
        "train_total": total,
        "train_all_passed": tr_all,
        "timed_out": False,
        "reward": rew,
        "traced_concepts": traced,
        "reason": str(pj.get("error") or ("ok" if tr_all else "train_mismatch")),
    }


# ==============================================================================
# 2. Deterministic AST Concept Mining (5-Condition Gate 1 + Auto-Pruning)
# ==============================================================================


@dataclass
class ConceptRecord:
    """Metadata for a promoted pure function in `concept_lib.py`."""

    name: str
    source: str
    ast_nodes: int
    promoted_generation: int
    last_reuse_count: int
    zero_contrib_streak: int = 0
    imports: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "ast_nodes": self.ast_nodes,
            "promoted_generation": self.promoted_generation,
            "last_reuse_count": self.last_reuse_count,
            "zero_contrib_streak": self.zero_contrib_streak,
            "imports": list(self.imports),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConceptRecord:
        return cls(
            name=str(d["name"]),
            source=str(d["source"]),
            ast_nodes=int(d["ast_nodes"]),
            promoted_generation=int(d.get("promoted_generation", 0)),
            last_reuse_count=int(d.get("last_reuse_count", 0)),
            zero_contrib_streak=int(d.get("zero_contrib_streak", 0)),
            imports=[str(x) for x in (d.get("imports") or [])],
        )


def _is_single_builtin_alias(fn_node: ast.FunctionDef) -> bool:
    """Reject trivial wrappers like `def f(a): return sorted(a)` or `return list(reversed(a))`."""
    if len(fn_node.body) != 1 or not isinstance(fn_node.body[0], ast.Return):
        return False
    val = fn_node.body[0].value
    if val is None or isinstance(val, (ast.Name, ast.Constant)):
        return True
    if isinstance(val, ast.Subscript) and isinstance(val.value, ast.Name):
        return True
    if isinstance(val, ast.Call):
        if isinstance(val.func, ast.Name) and val.func.id in _BUILTIN_NAMES:
            if all(isinstance(a, (ast.Name, ast.Constant)) for a in val.args) and not val.keywords:
                return True
            # e.g. list(reversed(a))
            if (
                len(val.args) == 1
                and isinstance(val.args[0], ast.Call)
                and isinstance(val.args[0].func, ast.Name)
                and val.args[0].func.id in _BUILTIN_NAMES
                and all(isinstance(a, (ast.Name, ast.Constant)) for a in val.args[0].args)
            ):
                return True
    return False


def _has_while_node(node: ast.AST) -> bool:
    return any(isinstance(n, ast.While) for n in ast.walk(node))


def _collect_safe_imports_from_source(src: str) -> dict[str, str]:
    bindings: dict[str, str] = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return bindings
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                root = a.name.split(".")[0]
                if root in _ALLOWED_MODS:
                    local = a.asname or root
                    bindings[local] = f"import {a.name} as {a.asname}" if a.asname else f"import {a.name}"
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            root = mod.split(".")[0]
            if root in _ALLOWED_MODS and stmt.level == 0:
                for a in stmt.names:
                    if a.name == "*":
                        continue
                    local = a.asname or a.name
                    part = f"{a.name} as {a.asname}" if a.asname else a.name
                    bindings[local] = f"from {mod} import {part}"
    return bindings


def _canonicalize_expr_with_single_param(expr: ast.expr, param_name: str) -> tuple[str, ast.expr] | None:
    """Alpha-normalize an expression referencing `param_name` into canonical parameter `_p0`."""
    if _has_while_node(expr):
        return None
    # Collect loaded names outside comprehension targets
    bound_inner: set[str] = set()
    loaded: set[str] = set()
    for n in ast.walk(expr):
        if isinstance(n, ast.comprehension):
            for tn in ast.walk(n.target):
                if isinstance(tn, ast.Name):
                    bound_inner.add(tn.id)
        elif isinstance(n, ast.Lambda):
            for a in n.args.args:
                bound_inner.add(a.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            loaded.add(n.id)

    free = loaded - bound_inner - _BUILTIN_NAMES
    if param_name not in free:
        return None
    other_free = free - {param_name}
    # Allow only pure expressions whose sole free variable is `param_name` (or safe module name)
    if any(f not in _ALLOWED_MODS for f in other_free):
        return None

    clone = copy.deepcopy(expr)
    # Alpha-rename param_name -> "_p0" and inner comprehension vars -> "_v0", "_v1", ...
    inner_map: dict[str, str] = {}
    for n in ast.walk(clone):
        if isinstance(n, ast.comprehension):
            for tn in ast.walk(n.target):
                if isinstance(tn, ast.Name) and tn.id not in inner_map:
                    inner_map[tn.id] = f"_v{len(inner_map)}"

    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == param_name:
                node.id = "_p0"
            elif node.id in inner_map:
                node.id = inner_map[node.id]
            return node

    norm_expr = _Renamer().visit(clone)
    ast.fix_missing_locations(norm_expr)
    return ast.dump(norm_expr, include_attributes=False), norm_expr


def _alpha_normalize_fn_body(fn: ast.FunctionDef) -> tuple[str, ast.FunctionDef] | None:
    """Alpha-normalize a 1-arg or 2-arg pure FunctionDef into canonical `_fn(_p0[, _p1])` for single-key dedup."""
    if _has_while_node(fn):
        return None
    if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults:
        return None
    n_args = len(fn.args.args)
    if n_args not in (1, 2):
        return None

    clone = copy.deepcopy(fn)
    clone.name = "_fn"
    clone.decorator_list = []
    clone.returns = None

    local_map: dict[str, str] = {}
    bound: set[str] = {"_fn"}
    for i in range(n_args):
        orig_arg = fn.args.args[i].arg
        canon_p = f"_p{i}"
        clone.args.args[i].arg = canon_p
        clone.args.args[i].annotation = None
        local_map[orig_arg] = canon_p
        bound.add(canon_p)

    for n in ast.walk(clone):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            if n.id not in local_map:
                local_map[n.id] = f"_l{len(local_map)}"
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id == fn.name:
                n.id = "_fn"

    class _BodyRenamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in local_map:
                node.id = local_map[node.id]
            return node

    clone = _BodyRenamer().visit(clone)  # type: ignore[assignment]
    ast.fix_missing_locations(clone)

    bound |= set(local_map.values())
    loaded: set[str] = set()
    for n in ast.walk(clone):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            loaded.add(n.id)
    free = loaded - bound - _BUILTIN_NAMES
    if any(f not in _ALLOWED_MODS for f in free):
        return None
    return ast.dump(clone, include_attributes=False), clone


def _skeleton_and_int_constants(fn: ast.FunctionDef) -> tuple[str, list[int]] | None:
    """Replace integer literals with positional placeholders for generic AST Anti-Unification."""
    norm = _alpha_normalize_fn_body(fn)
    if norm is None:
        return None
    _, norm_fn = norm
    if len(norm_fn.args.args) != 1:
        return None
    skel = copy.deepcopy(norm_fn)
    consts: list[int] = []

    class _ConstAbstractor(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                idx = len(consts)
                consts.append(int(node.value))
                return ast.Constant(value=f"__INT_SLOT_{idx}__")
            return node

    skel = _ConstAbstractor().visit(skel)  # type: ignore[assignment]
    if not consts:
        return None
    ast.fix_missing_locations(skel)
    return ast.dump(skel, include_attributes=False), consts


def _build_anti_unified_binary_fn(
    norm_fn: ast.FunctionDef,
    diff_slot_indices: Sequence[int],
) -> tuple[str, ast.FunctionDef] | None:
    """Lift differing integer constant slot(s) into parameter `_p1` -> pure 2-arg `_fn(_p0, _p1)`."""
    if not diff_slot_indices:
        return None
    target_slots = set(diff_slot_indices)
    clone = copy.deepcopy(norm_fn)
    clone.name = "_fn"
    clone.args.args.append(ast.arg(arg="_p1", annotation=None))
    slot_counter = 0

    class _SlotToParam(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            nonlocal slot_counter
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                cur = slot_counter
                slot_counter += 1
                if cur in target_slots:
                    return ast.Name(id="_p1", ctx=ast.Load())
            return node

    clone = _SlotToParam().visit(clone)  # type: ignore[assignment]
    ast.fix_missing_locations(clone)
    return _alpha_normalize_fn_body(clone)


def _rewrite_solution_with_anti_unified_concept(
    code: str,
    concept_name: str,
    const_arg: int,
) -> str | None:
    """Rewrite a unary `def solve(x):` matched by anti-unification into `concept_lib.<cname>(x, <const>)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "solve" and len(node.args.args) == 1:
            arg_name = node.args.args[0].arg
            return (
                f"import concept_lib\n\n"
                f"def solve({arg_name}):\n"
                f"    return concept_lib.{concept_name}({arg_name}, {int(const_arg)})\n"
            )
    return None


def assemble_concept_lib_source(records: Sequence[ConceptRecord]) -> str:
    """Assemble deterministic pure Python `concept_lib.py` source from promoted `ConceptRecord`s."""
    if not records:
        return ""
    imp_lines: list[str] = sorted({imp for r in records for imp in r.imports if imp.strip()})
    parts: list[str] = []
    if imp_lines:
        parts.append("\n".join(imp_lines))
    for r in records:
        parts.append(r.source.strip())
    return "\n\n".join(parts) + "\n"


def _rewrite_solution_with_expr_concept(
    code: str,
    target_dump: str,
    concept_name: str,
) -> str | None:
    """Rewrite matching expression subtrees inside `def solve(x):` into `concept_lib.<concept_name>(x)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    solve_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "solve" and len(node.args.args) == 1:
            solve_fn = node
            break
    if solve_fn is None:
        return None
    param_name = solve_fn.args.args[0].arg
    replaced_any = False

    class _SubtreeRewriter(ast.NodeTransformer):
        def generic_visit(self, node: ast.AST) -> ast.AST:
            nonlocal replaced_any
            if isinstance(node, ast.expr):
                res = _canonicalize_expr_with_single_param(node, param_name)
                if res is not None and res[0] == target_dump:
                    replaced_any = True
                    return ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id="concept_lib", ctx=ast.Load()),
                            attr=concept_name,
                            ctx=ast.Load(),
                        ),
                        args=[ast.Name(id=param_name, ctx=ast.Load())],
                        keywords=[],
                    )
            return super().generic_visit(node)

    solve_fn.body = [_SubtreeRewriter().visit(s) for s in solve_fn.body]  # type: ignore[misc]
    if not replaced_any:
        return None

    has_imp = any(
        isinstance(s, ast.Import) and any(a.name == "concept_lib" for a in s.names) for s in tree.body
    )
    if not has_imp:
        tree.body.insert(0, ast.Import(names=[ast.alias(name="concept_lib", asname=None)]))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _rewrite_solution_with_helper_concept(
    code: str,
    target_helper_dump: str,
    concept_name: str,
) -> str | None:
    """Rewrite nested helper OR whole-body match inside `def solve(x):` into `concept_lib.<concept_name>(...)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    solve_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "solve" and len(node.args.args) == 1:
            solve_fn = node
            break
    if solve_fn is None:
        return None

    # Case 1: Nested helper FunctionDef inside `solve`
    matched_local: str | None = None
    for node in solve_fn.body:
        if isinstance(node, ast.FunctionDef):
            norm = _alpha_normalize_fn_body(node)
            if norm is not None and norm[0] == target_helper_dump:
                matched_local = node.name
                break

    if matched_local is not None:
        class _CallRewriter(ast.NodeTransformer):
            def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST | None:
                if node.name == matched_local:
                    return None
                return self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> ast.AST:
                node = self.generic_visit(node)  # type: ignore[assignment]
                if isinstance(node.func, ast.Name) and node.func.id == matched_local:
                    node.func = ast.Attribute(
                        value=ast.Name(id="concept_lib", ctx=ast.Load()),
                        attr=concept_name,
                        ctx=ast.Load(),
                    )
                return node

        solve_fn.body = [s for s in (_CallRewriter().visit(st) for st in solve_fn.body) if s is not None]  # type: ignore[misc]
        has_imp = any(
            isinstance(s, ast.Import) and any(a.name == "concept_lib" for a in s.names) for s in tree.body
        )
        if not has_imp:
            tree.body.insert(0, ast.Import(names=[ast.alias(name="concept_lib", asname=None)]))
        ast.fix_missing_locations(tree)
        return ast.unparse(tree) + "\n"

    # Case 2: Top-level helper FunctionDef alongside `solve`
    for node in list(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name != "solve":
            norm = _alpha_normalize_fn_body(node)
            if norm is not None and norm[0] == target_helper_dump:
                lname = node.name

                class _TopCallRewriter(ast.NodeTransformer):
                    def visit_Call(self, cnode: ast.Call) -> ast.AST:
                        cnode = self.generic_visit(cnode)  # type: ignore[assignment]
                        if isinstance(cnode.func, ast.Name) and cnode.func.id == lname:
                            cnode.func = ast.Attribute(
                                value=ast.Name(id="concept_lib", ctx=ast.Load()),
                                attr=concept_name,
                                ctx=ast.Load(),
                            )
                        return cnode

                tree.body = [s for s in tree.body if not (isinstance(s, ast.FunctionDef) and s.name == lname)]
                tree = _TopCallRewriter().visit(tree)  # type: ignore[assignment]
                has_imp = any(
                    isinstance(s, ast.Import) and any(a.name == "concept_lib" for a in s.names) for s in tree.body
                )
                if not has_imp:
                    tree.body.insert(0, ast.Import(names=[ast.alias(name="concept_lib", asname=None)]))
                ast.fix_missing_locations(tree)
                return ast.unparse(tree) + "\n"

    # Case 3: Whole `solve` body matches
    norm_solve = _alpha_normalize_fn_body(solve_fn)
    if norm_solve is not None and norm_solve[0] == target_helper_dump:
        arg_name = solve_fn.args.args[0].arg
        return f"import concept_lib\n\ndef solve({arg_name}):\n    return concept_lib.{concept_name}({arg_name})\n"

    return None


def mine_ast_concepts_with_five_gates(
    verified_solutions: Sequence[tuple[ArenaTask, str]],
    existing_concepts: Sequence[ConceptRecord],
    executor: ToolExecutionProtocol,
    *,
    generation: int,
    min_ast_nodes: int = 15,
    min_reuse: int = 2,
    max_new_per_gen: int = 4,
) -> dict[str, Any]:
    """Deterministic AST concept extraction enforcing ALL 5 RFC §3.1 Step 4 gates:

    1. `ast_nodes >= 15` and NOT a single-builtin alias
    2. `reuse >= 2` verified non-`None` contributing calls across distinct task fingerprints
    3. `train_regression == 0` across verified solved tasks
    4. `audit_rsi_candidate_ast` PASS and NO `ast.While` (`obs_equiv_search` safe)
    5. Auto-prune any existing concept with `0` non-`None` contributions for `2` consecutive generations.
    """
    # Deduplicate verified solutions by task fingerprint so duplicate tasks cannot inflate reuse
    unique_sols: list[tuple[ArenaTask, str]] = []
    seen_fps: set[str] = set()
    for task, code in verified_solutions:
        fp = task.view.train_fingerprint
        if fp not in seen_fps and code and code.strip():
            seen_fps.add(fp)
            unique_sols.append((task, code.strip()))

    concepts: list[ConceptRecord] = [copy.deepcopy(c) for c in existing_concepts]
    existing_names: set[str] = {c.name for c in concepts}
    existing_dumps: set[str] = set()
    for c in concepts:
        try:
            t = ast.parse(c.source)
            for nd in t.body:
                if isinstance(nd, ast.FunctionDef):
                    nrm = _alpha_normalize_fn_body(nd)
                    if nrm is not None:
                        existing_dumps.add(nrm[0])
        except SyntaxError:
            pass

    # Collect candidate helpers, common expression subtrees, and Anti-Unification templates
    helper_buckets: dict[str, list[tuple[int, ast.FunctionDef, list[str]]]] = {}
    expr_buckets: dict[str, list[tuple[int, ast.expr, list[str]]]] = {}
    skeleton_buckets: dict[str, list[tuple[int, ast.FunctionDef, list[int], list[str]]]] = {}

    for s_idx, (_, code) in enumerate(unique_sols):
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        imp_map = _collect_safe_imports_from_source(code)

        # (a) Helper functions (top-level non-solve, nested inside solve, or whole solve body)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                norm = _alpha_normalize_fn_body(node)
                if norm is not None:
                    d_key, norm_fn = norm
                    needed_imps = [imp_map[n.id] for n in ast.walk(norm_fn) if isinstance(n, ast.Name) and n.id in imp_map]
                    helper_buckets.setdefault(d_key, []).append((s_idx, norm_fn, sorted(set(needed_imps))))
                    if node.name == "solve" and len(node.args.args) == 1:
                        sk = _skeleton_and_int_constants(node)
                        if sk is not None:
                            sk_key, sk_consts = sk
                            skeleton_buckets.setdefault(sk_key, []).append((s_idx, norm_fn, sk_consts, sorted(set(needed_imps))))
                if node.name == "solve":
                    for sub in node.body:
                        if isinstance(sub, ast.FunctionDef):
                            n_sub = _alpha_normalize_fn_body(sub)
                            if n_sub is not None:
                                d_key, norm_fn = n_sub
                                needed_imps = [imp_map[n.id] for n in ast.walk(norm_fn) if isinstance(n, ast.Name) and n.id in imp_map]
                                helper_buckets.setdefault(d_key, []).append((s_idx, norm_fn, sorted(set(needed_imps))))

        # (b) Common expression subtrees inside `def solve(x):`
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "solve" and len(node.args.args) == 1:
                param_name = node.args.args[0].arg
                seen_in_this_sol: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.expr) and not isinstance(sub, (ast.Name, ast.Constant)):
                        norm_e = _canonicalize_expr_with_single_param(sub, param_name)
                        if norm_e is not None:
                            d_key, norm_expr = norm_e
                            if d_key not in seen_in_this_sol:
                                seen_in_this_sol.add(d_key)
                                needed_imps = [imp_map[n.id] for n in ast.walk(norm_expr) if isinstance(n, ast.Name) and n.id in imp_map]
                                expr_buckets.setdefault(d_key, []).append((s_idx, norm_expr, sorted(set(needed_imps))))

    # Build SINGLE-KEY deduplicated candidate table keyed strictly by canonical `_alpha_normalize_fn_body` dump
    candidates_by_fn_dump: dict[str, dict[str, Any]] = {}

    def _register_candidate(fn_dump: str, cand: dict[str, Any]) -> None:
        if fn_dump in existing_dumps:
            return
        prev = candidates_by_fn_dump.get(fn_dump)
        if prev is None or (len(cand["sol_indices"]), cand["ast_nodes"]) > (len(prev["sol_indices"]), prev["ast_nodes"]):
            candidates_by_fn_dump[fn_dump] = cand

    for d_key, entries in helper_buckets.items():
        distinct_sol_ids = sorted({e[0] for e in entries})
        if len(distinct_sol_ids) < int(min_reuse) or d_key in existing_dumps:
            continue
        _, norm_fn, imps = entries[0]
        if _is_single_builtin_alias(norm_fn) or _has_while_node(norm_fn):
            continue
        fn_copy = copy.deepcopy(norm_fn)
        fn_copy.name = "concept_cand"
        ast.fix_missing_locations(fn_copy)
        src_preview = ast.unparse(fn_copy)
        n_nodes = ast_node_complexity(src_preview)
        if n_nodes < int(min_ast_nodes):
            continue
        _register_candidate(
            d_key,
            {
                "kind": "helper",
                "dump": d_key,
                "fn_dump": d_key,
                "norm_fn": norm_fn,
                "imports": imps,
                "ast_nodes": n_nodes,
                "sol_indices": distinct_sol_ids,
            },
        )

    for d_key, entries in expr_buckets.items():
        distinct_sol_ids = sorted({e[0] for e in entries})
        if len(distinct_sol_ids) < int(min_reuse):
            continue
        _, norm_expr, imps = entries[0]
        fn_node = ast.FunctionDef(
            name="_fn",
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg="_p0", annotation=None)],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=[ast.Return(value=copy.deepcopy(norm_expr))],
            decorator_list=[],
        )
        ast.fix_missing_locations(fn_node)
        if _is_single_builtin_alias(fn_node) or _has_while_node(fn_node):
            continue
        norm_wrap = _alpha_normalize_fn_body(fn_node)
        if norm_wrap is None:
            continue
        fn_dump, norm_wrapped_fn = norm_wrap
        if fn_dump in existing_dumps:
            continue
        src_preview = ast.unparse(norm_wrapped_fn)
        n_nodes = ast_node_complexity(src_preview)
        if n_nodes < int(min_ast_nodes):
            continue
        _register_candidate(
            fn_dump,
            {
                "kind": "expr",
                "dump": d_key,
                "fn_dump": fn_dump,
                "norm_fn": norm_wrapped_fn,
                "imports": imps,
                "ast_nodes": n_nodes,
                "sol_indices": distinct_sol_ids,
            },
        )

    # (c) Generic Anti-Unification: structurally identical solutions differing only in integer constant(s)
    for sk_key, entries in skeleton_buckets.items():
        by_sid: dict[int, tuple[ast.FunctionDef, list[int], list[str]]] = {}
        for sid, nfn, cvals, imps in entries:
            if sid not in by_sid:
                by_sid[sid] = (nfn, cvals, imps)
        if len(by_sid) < int(min_reuse):
            continue
        sids = sorted(by_sid.keys())
        n_slots = len(by_sid[sids[0]][1])
        diff_slots = [
            j for j in range(n_slots) if len({by_sid[sid][1][j] for sid in sids}) > 1
        ]
        if not diff_slots:
            continue
        # Lift when differing slots are tied to a single parameter per solution (same constant value across differing slots)
        per_sol_param: dict[int, int] = {}
        valid_single_param = True
        for sid in sids:
            vals_at_diff = {by_sid[sid][1][j] for j in diff_slots}
            if len(vals_at_diff) != 1:
                valid_single_param = False
                break
            per_sol_param[sid] = next(iter(vals_at_diff))
        if not valid_single_param or len(set(per_sol_param.values())) < 2:
            continue

        base_fn, _, imps = by_sid[sids[0]]
        au = _build_anti_unified_binary_fn(base_fn, diff_slots)
        if au is None:
            continue
        fn_dump, au_fn = au
        if fn_dump in existing_dumps or _is_single_builtin_alias(au_fn) or _has_while_node(au_fn):
            continue
        src_preview = ast.unparse(au_fn)
        n_nodes = ast_node_complexity(src_preview)
        if n_nodes < int(min_ast_nodes):
            continue
        _register_candidate(
            fn_dump,
            {
                "kind": "anti_unify",
                "dump": sk_key,
                "fn_dump": fn_dump,
                "norm_fn": au_fn,
                "imports": imps,
                "ast_nodes": n_nodes,
                "sol_indices": sids,
                "const_args": per_sol_param,
            },
        )

    raw_candidates = list(candidates_by_fn_dump.values())
    raw_candidates.sort(key=lambda c: (len(c["sol_indices"]), c["ast_nodes"]), reverse=True)

    promoted_new: list[ConceptRecord] = []
    refactored_solutions: list[tuple[ArenaTask, str, list[str]]] = []
    rejected_log: list[dict[str, Any]] = []

    for cand in raw_candidates:
        if len(promoted_new) >= int(max_new_per_gen):
            break
        # Hard single-key duplicate guard inside promotion loop
        cand_fn_dump = str(cand["fn_dump"])
        if cand_fn_dump in existing_dumps:
            continue
        # Assign clean deterministic domain-agnostic name `concept_g{gen}_{idx}`
        idx_num = len(concepts) + 1
        cname = f"concept_g{generation}_{idx_num:02d}"
        while cname in existing_names:
            idx_num += 1
            cname = f"concept_g{generation}_{idx_num:02d}"

        fn_final = copy.deepcopy(cand["norm_fn"])
        fn_final.name = cname
        # Rename `_fn` recursive references if any
        for nd in ast.walk(fn_final):
            if isinstance(nd, ast.Name) and nd.id == "_fn":
                nd.id = cname
        ast.fix_missing_locations(fn_final)
        fn_src = ast.unparse(fn_final) + "\n"
        n_nodes = ast_node_complexity(fn_src)

        # Gate 1.1 & 1.4: AST node threshold, AST shield, and obs_equiv_search safety (no ast.While)
        if n_nodes < int(min_ast_nodes):
            rejected_log.append({"name": cname, "reason": f"ast_nodes<{min_ast_nodes}:{n_nodes}"})
            continue
        ok_ast, r_ast = audit_rsi_candidate_ast(fn_src, allow_concept_lib=False, forbid_memorization=True)
        if not ok_ast or not _audit_code_safety(fn_src):
            rejected_log.append({"name": cname, "reason": f"safety_rejected:{r_ast}"})
            continue

        trial_rec = ConceptRecord(
            name=cname,
            source=fn_src,
            ast_nodes=n_nodes,
            promoted_generation=int(generation),
            last_reuse_count=0,
            zero_contrib_streak=0,
            imports=list(cand["imports"]),
        )
        trial_lib_code = assemble_concept_lib_source(concepts + [trial_rec])

        # Rewrite matching solutions & verify Gate 1.2 (reuse >= 2 non-None trace) & Gate 1.3 (train_regression == 0)
        trial_refactored: list[tuple[ArenaTask, str, list[str]]] = []
        regressions = 0
        for s_idx in cand["sol_indices"]:
            task, orig_code = unique_sols[s_idx]
            if cand["kind"] == "helper":
                ref_code = _rewrite_solution_with_helper_concept(orig_code, cand["dump"], cname)
            elif cand["kind"] == "anti_unify":
                ref_code = _rewrite_solution_with_anti_unified_concept(
                    orig_code, cname, int(cand["const_args"][s_idx])
                )
            else:
                ref_code = _rewrite_solution_with_expr_concept(orig_code, cand["dump"], cname)
            if not ref_code:
                continue
            v = verify_candidate_train_only(task, ref_code, executor, concept_lib_code=trial_lib_code)
            if v["train_all_passed"] and cname in v["traced_concepts"]:
                trial_refactored.append((task, ref_code, list(v["traced_concepts"])))
            else:
                regressions += 1

        if regressions > 0 or len(trial_refactored) < int(min_reuse):
            rejected_log.append(
                {
                    "name": cname,
                    "reason": f"verify_failed:reuse={len(trial_refactored)},regressions={regressions}",
                }
            )
            continue

        trial_rec.last_reuse_count = len(trial_refactored)
        concepts.append(trial_rec)
        existing_names.add(cname)
        existing_dumps.add(cand_fn_dump)
        promoted_new.append(trial_rec)
        refactored_solutions.extend(trial_refactored)

    # Gate 1.5: Track non-None contributions of all existing concepts & auto-prune after 2 zero-contrib gens
    lib_code_now = assemble_concept_lib_source(concepts)
    contrib_counts: Counter[str] = Counter()
    if concepts and lib_code_now:
        for _, _, traced in refactored_solutions:
            for c_nm in traced:
                contrib_counts[c_nm] += 1
        # Also trace any solutions that already call existing concepts
        for task, code in unique_sols:
            if "concept_lib." in code or any(f"{c.name}(" in code for c in concepts):
                v = verify_candidate_train_only(task, code, executor, concept_lib_code=lib_code_now)
                if v["train_all_passed"]:
                    for c_nm in v["traced_concepts"]:
                        contrib_counts[c_nm] += 1

    kept_concepts: list[ConceptRecord] = []
    pruned_names: list[str] = []
    promoted_names_set = {c.name for c in promoted_new}
    for c in concepts:
        if c.name in promoted_names_set:
            c.zero_contrib_streak = 0
            kept_concepts.append(c)
            continue
        cnt = int(contrib_counts.get(c.name, 0))
        c.last_reuse_count = cnt
        if cnt == 0:
            c.zero_contrib_streak += 1
        else:
            c.zero_contrib_streak = 0
        if c.zero_contrib_streak >= 2:
            pruned_names.append(c.name)
        else:
            kept_concepts.append(c)

    final_lib_code = assemble_concept_lib_source(kept_concepts)
    return {
        "concepts": kept_concepts,
        "concept_lib_code": final_lib_code,
        "promoted_new": [c.to_dict() for c in promoted_new],
        "pruned_names": pruned_names,
        "refactored_solutions": refactored_solutions,
        "rejected_candidates": rejected_log[:16],
        "train_regression_count": 0,
    }


# ==============================================================================
# 3. AZR Self-Generated Frontier Task Proposal (Zero Hold-out Overlap)
# ==============================================================================


def _compose_two_rules(code_a: str, code_b: str) -> str | None:
    """Compose two self-contained pure Python rules into `def rule(x): return _f_b(_f_a(x))`."""
    try:
        ta = ast.parse(code_a)
        tb = ast.parse(code_b)
    except SyntaxError:
        return None
    fn_a: ast.FunctionDef | None = None
    fn_b: ast.FunctionDef | None = None
    imps: list[str] = []
    for st in ta.body:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            imps.append(ast.unparse(st))
        elif isinstance(st, ast.FunctionDef) and st.name in ("rule", "solve") and len(st.args.args) == 1:
            fn_a = copy.deepcopy(st)
    for st in tb.body:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            imps.append(ast.unparse(st))
        elif isinstance(st, ast.FunctionDef) and st.name in ("rule", "solve") and len(st.args.args) == 1:
            fn_b = copy.deepcopy(st)
    if fn_a is None or fn_b is None:
        return None
    fn_a.name = "_f_a"
    fn_b.name = "_f_b"
    ast.fix_missing_locations(fn_a)
    ast.fix_missing_locations(fn_b)
    parts = sorted(set(imps))
    parts.append(ast.unparse(fn_a))
    parts.append(ast.unparse(fn_b))
    parts.append("def rule(x):\n    return _f_b(_f_a(x))")
    return "\n\n".join(parts) + "\n"


def propose_r2_azr_tasks(
    verified_programs: Sequence[str],
    train_tasks: Sequence[ArenaTask],
    executor: ToolExecutionProtocol,
    *,
    holdout_fingerprints: set[str] | frozenset[str],
    rng: random.Random,
    max_tasks: int = 16,
    generation: int = 1,
    llm_priority_programs: Sequence[str] = (),
    filter_obs_equiv_trivial: bool = True,
) -> list[ArenaTask]:
    """Generate up to `max_tasks` non-trivial verified AZR frontier tasks (compositions + AST mutations, Overlap == 0).

    When `filter_obs_equiv_trivial=True`, rejects any candidate solvable by minimal 12-basis
    `obs_equiv_search(concept_lib_code="")` alone so AZR forms a genuine stepping-stone frontier.
    """
    if (not verified_programs and not llm_priority_programs) or max_tasks <= 0:
        return []

    sample_lens: list[int] = []
    sample_min = 0
    sample_max = 9
    for t in train_tasks[:16]:
        for ex in t.view.train_examples:
            if isinstance(ex.inp, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in ex.inp):
                sample_lens.append(len(ex.inp))
                if ex.inp:
                    sample_min = min(sample_min, min(ex.inp))
                    sample_max = max(sample_max, max(ex.inp))
    min_l = max(3, min(sample_lens) if sample_lens else 4)
    max_l = min(14, max(sample_lens) if sample_lens else 10)
    lo_v = max(0, sample_min)
    hi_v = max(9, min(99, sample_max))

    def _make_suite(seed_offset: int) -> tuple[list[list[int]], list[list[int]]]:
        r = random.Random(rng.randint(1, 10**9) + seed_offset)
        tr_in = [[r.randint(lo_v, hi_v) for _ in range(r.randint(min_l, max_l))] for _ in range(8)]
        ood_in = [[r.randint(lo_v, hi_v) for _ in range(r.randint(min_l, max_l))] for _ in range(8)]
        return tr_in, ood_in

    cand_codes: list[str] = []
    seen_hashes: set[str] = set()

    def _push(code: str) -> None:
        if not code or "concept_lib" in code:
            return
        norm = _normalize_to_rule_entrypoint(code)
        if not norm:
            return
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if h not in seen_hashes:
            seen_hashes.add(h)
            cand_codes.append(norm)

    norm_llm = [n for p in llm_priority_programs if p and "concept_lib" not in p for n in [_normalize_to_rule_entrypoint(p)] if n]
    norm_all = [n for p in verified_programs if p and "concept_lib" not in p for n in [_normalize_to_rule_entrypoint(p)] if n]
    pool_a = norm_llm if norm_llm else norm_all
    pool_b = norm_all if norm_all else norm_llm

    # 1. Function compositions `f_b(f_a(x))` and `f_a(f_b(x))` (prioritizing non-trivial LLM solutions)
    comp_pairs: list[tuple[str, str]] = []
    for fa in pool_a[:12]:
        for fb in pool_b[:12]:
            if fa != fb:
                comp_pairs.append((fa, fb))
    rng.shuffle(comp_pairs)
    for fa, fb in comp_pairs[:48]:
        c1 = _compose_two_rules(fa, fb)
        if c1:
            _push(c1)
        c2 = _compose_two_rules(fb, fa)
        if c2:
            _push(c2)

    # 2. AST structural perturbations on non-trivial LLM solutions first, then all verified solutions
    for prog in pool_a + pool_b:
        for mut in _ast_mutate_constants_and_ops(prog, rng):
            _push(mut)
        _push(prog)

    existing_fps: set[str] = {t.view.train_fingerprint for t in train_tasks} | set(holdout_fingerprints)
    out_tasks: list[ArenaTask] = []

    for idx, rcode in enumerate(cand_codes):
        if len(out_tasks) >= int(max_tasks):
            break
        tr_in, ood_in = _make_suite(idx * 31 + generation * 997)
        tid = f"AZR_G{generation}_{len(out_tasks):02d}"
        task, reason = validate_azr_candidate_rule(
            rcode,
            tr_in,
            ood_in,
            executor=executor,
            task_id=tid,
            timeout_sec=2.0,
            max_case_ms=200.0,
            min_unique_outputs=4,
            holdout_fingerprints=holdout_fingerprints,
        )
        if task is None:
            continue
        if all(e.inp == e.out for e in task.view.train_examples):
            continue
        if task.view.train_fingerprint in existing_fps:
            continue

        # Non-trivial frontier filter: drop tasks solvable by minimal 12-basis `obs_equiv_search` alone
        if filter_obs_equiv_trivial:
            triv = search_program_obs_equiv(
                task.view.train_examples,
                concept_lib_code="",
                extra_hypotheses=(),
                max_depth=2,
                max_nodes=2000,
                timeout_sec=0.5,
            )
            if triv.found:
                continue

        existing_fps.add(task.view.train_fingerprint)
        out_tasks.append(task)

    return out_tasks


# ==============================================================================
# 4. Hybrid SolverGenome Execution & Fair 7-Arm Evaluator
# ==============================================================================


GenerateFn = Callable[[str, list[str], list[float], int, str | None], list[str]]
GrpoTrainFn = Callable[[list[dict[str, Any]], list[dict[str, str]], Path, Path | None, int, bool], dict[str, Any]]
SyntaxEvalFn = Callable[[Path | None, int], dict[str, Any]]


def _format_obs_search_code_for_concept_lib(
    s_res: Any,
    concept_lib_code: str,
) -> str:
    """When `obs_equiv_search` used promoted `concept_lib` functions, emit explicit `concept_lib.<fn>` calls
    so OS-isolated runtime tracing verifies genuine non-`None` contributions without local shadowing."""
    if not s_res.found or not s_res.code:
        return ""
    used = list(getattr(s_res, "used_concepts", []) or [])
    if not used or not concept_lib_code or not concept_lib_code.strip():
        return str(s_res.code)
    expr = str(getattr(s_res, "expression", "") or "").strip()
    if not expr:
        return str(s_res.code)
    rewritten_expr = expr
    for cname in sorted(used, key=len, reverse=True):
        rewritten_expr = re.sub(rf"(?<!\.)\b{re.escape(cname)}\s*\(", f"concept_lib.{cname}(", rewritten_expr)
    # Preserve any `_hyp_` helper defs if extra_hypotheses were also used
    helper_blocks: list[str] = []
    try:
        tree = ast.parse(str(s_res.code))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_hyp_"):
                helper_blocks.append(ast.unparse(node))
    except SyntaxError:
        pass
    parts = ["import concept_lib"] + helper_blocks + [f"def solve(x):\n    return {rewritten_expr}"]
    return "\n\n".join(parts) + "\n"


def _extract_subexpr_hypotheses(code: str, max_hyps: int = 3) -> list[str]:
    """Extract safe candidate function + top return expression from an LLM attempt for residual-budget repair."""
    hyps: list[str] = []
    if not code or not code.strip():
        return hyps
    if _audit_code_safety(code):
        hyps.append(code.strip())
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "solve" and len(node.args.args) == 1:
                arg_nm = node.args.args[0].arg
                for stmt in node.body:
                    if isinstance(stmt, ast.Return) and stmt.value is not None:
                        expr_s = ast.unparse(stmt.value)
                        if arg_nm != "x":
                            expr_s = re.sub(rf"\b{re.escape(arg_nm)}\b", "x", expr_s)
                        if expr_s and expr_s != "x" and _audit_code_safety(expr_s):
                            hyps.append(expr_s)
    except SyntaxError:
        pass
    dedup: list[str] = []
    for h in hyps:
        if h not in dedup:
            dedup.append(h)
        if len(dedup) >= max_hyps:
            break
    return dedup


def evaluate_arm_on_tasks(
    arm_name: str,
    tasks: Sequence[ArenaTask],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    *,
    budget: BudgetContract,
    generate_fn: GenerateFn | None,
    adapter_dir: str | None = None,
    concept_lib_code: str = "",
    use_search: bool = False,
    use_hybrid_repair: bool = False,
    use_llm: bool = True,
    seed: int = 0,
    enable_z3: bool = False,
    prompt_audit_sink: list[str] | None = None,
    cached_llm_outputs: dict[str, str] | None = None,
    inject_concept_summary_in_prompt: bool = False,
) -> dict[str, Any]:
    """Evaluate a single arm under strict `BudgetContract` and full `ConstitutionalJudge` verification.

    v2.0 Prompt-Clean default (`inject_concept_summary_in_prompt=False`): ZERO `concept_lib` prose is
    injected into LLM prompts; `concept_lib` extends `obs_equiv_search` DSL and `extra_hypotheses` repair only.
    """
    t0 = time.perf_counter()
    c_code = concept_lib_code or ""
    c_summary = (
        summarize_concept_lib_for_prompt(c_code, max_chars=budget.max_concept_prompt_chars)
        if (c_code and inject_concept_summary_in_prompt)
        else ""
    )
    assert len(c_summary) <= budget.max_concept_prompt_chars

    n = len(tasks)
    chosen_codes: list[str] = [""] * n
    source_tags: list[str] = ["none"] * n
    rem_nodes: list[int] = [budget.obs_search_max_nodes] * n
    rem_time: list[float] = [budget.obs_search_timeout_sec] * n
    search_nodes_used: list[int] = [0] * n
    llm_calls_used = 0

    # Phase 1: Deterministic Observational-Equivalence Search (50% budget when hybrid repair is active, else 100%)
    p1_node_cap = (budget.obs_search_max_nodes // 2) if use_hybrid_repair else budget.obs_search_max_nodes
    p1_time_cap = (budget.obs_search_timeout_sec * 0.5) if use_hybrid_repair else budget.obs_search_timeout_sec
    need_llm_indices: list[int] = []
    for idx, task in enumerate(tasks):
        if use_search:
            s_res = search_program_obs_equiv(
                task.view.train_examples,
                concept_lib_code=c_code,
                extra_hypotheses=(),
                max_depth=budget.obs_search_max_depth,
                max_nodes=p1_node_cap,
                timeout_sec=p1_time_cap,
            )
            search_nodes_used[idx] = s_res.nodes_explored
            rem_nodes[idx] = max(0, budget.obs_search_max_nodes - s_res.nodes_explored)
            rem_time[idx] = max(0.0, budget.obs_search_timeout_sec - s_res.elapsed_sec)
            if s_res.found and s_res.code:
                cand_code = _format_obs_search_code_for_concept_lib(s_res, c_code)
                v_tr = verify_candidate_train_only(task, cand_code, executor, concept_lib_code=c_code)
                if v_tr["train_all_passed"]:
                    chosen_codes[idx] = cand_code
                    source_tags[idx] = "obs_equiv_search"
                    continue
        if use_llm:
            need_llm_indices.append(idx)

    # Phase 2: Exactly 1 greedy LLM call (`max_llm_calls = 1`) for tasks unsolved by Phase 1
    llm_raw_by_idx: dict[int, str] = {}
    if use_llm and need_llm_indices and generate_fn is not None:
        prompts_to_run: list[str] = []
        run_indices: list[int] = []
        for idx in need_llm_indices:
            task = tasks[idx]
            p = build_blind_inductive_prompt(
                task, concept_summary=c_summary, max_concept_chars=budget.max_concept_prompt_chars
            )
            if prompt_audit_sink is not None:
                prompt_audit_sink.append(p)
            if cached_llm_outputs is not None and task.view.task_id in cached_llm_outputs:
                llm_raw_by_idx[idx] = cached_llm_outputs[task.view.task_id]
            else:
                run_indices.append(idx)
                prompts_to_run.append(p)
        if prompts_to_run:
            outs = generate_fn(
                f"eval_{arm_name}",
                prompts_to_run,
                [float(budget.eval_temperature)] * len(prompts_to_run),
                int(seed),
                adapter_dir,
            )
            llm_calls_used = len(prompts_to_run)
            for idx, raw in zip(run_indices, outs):
                llm_raw_by_idx[idx] = str(raw or "")

    # Phase 3: Extract LLM code; optionally apply residual-budget `extra_hypotheses` repair if train fails
    for idx in need_llm_indices:
        raw = llm_raw_by_idx.get(idx, "")
        code = extract_fenced_python_code(raw)
        chosen_codes[idx] = code
        source_tags[idx] = "llm"

        if use_hybrid_repair and code and rem_nodes[idx] >= 32 and rem_time[idx] >= 0.08:
            task = tasks[idx]
            v_tr = verify_candidate_train_only(task, code, executor, concept_lib_code=c_code)
            if not v_tr["train_all_passed"]:
                hyps = _extract_subexpr_hypotheses(code)
                if hyps:
                    r_res = search_program_obs_equiv(
                        task.view.train_examples,
                        concept_lib_code=c_code,
                        extra_hypotheses=hyps,
                        max_depth=1,
                        max_nodes=rem_nodes[idx],
                        timeout_sec=rem_time[idx],
                    )
                    search_nodes_used[idx] += r_res.nodes_explored
                    if r_res.found and r_res.code:
                        rep_code = _format_obs_search_code_for_concept_lib(r_res, c_code)
                        v_rep = verify_candidate_train_only(task, rep_code, executor, concept_lib_code=c_code)
                        if v_rep["train_all_passed"]:
                            chosen_codes[idx] = rep_code
                            source_tags[idx] = "hybrid_repair"

    # Authoritative ConstitutionalJudge verification + non-None concept_lib call tracing
    solved_ids: list[str] = []
    failure_cats: Counter[str] = Counter()
    source_solved: Counter[str] = Counter()
    concept_call_tasks: list[str] = []
    per_task: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks):
        code = chosen_codes[idx]
        if not code:
            failure_cats["SYNTAX_OR_SHIELD" if use_llm else "SEARCH_NOT_FOUND"] += 1
            per_task.append(
                {
                    "task_id": task.view.task_id,
                    "passed": False,
                    "failure_category": "SYNTAX_OR_SHIELD" if use_llm else "SEARCH_NOT_FOUND",
                    "source": source_tags[idx],
                    "traced_concepts": [],
                }
            )
            continue

        verdict = judge.verify_candidate(
            task,
            code,
            concept_lib_code=c_code,
            check_constitution=False,
        )
        passed = bool(verdict.passed)
        fcat = verdict.failure_category.value
        failure_cats[fcat] += 1
        traced: list[str] = []
        if passed:
            solved_ids.append(task.view.task_id)
            source_solved[source_tags[idx]] += 1
            if c_code and ("concept_lib." in code or any(f"def {line.split('(')[0].replace('def ', '').strip()}(" in code for line in c_code.splitlines() if line.startswith("def "))):
                v_tr = verify_candidate_train_only(task, code, executor, concept_lib_code=c_code)
                traced = list(v_tr.get("traced_concepts") or [])
                if not traced:
                    # Detect inlined promoted concept helper name from `obs_equiv_search`
                    for line in c_code.splitlines():
                        if line.startswith("def "):
                            fn_nm = line[4:].split("(", 1)[0].strip()
                            if fn_nm and f"{fn_nm}(" in code:
                                traced.append(fn_nm)
                if traced:
                    concept_call_tasks.append(task.view.task_id)

        per_task.append(
            {
                "task_id": task.view.task_id,
                "passed": passed,
                "failure_category": fcat,
                "source": source_tags[idx],
                "traced_concepts": traced,
            }
        )

    rate = round(len(solved_ids) / float(max(1, n)), 4)
    return {
        "arm_name": arm_name,
        "passed": len(solved_ids),
        "total": n,
        "pass_at_1": rate,
        "solved_ids": solved_ids,
        "failure_categories": dict(sorted(failure_cats.items())),
        "source_solved_breakdown": dict(sorted(source_solved.items())),
        "concept_lib_non_none_call_tasks": len(concept_call_tasks),
        "concept_lib_non_none_call_ids": concept_call_tasks,
        "llm_calls_used": llm_calls_used,
        "mean_search_nodes": round(statistics.mean(search_nodes_used), 2) if search_nodes_used else 0.0,
        "concept_summary_chars": len(c_summary),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "raw_llm_outputs": {tasks[i].view.task_id: llm_raw_by_idx[i] for i in llm_raw_by_idx},
        "per_task": per_task,
    }


# ==============================================================================
# 5. Complete 3-Generation Coevolution + Fair 7-Arm Orchestrator
# ==============================================================================


class R2CoevolutionEngine:
    """Domain-agnostic 3-generation LUFFY GRPO + SOAR + AST `concept_lib` + Obs-Equiv Hybrid Engine."""

    def __init__(
        self,
        *,
        model_name: str,
        checkpoint_dir: str | Path,
        budget: BudgetContract | None = None,
        quantize_4bit: bool = True,
        batch_size: int = 2,
        group_size: int = 4,
        rollout_temperature: float = 0.8,
        num_generations: int = 3,
        max_azr_per_gen: int = 16,
        lambda_sft: float = 0.05,
        inject_concept_summary_in_prompt: bool = False,
        use_soar_hindsight_sft: bool = False,
        seed: int = 0,
        generate_fn: GenerateFn | None = None,
        grpo_train_fn: GrpoTrainFn | None = None,
        syntax_eval_fn: SyntaxEvalFn | None = None,
    ) -> None:
        self.model_name = model_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.budget = budget or BudgetContract()
        self.quantize_4bit = bool(quantize_4bit)
        self.batch_size = min(4, max(1, int(batch_size)))
        self.group_size = int(group_size)
        self.rollout_temperature = float(rollout_temperature)
        self.num_generations = int(num_generations)
        self.max_azr_per_gen = int(max_azr_per_gen)
        self.lambda_sft = float(lambda_sft)
        self.inject_concept_summary_in_prompt = bool(inject_concept_summary_in_prompt)
        self.use_soar_hindsight_sft = bool(use_soar_hindsight_sft)
        self.seed = int(seed)

        self.judge = ConstitutionalJudge()
        self.executor = ToolExecutionProtocol()
        self.subproc_vram_logs: list[dict[str, Any]] = []
        self.all_train_prompts: list[str] = []
        self.all_eval_prompts: list[str] = []

        self._generate_fn = generate_fn or self._default_generate
        self._grpo_train_fn = grpo_train_fn or self._default_grpo_train
        self._syntax_eval_fn = syntax_eval_fn or self._default_syntax_eval

    def _record_vram(self, stage: str, vm: dict[str, Any], num_prompts: int, elapsed: float) -> None:
        self.subproc_vram_logs.append(
            {
                "stage": stage,
                "num_prompts": int(num_prompts),
                "parent_baseline_mb": float(vm.get("parent_baseline_nvidia_smi_mb", -1.0)),
                "after_exit_mb": float(vm.get("after_subprocess_exit_nvidia_smi_mb", -1.0)),
                "delta_mb": round(
                    float(vm.get("after_subprocess_exit_nvidia_smi_mb", 0.0))
                    - float(vm.get("parent_baseline_nvidia_smi_mb", 0.0)),
                    1,
                ),
                "peak_torch_allocated_mb": float(vm.get("peak_torch_allocated_mb", 0.0)),
                "peak_nvidia_smi_mb": float(vm.get("peak_nvidia_smi_mb", 0.0)),
                "elapsed_sec": round(float(elapsed), 2),
            }
        )

    def _default_generate(
        self,
        stage: str,
        prompts: list[str],
        temps: list[float],
        g_seed: int,
        adapter_dir: str | None,
    ) -> list[str]:
        if not prompts:
            return []
        chunk_size = 64
        n_chunks = (len(prompts) + chunk_size - 1) // chunk_size
        all_outs: list[str] = []
        for c_idx in range(n_chunks):
            s_i = c_idx * chunk_size
            e_i = min(len(prompts), s_i + chunk_size)
            c_p = prompts[s_i:e_i]
            c_t = temps[s_i:e_i]
            c_stage = stage if n_chunks == 1 else f"{stage}_c{c_idx + 1}of{n_chunks}"
            gen = generate_with_local_model_in_subprocess(
                self.model_name,
                c_p,
                adapter_dir=adapter_dir,
                temperatures=c_t,
                max_new_tokens=self.budget.max_new_tokens,
                batch_size=self.batch_size,
                seed=int(g_seed) + c_idx * 17,
                timeout_sec=1800.0,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                quantize_4bit=self.quantize_4bit,
            )
            vm = gen.get("vram_mb") or {}
            el = float(gen.get("elapsed_sec", 0.0))
            self._record_vram(c_stage, vm, len(c_p), el)
            print(
                f"      [{c_stage}] {len(c_p)} prompts in {el:.1f}s "
                f"(peak_proc={float(vm.get('peak_torch_allocated_mb', 0.0)):.1f} MiB, "
                f"peak_gpu={float(vm.get('peak_nvidia_smi_mb', 0.0)):.1f} MiB)",
                flush=True,
            )
            all_outs.extend(list(gen.get("outputs") or []))
        return all_outs

    def _default_grpo_train(
        self,
        groups: list[dict[str, Any]],
        sft_pairs: list[dict[str, str]],
        out_dir: Path,
        init_adapter_dir: Path | None,
        g_seed: int,
        allow_off_policy: bool,
    ) -> dict[str, Any]:
        rep = train_grpo_in_subprocess(
            self.model_name,
            groups,
            sft_pairs,
            out_dir,
            init_adapter_dir=init_adapter_dir,
            rank=8,
            alpha=16.0,
            lr=5e-5,
            weight_decay=0.01,
            grpo_epochs=2,
            eps=0.2,
            luffy_gamma=0.1,
            beta_kl=0.04,
            lambda_sft=self.lambda_sft,
            grad_accum=4,
            grad_clip_norm=1.0,
            max_seq_len=1024,
            seed=int(g_seed),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            quantize_4bit=self.quantize_4bit,
            allow_off_policy=bool(allow_off_policy),
            verify_roundtrip=True,
            timeout_sec=1800.0,
        )
        vm = rep.get("vram_mb") or {}
        self._record_vram(f"grpo_train_{out_dir.name}", vm, len(groups), float(rep.get("elapsed_sec", 0.0)))
        return rep

    def _default_syntax_eval(self, adapter_dir: Path | None, g_seed: int) -> dict[str, Any]:
        prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
        outs = self._default_generate(
            f"syntax_6_{adapter_dir.name if adapter_dir else 'base'}",
            prompts,
            [0.0] * len(prompts),
            g_seed,
            str(adapter_dir) if adapter_dir else None,
        )
        passed_ids: list[str] = []
        details: dict[str, str] = {}
        for t, raw in zip(SYNTAX_REGRESSION_TASKS, outs):
            code = extract_fenced_python_code(str(raw or ""))
            if not code:
                details[t["task_id"]] = "empty_code"
                continue
            ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
            if not ok_ast:
                details[t["task_id"]] = f"ast:{r_ast}"
                continue
            res = self.executor.execute_python_json(
                _SYNTAX_REG_WORKER,
                payload={"code": code, "cases": t["cases"]},
                policy=SandboxPolicy(
                    timeout_sec=3.0,
                    max_memory_mb=256,
                    max_processes=2,
                    allow_network=False,
                    trusted_solver_worker=True,
                ),
                use_solver_venv=False,
            )
            if res.ok and res.parsed_json and res.parsed_json.get("ok"):
                passed_ids.append(t["task_id"])
                details[t["task_id"]] = "PASS"
            else:
                details[t["task_id"]] = str((res.parsed_json or {}).get("error") or res.stderr or "failed")[:100]
        return {
            "passed_count": len(passed_ids),
            "total_count": len(SYNTAX_REGRESSION_TASKS),
            "pass_rate": round(len(passed_ids) / max(1, len(SYNTAX_REGRESSION_TASKS)), 4),
            "passed_ids": passed_ids,
            "details": details,
        }

    def _save_checkpoint(self, name: str, data: dict[str, Any]) -> str:
        p = self.checkpoint_dir / f"{name}.json"
        txt = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)
        p.write_text(txt, encoding="utf-8")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:12]
        (self.checkpoint_dir / f"{name}.sha256").write_text(sha, encoding="utf-8")
        return sha

    def _load_checkpoint(self, name: str) -> dict[str, Any] | None:
        p = self.checkpoint_dir / f"{name}.json"
        sp = self.checkpoint_dir / f"{name}.sha256"
        if not (p.is_file() and sp.is_file()):
            return None
        txt = p.read_text(encoding="utf-8")
        actual = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:12]
        if actual != sp.read_text(encoding="utf-8").strip():
            return None
        return json.loads(txt)

    def _build_syntax_anchor_sft_pairs(self) -> list[dict[str, str]]:
        anchors = build_default_syntax_anchors()
        return [
            {
                "prompt": build_prompt_from_examples(a.input_schema, a.train_examples),
                "completion": f"```python\n{a.solution_code.strip()}\n```",
            }
            for a in anchors
        ]

    def run_coevolution_branch(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        holdout_fingerprints: set[str] | frozenset[str],
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run the 3-generation main coevolution branch (`G_0 -> G_1 -> G_2 -> G_3`)."""
        rng = random.Random(self.seed + 20261128)
        syntax_sft = self._build_syntax_anchor_sft_pairs()
        replay_archive = SOARReplayArchive()

        concepts: list[ConceptRecord] = []
        concept_lib_code = ""
        current_adapter_dir: Path | None = None
        verified_archive: dict[str, tuple[ArenaTask, str]] = {}
        azr_seed_programs: list[str] = []
        llm_solved_train_ids: set[str] = set()
        generation_logs: list[dict[str, Any]] = []
        total_azr_overlap = 0

        for gen in range(1, self.num_generations + 1):
            ckpt_name = f"coev_gen_{gen}"
            cached = self._load_checkpoint(ckpt_name) if resume else None
            if cached is not None:
                ad_path = Path(cached["adapter_dir"]) if cached.get("adapter_dir") else None
                if ad_path is None or (ad_path / "adapter_weights.safetensors").is_file():
                    print(f"  [Coev Gen {gen}/{self.num_generations}] Resumed verified checkpoint {ckpt_name}.", flush=True)
                    concepts = [ConceptRecord.from_dict(c) for c in (cached.get("concepts_state") or [])]
                    concept_lib_code = assemble_concept_lib_source(concepts)
                    current_adapter_dir = ad_path
                    llm_solved_train_ids = set(cached.get("llm_solved_train_ids") or [])
                    for tid, code_s in (cached.get("verified_train_solutions") or {}).items():
                        for t in train_tasks:
                            if t.view.task_id == tid:
                                verified_archive[tid] = (t, code_s)
                                break
                    generation_logs.append(cached["gen_summary"])
                    continue

            t_gen = time.perf_counter()
            print(f"  [Coev Gen {gen}/{self.num_generations}] Starting 5-step coevolution...", flush=True)

            # ---- Step 1: Wake-Search (`obs_equiv_search` + dynamic `concept_lib`) ----
            step1_solved: dict[str, str] = {}
            step1_self_contained: dict[str, str] = {}
            for task in train_tasks:
                s_res = search_program_obs_equiv(
                    task.view.train_examples,
                    concept_lib_code=concept_lib_code,
                    extra_hypotheses=(),
                    max_depth=self.budget.obs_search_max_depth,
                    max_nodes=self.budget.obs_search_max_nodes,
                    timeout_sec=self.budget.obs_search_timeout_sec,
                )
                if s_res.found and s_res.code:
                    cand_code = _format_obs_search_code_for_concept_lib(s_res, concept_lib_code)
                    v = verify_candidate_train_only(task, cand_code, self.executor, concept_lib_code=concept_lib_code)
                    if v["train_all_passed"]:
                        step1_solved[task.view.task_id] = cand_code
                        step1_self_contained[task.view.task_id] = str(s_res.code)
                        verified_archive[task.view.task_id] = (task, cand_code)
                        if s_res.code not in azr_seed_programs:
                            azr_seed_programs.append(s_res.code)

            # ---- Step 2: Non-Trivial AZR Frontier Self-Generation (compositions + AST mutations) ----
            llm_only_progs = [
                code
                for tid, (_, code) in verified_archive.items()
                if (tid in llm_solved_train_ids) and ("concept_lib" not in code)
            ]
            seed_progs = list(azr_seed_programs) + [
                code for _, code in verified_archive.values() if "concept_lib" not in code
            ]
            azr_tasks = propose_r2_azr_tasks(
                seed_progs,
                train_tasks,
                self.executor,
                holdout_fingerprints=holdout_fingerprints,
                rng=rng,
                max_tasks=self.max_azr_per_gen,
                generation=gen,
                llm_priority_programs=llm_only_progs,
                filter_obs_equiv_trivial=True,
            )
            azr_overlap = sum(1 for t in azr_tasks if t.view.train_fingerprint in holdout_fingerprints)
            total_azr_overlap += azr_overlap

            # ---- Step 3: FULL Train 64 + Non-Trivial AZR On-Policy Rollouts (`G = 4, temp = 0.8`) ----
            # v2.0: NEVER exclude Step-1 solved tasks; keep ALL LLM prompts 100% prompt-clean (`concept_summary=""`)
            focus_tasks: list[ArenaTask] = list(train_tasks) + list(azr_tasks)
            c_summary = (
                summarize_concept_lib_for_prompt(concept_lib_code, max_chars=self.budget.max_concept_prompt_chars)
                if self.inject_concept_summary_in_prompt
                else ""
            )
            focus_prompts = [
                build_blind_inductive_prompt(
                    t, concept_summary=c_summary, max_concept_chars=self.budget.max_concept_prompt_chars
                )
                for t in focus_tasks
            ]
            self.all_train_prompts.extend(focus_prompts)

            rep_prompts = [p for p in focus_prompts for _ in range(self.group_size)]
            rep_temps = [self.rollout_temperature] * len(rep_prompts)
            raw_rollouts = self._generate_fn(
                f"coev_g{gen}_rollouts",
                rep_prompts,
                rep_temps,
                self.seed + gen * 1000,
                str(current_adapter_dir) if current_adapter_dir else None,
            )

            grpo_groups: list[dict[str, Any]] = []
            gen_new_hindsight = 0
            azr_solved_ids: set[str] = set()
            hindsight_budget = 24 if self.use_soar_hindsight_sft else 0
            hindsight_tried = 0
            train_task_id_set = {t.view.task_id for t in train_tasks}

            for i, task in enumerate(focus_tasks):
                chunk_raw = raw_rollouts[i * self.group_size : (i + 1) * self.group_size]
                comps: list[str] = []
                rews: list[float] = []
                offs: list[bool] = []
                any_on_policy_pass = False

                for raw in chunk_raw:
                    code = extract_fenced_python_code(str(raw or ""))
                    v = verify_candidate_train_only(task, code, self.executor, concept_lib_code=concept_lib_code)
                    comp_txt = f"```python\n{code}\n```" if code else str(raw or "").strip()
                    comps.append(comp_txt)
                    rews.append(float(v["reward"]))
                    offs.append(False)

                    if v["train_all_passed"]:
                        any_on_policy_pass = True
                        if not (
                            task.view.task_id in step1_solved
                            and "concept_lib." in step1_solved[task.view.task_id]
                            and "concept_lib." not in code
                        ):
                            verified_archive[task.view.task_id] = (task, code)
                        if "concept_lib" not in code and code not in azr_seed_programs:
                            azr_seed_programs.append(code)
                        if task.view.task_id in train_task_id_set:
                            llm_solved_train_ids.add(task.view.task_id)
                        else:
                            azr_solved_ids.add(task.view.task_id)
                        replay_archive.add(
                            SOARTrajectory.create(
                                kind="verified_success",
                                task_id=task.view.task_id,
                                input_schema=task.view.input_schema,
                                train_examples=[(e.inp, e.out) for e in task.view.train_examples],
                                solution_code=code,
                                used_concepts=v["traced_concepts"],
                                source_generation=gen,
                            )
                        )
                    elif self.use_soar_hindsight_sft and v["reward"] == 0.05 and code and hindsight_tried < hindsight_budget:
                        hindsight_tried += 1
                        tr_in = [e.inp for e in task.view.train_examples]
                        ood_in = tr_in[:4]
                        hs_traj, _ = relabel_failed_candidate_hindsight(
                            code,
                            tr_in,
                            ood_in,
                            executor=self.executor,
                            concept_lib_code=(concept_lib_code if concept_lib_code else None),
                            source_task_id=task.view.task_id,
                            input_schema=task.view.input_schema,
                            source_generation=gen,
                            forbid_identity=True,
                        )
                        if hs_traj is not None:
                            hs_fp = hashlib.sha256(
                                json.dumps([[x, y] for x, y in hs_traj.train_examples], separators=(",", ":")).encode("utf-8")
                            ).hexdigest()[:16]
                            if hs_fp not in holdout_fingerprints and replay_archive.add(hs_traj):
                                gen_new_hindsight += 1

                # LUFFY Pure-Local Off-Policy Injection (v2.0: STRICTLY when on-policy 0/4 AND Step-1 obs_equiv_search found verified self-contained solution)
                if (not any_on_policy_pass) and (task.view.task_id in step1_self_contained):
                    off_code = step1_self_contained[task.view.task_id]
                    comps.append(f"```python\n{off_code.strip()}\n```")
                    rews.append(1.0)
                    offs.append(True)

                grpo_groups.append(
                    {
                        "task_id": task.view.task_id,
                        "prompt": focus_prompts[i],
                        "completions": comps,
                        "rewards": rews,
                        "is_off_policy": offs,
                    }
                )

            # ---- Step 4: Deterministic AST Mechanical Concept Mining (Single-Key Dedup + Anti-Unification) ----
            mine_res = mine_ast_concepts_with_five_gates(
                list(verified_archive.values()),
                concepts,
                self.executor,
                generation=gen,
                min_ast_nodes=15,
                min_reuse=2,
                max_new_per_gen=4,
            )
            concepts = mine_res["concepts"]
            concept_lib_code = mine_res["concept_lib_code"]
            if concept_lib_code:
                (self.checkpoint_dir / f"concept_lib_gen_{gen}.py").write_text(concept_lib_code, encoding="utf-8")

            c_summary_after = (
                summarize_concept_lib_for_prompt(concept_lib_code, max_chars=self.budget.max_concept_prompt_chars)
                if self.inject_concept_summary_in_prompt
                else ""
            )

            for r_task, r_code, r_traced in mine_res["refactored_solutions"]:
                verified_archive[r_task.view.task_id] = (r_task, r_code)
                replay_archive.add(
                    SOARTrajectory.create(
                        kind="verified_success",
                        task_id=f"REF_{r_task.view.task_id}",
                        input_schema=r_task.view.input_schema,
                        train_examples=[(e.inp, e.out) for e in r_task.view.train_examples],
                        solution_code=r_code,
                        used_concepts=r_traced,
                        source_generation=gen,
                    )
                )

            # ---- Step 5: Pure-GRPO + Verified-Only LUFFY + Syntax-Anchor-Only Auxiliary SFT (`lambda_sft=0.05`) ----
            sft_pairs: list[dict[str, str]] = list(syntax_sft)
            hindsight_sft_mixed = 0
            if self.use_soar_hindsight_sft:
                soar_batch = replay_archive.sample_mixed_batch(
                    rng, batch_size=18, success_ratio=0.55, hindsight_ratio=0.45, anchor_ratio=0.0, prioritize_concept_lib=True
                )
                for traj in soar_batch:
                    if traj.kind == "hindsight_relabel":
                        hindsight_sft_mixed += 1
                    p_str = build_prompt_from_examples(
                        traj.input_schema,
                        traj.train_examples,
                        concept_summary=(c_summary_after if (self.inject_concept_summary_in_prompt and traj.used_concepts) else ""),
                        max_concept_chars=self.budget.max_concept_prompt_chars,
                    )
                    sft_pairs.append({"prompt": p_str, "completion": f"```python\n{traj.solution_code.strip()}\n```"})

            next_adapter_dir = self.checkpoint_dir / f"adapter_coev_gen_{gen}"
            train_rep = self._grpo_train_fn(
                grpo_groups,
                sft_pairs,
                next_adapter_dir,
                current_adapter_dir,
                self.seed + gen * 3001,
                True,  # allow_off_policy = True (LUFFY)
            )
            current_adapter_dir = next_adapter_dir

            # Every-generation `6/6` basic syntax regression check
            syn_rep = self._syntax_eval_fn(current_adapter_dir, self.seed + gen * 5003)

            train_solved_ids = sorted(tid for tid in verified_archive if tid in train_task_id_set)
            gs = train_rep.get("grpo_stats") or {}
            st = train_rep.get("safetensors_adapter") or {}
            li = train_rep.get("lora_info") or {}
            gen_summary = {
                "generation": gen,
                "elapsed_sec": round(time.perf_counter() - t_gen, 2),
                "step1_obs_search_train_solved": len(step1_solved),
                "train_64_verified_archive_solved": len(train_solved_ids),
                "train_64_solved_ids": train_solved_ids,
                "azr_generated_count": len(azr_tasks),
                "azr_solved_count": len(azr_solved_ids),
                "azr_holdout_overlap": azr_overlap,
                "soar_new_hindsight_count": gen_new_hindsight,
                "soar_hindsight_sft_pairs_mixed": hindsight_sft_mixed,
                "replay_archive_size": len(replay_archive),
                "concept_lib_total_count": len(concepts),
                "concept_lib_promoted_new": mine_res["promoted_new"],
                "concept_lib_pruned": mine_res["pruned_names"],
                "concept_lib_train_regression": mine_res["train_regression_count"],
                "concept_lib_summary_chars": len(c_summary_after),
                "grpo_active_groups": int(gs.get("active_groups", 0)),
                "grpo_skipped_zero_var": int(gs.get("skipped_zero_var_groups", 0)),
                "luffy_off_policy_injected": int(gs.get("off_policy_injected", 0)),
                "sft_pairs_count": int(gs.get("sft_pairs_count", 0)),
                "loss_start": gs.get("loss_start", 0.0),
                "loss_end": gs.get("loss_end", 0.0),
                "mean_kl": gs.get("mean_kl", 0.0),
                "max_abs_weight_delta": li.get("max_abs_weight_delta", 0.0),
                "safetensors_sha256": str(st.get("weights_sha256", ""))[:12],
                "safetensors_roundtrip_exact": bool(st.get("roundtrip_exact", False)),
                "safetensors_roundtrip_max_abs_diff": st.get("roundtrip_max_abs_diff", -1.0),
                "syntax_6_passed": int(syn_rep.get("passed_count", 0)),
                "syntax_6_total": int(syn_rep.get("total_count", 6)),
            }
            generation_logs.append(gen_summary)
            ckpt_sha = self._save_checkpoint(
                ckpt_name,
                {
                    "generation": gen,
                    "adapter_dir": str(current_adapter_dir),
                    "concepts_state": [c.to_dict() for c in concepts],
                    "llm_solved_train_ids": sorted(llm_solved_train_ids),
                    "verified_train_solutions": {
                        tid: code for tid, (_, code) in verified_archive.items() if tid in train_task_id_set
                    },
                    "gen_summary": gen_summary,
                },
            )
            gen_summary["checkpoint_sha256"] = ckpt_sha
            print(
                f"    -> Coev Gen {gen}: TrainSolved={len(train_solved_ids)}/64 (step1={len(step1_solved)}), "
                f"AZR={len(azr_solved_ids)}/{len(azr_tasks)}, Concepts={len(concepts)} (+{len(mine_res['promoted_new'])}), "
                f"GRPO_act={gen_summary['grpo_active_groups']} (LUFFY_off={gen_summary['luffy_off_policy_injected']}), "
                f"dW={gen_summary['max_abs_weight_delta']}, CkptExact={gen_summary['safetensors_roundtrip_exact']}, "
                f"Syn={gen_summary['syntax_6_passed']}/6",
                flush=True,
            )

        return {
            "final_adapter_dir": str(current_adapter_dir) if current_adapter_dir else None,
            "final_concepts": [c.to_dict() for c in concepts],
            "final_concept_lib_code": concept_lib_code,
            "generations": generation_logs,
            "total_azr_overlap": total_azr_overlap,
        }

    def run_rlvr_train_only_ablation_branch(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run 3 identical generations of pure on-policy Train-only GRPO (`ablation_rlvr_train_only`).

        Strictly NO AZR, NO `obs_equiv_search`, NO `concept_lib`, NO LUFFY off-policy, NO SOAR hindsight.
        Only Train 64 on-policy `G = 4, temp = 0.8` rollouts + 6 generic syntax anchors.
        """
        syntax_sft = self._build_syntax_anchor_sft_pairs()
        current_adapter_dir: Path | None = None
        gen_logs: list[dict[str, Any]] = []
        tr_prompts = [build_blind_inductive_prompt(t) for t in train_tasks]

        for gen in range(1, self.num_generations + 1):
            ckpt_name = f"rlvr_only_gen_{gen}"
            cached = self._load_checkpoint(ckpt_name) if resume else None
            if cached is not None:
                ad_path = Path(cached["adapter_dir"]) if cached.get("adapter_dir") else None
                if ad_path is None or (ad_path / "adapter_weights.safetensors").is_file():
                    print(f"  [RLVR-Only Gen {gen}/{self.num_generations}] Resumed verified checkpoint.", flush=True)
                    current_adapter_dir = ad_path
                    gen_logs.append(cached["gen_summary"])
                    continue

            t_g = time.perf_counter()
            print(f"  [RLVR-Only Gen {gen}/{self.num_generations}] On-policy Train 64 rollouts (G={self.group_size})...", flush=True)
            self.all_train_prompts.extend(tr_prompts)
            rep_prompts = [p for p in tr_prompts for _ in range(self.group_size)]
            raw_rollouts = self._generate_fn(
                f"rlvr_g{gen}_rollouts",
                rep_prompts,
                [self.rollout_temperature] * len(rep_prompts),
                self.seed + 50000 + gen * 1000,
                str(current_adapter_dir) if current_adapter_dir else None,
            )

            groups: list[dict[str, Any]] = []
            solved_cnt = 0
            for i, task in enumerate(train_tasks):
                chunk = raw_rollouts[i * self.group_size : (i + 1) * self.group_size]
                comps: list[str] = []
                rews: list[float] = []
                any_p = False
                for raw in chunk:
                    code = extract_fenced_python_code(str(raw or ""))
                    v = verify_candidate_train_only(task, code, self.executor, concept_lib_code="")
                    comps.append(f"```python\n{code}\n```" if code else str(raw or "").strip())
                    rews.append(float(v["reward"]))
                    if v["train_all_passed"]:
                        any_p = True
                if any_p:
                    solved_cnt += 1
                groups.append(
                    {
                        "task_id": task.view.task_id,
                        "prompt": tr_prompts[i],
                        "completions": comps,
                        "rewards": rews,
                        "is_off_policy": [False] * len(comps),
                    }
                )

            next_ad = self.checkpoint_dir / f"adapter_rlvr_only_gen_{gen}"
            train_rep = self._grpo_train_fn(
                groups,
                syntax_sft,
                next_ad,
                current_adapter_dir,
                self.seed + 53000 + gen * 1000,
                False,  # allow_off_policy = False (pure on-policy RLVR)
            )
            current_adapter_dir = next_ad
            gs = train_rep.get("grpo_stats") or {}
            st = train_rep.get("safetensors_adapter") or {}
            li = train_rep.get("lora_info") or {}
            summary = {
                "generation": gen,
                "elapsed_sec": round(time.perf_counter() - t_g, 2),
                "train_64_rollout_solved": solved_cnt,
                "grpo_active_groups": int(gs.get("active_groups", 0)),
                "off_policy_injected": int(gs.get("off_policy_injected", 0)),
                "loss_start": gs.get("loss_start", 0.0),
                "loss_end": gs.get("loss_end", 0.0),
                "mean_kl": gs.get("mean_kl", 0.0),
                "max_abs_weight_delta": li.get("max_abs_weight_delta", 0.0),
                "safetensors_sha256": str(st.get("weights_sha256", ""))[:12],
                "safetensors_roundtrip_exact": bool(st.get("roundtrip_exact", False)),
            }
            gen_logs.append(summary)
            self._save_checkpoint(
                ckpt_name,
                {"generation": gen, "adapter_dir": str(current_adapter_dir), "gen_summary": summary},
            )
            print(
                f"    -> RLVR-Only Gen {gen}: TrainSolved={solved_cnt}/64, GRPO_act={summary['grpo_active_groups']}, "
                f"dW={summary['max_abs_weight_delta']}, CkptExact={summary['safetensors_roundtrip_exact']}",
                flush=True,
            )

        return {
            "final_adapter_dir": str(current_adapter_dir) if current_adapter_dir else None,
            "generations": gen_logs,
        }

    def run_fair_seven_arm_evaluation(
        self,
        holdout_tasks: Sequence[ArenaTask],
        *,
        coev_result: dict[str, Any],
        rlvr_only_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Run ALL 7 arms on Sealed Hold-out under identical `BudgetContract` (RFC §4)."""
        evolved_ad = coev_result.get("final_adapter_dir")
        evolved_clib = str(coev_result.get("final_concept_lib_code") or "")
        rlvr_ad = rlvr_only_result.get("final_adapter_dir")

        arms: dict[str, dict[str, Any]] = {}

        # 1. `G_0`: frozen theta_0, empty concept_lib, LLM 1-shot only
        arms["G_0"] = evaluate_arm_on_tasks(
            "G_0",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=self._generate_fn,
            adapter_dir=None,
            concept_lib_code="",
            use_search=False,
            use_hybrid_repair=False,
            use_llm=True,
            seed=self.seed,
            prompt_audit_sink=self.all_eval_prompts,
        )
        g0_cached_raw = dict(arms["G_0"].get("raw_llm_outputs") or {})

        # 2. `G_0_hybrid`: frozen theta_0, empty concept_lib, minimal 12-basis search + LLM 1-shot (reuses deterministic greedy G_0 outputs)
        arms["G_0_hybrid"] = evaluate_arm_on_tasks(
            "G_0_hybrid",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=self._generate_fn,
            adapter_dir=None,
            concept_lib_code="",
            use_search=True,
            use_hybrid_repair=True,
            use_llm=True,
            seed=self.seed,
            prompt_audit_sink=self.all_eval_prompts,
            cached_llm_outputs=g0_cached_raw,
        )

        # 3. `G_k`: evolved Delta_theta_k + evolved concept_lib + hybrid solver_genome (prompt-clean)
        arms["G_k"] = evaluate_arm_on_tasks(
            "G_k",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=self._generate_fn,
            adapter_dir=evolved_ad,
            concept_lib_code=evolved_clib,
            use_search=True,
            use_hybrid_repair=True,
            use_llm=True,
            seed=self.seed,
            prompt_audit_sink=self.all_eval_prompts,
            inject_concept_summary_in_prompt=self.inject_concept_summary_in_prompt,
        )
        gk_cached_raw = dict(arms["G_k"].get("raw_llm_outputs") or {}) if not self.inject_concept_summary_in_prompt else None

        # 4. `ablation_rlvr_train_only`: pure on-policy Train-only GRPO (3 gens), empty concept_lib, LLM 1-shot only
        arms["ablation_rlvr_train_only"] = evaluate_arm_on_tasks(
            "ablation_rlvr_train_only",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=self._generate_fn,
            adapter_dir=rlvr_ad,
            concept_lib_code="",
            use_search=False,
            use_hybrid_repair=False,
            use_llm=True,
            seed=self.seed,
            prompt_audit_sink=self.all_eval_prompts,
            inject_concept_summary_in_prompt=False,
        )

        # 5. `ablation_no_concept_lib`: evolved Delta_theta_k, concept_lib stripped to empty, hybrid kept
        arms["ablation_no_concept_lib"] = evaluate_arm_on_tasks(
            "ablation_no_concept_lib",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=self._generate_fn,
            adapter_dir=evolved_ad,
            concept_lib_code="",
            use_search=True,
            use_hybrid_repair=True,
            use_llm=True,
            seed=self.seed,
            prompt_audit_sink=self.all_eval_prompts,
            cached_llm_outputs=gk_cached_raw,
            inject_concept_summary_in_prompt=False,
        )

        # 6. `ablation_no_weight_update`: frozen theta_0 (`lora_scale=0.0` equiv), evolved concept_lib + hybrid kept
        arms["ablation_no_weight_update"] = evaluate_arm_on_tasks(
            "ablation_no_weight_update",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=self._generate_fn,
            adapter_dir=None,
            concept_lib_code=evolved_clib,
            use_search=True,
            use_hybrid_repair=True,
            use_llm=True,
            seed=self.seed,
            prompt_audit_sink=self.all_eval_prompts,
            cached_llm_outputs=(g0_cached_raw if not self.inject_concept_summary_in_prompt else None),
            inject_concept_summary_in_prompt=self.inject_concept_summary_in_prompt,
        )

        # 7. `no_llm_pure_search`: ZERO LLM, obs_equiv_search + evolved concept_lib only
        arms["no_llm_pure_search"] = evaluate_arm_on_tasks(
            "no_llm_pure_search",
            holdout_tasks,
            self.judge,
            self.executor,
            budget=self.budget,
            generate_fn=None,
            adapter_dir=None,
            concept_lib_code=evolved_clib,
            use_search=True,
            use_hybrid_repair=False,
            use_llm=False,
            seed=self.seed,
        )

        # Strip verbose raw_llm_outputs before returning JSON report and compute diffs vs G_k
        gk_rate = float(arms["G_k"]["pass_at_1"])
        gk_cnt = int(arms["G_k"]["passed"])
        cleaned: dict[str, Any] = {}
        for k, v in arms.items():
            entry = {ek: ev for ek, ev in v.items() if ek != "raw_llm_outputs"}
            entry["delta_gk_minus_arm_count"] = gk_cnt - int(v["passed"])
            entry["delta_gk_minus_arm_pt"] = round((gk_rate - float(v["pass_at_1"])) * 100.0, 2)
            cleaned[k] = entry
        return cleaned

    def evaluate_gate4_transfer(
        self,
        transfer_suites: Sequence[tuple[str, Sequence[ArenaTask], bool]],
        *,
        coev_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate Gate 4 catastrophic-forgetting zero + cross-domain transfer (`G_0` vs `G_k`).

        Each suite tuple is `(suite_name, tasks, enable_z3)`.
        """
        evolved_ad = coev_result.get("final_adapter_dir")
        syn_g0 = self._syntax_eval_fn(None, self.seed + 91001)
        syn_gk = self._syntax_eval_fn(Path(evolved_ad) if evolved_ad else None, self.seed + 91002)

        suites_out: dict[str, Any] = {}
        all_non_regressing = (syn_gk.get("passed_count", 0) == 6) and (syn_g0.get("passed_count", 0) == 6)

        for s_name, s_tasks, use_z3 in transfer_suites:
            r_g0 = evaluate_arm_on_tasks(
                f"gate4_{s_name}_G0",
                s_tasks,
                self.judge,
                self.executor,
                budget=self.budget,
                generate_fn=self._generate_fn,
                adapter_dir=None,
                concept_lib_code="",
                use_search=False,
                use_hybrid_repair=False,
                use_llm=True,
                seed=self.seed,
                enable_z3=use_z3,
            )
            r_gk = evaluate_arm_on_tasks(
                f"gate4_{s_name}_Gk",
                s_tasks,
                self.judge,
                self.executor,
                budget=self.budget,
                generate_fn=self._generate_fn,
                adapter_dir=evolved_ad,
                concept_lib_code="",
                use_search=False,
                use_hybrid_repair=False,
                use_llm=True,
                seed=self.seed,
                enable_z3=use_z3,
            )
            delta_pt = round((float(r_gk["pass_at_1"]) - float(r_g0["pass_at_1"])) * 100.0, 2)
            ok_suite = delta_pt >= -2.0
            if not ok_suite:
                all_non_regressing = False
            suites_out[s_name] = {
                "total": len(s_tasks),
                "enable_z3": bool(use_z3),
                "G_0_passed": r_g0["passed"],
                "G_0_rate": r_g0["pass_at_1"],
                "G_k_passed": r_gk["passed"],
                "G_k_rate": r_gk["pass_at_1"],
                "delta_gk_minus_g0_pt": delta_pt,
                "within_minus_2pt_gate": ok_suite,
                "G_0_solved_ids": r_g0["solved_ids"],
                "G_k_solved_ids": r_gk["solved_ids"],
            }

        return {
            "syntax_6_G0": syn_g0,
            "syntax_6_Gk": syn_gk,
            "transfer_suites": suites_out,
            "gate4_all_passed": all_non_regressing,
        }

    def audit_zero_eval_leak(self, holdout_tasks: Sequence[ArenaTask]) -> tuple[bool, list[str]]:
        """Verify `EvalLeak == 0` over ALL prompts emitted during training/evolution."""
        return verify_zero_eval_leak(self.all_train_prompts, holdout_tasks)
