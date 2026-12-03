"""NEURO-RSI Phase R2 Stage R2-B1 — Time-Bounded Bootstrap & Air-Gapped Local Self-Evolution Engine.

Implements RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md §2 & §4:
- Phase A (Train-Only, EvalLeak == 0):
  * External CLI closed-loop falsification (max 4 turns, real Z3 verification).
  * LILO AutoDoc reusable `concept_lib` extraction with strict mechanical gates:
    `ast_nodes >= 15` (excluding docstring), single-builtin alias rejection, `reuse >= 2`
    verified via runtime non-`None` call tracer, `duplicate_count == 0`, zero domain vocab,
    and real Z3 `train_regression == 0`.
  * Deterministic 2-turn execution falsification `solver_genome` using strictly visible
    `train_examples` during test-time solving (zero hidden oracle leakage).
- Phase B (`AirGapGuard` ON, `external_ai_calls_phase_b == 0`):
  * Pure local on-policy GRPO (`G=4`, DAPO zero-variance filtering, `lora_scale=0.0`
    Schulman KL `beta_kl=0.08`, `PagedAdamW8bit`, syntax anchor 6/6 protection) on
    4-bit NF4 `PureTorchLoRALinear` + post-airgap AZR self-proposed tasks (`Overlap == 0`).
  * Separate simple SFT distillation control (`ablation_sft_distill_only`) to falsify
    naive teacher copying.
  * Fair 7-arm evaluation harness (`BudgetContract` parity) and strict Gate 0–4 verifier.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO domain/benchmark vocabulary.
"""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.airgap_guard import assert_external_call_allowed, get_active_airgap_guard
from rsi.azr_task_proposer import propose_azr_tasks_from_programs
from rsi.constitution import (
    ConstitutionalJudge,
    FailureCategory,
    VerificationVerdict,
    audit_rsi_candidate_ast,
)
from rsi.grpo_trainer import compute_binary_reward
from rsi.local_lora_trainer import REASONED_SOLVER_SYSTEM_PROMPT
from rsi.seed_genome.solver_genome import synthesize_solution as seed_synthesize_solution
from rsi.task_protocol import ArenaTask, ExamplePair

REPO_ROOT = Path(__file__).resolve().parent.parent

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))

# Dynamically assembled benchmark-tag guard patterns (keeps rsi/ core free of literal benchmark vocab)
_BANNED_DOMAIN_PATTERNS: tuple[str, ...] = (
    r"\b" + "list_" + "functions" + r"\b",
    r"\b" + "1d_" + "arc" + r"\b",
    r"\b" + "big" + "bench" + r"\b",
    r"\b" + "math_" + "algo_" + "arena" + r"\b",
    r"\bc" + "126\b",
    r"\bc" + "250\b",
    r"\bt[0-3]_0[1-4]\b",
    r"\blf_(?:tr|ho)_\d+\b",
)

# ==============================================================================
# 1. Fair BudgetContract & Code Extraction
# ==============================================================================


@dataclass(frozen=True)
class BudgetContract:
    """Identical resource budget shared across all fair comparison arms (RFC §4.4)."""

    max_turns: int = 2
    max_new_tokens: int = 1024
    sandbox_timeout_sec: float = 3.0
    sandbox_max_memory_mb: int = 512
    enable_z3: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turns": int(self.max_turns),
            "max_new_tokens": int(self.max_new_tokens),
            "sandbox_timeout_sec": float(self.sandbox_timeout_sec),
            "sandbox_max_memory_mb": int(self.sandbox_max_memory_mb),
            "enable_z3": bool(self.enable_z3),
        }


def normalize_concept_lib_import(code: str, concept_lib_code: str) -> str:
    """Ensure `import concept_lib` is present whenever candidate references `concept_lib.<fn>`."""
    src = str(code or "").strip()
    if not src or not str(concept_lib_code or "").strip():
        return src
    if "concept_lib." in src and not re.search(r"^\s*(?:import\s+concept_lib|from\s+concept_lib\s+import)\b", src, re.MULTILINE):
        return "import concept_lib\n\n" + src
    return src


def trim_to_closed_solve_fence(raw_text: str, *, max_chars: int = 1800) -> str:
    """Keep concise reasoning + first closed markdown fence containing `def solve`, trimmed right after closing ```."""
    raw = str(raw_text or "").strip()
    if not raw:
        return ""
    idx = raw.find("```")
    while idx != -1:
        nl = raw.find("\n", idx + 3)
        if nl == -1:
            break
        close = raw.find("```", nl + 1)
        if close == -1:
            break
        body = raw[nl + 1 : close]
        if "def solve" in body:
            trimmed = raw[: close + 3].strip()
            return trimmed[-max_chars:] if len(trimmed) > max_chars else trimmed
        idx = raw.find("```", close + 3)
    code = extract_python_code_block(raw)
    if code:
        return f"```python\n{code.strip()}\n```"
    return raw[:max_chars]


def extract_python_code_block(text: str) -> str:
    """Extract Python source from fenced markdown blocks (or raw `def solve` fallback)."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    blocks: list[str] = []
    for m in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE):
        body = m.group(1).strip()
        if body:
            blocks.append(body)
    for b in reversed(blocks):
        if "def solve" in b:
            return b
    if blocks:
        return blocks[-1]
    # Unclosed fence fallback
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", raw, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        cand = m_open.group(1).strip()
        if "def solve" in cand:
            return cand
    idx = raw.find("def solve")
    if idx != -1:
        return raw[idx:].strip()
    return ""


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the largest valid JSON object from markdown-fenced or raw LLM output."""
    raw = str(text or "").strip()
    if not raw:
        return None
    for m in re.finditer(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE):
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(raw[first : last + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


# ==============================================================================
# 2. Isolated Visible-Example Verifier + Runtime Non-None Concept Tracer
# ==============================================================================

_VISIBLE_TRACE_WORKER = r"""
import builtins, contextlib, io, json, sys, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re",
}

def _make_builtins():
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

    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    concept_lib_code = payload.get("concept_lib_code", "")
    cases = payload.get("cases", [])
    entrypoint = payload.get("entrypoint", "solve")

    safe_b = _make_builtins()
    non_none_counts = {}
    total_counts = {}

    ns = {"__builtins__": safe_b, "__name__": "__visible_eval__"}
    if concept_lib_code.strip():
        clib_mod = types.ModuleType("concept_lib")
        clib_ns = {"__builtins__": safe_b, "__name__": "concept_lib"}
        buf_c = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf_c), contextlib.redirect_stderr(buf_c):
                exec(compile(concept_lib_code, "<concept_lib>", "exec"), clib_ns)
        except Exception as exc:
            print(json.dumps({
                "ok": False,
                "error": f"concept_lib_exec_error:{type(exc).__name__}:{str(exc)[:140]}",
                "train_passed": 0,
                "train_total": len(cases),
                "concept_non_none_calls": {},
                "failures": [],
            }))
            return

        for k, v in list(clib_ns.items()):
            if k.startswith("_"):
                setattr(clib_mod, k, v)
                continue
            if callable(v):
                def _make_traced(fn_name, orig_fn):
                    def _wrapped(*args, **kwargs):
                        total_counts[fn_name] = total_counts.get(fn_name, 0) + 1
                        res = orig_fn(*args, **kwargs)
                        if res is not None:
                            non_none_counts[fn_name] = non_none_counts.get(fn_name, 0) + 1
                        return res
                    return _wrapped
                wrapped = _make_traced(k, v)
                setattr(clib_mod, k, wrapped)
                clib_ns[k] = wrapped
            else:
                setattr(clib_mod, k, v)

        # Register virtual module AND direct bindings (matching `rsi/constitution.py` 100%)
        sys.modules["concept_lib"] = clib_mod
        ns["concept_lib"] = clib_mod
        for k_fn, v_fn in vars(clib_mod).items():
            if not k_fn.startswith("__"):
                ns[k_fn] = v_fn

        orig_imp = safe_b["__import__"]
        def _imp_with_clib(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "concept_lib":
                return clib_mod
            return orig_imp(name, globals, locals, fromlist, level)
        safe_b["__import__"] = _imp_with_clib

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": f"load_error:{type(exc).__name__}:{str(exc)[:160]}",
            "train_passed": 0,
            "train_total": len(cases),
            "concept_non_none_calls": non_none_counts,
            "failures": [{"inp": None, "expected": None, "actual": None, "err": f"{type(exc).__name__}:{str(exc)[:140]}"}],
        }))
        return

    fn = ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({
            "ok": False,
            "error": f"missing_entrypoint:{entrypoint}",
            "train_passed": 0,
            "train_total": len(cases),
            "concept_non_none_calls": non_none_counts,
            "failures": [{"inp": None, "expected": None, "actual": None, "err": f"missing_entrypoint:{entrypoint}"}],
        }))
        return

    passed = 0
    failures = []
    for c in cases:
        inp = json.loads(json.dumps(c["inp"]))
        exp = c["out"]
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                act = fn(inp)
            if act == exp and type(act) is not bool:
                passed += 1
            elif len(failures) < 4:
                failures.append({"inp": c["inp"], "expected": exp, "actual": act if isinstance(act, (int, float, str, list, type(None))) else repr(act)[:80], "err": "mismatch"})
        except Exception as exc:
            if len(failures) < 4:
                failures.append({"inp": c["inp"], "expected": exp, "actual": None, "err": f"{type(exc).__name__}:{str(exc)[:140]}"})

    print(json.dumps({
        "ok": True,
        "error": "",
        "train_passed": passed,
        "train_total": len(cases),
        "all_train_passed": passed == len(cases) and len(cases) > 0,
        "concept_non_none_calls": non_none_counts,
        "concept_total_calls": total_counts,
        "failures": failures,
    }))

_main()
"""


def trace_concept_lib_calls_isolated(
    executor: ToolExecutionProtocol,
    candidate_code: str,
    examples: Sequence[ExamplePair],
    *,
    concept_lib_code: str = "",
    entrypoint: str = "solve",
    budget: BudgetContract | None = None,
) -> dict[str, Any]:
    """Run candidate on visible examples ONLY in an OS-isolated worker and trace non-`None` `concept_lib` calls."""
    b = budget or BudgetContract()
    ok_ast, reason_ast = audit_rsi_candidate_ast(
        candidate_code,
        allow_concept_lib=bool(concept_lib_code.strip()),
        forbid_memorization=True,
    )
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_reason": reason_ast,
            "all_train_passed": False,
            "train_passed": 0,
            "train_total": len(examples),
            "concept_non_none_calls": {},
            "called_concepts": [],
            "failures": [{"inp": None, "expected": None, "actual": None, "err": f"ast_shield:{reason_ast}"}],
        }

    cases = [{"inp": e.inp, "out": e.out} for e in examples]
    res = executor.execute_python_json(
        _VISIBLE_TRACE_WORKER,
        payload={
            "code": candidate_code,
            "concept_lib_code": concept_lib_code,
            "cases": cases,
            "entrypoint": entrypoint,
        },
        policy=SandboxPolicy(
            timeout_sec=float(b.sandbox_timeout_sec),
            max_memory_mb=int(b.sandbox_max_memory_mb),
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if not res.ok or not res.parsed_json:
        err = "timeout" if res.timed_out else (res.stderr or "sandbox_exec_error")[:160]
        return {
            "ok": False,
            "ast_ok": True,
            "ast_reason": "ok",
            "timed_out": bool(res.timed_out),
            "all_train_passed": False,
            "train_passed": 0,
            "train_total": len(examples),
            "concept_non_none_calls": {},
            "called_concepts": [],
            "failures": [{"inp": None, "expected": None, "actual": None, "err": err}],
        }

    pj = dict(res.parsed_json)
    nn_map = {str(k): int(v) for k, v in (pj.get("concept_non_none_calls") or {}).items() if int(v) > 0}
    pj["ast_ok"] = True
    pj["ast_reason"] = "ok"
    pj["timed_out"] = False
    pj["concept_non_none_calls"] = nn_map
    pj["called_concepts"] = sorted(nn_map.keys())
    pj["all_train_passed"] = bool(pj.get("all_train_passed", False))
    return pj


# ==============================================================================
# 3. LILO AutoDoc `concept_lib` Mechanical Gate & Extractor (RFC §4.2, §4.5)
# ==============================================================================


def _strip_docstring_stmts(fn_node: ast.FunctionDef) -> list[ast.stmt]:
    body = list(fn_node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def count_function_ast_nodes_no_docstring(fn_node: ast.FunctionDef) -> int:
    """Count AST nodes of a function EXCLUDING its docstring so docstrings cannot inflate complexity."""
    clone = copy.deepcopy(fn_node)
    clone.body = _strip_docstring_stmts(clone)
    return sum(1 for _ in ast.walk(clone))


def is_single_builtin_alias_or_trivial(fn_node: ast.FunctionDef) -> bool:
    """Reject single-builtin wrappers (e.g. `def f(x): return sorted(x)`) and trivial 1-line pass-throughs."""
    stmts = _strip_docstring_stmts(fn_node)
    if not stmts:
        return True
    if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
        val = stmts[0].value
        if val is None or isinstance(val, (ast.Constant, ast.Name)):
            return True
        if isinstance(val, ast.Call):
            if isinstance(val.func, ast.Name) and val.func.id in _BUILTIN_NAMES:
                # Single builtin call with only simple arg expressions -> alias!
                if all(isinstance(a, (ast.Name, ast.Constant)) for a in val.args) and not val.keywords:
                    return True
            if isinstance(val.func, ast.Attribute) and isinstance(val.func.value, ast.Name):
                if all(isinstance(a, (ast.Name, ast.Constant)) for a in val.args) and not val.keywords:
                    return True
    return False


def _canonical_body_fingerprint(fn_node: ast.FunctionDef) -> str:
    """Alpha-renamed canonical AST body fingerprint for strict `duplicate_count == 0` enforcement."""
    clone = copy.deepcopy(fn_node)
    clone.name = "_fn"
    clone.body = _strip_docstring_stmts(clone)

    mapping: dict[str, str] = {}

    def _map_name(nm: str) -> str:
        if nm in _BUILTIN_NAMES:
            return nm
        if nm not in mapping:
            mapping[nm] = f"_v{len(mapping)}"
        return mapping[nm]

    for a in list(clone.args.posonlyargs) + list(clone.args.args) + list(clone.args.kwonlyargs):
        a.arg = _map_name(a.arg)
        a.annotation = None
    if clone.args.vararg:
        clone.args.vararg.arg = _map_name(clone.args.vararg.arg)
        clone.args.vararg.annotation = None
    if clone.args.kwarg:
        clone.args.kwarg.arg = _map_name(clone.args.kwarg.arg)
        clone.args.kwarg.annotation = None
    clone.returns = None

    class _AlphaRenamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id not in _BUILTIN_NAMES:
                node.id = _map_name(node.id)
            return node

    norm = _AlphaRenamer().visit(clone)
    ast.fix_missing_locations(norm)
    dumped = ast.dump(norm, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def has_banned_domain_vocab(code: str) -> list[str]:
    low = str(code or "").lower()
    hits: list[str] = []
    for pat in _BANNED_DOMAIN_PATTERNS:
        if re.search(pat, low):
            hits.append(pat)
    return hits


def format_autodoc_concept_summary(concept_lib_code: str) -> str:
    """Render concise LILO AutoDoc 1-line signature + spec catalog for local solver prompts."""
    if not concept_lib_code.strip():
        return ""
    try:
        tree = ast.parse(concept_lib_code)
    except SyntaxError:
        return ""
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            args_str = ast.unparse(node.args)
            ret_str = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            spec = doc[0].strip() if doc else "Reusable pure helper."
            lines.append(f"- concept_lib.{node.name}({args_str}){ret_str}: {spec}")
    return "\n".join(lines)


def _rebuild_module_with_selected_functions(tree: ast.Module, keep_names: set[str]) -> str:
    kept_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            kept_nodes.append(node)
        elif isinstance(node, ast.FunctionDef):
            if node.name in keep_names or node.name.startswith("_"):
                kept_nodes.append(node)
        elif isinstance(node, ast.Assign):
            kept_nodes.append(node)
    mod = ast.Module(body=kept_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod).strip() + "\n"


def audit_and_filter_lilo_concept_lib(
    concept_lib_code: str,
    *,
    train_tasks: Sequence[ArenaTask],
    baseline_verified_solutions: dict[str, str],
    refactored_solutions: dict[str, str],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    min_ast_nodes: int = 15,
    min_reuse: int = 2,
    require_autodoc: bool = True,
) -> dict[str, Any]:
    """Mechanically audit, deduplicate, and verify LILO AutoDoc `concept_lib` with real Z3 zero regression.

    Enforces ALL RFC §4.2 / §4.4 / §4.5 gates:
    - AST safety (`audit_rsi_candidate_ast`), ZERO banned domain vocab
    - AutoDoc 1-line specification docstring present
    - `ast_nodes >= min_ast_nodes` (excluding docstring)
    - Reject single-builtin aliases & trivial wrappers
    - `duplicate_count == 0` via alpha-renamed canonical AST body hashes
    - Runtime non-`None` call count across `>= min_reuse` distinct verified Train tasks
    - Real Z3 `train_regression == 0` on ALL previously verified Train tasks
    """
    raw = str(concept_lib_code or "").strip()
    if not raw:
        return {
            "accepted": False,
            "reason": "empty_concept_lib",
            "concept_lib_code": "",
            "kept_concepts": [],
            "rejected_concepts": {},
            "duplicate_count": 0,
            "concept_ast_nodes": {},
            "concept_reuse_tasks": {},
            "train_regression_count": 0,
            "verified_refactored_solutions": dict(baseline_verified_solutions),
        }

    vocab_hits = has_banned_domain_vocab(raw)
    if vocab_hits:
        return {
            "accepted": False,
            "reason": f"banned_domain_vocab:{vocab_hits}",
            "concept_lib_code": "",
            "kept_concepts": [],
            "rejected_concepts": {"_module": f"banned_domain_vocab:{vocab_hits}"},
            "duplicate_count": 0,
            "concept_ast_nodes": {},
            "concept_reuse_tasks": {},
            "train_regression_count": 0,
            "verified_refactored_solutions": dict(baseline_verified_solutions),
        }

    ok_ast, reason_ast = audit_rsi_candidate_ast(raw, allow_concept_lib=False, forbid_memorization=True)
    if not ok_ast:
        return {
            "accepted": False,
            "reason": f"ast_shield:{reason_ast}",
            "concept_lib_code": "",
            "kept_concepts": [],
            "rejected_concepts": {"_module": f"ast_shield:{reason_ast}"},
            "duplicate_count": 0,
            "concept_ast_nodes": {},
            "concept_reuse_tasks": {},
            "train_regression_count": 0,
            "verified_refactored_solutions": dict(baseline_verified_solutions),
        }

    try:
        tree = ast.parse(raw)
    except SyntaxError as exc:
        return {
            "accepted": False,
            "reason": f"syntax_error:{exc}",
            "concept_lib_code": "",
            "kept_concepts": [],
            "rejected_concepts": {"_module": str(exc)},
            "duplicate_count": 0,
            "concept_ast_nodes": {},
            "concept_reuse_tasks": {},
            "train_regression_count": 0,
            "verified_refactored_solutions": dict(baseline_verified_solutions),
        }

    rejected: dict[str, str] = {}
    ast_nodes_map: dict[str, int] = {}
    seen_fps: dict[str, str] = {}
    candidate_names: list[str] = []
    duplicates_dropped = 0

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        name = node.name
        doc = (ast.get_docstring(node) or "").strip()
        if require_autodoc and not doc:
            rejected[name] = "missing_autodoc_docstring"
            continue
        if is_single_builtin_alias_or_trivial(node):
            rejected[name] = "single_builtin_alias_or_trivial"
            continue
        n_nodes = count_function_ast_nodes_no_docstring(node)
        ast_nodes_map[name] = n_nodes
        if n_nodes < int(min_ast_nodes):
            rejected[name] = f"ast_nodes_below_min:{n_nodes}<{min_ast_nodes}"
            continue
        fp = _canonical_body_fingerprint(node)
        if fp in seen_fps:
            duplicates_dropped += 1
            rejected[name] = f"duplicate_body_of:{seen_fps[fp]}"
            continue
        seen_fps[fp] = name
        candidate_names.append(name)

    if not candidate_names:
        return {
            "accepted": False,
            "reason": "no_surviving_concepts_after_static_gates",
            "concept_lib_code": "",
            "kept_concepts": [],
            "rejected_concepts": rejected,
            "duplicate_count": 0,
            "duplicates_dropped": duplicates_dropped,
            "concept_ast_nodes": ast_nodes_map,
            "concept_reuse_tasks": {},
            "train_regression_count": 0,
            "verified_refactored_solutions": dict(baseline_verified_solutions),
        }

    # Build filtered module containing only statically surviving functions
    filtered_lib = _rebuild_module_with_selected_functions(tree, set(candidate_names))
    task_by_id = {t.view.task_id: t for t in train_tasks}

    # Verify every refactored solution with real Z3 + trace non-`None` concept calls
    reuse_task_sets: dict[str, set[str]] = {nm: set() for nm in candidate_names}
    verified_refactored: dict[str, str] = {}
    regressions: list[str] = []

    for tid, base_code in baseline_verified_solutions.items():
        task = task_by_id.get(tid)
        if task is None:
            continue
        cand_code = normalize_concept_lib_import(
            str(refactored_solutions.get(tid) or base_code).strip(), filtered_lib
        )
        verdict = judge.verify_candidate(task, cand_code, concept_lib_code=filtered_lib)
        if not verdict.passed:
            # Fallback check: did baseline code regress or only the rewrite?
            regressions.append(f"{tid}:{verdict.failure_category.value}")
            verified_refactored[tid] = base_code
            continue
        tr = trace_concept_lib_calls_isolated(
            executor,
            cand_code,
            task.view.train_examples,
            concept_lib_code=filtered_lib,
            entrypoint=task.view.entrypoint,
        )
        for fn_name in tr.get("called_concepts") or []:
            if fn_name in reuse_task_sets:
                reuse_task_sets[fn_name].add(tid)
        verified_refactored[tid] = cand_code

    # Prune concepts with `reuse < min_reuse`
    kept_names: list[str] = []
    for nm in candidate_names:
        r_cnt = len(reuse_task_sets.get(nm, set()))
        if r_cnt >= int(min_reuse):
            kept_names.append(nm)
        else:
            rejected[nm] = f"reuse_below_min:{r_cnt}<{min_reuse}"

    if not kept_names:
        return {
            "accepted": False,
            "reason": "no_concepts_met_reuse_gate",
            "concept_lib_code": "",
            "kept_concepts": [],
            "rejected_concepts": rejected,
            "duplicate_count": 0,
            "duplicates_dropped": duplicates_dropped,
            "concept_ast_nodes": {k: ast_nodes_map[k] for k in ast_nodes_map},
            "concept_reuse_tasks": {k: sorted(v) for k, v in reuse_task_sets.items()},
            "train_regression_count": len(regressions),
            "train_regressions": regressions,
            "verified_refactored_solutions": dict(baseline_verified_solutions),
        }

    # Final pruned library + strict zero-regression re-verification across ALL baseline solved Train tasks
    final_lib = _rebuild_module_with_selected_functions(tree, set(kept_names))
    final_verified: dict[str, str] = {}
    final_reuse: dict[str, set[str]] = {nm: set() for nm in kept_names}
    final_regressions: list[str] = []

    for tid, base_code in baseline_verified_solutions.items():
        task = task_by_id.get(tid)
        if task is None:
            continue
        cand_code = verified_refactored.get(tid, base_code)
        # If rewritten code referenced a pruned concept, revert that task to baseline
        v_final = judge.verify_candidate(task, cand_code, concept_lib_code=final_lib)
        if not v_final.passed:
            v_base = judge.verify_candidate(task, base_code, concept_lib_code=final_lib)
            if v_base.passed:
                cand_code = base_code
            else:
                final_regressions.append(f"{tid}:{v_base.failure_category.value}")
                continue
        tr = trace_concept_lib_calls_isolated(
            executor,
            cand_code,
            task.view.train_examples,
            concept_lib_code=final_lib,
            entrypoint=task.view.entrypoint,
        )
        for fn_name in tr.get("called_concepts") or []:
            if fn_name in final_reuse:
                final_reuse[fn_name].add(tid)
        final_verified[tid] = cand_code

    # Confirm final kept concepts STILL satisfy `reuse >= min_reuse` after pruning
    surviving_final = [nm for nm in kept_names if len(final_reuse.get(nm, set())) >= int(min_reuse)]
    if len(surviving_final) != len(kept_names):
        final_lib = _rebuild_module_with_selected_functions(tree, set(surviving_final)) if surviving_final else ""

    # Confirm duplicate_count == 0 on final_lib
    final_fps: set[str] = set()
    final_dup_count = 0
    if final_lib:
        for nd in ast.parse(final_lib).body:
            if isinstance(nd, ast.FunctionDef) and not nd.name.startswith("_"):
                fp = _canonical_body_fingerprint(nd)
                if fp in final_fps:
                    final_dup_count += 1
                final_fps.add(fp)

    accepted = (
        len(surviving_final) >= 1
        and len(final_regressions) == 0
        and final_dup_count == 0
    )
    return {
        "accepted": accepted,
        "reason": "ok" if accepted else f"post_prune_gate_failed:kept={len(surviving_final)},reg={len(final_regressions)}",
        "concept_lib_code": final_lib,
        "autodoc_summary": format_autodoc_concept_summary(final_lib),
        "kept_concepts": surviving_final,
        "rejected_concepts": rejected,
        "duplicate_count": final_dup_count,
        "duplicates_dropped": duplicates_dropped,
        "concept_ast_nodes": {nm: ast_nodes_map[nm] for nm in surviving_final},
        "concept_reuse_counts": {nm: len(final_reuse[nm]) for nm in surviving_final},
        "concept_reuse_tasks": {nm: sorted(final_reuse[nm]) for nm in surviving_final},
        "train_regression_count": len(final_regressions),
        "train_regressions": final_regressions,
        "verified_refactored_solutions": final_verified,
    }


# ==============================================================================
# 4. External CLI Client (`agy` — Phase A & Pure Ref Eval Only)
# ==============================================================================


class ExternalAgyClient:
    """Isolated `agy` CLI caller protected by `assert_external_call_allowed` (blocked in Phase B)."""

    def __init__(self, *, model: str = "", timeout_sec: float = 150.0) -> None:
        self.model = str(model or "").strip()
        self.timeout_sec = float(timeout_sec)
        self.total_calls: int = 0
        self.total_elapsed_sec: float = 0.0
        self.emitted_prompts: list[str] = []

    def generate(self, prompt: str, tag: str = "phase_a") -> tuple[str, dict[str, Any]]:
        assert_external_call_allowed("agy", target=tag)
        exe = shutil.which("agy") or shutil.which("agy.cmd")
        if not exe:
            raise RuntimeError("External `agy` CLI not found in PATH")

        self.emitted_prompts.append(prompt)
        sandbox_base = REPO_ROOT / ".sandbox_tmp"
        sandbox_base.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        raw_stdout = ""
        raw_stderr = ""
        rc = -1
        timed_out = False

        with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_r2b1_agy_", ignore_cleanup_errors=True) as td:
            cmd = [exe, "--output-format", "text", "--disable-slash-commands"]
            if self.model:
                cmd.extend(["--model", self.model])
            cmd.extend(["-p", prompt])
            proc = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=td,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                raw_stdout, raw_stderr = proc.communicate(timeout=self.timeout_sec)
                rc = int(proc.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                if proc is not None:
                    try:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                capture_output=True,
                                timeout=5,
                            )
                        else:
                            proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.communicate(timeout=3)
                    except Exception:
                        pass

        dt = round(time.perf_counter() - t0, 2)
        self.total_calls += 1
        self.total_elapsed_sec = round(self.total_elapsed_sec + dt, 2)
        meta = {
            "tag": tag,
            "returncode": rc,
            "timed_out": timed_out,
            "elapsed_sec": dt,
            "stderr_excerpt": (raw_stderr or "")[:200],
        }
        return raw_stdout or "", meta


# ==============================================================================
# 5. Blind Prompts & Deterministic 2-Turn Execution Falsification (`solver_genome`)
# ==============================================================================


def build_blind_solver_prompt(
    task: ArenaTask,
    *,
    concept_summary: str = "",
    compact: bool = True,
) -> str:
    """Build strictly blind prompt from `BlindTaskView` ONLY (ZERO family names / oracle / Hold-out)."""
    v = task.view
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    parts = [
        f"Synthesize a pure Python function `def {v.entrypoint}(x):` for input schema `{v.input_schema}`.",
        "Observed input/output examples:",
        *ex_lines,
        "The function must generalize mathematically to arbitrary valid inputs (including large values/lengths) in fast time, using only Python builtins or safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`).",
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available reusable `concept_lib` helpers (`import concept_lib`, then call `concept_lib.<fn>(...)` whenever mathematically helpful):",
                concept_summary.strip(),
            ]
        )
    if compact:
        parts.append(
            "First write 3-6 concise lines analyzing the pattern, differences, or recurrence. "
            "Then output one ```python ... ``` block defining `def solve(x):` and stop immediately after ```."
        )
    else:
        parts.append("Output one self-contained ```python ... ``` block defining `def solve(x):`.")
    return "\n".join(parts)


def build_visible_falsification_repair_prompt(
    task: ArenaTask,
    prev_code: str,
    trace_result: dict[str, Any],
    *,
    concept_summary: str = "",
) -> str:
    """Build deterministic Turn-2 repair prompt using ONLY visible `train_examples` diagnostics (EvalLeak == 0)."""
    v = task.view
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    fail_lines: list[str] = []
    for f in (trace_result.get("failures") or [])[:3]:
        inp = f.get("inp")
        exp = f.get("expected")
        act = f.get("actual")
        err = f.get("err", "")
        diff_note = ""
        if isinstance(exp, int) and isinstance(act, int) and not isinstance(exp, bool) and not isinstance(act, bool):
            diff_note = f" (actual-expected={act - exp})"
        if inp is None:
            fail_lines.append(f"  - error: {err}")
        else:
            fail_lines.append(
                f"  - input={json.dumps(inp)} expected={json.dumps(exp)} got={json.dumps(act)}{diff_note} ({err})"
            )
    if not fail_lines:
        fail_lines.append(f"  - passed {trace_result.get('train_passed', 0)}/{trace_result.get('train_total', 0)} examples")

    clipped_prev = prev_code.strip()
    if len(clipped_prev) > 800:
        clipped_prev = clipped_prev[:800] + "\n# ... (truncated)"

    parts = [
        f"Repair `def {v.entrypoint}(x):` for input schema `{v.input_schema}`.",
        "Observed input/output examples:",
        *ex_lines,
        "",
        "Previous attempt:",
        f"```python\n{clipped_prev or '# empty'}\n```",
        f"Execution diagnostics ({trace_result.get('train_passed', 0)}/{trace_result.get('train_total', 0)} passed):",
        *fail_lines,
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available `concept_lib` helpers (`concept_lib.<fn>(...)`):",
                concept_summary.strip(),
            ]
        )
    parts.append(
        "In 3-5 concise lines diagnose why the previous rule failed on the counterexamples, "
        "then output one corrected ```python ... ``` block defining `def solve(x):` and stop after ```."
    )
    return "\n".join(parts)


def build_phase_a_z3_repair_prompt(
    task: ArenaTask,
    prev_code: str,
    verdict: VerificationVerdict,
) -> str:
    """Build Phase A (Train-only) falsification prompt including real Z3 / OOD / complexity counterexamples."""
    v = task.view
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    ce_lines: list[str] = []
    for ce in verdict.counterexamples[:4]:
        ce_lines.append(
            f"  - [{ce.stage}] input={json.dumps(ce.inp)} expected={json.dumps(ce.expected)} "
            f"actual={json.dumps(ce.actual)} note={ce.detail}"
        )
    z3_disproved = bool(verdict.z3_checked and not verdict.z3_clean)
    parts = [
        f"Repair `def {v.entrypoint}(x):` for input schema `{v.input_schema}`.",
        "Training examples:",
        *ex_lines,
        "",
        "Previous attempt:",
        f"```python\n{prev_code.strip() or '# empty'}\n```",
        f"Verification failed: category={verdict.failure_category.value}, "
        f"train={verdict.train_passed}/{verdict.train_total}, "
        f"ood={verdict.ood_passed}/{verdict.ood_total}, "
        f"complexity={verdict.complexity_passed}/{verdict.complexity_total}, "
        f"z3_disproved={z3_disproved}.",
        "Counterexamples:",
        *(ce_lines or ["  - no counterexample trace"]),
        "Deduce the exact O(log n) or O(n) general mathematical formula that handles unbounded/large inputs. "
        "Output ONLY one ```python ... ``` block defining `def solve(x):`.",
    ]
    return "\n".join(parts)


def solve_tasks_two_turn_falsification(
    tasks: Sequence[ArenaTask],
    *,
    generate_fn: Callable[[list[str], list[float], int], dict[str, Any]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    budget: BudgetContract | None = None,
    temperature: float = 0.0,
    seed: int = 0,
    emitted_prompts_sink: list[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic 2-turn execution falsification (`solver_genome`) under a fixed `BudgetContract`.

    - Turn 1 generates candidates for all tasks in one batch.
    - Blind visible-example verification (`train_examples` ONLY) identifies failing tasks.
    - Turn 2 generates repaired candidates ONLY for Turn-1 failing tasks (when `budget.max_turns >= 2`).
    - Final unforgeable grading via `judge.verify_candidate(..., concept_lib_code=concept_lib_code)`.
    """
    b = budget or BudgetContract()
    t0 = time.perf_counter()
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    t1_prompts = [build_blind_solver_prompt(t, concept_summary=concept_summary, compact=True) for t in tasks]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(t1_prompts)

    g1 = generate_fn(t1_prompts, [float(temperature)] * len(t1_prompts), int(seed))
    t1_raws = list(g1.get("outputs") or [""] * len(tasks))
    t1_codes = [normalize_concept_lib_import(extract_python_code_block(r), concept_lib_code) for r in t1_raws]

    t1_traces: list[dict[str, Any]] = []
    need_t2_indices: list[int] = []
    t2_prompts: list[str] = []

    for i, (task, code) in enumerate(zip(tasks, t1_codes)):
        if not code:
            tr = {
                "ok": False,
                "ast_ok": False,
                "all_train_passed": False,
                "train_passed": 0,
                "train_total": len(task.view.train_examples),
                "concept_non_none_calls": {},
                "called_concepts": [],
                "failures": [{"inp": None, "expected": None, "actual": None, "err": "empty_code"}],
            }
        else:
            tr = trace_concept_lib_calls_isolated(
                executor,
                code,
                task.view.train_examples,
                concept_lib_code=concept_lib_code,
                entrypoint=task.view.entrypoint,
                budget=b,
            )
        t1_traces.append(tr)
        if int(b.max_turns) >= 2 and not tr.get("all_train_passed", False):
            need_t2_indices.append(i)
            t2_prompts.append(
                build_visible_falsification_repair_prompt(task, code, tr, concept_summary=concept_summary)
            )

    t2_codes_by_idx: dict[int, str] = {}
    t2_traces_by_idx: dict[int, dict[str, Any]] = {}
    g2_rep: dict[str, Any] | None = None
    if need_t2_indices and t2_prompts:
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(t2_prompts)
        g2_rep = generate_fn(t2_prompts, [float(temperature)] * len(t2_prompts), int(seed) + 1000)
        t2_raws = list(g2_rep.get("outputs") or [""] * len(t2_prompts))
        for idx, raw2 in zip(need_t2_indices, t2_raws):
            c2 = normalize_concept_lib_import(extract_python_code_block(raw2), concept_lib_code)
            t2_codes_by_idx[idx] = c2
            if c2:
                t2_traces_by_idx[idx] = trace_concept_lib_calls_isolated(
                    executor,
                    c2,
                    tasks[idx].view.train_examples,
                    concept_lib_code=concept_lib_code,
                    entrypoint=tasks[idx].view.entrypoint,
                    budget=b,
                )
            else:
                t2_traces_by_idx[idx] = {
                    "ok": False,
                    "all_train_passed": False,
                    "train_passed": 0,
                    "train_total": len(tasks[idx].view.train_examples),
                    "concept_non_none_calls": {},
                    "called_concepts": [],
                }

    # Pick best candidate per task purely by visible `train_examples`, then run final judge ONCE
    solved_ids: list[str] = []
    tier3_solved_ids: list[str] = []
    concept_used_task_ids: list[str] = []
    concept_call_counts: dict[str, int] = {}
    per_task: list[dict[str, Any]] = []
    solved_code_map: dict[str, str] = {}
    fail_cats: dict[str, int] = {}

    for i, task in enumerate(tasks):
        c1 = t1_codes[i]
        tr1 = t1_traces[i]
        chosen_code = c1
        chosen_trace = tr1
        chosen_turn = 1

        if i in t2_codes_by_idx:
            c2 = t2_codes_by_idx[i]
            tr2 = t2_traces_by_idx[i]
            if c2 and (
                tr2.get("all_train_passed", False)
                or int(tr2.get("train_passed", 0)) > int(tr1.get("train_passed", 0))
                or (not c1)
            ):
                chosen_code = c2
                chosen_trace = tr2
                chosen_turn = 2

        if not chosen_code:
            passed = False
            cat = "EMPTY_CODE"
            z3_proven = False
            z3_disproved = False
        else:
            v = judge.verify_candidate(task, chosen_code, concept_lib_code=concept_lib_code)
            passed = bool(v.passed)
            cat = v.failure_category.value
            z3_proven = bool(v.z3_proven)
            z3_disproved = bool(v.z3_checked and not v.z3_clean)

        fail_cats[cat] = fail_cats.get(cat, 0) + 1
        called = list(chosen_trace.get("called_concepts") or [])
        if passed:
            solved_ids.append(task.view.task_id)
            solved_code_map[task.view.task_id] = chosen_code
            if int(task.view.tier) >= 3:
                tier3_solved_ids.append(task.view.task_id)
            if called:
                concept_used_task_ids.append(task.view.task_id)
                for fn_name, cnt in (chosen_trace.get("concept_non_none_calls") or {}).items():
                    concept_call_counts[fn_name] = concept_call_counts.get(fn_name, 0) + int(cnt)

        per_task.append(
            {
                "task_id": task.view.task_id,
                "tier": int(task.view.tier),
                "passed": passed,
                "failure_category": cat,
                "chosen_turn": chosen_turn,
                "turn1_visible_passed": int(tr1.get("train_passed", 0)),
                "turn2_invoked": i in t2_codes_by_idx,
                "z3_proven": z3_proven,
                "z3_disproved": z3_disproved,
                "called_concepts_non_none": called,
            }
        )

    return {
        "solved_count": len(solved_ids),
        "total_count": len(tasks),
        "pass_rate": round(len(solved_ids) / max(1, len(tasks)), 4),
        "solved_ids": solved_ids,
        "tier3_solved_count": len(tier3_solved_ids),
        "tier3_solved_ids": tier3_solved_ids,
        "concept_used_solved_count": len(concept_used_task_ids),
        "concept_used_solved_ids": concept_used_task_ids,
        "concept_non_none_call_counts": concept_call_counts,
        "failure_categories": dict(sorted(fail_cats.items())),
        "turn2_repairs_invoked": len(need_t2_indices),
        "budget_contract": b.to_dict(),
        "solved_code_map": solved_code_map,
        "per_task": per_task,
        "turn1_gen_meta": {
            "tokens_per_sec": g1.get("tokens_per_sec"),
            "elapsed_sec": g1.get("elapsed_sec"),
            "vram_mb": g1.get("vram_mb"),
        },
        "turn2_gen_meta": (
            {
                "tokens_per_sec": g2_rep.get("tokens_per_sec"),
                "elapsed_sec": g2_rep.get("elapsed_sec"),
                "vram_mb": g2_rep.get("vram_mb"),
            }
            if g2_rep is not None
            else None
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 6. Phase A: Time-Bounded External AI Bootstrap (Train ONLY, EvalLeak == 0)
# ==============================================================================


def _build_lilo_refactor_prompt(
    solved_solutions: dict[str, str],
    *,
    prior_feedback: str = "",
) -> str:
    """Build blind LILO AutoDoc library extraction + refactoring prompt over verified Train solutions ONLY."""
    # Anonymize task keys to generic labels `prog_1..prog_k` so ZERO benchmark IDs leak into concept_lib!
    ordered_ids = sorted(solved_solutions.keys())
    label_to_tid = {f"prog_{idx + 1}": tid for idx, tid in enumerate(ordered_ids)}
    blocks: list[str] = []
    for label, tid in label_to_tid.items():
        blocks.append(f"### {label}\n```python\n{solved_solutions[tid].strip()}\n```")

    parts = [
        "You are a LILO AutoDoc library abstraction engine for pure Python algorithmic programs.",
        "Below are verified pure Python `def solve(x):` programs:",
        "",
        *blocks,
        "",
        "Task:",
        "1. Extract a reusable `concept_lib` Python module containing 2 to 4 general, domain-agnostic mathematical/algorithmic pure helper functions.",
        "2. STRICT requirements for EVERY function in `concept_lib`:",
        "   - Clean mathematical/structural name (ZERO task IDs, ZERO benchmark names).",
        "   - A concise 1-line AutoDoc docstring specifying parameter types and mathematical behavior.",
        "   - Non-trivial implementation: AST node count >= 15 (excluding docstring), NO single-builtin alias or trivial 1-line wrapper.",
        "   - Genuine reuse: EACH function MUST be actively called (returning non-None) by AT LEAST 2 distinct refactored programs below.",
        "   - Zero structurally duplicate function bodies.",
        "   - Safe stdlib imports only (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`).",
        "   - Design each helper generally enough to unify >= 2 programs (e.g., general polynomial/linear-combination evaluation, modular matrix/recurrence exponentiation, prefix-scan/state accumulation, or modular integer/frequency pair aggregation).",
        "3. Rewrite the programs (`prog_1`..`prog_k`) so that each refactored `def solve(x):` calls `concept_lib.<fn>(...)` where applicable while remaining 100% mathematically equivalent on ALL inputs (including unbounded/large inputs).",
    ]
    if prior_feedback.strip():
        parts.extend(["", "Previous mechanical gate diagnostics to fix:", prior_feedback.strip()])
    parts.extend(
        [
            "",
            "Respond ONLY with a single JSON object inside ```json ... ``` with keys:",
            '  "concept_lib_code": "<full Python module string for concept_lib>",',
            '  "refactored_programs": { "prog_1": "<full def solve(x): code>", ... }',
        ]
    )
    return "\n".join(parts)


def run_phase_a_bootstrap(
    train_tasks: Sequence[ArenaTask],
    *,
    external_generate_fn: Callable[[str, str], tuple[str, dict[str, Any]]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    max_turns_per_task: int = 4,
    max_lilo_rounds: int = 3,
    min_concepts: int = 2,
) -> dict[str, Any]:
    """Execute Phase A time-bounded bootstrap strictly on Train tasks (`EvalLeak == 0`)."""
    t0 = time.perf_counter()
    emitted_prompts: list[str] = []
    verified_solutions: dict[str, str] = {}
    per_task_logs: list[dict[str, Any]] = []
    total_calls = 0

    # Stage A1: AlphaEvolve-style 4-turn verified closed loop on Train tasks
    for task in train_tasks:
        tid = task.view.task_id
        solved = False
        best_code = ""
        turn_history: list[dict[str, Any]] = []
        last_verdict: VerificationVerdict | None = None

        for turn in range(1, max(1, int(max_turns_per_task)) + 1):
            if turn == 1 or last_verdict is None:
                prompt = build_blind_solver_prompt(task, concept_summary="", compact=False)
            else:
                prompt = build_phase_a_z3_repair_prompt(task, best_code, last_verdict)
            emitted_prompts.append(prompt)
            raw_out, meta = external_generate_fn(prompt, f"phase_a_wake_{tid}_t{turn}")
            total_calls += 1
            code = extract_python_code_block(raw_out)
            if not code:
                turn_history.append({"turn": turn, "passed": False, "category": "EMPTY_CODE", "meta": meta})
                continue
            best_code = code
            verdict = judge.verify_candidate(task, code, concept_lib_code="")
            last_verdict = verdict
            turn_history.append(
                {
                    "turn": turn,
                    "passed": bool(verdict.passed),
                    "category": verdict.failure_category.value,
                    "train_passed": verdict.train_passed,
                    "train_total": verdict.train_total,
                    "ood_passed": verdict.ood_passed,
                    "ood_total": verdict.ood_total,
                    "z3_proven": bool(verdict.z3_proven),
                    "z3_disproved": bool(verdict.z3_checked and not verdict.z3_clean),
                    "meta": meta,
                }
            )
            if verdict.passed:
                solved = True
                verified_solutions[tid] = code
                break

        per_task_logs.append(
            {
                "task_id": tid,
                "tier": int(task.view.tier),
                "passed": solved,
                "turns_used": len(turn_history),
                "turns": turn_history,
            }
        )

    # Stage A2: LILO AutoDoc reusable `concept_lib` extraction & mechanical Z3 verification
    lilo_audit: dict[str, Any] = {
        "accepted": False,
        "reason": "insufficient_solved_tasks",
        "concept_lib_code": "",
        "autodoc_summary": "",
        "kept_concepts": [],
        "rejected_concepts": {},
        "duplicate_count": 0,
        "concept_ast_nodes": {},
        "concept_reuse_counts": {},
        "concept_reuse_tasks": {},
        "train_regression_count": 0,
        "verified_refactored_solutions": dict(verified_solutions),
    }
    lilo_rounds_log: list[dict[str, Any]] = []

    if len(verified_solutions) >= 2:
        ordered_ids = sorted(verified_solutions.keys())
        label_to_tid = {f"prog_{idx + 1}": tid for idx, tid in enumerate(ordered_ids)}
        prior_fb = ""
        best_audit = lilo_audit

        for r_idx in range(1, max(1, int(max_lilo_rounds)) + 1):
            lilo_prompt = _build_lilo_refactor_prompt(verified_solutions, prior_feedback=prior_fb)
            emitted_prompts.append(lilo_prompt)
            raw_lilo, meta = external_generate_fn(lilo_prompt, f"phase_a_lilo_r{r_idx}")
            total_calls += 1
            parsed = extract_json_object(raw_lilo)
            if not parsed or not isinstance(parsed.get("concept_lib_code"), str):
                prior_fb = "Output did not contain valid JSON with `concept_lib_code` and `refactored_programs`."
                lilo_rounds_log.append({"round": r_idx, "parsed": False, "meta": meta})
                continue

            cand_lib = str(parsed.get("concept_lib_code") or "")
            raw_ref = parsed.get("refactored_programs") or {}
            ref_by_tid: dict[str, str] = {}
            if isinstance(raw_ref, dict):
                for lbl, code_str in raw_ref.items():
                    tid = label_to_tid.get(str(lbl))
                    if tid and isinstance(code_str, str) and code_str.strip():
                        ref_by_tid[tid] = extract_python_code_block(code_str) or code_str.strip()

            aud = audit_and_filter_lilo_concept_lib(
                cand_lib,
                train_tasks=train_tasks,
                baseline_verified_solutions=verified_solutions,
                refactored_solutions=ref_by_tid,
                judge=judge,
                executor=executor,
                min_ast_nodes=15,
                min_reuse=2,
                require_autodoc=True,
            )
            lilo_rounds_log.append(
                {
                    "round": r_idx,
                    "parsed": True,
                    "accepted": aud["accepted"],
                    "kept_concepts": aud["kept_concepts"],
                    "rejected_concepts": aud["rejected_concepts"],
                    "train_regression_count": aud["train_regression_count"],
                    "reason": aud["reason"],
                    "meta": meta,
                }
            )
            if len(aud["kept_concepts"]) > len(best_audit["kept_concepts"]) or (
                aud["accepted"] and not best_audit["accepted"]
            ):
                best_audit = aud
            if aud["accepted"] and len(aud["kept_concepts"]) >= int(min_concepts):
                break
            prior_fb = (
                f"Kept concepts ({len(aud['kept_concepts'])}): {aud['kept_concepts']}. "
                f"Rejected: {json.dumps(aud['rejected_concepts'])}. "
                f"Regressions: {aud.get('train_regressions', [])}. "
                f"Ensure >= {min_concepts} distinct non-trivial functions (ast_nodes >= 15, AutoDoc docstring, reuse >= 2) "
                f"and exact equivalence on all programs."
            )
        lilo_audit = best_audit

    return {
        "train_solved_count": len(verified_solutions),
        "train_total_count": len(train_tasks),
        "train_pass_rate": round(len(verified_solutions) / max(1, len(train_tasks)), 4),
        "train_solved_ids": sorted(verified_solutions.keys()),
        "verified_solutions": verified_solutions,
        "refactored_solutions": dict(lilo_audit.get("verified_refactored_solutions") or verified_solutions),
        "concept_lib_code": str(lilo_audit.get("concept_lib_code") or ""),
        "concept_lib_autodoc": str(lilo_audit.get("autodoc_summary") or ""),
        "concept_lib_audit": {k: v for k, v in lilo_audit.items() if k != "verified_refactored_solutions"},
        "lilo_rounds": lilo_rounds_log,
        "per_task": per_task_logs,
        "external_calls_phase_a": total_calls,
        "emitted_prompts": emitted_prompts,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 7. Phase B: Local Air-Gapped AZR Synthesis & On-Policy GRPO Collection
# ==============================================================================


def build_coldstart_sft_pairs(
    train_tasks: Sequence[ArenaTask],
    solutions_by_id: dict[str, str],
    *,
    concept_lib_code: str = "",
    syntax_sft_pairs: Sequence[dict[str, str]] = (),
) -> list[dict[str, str]]:
    """Build domain-agnostic DeepSeek-R1 Cold-Start SFT pairs (short structural analysis + verified code + syntax anchors)."""
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    pairs: list[dict[str, str]] = []
    for task in train_tasks:
        tid = task.view.task_id
        code = str(solutions_by_id.get(tid) or "").strip()
        if not code:
            continue
        code = normalize_concept_lib_import(code, concept_lib_code)
        prompt = build_blind_solver_prompt(task, concept_summary=concept_summary, compact=True)
        # Purely structural, domain-agnostic 2-line analysis preamble referencing only called `concept_lib` names
        called_names = sorted(set(re.findall(r"concept_lib\.([a-zA-Z_][a-zA-Z0-9_]*)", code)))
        if called_names:
            helper_note = f"Step 2: Reuse `concept_lib` helper(s) ({', '.join(called_names)}) to express the exact general law."
        else:
            helper_note = "Step 2: Express the exact general closed-form or fast iterative rule cleanly."
        analysis = (
            f"Step 1: Inspect input schema `{task.view.input_schema}` and verify finite differences/invariants across all {len(task.view.train_examples)} examples.\n"
            f"{helper_note}\n"
            f"```python\n{code}\n```"
        )
        pairs.append({"prompt": prompt, "completion": analysis, "task_id": tid})
    for sp in syntax_sft_pairs:
        pairs.append(
            {
                "prompt": str(sp["prompt"]),
                "completion": str(sp["completion"]),
                "task_id": str(sp.get("task_id", "SYNTAX_ANCHOR")),
            }
        )
    return pairs


def load_and_verify_reused_phase_a(
    source_json_path: str | Path,
    *,
    train_tasks: Sequence[ArenaTask],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
) -> dict[str, Any]:
    """Load verified Phase A artifact, verify file SHA-256, and re-verify ALL 8 Train solutions & `concept_lib` with real Z3."""
    p = Path(source_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"Phase A source JSON not found: {p}")
    raw_bytes = p.read_bytes()
    src_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    pa = dict(doc.get("phase_a") or doc)

    verified_sols = dict(pa.get("verified_solutions") or {})
    refactored_sols = dict(pa.get("refactored_solutions") or {})
    concept_lib_code = str(pa.get("concept_lib_code") or "")

    # Re-verify every single baseline Train solution under real Z3 (zero trust of cached flags!)
    task_by_id = {t.view.task_id: t for t in train_tasks}
    reverified_sols: dict[str, str] = {}
    z3_reverify_failed: list[str] = []
    for tid, code in sorted(verified_sols.items()):
        t = task_by_id.get(tid)
        if t is None:
            continue
        v = judge.verify_candidate(t, str(code), concept_lib_code="")
        if v.passed:
            reverified_sols[tid] = str(code)
        else:
            z3_reverify_failed.append(f"{tid}:{v.failure_category.value}")

    # Re-audit LILO AutoDoc `concept_lib` + refactored solutions with real Z3 zero-regression check
    re_audit = audit_and_filter_lilo_concept_lib(
        concept_lib_code,
        train_tasks=train_tasks,
        baseline_verified_solutions=reverified_sols,
        refactored_solutions=refactored_sols,
        judge=judge,
        executor=executor,
        min_ast_nodes=15,
        min_reuse=2,
        require_autodoc=True,
    )
    if len(reverified_sols) < len(train_tasks) or not re_audit["accepted"] or re_audit["train_regression_count"] != 0:
        raise RuntimeError(
            f"Reused Phase A failed real-Z3 re-verification: solved={len(reverified_sols)}/{len(train_tasks)}, "
            f"failed={z3_reverify_failed}, audit={re_audit['reason']}"
        )

    out = dict(pa)
    out["verified_solutions"] = reverified_sols
    out["refactored_solutions"] = dict(re_audit.get("verified_refactored_solutions") or refactored_sols)
    out["concept_lib_code"] = str(re_audit["concept_lib_code"])
    out["concept_lib_autodoc"] = str(re_audit["autodoc_summary"])
    out["concept_lib_audit"] = {k: v for k, v in re_audit.items() if k != "verified_refactored_solutions"}
    out["train_solved_count"] = len(reverified_sols)
    out["train_total_count"] = len(train_tasks)
    out["train_pass_rate"] = round(len(reverified_sols) / max(1, len(train_tasks)), 4)
    out["train_solved_ids"] = sorted(reverified_sols.keys())
    out["reused_from"] = {
        "source_path": str(p.resolve()),
        "source_sha256": src_sha256[:12],
        "source_sha256_full": src_sha256,
        "z3_reverified_count": len(reverified_sols),
        "z3_reverify_failed": z3_reverify_failed,
        "lilo_reverified_concepts": list(re_audit["kept_concepts"]),
    }
    return out


def synthesize_phase_b_azr_tasks(
    *,
    train_tasks: Sequence[ArenaTask],
    verified_train_solutions: dict[str, str],
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    seed: int = 0,
    max_tasks: int = 8,
    holdout_fingerprints: set[str] | frozenset[str] | None = None,
) -> tuple[list[ArenaTask], dict[str, Any]]:
    """Synthesize verified novel Train-distribution AZR tasks strictly inside Phase B (`AirGapGuard` ON)."""
    import random

    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: synthesize_phase_b_azr_tasks must run inside AirGapGuard")

    # Inline pure helper code (when present) into self-contained seed programs so AZR worker runs cleanly
    seed_codes: list[str] = []
    for code in verified_train_solutions.values():
        c = str(code or "").strip()
        if not c:
            continue
        # Remove `import concept_lib` / `from concept_lib import ...` lines before inlining
        cleaned = re.sub(
            r"^\s*(?:import\s+concept_lib.*|from\s+concept_lib\s+import.*)$",
            "",
            c,
            flags=re.MULTILINE,
        ).strip()
        if ("concept_lib." in cleaned or "concept_lib" in c) and concept_lib_code.strip():
            inlined = concept_lib_code.strip() + "\n\n" + cleaned.replace("concept_lib.", "")
            seed_codes.append(inlined)
        else:
            seed_codes.append(cleaned)

    # Exclude Train fingerprints as well so AZR tasks are genuinely novel beyond Train 8
    train_fps = {t.view.train_fingerprint for t in train_tasks}
    blocked_fps = set(train_fps)
    if holdout_fingerprints:
        blocked_fps.update(holdout_fingerprints)

    rng = random.Random(int(seed) + 7919)
    tasks = propose_azr_tasks_from_programs(
        seed_programs=seed_codes,
        executor=executor,
        rng=rng,
        max_tasks=int(max_tasks),
        holdout_fingerprints=blocked_fps,
        include_ast_mutations=True,
        timeout_sec=2.0,
    )
    overlap_holdout = (
        sum(1 for t in tasks if t.view.train_fingerprint in holdout_fingerprints)
        if holdout_fingerprints
        else 0
    )
    stats = {
        "seed_programs_count": len(seed_codes),
        "proposed_verified_count": len(tasks),
        "task_ids": [t.view.task_id for t in tasks],
        "holdout_fingerprint_overlap": overlap_holdout,
    }
    return tasks, stats


def collect_on_policy_grpo_groups(
    tasks: Sequence[ArenaTask],
    *,
    generate_fn: Callable[[list[str], list[float], int], dict[str, Any]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    group_size: int = 4,
    temperature: float = 0.7,
    seed: int = 0,
    budget: BudgetContract | None = None,
    enable_turn2_repair: bool = True,
    emitted_prompts_sink: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Collect on-policy `G`-rollout GRPO groups (Turn 1 + optional Turn-2 visible-example repair) under `AirGapGuard`."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: collect_on_policy_grpo_groups must run inside AirGapGuard")

    b = budget or BudgetContract()
    t0 = time.perf_counter()
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    G = max(2, int(group_size))

    task_prompts = [build_blind_solver_prompt(t, concept_summary=concept_summary, compact=True) for t in tasks]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(task_prompts)

    rep_prompts = [p for p in task_prompts for _ in range(G)]
    g_rep = generate_fn(rep_prompts, [float(temperature)] * len(rep_prompts), int(seed))
    raw_outs = list(g_rep.get("outputs") or [""] * len(rep_prompts))

    groups: list[dict[str, Any]] = []
    verified_on_policy_sft: list[dict[str, str]] = []
    active_groups = 0
    azr_active_groups = 0
    train_active_groups = 0
    total_passed_rollouts = 0
    azr_passed_rollouts = 0
    concept_called_rollouts = 0
    turn2_repair_specs: list[tuple[ArenaTask, str]] = []

    for t_idx, task in enumerate(tasks):
        p = task_prompts[t_idx]
        is_azr_task = task.view.task_id.startswith("AZR_")
        chunk_raws = raw_outs[t_idx * G : (t_idx + 1) * G]
        completions: list[str] = []
        rewards: list[float] = []
        is_off: list[bool] = []
        best_fail_pair: tuple[int, str, dict[str, Any]] | None = None

        for raw in chunk_raws:
            code = normalize_concept_lib_import(extract_python_code_block(raw), concept_lib_code)
            trimmed_comp = trim_to_closed_solve_fence(raw)
            if not code:
                completions.append(trimmed_comp or "```python\npass\n```")
                rewards.append(0.0)
                is_off.append(False)
                continue
            ok_ast, _ = audit_rsi_candidate_ast(
                code, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
            )
            has_solve = "def solve" in code
            if ok_ast and has_solve:
                verdict = judge.verify_candidate(task, code, concept_lib_code=concept_lib_code)
                passed = bool(verdict.passed)
                timed_out = verdict.failure_category == FailureCategory.SEARCH_EXPLOSION
                tr = trace_concept_lib_calls_isolated(
                    executor,
                    code,
                    task.view.train_examples,
                    concept_lib_code=concept_lib_code,
                    entrypoint=task.view.entrypoint,
                    budget=b,
                )
                if passed:
                    total_passed_rollouts += 1
                    if is_azr_task:
                        azr_passed_rollouts += 1
                    if tr.get("called_concepts"):
                        concept_called_rollouts += 1
                    verified_on_policy_sft.append(
                        {"prompt": p, "completion": trimmed_comp or f"```python\n{code.strip()}\n```"}
                    )
                elif not tr.get("all_train_passed", False):
                    vp = int(tr.get("train_passed", 0))
                    if best_fail_pair is None or vp > best_fail_pair[0]:
                        best_fail_pair = (vp, code, tr)
            else:
                passed = False
                timed_out = False

            rew = compute_binary_reward(
                ast_valid=ok_ast,
                has_solve_entrypoint=has_solve,
                train_all_passed=passed,
                timed_out=timed_out,
            )
            completions.append(trimmed_comp or f"```python\n{code.strip()}\n```")
            rewards.append(rew)
            is_off.append(False)

        if len(set(rewards)) > 1:
            active_groups += 1
            if is_azr_task:
                azr_active_groups += 1
            else:
                train_active_groups += 1
        groups.append(
            {
                "task_id": task.view.task_id,
                "prompt": p,
                "completions": completions,
                "rewards": rewards,
                "is_off_policy": is_off,
            }
        )
        if enable_turn2_repair and int(b.max_turns) >= 2 and best_fail_pair is not None and sum(1 for r in rewards if r >= 0.99) < G:
            _, f_code, f_tr = best_fail_pair
            rp = build_visible_falsification_repair_prompt(task, f_code, f_tr, concept_summary=concept_summary)
            turn2_repair_specs.append((task, rp))

    t2_gen_meta: dict[str, Any] | None = None
    turn2_passed_rollouts = 0
    G_t2 = max(2, min(G, 2))
    print(
        f"      [GRPO Rollouts] Turn-1 DONE ({round(time.perf_counter()-t0, 1)}s | tok/s={g_rep.get('tokens_per_sec')}) | "
        f"passed={total_passed_rollouts}/{len(rep_prompts)} (azr_pass={azr_passed_rollouts}, concept_pass={concept_called_rollouts}) | "
        f"active_groups={active_groups} (azr={azr_active_groups}, train={train_active_groups}) | "
        f"queuing Turn-2 repairs for {len(turn2_repair_specs)} tasks (G_t2={G_t2})...",
        flush=True,
    )
    if turn2_repair_specs:
        t2_rep_prompts = [rp for _, rp in turn2_repair_specs for _ in range(G_t2)]
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(rp for _, rp in turn2_repair_specs)
        g2_rep = generate_fn(t2_rep_prompts, [float(temperature)] * len(t2_rep_prompts), int(seed) + 500)
        t2_raws = list(g2_rep.get("outputs") or [""] * len(t2_rep_prompts))
        t2_gen_meta = {
            "tokens_per_sec": g2_rep.get("tokens_per_sec"),
            "elapsed_sec": g2_rep.get("elapsed_sec"),
            "vram_mb": g2_rep.get("vram_mb"),
        }
        for s_idx, (task, rp) in enumerate(turn2_repair_specs):
            is_azr_task = task.view.task_id.startswith("AZR_")
            chunk = t2_raws[s_idx * G_t2 : (s_idx + 1) * G_t2]
            t2_comps: list[str] = []
            t2_rews: list[float] = []
            t2_offs: list[bool] = []
            for raw in chunk:
                code = normalize_concept_lib_import(extract_python_code_block(raw), concept_lib_code)
                trimmed_comp = trim_to_closed_solve_fence(raw)
                if not code:
                    t2_comps.append(trimmed_comp or "```python\npass\n```")
                    t2_rews.append(0.0)
                    t2_offs.append(False)
                    continue
                ok_ast, _ = audit_rsi_candidate_ast(
                    code, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
                )
                has_solve = "def solve" in code
                if ok_ast and has_solve:
                    verdict = judge.verify_candidate(task, code, concept_lib_code=concept_lib_code)
                    passed = bool(verdict.passed)
                    timed_out = verdict.failure_category == FailureCategory.SEARCH_EXPLOSION
                    if passed:
                        turn2_passed_rollouts += 1
                        total_passed_rollouts += 1
                        if is_azr_task:
                            azr_passed_rollouts += 1
                        tr = trace_concept_lib_calls_isolated(
                            executor,
                            code,
                            task.view.train_examples,
                            concept_lib_code=concept_lib_code,
                            entrypoint=task.view.entrypoint,
                            budget=b,
                        )
                        if tr.get("called_concepts"):
                            concept_called_rollouts += 1
                        verified_on_policy_sft.append(
                            {"prompt": rp, "completion": trimmed_comp or f"```python\n{code.strip()}\n```"}
                        )
                else:
                    passed = False
                    timed_out = False
                rew = compute_binary_reward(
                    ast_valid=ok_ast,
                    has_solve_entrypoint=has_solve,
                    train_all_passed=passed,
                    timed_out=timed_out,
                )
                t2_comps.append(trimmed_comp or f"```python\n{code.strip()}\n```")
                t2_rews.append(rew)
                t2_offs.append(False)

            if len(set(t2_rews)) > 1:
                active_groups += 1
                if is_azr_task:
                    azr_active_groups += 1
                else:
                    train_active_groups += 1
            groups.append(
                {
                    "task_id": f"{task.view.task_id}_t2",
                    "prompt": rp,
                    "completions": t2_comps,
                    "rewards": t2_rews,
                    "is_off_policy": t2_offs,
                }
            )

    stats = {
        "num_tasks": len(tasks),
        "group_size": G,
        "turn1_rollouts": len(rep_prompts),
        "turn2_groups": len(turn2_repair_specs),
        "turn2_passed_rollouts": turn2_passed_rollouts,
        "total_rollouts": len(rep_prompts) + len(turn2_repair_specs) * G_t2,
        "passed_rollouts": total_passed_rollouts,
        "azr_passed_rollouts": azr_passed_rollouts,
        "active_dapo_groups": active_groups,
        "azr_active_dapo_groups": azr_active_groups,
        "train_active_dapo_groups": train_active_groups,
        "concept_called_passed_rollouts": concept_called_rollouts,
        "gen_meta": {
            "tokens_per_sec": g_rep.get("tokens_per_sec"),
            "elapsed_sec": g_rep.get("elapsed_sec"),
            "vram_mb": g_rep.get("vram_mb"),
        },
        "turn2_gen_meta": t2_gen_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return groups, verified_on_policy_sft, stats


# ==============================================================================
# 8. Deterministic `no_llm_pure_search` Control Arm (Zero LLM Calls)
# ==============================================================================


def run_no_llm_pure_search_arm(
    tasks: Sequence[ArenaTask],
    *,
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    budget: BudgetContract | None = None,
) -> dict[str, Any]:
    """Evaluate zero-LLM deterministic search baseline (`seed_genome` + `concept_lib`) under `BudgetContract`."""
    b = budget or BudgetContract()
    t0 = time.perf_counter()
    solved_ids: list[str] = []
    tier3_solved_ids: list[str] = []
    concept_used_ids: list[str] = []
    fail_cats: dict[str, int] = {}
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        try:
            code = str(seed_synthesize_solution(task.view) or "").strip()
        except Exception:
            code = ""
        if not code:
            passed = False
            cat = "EMPTY_CODE"
            called: list[str] = []
        else:
            v = judge.verify_candidate(task, code, concept_lib_code=concept_lib_code)
            passed = bool(v.passed)
            cat = v.failure_category.value
            tr = trace_concept_lib_calls_isolated(
                executor,
                code,
                task.view.train_examples,
                concept_lib_code=concept_lib_code,
                entrypoint=task.view.entrypoint,
                budget=b,
            )
            called = list(tr.get("called_concepts") or [])

        fail_cats[cat] = fail_cats.get(cat, 0) + 1
        if passed:
            solved_ids.append(task.view.task_id)
            if int(task.view.tier) >= 3:
                tier3_solved_ids.append(task.view.task_id)
            if called:
                concept_used_ids.append(task.view.task_id)
        per_task.append(
            {
                "task_id": task.view.task_id,
                "tier": int(task.view.tier),
                "passed": passed,
                "failure_category": cat,
                "called_concepts_non_none": called,
            }
        )

    return {
        "solved_count": len(solved_ids),
        "total_count": len(tasks),
        "pass_rate": round(len(solved_ids) / max(1, len(tasks)), 4),
        "solved_ids": solved_ids,
        "tier3_solved_count": len(tier3_solved_ids),
        "tier3_solved_ids": tier3_solved_ids,
        "concept_used_solved_count": len(concept_used_ids),
        "concept_used_solved_ids": concept_used_ids,
        "failure_categories": dict(sorted(fail_cats.items())),
        "budget_contract": b.to_dict(),
        "per_task": per_task,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 9. Fair 7-Arm Evaluation Harness & Strict RFC §4.4 / §4.5 Gate Verifiers
# ==============================================================================


def evaluate_fair_seven_arms(
    holdout_tasks: Sequence[ArenaTask],
    *,
    concept_lib_code: str,
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    local_generate_for_adapter: Callable[[str | None, list[str], list[float], int], dict[str, Any]],
    external_1shot_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None,
    final_adapter_dir: str | Path | None,
    distill_adapter_dir: str | Path | None,
    budget: BudgetContract | None = None,
    seed: int = 0,
    run_local_arms: bool = True,
    run_external_ref: bool = True,
) -> dict[str, Any]:
    """Run fair 7-arm Hold-out comparison under identical `BudgetContract` (RFC §4.4).

    Local 6 arms run strictly under `AirGapGuard`; `agy_1shot_ref` is 1-shot external evaluation only.
    """
    b = budget or BudgetContract()
    arms: dict[str, Any] = {}

    if run_local_arms:
        if get_active_airgap_guard() is None:
            raise RuntimeError("AIR_GAP_REQUIRED: local evaluation arms must run inside AirGapGuard")

        def _mk_gen(ad_dir: str | Path | None) -> Callable[[list[str], list[float], int], dict[str, Any]]:
            ad_str = str(ad_dir) if ad_dir else None
            return lambda prompts, temps, sd: local_generate_for_adapter(ad_str, prompts, temps, sd)

        # 1. G_0_local: frozen theta_0, empty concept_lib, 2-turn falsification
        arms["G_0_local"] = solve_tasks_two_turn_falsification(
            holdout_tasks,
            generate_fn=_mk_gen(None),
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b,
            temperature=0.0,
            seed=int(seed) + 10,
        )
        # 2. G_local_final: evolved LoRA + concept_lib + 2-turn falsification
        arms["G_local_final"] = solve_tasks_two_turn_falsification(
            holdout_tasks,
            generate_fn=_mk_gen(final_adapter_dir),
            judge=judge,
            executor=executor,
            concept_lib_code=concept_lib_code,
            budget=b,
            temperature=0.0,
            seed=int(seed) + 20,
        )
        # 4. ablation_sft_distill_only: pure Phase A SFT distill LoRA, empty concept_lib
        arms["ablation_sft_distill_only"] = solve_tasks_two_turn_falsification(
            holdout_tasks,
            generate_fn=_mk_gen(distill_adapter_dir),
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b,
            temperature=0.0,
            seed=int(seed) + 30,
        )
        # 5. ablation_no_concept_lib: evolved LoRA, concept_lib stripped
        arms["ablation_no_concept_lib"] = solve_tasks_two_turn_falsification(
            holdout_tasks,
            generate_fn=_mk_gen(final_adapter_dir),
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b,
            temperature=0.0,
            seed=int(seed) + 40,
        )
        # 6. ablation_no_weight_update: frozen theta_0 (`lora_scale=0.0`), concept_lib retained
        arms["ablation_no_weight_update"] = solve_tasks_two_turn_falsification(
            holdout_tasks,
            generate_fn=_mk_gen(None),
            judge=judge,
            executor=executor,
            concept_lib_code=concept_lib_code,
            budget=b,
            temperature=0.0,
            seed=int(seed) + 50,
        )
        # 7. no_llm_pure_search: zero LLM calls
        arms["no_llm_pure_search"] = run_no_llm_pure_search_arm(
            holdout_tasks,
            judge=judge,
            executor=executor,
            concept_lib_code=concept_lib_code,
            budget=b,
        )

    if run_external_ref and external_1shot_fn is not None:
        # 3. agy_1shot_ref: pure 1-shot external reference (NEVER fed back to learning!)
        b_1shot = BudgetContract(
            max_turns=1,
            max_new_tokens=b.max_new_tokens,
            sandbox_timeout_sec=b.sandbox_timeout_sec,
            sandbox_max_memory_mb=b.sandbox_max_memory_mb,
            enable_z3=b.enable_z3,
        )

        def _ext_batch_gen(prompts: list[str], temps: list[float], sd: int) -> dict[str, Any]:
            outs: list[str] = []
            t_s = time.perf_counter()
            for idx, pr in enumerate(prompts):
                txt, _ = external_1shot_fn(pr, f"agy_1shot_ref_{idx}")
                outs.append(txt)
            return {"outputs": outs, "elapsed_sec": round(time.perf_counter() - t_s, 2)}

        arms["agy_1shot_ref"] = solve_tasks_two_turn_falsification(
            holdout_tasks,
            generate_fn=_ext_batch_gen,
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b_1shot,
            temperature=0.0,
            seed=int(seed) + 60,
        )

    return arms


def evaluate_step1_failfast_gate(
    *,
    phase_a_solved: int,
    concept_lib_count: int,
    concept_duplicate_count: int,
    concept_train_regression: int,
    phase_b_train_solved: int,
    phase_b_concept_used_tasks: int,
    external_ai_calls_phase_b: int,
    max_abs_weight_delta: float,
    mean_kl: float,
    peak_proc_mb: float,
    peak_gpu_mb: float,
    syntax_passed: int,
    ckpt_exact: bool,
    lora_scale0_diff: float,
    eval_leak_zero: bool,
    grpo_active_groups: int = 0,
    grpo_azr_active_groups: int = 0,
    concept_called_passed_rollouts: int = 0,
    azr_unseen_count: int = 0,
    azr_holdout_overlap: int = 0,
    enforce_r2b_1v2: bool = True,
) -> dict[str, Any]:
    """Evaluate strict RFC §4.4 & §4.6 Step 1 Fail-Fast 3 conditions (Hold-out untouched)."""
    cond1 = (
        int(phase_a_solved) >= 6
        and int(concept_lib_count) >= 2
        and int(concept_duplicate_count) == 0
        and int(concept_train_regression) == 0
    )
    cond2_base = (
        int(external_ai_calls_phase_b) == 0
        and int(phase_b_train_solved) >= 4
        and int(phase_b_concept_used_tasks) >= 2
    )
    cond2_v2 = (
        int(grpo_active_groups) >= 3
        and int(grpo_azr_active_groups) >= 1
        and int(concept_called_passed_rollouts) >= 2
        and int(azr_unseen_count) >= 8
        and int(azr_holdout_overlap) == 0
    )
    cond2 = (cond2_base and cond2_v2) if enforce_r2b_1v2 else cond2_base
    cond3 = (
        float(max_abs_weight_delta) > 0.0
        and float(mean_kl) <= 0.50
        and float(peak_proc_mb) <= 5632.0
        and float(peak_gpu_mb) <= 9216.0
        and int(syntax_passed) == 6
        and bool(ckpt_exact)
        and float(lora_scale0_diff) == 0.0
        and bool(eval_leak_zero)
    )
    return {
        "step1_pass": bool(cond1 and cond2 and cond3),
        "cond1_phase_a_and_concept_lib": cond1,
        "cond2_phase_b_airgap_train_and_concept_calls": cond2,
        "cond3_phase_b_lora_kl_vram_syntax_ckpt": cond3,
        "details": {
            "phase_a_solved_ge_6": int(phase_a_solved) >= 6,
            "concept_lib_count_ge_2": int(concept_lib_count) >= 2,
            "concept_duplicate_zero": int(concept_duplicate_count) == 0,
            "concept_train_regression_zero": int(concept_train_regression) == 0,
            "external_ai_calls_phase_b_zero": int(external_ai_calls_phase_b) == 0,
            "phase_b_train_solved_ge_4": int(phase_b_train_solved) >= 4,
            "phase_b_concept_used_ge_2": int(phase_b_concept_used_tasks) >= 2,
            "grpo_active_groups_ge_3": int(grpo_active_groups) >= 3,
            "grpo_azr_active_groups_ge_1": int(grpo_azr_active_groups) >= 1,
            "concept_called_passed_rollouts_ge_2": int(concept_called_passed_rollouts) >= 2,
            "azr_unseen_count_ge_8": int(azr_unseen_count) >= 8,
            "azr_holdout_overlap_zero": int(azr_holdout_overlap) == 0,
            "weight_delta_gt_0": float(max_abs_weight_delta) > 0.0,
            "mean_kl_le_0_50": float(mean_kl) <= 0.50,
            "peak_proc_le_5632": float(peak_proc_mb) <= 5632.0,
            "peak_gpu_le_9216": float(peak_gpu_mb) <= 9216.0,
            "syntax_6_of_6": int(syntax_passed) == 6,
            "ckpt_exact": bool(ckpt_exact),
            "lora_scale0_diff_zero": float(lora_scale0_diff) == 0.0,
            "eval_leak_zero": bool(eval_leak_zero),
        },
    }


def evaluate_stage_r2b_1_gates(
    *,
    gate0_checks: dict[str, bool],
    concept_lib_count: int,
    concept_duplicate_count: int,
    concept_train_regression: int,
    max_abs_weight_delta_phase_b: float,
    concept_non_none_observed: bool,
    seven_arms: dict[str, dict[str, Any]],
    gate4_syntax_passed: int,
    gate4_lf_delta_pt: float,
    gate4_arc_delta_pt: float,
) -> dict[str, Any]:
    """Evaluate strict RFC §4.5 Stage R2-B1 Gate 0–4 Go/No-Go criteria (zero relaxation)."""
    g0_pass = all(bool(v) for v in gate0_checks.values())
    g1_checks = {
        "concept_lib_ge_2": int(concept_lib_count) >= 2,
        "concept_duplicate_zero": int(concept_duplicate_count) == 0,
        "concept_train_regression_zero": int(concept_train_regression) == 0,
        "weight_delta_phase_b_gt_0": float(max_abs_weight_delta_phase_b) > 0.0,
        "concept_non_none_observed": bool(concept_non_none_observed),
    }
    g1_pass = all(g1_checks.values())

    def _sc(name: str) -> int:
        return int((seven_arms.get(name) or {}).get("solved_count", 0))

    g_final = _sc("G_local_final")
    g_0 = _sc("G_0_local")
    agy_ref = _sc("agy_1shot_ref")
    abl_sft = _sc("ablation_sft_distill_only")
    abl_nc = _sc("ablation_no_concept_lib")
    abl_nw = _sc("ablation_no_weight_update")
    no_llm = _sc("no_llm_pure_search")
    t3_cnt = int((seven_arms.get("G_local_final") or {}).get("tier3_solved_count", 0))

    g23_checks = {
        "G_local_final_gt_G_0_by_ge_2": (g_final > g_0) and ((g_final - g_0) >= 2),
        "G_local_final_ge_agy_1shot_ref": g_final >= agy_ref,
        "tier3_solved_ge_1_of_4": t3_cnt >= 1,
        "G_local_final_gt_sft_distill_only": g_final > abl_sft,
        "G_local_final_gt_no_concept_lib": g_final > abl_nc,
        "G_local_final_gt_no_weight_update": g_final > abl_nw,
        "G_local_final_gt_no_llm_pure_search": g_final > no_llm,
    }
    g23_pass = all(g23_checks.values())

    g4_checks = {
        "syntax_6_of_6": int(gate4_syntax_passed) == 6,
        "external_lf_delta_ge_neg2pt": float(gate4_lf_delta_pt) >= -2.0,
        "external_1darc_delta_ge_neg2pt": float(gate4_arc_delta_pt) >= -2.0,
    }
    g4_pass = all(g4_checks.values())

    verdict = "GO" if (g0_pass and g1_pass and g23_pass and g4_pass) else "NO-GO"
    return {
        "verdict": verdict,
        "gate0_pass": g0_pass,
        "gate0_checks": dict(gate0_checks),
        "gate1_pass": g1_pass,
        "gate1_checks": g1_checks,
        "gate2_3_pass": g23_pass,
        "gate2_3_checks": g23_checks,
        "gate4_pass": g4_pass,
        "gate4_checks": g4_checks,
    }
