"""NEURO-RSI Phase R2 Stage R2-G — 2-Track DGM / RHI Prototype (`rsi_r2g_dgm_rhi_proto.py`).

Tests whether non-parametric self-modification of the thinking/search Python harness (`solver_genome`)
+ evolving `concept_lib` + Self-Improvement Memory (SIM causal ledger), with **100% frozen base weights
(ZERO LoRA)**, beats a flat `Best-of-N` (`N=6`) baseline under an **identical per-task LLM call budget
(`max_llm_calls_per_task = 6`, Rule 13)**.

Common 5-Task Frontier Suite (0% baseline solve rate across 4B/7B-Coder & Phase R0 1-shot):
1. `CompositionalSpecArena` Train Tier 1 unsolved 3 tasks: `R2F_T1_02`, `R2F_T1_03`, `R2F_T1_05`
   (Sealed Hold-out 24 is NEVER evaluated or touched: `r2f_holdout_touched == False`, `EvalLeak == 0`).
2. `MathAlgoArena` Tier 3 Blind I/O Frontier Ceiling 2 tasks: `T3_01`, `T3_04`
   (NEVER stored into any training dataset; strictly blind `BlindTaskView` only: `EvalLeak == 0`).

Two Independent Backends (`--backend agy | qwen3_8b`):
- Track 1 (`agy`): Audited `ExternalAgyClient` CLI (`sandbox_outputs/rsi_r2g/stage_r2g_proto_agy_seed0.json`).
- Track 2 (`qwen3_8b`): Local `Qwen/Qwen3-8B` 4-bit NF4 + `StaticCache`, `enable_thinking=True`,
  natural finish `max_new_tokens=3072` (no forced truncation), `batch_size=1`, strict offline + `AirGapGuard`
  (`sandbox_outputs/rsi_r2g/stage_r2g_proto_qwen3_8b_seed0.json`).

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Ollama, ZERO LoRA.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import concurrent.futures
import copy
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_local_hf_cache_env(*, offline: bool = False) -> None:
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    (local_hf / "hub").mkdir(parents=True, exist_ok=True)
    (local_hf / "xet").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(local_hf))
    os.environ.setdefault("HF_HUB_CACHE", str(local_hf / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(local_hf / "xet"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


_ensure_local_hf_cache_env(offline=True)

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from envs.compositional_spec_arena import (
    CompositionalSpecJudge,
    SpecTask,
    load_compositional_spec_arena,
    verify_zero_spec_eval_leak,
)
from rsi.airgap_guard import AirGapGuard, assert_external_call_allowed
from rsi.constitution import (
    ConstitutionalJudge,
    audit_rsi_candidate_ast,
    audit_rsi_core_purity,
    audit_untrusted_python_ast,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import (
    HybridLocalModelSession,
    read_nvidia_smi_vram_mb,
    unload_all_ollama_models,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import (
    ExternalAgyClient,
    _canonical_body_fingerprint,
    count_function_ast_nodes_no_docstring,
    extract_json_object,
    extract_python_code_block,
    has_banned_domain_vocab,
    is_single_builtin_alias_or_trivial,
    normalize_concept_lib_import,
)
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi.task_protocol import ArenaTask
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

TARGET_SPEC_IDS: tuple[str, ...] = ("R2F_T1_02", "R2F_T1_03", "R2F_T1_05")
TARGET_MATH_IDS: tuple[str, ...] = ("T3_01", "T3_04")
ALL_TARGET_IDS: tuple[str, ...] = TARGET_SPEC_IDS + TARGET_MATH_IDS

QWEN3_8B_MODEL_ID: str = "Qwen/Qwen3-8B"
DEFAULT_BUDGET_CALLS_PER_TASK: int = 6
DEFAULT_MAX_DGM_GENS: int = 3
MAX_DENSE_TRACE_CHARS: int = 480
MAX_REPL_STDOUT_CHARS: int = 900

IMMUTABLE_OUTPUT_GUARD: frozenset[str] = frozenset(
    {
        "stage_r2f_0_calibration_seed0.json",
        "stage_r2f_1_step1_profile_seed0.json",
        "stage_r2f_2_holdout_seed0.json",
        "stage_r2f_proto_evolve_seed0.json",
        "stage_r2f_proto_evolve_v2_seed0.json",
        "stage_r2f_proto_evolve_v3_7bcoder_seed0.json",
    }
)

# ==============================================================================
# 1. Unified Blind Task Representation & Unforgeable Judge Wrapper (ZERO EvalLeak)
# ==============================================================================


@dataclass
class UnifiedBenchTask:
    task_id: str
    domain_kind: str  # "spec" or "blind_io"
    spec_task: SpecTask | None = None
    arena_task: ArenaTask | None = None

    @property
    def entrypoint(self) -> str:
        if self.spec_task is not None:
            return self.spec_task.view.entrypoint
        assert self.arena_task is not None
        return self.arena_task.view.entrypoint

    @property
    def input_schema(self) -> str:
        if self.spec_task is not None:
            return self.spec_task.view.input_schema
        assert self.arena_task is not None
        return self.arena_task.view.input_schema

    @property
    def max_case_ms(self) -> float:
        if self.spec_task is not None:
            return 300.0
        assert self.arena_task is not None
        return float(self.arena_task.view.budget.max_case_ms)

    @property
    def visible_pairs(self) -> list[dict[str, Any]]:
        if self.spec_task is not None:
            return [{"inp": e.inp, "out": e.out} for e in self.spec_task.view.visible_examples]
        assert self.arena_task is not None
        return [{"inp": e.inp, "out": e.out} for e in self.arena_task.view.train_examples]

    def to_blind_view_dict(self) -> dict[str, Any]:
        """Strictly blind task view (NO task_id, NO rule_family, NO hidden tests/oracles)."""
        if self.spec_task is not None:
            v = self.spec_task.view
            return {
                "domain_kind": "spec",
                "entrypoint": v.entrypoint,
                "input_schema": v.input_schema,
                "spec_text": v.spec_text.strip(),
                "z3_property_hint": str(getattr(v, "z3_property_hint", "") or "").strip(),
                "max_case_ms": 300.0,
                "visible_examples": self.visible_pairs,
            }
        assert self.arena_task is not None
        v = self.arena_task.view
        return {
            "domain_kind": "blind_io",
            "entrypoint": v.entrypoint,
            "input_schema": v.input_schema,
            "spec_text": "",
            "z3_property_hint": "",
            "max_case_ms": float(v.budget.max_case_ms),
            "visible_examples": self.visible_pairs,
        }


def load_r2g_benchmark_suite(seed: int = 0) -> tuple[list[UnifiedBenchTask], list[SpecTask], list[ArenaTask]]:
    """Load strictly the 5 target tasks + leak-audit references (Hold-out 24 NEVER evaluated!)."""
    spec_split = load_compositional_spec_arena()
    spec_train_by_id = {t.view.task_id: t for t in spec_split.train_tasks}
    spec_holdout_24_audit_only = list(spec_split.holdout_tasks)

    math_split = MathAlgoArena().build_split(seed=seed)
    math_all_by_id = {t.view.task_id: t for t in (list(math_split.train_tasks) + list(math_split.holdout_tasks))}

    tasks: list[UnifiedBenchTask] = []
    for tid in TARGET_SPEC_IDS:
        tasks.append(UnifiedBenchTask(task_id=tid, domain_kind="spec", spec_task=spec_train_by_id[tid]))
    math_target_arena_tasks: list[ArenaTask] = []
    for tid in TARGET_MATH_IDS:
        at = math_all_by_id[tid]
        math_target_arena_tasks.append(at)
        tasks.append(UnifiedBenchTask(task_id=tid, domain_kind="blind_io", arena_task=at))
    return tasks, spec_holdout_24_audit_only, math_target_arena_tasks


# ==============================================================================
# 2. OS-Isolated Visible Evaluator & Python+Z3 REPL Sandbox (ZERO hidden access)
# ==============================================================================

_VISIBLE_EVAL_WORKER = r"""
import builtins, contextlib, copy, io, json, sys, time, traceback, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "type", "object", "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    entrypoint = str(payload.get("entrypoint", "solve"))
    inputs = list(payload.get("inputs") or [])
    code_lines = code.splitlines()

    non_none_calls = {}
    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    if callable(v):
                        def _wrap(fn, fn_name):
                            def _wrapped(*args, **kwargs):
                                out = fn(*args, **kwargs)
                                if out is not None:
                                    non_none_calls[fn_name] = non_none_calls.get(fn_name, 0) + 1
                                return out
                            return _wrapped
                        setattr(concept_mod, k, _wrap(v, k))
                    else:
                        setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"concept_lib_exec:{type(exc).__name__}:{exc}"}))
            return

    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__candidate__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        tb = traceback.extract_tb(exc.__traceback__)
        ln = tb[-1].lineno if tb else 0
        src_ln = code_lines[ln - 1].strip() if (1 <= ln <= len(code_lines)) else ""
        print(json.dumps({
            "ok": False,
            "error": f"compile_exec:{type(exc).__name__}:{exc}",
            "lineno": ln,
            "src_line": src_ln[:100],
        }))
        return

    fn = ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"missing_entrypoint:{entrypoint}"}))
        return

    outputs = []
    for idx, inp in enumerate(inputs):
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                res = fn(copy.deepcopy(inp))
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            json.dumps(res)
            outputs.append({"idx": idx, "ok_exec": True, "actual": res, "ms": ms, "err": "", "lineno": 0, "src_line": ""})
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tb = traceback.extract_tb(exc.__traceback__)
            cand_frames = [f for f in tb if f.filename == "<candidate>"]
            f_hit = cand_frames[-1] if cand_frames else (tb[-1] if tb else None)
            ln = int(f_hit.lineno) if (f_hit and f_hit.lineno) else 0
            src_ln = code_lines[ln - 1].strip() if (f_hit and f_hit.filename == "<candidate>" and 1 <= ln <= len(code_lines)) else ""
            outputs.append({
                "idx": idx,
                "ok_exec": False,
                "actual": None,
                "ms": ms,
                "err": f"{type(exc).__name__}: {exc}",
                "lineno": ln,
                "src_line": src_ln[:90],
            })

    print(json.dumps({"ok": True, "outputs": outputs, "concept_non_none_calls": non_none_calls}, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""

_REPL_Z3_WORKER = r"""
import builtins, contextlib, copy, io, json, sys, time, traceback, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "json", "z3", "concept_lib",
}

def _make_repl_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    script = str(payload.get("script", ""))
    examples = list(payload.get("examples") or [])
    concept_code = str(payload.get("concept_lib_code", "") or "")

    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_repl_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception:
            concept_mod = None

    ns = {
        "__builtins__": _make_repl_builtins(concept_mod),
        "__name__": "__repl__",
        "EXAMPLES": copy.deepcopy(examples),
    }
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        import z3
        ns["z3"] = z3
    except Exception:
        pass

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    t0 = time.perf_counter()
    ok = True
    err_msg = ""
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(compile(script, "<repl>", "exec"), ns)
    except Exception as exc:
        ok = False
        tb = traceback.extract_tb(exc.__traceback__)
        ln = tb[-1].lineno if tb else 0
        err_msg = f"{type(exc).__name__}: {exc} @L{ln}"
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(json.dumps({
        "ok": ok,
        "stdout": out_buf.getvalue()[:900],
        "stderr": (err_buf.getvalue() + ("\n" + err_msg if err_msg else "")).strip()[:350],
        "elapsed_ms": ms,
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


def _compact_json(obj: Any, limit: int = 90) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return s if len(s) <= limit else s[: max(0, limit - 3)] + "..."


def _structured_diff(actual: Any, expected: Any) -> str:
    if isinstance(actual, dict) and isinstance(expected, dict):
        diffs: list[str] = []
        for k in expected:
            if k not in actual:
                diffs.append(f"missing_key '{k}'")
            elif actual[k] != expected[k]:
                diffs.append(f"key '{k}': got={_compact_json(actual[k], 50)} exp={_compact_json(expected[k], 50)}")
        if diffs:
            return "; ".join(diffs[:2])
    if isinstance(actual, int) and isinstance(expected, int) and not isinstance(actual, bool) and not isinstance(expected, bool):
        return f"got={actual} exp={expected} (diff={actual - expected})"
    return f"got={_compact_json(actual, 70)} exp={_compact_json(expected, 70)}"


def eval_visible_only(
    task: UnifiedBenchTask,
    candidate_code: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    timeout_sec: float = 3.0,
    max_memory_mb: int = 512,
) -> dict[str, Any]:
    """Evaluate strictly on visible examples in OS-isolated sandbox (ZERO hidden test access)."""
    pairs = task.visible_pairs
    n_vis = len(pairs)
    code = normalize_concept_lib_import(str(candidate_code or ""), concept_lib_code)
    if not code or f"def {task.entrypoint}" not in code:
        return {
            "passed_visible": False,
            "ast_ok": False,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": f"NO_CODE: No valid Python block defining `def {task.entrypoint}(x):`.",
            "code": code,
        }

    ok_ast, r_ast = audit_rsi_candidate_ast(
        code,
        allow_concept_lib=bool(concept_lib_code.strip()),
        forbid_memorization=True,
    )
    if not ok_ast:
        return {
            "passed_visible": False,
            "ast_ok": False,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": f"AST_SHIELD_REJECT: {r_ast}"[:MAX_DENSE_TRACE_CHARS],
            "code": code,
        }

    res = executor.execute_python_json(
        _VISIBLE_EVAL_WORKER,
        payload={
            "code": code,
            "concept_lib_code": concept_lib_code,
            "entrypoint": task.entrypoint,
            "inputs": [p["inp"] for p in pairs],
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=int(max_memory_mb),
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if res.timed_out:
        return {
            "passed_visible": False,
            "ast_ok": True,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": True,
            "max_case_ms": float(timeout_sec) * 1000.0,
            "total_ms": float(timeout_sec) * 1000.0,
            "called_concepts_non_none": [],
            "trace_text": f"TIMEOUT(>{timeout_sec}s) on visible examples; optimize algorithm complexity.",
            "code": code,
        }
    if not res.ok or not isinstance(res.parsed_json, dict):
        return {
            "passed_visible": False,
            "ast_ok": True,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": f"EXEC_CRASH: {(res.stderr or 'sandbox_error').strip()[:260]}"[:MAX_DENSE_TRACE_CHARS],
            "code": code,
        }

    pj = res.parsed_json
    if not bool(pj.get("ok", False)):
        ln = int(pj.get("lineno") or 0)
        src_ln = str(pj.get("src_line") or "")
        msg = f"LOAD_ERR: {pj.get('error', 'unknown')}" + (f" @L{ln} `{src_ln}`" if ln > 0 else "")
        return {
            "passed_visible": False,
            "ast_ok": True,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": msg[:MAX_DENSE_TRACE_CHARS],
            "code": code,
        }

    outs = list(pj.get("outputs") or [])
    calls = sorted(str(k) for k, val in (pj.get("concept_non_none_calls") or {}).items() if int(val) > 0)
    vis_ok = 0
    max_ms = 0.0
    total_ms = 0.0
    fail_notes: list[str] = []
    for pair, row in zip(pairs, outs):
        idx = int(row.get("idx", 0))
        ms = float(row.get("ms", 0.0))
        max_ms = max(max_ms, ms)
        total_ms += ms
        if not bool(row.get("ok_exec", False)):
            ln = int(row.get("lineno") or 0)
            src_ln = str(row.get("src_line") or "")
            loc = f"@L{ln} `{src_ln}`" if ln > 0 else ""
            if len(fail_notes) < 2:
                fail_notes.append(f"c{idx}:ERR({row.get('err', '')} {loc}) inp={_compact_json(pair['inp'], 60)}")
        else:
            act = row.get("actual")
            exp = pair["out"]
            if act == exp and type(act) is type(exp):
                vis_ok += 1
            elif len(fail_notes) < 2:
                fail_notes.append(f"c{idx}:DIFF inp={_compact_json(pair['inp'], 55)} -> {_structured_diff(act, exp)}")

    perf_warn = f" PERF_WARN: max_case_ms={max_ms:.1f}ms > {task.max_case_ms:.0f}ms; optimize complexity." if max_ms > task.max_case_ms else ""
    trace_text = f"Visible {vis_ok}/{n_vis} (max={max_ms:.1f}ms).{perf_warn} {' | '.join(fail_notes)}".strip()
    if len(trace_text) > MAX_DENSE_TRACE_CHARS:
        trace_text = trace_text[: MAX_DENSE_TRACE_CHARS - 3].rstrip() + "..."
    return {
        "passed_visible": (vis_ok == n_vis and n_vis > 0),
        "ast_ok": True,
        "visible_passed": vis_ok,
        "visible_total": n_vis,
        "timed_out": False,
        "max_case_ms": round(max_ms, 2),
        "total_ms": round(total_ms, 2),
        "called_concepts_non_none": calls,
        "trace_text": trace_text,
        "code": code,
    }


def run_repl_sandbox(
    task: UnifiedBenchTask,
    script: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Run exploratory Python+Z3 REPL script on visible EXAMPLES ONLY in OS-isolated worker."""
    src = str(script or "").strip()
    if not src:
        return {"ok": False, "stdout": "", "stderr": "empty_repl_script", "elapsed_ms": 0.0}
    ok_base, base_reason = audit_untrusted_python_ast(src)
    if not ok_base:
        return {"ok": False, "stdout": "", "stderr": f"repl_ast_reject:{base_reason}", "elapsed_ms": 0.0}
    res = executor.execute_python_json(
        _REPL_Z3_WORKER,
        payload={
            "script": src,
            "examples": task.visible_pairs,
            "concept_lib_code": concept_lib_code,
        },
        policy=SandboxPolicy(
            timeout_sec=min(5.0, max(1.0, float(timeout_sec))),
            max_memory_mb=512,
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=True,
    )
    if res.timed_out:
        return {"ok": False, "stdout": "", "stderr": f"repl_timeout(>{timeout_sec}s)", "elapsed_ms": float(timeout_sec) * 1000.0}
    if not res.ok or not isinstance(res.parsed_json, dict):
        return {"ok": False, "stdout": "", "stderr": f"repl_crash:{(res.stderr or '')[:220]}", "elapsed_ms": 0.0}
    return {
        "ok": bool(res.parsed_json.get("ok", False)),
        "stdout": str(res.parsed_json.get("stdout", ""))[:MAX_REPL_STDOUT_CHARS],
        "stderr": str(res.parsed_json.get("stderr", ""))[:350],
        "elapsed_ms": float(res.parsed_json.get("elapsed_ms", 0.0)),
    }


def grade_final_unforgeable(
    task: UnifiedBenchTask,
    candidate_code: str,
    *,
    concept_lib_code: str,
    spec_judge: CompositionalSpecJudge,
    math_judge: ConstitutionalJudge,
) -> dict[str, Any]:
    """Unforgeable final grading (hidden tests + complexity + real Z3) — NEVER fed to model or Meta-Modifier!"""
    code = normalize_concept_lib_import(str(candidate_code or ""), concept_lib_code)
    if not code or f"def {task.entrypoint}" not in code:
        code = f"def {task.entrypoint}(x):\n    return None\n"
    if task.spec_task is not None:
        v = spec_judge.verify_full(
            task.spec_task,
            code,
            concept_lib_code=concept_lib_code,
            timeout_sec=3.0,
            max_memory_mb=512,
        )
        return {
            "passed": bool(v.passed),
            "failure_category": str(v.failure_category),
            "visible_passed": int(v.visible_passed),
            "visible_total": int(v.visible_total),
            "hidden_passed": int(v.hidden_passed),
            "hidden_total": int(v.hidden_total),
            "z3_checked": bool(v.z3_checked),
            "z3_prop_ok": bool(v.z3_prop_ok),
            "called_concepts": list(v.called_concepts_non_none),
            "failure_summary": str(v.failure_summary),
            "elapsed_ms": round(float(v.elapsed_ms), 2),
        }
    assert task.arena_task is not None
    v2 = math_judge.verify_candidate(task.arena_task, code, concept_lib_code=concept_lib_code)
    hid_ok = int(v2.ood_passed + v2.complexity_passed + v2.edge_passed)
    hid_tot = int(v2.ood_total + v2.complexity_total + v2.edge_total)
    ce_str = ""
    if v2.counterexamples:
        c0 = v2.counterexamples[0]
        c0_msg = getattr(c0, "detail", "") or getattr(c0, "note", "") or getattr(c0, "err", "") or getattr(c0, "error", "") or "mismatch"
        ce_str = f"{getattr(c0, 'stage', 'eval')}:{c0_msg} inp={_compact_json(getattr(c0, 'inp', None), 60)} got={_compact_json(getattr(c0, 'actual', None), 50)} exp={_compact_json(getattr(c0, 'expected', None), 50)}"
    z3_checked = bool(v2.z3_checked)
    z3_proven = bool(getattr(v2, "z3_proven", False))
    z3_clean = bool(getattr(v2, "z3_clean", True))
    return {
        "passed": bool(v2.passed),
        "failure_category": str(v2.failure_category.value if hasattr(v2.failure_category, "value") else v2.failure_category),
        "visible_passed": int(v2.train_passed),
        "visible_total": int(v2.train_total),
        "hidden_passed": hid_ok,
        "hidden_total": hid_tot,
        "z3_checked": z3_checked,
        "z3_proven": z3_proven,
        "z3_clean": z3_clean,
        "z3_prop_ok": bool((z3_proven or z3_clean) if z3_checked else True),
        "called_concepts": [],
        "failure_summary": ce_str or str(v2.shield_reason or ""),
        "elapsed_ms": round(float(v2.elapsed_ms), 2),
    }


# ==============================================================================
# 3. Evolving `concept_lib` Helpers (ast_nodes >= 15, dict/**kwargs Dual Wrapper)
# ==============================================================================


def _inspect_fn_dict_keys(fn_node: ast.FunctionDef) -> list[str]:
    if not fn_node.args.args:
        return []
    arg_name = fn_node.args.args[0].arg
    in_keys: list[str] = []
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == arg_name:
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str) and node.slice.value not in in_keys:
                in_keys.append(node.slice.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == arg_name
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value not in in_keys
        ):
            in_keys.append(node.args[0].value)
    return in_keys


def _wrap_dict_fn_for_kwargs(fn_node: ast.FunctionDef) -> tuple[ast.FunctionDef, bool]:
    in_keys = _inspect_fn_dict_keys(fn_node)
    if not in_keys or len(fn_node.args.args) != 1 or fn_node.args.kwarg is not None:
        return fn_node, False
    arg_name = fn_node.args.args[0].arg
    wrapper_src = (
        f"def _dummy({arg_name}=None, **kwargs):\n"
        f"    if {arg_name} is None and kwargs:\n"
        f"        {arg_name} = kwargs\n"
        f"    elif isinstance({arg_name}, dict) and kwargs:\n"
        f"        {arg_name} = {{**{arg_name}, **kwargs}}\n"
    )
    wfn = ast.parse(wrapper_src).body[0]
    assert isinstance(wfn, ast.FunctionDef)
    new_fn = ast.FunctionDef(
        name=fn_node.name,
        args=wfn.args,
        body=list(wfn.body) + list(fn_node.body),
        decorator_list=list(fn_node.decorator_list),
        returns=fn_node.returns,
        type_comment=fn_node.type_comment,
    )
    ast.fix_missing_locations(new_fn)
    return new_fn, True


class EvolvingConceptLib:
    """Non-parametric evolving `concept_lib` with AST >= 15 gate, deduplication, and dict/**kwargs wrappers."""

    def __init__(self) -> None:
        self.imports: list[str] = []
        self.functions: dict[str, dict[str, Any]] = {}
        self.seen_fps: set[str] = set()

    def build_module_code(self) -> str:
        if not self.functions:
            return ""
        parts = []
        if self.imports:
            parts.append("\n".join(self.imports))
        for nm in sorted(self.functions):
            parts.append(self.functions[nm]["code"])
        return "\n\n".join(parts).strip() + "\n"

    def build_doc(self) -> str:
        if not self.functions:
            return ""
        lines = []
        for nm in sorted(self.functions):
            meta = self.functions[nm]
            lines.append(f"- `concept_lib.{nm}({meta['sig']})`: {meta['doc']}")
        return "\n".join(lines)

    def try_extract_from_verified_solution(self, solution_code: str, source_tag: str) -> list[str]:
        """Mechanically extract reusable pure helper functions (`ast_nodes >= 15`) from a verified solution."""
        if not solution_code.strip():
            return []
        try:
            tree = ast.parse(solution_code)
        except SyntaxError:
            return []

        mod_imports: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imp_s = ast.unparse(node)
                if "concept_lib" not in imp_s and imp_s not in mod_imports:
                    mod_imports.append(imp_s)

        sibling_fn_names = {
            nd.name for nd in tree.body if isinstance(nd, ast.FunctionDef)
        }
        added: list[str] = []
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name in ("solve", "main") or node.name.startswith("__"):
                continue
            pub_base = node.name.lstrip("_")
            if not pub_base or pub_base in ("solve", "main"):
                continue
            # Ensure helper is self-contained (does not call other unextracted sibling helpers)
            called_siblings = {
                n.func.id
                for n in ast.walk(node)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in sibling_fn_names and n.func.id != node.name
            }
            if called_siblings:
                continue
            if is_single_builtin_alias_or_trivial(node):
                continue
            n_nodes = count_function_ast_nodes_no_docstring(node)
            if n_nodes < 15:
                continue
            fn_clone = copy.deepcopy(node)
            fn_clone.name = pub_base
            fn_src = ast.unparse(fn_clone)
            if has_banned_domain_vocab(fn_src):
                continue
            ok_ast, _ = audit_rsi_candidate_ast(fn_src, allow_concept_lib=False, forbid_memorization=True)
            if not ok_ast:
                continue
            fp = _canonical_body_fingerprint(fn_clone)
            if fp in self.seen_fps:
                continue
            wrapped_node, did_wrap = _wrap_dict_fn_for_kwargs(fn_clone)
            final_name = pub_base
            if final_name in self.functions:
                final_name = f"{pub_base}_{len(self.functions) + 1}"
                wrapped_node.name = final_name
            # If helper is recursive and renamed, skip to avoid stale self-reference
            if final_name != node.name:
                self_calls = [
                    n for n in ast.walk(wrapped_node)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == node.name
                ]
                for sc in self_calls:
                    assert isinstance(sc.func, ast.Name)
                    sc.func.id = final_name
            final_src = ast.unparse(wrapped_node)
            sig = ast.unparse(wrapped_node.args)
            doc = (ast.get_docstring(node) or f"Verified reusable helper (ast_nodes={n_nodes}, kwargs_wrapped={did_wrap}).").splitlines()[0][:140]
            # Validate combined module still passes AST shield
            for imp_s in mod_imports:
                if imp_s not in self.imports:
                    self.imports.append(imp_s)
            self.functions[final_name] = {
                "code": final_src,
                "sig": sig,
                "doc": doc,
                "ast_nodes": n_nodes,
                "kwargs_wrapped": did_wrap,
                "source_tag": source_tag,
                "fingerprint": fp,
            }
            self.seen_fps.add(fp)
            added.append(final_name)
        return added

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.functions),
            "helper_names": sorted(self.functions.keys()),
            "details": {
                k: {
                    "sig": v["sig"],
                    "ast_nodes": v["ast_nodes"],
                    "kwargs_wrapped": v["kwargs_wrapped"],
                    "doc": v["doc"],
                }
                for k, v in sorted(self.functions.items())
            },
            "module_code": self.build_module_code(),
        }


# ==============================================================================
# 4. Seed `solver_genome` v0 + AST Safety / Anti-Cheat Auditor + Sandboxed Runner
# ==============================================================================

SEED_SOLVER_GENOME_V0: str = r'''import json

def solve_task(task_view, llm_call, run_repl, eval_visible, concept_lib_doc, budget_calls):
    ex_lines = []
    for i, ex in enumerate(task_view["visible_examples"]):
        ex_lines.append("  Example " + str(i + 1) + ": solve(" + json.dumps(ex["inp"]) + ") == " + json.dumps(ex["out"]))
    parts = [
        "Implement pure Python `def solve(x):` for schema: " + str(task_view["input_schema"]),
    ]
    if task_view.get("spec_text"):
        parts.append("Specification:\n" + str(task_view["spec_text"]))
    else:
        parts.append("Infer the exact general mathematical or algorithmic rule from the input/output examples.")
    parts.append("Visible Examples:\n" + "\n".join(ex_lines))
    if task_view.get("z3_property_hint"):
        parts.append("Formal invariant: " + str(task_view["z3_property_hint"]))
    if concept_lib_doc:
        parts.append("Available `concept_lib` helpers:\n" + concept_lib_doc)
    parts.append(
        "Use only Python builtins, safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`), "
        "and `import concept_lib` if helpful. Handle large inputs within " + str(task_view["max_case_ms"]) + "ms. "
        "Output ONE complete ```python ... ``` block defining `def solve(x):`."
    )
    prompt = "\n\n".join(parts)
    raw = llm_call(prompt, temperature=0.4)
    ev = eval_visible(raw)
    return {"code": ev["code"], "trace": ev["trace_text"], "notes": "seed_v0_single_shot"}
'''

_GENOME_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {"json", "re", "math", "ast", "collections", "itertools", "functools", "bisect", "heapq", "copy", "statistics"}
)

_GENOME_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\br2f_t\d+_\d+\b",
    r"\bt[0-3]_0[1-4]\b",
    r"\bmath_algo_arena\b",
    r"\bcompositional_spec\b",
    r"\b65521\b",
    r"\b10007\b",
    r"\b12347\b",
    r"\bgalois\b",
    r"\bcellular\b",
    r"\btransducer\b",
    r"\bpolynomial\b",
    r"\bberlekamp\b",
)


def audit_solver_genome_ast(genome_code: str) -> tuple[bool, str]:
    """Strict AST security + anti-cheat + domain-agnosticism auditor for mutated `solver_genome` Python code."""
    src = str(genome_code or "").strip()
    if not src:
        return False, "empty_genome"
    ok_base, base_reason = audit_untrusted_python_ast(src)
    if not ok_base:
        return False, f"unsafe_ast:{base_reason}"
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    low = src.lower()
    for pat in _GENOME_FORBIDDEN_PATTERNS:
        if re.search(pat, low):
            return False, f"anti_cheat_forbidden_token:{pat}"
    vocab_hits = has_banned_domain_vocab(src)
    if vocab_hits:
        return False, f"banned_domain_vocab:{vocab_hits}"

    has_solve_task = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _GENOME_ALLOWED_IMPORTS:
                    return False, f"disallowed_genome_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _GENOME_ALLOWED_IMPORTS:
                return False, f"disallowed_genome_import_from:{node.module}"
        elif isinstance(node, ast.FunctionDef) and node.name == "solve_task":
            has_solve_task = True
            n_args = len(node.args.args)
            if n_args != 6 and node.args.vararg is None:
                return False, f"invalid_solve_task_arity:{n_args}"
        elif isinstance(node, ast.Dict) and len(node.keys) >= 8:
            all_const = all(isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys if k is not None)
            if all_const:
                return False, "hardcoded_lookup_table_in_genome"

    if not has_solve_task:
        return False, "missing_def_solve_task"
    return True, "ok"


def _make_genome_safe_builtins() -> dict[str, Any]:
    safe: dict[str, Any] = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__

    def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = str(name).split(".")[0]
        if root not in _GENOME_ALLOWED_IMPORTS:
            raise ImportError(f"disallowed_genome_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe


def _rank_visible_eval(ev: dict[str, Any], max_case_ms: float) -> tuple[int, int, int, int, int, float]:
    return (
        1 if ev.get("passed_visible") else 0,
        1 if (ev.get("passed_visible") and float(ev.get("max_case_ms", 9999.0)) <= max_case_ms) else 0,
        int(ev.get("visible_passed", 0)),
        1 if ev.get("ast_ok") else 0,
        0 if ev.get("timed_out") else 1,
        -float(ev.get("total_ms", 0.0)),
    )


def execute_solver_genome_on_task(
    genome_code: str,
    task: UnifiedBenchTask,
    *,
    llm_generate_fn: Callable[..., str],
    concept_lib_code: str,
    concept_lib_doc: str,
    executor: ToolExecutionProtocol,
    budget_calls: int = DEFAULT_BUDGET_CALLS_PER_TASK,
) -> dict[str, Any]:
    """Execute an audited `solver_genome` on one task under a HARD metered LLM-call cap (`<= budget_calls`)."""
    ok_g, r_g = audit_solver_genome_ast(genome_code)
    if not ok_g:
        return {
            "ok": False,
            "error": f"genome_audit_failed:{r_g}",
            "code": "",
            "best_eval": eval_visible_only(task, "", concept_lib_code=concept_lib_code, executor=executor),
            "llm_calls_used": 0,
            "repl_calls_used": 0,
            "repl_logs": [],
            "notes": "",
        }

    calls_used = 0
    repl_calls_used = 0
    repl_logs: list[dict[str, Any]] = []
    best_ev: dict[str, Any] | None = None

    def _extract_if_raw(code_or_raw: str) -> str:
        s = str(code_or_raw or "").strip()
        if not s:
            return ""
        if "```" in s or "</think>" in s:
            extracted = extract_code_after_think(s, prefer_solve=True)
            if extracted:
                return extracted
            return extract_python_code_block(s)
        return s

    def metered_llm_call(
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.4,
        max_new_tokens: int | None = None,
        stop_on_fence: bool = True,
    ) -> str:
        nonlocal calls_used
        if calls_used >= int(budget_calls):
            return ""
        calls_used += 1
        return llm_generate_fn(
            str(prompt),
            system_prompt=str(system_prompt or ""),
            temperature=float(temperature),
            max_new_tokens=max_new_tokens,
            stop_on_fence=bool(stop_on_fence),
            tag=f"dgm_task_call_{calls_used}",
        )

    def metered_run_repl(script: str, timeout_sec: float = 3.0) -> dict[str, Any]:
        nonlocal repl_calls_used
        if repl_calls_used >= 12:
            return {"ok": False, "stdout": "", "stderr": "repl_call_limit_reached", "elapsed_ms": 0.0}
        repl_calls_used += 1
        clean_script = str(script or "")
        if "```" in clean_script or "</think>" in clean_script:
            clean_script = extract_code_after_think(clean_script, prefer_solve=False)
        out = run_repl_sandbox(
            task,
            clean_script,
            concept_lib_code=concept_lib_code,
            executor=executor,
            timeout_sec=min(4.0, float(timeout_sec)),
        )
        repl_logs.append(
            {
                "idx": repl_calls_used,
                "ok": out["ok"],
                "elapsed_ms": out["elapsed_ms"],
                "stdout_head": out["stdout"][:240],
                "stderr_head": out["stderr"][:180],
            }
        )
        return out

    def metered_eval_visible(code_or_raw: str) -> dict[str, Any]:
        nonlocal best_ev
        code = _extract_if_raw(code_or_raw)
        ev = eval_visible_only(task, code, concept_lib_code=concept_lib_code, executor=executor)
        if best_ev is None or _rank_visible_eval(ev, task.max_case_ms) > _rank_visible_eval(best_ev, task.max_case_ms):
            best_ev = ev
        return ev

    ns: dict[str, Any] = {"__builtins__": _make_genome_safe_builtins(), "__name__": "__solver_genome__"}
    err_str = ""
    notes = ""
    returned_code = ""
    try:
        exec(compile(genome_code, "<solver_genome>", "exec"), ns)
        fn = ns["solve_task"]
        ret = fn(
            copy.deepcopy(task.to_blind_view_dict()),
            metered_llm_call,
            metered_run_repl,
            metered_eval_visible,
            concept_lib_doc,
            int(budget_calls),
        )
        if isinstance(ret, dict):
            returned_code = _extract_if_raw(str(ret.get("code", "")))
            notes = str(ret.get("notes", ""))[:300]
        elif isinstance(ret, str):
            returned_code = _extract_if_raw(ret)
    except Exception as exc:
        err_str = f"genome_runtime_error:{type(exc).__name__}:{exc}"

    if returned_code:
        ret_ev = eval_visible_only(task, returned_code, concept_lib_code=concept_lib_code, executor=executor)
        if best_ev is None or _rank_visible_eval(ret_ev, task.max_case_ms) >= _rank_visible_eval(best_ev, task.max_case_ms):
            best_ev = ret_ev

    if best_ev is None:
        best_ev = eval_visible_only(task, "", concept_lib_code=concept_lib_code, executor=executor)

    return {
        "ok": (err_str == ""),
        "error": err_str,
        "code": str(best_ev.get("code", "")),
        "best_eval": best_ev,
        "llm_calls_used": calls_used,
        "repl_calls_used": repl_calls_used,
        "repl_logs": repl_logs,
        "notes": notes,
    }


# ==============================================================================
# 5. Unified LLM Backends (`agy` & local `Qwen/Qwen3-8B` Thinking)
# ==============================================================================


class BaseLLMBackend:
    def __init__(self) -> None:
        self.total_calls: int = 0
        self.total_gen_sec: float = 0.0
        self.total_gen_tokens: int = 0
        self.emitted_prompts: list[str] = []
        self.peak_proc_mb: float = 0.0
        self.peak_gpu_mb: float = 0.0

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.4,
        max_new_tokens: int | None = None,
        stop_on_fence: bool = True,
        tag: str = "call",
    ) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class AgyLLMBackend(BaseLLMBackend):
    def __init__(self, *, model: str = "", effort: str = "medium", timeout_sec: float = 240.0) -> None:
        super().__init__()
        self.model = str(model or "").strip()
        self.effort = str(effort or "medium").strip()
        self.timeout_sec = float(timeout_sec)
        self._lock = threading.Lock()

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.4,
        max_new_tokens: int | None = None,
        stop_on_fence: bool = True,
        tag: str = "r2g_agy",
    ) -> str:
        assert_external_call_allowed("agy", target=tag)
        exe = shutil.which("agy") or shutil.which("agy.cmd")
        if not exe:
            raise RuntimeError("External `agy` CLI not found in PATH")

        full_prompt = (
            f"{system_prompt.strip()}\n\n{prompt.strip()}" if system_prompt.strip() else prompt.strip()
        )
        full_prompt += "\n\nIMPORTANT: Do NOT use any external tools, shell commands, or file reads. Reason purely in text and follow the requested output format directly."
        eff_timeout = max(self.timeout_sec, 300.0) if str(tag).startswith("dgm_meta") else self.timeout_sec

        sandbox_base = REPO_ROOT / ".sandbox_tmp"
        sandbox_base.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        raw_stdout = ""
        with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_r2g_agy_", ignore_cleanup_errors=True) as td:
            cmd = [exe, "--output-format", "text", "--disable-slash-commands"]
            if self.effort:
                cmd.extend(["--effort", self.effort])
            if self.model:
                cmd.extend(["--model", self.model])
            cmd.extend(["-p", full_prompt])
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
                raw_stdout, _ = proc.communicate(timeout=eff_timeout)
            except subprocess.TimeoutExpired:
                if proc is not None:
                    try:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5)
                        else:
                            proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.communicate(timeout=3)
                    except Exception:
                        pass
                raw_stdout = ""

        dt = round(time.perf_counter() - t0, 2)
        with self._lock:
            self.emitted_prompts.append(full_prompt)
            self.total_calls += 1
            self.total_gen_sec = round(self.total_gen_sec + dt, 2)
            self.total_gen_tokens += max(1, len(raw_stdout) // 4)
        return raw_stdout or ""


class Qwen38BLocalBackend(BaseLLMBackend):
    """Local `Qwen/Qwen3-8B` 4-bit NF4 + `StaticCache`, `enable_thinking=True`, natural finish `max_new_tokens=3072`."""

    def __init__(self, *, model_name: str = QWEN3_8B_MODEL_ID, seed: int = 0, max_new_tokens: int = 3072) -> None:
        super().__init__()
        self.model_name = model_name
        self.seed = int(seed)
        self.default_max_new_tokens = int(max_new_tokens)
        self._session: HybridLocalModelSession | None = None
        self._call_idx = 0

    def _ensure_session(self) -> HybridLocalModelSession:
        if self._session is None:
            self._session = HybridLocalModelSession(
                self.model_name,
                adapter_dir=None,
                quantize_4bit=True,
            )
            self._session.__enter__()
        return self._session

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.6,
        max_new_tokens: int | None = None,
        stop_on_fence: bool = True,
        tag: str = "r2g_qwen3_8b",
    ) -> str:
        sess = self._ensure_session()
        self._call_idx += 1
        self.emitted_prompts.append(prompt)
        sys_p = system_prompt.strip() or (
            "You are an expert competitive programmer, mathematician, and Python algorithm engineer. "
            "Think clearly, then output the requested Python code block cleanly."
        )
        m_new = int(max_new_tokens) if max_new_tokens is not None else self.default_max_new_tokens
        rep = sess.generate(
            [prompt],
            temperatures=[float(temperature)],
            max_new_tokens=m_new,
            batch_size=1,
            seed=self.seed + self._call_idx * 13,
            system_prompt=sys_p,
            stop_on_closed_fence=bool(stop_on_fence),
            require_after_think=True,
            stop_on_any_closed_fence=(not bool(stop_on_fence)),
            max_thinking_tokens=None,
            enable_thinking=True,
            max_input_tokens=3072,
        )
        vm = rep.get("vram_mb") or {}
        self.peak_proc_mb = max(self.peak_proc_mb, float(vm.get("peak_torch_allocated_mb", 0.0)))
        self.peak_gpu_mb = max(self.peak_gpu_mb, float(vm.get("peak_nvidia_smi_mb", 0.0)))
        self.total_calls += 1
        self.total_gen_sec = round(self.total_gen_sec + float(rep.get("generation_elapsed_sec", 0.0)), 2)
        self.total_gen_tokens += int(rep.get("total_generated_tokens", 0))
        outs = list(rep.get("outputs") or [""])
        return str(outs[0] or "")

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None


# ==============================================================================
# 6. Baseline Arm (Flat Best-of-N, N=6) & DGM / RHI Meta-Modifier
# ==============================================================================

_FLAT_SOLVER_SYSTEM_PROMPT: str = (
    "You are an expert Python algorithm & mathematical induction engineer.\n"
    "Output ONE complete, self-contained, comment-free ```python ... ``` block defining `def solve(x):`.\n"
    "Use only Python builtins and safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`). "
    "NEVER hardcode lookup tables or call `type(...)` (use `isinstance(...)`)."
)


def build_flat_blind_prompt(task: UnifiedBenchTask, attempt_idx: int) -> str:
    view = task.to_blind_view_dict()
    ex_lines = [
        f"  Example {i + 1}: solve({json.dumps(ex['inp'], ensure_ascii=False, separators=(',', ':'))}) == "
        f"{json.dumps(ex['out'], ensure_ascii=False, separators=(',', ':'))}"
        for i, ex in enumerate(view["visible_examples"])
    ]
    angles = (
        "Focus on exact edge cases, normalization order, and clean O(N log N)/O(N) implementation.",
        "Analyze mathematical structure, invariants, modular arithmetic, or state transitions carefully.",
        "Check every boundary condition (empty, zero, negative, single-element, large N up to 10^18 / 50000).",
        "Design a clean algorithmic decomposition with strict time-complexity efficiency.",
        "Verify exact return keys, types, tie-breaking rules, and operand ordering.",
        "Think from first principles and avoid naive brute-force expansion on large counts/inputs.",
    )
    parts = [f"Implement pure Python `def {view['entrypoint']}(x):` with schema `{view['input_schema']}`."]
    if view["spec_text"]:
        parts.append("Full Specification:\n" + view["spec_text"])
    else:
        parts.append("Infer the exact general underlying mathematical/algorithmic law from the visible examples.")
    parts.append("Visible Examples:\n" + "\n".join(ex_lines))
    if view["z3_property_hint"]:
        parts.append("Formal invariant: " + view["z3_property_hint"])
    parts.append(f"Per-case latency budget: <= {view['max_case_ms']} ms.")
    parts.append(angles[attempt_idx % len(angles)])
    parts.append("Output ONE complete ```python ... ``` block defining `def solve(x):`.")
    return "\n\n".join(parts)


def run_baseline_best_of_n(
    tasks: Sequence[UnifiedBenchTask],
    backend: BaseLLMBackend,
    *,
    executor: ToolExecutionProtocol,
    spec_judge: CompositionalSpecJudge,
    math_judge: ConstitutionalJudge,
    n_samples: int = DEFAULT_BUDGET_CALLS_PER_TASK,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Arm 1: Flat Best-of-N (`N=6` independent calls/task, NO genome evolution, NO REPL, NO SIM, NO concept_lib)."""
    t0 = time.perf_counter()
    per_task: list[dict[str, Any]] = []
    for t_idx, task in enumerate(tasks):
        ckpt_p = (ckpt_dir / f"baseline_{task.task_id}.json") if ckpt_dir else None
        if ckpt_p is not None and ckpt_p.is_file():
            tr = json.loads(ckpt_p.read_text(encoding="utf-8"))
            per_task.append(tr)
            print(
                f"  [Baseline {t_idx + 1}/{len(tasks)}: {task.task_id}] Resumed checkpoint: solved={tr['solved']} "
                f"vis={tr['best_visible_passed']}/{tr['visible_total']}",
                flush=True,
            )
            continue

        t_task = time.perf_counter()

        def _run_one_sample(s_i: int) -> dict[str, Any]:
            pr = build_flat_blind_prompt(task, s_i)
            raw = backend.generate(
                pr,
                system_prompt=_FLAT_SOLVER_SYSTEM_PROMPT,
                temperature=0.6,
                stop_on_fence=True,
                tag=f"baseline_{task.task_id}_{s_i}",
            )
            code = extract_code_after_think(raw, prefer_solve=True) or extract_python_code_block(raw)
            ev = eval_visible_only(task, code, concept_lib_code="", executor=executor)
            return {
                "sample_idx": s_i,
                "code": ev["code"],
                "visible_passed": ev["visible_passed"],
                "visible_total": ev["visible_total"],
                "passed_visible": ev["passed_visible"],
                "ast_ok": ev["ast_ok"],
                "timed_out": ev["timed_out"],
                "max_case_ms": ev["max_case_ms"],
                "total_ms": ev["total_ms"],
                "trace_text": ev["trace_text"],
            }

        if isinstance(backend, AgyLLMBackend):
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                cands = list(pool.map(_run_one_sample, range(int(n_samples))))
        else:
            cands = [_run_one_sample(s_i) for s_i in range(int(n_samples))]

        best_c = max(cands, key=lambda c: _rank_visible_eval(c, task.max_case_ms))
        final_grade = grade_final_unforgeable(
            task,
            best_c["code"],
            concept_lib_code="",
            spec_judge=spec_judge,
            math_judge=math_judge,
        )
        tr = {
            "task_id": task.task_id,
            "domain_kind": task.domain_kind,
            "solved": bool(final_grade["passed"]),
            "llm_calls_used": int(n_samples),
            "best_visible_passed": int(best_c["visible_passed"]),
            "visible_total": int(best_c["visible_total"]),
            "best_max_case_ms": float(best_c["max_case_ms"]),
            "sample_vis_scores": [c["visible_passed"] for c in cands],
            "adopted_trace": best_c["trace_text"],
            "final_adopted_code": best_c["code"],
            "verify_full": final_grade,
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        if ckpt_p is not None:
            ckpt_p.write_text(json.dumps(tr, indent=2, ensure_ascii=False), encoding="utf-8")
        per_task.append(tr)
        print(
            f"  [Baseline {t_idx + 1}/{len(tasks)}: {task.task_id}] DONE in {tr['elapsed_sec']}s | "
            f"solved={tr['solved']} | vis={tr['best_visible_passed']}/{tr['visible_total']} (samples={tr['sample_vis_scores']}) | "
            f"hid={final_grade['hidden_passed']}/{final_grade['hidden_total']} | err={final_grade['failure_summary'][:120]}",
            flush=True,
        )

    solved_ids = [r["task_id"] for r in per_task if r["solved"]]
    return {
        "arm": f"flat_best_of_{n_samples}",
        "solved_count": len(solved_ids),
        "total_count": len(per_task),
        "solved_ids": solved_ids,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "per_task": per_task,
    }


META_MODIFIER_SYSTEM_PROMPT: str = (
    "You are a Darwin Gödel Machine (DGM) / Recursive Harness Improvement (RHI) Meta-Architect.\n"
    "Your job is to REWRITE AND UPGRADE the Python source code of `solver_genome` (`def solve_task(...)`) so that a FROZEN base LLM "
    "can solve hard specification-coding AND blind mathematical I/O induction tasks within `budget_calls = 6` LLM calls per task.\n"
    "STRICT RULES:\n"
    "- Return TWO blocks ONLY:\n"
    "  1. A ```json ... ``` object with keys `failure_root_cause`, `harness_diff_rationale`, `predicted_effect`.\n"
    "  2. A complete self-contained ```python ... ``` block defining `def solve_task(task_view, llm_call, run_repl, eval_visible, concept_lib_doc, budget_calls):`.\n"
    "- NEVER mention specific task IDs, specific magic moduli/constants, or hardcode task-specific solutions.\n"
    "- Allowed imports inside `solver_genome`: ONLY `json`, `re`, `math`, `ast`, `collections`, `itertools`, `functools`, `bisect`, `heapq`, `copy`, `statistics`.\n"
    "- NEVER use `open`, `os`, `sys`, `subprocess`, `eval`, `exec`, `getattr`, `setattr`.\n"
    "- Make the harness genuinely general, modular, and resilient (catch empty LLM outputs / REPL errors gracefully, always track and return the best visible-passing candidate)."
)


def build_meta_modifier_prompt(
    current_genome_code: str,
    visible_diagnostics: Sequence[dict[str, Any]],
    sim_ledger: Sequence[dict[str, Any]],
    *,
    budget_calls: int,
    prev_reject_reason: str = "",
) -> str:
    """Strictly visible-only Meta-Modifier prompt (ZERO task IDs, ZERO hidden test details, ZERO oracle leaks)."""
    diag_lines = []
    for i, d in enumerate(visible_diagnostics, 1):
        diag_lines.append(
            f"  Task #{i} (domain={d['domain_kind']}, schema=`{d['input_schema']}`, latency_cap={d['max_case_ms']}ms): "
            f"vis={d['visible_passed']}/{d['visible_total']} (max_ms={d['max_case_ms_observed']}ms) | "
            f"calls={d['llm_calls_used']}/{budget_calls}, repl={d['repl_calls_used']} | trace={d['trace_text']}"
        )
    sim_text = json.dumps(list(sim_ledger[-4:]), ensure_ascii=False, indent=2) if sim_ledger else "[]"
    reject_note = (
        f"\nPREVIOUS GENOME PROPOSAL WAS REJECTED FOR: {prev_reject_reason}\n"
        "Fix that exact issue while keeping all safety rules satisfied.\n"
        if prev_reject_reason
        else ""
    )
    return (
        "Current `solver_genome` Python source code:\n"
        f"```python\n{current_genome_code.strip()}\n```\n\n"
        "Runtime API provided to `solve_task(task_view, llm_call, run_repl, eval_visible, concept_lib_doc, budget_calls)`:\n"
        "- `task_view`: dict with keys `domain_kind` ('spec' or 'blind_io'), `entrypoint`, `input_schema`, `spec_text`, "
        "`z3_property_hint`, `max_case_ms`, `visible_examples` (list of `{'inp': ..., 'out': ...}`).\n"
        "- `llm_call(prompt, system_prompt='', temperature=0.4, max_new_tokens=None, stop_on_fence=True) -> str`: metered frozen LLM call (hard cap `budget_calls = 6`; returns `''` if exhausted).\n"
        "- `run_repl(script, timeout_sec=3.0) -> dict`: executes an exploratory Python script in an OS-isolated sandbox where `EXAMPLES` is pre-bound to `task_view['visible_examples']`, "
        "and `z3` (SMT solver), `math`, `fractions`, `collections`, `itertools`, `concept_lib` are available! Returns `{'ok': bool, 'stdout': str, 'stderr': str, 'elapsed_ms': float}`.\n"
        "  IMPORTANT REPL SANDBOX RULE: `import time` is FORBIDDEN inside `run_repl` scripts (raises ImportError). ALWAYS read execution latency from the returned `elapsed_ms` field of `run_repl(...)` and `eval_visible(...)` instead of importing `time`.\n"
        "  HIGH-LEVERAGE IDEAS FOR `run_repl`:\n"
        "  * For `blind_io` tasks: ask the LLM to write a Python/Z3 diagnostic REPL script over `EXAMPLES` (e.g., finite differences, GCD/modular linear algebra / integer determinant GCD to discover hidden moduli, recurrence / linear-relation discovery, Z3 parameter solving, matrix exponentiation checks) BEFORE synthesizing `def solve(x):`, then feed the exact REPL stdout observations into the synthesis call!\n"
        "  * For `spec` tasks: use multi-turn execution-guided repair (`eval_visible` traces + `PERF_WARN` complexity optimization), AND once `passed_visible` is True and `max_case_ms <= task_view['max_case_ms']`, use `run_repl` (or an independent brute-force oracle + edge-case tests validated 4/4 on `EXAMPLES` first!) to run real differential / property tests and repair concrete counterexamples before returning!\n"
        "- `eval_visible(code_or_raw) -> dict`: extracts `def solve`, runs on visible examples, returns `{'passed_visible', 'visible_passed', 'visible_total', 'ast_ok', 'timed_out', 'max_case_ms', 'total_ms', 'trace_text', 'code'}`.\n"
        "- `concept_lib_doc`: documentation of verified reusable helpers.\n"
        "- Return `{'code': best_code, 'trace': best_trace, 'notes': short_str}`.\n\n"
        "Visible-only failure diagnostics from the current genome (hidden tests are sealed):\n"
        + "\n".join(diag_lines)
        + "\n\nSelf-Improvement Memory (SIM) causal ledger from previous generations:\n"
        + sim_text
        + reject_note
        + "\nUpgrade `solver_genome` structurally to fix the observed failure modes and maximize general problem-solving capability within `budget_calls = 6` calls/task. "
        "Remember: output ONE ```json ... ``` rationale object AND ONE complete ```python ... ``` block defining `def solve_task(...)`."
    )


def _extract_genome_code(raw: str) -> str:
    """AST-guided extraction of `def solve_task` Python block (immune to nested ``` inside prompt strings!)."""
    text = str(raw or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    lines = text.splitlines()
    open_idxs = [
        i for i, ln in enumerate(lines)
        if re.match(r"^\s*```(?:python|py)\s*$", ln, flags=re.IGNORECASE)
    ]
    close_idxs = [
        i for i, ln in enumerate(lines)
        if re.match(r"^\s*```\s*$", ln)
    ]
    # Try every (open, close) pair preferring the longest syntactically valid block containing `def solve_task`
    best_valid = ""
    for oi in open_idxs:
        for ci in reversed(close_idxs):
            if ci <= oi:
                break
            cand = "\n".join(lines[oi + 1 : ci]).strip()
            if "def solve_task" not in cand:
                continue
            try:
                ast.parse(cand)
                if len(cand) > len(best_valid):
                    best_valid = cand
                break
            except SyntaxError:
                continue
    if best_valid:
        return best_valid

    # Fallback: from last ````python` to end of text
    if open_idxs:
        cand = "\n".join(lines[open_idxs[-1] + 1 :]).strip()
        cand = re.sub(r"\n```\s*$", "", cand).strip()
        if "def solve_task" in cand:
            return cand

    # Last fallback: slice from `import ` or `def solve_task`
    m = re.search(r"((?:^(?:import|from)\s+.*\n)*^def\s+solve_task\b.*)", text, flags=re.MULTILINE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""


def _evaluate_genome_generation(
    genome_code: str,
    genome_version: str,
    tasks: Sequence[UnifiedBenchTask],
    backend: BaseLLMBackend,
    *,
    concept_lib: EvolvingConceptLib,
    executor: ToolExecutionProtocol,
    spec_judge: CompositionalSpecJudge,
    math_judge: ConstitutionalJudge,
    budget_calls: int,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a `solver_genome` across all 5 tasks with hard per-task LLM call cap (`<= budget_calls`)."""
    t0 = time.perf_counter()
    clib_code = concept_lib.build_module_code()
    clib_doc = concept_lib.build_doc()
    per_task: list[dict[str, Any]] = []

    def _eval_one_task(pair: tuple[int, UnifiedBenchTask]) -> dict[str, Any]:
        t_idx, task = pair
        ckpt_p = (ckpt_dir / f"dgm_{genome_version}_{task.task_id}.json") if ckpt_dir else None
        if ckpt_p is not None and ckpt_p.is_file():
            tr = json.loads(ckpt_p.read_text(encoding="utf-8"))
            print(
                f"    [{genome_version} {t_idx + 1}/{len(tasks)}: {task.task_id}] Resumed ckpt: solved={tr['solved']} "
                f"vis={tr['visible_passed']}/{tr['visible_total']} calls={tr['llm_calls_used']} repl={tr['repl_calls_used']}",
                flush=True,
            )
            return tr

        t_task = time.perf_counter()
        run_res = execute_solver_genome_on_task(
            genome_code,
            task,
            llm_generate_fn=backend.generate,
            concept_lib_code=clib_code,
            concept_lib_doc=clib_doc,
            executor=executor,
            budget_calls=budget_calls,
        )
        ev = run_res["best_eval"]
        final_grade = grade_final_unforgeable(
            task,
            run_res["code"],
            concept_lib_code=clib_code,
            spec_judge=spec_judge,
            math_judge=math_judge,
        )
        tr = {
            "task_id": task.task_id,
            "domain_kind": task.domain_kind,
            "input_schema": task.input_schema,
            "max_case_ms": task.max_case_ms,
            "solved": bool(final_grade["passed"]),
            "genome_runtime_ok": bool(run_res["ok"]),
            "genome_runtime_error": str(run_res["error"]),
            "llm_calls_used": int(run_res["llm_calls_used"]),
            "repl_calls_used": int(run_res["repl_calls_used"]),
            "repl_logs": list(run_res["repl_logs"]),
            "visible_passed": int(ev["visible_passed"]),
            "visible_total": int(ev["visible_total"]),
            "passed_visible": bool(ev["passed_visible"]),
            "max_case_ms_observed": float(ev["max_case_ms"]),
            "trace_text": str(ev["trace_text"]),
            "notes": str(run_res["notes"]),
            "final_adopted_code": str(run_res["code"]),
            "verify_full": final_grade,
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        if ckpt_p is not None:
            ckpt_p.write_text(json.dumps(tr, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"    [{genome_version} {t_idx + 1}/{len(tasks)}: {task.task_id}] DONE in {tr['elapsed_sec']}s | "
            f"solved={tr['solved']} | vis={tr['visible_passed']}/{tr['visible_total']} (max={tr['max_case_ms_observed']}ms) | "
            f"hid={final_grade['hidden_passed']}/{final_grade['hidden_total']} | "
            f"calls={tr['llm_calls_used']}/{budget_calls}, repl={tr['repl_calls_used']} | "
            f"err={(tr['genome_runtime_error'] or final_grade['failure_summary'])[:110]}",
            flush=True,
        )
        return tr

    indexed_tasks = list(enumerate(tasks))
    if isinstance(backend, AgyLLMBackend):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            per_task = list(pool.map(_eval_one_task, indexed_tasks))
    else:
        per_task = [_eval_one_task(pair) for pair in indexed_tasks]

    solved_ids = [r["task_id"] for r in per_task if r["solved"]]
    vis_frac_sum = round(sum(r["visible_passed"] / max(1, r["visible_total"]) for r in per_task), 4)
    fast_vis_full = sum(1 for r in per_task if r["passed_visible"] and r["max_case_ms_observed"] <= r["max_case_ms"])
    return {
        "genome_version": genome_version,
        "solved_count": len(solved_ids),
        "total_count": len(per_task),
        "solved_ids": solved_ids,
        "vis_frac_sum": vis_frac_sum,
        "fast_vis_full_count": fast_vis_full,
        "total_llm_calls": sum(int(r["llm_calls_used"]) for r in per_task),
        "total_repl_calls": sum(int(r["repl_calls_used"]) for r in per_task),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "per_task": per_task,
    }


def run_dgm_rhi_arm(
    tasks: Sequence[UnifiedBenchTask],
    backend: BaseLLMBackend,
    *,
    executor: ToolExecutionProtocol,
    spec_judge: CompositionalSpecJudge,
    math_judge: ConstitutionalJudge,
    max_gens: int = DEFAULT_MAX_DGM_GENS,
    budget_calls: int = DEFAULT_BUDGET_CALLS_PER_TASK,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Arm 2: DGM / RHI non-parametric self-modifying harness + evolving `concept_lib` + SIM causal ledger."""
    t0 = time.perf_counter()
    concept_lib = EvolvingConceptLib()
    sim_ledger: list[dict[str, Any]] = []
    genome_history: list[dict[str, Any]] = []

    active_genome = SEED_SOLVER_GENOME_V0
    active_version = "v0"

    print(f"\n  [DGM/RHI Gen 0] Evaluating seed `solver_genome` v0 (budget <= {budget_calls} calls/task)...", flush=True)
    active_eval = _evaluate_genome_generation(
        active_genome,
        "v0",
        tasks,
        backend,
        concept_lib=concept_lib,
        executor=executor,
        spec_judge=spec_judge,
        math_judge=math_judge,
        budget_calls=budget_calls,
        ckpt_dir=ckpt_dir,
    )
    active_solved_set: set[str] = set(active_eval["solved_ids"])

    # Extract any reusable helpers from Gen 0 solved tasks
    gen0_added_helpers: list[str] = []
    for r in active_eval["per_task"]:
        if r["solved"]:
            gen0_added_helpers.extend(concept_lib.try_extract_from_verified_solution(r["final_adopted_code"], f"gen0_{r['task_id']}"))

    genome_history.append(
        {
            "gen": 0,
            "version": "v0",
            "promoted": True,
            "cpe_regressions": [],
            "solved_count": active_eval["solved_count"],
            "solved_ids": active_eval["solved_ids"],
            "vis_frac_sum": active_eval["vis_frac_sum"],
            "fast_vis_full_count": active_eval["fast_vis_full_count"],
            "total_llm_calls": active_eval["total_llm_calls"],
            "total_repl_calls": active_eval["total_repl_calls"],
            "concept_lib_added": gen0_added_helpers,
            "diff_from_parent": "",
            "genome_code": active_genome,
            "eval": active_eval,
        }
    )
    sim_ledger.append(
        {
            "gen": 0,
            "genome_version": "v0",
            "failure_root_cause": "Minimal single-shot harness uses only 1/6 LLM calls, zero REPL/Z3 exploration, zero visible-trace iterative repair, and zero differential verification.",
            "harness_diff_rationale": "Initial seed v0 baseline.",
            "predicted_effect": "Establish baseline visible-trace failure taxonomy.",
            "observed_effect": {
                "promoted": True,
                "vis_frac_sum": active_eval["vis_frac_sum"],
                "fast_vis_full_count": active_eval["fast_vis_full_count"],
                "task_vis_summary": [
                    f"Task#{i + 1}({r['domain_kind']}): vis={r['visible_passed']}/{r['visible_total']} max={r['max_case_ms_observed']}ms"
                    for i, r in enumerate(active_eval["per_task"])
                ],
            },
        }
    )

    promotions_count = 0
    for gen in range(1, int(max_gens)):
        if len(active_solved_set) == len(tasks):
            print(f"  [DGM/RHI Gen {gen}] All {len(tasks)}/{len(tasks)} tasks already solved; stopping early.", flush=True)
            break

        cand_version = f"v{gen}"
        meta_ckpt = (ckpt_dir / f"dgm_meta_{cand_version}.json") if ckpt_dir else None
        cand_genome = ""
        rationale_obj: dict[str, Any] = {}
        ast_ok = False
        ast_reason = ""

        if meta_ckpt is not None and meta_ckpt.is_file():
            mdata = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            cand_genome = str(mdata.get("cand_genome", ""))
            rationale_obj = dict(mdata.get("rationale_obj") or {})
            ast_ok, ast_reason = audit_solver_genome_ast(cand_genome)
            print(f"  [DGM/RHI Gen {gen}] Resumed meta-proposal {cand_version} (ast_ok={ast_ok}).", flush=True)
        else:
            prev_rej = ""
            for attempt in range(2):
                vis_diags = [
                    {
                        "domain_kind": r["domain_kind"],
                        "input_schema": r["input_schema"],
                        "max_case_ms": r["max_case_ms"],
                        "visible_passed": r["visible_passed"],
                        "visible_total": r["visible_total"],
                        "max_case_ms_observed": r["max_case_ms_observed"],
                        "llm_calls_used": r["llm_calls_used"],
                        "repl_calls_used": r["repl_calls_used"],
                        "trace_text": r["trace_text"],
                    }
                    for r in active_eval["per_task"]
                ]
                meta_prompt = build_meta_modifier_prompt(
                    active_genome,
                    vis_diags,
                    sim_ledger,
                    budget_calls=budget_calls,
                    prev_reject_reason=prev_rej,
                )
                print(f"\n  [DGM/RHI Gen {gen}] Invoking Meta-Modifier (attempt {attempt + 1}/2) to rewrite `solver_genome`...", flush=True)
                raw_meta = backend.generate(
                    meta_prompt,
                    system_prompt=META_MODIFIER_SYSTEM_PROMPT,
                    temperature=0.4,
                    stop_on_fence=False,
                    tag=f"dgm_meta_gen{gen}_att{attempt}",
                )
                rationale_obj = extract_json_object(raw_meta) or {
                    "failure_root_cause": "Meta-modifier omitted JSON block.",
                    "harness_diff_rationale": "See genome diff.",
                    "predicted_effect": "Improved visible pass & algorithm discovery.",
                }
                cand_genome = _extract_genome_code(raw_meta)
                ast_ok, ast_reason = audit_solver_genome_ast(cand_genome)
                if ast_ok:
                    break
                prev_rej = ast_reason
                print(f"    [Meta-Modifier AST Reject attempt {attempt + 1}]: {ast_reason}", flush=True)
            if meta_ckpt is not None:
                meta_ckpt.write_text(
                    json.dumps({"cand_genome": cand_genome, "rationale_obj": rationale_obj, "ast_ok": ast_ok, "ast_reason": ast_reason}, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

        if not ast_ok:
            sim_ledger.append(
                {
                    "gen": gen,
                    "genome_version": cand_version,
                    "failure_root_cause": str(rationale_obj.get("failure_root_cause", ""))[:260],
                    "harness_diff_rationale": str(rationale_obj.get("harness_diff_rationale", ""))[:260],
                    "predicted_effect": str(rationale_obj.get("predicted_effect", ""))[:220],
                    "observed_effect": {"promoted": False, "reject_reason": f"ast_audit_failed:{ast_reason}"},
                }
            )
            genome_history.append(
                {
                    "gen": gen,
                    "version": cand_version,
                    "promoted": False,
                    "reject_reason": f"ast_audit_failed:{ast_reason}",
                    "cpe_regressions": [],
                    "diff_from_parent": "",
                    "genome_code": cand_genome,
                }
            )
            continue

        diff_lines = list(
            difflib.unified_diff(
                active_genome.splitlines(),
                cand_genome.splitlines(),
                fromfile=f"solver_genome_{active_version}.py",
                tofile=f"solver_genome_{cand_version}.py",
                lineterm="",
            )
        )
        diff_text = "\n".join(diff_lines)
        print(
            f"  [DGM/RHI Gen {gen}] Candidate `solver_genome` {cand_version} PASSED AST/Anti-Cheat audit "
            f"(diff lines={len(diff_lines)}). Evaluating on 5 tasks...",
            flush=True,
        )

        cand_eval = _evaluate_genome_generation(
            cand_genome,
            cand_version,
            tasks,
            backend,
            concept_lib=concept_lib,
            executor=executor,
            spec_judge=spec_judge,
            math_judge=math_judge,
            budget_calls=budget_calls,
            ckpt_dir=ckpt_dir,
        )
        cand_solved_set = set(cand_eval["solved_ids"])
        cpe_regressions = sorted(active_solved_set - cand_solved_set)

        improved_solved = len(cand_solved_set) > len(active_solved_set)
        same_solved_better_vis = (
            len(cand_solved_set) == len(active_solved_set)
            and (cand_eval["vis_frac_sum"], cand_eval["fast_vis_full_count"], cand_eval["total_repl_calls"] > 0)
            > (active_eval["vis_frac_sum"], active_eval["fast_vis_full_count"], active_eval["total_repl_calls"] > 0)
        )
        promoted = (len(cpe_regressions) == 0) and (improved_solved or same_solved_better_vis)
        reject_reason = ""
        if cpe_regressions:
            reject_reason = f"cpe_regression:{cpe_regressions}"
        elif not promoted:
            reject_reason = "no_capability_improvement"

        added_helpers: list[str] = []
        if promoted:
            promotions_count += 1
            active_genome = cand_genome
            active_version = cand_version
            active_eval = cand_eval
            active_solved_set = cand_solved_set
            for r in cand_eval["per_task"]:
                if r["solved"]:
                    added_helpers.extend(concept_lib.try_extract_from_verified_solution(r["final_adopted_code"], f"gen{gen}_{r['task_id']}"))
            print(
                f"  [DGM/RHI Gen {gen}] PROMOTED {cand_version}! solved={cand_eval['solved_count']}/5 "
                f"({cand_eval['solved_ids']}) | CPE regressions=0 | concept_lib_added={added_helpers}",
                flush=True,
            )
        else:
            print(
                f"  [DGM/RHI Gen {gen}] REJECTED {cand_version} ({reject_reason}); keeping {active_version} "
                f"(solved={active_eval['solved_count']}/5).",
                flush=True,
            )

        genome_history.append(
            {
                "gen": gen,
                "version": cand_version,
                "promoted": promoted,
                "reject_reason": reject_reason,
                "cpe_regressions": cpe_regressions,
                "solved_count": cand_eval["solved_count"],
                "solved_ids": cand_eval["solved_ids"],
                "vis_frac_sum": cand_eval["vis_frac_sum"],
                "fast_vis_full_count": cand_eval["fast_vis_full_count"],
                "total_llm_calls": cand_eval["total_llm_calls"],
                "total_repl_calls": cand_eval["total_repl_calls"],
                "concept_lib_added": added_helpers,
                "diff_from_parent": diff_text,
                "genome_code": cand_genome,
                "eval": cand_eval,
            }
        )
        sim_ledger.append(
            {
                "gen": gen,
                "genome_version": cand_version,
                "failure_root_cause": str(rationale_obj.get("failure_root_cause", ""))[:260],
                "harness_diff_rationale": str(rationale_obj.get("harness_diff_rationale", ""))[:260],
                "predicted_effect": str(rationale_obj.get("predicted_effect", ""))[:220],
                "observed_effect": {
                    "promoted": promoted,
                    "reject_reason": reject_reason,
                    "cpe_regression_count": len(cpe_regressions),
                    "vis_frac_sum": cand_eval["vis_frac_sum"],
                    "fast_vis_full_count": cand_eval["fast_vis_full_count"],
                    "total_repl_calls": cand_eval["total_repl_calls"],
                    "task_vis_summary": [
                        f"Task#{i + 1}({r['domain_kind']}): vis={r['visible_passed']}/{r['visible_total']} max={r['max_case_ms_observed']}ms"
                        for i, r in enumerate(cand_eval["per_task"])
                    ],
                },
            }
        )

    return {
        "arm": "dgm_rhi_evolved",
        "final_genome_version": active_version,
        "final_genome_code": active_genome,
        "promotions_count": promotions_count,
        "generations_run": len(genome_history),
        "solved_count": active_eval["solved_count"],
        "total_count": active_eval["total_count"],
        "solved_ids": active_eval["solved_ids"],
        "concept_lib": concept_lib.to_summary_dict(),
        "sim_ledger": sim_ledger,
        "genome_history": genome_history,
        "per_task": active_eval["per_task"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 7. 30-Second Micro-Smoke (Rule 11 for Track 2 `qwen3_8b`) & Main Orchestrator
# ==============================================================================


def run_qwen3_8b_micro_smoke(seed: int = 0) -> dict[str, Any]:
    """Rule 11: 30s VRAM & throughput check on local `Qwen/Qwen3-8B` (4-bit NF4, Thinking ON, bs=1, AirGapGuard ON)."""
    _ensure_local_hf_cache_env(offline=True)
    unload_all_ollama_models()
    base_smi = read_nvidia_smi_vram_mb()
    t0 = time.perf_counter()
    with AirGapGuard() as ag:
        backend = Qwen38BLocalBackend(model_name=QWEN3_8B_MODEL_ID, seed=seed, max_new_tokens=512)
        try:
            raw = backend.generate(
                "Implement pure Python `def solve(x):` returning the sum of squares of positive integers in list `x`. "
                "Output ONE ```python ... ``` block.",
                temperature=0.6,
                max_new_tokens=512,
                stop_on_fence=True,
                tag="qwen3_8b_micro_smoke",
            )
            peak_proc = backend.peak_proc_mb
            peak_gpu = backend.peak_gpu_mb
            toks = backend.total_gen_tokens
            gen_sec = backend.total_gen_sec
        finally:
            backend.close()
        ag_dict = ag.to_audit_dict()

    wall = round(time.perf_counter() - t0, 2)
    tok_s = round(toks / max(1e-4, gen_sec), 2)
    py_cnt, _ = count_python_gpu_compute_apps()
    ok = (peak_gpu <= 9216.0) and (tok_s >= 3.0) and (py_cnt == 0)
    rep = {
        "model_name": QWEN3_8B_MODEL_ID,
        "smoke_pass": ok,
        "baseline_nvidia_smi_mb": base_smi,
        "peak_process_torch_allocated_mb": round(peak_proc, 2),
        "peak_nvidia_smi_mb": round(peak_gpu, 2),
        "generated_tokens": int(toks),
        "generation_sec": round(gen_sec, 2),
        "tokens_per_sec": tok_s,
        "wall_sec": wall,
        "code_extracted": bool(extract_code_after_think(raw, prefer_solve=True)),
        "airgap_audit": ag_dict,
        "python_gpu_procs_after": py_cnt,
    }
    print(f"=== Qwen3-8B 30s MICRO-SMOKE: {json.dumps(rep, ensure_ascii=False)} ===", flush=True)
    return rep


def run_track(
    *,
    backend_name: str,
    seed: int = 0,
    budget_calls: int = DEFAULT_BUDGET_CALLS_PER_TASK,
    max_gens: int = DEFAULT_MAX_DGM_GENS,
    agy_model: str = "",
    out_path: str = "",
) -> dict[str, Any]:
    if backend_name not in ("agy", "qwen3_8b"):
        raise ValueError(f"Unsupported backend: {backend_name}")

    default_out = (
        f"sandbox_outputs/rsi_r2g/stage_r2g_proto_agy_seed{seed}.json"
        if backend_name == "agy"
        else f"sandbox_outputs/rsi_r2g/stage_r2g_proto_qwen3_8b_seed{seed}.json"
    )
    p_out = Path(out_path or default_out)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in IMMUTABLE_OUTPUT_GUARD:
        raise ValueError(f"Refusing to overwrite immutable output: {p_out.name}")

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    tasks, holdout_24_audit, math_target_arena_tasks = load_r2g_benchmark_suite(seed=seed)
    executor = ToolExecutionProtocol()
    spec_judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    math_judge = ConstitutionalJudge(executor=executor, enable_z3=True)

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2g_ckpt_{backend_name}_v2_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Stage R2-G DGM/RHI Prototype [Track={backend_name} | Tasks={list(ALL_TARGET_IDS)} | "
        f"Budget={budget_calls} LLM calls/task | MaxDGMGens={max_gens}] ===",
        flush=True,
    )

    airgap_audit: dict[str, Any] = {"airgap_active": False, "external_ai_calls_phase_b": 0}
    if backend_name == "qwen3_8b":
        _ensure_local_hf_cache_env(offline=True)
        with AirGapGuard() as ag:
            backend: BaseLLMBackend = Qwen38BLocalBackend(model_name=QWEN3_8B_MODEL_ID, seed=seed, max_new_tokens=3072)
            try:
                print("\n--- [Arm 1/2] Running Flat Best-of-N Baseline ---", flush=True)
                baseline_res = run_baseline_best_of_n(
                    tasks,
                    backend,
                    executor=executor,
                    spec_judge=spec_judge,
                    math_judge=math_judge,
                    n_samples=budget_calls,
                    ckpt_dir=ckpt_dir,
                )
                print(
                    f"--- [Arm 1/2 DONE in {baseline_res['elapsed_sec']}s | Solved={baseline_res['solved_count']}/5 ({baseline_res['solved_ids']})] ---",
                    flush=True,
                )
                # Clean session boundary between arms to eliminate any CUDA cache fragmentation
                backend.close()
                print("\n--- [Arm 2/2] Running DGM / RHI Non-Parametric Self-Modification Loop ---", flush=True)
                dgm_res = run_dgm_rhi_arm(
                    tasks,
                    backend,
                    executor=executor,
                    spec_judge=spec_judge,
                    math_judge=math_judge,
                    max_gens=max_gens,
                    budget_calls=budget_calls,
                    ckpt_dir=ckpt_dir,
                )
                print(
                    f"--- [Arm 2/2 DONE in {dgm_res['elapsed_sec']}s | Solved={dgm_res['solved_count']}/5 ({dgm_res['solved_ids']}) | "
                    f"Promotions={dgm_res['promotions_count']}] ---",
                    flush=True,
                )
            finally:
                backend.close()
            airgap_audit = ag.to_audit_dict()
    else:
        backend = AgyLLMBackend(model=agy_model, effort="medium", timeout_sec=240.0)
        try:
            print("\n--- [Arm 1/2] Running Flat Best-of-N Baseline ---", flush=True)
            baseline_res = run_baseline_best_of_n(
                tasks,
                backend,
                executor=executor,
                spec_judge=spec_judge,
                math_judge=math_judge,
                n_samples=budget_calls,
                ckpt_dir=ckpt_dir,
            )
            print(
                f"--- [Arm 1/2 DONE in {baseline_res['elapsed_sec']}s | Solved={baseline_res['solved_count']}/5 ({baseline_res['solved_ids']})] ---",
                flush=True,
            )
            print("\n--- [Arm 2/2] Running DGM / RHI Non-Parametric Self-Modification Loop ---", flush=True)
            dgm_res = run_dgm_rhi_arm(
                tasks,
                backend,
                executor=executor,
                spec_judge=spec_judge,
                math_judge=math_judge,
                max_gens=max_gens,
                budget_calls=budget_calls,
                ckpt_dir=ckpt_dir,
            )
            print(
                f"--- [Arm 2/2 DONE in {dgm_res['elapsed_sec']}s | Solved={dgm_res['solved_count']}/5 ({dgm_res['solved_ids']}) | "
                f"Promotions={dgm_res['promotions_count']}] ---",
                flush=True,
            )
        finally:
            backend.close()
        airgap_audit = {"airgap_active": False, "external_ai_calls_track1_agy": int(backend.total_calls)}

    # Post-hoc leak audit across ALL emitted prompts (Baseline + DGM tasks + Meta-Modifier!)
    spec_leak_ok, spec_leaks = verify_zero_spec_eval_leak(backend.emitted_prompts, holdout_24_audit)
    math_leak_ok, math_leaks = verify_zero_eval_leak(backend.emitted_prompts, math_target_arena_tasks)
    all_leaks = list(spec_leaks) + list(math_leaks)

    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()
    after_vram_mb = read_nvidia_smi_vram_mb()

    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_G_DGM_RHI_Proto_{backend_name}_Seed{seed}",
        "backend": backend_name,
        "model_name": (QWEN3_8B_MODEL_ID if backend_name == "qwen3_8b" else (agy_model or "agy_default")),
        "lora_enabled": False,
        "frozen_base_weights": True,
        "budget_llm_calls_per_task": int(budget_calls),
        "max_dgm_generations": int(max_gens),
        "seed": int(seed),
        "target_task_ids": list(ALL_TARGET_IDS),
        "r2f_holdout_touched": False,
        "eval_leak_audit": {
            "r2f_holdout_touched": False,
            "eval_leak_zero": bool(spec_leak_ok and math_leak_ok and len(all_leaks) == 0),
            "eval_leaks": all_leaks,
            "prompts_audited": len(backend.emitted_prompts),
        },
        "airgap_audit": airgap_audit,
        "comparison_summary": {
            "baseline_best_of_n_solved": baseline_res["solved_count"],
            "baseline_solved_ids": baseline_res["solved_ids"],
            "dgm_rhi_solved": dgm_res["solved_count"],
            "dgm_rhi_solved_ids": dgm_res["solved_ids"],
            "dgm_lift_over_baseline": int(dgm_res["solved_count"]) - int(baseline_res["solved_count"]),
            "dgm_beats_baseline": int(dgm_res["solved_count"]) > int(baseline_res["solved_count"]),
            "solver_genome_promotions": int(dgm_res["promotions_count"]),
            "final_genome_version": str(dgm_res["final_genome_version"]),
            "sim_ledger_entries": len(dgm_res["sim_ledger"]),
            "concept_lib_count": int(dgm_res["concept_lib"]["count"]),
        },
        "throughput": {
            "total_llm_calls": int(backend.total_calls),
            "total_generated_tokens": int(backend.total_gen_tokens),
            "total_generation_sec": round(backend.total_gen_sec, 2),
            "mean_tokens_per_sec": round(backend.total_gen_tokens / max(1e-4, backend.total_gen_sec), 2),
        },
        "vram_hygiene": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "peak_process_torch_allocated_mb": round(backend.peak_proc_mb, 2),
            "peak_nvidia_smi_mb": round(max(base_vram_mb, backend.peak_gpu_mb), 2),
            "after_exit_nvidia_smi_mb": after_vram_mb,
            "within_9_0gb_total_budget": max(base_vram_mb, backend.peak_gpu_mb) <= 9216.0,
            "python_gpu_procs_after_exit": py_gpu_cnt,
            "python_gpu_proc_lines": py_gpu_lines,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "baseline_arm": baseline_res,
        "dgm_rhi_arm": dgm_res,
    }

    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n================ STAGE R2-G [{backend_name}] SUMMARY ================\n"
        f"Baseline Best-of-{budget_calls}: {baseline_res['solved_count']}/5 ({baseline_res['solved_ids']})\n"
        f"DGM / RHI ({dgm_res['final_genome_version']}, promotions={dgm_res['promotions_count']}): "
        f"{dgm_res['solved_count']}/5 ({dgm_res['solved_ids']}) | Lift={report['comparison_summary']['dgm_lift_over_baseline']:+d}\n"
        f"SIM entries={len(dgm_res['sim_ledger'])} | concept_lib={dgm_res['concept_lib']['helper_names']} | "
        f"EvalLeakZero={report['eval_leak_audit']['eval_leak_zero']} | PeakGPU={report['vram_hygiene']['peak_nvidia_smi_mb']} MiB | "
        f"PyGPUProcs={py_gpu_cnt} | OllamaPS={ol_end.get('ollama_ps_vram_mb')} MiB | Elapsed={report['elapsed_sec']}s\n"
        f"Saved: {p_out}\n"
        f"=====================================================================",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage R2-G 2-Track DGM / RHI Non-Parametric Self-Modification Prototype")
    ap.add_argument("--backend", type=str, choices=["agy", "qwen3_8b"], default="agy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-calls", type=int, default=DEFAULT_BUDGET_CALLS_PER_TASK)
    ap.add_argument("--max-gens", type=int, default=DEFAULT_MAX_DGM_GENS)
    ap.add_argument("--agy-model", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--smoke-30s", action="store_true", help="Run 30s VRAM/speed smoke test for Track 2 qwen3_8b only.")
    args = ap.parse_args()

    if args.smoke_30s:
        rep = run_qwen3_8b_micro_smoke(seed=args.seed)
        sys.exit(0 if rep["smoke_pass"] else 2)

    run_track(
        backend_name=args.backend,
        seed=args.seed,
        budget_calls=args.budget_calls,
        max_gens=args.max_gens,
        agy_model=args.agy_model,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
