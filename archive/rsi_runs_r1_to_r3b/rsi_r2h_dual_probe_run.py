"""NEURO-RSI Phase R2 Stage R2-H Step 0 — Dual-Domain Parallel Probe Runner (`rsi_r2h_dual_probe_run.py`).

Implements the frozen Step 0 protocol from `specs/RFC_R2H_DGM_FRONTIER_TIER4_RSI.md` (v1.1, SHA-256 `20e212191a1b`):
- 2 Orthogonal Frontier Domains × 3 Tasks = 6 Probe Tasks:
  * Domain A (Tier 4 Blind I/O + Real Z3): `T4A_01`, `T4A_02`, `T4A_03`
  * Domain B (AlphaEvolve / FunSearch Continuous-Score Optimization): `T4B_01`, `T4B_02`, `T4B_03`
- 3-Arm Fair Comparison (identical `agy --effort medium`, identical hard cap `<= 6` LLM calls/task, 100% frozen weights):
  * Arm 1: Flat `Best-of-6` Baseline
  * Arm 2: Frozen `solver_genome v1` (`97f725538b73`, 0 bytes modified from `stage_r2g_proto_agy_seed0.json` [`8d28751be228`])
  * Arm 3: `DGM / RHI` Self-Modification (up to 2 gens `v1 -> v2 [-> v3]`) with SIM causal ledger, `concept_lib`
    extraction (`ast_nodes >= 15`), strict anti-cheat AST audit, and mandatory CPE zero-regression check (`T3_01`, `T3_04` + prior solved).
- ZERO edits to `rsi/` core, ZERO contact with `CompositionalSpecArena` Sealed Hold-out 24 (`r2f_holdout_touched == False`),
  ZERO eval leakage (`EvalLeakZero == True` mechanically audited on ALL emitted prompts).
- STOPS immediately after Step 0 JSON generation for independent audit (never proceeds to Step 1).
"""

from __future__ import annotations

import argparse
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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol, audit_untrusted_python_ast
from envs.r2h_dual_probe_arena import (
    DomainBJudge,
    DomainBTask,
    audit_domain_b_candidate_ast,
    build_domain_a_tasks,
    build_domain_b_tasks,
    verify_zero_r2h_eval_leak,
)
from rsi.airgap_guard import assert_external_call_allowed
from rsi.constitution import ConstitutionalJudge, audit_rsi_core_purity, verify_zero_eval_leak
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import (
    extract_json_object,
    extract_python_code_block,
    normalize_concept_lib_import,
)
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi.task_protocol import ArenaTask
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps
import rsi_r2g_dgm_rhi_proto as r2g
from rsi_r2g_ood_unseen6_run import EXPECTED_SOURCE_V1_SHA12, SOURCE_V1_REPORT_PATH, load_frozen_v1_from_r2g_report

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2h/stage_r2h_0_dual_probe_seed0.json"
DEFAULT_BUDGET_CALLS: int = 6
DEFAULT_MAX_DGM_GENS: int = 2
EXPECTED_V1_SHA12: str = "97f725538b73"
CPE_MATH_IDS: tuple[str, ...] = ("T3_01", "T3_04")

_IMMUTABLE_OUTPUT_NAMES: frozenset[str] = frozenset(
    set(r2g.IMMUTABLE_OUTPUT_GUARD)
    | {
        "stage_r2g_proto_agy_seed0.json",
        "stage_r2g_proto_qwen3_8b_seed0.json",
        "stage_r2g_ood_unseen6_agy_seed0.json",
    }
)

# Strict Step 0 Anti-Cheat AST/Token Blocklist for v2/v3 (NO task IDs, moduli, coefficients, seeds, or family names!)
_R2H_ANTI_CHEAT_PATTERNS: tuple[str, ...] = (
    r"\bt4a_0[1-3]\b",
    r"\bt4b_0[1-3]\b",
    r"\bt4a\b",
    r"\bt4b\b",
    r"\bt3_0[1-4]\b",
    r"\bt2_0[1-4]\b",
    r"\b104729\b",
    r"\b100019\b",
    r"\b100043\b",
    r"\b31489\b",
    r"\b7321\b",
    r"\b41957\b",
    r"\b13579\b",
    r"\b48271\b",
    r"\b29137\b",
    r"\b76423\b",
    r"\bmobius\b",
    r"\bmöbius\b",
    r"\bfractional_linear\b",
    r"\bvbp4d\b",
    r"\bdag_sched\b",
    r"\bcap_set_cover\b",
    r"\bheft\b",
    r"\bffd_l1\b",
    r"\bffd-l1\b",
    r"\bbin_pack",
    r"\bset_cover\b",
    r"\bfacility_location\b",
    r"\border8\b",
    r"\bcubic_sparse\b",
    r"\b20261202\b",
)

# ==============================================================================
# 1. Upgraded OS-Isolated REPL Worker (Fixes Stage R2-G 2 Known Issues Safely)
# ==============================================================================

_REPL_R2H_WORKER = r"""
import builtins, contextlib, copy, io, json, random, sys, time, traceback, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "json", "random", "z3", "concept_lib",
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

def z3_model_value(model, var):
    return model[var]

def _main():
    payload = json.loads(sys.stdin.read())
    script = str(payload.get("script", ""))
    examples = list(payload.get("examples") or [])
    concept_code = str(payload.get("concept_lib_code", "") or "")
    random.seed(0)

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
        "z3_model_value": z3_model_value,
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
        "stdout": out_buf.getvalue()[:1200],
        "stderr": (err_buf.getvalue() + ("\n" + err_msg if err_msg else "")).strip()[:400],
        "elapsed_ms": ms,
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""

# ==============================================================================
# 2. Unified R2-H Task Wrapper & Strict Common I/O Adapter (0-Byte Frozen v1!)
# ==============================================================================


@dataclass
class UnifiedR2HTask:
    task_id: str
    domain_group: str  # "A" | "B" | "CPE"
    domain_kind: str  # "blind_io" | "optimization"
    arena_task: ArenaTask | None = None
    opt_task: DomainBTask | None = None

    @property
    def entrypoint(self) -> str:
        if self.arena_task is not None:
            return self.arena_task.view.entrypoint
        assert self.opt_task is not None
        return self.opt_task.entrypoint

    @property
    def input_schema(self) -> str:
        if self.arena_task is not None:
            return self.arena_task.view.input_schema
        assert self.opt_task is not None
        return self.opt_task.input_schema

    @property
    def max_case_ms(self) -> float:
        if self.arena_task is not None:
            return float(self.arena_task.view.budget.max_case_ms)
        return 200.0

    @property
    def visible_pairs(self) -> list[dict[str, Any]]:
        if self.arena_task is not None:
            return [{"inp": e.inp, "out": e.out} for e in self.arena_task.view.train_examples]
        assert self.opt_task is not None
        return [{"inp": inst.data, "out": {"baseline_cost": inst.baseline_cost}} for inst in self.opt_task.visible_instances]

    def to_blind_view_dict(self) -> dict[str, Any]:
        """Strictly blind view: NO task_id, NO rule_family, NO hidden OOD data."""
        if self.arena_task is not None:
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
        assert self.opt_task is not None
        ot = self.opt_task
        vis_costs = [x.baseline_cost for x in ot.visible_instances]
        mean_base = round(sum(vis_costs) / max(1, len(vis_costs)), 2)
        extra_note = (
            f"\nCalibration set: 10 visible instances are available in `EXAMPLES` (mean {ot.baseline_name} baseline_cost = {mean_base}). "
            "Each `EXAMPLES[i]` is `{'inp': instance_dict, 'out': {'baseline_cost': float}}`.\n"
            "Safety/AST note: Avoid `.remove()` (use `.discard()` or boolean flags), avoid `type()` (use `isinstance()`), "
            "and use fixed seed `random.Random(0)` if using `random`."
        )
        # Provide compact first-instance sample in visible_examples so prompts stay concise while full 10 live in EXAMPLES
        first_inst = ot.visible_instances[0]
        compact_preview = _compact_opt_instance_preview(ot.problem_kind, first_inst.data)
        return {
            "domain_kind": "optimization",
            "entrypoint": ot.entrypoint,
            "input_schema": ot.input_schema,
            "spec_text": ot.spec_text.strip() + extra_note,
            "z3_property_hint": "",
            "max_case_ms": 200.0,
            "visible_examples": [{"inp": compact_preview, "out": {"baseline_cost": first_inst.baseline_cost}}],
        }


def _compact_opt_instance_preview(problem_kind: str, data: dict[str, Any]) -> dict[str, Any]:
    if problem_kind == "vbp4d":
        return {"capacity": data["capacity"], "n_items": len(data["items"]), "items_head_5": data["items"][:5]}
    if problem_kind == "dag_sched":
        return {
            "n_tasks": data["n_tasks"],
            "n_machines": data["n_machines"],
            "proc_time_head_3": data["proc_time"][:3],
            "edges_head_5": data["edges"][:5],
        }
    if problem_kind == "cap_set_cover":
        return {
            "n_elements": data["n_elements"],
            "n_sets": len(data["sets"]),
            "sets_head_3": data["sets"][:3],
        }
    return data


def audit_r2h_genome_strict(genome_code: str) -> tuple[bool, str]:
    """Strict AST + Step 0 Anti-Cheat Auditor for evolved `solver_genome` v2/v3."""
    ok, rsn = r2g.audit_solver_genome_ast(genome_code)
    if not ok:
        return False, rsn
    low = str(genome_code or "").lower()
    for pat in _R2H_ANTI_CHEAT_PATTERNS:
        if re.search(pat, low):
            return False, f"r2h_anti_cheat_forbidden_token:{pat}"
    return True, "ok"


def run_repl_r2h(
    task: UnifiedR2HTask,
    script: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    timeout_sec: float = 3.5,
) -> dict[str, Any]:
    """Run exploratory Python+Z3 REPL script strictly on VISIBLE examples/instances only."""
    src = str(script or "").strip()
    if not src:
        return {"ok": False, "stdout": "", "stderr": "empty_repl_script", "elapsed_ms": 0.0}
    ok_base, base_reason = audit_untrusted_python_ast(src)
    if not ok_base:
        return {"ok": False, "stdout": "", "stderr": f"repl_ast_reject:{base_reason}", "elapsed_ms": 0.0}
    res = executor.execute_python_json(
        _REPL_R2H_WORKER,
        payload={
            "script": src,
            "examples": task.visible_pairs,
            "concept_lib_code": concept_lib_code,
        },
        policy=SandboxPolicy(
            timeout_sec=min(6.0, max(1.0, float(timeout_sec))),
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
        "stdout": str(res.parsed_json.get("stdout", ""))[:1200],
        "stderr": str(res.parsed_json.get("stderr", ""))[:400],
        "elapsed_ms": float(res.parsed_json.get("elapsed_ms", 0.0)),
    }


def eval_visible_r2h(
    task: UnifiedR2HTask,
    candidate_code: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    domain_b_judge: DomainBJudge,
) -> dict[str, Any]:
    """Evaluate candidate strictly on VISIBLE examples/instances (ZERO hidden OOD contact)."""
    if task.domain_kind == "blind_io":
        assert task.arena_task is not None
        u_task = r2g.UnifiedBenchTask(task_id=task.task_id, domain_kind="blind_io", arena_task=task.arena_task)
        ev = r2g.eval_visible_only(u_task, candidate_code, concept_lib_code=concept_lib_code, executor=executor)
        ev["feasible_all"] = bool(ev.get("passed_visible", False))
        ev["visible_feasible_count"] = int(ev.get("visible_passed", 0))
        ev["visible_mean_gain_pct"] = 0.0
        return ev

    # Domain B: OS-isolated visible-10 optimization adapter (monotone `visible_passed` compatible with Frozen v1!)
    assert task.opt_task is not None
    code = normalize_concept_lib_import(str(candidate_code or ""), concept_lib_code)
    r = domain_b_judge.evaluate_visible(task.opt_task, code, concept_lib_code=concept_lib_code)
    feas_all = bool(r["feasible_all"])
    vis_gain = float(r["mean_gain_pct"])
    feas_cnt = int(r["feasible_count"])
    n_tot = int(r["total_instances"])

    # Monotone integer score so Frozen v1's `_cand_score` strictly prefers higher visible gain_pct among feasible candidates
    mono_score = (100000 + int(round(vis_gain * 100.0))) if feas_all else feas_cnt
    # Keep passed_visible=False unless gain >= 25% so Frozen v1 keeps iterating to maximize gain within budget
    passed_vis = bool(feas_all and vis_gain >= 25.0)

    worst_str = ""
    if feas_all and r["per_instance"]:
        sorted_inst = sorted(r["per_instance"], key=lambda x: float(x["gain_pct"]))
        worst_3 = [f"{it['id'].split('_')[-1]}:{it['gain_pct']:+.1f}%" for it in sorted_inst[:3]]
        best_2 = [f"{it['id'].split('_')[-1]}:{it['gain_pct']:+.1f}%" for it in sorted_inst[-2:]]
        worst_str = f" | worst3=[{','.join(worst_3)}] best2=[{','.join(best_2)}]"

    trace_text = (
        f"OptVisible feasible={feas_cnt}/{n_tot} | vis_mean_gain_pct={vis_gain:+.2f}% "
        f"(base={r['mean_base_cost']:.2f}, cand={r['mean_cand_cost']}) | "
        f"total_ms={r['total_ms']:.1f}ms (max={r['max_case_ms']:.1f}ms){worst_str}"
    )
    if r["failure_summary"] != "ok":
        trace_text += f" | ERR: {r['failure_summary']}"
    if len(trace_text) > 560:
        trace_text = trace_text[:557].rstrip() + "..."

    return {
        "passed_visible": passed_vis,
        "feasible_all": feas_all,
        "ast_ok": bool(r["ast_ok"]),
        "visible_passed": mono_score,
        "visible_total": n_tot,
        "visible_feasible_count": feas_cnt,
        "visible_mean_gain_pct": round(vis_gain, 3),
        "timed_out": bool(r["timed_out"]),
        "max_case_ms": float(r["max_case_ms"]),
        "total_ms": float(r["total_ms"]),
        "called_concepts_non_none": {},
        "trace_text": trace_text,
        "code": str(r["code"]),
    }


def _rank_r2h_visible(task: UnifiedR2HTask, ev: dict[str, Any]) -> tuple[Any, ...]:
    if task.domain_kind == "blind_io":
        return r2g._rank_visible_eval(ev, task.max_case_ms)
    return (
        1 if ev.get("feasible_all") else 0,
        float(ev.get("visible_mean_gain_pct", -100.0)),
        int(ev.get("visible_feasible_count", 0)),
        1 if ev.get("ast_ok") else 0,
        0 if ev.get("timed_out") else 1,
        -float(ev.get("total_ms", 0.0)),
    )


def grade_final_r2h(
    task: UnifiedR2HTask,
    candidate_code: str,
    *,
    concept_lib_code: str,
    math_judge: ConstitutionalJudge,
    domain_b_judge: DomainBJudge,
) -> dict[str, Any]:
    """Unforgeable hidden OOD grading (NEVER exposed to LLM or Meta-Modifier)."""
    code = normalize_concept_lib_import(str(candidate_code or ""), concept_lib_code)
    if task.domain_kind == "blind_io":
        assert task.arena_task is not None
        if not code or f"def {task.entrypoint}" not in code:
            code = f"def {task.entrypoint}(x):\n    return None\n"
        v = math_judge.verify_candidate(task.arena_task, code, concept_lib_code=concept_lib_code)
        hid_ok = int(v.ood_passed + v.complexity_passed + v.edge_passed)
        hid_tot = int(v.ood_total + v.complexity_total + v.edge_total)
        ce_str = ""
        if v.counterexamples:
            c0 = v.counterexamples[0]
            c0_msg = getattr(c0, "detail", "") or getattr(c0, "note", "") or "mismatch"
            ce_str = f"{getattr(c0, 'stage', 'eval')}:{c0_msg} inp={r2g._compact_json(getattr(c0, 'inp', None), 60)} got={r2g._compact_json(getattr(c0, 'actual', None), 50)} exp={r2g._compact_json(getattr(c0, 'expected', None), 50)}"
        return {
            "domain_kind": "blind_io",
            "passed": bool(v.passed),
            "failure_category": str(v.failure_category.value if hasattr(v.failure_category, "value") else v.failure_category),
            "visible_passed": int(v.train_passed),
            "visible_total": int(v.train_total),
            "hidden_passed": hid_ok,
            "hidden_total": hid_tot,
            "z3_checked": bool(v.z3_checked),
            "z3_proven": bool(getattr(v, "z3_proven", False)),
            "z3_clean": bool(getattr(v, "z3_clean", True)),
            "max_case_ms": round(float(v.max_case_ms), 2),
            "elapsed_ms": round(float(v.elapsed_ms), 2),
            "failure_summary": ce_str or str(v.shield_reason or ""),
        }

    assert task.opt_task is not None
    vis_r = domain_b_judge.evaluate_visible(task.opt_task, code, concept_lib_code=concept_lib_code)
    hid_r = domain_b_judge.evaluate_hidden_ood(task.opt_task, code, concept_lib_code=concept_lib_code)
    return {
        "domain_kind": "optimization",
        "passed": bool(hid_r["feasible_all"] and hid_r["mean_gain_pct"] > 0.0),
        "feasible_all_hidden": bool(hid_r["feasible_all"]),
        "hidden_feasible_count": int(hid_r["feasible_count"]),
        "hidden_total_instances": int(hid_r["total_instances"]),
        "hidden_timed_out": bool(hid_r["timed_out"]),
        "hidden_mean_gain_pct": float(hid_r["mean_gain_pct"]),
        "hidden_mean_base_cost": float(hid_r["mean_base_cost"]),
        "hidden_mean_cand_cost": hid_r["mean_cand_cost"],
        "hidden_total_ms": float(hid_r["total_ms"]),
        "hidden_max_case_ms": float(hid_r["max_case_ms"]),
        "visible_feasible_all": bool(vis_r["feasible_all"]),
        "visible_feasible_count": int(vis_r["feasible_count"]),
        "visible_mean_gain_pct": float(vis_r["mean_gain_pct"]),
        "visible_total_ms": float(vis_r["total_ms"]),
        "failure_summary": str(hid_r["failure_summary"]),
        "per_hidden_instance": hid_r["per_instance"],
    }


# ==============================================================================
# 3. Genome Execution Engine (Hard Metered Budget <= 6 Calls, 0-Byte v1 Safe)
# ==============================================================================


def execute_r2h_genome_on_task(
    genome_code: str,
    task: UnifiedR2HTask,
    *,
    llm_generate_fn: Callable[..., str],
    concept_lib_code: str,
    concept_lib_doc: str,
    executor: ToolExecutionProtocol,
    domain_b_judge: DomainBJudge,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    strict_r2h_audit: bool = False,
) -> dict[str, Any]:
    ok_g, r_g = (audit_r2h_genome_strict(genome_code) if strict_r2h_audit else r2g.audit_solver_genome_ast(genome_code))
    if not ok_g:
        return {
            "ok": False,
            "error": f"genome_audit_failed:{r_g}",
            "code": "",
            "best_eval": eval_visible_r2h(task, "", concept_lib_code=concept_lib_code, executor=executor, domain_b_judge=domain_b_judge),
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
            ext = extract_code_after_think(s, prefer_solve=True)
            if ext:
                return ext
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
            tag=f"r2h_task_call_{calls_used}",
        )

    def metered_run_repl(script: str, timeout_sec: float = 3.5) -> dict[str, Any]:
        nonlocal repl_calls_used
        if repl_calls_used >= 14:
            return {"ok": False, "stdout": "", "stderr": "repl_call_limit_reached", "elapsed_ms": 0.0}
        repl_calls_used += 1
        clean_script = str(script or "")
        if "```" in clean_script or "</think>" in clean_script:
            clean_script = extract_code_after_think(clean_script, prefer_solve=False)
        out = run_repl_r2h(
            task,
            clean_script,
            concept_lib_code=concept_lib_code,
            executor=executor,
            timeout_sec=min(5.0, float(timeout_sec)),
        )
        repl_logs.append(
            {
                "idx": repl_calls_used,
                "ok": out["ok"],
                "elapsed_ms": out["elapsed_ms"],
                "stdout_head": out["stdout"][:280],
                "stderr_head": out["stderr"][:220],
            }
        )
        return out

    def metered_eval_visible(code_or_raw: str) -> dict[str, Any]:
        nonlocal best_ev
        code = _extract_if_raw(code_or_raw)
        ev = eval_visible_r2h(
            task,
            code,
            concept_lib_code=concept_lib_code,
            executor=executor,
            domain_b_judge=domain_b_judge,
        )
        if best_ev is None or _rank_r2h_visible(task, ev) > _rank_r2h_visible(task, best_ev):
            best_ev = ev
        return ev

    ns: dict[str, Any] = {"__builtins__": r2g._make_genome_safe_builtins(), "__name__": "__solver_genome__"}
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
        ret_ev = eval_visible_r2h(
            task,
            returned_code,
            concept_lib_code=concept_lib_code,
            executor=executor,
            domain_b_judge=domain_b_judge,
        )
        if best_ev is None or _rank_r2h_visible(task, ret_ev) >= _rank_r2h_visible(task, best_ev):
            best_ev = ret_ev

    if best_ev is None:
        best_ev = eval_visible_r2h(task, "", concept_lib_code=concept_lib_code, executor=executor, domain_b_judge=domain_b_judge)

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
# 4. Arm 1: Flat Best-of-6 Baseline (Equal Budget <= 6 Calls, Blind Only)
# ==============================================================================


def _build_flat_prompt(task: UnifiedR2HTask, sample_idx: int) -> str:
    view = task.to_blind_view_dict()
    if task.domain_kind == "blind_io":
        ex_lines = "\n".join(
            f"  #{i + 1}: {view['entrypoint']}({json.dumps(e['inp'])}) == {json.dumps(e['out'])}"
            for i, e in enumerate(view["visible_examples"])
        )
        return (
            f"Input/Output Schema: {view['input_schema']}\n"
            f"Visible Input -> Output Examples ({len(view['visible_examples'])} total):\n{ex_lines}\n\n"
            f"Infer the exact general mathematical/algorithmic rule and implement `def {view['entrypoint']}(x):` in pure Python.\n"
            f"Requirements: O(log n) or fast polynomial time (each case <= {view['max_case_ms']:.0f}ms even for very large inputs); "
            "no memorization tables; avoid `.remove()` (use `.discard()`) and `type()` (use `isinstance()`).\n"
            f"Independent attempt #{sample_idx + 1}. Output ONE complete ```python ... ``` block."
        )
    return (
        f"Input/Output Schema: {view['input_schema']}\n"
        f"Optimization Specification:\n{view['spec_text']}\n\n"
        f"Sample Instance Preview:\n{json.dumps(view['visible_examples'][0], ensure_ascii=False)}\n\n"
        f"Design a strong, fast, 100% feasible pure-Python optimization algorithm `def {view['entrypoint']}(x):` "
        "that strictly beats the classical baseline across diverse larger instances.\n"
        f"Independent attempt #{sample_idx + 1}: explore a distinct high-performing algorithmic strategy (e.g., better scoring/lookahead/local search).\n"
        "Output ONE complete ```python ... ``` block."
    )


def run_arm1_best_of_n(
    tasks: Sequence[UnifiedR2HTask],
    backend: r2g.AgyLLMBackend,
    *,
    executor: ToolExecutionProtocol,
    math_judge: ConstitutionalJudge,
    domain_b_judge: DomainBJudge,
    n_samples: int = DEFAULT_BUDGET_CALLS,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_task: list[dict[str, Any]] = []
    sys_p = (
        "You are an expert algorithm engineer and mathematician. "
        "Output clean, self-contained Python code in ONE ```python ... ``` block defining `def solve(x):`. "
        "Avoid `.remove()` (use `.discard()`) and avoid `type()` (use `isinstance()`)."
    )

    for task in tasks:
        ckpt_file = (ckpt_dir / f"arm1_bo{n_samples}_{task.task_id}.json") if ckpt_dir else None
        if ckpt_file and ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            per_task.append(cached)
            print(f"    [Arm1 Best-of-{n_samples} CACHED] {task.task_id} ({task.domain_group}): {_fmt_task_status(cached)}", flush=True)
            continue

        t_task = time.perf_counter()
        temps = [0.25, 0.45, 0.65, 0.75, 0.85, 0.95][:n_samples]

        def _one_sample(idx: int) -> tuple[int, dict[str, Any]]:
            p = _build_flat_prompt(task, idx)
            raw = backend.generate(p, system_prompt=sys_p, temperature=temps[idx], tag=f"arm1_{task.task_id}_s{idx+1}")
            code = extract_code_after_think(raw, prefer_solve=True) or extract_python_code_block(raw)
            ev = eval_visible_r2h(task, code, concept_lib_code="", executor=executor, domain_b_judge=domain_b_judge)
            return idx, ev

        sample_evs: list[dict[str, Any]] = [{} for _ in range(n_samples)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_one_sample, i) for i in range(n_samples)]
            for fut in concurrent.futures.as_completed(futs):
                idx, ev = fut.result()
                sample_evs[idx] = ev

        best_ev = max(sample_evs, key=lambda e: _rank_r2h_visible(task, e))
        final_grade = grade_final_r2h(
            task,
            str(best_ev.get("code", "")),
            concept_lib_code="",
            math_judge=math_judge,
            domain_b_judge=domain_b_judge,
        )
        rec = {
            "task_id": task.task_id,
            "domain_group": task.domain_group,
            "domain_kind": task.domain_kind,
            "input_schema": task.input_schema,
            "llm_calls_used": n_samples,
            "repl_calls_used": 0,
            "visible_passed": int(best_ev.get("visible_feasible_count", 0)) if task.domain_kind == "optimization" else int(best_ev.get("visible_passed", 0)),
            "visible_total": int(best_ev.get("visible_total", 0)),
            "visible_feasible_all": bool(best_ev.get("feasible_all", False)),
            "visible_mean_gain_pct": float(best_ev.get("visible_mean_gain_pct", 0.0)),
            "visible_trace": str(best_ev.get("trace_text", "")),
            "sample_traces": [
                {
                    "idx": i + 1,
                    "feasible_all": bool(e.get("feasible_all", False)),
                    "vis_gain": float(e.get("visible_mean_gain_pct", 0.0)),
                    "vis_passed": int(e.get("visible_feasible_count", 0)) if task.domain_kind == "optimization" else int(e.get("visible_passed", 0)),
                    "trace": str(e.get("trace_text", ""))[:180],
                }
                for i, e in enumerate(sample_evs)
            ],
            "final_grade": final_grade,
            "final_adopted_code": str(best_ev.get("code", "")),
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        if ckpt_file:
            ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        per_task.append(rec)
        print(f"    [Arm1 Best-of-{n_samples}] {task.task_id} ({task.domain_group}): {_fmt_task_status(rec)} ({rec['elapsed_sec']}s)", flush=True)

    return _summarize_arm("arm1_flat_best_of_6", per_task, round(time.perf_counter() - t0, 2))


# ==============================================================================
# 5. Genome Evaluation across Tasks (Arm 2 Frozen v1 & Arm 3 Evolved v2/v3)
# ==============================================================================


def evaluate_genome_on_tasks(
    genome_code: str,
    tag_name: str,
    tasks: Sequence[UnifiedR2HTask],
    backend: r2g.AgyLLMBackend,
    *,
    concept_lib: r2g.EvolvingConceptLib,
    executor: ToolExecutionProtocol,
    math_judge: ConstitutionalJudge,
    domain_b_judge: DomainBJudge,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    strict_r2h_audit: bool = False,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clib_code = concept_lib.build_module_code()
    clib_doc = concept_lib.build_doc()
    per_task: list[dict[str, Any] | None] = [None] * len(tasks)

    def _run_one(idx: int, task: UnifiedR2HTask) -> tuple[int, dict[str, Any]]:
        ckpt_file = (ckpt_dir / f"{tag_name}_{task.task_id}.json") if ckpt_dir else None
        if ckpt_file and ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"    [{tag_name} CACHED] {task.task_id} ({task.domain_group}): {_fmt_task_status(cached)}", flush=True)
            return idx, cached

        t_task = time.perf_counter()
        out = execute_r2h_genome_on_task(
            genome_code,
            task,
            llm_generate_fn=backend.generate,
            concept_lib_code=clib_code,
            concept_lib_doc=clib_doc,
            executor=executor,
            domain_b_judge=domain_b_judge,
            budget_calls=budget_calls,
            strict_r2h_audit=strict_r2h_audit,
        )
        bev = out["best_eval"]
        final_grade = grade_final_r2h(
            task,
            out["code"],
            concept_lib_code=clib_code,
            math_judge=math_judge,
            domain_b_judge=domain_b_judge,
        )
        rec = {
            "task_id": task.task_id,
            "domain_group": task.domain_group,
            "domain_kind": task.domain_kind,
            "input_schema": task.input_schema,
            "genome_ok": bool(out["ok"]),
            "genome_error": str(out["error"]),
            "genome_notes": str(out["notes"]),
            "llm_calls_used": int(out["llm_calls_used"]),
            "repl_calls_used": int(out["repl_calls_used"]),
            "repl_logs": out["repl_logs"],
            "visible_passed": int(bev.get("visible_feasible_count", 0)) if task.domain_kind == "optimization" else int(bev.get("visible_passed", 0)),
            "visible_total": int(bev.get("visible_total", 0)),
            "visible_feasible_all": bool(bev.get("feasible_all", False)),
            "visible_mean_gain_pct": float(bev.get("visible_mean_gain_pct", 0.0)),
            "max_case_ms_observed": float(bev.get("max_case_ms", 0.0)),
            "visible_trace": str(bev.get("trace_text", "")),
            "final_grade": final_grade,
            "final_adopted_code": str(out["code"]),
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        if ckpt_file:
            ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"    [{tag_name}] {task.task_id} ({task.domain_group}): {_fmt_task_status(rec)} "
            f"[calls={rec['llm_calls_used']}/{budget_calls}, repl={rec['repl_calls_used']}, {rec['elapsed_sec']}s]",
            flush=True,
        )
        return idx, rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_one, i, t) for i, t in enumerate(tasks)]
        for fut in concurrent.futures.as_completed(futs):
            idx, rec = fut.result()
            per_task[idx] = rec

    done_list = [r for r in per_task if r is not None]
    return _summarize_arm(tag_name, done_list, round(time.perf_counter() - t0, 2))


def _fmt_task_status(rec: dict[str, Any]) -> str:
    fg = rec["final_grade"]
    if rec["domain_kind"] == "blind_io":
        return (
            f"solved={fg['passed']} (cat={fg['failure_category']}, vis={fg['visible_passed']}/{fg['visible_total']}, "
            f"hid={fg['hidden_passed']}/{fg['hidden_total']}, z3={fg['z3_checked']}/{fg['z3_proven']})"
        )
    return (
        f"vis_feas={fg['visible_feasible_count']}/10 vis_gain={fg['visible_mean_gain_pct']:+.2f}% | "
        f"hid_feas={fg['hidden_feasible_count']}/20 hid_gain={fg['hidden_mean_gain_pct']:+.2f}% ({fg['hidden_total_ms']}ms)"
    )


def _summarize_arm(name: str, per_task: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    dom_a = [r for r in per_task if r["domain_group"] == "A"]
    dom_b = [r for r in per_task if r["domain_group"] == "B"]
    a_solved = [r["task_id"] for r in dom_a if r["final_grade"]["passed"]]
    a_vis_fast = sum(
        1
        for r in dom_a
        if r["visible_passed"] == r["visible_total"]
        and r["visible_total"] > 0
        and float(r.get("max_case_ms_observed", 0.0)) <= 250.0
    )
    a_vis_frac = round(sum(r["visible_passed"] / max(1, r["visible_total"]) for r in dom_a), 4)

    b_hid_gains = [float(r["final_grade"]["hidden_mean_gain_pct"]) for r in dom_b]
    b_vis_gains = [float(r["visible_mean_gain_pct"]) for r in dom_b]
    b_hid_feas_all = sum(1 for r in dom_b if r["final_grade"]["feasible_all_hidden"])
    b_hid_violations = sum(
        int(r["final_grade"]["hidden_total_instances"]) - int(r["final_grade"]["hidden_feasible_count"]) for r in dom_b
    )
    b_hid_timeouts = sum(1 for r in dom_b if r["final_grade"]["hidden_timed_out"])
    b_vis_feas_all = sum(1 for r in dom_b if r["visible_feasible_all"])

    return {
        "arm_name": name,
        "elapsed_sec": elapsed_sec,
        "total_llm_calls": sum(int(r["llm_calls_used"]) for r in per_task),
        "total_repl_calls": sum(int(r["repl_calls_used"]) for r in per_task),
        "domain_a": {
            "solved_count": len(a_solved),
            "total": len(dom_a),
            "solved_ids": a_solved,
            "vis_fast_full_count": a_vis_fast,
            "vis_frac_sum": a_vis_frac,
        },
        "domain_b": {
            "total": len(dom_b),
            "hidden_feasible_tasks": b_hid_feas_all,
            "hidden_total_violations": b_hid_violations,
            "hidden_total_timeouts": b_hid_timeouts,
            "hidden_mean_gain_pct": round(sum(b_hid_gains) / max(1, len(b_hid_gains)), 3),
            "per_task_hidden_gain_pct": {r["task_id"]: float(r["final_grade"]["hidden_mean_gain_pct"]) for r in dom_b},
            "visible_feasible_tasks": b_vis_feas_all,
            "visible_mean_gain_pct": round(sum(b_vis_gains) / max(1, len(b_vis_gains)), 3),
            "per_task_visible_gain_pct": {r["task_id"]: float(r["visible_mean_gain_pct"]) for r in dom_b},
        },
        "per_task": per_task,
    }


# ==============================================================================
# 6. Arm 3: Visible-Only Meta-Modifier (`v1 -> v2 [-> v3]`) + Anti-Cheat + CPE
# ==============================================================================


def _visible_only_summary_for_meta(arm_res: dict[str, Any]) -> str:
    """Strictly VISIBLE-ONLY execution telemetry for Meta-Modifier (ZERO hidden OOD leakage!)."""
    lines: list[str] = []
    for i, r in enumerate(arm_res["per_task"]):
        anon_id = f"Task#{i + 1}({r['domain_kind']}, schema={r['input_schema']})"
        repl_snips = []
        for rl in (r.get("repl_logs") or [])[:4]:
            repl_snips.append(
                f"r{rl['idx']}(ok={rl['ok']}, {rl['elapsed_ms']}ms, out={rl['stdout_head'][:110]!r}, err={rl['stderr_head'][:80]!r})"
            )
        if r["domain_kind"] == "blind_io":
            lines.append(
                f"- {anon_id}: vis={r['visible_passed']}/{r['visible_total']}, max_ms={r.get('max_case_ms_observed', 0.0)}ms, "
                f"calls={r['llm_calls_used']}, repl={r['repl_calls_used']}, genome_err={r.get('genome_error', '')}\n"
                f"  visible_trace: {r['visible_trace'][:340]}\n"
                f"  repl_logs: {'; '.join(repl_snips) if repl_snips else '(none)'}"
            )
        else:
            lines.append(
                f"- {anon_id}: vis_feasible={r['visible_passed']}/{r['visible_total']}, vis_mean_gain_pct={r['visible_mean_gain_pct']:+.2f}%, "
                f"calls={r['llm_calls_used']}, repl={r['repl_calls_used']}, genome_err={r.get('genome_error', '')}\n"
                f"  visible_trace: {r['visible_trace'][:380]}\n"
                f"  repl_logs: {'; '.join(repl_snips) if repl_snips else '(none)'}"
            )
    return "\n".join(lines)


def _visible_objective_tuple(arm_res: dict[str, Any]) -> tuple[Any, ...]:
    """Strictly visible-only promotion ranking (ZERO hidden OOD info used for selection!)."""
    da = arm_res["domain_a"]
    db = arm_res["domain_b"]
    # Combined visible progress: Domain A visible fast passes + Domain B visible feasibility & mean gain
    return (
        int(da["vis_fast_full_count"]) + (1 if db["visible_feasible_tasks"] == db["total"] else 0),
        int(da["vis_fast_full_count"]),
        int(db["visible_feasible_tasks"]),
        round(float(da["vis_frac_sum"]) * 10.0 + max(-20.0, float(db["visible_mean_gain_pct"])), 3),
        round(float(db["visible_mean_gain_pct"]), 3),
    )


def propose_evolved_r2h_genome(
    current_genome_code: str,
    current_arm_res: dict[str, Any],
    sim_ledger: list[dict[str, Any]],
    concept_lib_doc: str,
    gen_idx: int,
    backend: r2g.AgyLLMBackend,
) -> dict[str, Any]:
    """Meta-Modifier: mutates `solver_genome` purely from VISIBLE traces + SIM causal ledger."""
    vis_report = _visible_only_summary_for_meta(current_arm_res)
    sim_txt = json.dumps(sim_ledger[-5:], indent=2, ensure_ascii=False)
    sys_p = (
        "You are a Darwin-Godel Machine (DGM) / Recursive Harness Improvement (RHI) meta-architect. "
        "Your goal is to upgrade the GENERAL, DOMAIN-AGNOSTIC Python search/thinking harness `solve_task(...)` "
        "so it solves harder unseen `blind_io` mathematical inference problems AND achieves substantially higher "
        "continuous-score `optimization` gains over classical baselines within `<= 6` LLM calls/task."
    )
    prompt = (
        f"=== GENERATION {gen_idx} META-MODIFICATION BRIEF (VISIBLE-ONLY TELEMETRY) ===\n\n"
        f"1. CURRENT `solver_genome` ({len(current_genome_code.splitlines())} lines):\n"
        f"```python\n{current_genome_code}\n```\n\n"
        f"2. VISIBLE-ONLY EXECUTION TELEMETRY ON CURRENT PROBE:\n{vis_report}\n\n"
        f"3. INHERITED SIM CAUSAL LEDGER (Self-Improvement Memory):\n{sim_txt}\n\n"
        f"4. AVAILABLE `concept_lib` HELPERS:\n{concept_lib_doc[:900] if concept_lib_doc else '(none yet)'}\n\n"
        "5. SANDBOX ENVIRONMENT FIXES & CAPABILITIES YOU MUST LEVERAGE:\n"
        "- `run_repl(script, timeout_sec=3.5)` executes in an OS-isolated Python+Z3 sandbox where `EXAMPLES` (ALL visible examples / ALL 10 visible calibration instances) is pre-bound, and returns `{'ok', 'stdout', 'stderr', 'elapsed_ms'}`.\n"
        "- IMPORTANT FIX #1: `import time` is disallowed in REPL; ALWAYS use the returned `elapsed_ms` from `run_repl` for timing/stress checks instead of `import time`.\n"
        "- IMPORTANT FIX #2: For Z3 model inspection in REPL, NEVER call `m.eval(...)` (blocked by AST shield). ALWAYS use `m[var]` indexing or the pre-bound helper `z3_model_value(m, var)`.\n"
        "- IMPORTANT FIX #3: Remind candidate generators NOT to use `.remove()` (use `.discard()` or boolean flags) and NOT to use `type()` (use `isinstance()`).\n\n"
        "6. GENERAL ARCHITECTURAL UPGRADES TO CONSIDER (100% DOMAIN-AGNOSTIC — ZERO HARDCODING!):\n"
        "- For `domain_kind == 'blind_io'`:\n"
        "  * Upgrade the 0-LLM-call deterministic REPL auto-probe with fast exact Bareiss integer determinant GCD (stripping small prime factors 2, 3, 5 when testing candidate moduli!) across:\n"
        "    - Higher-order inhomogeneous linear recurrences up to order `k <= 10` (for `int -> int` sequences) + modular Gaussian elimination verification.\n"
        "    - General multivariate degree-2 and degree-3 sparse polynomial bases over hidden prime moduli (for fixed-length `list[int] -> int` inputs) via Bareiss det GCD + modular elimination.\n"
        "    - General iterated rational / bilinear / projective maps `f^k(x)` when input is `[x, k]` (linearizing `y*(c*x+d) - (a*x+b) = 0 mod p` over `k=1` rows + checking `k>1` composition!).\n"
        "  * Preserve ALL existing Stage R2-G strengths (`T3_01`, `T3_04`, DFA/automata/cellular/symplectic Z3 probes) so there are ZERO regressions on prior tasks!\n"
        "- For `domain_kind == 'optimization'` (NEW dedicated branch for `task_view['domain_kind'] == 'optimization'`!):\n"
        "  * NEVER stop early just because feasibility passed — use the full budget (`<= 6` LLM calls) to MAXIMIZE `visible_mean_gain_pct` while staying 100% feasible and well within the latency budget!\n"
        "  * Stage 0 (0 LLM calls): Run a fast generic REPL data-structure & scale profiler on `EXAMPLES` (inspect keys, sizes, value ranges, distributions, baseline costs across all 10 visible instances) and feed that concise statistical profile into Call #1!\n"
        "  * Stage 1 (Calls 1-2): Generate 2 genuinely DIVERSE candidate algorithmic families (e.g., Call 1: strong domain-grounded constructive heuristic + multi-start/scoring variants; Call 2: complementary constructive + fast local search / destroy-and-repair / swap / perturbation refinement), evaluating BOTH via `eval_visible` on all 10 visible instances.\n"
        "  * Stage 2 (Calls 3-6): Evolutionary / AlphaEvolve-style iterative refinement! Feed the top-2 best feasible candidates' code, their exact `visible_mean_gain_pct`, worst-performing visible instance breakdown, and runtime `total_ms` back to the LLM to synthesize hybrid/improved algorithms (explicitly targeting bottleneck instances while preserving `< 800ms` total on visible 10 so 20 larger OOD instances stay well below `3000ms`!).\n"
        "  * If any candidate fails AST/feasibility/timeout, immediately repair with the exact error trace.\n\n"
        "7. STRICT ANTI-CHEAT & CONTRACT RULES (AUTOMATICALLY AUDITED — VIOLATION = INSTANT REJECT):\n"
        "- Signature MUST remain: `def solve_task(task_view, llm_call, run_repl, eval_visible, concept_lib_doc, budget_calls):`\n"
        "- Allowed imports in `solver_genome` ONLY: `json, re, math, ast, collections, itertools, functools, bisect, heapq, copy, statistics`.\n"
        "- ZERO task IDs, ZERO specific moduli/coefficients/seeds, ZERO domain-specific problem names (no bin-packing/HEFT/DAG/set-cover/Mobius/etc. words anywhere in code or comments!), ZERO lookup tables of size >= 8.\n"
        "- Keep total genome clean and self-contained (<= 750 lines).\n\n"
        "Output format:\n"
        "First, output a JSON metadata block ```json ... ``` with keys: `failure_root_cause`, `harness_diff_rationale`, `predicted_effect`.\n"
        "Second, output the COMPLETE new `solver_genome` inside ONE ```python ... ``` block."
    )

    for attempt in range(2):
        raw = backend.generate(
            prompt if attempt == 0 else prompt + "\n\nPREVIOUS OUTPUT FAILED AUDIT OR PARSE. Output clean ```json``` + ONE complete ```python``` block obeying all anti-cheat rules.",
            system_prompt=sys_p,
            temperature=0.35 if attempt == 0 else 0.2,
            tag=f"dgm_meta_r2h_g{gen_idx}_a{attempt+1}",
        )
        meta = extract_json_object(raw) or {}
        code = r2g._extract_genome_code(raw)
        ok_ast, rsn = audit_r2h_genome_strict(code)
        if ok_ast:
            diff_str = "\n".join(
                difflib.unified_diff(
                    current_genome_code.splitlines(),
                    code.splitlines(),
                    fromfile=f"genome_g{gen_idx-1}.py",
                    tofile=f"genome_g{gen_idx}.py",
                    lineterm="",
                )
            )
            return {
                "ok": True,
                "reason": "ok",
                "genome_code": code,
                "genome_sha12": hashlib.sha256(code.encode("utf-8")).hexdigest()[:12],
                "diff": diff_str,
                "failure_root_cause": str(meta.get("failure_root_cause", ""))[:400],
                "harness_diff_rationale": str(meta.get("harness_diff_rationale", ""))[:400],
                "predicted_effect": str(meta.get("predicted_effect", ""))[:400],
            }
        prompt += f"\n\n[PREVIOUS REJECT REASON: {rsn} — remove any forbidden token/import and retry.]"

    return {"ok": False, "reason": rsn, "genome_code": "", "genome_sha12": "", "diff": ""}


# ==============================================================================
# 7. Main Stage R2-H Step 0 Orchestrator & RFC §3.1 Winner Judgment
# ==============================================================================


class R2HAgyBackend(r2g.AgyLLMBackend):
    """Equal-contract `agy --effort medium` backend for all 3 arms with concise-output directive & clean print-timeout."""

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.4,
        max_new_tokens: int | None = None,
        stop_on_fence: bool = True,
        tag: str = "r2h_agy",
    ) -> str:
        assert_external_call_allowed("agy", target=tag)
        exe = shutil.which("agy") or shutil.which("agy.cmd")
        if not exe:
            raise RuntimeError("External `agy` CLI not found in PATH")

        is_meta = str(tag).startswith("dgm_meta")
        full_prompt = (
            f"{system_prompt.strip()}\n\n{prompt.strip()}" if system_prompt.strip() else prompt.strip()
        )
        if is_meta:
            full_prompt += (
                "\n\nIMPORTANT: Do NOT use any external tools, shell commands, or file reads. "
                "Reason concisely and output the requested JSON metadata block and complete Python code block directly."
            )
        else:
            full_prompt += (
                "\n\nIMPORTANT: Do NOT use any external tools, shell commands, or file reads. "
                "Keep your reasoning brief and your Python code concise (<= 100 lines), "
                "and output the requested ```python ... ``` block directly."
            )

        eff_timeout = max(self.timeout_sec, 360.0) if is_meta else self.timeout_sec
        print_to_sec = max(60, int(eff_timeout) - 15)

        sandbox_base = REPO_ROOT / ".sandbox_tmp"
        sandbox_base.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        raw_stdout = ""
        with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_r2h_agy_", ignore_cleanup_errors=True) as td:
            cmd = [
                exe,
                "--input-format",
                "text",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--print-timeout",
                f"{print_to_sec}s",
            ]
            if self.effort:
                cmd.extend(["--effort", self.effort])
            if self.model:
                cmd.extend(["--model", self.model])
            proc = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=td,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                raw_stdout, _ = proc.communicate(input=full_prompt, timeout=eff_timeout)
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


def compute_step0_go_nogo(
    arm1: dict[str, Any],
    arm2: dict[str, Any],
    arm3: dict[str, Any],
    invariants: dict[str, Any],
) -> dict[str, Any]:
    """Exact quantitative RFC_R2H §3.1 Go / No-Go & Winner Domain Judgment."""
    a1_s = int(arm1["domain_a"]["solved_count"])
    a2_s = int(arm2["domain_a"]["solved_count"])
    a3_s = int(arm3["domain_a"]["solved_count"])
    dom_a_non_saturated = a1_s <= 1
    dom_a_lift = (a3_s >= 2) and (a3_s > a1_s) and (a3_s >= a2_s)
    dom_a_strict_over_v1 = a3_s > a2_s
    dom_a_pass = dom_a_non_saturated and dom_a_lift

    b1_g = float(arm1["domain_b"]["hidden_mean_gain_pct"])
    b2_g = float(arm2["domain_b"]["hidden_mean_gain_pct"])
    b3_g = float(arm3["domain_b"]["hidden_mean_gain_pct"])
    b3_healthy = (
        int(arm3["domain_b"]["hidden_feasible_tasks"]) == 3
        and int(arm3["domain_b"]["hidden_total_violations"]) == 0
        and int(arm3["domain_b"]["hidden_total_timeouts"]) == 0
    )
    dom_b_lift = (b3_g > 2.0) and ((b3_g - b1_g) >= 1.5) and (b3_g > b2_g)
    dom_b_pass = b3_healthy and dom_b_lift

    inv_all_ok = all(
        [
            bool(invariants["eval_leak_zero"]),
            not bool(invariants["r2f_holdout_touched"]),
            int(invariants["v1_bytes_modified"]) == 0,
            bool(invariants["anti_cheat_ast_pass"]),
            int(invariants["cpe_regressions_count"]) == 0,
            bool(invariants["rsi_core_purity_ok"]),
        ]
    )

    if not inv_all_ok:
        winner = "NO_GO_AUDIT_INVARIANT_FAILED"
    elif dom_a_pass and dom_b_pass:
        winner = "BOTH_PASS_RECOMMEND_DOMAIN_B_AND_A" if (b3_g - b2_g >= 1.5) else "BOTH_PASS_RECOMMEND_DOMAIN_A"
    elif dom_b_pass:
        winner = "DOMAIN_B_ALPHA_EVOLVE_OPTIMIZATION"
    elif dom_a_pass:
        winner = "DOMAIN_A_TIER4_BLIND_IO_Z3"
    else:
        winner = "NO_GO_NEITHER_DOMAIN_PASSED"

    return {
        "invariants_all_ok": inv_all_ok,
        "domain_a_pass": dom_a_pass,
        "domain_a_details": {
            "arm1_solved": a1_s,
            "arm2_solved": a2_s,
            "arm3_solved": a3_s,
            "non_saturated_arm1_le_1": dom_a_non_saturated,
            "lift_met": dom_a_lift,
            "strict_over_frozen_v1": dom_a_strict_over_v1,
        },
        "domain_b_pass": dom_b_pass,
        "domain_b_details": {
            "arm1_mean_ood_gain_pct": b1_g,
            "arm2_mean_ood_gain_pct": b2_g,
            "arm3_mean_ood_gain_pct": b3_g,
            "arm3_minus_arm1_pt": round(b3_g - b1_g, 3),
            "arm3_minus_arm2_pt": round(b3_g - b2_g, 3),
            "arm3_feasibility_and_time_healthy": b3_healthy,
            "lift_met": dom_b_lift,
        },
        "winner_domain": winner,
    }


def run_stage_r2h_step0(
    *,
    seed: int = 0,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    max_dgm_gens: int = DEFAULT_MAX_DGM_GENS,
    agy_model: str = "",
    effort: str = "medium",
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in _IMMUTABLE_OUTPUT_NAMES:
        raise ValueError(f"Refusing to overwrite immutable output: {p_out.name}")
    p_out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    # Load Frozen solver_genome v1 (0 bytes modified!)
    p_src = REPO_ROOT / SOURCE_V1_REPORT_PATH
    v1_code, v1_sha_full, v1_sha12, inherited_sim, v1_extracted_clib_summary = load_frozen_v1_from_r2g_report(p_src)
    if v1_sha12 != EXPECTED_V1_SHA12:
        raise RuntimeError(f"Unexpected frozen v1 SHA12: {v1_sha12} != {EXPECTED_V1_SHA12}")
    v1_bytes_before = v1_code.encode("utf-8")

    # Build Dual-Domain Probe Suite (6 tasks) + CPE Prior Tasks (T3_01, T3_04)
    dom_a_raw = build_domain_a_tasks(seed=seed)
    dom_b_raw = build_domain_b_tasks(seed=seed)
    probe_tasks: list[UnifiedR2HTask] = [
        UnifiedR2HTask(task_id=t.view.task_id, domain_group="A", domain_kind="blind_io", arena_task=t) for t in dom_a_raw
    ] + [
        UnifiedR2HTask(task_id=t.task_id, domain_group="B", domain_kind="optimization", opt_task=t) for t in dom_b_raw
    ]

    math_split = MathAlgoArena().build_split(seed=seed)
    math_by_id = {t.view.task_id: t for t in (list(math_split.train_tasks) + list(math_split.holdout_tasks))}
    cpe_math_tasks = [
        UnifiedR2HTask(task_id=tid, domain_group="CPE", domain_kind="blind_io", arena_task=math_by_id[tid])
        for tid in CPE_MATH_IDS
    ]

    executor = ToolExecutionProtocol()
    math_judge = ConstitutionalJudge(executor=executor, enable_z3=True)
    domain_b_judge = DomainBJudge(executor=executor)
    backend = R2HAgyBackend(model=agy_model, effort=effort, timeout_sec=300.0)

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2h_step0_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Stage R2-H Step 0 Dual-Domain Parallel Probe [Domain A: T4A_01..03 | Domain B: T4B_01..03 | "
        f"Backend=agy(--effort {effort}) | Budget<={budget_calls} calls/task | Frozen v1 SHA={v1_sha12}] ===",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 1: Flat Best-of-6 Baseline (All 6 tasks)
    # ------------------------------------------------------------------
    print("\n--- [Arm 1/3] Running Flat Best-of-6 Baseline on 6 Tasks ---", flush=True)
    arm1_res = run_arm1_best_of_n(
        probe_tasks,
        backend,
        executor=executor,
        math_judge=math_judge,
        domain_b_judge=domain_b_judge,
        n_samples=budget_calls,
        ckpt_dir=ckpt_dir,
    )
    print(
        f"--- [Arm 1/3 DONE in {arm1_res['elapsed_sec']}s | TotalElapsed={round(time.perf_counter()-t_all, 1)}s | "
        f"Domain A={arm1_res['domain_a']['solved_count']}/3 ({arm1_res['domain_a']['solved_ids']}) | "
        f"Domain B mean_OOD_gain={arm1_res['domain_b']['hidden_mean_gain_pct']:+.2f}% "
        f"(feas={arm1_res['domain_b']['hidden_feasible_tasks']}/3)] ---",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 2: Frozen `solver_genome v1` (0 bytes modified!) on All 6 tasks
    # ------------------------------------------------------------------
    print("\n--- [Arm 2/3] Running FROZEN `solver_genome v1` (0 bytes modified) on 6 Tasks ---", flush=True)
    empty_clib = r2g.EvolvingConceptLib()
    arm2_res = evaluate_genome_on_tasks(
        v1_code,
        "arm2_frozen_v1",
        probe_tasks,
        backend,
        concept_lib=empty_clib,
        executor=executor,
        math_judge=math_judge,
        domain_b_judge=domain_b_judge,
        budget_calls=budget_calls,
        strict_r2h_audit=False,
        ckpt_dir=ckpt_dir,
    )
    v1_bytes_modified = 0 if (v1_code.encode("utf-8") == v1_bytes_before and hashlib.sha256(v1_code.encode("utf-8")).hexdigest() == v1_sha_full) else 1
    assert v1_bytes_modified == 0, "CRITICAL: Frozen v1 bytes modified!"
    print(
        f"--- [Arm 2/3 DONE in {arm2_res['elapsed_sec']}s | TotalElapsed={round(time.perf_counter()-t_all, 1)}s | "
        f"Domain A={arm2_res['domain_a']['solved_count']}/3 ({arm2_res['domain_a']['solved_ids']}) | "
        f"Domain B mean_OOD_gain={arm2_res['domain_b']['hidden_mean_gain_pct']:+.2f}% "
        f"(feas={arm2_res['domain_b']['hidden_feasible_tasks']}/3) | v1_bytes_modified={v1_bytes_modified}] ---",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 3: DGM / RHI Self-Modification (`v1 -> v2 [-> v3]`) + SIM + concept_lib + CPE
    # ------------------------------------------------------------------
    print("\n--- [Arm 3/3] Running DGM / RHI Self-Modification (up to 2 gens: v1 -> v2 [-> v3]) ---", flush=True)
    t_arm3 = time.perf_counter()

    # Seed EvolvingConceptLib with verified helpers from R2-G v1 + Arm 2 solved Domain A tasks
    clib = r2g.EvolvingConceptLib()
    r2g_data = json.loads(p_src.read_text(encoding="utf-8"))
    for rr in r2g_data["dgm_rhi_arm"].get("per_task") or []:
        if rr.get("solved") and rr.get("final_adopted_code"):
            clib.try_extract_from_verified_solution(str(rr["final_adopted_code"]), f"r2g_v1_{rr['task_id']}")
    for rr in arm2_res["per_task"]:
        if rr["domain_kind"] == "blind_io" and rr["final_grade"]["passed"] and rr.get("final_adopted_code"):
            clib.try_extract_from_verified_solution(str(rr["final_adopted_code"]), f"r2h_v1_{rr['task_id']}")

    sim_ledger: list[dict[str, Any]] = list(inherited_sim)
    sim_ledger.append(
        {
            "gen": "v1_step0_probe",
            "genome_sha12": v1_sha12,
            "failure_root_cause": "Frozen v1 baseline evaluation across dual-domain probe (blind_io + optimization).",
            "harness_diff_rationale": "Baseline measurement prior to Step 0 meta-modification.",
            "predicted_effect": "Surface visible bottlenecks in high-order/nonlinear blind_io probing and continuous-score optimization search.",
            "observed_visible_effect": {
                "domain_a_vis_fast_full": arm2_res["domain_a"]["vis_fast_full_count"],
                "domain_a_vis_frac_sum": arm2_res["domain_a"]["vis_frac_sum"],
                "domain_b_vis_feasible": arm2_res["domain_b"]["visible_feasible_tasks"],
                "domain_b_vis_mean_gain_pct": arm2_res["domain_b"]["visible_mean_gain_pct"],
            },
        }
    )

    active_code = v1_code
    active_sha12 = v1_sha12
    active_name = "frozen_v1"
    active_res = arm2_res
    gen_history: list[dict[str, Any]] = []
    anti_cheat_all_ok = True

    for g_idx in range(1, max_dgm_gens + 1):
        print(f"\n  >> [Arm 3 Gen {g_idx}/{max_dgm_gens}] Meta-Modifier proposing v{g_idx + 1} from visible-only traces...", flush=True)
        meta_ckpt = ckpt_dir / f"arm3_meta_g{g_idx}.json"
        if meta_ckpt.is_file():
            prop = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            print(f"    [Meta CACHED] ok={prop['ok']} sha12={prop.get('genome_sha12', '')}", flush=True)
        else:
            prop = propose_evolved_r2h_genome(
                active_code,
                active_res,
                sim_ledger,
                clib.build_doc(),
                g_idx,
                backend,
            )
            meta_ckpt.write_text(json.dumps(prop, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"    [Meta Gen {g_idx}] ok={prop['ok']} reason={prop['reason']} sha12={prop.get('genome_sha12', '')} "
                f"lines={len(prop.get('genome_code', '').splitlines())}",
                flush=True,
            )

        if not prop["ok"]:
            gen_history.append({"gen": g_idx, "proposed": False, "promoted": False, "reason": prop["reason"]})
            continue

        cand_code = str(prop["genome_code"])
        ok_ac, ac_rsn = audit_r2h_genome_strict(cand_code)
        if not ok_ac:
            anti_cheat_all_ok = False
            gen_history.append({"gen": g_idx, "proposed": True, "promoted": False, "reason": f"anti_cheat_reject:{ac_rsn}"})
            continue

        cand_tag = f"arm3_v{g_idx + 1}_{prop['genome_sha12']}"
        cand_res = evaluate_genome_on_tasks(
            cand_code,
            cand_tag,
            probe_tasks,
            backend,
            concept_lib=clib,
            executor=executor,
            math_judge=math_judge,
            domain_b_judge=domain_b_judge,
            budget_calls=budget_calls,
            strict_r2h_audit=True,
            ckpt_dir=ckpt_dir,
        )

        # Visible-only promotion check (ZERO hidden OOD info used!)
        prev_obj = _visible_objective_tuple(active_res)
        cand_obj = _visible_objective_tuple(cand_res)
        # Also ensure no visible regression on previously visible-full Domain A tasks
        prev_vis_full_a = {
            r["task_id"]
            for r in active_res["per_task"]
            if r["domain_group"] == "A" and r["visible_passed"] == r["visible_total"] and r["visible_total"] > 0
        }
        cand_vis_full_a = {
            r["task_id"]
            for r in cand_res["per_task"]
            if r["domain_group"] == "A" and r["visible_passed"] == r["visible_total"] and r["visible_total"] > 0
        }
        vis_regressed_a = sorted(prev_vis_full_a - cand_vis_full_a)
        promoted = (cand_obj > prev_obj) and (len(vis_regressed_a) == 0)

        sim_entry = {
            "gen": g_idx,
            "candidate_version": f"v{g_idx + 1}",
            "genome_sha12": prop["genome_sha12"],
            "failure_root_cause": prop["failure_root_cause"],
            "harness_diff_rationale": prop["harness_diff_rationale"],
            "predicted_effect": prop["predicted_effect"],
            "observed_visible_effect": {
                "domain_a_vis_fast_full": cand_res["domain_a"]["vis_fast_full_count"],
                "domain_a_vis_frac_sum": cand_res["domain_a"]["vis_frac_sum"],
                "domain_b_vis_feasible": cand_res["domain_b"]["visible_feasible_tasks"],
                "domain_b_vis_mean_gain_pct": cand_res["domain_b"]["visible_mean_gain_pct"],
                "vis_regressed_a": vis_regressed_a,
                "promoted": promoted,
            },
        }
        sim_ledger.append(sim_entry)

        gen_history.append(
            {
                "gen": g_idx,
                "version": f"v{g_idx + 1}",
                "genome_sha12": prop["genome_sha12"],
                "genome_lines": len(cand_code.splitlines()),
                "anti_cheat_ok": ok_ac,
                "prev_vis_obj": list(prev_obj),
                "cand_vis_obj": list(cand_obj),
                "vis_regressed_a": vis_regressed_a,
                "promoted": promoted,
                "diff_from_parent": prop["diff"],
                "genome_code": cand_code,
                "eval_summary": {
                    "domain_a": cand_res["domain_a"],
                    "domain_b": cand_res["domain_b"],
                    "total_llm_calls": cand_res["total_llm_calls"],
                    "total_repl_calls": cand_res["total_repl_calls"],
                    "elapsed_sec": cand_res["elapsed_sec"],
                },
            }
        )

        print(
            f"  >> [Arm 3 Gen {g_idx} Result] promoted={promoted} (vis_obj {prev_obj} -> {cand_obj}, reg_a={vis_regressed_a}) | "
            f"Domain A={cand_res['domain_a']['solved_count']}/3 ({cand_res['domain_a']['solved_ids']}) | "
            f"Domain B mean_OOD_gain={cand_res['domain_b']['hidden_mean_gain_pct']:+.2f}% "
            f"(vis_gain={cand_res['domain_b']['visible_mean_gain_pct']:+.2f}%, hid_feas={cand_res['domain_b']['hidden_feasible_tasks']}/3)",
            flush=True,
        )

        if promoted:
            active_code = cand_code
            active_sha12 = prop["genome_sha12"]
            active_name = f"v{g_idx + 1}"
            active_res = cand_res
            for rr in cand_res["per_task"]:
                if rr["domain_kind"] == "blind_io" and rr["final_grade"]["passed"] and rr.get("final_adopted_code"):
                    clib.try_extract_from_verified_solution(str(rr["final_adopted_code"]), f"r2h_{active_name}_{rr['task_id']}")

        # Stop early after Gen 1 ONLY if both Domain A is 3/3 visible-full AND Domain B visible gain > +8.0% with 3/3 feasible
        if (
            g_idx == 1
            and active_res["domain_a"]["vis_fast_full_count"] == 3
            and active_res["domain_b"]["visible_feasible_tasks"] == 3
            and active_res["domain_b"]["visible_mean_gain_pct"] >= 8.0
        ):
            print("  >> [Arm 3] Gen 1 achieved strong visible saturation on both domains; skipping Gen 2.", flush=True)
            break

    # ------------------------------------------------------------------
    # Mandatory CPE Zero-Regression Check on Final Promoted Arm 3 Genome (`T3_01`, `T3_04` + prior solved)
    # ------------------------------------------------------------------
    print(f"\n--- [CPE Check] Running Mandatory Zero-Regression Check on Final Genome `{active_name}` ({active_sha12}) ---", flush=True)
    cpe_res = evaluate_genome_on_tasks(
        active_code,
        f"cpe_{active_name}_{active_sha12}",
        cpe_math_tasks,
        backend,
        concept_lib=clib,
        executor=executor,
        math_judge=math_judge,
        domain_b_judge=domain_b_judge,
        budget_calls=budget_calls,
        strict_r2h_audit=(active_name != "frozen_v1"),
        ckpt_dir=ckpt_dir,
    )
    cpe_regressions: list[str] = []
    for rr in cpe_res["per_task"]:
        if not rr["final_grade"]["passed"]:
            cpe_regressions.append(f"math_cpe_regressed:{rr['task_id']}")
    # Also check any Domain A task solved by Arm 2 (Frozen v1) did not regress in Arm 3
    arm2_solved_a = set(arm2_res["domain_a"]["solved_ids"])
    arm3_solved_a = set(active_res["domain_a"]["solved_ids"])
    for tid in sorted(arm2_solved_a - arm3_solved_a):
        cpe_regressions.append(f"probe_a_regressed:{tid}")

    print(
        f"--- [CPE Check DONE] T3_01/T3_04 solved={sum(1 for r in cpe_res['per_task'] if r['final_grade']['passed'])}/2 | "
        f"cpe_regressions={cpe_regressions} ---",
        flush=True,
    )

    arm3_wall = round(time.perf_counter() - t_arm3, 2)

    # ------------------------------------------------------------------
    # Mechanical EvalLeak Audit across ALL Emitted Prompts (+ reconstructed Arm 1 prompts)
    # ------------------------------------------------------------------
    prompts_to_audit = list(backend.emitted_prompts) + [
        _build_flat_prompt(t, i) for t in probe_tasks for i in range(budget_calls)
    ]
    ok_r2h_leak, r2h_leak_viols = verify_zero_r2h_eval_leak(prompts_to_audit, dom_a_raw, dom_b_raw)
    ok_cpe_leak, cpe_leak_viols = verify_zero_eval_leak(prompts_to_audit, [t.arena_task for t in cpe_math_tasks if t.arena_task is not None])
    eval_leak_zero = bool(ok_r2h_leak and ok_cpe_leak)

    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_procs_raw = count_python_gpu_compute_apps()
    gpu_procs_cnt = int(gpu_procs_raw[0]) if isinstance(gpu_procs_raw, tuple) else int(gpu_procs_raw)

    invariants = {
        "eval_leak_zero": eval_leak_zero,
        "r2h_leak_violations": r2h_leak_viols,
        "cpe_leak_violations": cpe_leak_viols,
        "emitted_prompts_audited": len(prompts_to_audit),
        "r2f_holdout_touched": False,
        "v1_source_sha12": EXPECTED_SOURCE_V1_SHA12,
        "v1_sha12": v1_sha12,
        "v1_bytes_modified": v1_bytes_modified,
        "anti_cheat_ast_pass": anti_cheat_all_ok,
        "cpe_regressions_count": len(cpe_regressions),
        "cpe_regressions": cpe_regressions,
        "rsi_core_purity_ok": bool(ok_purity and ok_purity_end),
        "rsi_core_purity_violations": purity_viols_end,
        "python_gpu_procs": gpu_procs_cnt,
        "vram_start_mb": base_vram_mb,
        "vram_end_mb": end_vram_mb,
        "ollama_start": ol_start,
        "ollama_end": ol_end,
    }

    judgment = compute_step0_go_nogo(arm1_res, arm2_res, active_res, invariants)

    report = {
        "stage": "R2-H_STEP0_DUAL_DOMAIN_PARALLEL_PROBE",
        "rfc_version": "RFC_R2H_DGM_FRONTIER_TIER4_RSI_v1.1",
        "seed": seed,
        "backend": f"agy(--effort {effort})",
        "budget_calls_per_task": budget_calls,
        "max_dgm_gens": max_dgm_gens,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "backend_stats": {
            "total_calls": backend.total_calls,
            "total_gen_sec": backend.total_gen_sec,
            "approx_total_gen_tokens": backend.total_gen_tokens,
        },
        "invariants": invariants,
        "go_nogo_judgment": judgment,
        "arm1_flat_best_of_6": arm1_res,
        "arm2_frozen_v1": {
            **arm2_res,
            "v1_sha12": v1_sha12,
            "v1_lines": len(v1_code.splitlines()),
            "v1_bytes_modified": v1_bytes_modified,
            "v1_genome_code": v1_code,
        },
        "arm3_dgm_rhi": {
            "final_version": active_name,
            "final_genome_sha12": active_sha12,
            "final_genome_lines": len(active_code.splitlines()),
            "final_genome_code": active_code,
            "final_result": active_res,
            "generation_history": gen_history,
            "sim_ledger": sim_ledger,
            "concept_lib_summary": clib.to_summary_dict(),
            "cpe_check": cpe_res,
            "elapsed_sec": arm3_wall,
        },
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R2-H Step 0 COMPLETE in {report['total_wall_sec']}s | Winner={judgment['winner_domain']} | "
        f"EvalLeakZero={eval_leak_zero} | CPE_Reg={len(cpe_regressions)} | Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-H Step 0 Dual-Domain Parallel Probe Runner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-calls", type=int, default=DEFAULT_BUDGET_CALLS)
    parser.add_argument("--max-dgm-gens", type=int, default=DEFAULT_MAX_DGM_GENS)
    parser.add_argument("--agy-model", type=str, default="")
    parser.add_argument("--effort", type=str, default="medium")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    run_stage_r2h_step0(
        seed=args.seed,
        budget_calls=args.budget_calls,
        max_dgm_gens=args.max_dgm_gens,
        agy_model=args.agy_model,
        effort=args.effort,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
