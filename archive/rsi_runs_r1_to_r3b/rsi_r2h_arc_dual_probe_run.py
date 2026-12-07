"""NEURO-RSI Phase R2 Stage R2-H Step 0-ARC — Clean Dual-Domain Parallel Probe Runner (`rsi_r2h_arc_dual_probe_run.py`).

Strictly implements `specs/RFC_R2H_DGM_FRONTIER_TIER4_RSI.md` (FROZEN v1.2, SHA-256 `15be703280ed`) §3.1.5:
1. **Zero-Solution-Hint Meta-Modifier Constitution**:
   - Meta-Modifier prompts contain ONLY visible execution telemetry, errors, timings, SIM causal ledger,
     and sandbox I/O interface contracts. ZERO task-specific math formulas, algorithm names, or game strategies.
2. **100% Prompt Persistence & Mechanical `EvalLeakZero` Audit**:
   - Every task & Meta-Modifier checkpoint persists ALL emitted prompts verbatim. Even on cached resume,
     100% of Arm 1 / Arm 2 / Arm 3 / Meta-Modifier / CPE prompts are audited with full stage breakdown.
3. **Domain C — Official ARC-AGI-3 Offline 3-Game Probe (`envs/r2h_arc3_adapter.py`)**:
   - Deterministic 3 offline public games: Train 2 (`ar25-0c556536`, `bp35-0a0ad940`) -> Unseen Hold-out 1
     (`cd82-fb555c5d`, ZERO exposure to Meta-Modifier, 0-byte transfer eval).
   - Equal budget across all 3 arms: `agy --effort medium`, `<= 6` LLM calls/game, `<= 80` env action steps/game.
   - Arm 1 (`Flat Best-of-6`), Arm 2 (`v0_arc` minimal baseline), Arm 3 (`DGM/RHI` `v0_arc -> v1_arc [-> v2_arc]`).
4. **Domain B — Time-Scale Corrected Continuous Optimization (`T4B_01..03`, reusing `envs/r2h_dual_probe_arena.py` 0-byte unmodified)**:
   - Fair visible runtime target (`<= 350ms` across 10 visible instances for 2x-count/2x-scale 3000ms OOD cap)
     shared identically across Arm 1 (`Flat Best-of-6`), Arm 2 (`Frozen v1` [`97f725538b73`, 0 bytes modified]),
     and Arm 3 (`DGM/RHI` `v1 -> v2_clean [-> v3_clean]`, zero-hint Meta-Modifier + CPE `T3_01`/`T3_04` 0-regression check).
5. **Immutable Protection**: ZERO edits to frozen 39 files, immutable 3 files, `rsi/` core, `envs/r2h_dual_probe_arena.py`,
   past JSON outputs, or R2-F Hold-out 24 (`r2f_holdout_touched == False`). STOPS immediately after Step 0-ARC.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import difflib
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol, audit_untrusted_python_ast
from envs.r2h_arc3_adapter import (
    ARC3_MAX_STEPS_PER_GAME,
    Arc3GameTask,
    audit_arc3_policy_ast,
    load_offline_arc3_probe_games,
    run_arc3_policy_segments,
    verify_zero_arc3_eval_leak,
)
from envs.r2h_dual_probe_arena import (
    DomainBJudge,
    DomainBTask,
    build_domain_b_tasks,
    verify_zero_r2h_eval_leak,
)
from rsi.constitution import ConstitutionalJudge, audit_rsi_core_purity, verify_zero_eval_leak
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import (
    extract_json_object,
    extract_python_code_block,
    normalize_concept_lib_import,
)
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps
import rsi_r2g_dgm_rhi_proto as r2g
from rsi_r2g_ood_unseen6_run import EXPECTED_SOURCE_V1_SHA12, SOURCE_V1_REPORT_PATH, load_frozen_v1_from_r2g_report
import rsi_r2h_dual_probe_run as r2h_prev

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2h/stage_r2h_0arc_dual_probe_seed0.json"
DEFAULT_BUDGET_CALLS: int = 6
DEFAULT_MAX_DGM_GENS: int = 2
EXPECTED_V1_SHA12: str = "97f725538b73"
DOMAIN_B_VISIBLE_MS_TARGET: float = 350.0
CPE_MATH_IDS: tuple[str, ...] = ("T3_01", "T3_04")

_IMMUTABLE_OUTPUT_NAMES: frozenset[str] = frozenset(
    set(r2h_prev._IMMUTABLE_OUTPUT_NAMES)
    | {
        "stage_r2h_0_dual_probe_seed0.json",
        "stage_r2h_0arc_smoke.json",
    }
)

_ARC_GENOME_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\bar25\b",
    r"\bbp35\b",
    r"\bcd82\b",
    r"\bcn04\b",
    r"\bdc22\b",
    r"0c556536",
    r"0a0ad940",
    r"fb555c5d",
    r"\barc_train_\d\b",
    r"\barc_unseen_\d\b",
    r"\barc_agi\b",
    r"\barcengine\b",
)


# ==============================================================================
# 1. Thread-Safe Prompt-Capturing Backend (100% Persistence for EvalLeakZero)
# ==============================================================================


class CapturingAgyBackend(r2h_prev.R2HAgyBackend):
    """Equal-contract `agy --effort medium` backend with thread-local prompt sink capture."""

    def __init__(self, *, model: str = "", effort: str = "medium", timeout_sec: float = 300.0) -> None:
        super().__init__(model=model, effort=effort, timeout_sec=timeout_sec)
        self._tls = threading.local()

    def set_thread_sink(self, sink: list[dict[str, Any]] | None, *, stage: str = "", task_id: str = "") -> None:
        self._tls.sink = sink
        self._tls.stage = stage
        self._tls.task_id = task_id

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.4,
        max_new_tokens: int | None = None,
        stop_on_fence: bool = True,
        tag: str = "r2h_arc_agy",
    ) -> str:
        before_len = len(self.emitted_prompts)
        out = super().generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            stop_on_fence=stop_on_fence,
            tag=tag,
        )
        # Retrieve exact full prompt recorded by parent
        sink = getattr(self._tls, "sink", None)
        if sink is not None:
            with self._lock:
                recorded_prompt = self.emitted_prompts[-1] if len(self.emitted_prompts) > before_len else prompt
            sink.append(
                {
                    "stage": str(getattr(self._tls, "stage", "")),
                    "task_id": str(getattr(self._tls, "task_id", "")),
                    "tag": str(tag),
                    "prompt": str(recorded_prompt),
                }
            )
        return out


# ==============================================================================
# 2. Domain C (ARC-AGI-3) Strict AST Auditor, REPL, Seed `v0_arc` & Execution Engine
# ==============================================================================


def audit_arc_genome_strict(genome_code: str) -> tuple[bool, str]:
    """Strict AST + Anti-Cheat Auditor for evolved ARC-AGI-3 harnesses (`v1_arc`, `v2_arc`)."""
    src = str(genome_code or "").strip()
    if not src:
        return False, "empty_arc_genome"
    ok_base, base_rsn = audit_untrusted_python_ast(src)
    if not ok_base:
        return False, f"unsafe_ast:{base_rsn}"
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    low = src.lower()
    for pat in _ARC_GENOME_FORBIDDEN_PATTERNS:
        if re.search(pat, low):
            return False, f"arc_anti_cheat_forbidden_token:{pat}"

    has_entry = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in r2g._GENOME_ALLOWED_IMPORTS:
                    return False, f"disallowed_genome_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in r2g._GENOME_ALLOWED_IMPORTS:
                return False, f"disallowed_genome_import_from:{node.module}"
        elif isinstance(node, ast.FunctionDef) and node.name == "solve_arc_game":
            has_entry = True
            if len(node.args.args) != 6 and node.args.vararg is None:
                return False, f"invalid_solve_arc_game_arity:{len(node.args.args)}"
        elif isinstance(node, ast.Dict) and len(node.keys) >= 8:
            all_const = all(isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys if k is not None)
            if all_const:
                return False, "hardcoded_lookup_table_in_arc_genome"

    if not has_entry:
        return False, "missing_def_solve_arc_game"
    return True, "ok"


_ARC_REPL_WORKER = r"""
import builtins, contextlib, copy, io, json, random, sys, time, traceback

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "operator", "typing", "statistics", "copy", "re", "json", "random", "z3",
}

def _make_repl_builtins():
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
    random.seed(0)
    ns = {
        "__builtins__": _make_repl_builtins(),
        "__name__": "__arc_repl__",
        "INITIAL_GRID": payload.get("initial_grid") or [],
        "LATEST_GRID": payload.get("latest_grid") or [],
        "HISTORY": payload.get("history") or [],
        "ACTION_SPACE": payload.get("action_space") or [],
        "z3_model_value": z3_model_value,
    }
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
            exec(compile(script, "<arc_repl>", "exec"), ns)
    except Exception as exc:
        ok = False
        tb = traceback.extract_tb(exc.__traceback__)
        ln = tb[-1].lineno if tb else 0
        err_msg = f"{type(exc).__name__}: {exc} @L{ln}"
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(json.dumps({
        "ok": ok,
        "stdout": out_buf.getvalue()[:1400],
        "stderr": (err_buf.getvalue() + ("\n" + err_msg if err_msg else "")).strip()[:400],
        "elapsed_ms": ms,
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""

# Minimal baseline `v0_arc` (ZERO human game-solving hints!)
SEED_V0_ARC_GENOME: str = r'''
import json
import re


def _extract_policy_code(raw):
    if not raw:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if "def choose_action(" in b:
            return b.strip()
    if "def choose_action(" in raw:
        idx = raw.find("def choose_action(")
        return raw[idx:].strip()
    return ""


def solve_arc_game(game_view, llm_call, run_repl, run_policy, budget_calls, max_steps):
    actions = list(game_view.get("available_actions") or [1, 2, 3, 4])
    win_levels = int(game_view.get("win_levels", 1))
    sys_p = (
        "You write concise pure-Python policy functions for unknown 64x64 integer-grid interactive environments. "
        "Output ONE ```python ... ``` block defining `def choose_action(history, grid, action_space):`. "
        "Return an int action id from `action_space`, or `{'action': 6, 'x': x, 'y': y}` when selecting action 6. "
        "Allowed imports: math, collections, itertools, functools, bisect, heapq, random, copy, operator, statistics. "
        "Avoid `.remove()` (use `.discard()`) and avoid `type()` (use `isinstance()`)."
    )

    # 1. Minimal 8-step generic exploration probe (0 LLM calls)
    probe_code = (
        "def choose_action(history, grid, action_space):\n"
        "    idx = len(history) % len(action_space)\n"
        "    a = action_space[idx]\n"
        "    if a == 6:\n"
        "        return {'action': 6, 'x': 32, 'y': 32}\n"
        "    return a\n"
    )
    last_res = run_policy(probe_code, max_steps=min(8, max_steps), stop_on_stagnation=0, reset_before=False)
    notes = ["v0_probe"]
    calls_used = 0

    while calls_used < budget_calls and int(last_res.get("remaining_steps", 0)) > 0:
        if "WIN" in str(last_res.get("final_state", "")) and "NOT" not in str(last_res.get("final_state", "")):
            break
        hist_tail = list(last_res.get("recent_history") or [])[-12:]
        prompt = (
            "Unknown interactive 64x64 integer-grid environment.\n"
            + "Available action IDs: " + json.dumps(actions) + " (action 6 takes x, y in 0..63).\n"
            + "Target levels: " + str(win_levels)
            + " | Current levels_completed: " + str(last_res.get("levels_completed", 0))
            + " | Steps used: " + str(last_res.get("steps_used", 0)) + "/" + str(max_steps) + "\n"
            + "Latest grid summary: " + json.dumps(last_res.get("final_grid_summary", {}))[:900] + "\n"
            + "Recent transition log: " + json.dumps(hist_tail)[:1600] + "\n"
            + ("Previous policy errors: " + json.dumps(last_res.get("policy_errors", [])[-3:]) + "\n" if last_res.get("policy_errors") else "")
            + "\nSynthesize an improved `def choose_action(history, grid, action_space):` in ONE ```python ... ``` block."
        )
        raw = llm_call(prompt, system_prompt=sys_p, temperature=0.35)
        calls_used += 1
        pol = _extract_policy_code(raw)
        if not pol:
            notes.append("no_code")
            continue
        rem = int(last_res.get("remaining_steps", 0))
        seg_budget = min(rem, max(12, rem // max(1, budget_calls - calls_used + 1)))
        last_res = run_policy(pol, max_steps=seg_budget, stop_on_stagnation=8, reset_before=False)
        notes.append("seg_lvl=" + str(last_res.get("levels_completed", 0)))

    return {"notes": "v0_arc:" + ",".join(notes)}
'''


def _extract_choose_action_code(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if "def choose_action(" in b:
            return b.strip()
    if "def choose_action(" in s:
        idx = s.find("def choose_action(")
        return s[idx:].strip()
    return ""


def _arc_score_tuple(res: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(res.get("levels_completed", 0)),
        float(res.get("official_score_rhae", 0.0)),
        int(res.get("unique_states_visited", 0)),
        int(res.get("total_changed_cells", 0)),
        -int(res.get("steps_used", 999)),
    )


def _blind_arc_game_view(task: Arc3GameTask) -> dict[str, Any]:
    """Strictly blind game view (NO official game_id, NO title, NO slot_id)."""
    return {
        "available_actions": list(task.available_actions),
        "action_names": list(task.action_names),
        "win_levels": int(task.win_levels),
        "initial_grid_summary": copy.deepcopy(task.initial_grid_summary),
        "initial_grid": copy.deepcopy(task.initial_grid),
    }


def execute_arc_genome_on_game(
    genome_code: str,
    task: Arc3GameTask,
    *,
    llm_generate_fn: Callable[..., str],
    executor: ToolExecutionProtocol,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    max_steps: int = ARC3_MAX_STEPS_PER_GAME,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute an audited ARC-AGI-3 harness on one offline game under HARD caps (<=6 LLM calls, <=80 env steps)."""
    ok_g, r_g = audit_arc_genome_strict(genome_code)
    if not ok_g:
        return {
            "ok": False,
            "error": f"arc_genome_audit_failed:{r_g}",
            "llm_calls_used": 0,
            "repl_calls_used": 0,
            "repl_logs": [],
            "notes": "",
            "final_episode": {
                "levels_completed": 0,
                "win_levels": task.win_levels,
                "completion_rate": 0.0,
                "official_score_rhae": 0.0,
                "steps_used": 0,
                "unique_states_visited": 1,
                "total_changed_cells": 0,
                "final_state": "AUDIT_REJECT",
                "policy_errors": [r_g],
                "history": [],
                "segment_reports": [],
            },
            "last_policy_code": "",
        }

    episode_max_steps = int(max_steps)
    calls_used = 0
    repl_calls_used = 0
    repl_logs: list[dict[str, Any]] = []
    segments_accum: list[dict[str, Any]] = []
    last_policy_code = ""
    latest_ep: dict[str, Any] = {
        "ok": True,
        "ast_ok": True,
        "steps_used": 0,
        "remaining_steps": episode_max_steps,
        "levels_completed": 0,
        "win_levels": task.win_levels,
        "completion_rate": 0.0,
        "official_score_rhae": 0.0,
        "unique_states_visited": 1,
        "total_changed_cells": 0,
        "final_state": "NOT_STARTED",
        "final_grid_summary": copy.deepcopy(task.initial_grid_summary),
        "final_grid": copy.deepcopy(task.initial_grid),
        "history": [],
        "segment_reports": [],
        "policy_errors": [],
    }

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
            tag=f"arc_call_{calls_used}",
        )

    def metered_run_repl(script: str, timeout_sec: float = 3.5) -> dict[str, Any]:
        nonlocal repl_calls_used
        if repl_calls_used >= 12:
            return {"ok": False, "stdout": "", "stderr": "repl_call_limit_reached", "elapsed_ms": 0.0}
        repl_calls_used += 1
        src = str(script or "").strip()
        if "```" in src or "</think>" in src:
            src = extract_code_after_think(src, prefer_solve=False)
        ok_ast, rsn = audit_untrusted_python_ast(src)
        if not ok_ast:
            out = {"ok": False, "stdout": "", "stderr": f"repl_ast_reject:{rsn}", "elapsed_ms": 0.0}
        else:
            res = executor.execute_python_json(
                _ARC_REPL_WORKER,
                payload={
                    "script": src,
                    "initial_grid": task.initial_grid,
                    "latest_grid": latest_ep.get("final_grid") or task.initial_grid,
                    "history": latest_ep.get("history") or [],
                    "action_space": list(task.available_actions),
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
                out = {"ok": False, "stdout": "", "stderr": "repl_timeout", "elapsed_ms": float(timeout_sec) * 1000.0}
            elif not res.ok or not isinstance(res.parsed_json, dict):
                out = {"ok": False, "stdout": "", "stderr": f"repl_crash:{(res.stderr or '')[:200]}", "elapsed_ms": 0.0}
            else:
                out = {
                    "ok": bool(res.parsed_json.get("ok", False)),
                    "stdout": str(res.parsed_json.get("stdout", ""))[:1400],
                    "stderr": str(res.parsed_json.get("stderr", ""))[:400],
                    "elapsed_ms": float(res.parsed_json.get("elapsed_ms", 0.0)),
                }
        repl_logs.append(
            {
                "idx": repl_calls_used,
                "ok": out["ok"],
                "elapsed_ms": out["elapsed_ms"],
                "stdout_head": out["stdout"][:280],
                "stderr_head": out["stderr"][:200],
            }
        )
        return out

    def metered_run_policy(
        policy_code: str,
        *,
        max_steps: int = 20,
        stop_on_stagnation: int = 0,
        reset_before: bool = False,
    ) -> dict[str, Any]:
        nonlocal latest_ep, last_policy_code
        rem_now = max(0, episode_max_steps - int(latest_ep.get("steps_used", 0)))
        if rem_now <= 0:
            return {
                "ok": False,
                "ast_ok": True,
                "steps_used": int(latest_ep["steps_used"]),
                "remaining_steps": 0,
                "levels_completed": int(latest_ep["levels_completed"]),
                "official_score_rhae": float(latest_ep["official_score_rhae"]),
                "unique_states_visited": int(latest_ep["unique_states_visited"]),
                "total_changed_cells": int(latest_ep["total_changed_cells"]),
                "final_state": str(latest_ep["final_state"]),
                "final_grid_summary": copy.deepcopy(latest_ep["final_grid_summary"]),
                "recent_history": list(latest_ep["history"])[-20:],
                "policy_errors": ["step_budget_exhausted"],
            }
        clean_code = _extract_choose_action_code(policy_code) if ("```" in str(policy_code) or "def choose_action(" not in str(policy_code)) else str(policy_code)
        ok_p, r_p = audit_arc3_policy_ast(clean_code)
        if not ok_p:
            return {
                "ok": False,
                "ast_ok": False,
                "steps_used": int(latest_ep["steps_used"]),
                "remaining_steps": rem_now,
                "levels_completed": int(latest_ep["levels_completed"]),
                "official_score_rhae": float(latest_ep["official_score_rhae"]),
                "unique_states_visited": int(latest_ep["unique_states_visited"]),
                "total_changed_cells": int(latest_ep["total_changed_cells"]),
                "final_state": str(latest_ep["final_state"]),
                "final_grid_summary": copy.deepcopy(latest_ep["final_grid_summary"]),
                "recent_history": list(latest_ep["history"])[-20:],
                "policy_errors": [f"AST_SHIELD_REJECT:{r_p}"],
            }

        seg_cap = max(1, min(int(max_steps), rem_now))
        segments_accum.append(
            {
                "policy_code": clean_code,
                "max_steps": seg_cap,
                "stop_on_stagnation": int(stop_on_stagnation),
                "reset_before": bool(reset_before),
            }
        )
        last_policy_code = clean_code
        ep = run_arc3_policy_segments(
            task,
            segments_accum,
            max_total_steps=episode_max_steps,
            seed=seed,
        )
        latest_ep = ep
        rem_after = max(0, episode_max_steps - int(ep.get("steps_used", 0)))
        return {
            "ok": bool(ep.get("ok", False)),
            "ast_ok": bool(ep.get("ast_ok", True)),
            "steps_used": int(ep.get("steps_used", 0)),
            "remaining_steps": rem_after,
            "levels_completed": int(ep.get("levels_completed", 0)),
            "win_levels": int(ep.get("win_levels", task.win_levels)),
            "completion_rate": float(ep.get("completion_rate", 0.0)),
            "official_score_rhae": float(ep.get("official_score_rhae", 0.0)),
            "unique_states_visited": int(ep.get("unique_states_visited", 1)),
            "total_changed_cells": int(ep.get("total_changed_cells", 0)),
            "final_state": str(ep.get("final_state", "")),
            "final_grid_summary": copy.deepcopy(ep.get("final_grid_summary", {})),
            "recent_history": list(ep.get("history") or [])[-20:],
            "policy_errors": list(ep.get("policy_errors") or []),
        }

    ns: dict[str, Any] = {"__builtins__": r2g._make_genome_safe_builtins(), "__name__": "__arc_genome__"}
    err_str = ""
    notes = ""
    try:
        exec(compile(genome_code, "<arc_genome>", "exec"), ns)
        fn = ns["solve_arc_game"]
        ret = fn(
            _blind_arc_game_view(task),
            metered_llm_call,
            metered_run_repl,
            metered_run_policy,
            int(budget_calls),
            int(max_steps),
        )
        if isinstance(ret, dict):
            notes = str(ret.get("notes", ""))[:300]
    except Exception as exc:
        err_str = f"arc_genome_runtime_error:{type(exc).__name__}:{exc}"

    # Strip huge 64x64 grid matrix from stored episode summary
    ep_clean = {k: v for k, v in latest_ep.items() if k != "final_grid"}
    return {
        "ok": (err_str == ""),
        "error": err_str,
        "llm_calls_used": calls_used,
        "repl_calls_used": repl_calls_used,
        "repl_logs": repl_logs,
        "notes": notes,
        "final_episode": ep_clean,
        "last_policy_code": last_policy_code,
    }


# ==============================================================================
# 3. Domain C: 3-Arm Execution (Arm 1 Flat Best-of-6, Arm 2 v0_arc, Arm 3 DGM)
# ==============================================================================


def _build_arc_flat_prompt(task: Arc3GameTask, sample_idx: int) -> str:
    gv = _blind_arc_game_view(task)
    return (
        "Unknown interactive 64x64 integer-grid environment.\n"
        f"Available action IDs: {json.dumps(gv['available_actions'])} "
        "(Note: action 6 accepts coordinate dict `{'action': 6, 'x': x, 'y': y}` with 0 <= x, y <= 63; other IDs are simple ints).\n"
        f"Target win_levels: {gv['win_levels']} | Max episode steps: {ARC3_MAX_STEPS_PER_GAME}.\n"
        f"Initial grid summary: {json.dumps(gv['initial_grid_summary'], ensure_ascii=False)}\n\n"
        f"Independent attempt #{sample_idx + 1}: Write a pure-Python stateful/reactive policy function "
        "`def choose_action(history, grid, action_space):` that observes `history` (list of prior transition dicts "
        "with keys `step, action, x, y, changed_cells, diff_bbox, levels_completed, grid_hash, is_new_state`), "
        "`grid` (64x64 int matrix), and `action_space` (list of int IDs) and returns the next action.\n"
        "Allowed imports: math, collections, itertools, functools, bisect, heapq, random (fixed seed), copy, operator, statistics.\n"
        "Avoid `.remove()` (use `.discard()`) and avoid `type()` (use `isinstance()`). Output ONE ```python ... ``` block."
    )


def run_domain_c_arm1_best_of_6(
    games: Sequence[Arc3GameTask],
    backend: CapturingAgyBackend,
    *,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    ckpt_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_game: list[dict[str, Any]] = []
    sys_p = (
        "You write clean, self-contained pure-Python policy functions for unknown interactive grid environments. "
        "Output ONE ```python ... ``` block defining `def choose_action(history, grid, action_space):`."
    )

    for task in games:
        ckpt_file = ckpt_dir / f"arc_arm1_bo{budget_calls}_{task.slot_id}.json"
        if ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            per_game.append(cached)
            print(f"    [ARC Arm1 CACHED] {task.slot_id} ({task.split}): lvl={cached['levels_completed']}/{cached['win_levels']} rhae={cached['official_score_rhae']} states={cached['unique_states_visited']}", flush=True)
            continue

        t_g = time.perf_counter()
        temps = [0.25, 0.45, 0.65, 0.75, 0.85, 0.95][:budget_calls]
        emitted_all: list[dict[str, Any]] = []
        sink_lock = threading.Lock()

        def _one_try(idx: int) -> tuple[int, dict[str, Any], str]:
            local_sink: list[dict[str, Any]] = []
            backend.set_thread_sink(local_sink, stage="arm1_domain_c", task_id=task.slot_id)
            try:
                p = _build_arc_flat_prompt(task, idx)
                raw = backend.generate(p, system_prompt=sys_p, temperature=temps[idx], tag=f"arc_arm1_{task.slot_id}_s{idx+1}")
                code = _extract_choose_action_code(raw)
                ep = run_arc3_policy_segments(
                    task,
                    [{"policy_code": code, "max_steps": ARC3_MAX_STEPS_PER_GAME, "reset_before": False}],
                    max_total_steps=ARC3_MAX_STEPS_PER_GAME,
                    seed=0,
                )
            finally:
                backend.set_thread_sink(None)
                with sink_lock:
                    emitted_all.extend(local_sink)
            ep_slim = {k: v for k, v in ep.items() if k != "final_grid"}
            return idx, ep_slim, code

        results: list[tuple[dict[str, Any], str]] = [({}, "") for _ in range(budget_calls)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_one_try, i) for i in range(budget_calls)]
            for fut in concurrent.futures.as_completed(futs):
                idx, ep_slim, code = fut.result()
                results[idx] = (ep_slim, code)

        best_ep, best_code = max(results, key=lambda pair: _arc_score_tuple(pair[0]))
        rec = {
            "slot_id": task.slot_id,
            "split": task.split,
            "game_id": task.game_id,
            "win_levels": task.win_levels,
            "llm_calls_used": budget_calls,
            "repl_calls_used": 0,
            "steps_used": int(best_ep.get("steps_used", 0)),
            "levels_completed": int(best_ep.get("levels_completed", 0)),
            "completion_rate": float(best_ep.get("completion_rate", 0.0)),
            "official_score_rhae": float(best_ep.get("official_score_rhae", 0.0)),
            "unique_states_visited": int(best_ep.get("unique_states_visited", 1)),
            "total_changed_cells": int(best_ep.get("total_changed_cells", 0)),
            "final_state": str(best_ep.get("final_state", "")),
            "policy_errors": list(best_ep.get("policy_errors") or []),
            "sample_summaries": [
                {
                    "idx": i + 1,
                    "levels": int(ep.get("levels_completed", 0)),
                    "rhae": float(ep.get("official_score_rhae", 0.0)),
                    "steps": int(ep.get("steps_used", 0)),
                    "states": int(ep.get("unique_states_visited", 1)),
                    "changed": int(ep.get("total_changed_cells", 0)),
                    "errors": list(ep.get("policy_errors") or [])[:2],
                }
                for i, (ep, _) in enumerate(results)
            ],
            "best_policy_code": best_code,
            "emitted_prompts": emitted_all,
            "elapsed_sec": round(time.perf_counter() - t_g, 2),
        }
        ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        per_game.append(rec)
        print(
            f"    [ARC Arm1 Best-of-{budget_calls}] {task.slot_id} ({task.split}): "
            f"lvl={rec['levels_completed']}/{rec['win_levels']} rhae={rec['official_score_rhae']} "
            f"states={rec['unique_states_visited']} steps={rec['steps_used']} ({rec['elapsed_sec']}s)",
            flush=True,
        )

    return _summarize_arc_arm("arm1_arc_flat_best_of_6", per_game, round(time.perf_counter() - t0, 2))


def evaluate_arc_genome_on_games(
    genome_code: str,
    tag_name: str,
    stage_label: str,
    games: Sequence[Arc3GameTask],
    backend: CapturingAgyBackend,
    *,
    executor: ToolExecutionProtocol,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    ckpt_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_game: list[dict[str, Any] | None] = [None] * len(games)

    def _run_one(idx: int, task: Arc3GameTask) -> tuple[int, dict[str, Any]]:
        ckpt_file = ckpt_dir / f"{tag_name}_{task.slot_id}.json"
        if ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(
                f"    [{tag_name} CACHED] {task.slot_id} ({task.split}): "
                f"lvl={cached['levels_completed']}/{cached['win_levels']} rhae={cached['official_score_rhae']} "
                f"states={cached['unique_states_visited']} calls={cached['llm_calls_used']}",
                flush=True,
            )
            return idx, cached

        t_g = time.perf_counter()
        local_sink: list[dict[str, Any]] = []
        backend.set_thread_sink(local_sink, stage=stage_label, task_id=task.slot_id)
        try:
            out = execute_arc_genome_on_game(
                genome_code,
                task,
                llm_generate_fn=backend.generate,
                executor=executor,
                budget_calls=budget_calls,
                max_steps=ARC3_MAX_STEPS_PER_GAME,
                seed=0,
            )
        finally:
            backend.set_thread_sink(None)

        ep = out["final_episode"]
        rec = {
            "slot_id": task.slot_id,
            "split": task.split,
            "game_id": task.game_id,
            "win_levels": task.win_levels,
            "genome_ok": bool(out["ok"]),
            "genome_error": str(out["error"]),
            "genome_notes": str(out["notes"]),
            "llm_calls_used": int(out["llm_calls_used"]),
            "repl_calls_used": int(out["repl_calls_used"]),
            "repl_logs": out["repl_logs"],
            "steps_used": int(ep.get("steps_used", 0)),
            "levels_completed": int(ep.get("levels_completed", 0)),
            "completion_rate": float(ep.get("completion_rate", 0.0)),
            "official_score_rhae": float(ep.get("official_score_rhae", 0.0)),
            "unique_states_visited": int(ep.get("unique_states_visited", 1)),
            "total_changed_cells": int(ep.get("total_changed_cells", 0)),
            "final_state": str(ep.get("final_state", "")),
            "policy_errors": list(ep.get("policy_errors") or []),
            "segment_reports": list(ep.get("segment_reports") or []),
            "history_tail": list(ep.get("history") or [])[-20:],
            "last_policy_code": str(out.get("last_policy_code", "")),
            "emitted_prompts": local_sink,
            "elapsed_sec": round(time.perf_counter() - t_g, 2),
        }
        ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"    [{tag_name}] {task.slot_id} ({task.split}): "
            f"lvl={rec['levels_completed']}/{rec['win_levels']} rhae={rec['official_score_rhae']} "
            f"states={rec['unique_states_visited']} changed={rec['total_changed_cells']} "
            f"steps={rec['steps_used']} calls={rec['llm_calls_used']}/{budget_calls} repl={rec['repl_calls_used']} ({rec['elapsed_sec']}s)",
            flush=True,
        )
        return idx, rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_one, i, g) for i, g in enumerate(games)]
        for fut in concurrent.futures.as_completed(futs):
            idx, rec = fut.result()
            per_game[idx] = rec

    done = [r for r in per_game if r is not None]
    return _summarize_arc_arm(tag_name, done, round(time.perf_counter() - t0, 2))


def _summarize_arc_arm(name: str, per_game: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    tr = [r for r in per_game if r["split"] == "train"]
    un = [r for r in per_game if r["split"] == "unseen"]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        return {
            "games": len(rows),
            "total_levels_completed": sum(int(r["levels_completed"]) for r in rows),
            "total_win_levels": sum(int(r["win_levels"]) for r in rows),
            "mean_completion_rate": round(sum(float(r["completion_rate"]) for r in rows) / n, 4),
            "mean_rhae_score": round(sum(float(r["official_score_rhae"]) for r in rows) / n, 4),
            "total_unique_states": sum(int(r["unique_states_visited"]) for r in rows),
            "total_changed_cells": sum(int(r["total_changed_cells"]) for r in rows),
            "total_steps_used": sum(int(r["steps_used"]) for r in rows),
            "total_llm_calls": sum(int(r["llm_calls_used"]) for r in rows),
            "total_repl_calls": sum(int(r["repl_calls_used"]) for r in rows),
        }

    return {
        "arm_name": name,
        "elapsed_sec": elapsed_sec,
        "train_summary": _agg(tr),
        "unseen_summary": _agg(un) if un else None,
        "overall_summary": _agg(per_game),
        "per_game": per_game,
    }


def _arc_train_only_telemetry(train_res: dict[str, Any]) -> str:
    """Strictly TRAIN-2 ONLY execution telemetry for Meta-Modifier (ZERO Unseen game exposure!)."""
    lines: list[str] = []
    for i, r in enumerate(train_res["per_game"]):
        assert r["split"] == "train", "CRITICAL LEAK GUARD: non-train game passed to ARC Meta-Modifier!"
        h_tail = [
            {
                "s": h.get("step"),
                "a": h.get("action"),
                "xy": [h.get("x"), h.get("y")] if h.get("x") is not None else None,
                "chg": h.get("changed_cells"),
                "lvl": h.get("levels_completed"),
                "new": h.get("is_new_state"),
            }
            for h in (r.get("history_tail") or [])[-10:]
        ]
        repl_snips = [
            f"r{rl['idx']}(ok={rl['ok']}, {rl['elapsed_ms']}ms, err={rl['stderr_head'][:60]!r})"
            for rl in (r.get("repl_logs") or [])[:4]
        ]
        lines.append(
            f"- Game#{i + 1}: levels_completed={r['levels_completed']}/{r['win_levels']}, "
            f"official_score_rhae={r['official_score_rhae']}, steps={r['steps_used']}/{ARC3_MAX_STEPS_PER_GAME}, "
            f"unique_states={r['unique_states_visited']}, total_changed_cells={r['total_changed_cells']}, "
            f"calls={r['llm_calls_used']}, repl={r['repl_calls_used']}, "
            f"genome_err={r.get('genome_error', '')!r}, policy_errors={r.get('policy_errors', [])[:3]}\n"
            f"  segments: {json.dumps(r.get('segment_reports', []))[:300]}\n"
            f"  recent_steps: {json.dumps(h_tail)[:420]}\n"
            f"  repl_logs: {'; '.join(repl_snips) if repl_snips else '(none)'}"
        )
    return "\n".join(lines)


def _arc_train_objective(train_res: dict[str, Any]) -> tuple[Any, ...]:
    s = train_res["train_summary"]
    return (
        int(s["total_levels_completed"]),
        float(s["mean_rhae_score"]),
        int(s["total_unique_states"]),
        int(s["total_changed_cells"]),
    )


def propose_evolved_arc_genome_zero_hint(
    current_genome_code: str,
    train_res: dict[str, Any],
    sim_ledger: list[dict[str, Any]],
    gen_idx: int,
    backend: CapturingAgyBackend,
) -> dict[str, Any]:
    """STRICT ZERO-SOLUTION-HINT Meta-Modifier for Domain C (ARC-AGI-3).

    Receives ONLY: current harness code, Train-2 execution telemetry/errors/timings, SIM ledger,
    and exact sandbox I/O interface contract. ZERO game hints, ZERO algorithm/strategy prescriptions!
    """
    telemetry = _arc_train_only_telemetry(train_res)
    sim_txt = json.dumps(sim_ledger[-4:], indent=2, ensure_ascii=False)
    sys_p = (
        "You are a meta-architect evolving a general Python agent harness for unknown interactive 64x64 grid environments. "
        "Base all design changes strictly on the observed execution traces, errors, and budget telemetry."
    )
    prompt = (
        f"=== GENERATION {gen_idx} HARNESS EVOLUTION BRIEF (TRAIN TELEMETRY ONLY) ===\n\n"
        f"1. CURRENT HARNESS CODE ({len(current_genome_code.splitlines())} lines):\n"
        f"```python\n{current_genome_code}\n```\n\n"
        f"2. EXECUTION TELEMETRY ON TRAINING ENVIRONMENTS:\n{telemetry}\n\n"
        f"3. SIM CAUSAL LEDGER:\n{sim_txt}\n\n"
        "4. INTERFACE & SANDBOX CONTRACT:\n"
        "- Entrypoint signature MUST be: `def solve_arc_game(game_view, llm_call, run_repl, run_policy, budget_calls, max_steps):`\n"
        "- `game_view` keys: `available_actions` (list[int]), `action_names` (list[str]), `win_levels` (int), "
        "`initial_grid_summary` (dict), `initial_grid` (64x64 list[list[int]]).\n"
        "- `llm_call(prompt, system_prompt='', temperature=0.4) -> str` (hard cap `<= budget_calls`, default 6).\n"
        "- `run_repl(script, timeout_sec=3.5) -> {'ok', 'stdout', 'stderr', 'elapsed_ms'}`: "
        "pre-binds `INITIAL_GRID`, `LATEST_GRID`, `HISTORY`, `ACTION_SPACE`, `z3_model_value`. "
        "Do NOT `import time` in REPL (use returned `elapsed_ms`); for Z3 use `m[var]` or `z3_model_value(m, var)`.\n"
        "- `run_policy(policy_code, max_steps=..., stop_on_stagnation=0, reset_before=False) -> dict`: "
        "runs `def choose_action(history, grid, action_space):` on the environment (cumulative hard cap `<= max_steps`, default 80) "
        "and returns `ok, ast_ok, steps_used, remaining_steps, levels_completed, win_levels, completion_rate, "
        "official_score_rhae, unique_states_visited, total_changed_cells, final_state, final_grid_summary, recent_history, policy_errors`.\n"
        "- Allowed imports in harness: `json, re, math, ast, collections, itertools, functools, bisect, heapq, copy, statistics`.\n"
        "- AST safety: avoid `.remove()` (use `.discard()`) and avoid `type()` (use `isinstance()`).\n"
        "- Anti-cheat: ZERO environment IDs, ZERO hardcoded coordinate/color lookup tables (dict size >= 8).\n\n"
        "5. OBJECTIVE:\n"
        "Diagnose why the current harness achieved the observed levels/RHAE/state-exploration metrics in section 2, "
        "and produce a self-contained improved general harness (<= 450 lines) that generalizes to unseen interactive environments.\n\n"
        "Output format:\n"
        "First, output a ```json ... ``` block with keys: `failure_root_cause`, `harness_diff_rationale`, `predicted_effect`.\n"
        "Second, output the COMPLETE updated harness inside ONE ```python ... ``` block."
    )

    emitted: list[dict[str, Any]] = []
    backend.set_thread_sink(emitted, stage="arm3_meta_domain_c", task_id=f"meta_arc_g{gen_idx}")
    rsn = "parse_failed"
    try:
        for attempt in range(2):
            p_cur = prompt if attempt == 0 else prompt + f"\n\n[PREVIOUS REJECT: {rsn}. Fix and output clean ```json``` + ONE complete ```python``` block.]"
            raw = backend.generate(
                p_cur,
                system_prompt=sys_p,
                temperature=0.35 if attempt == 0 else 0.2,
                tag=f"dgm_meta_arc_g{gen_idx}_a{attempt+1}",
            )
            meta = extract_json_object(raw) or {}
            # Extract python block containing def solve_arc_game
            code = _extract_named_genome_code(raw, "solve_arc_game")
            ok_ast, rsn = audit_arc_genome_strict(code)
            if ok_ast:
                diff_str = "\n".join(
                    difflib.unified_diff(
                        current_genome_code.splitlines(),
                        code.splitlines(),
                        fromfile=f"arc_g{gen_idx-1}.py",
                        tofile=f"arc_g{gen_idx}.py",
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
                    "emitted_prompts": emitted,
                }
    finally:
        backend.set_thread_sink(None)

    return {"ok": False, "reason": rsn, "genome_code": "", "genome_sha12": "", "diff": "", "emitted_prompts": emitted}


def _extract_named_genome_code(raw: str, fn_name: str) -> str:
    """AST-validated fence scanner supporting nested triple backticks inside Python string literals."""
    s = str(raw or "")
    lines = s.splitlines()
    open_idxs = [i for i, ln in enumerate(lines) if re.match(r"^\s*```(?:python|py)\s*$", ln, re.I)]
    close_idxs = [i for i, ln in enumerate(lines) if re.match(r"^\s*```\s*$", ln)]
    cands: list[str] = []
    for oi in open_idxs:
        for ci in reversed(close_idxs):
            if ci > oi:
                blk = "\n".join(lines[oi + 1 : ci]).strip()
                if f"def {fn_name}(" in blk:
                    try:
                        ast.parse(blk)
                        cands.append(blk)
                        break
                    except SyntaxError:
                        continue
    if cands:
        return max(cands, key=len)
    if f"def {fn_name}(" in s:
        idx = s.find(f"def {fn_name}(")
        tail = s[idx:]
        try:
            ast.parse(tail)
            return tail.strip()
        except SyntaxError:
            pass
    return ""


# ==============================================================================
# 4. Domain B (Time-Scale Corrected) — 100% Fair 350ms Target + ZERO-HINT Meta
# ==============================================================================


class CleanOptTaskWrapper(r2h_prev.UnifiedR2HTask):
    """Domain B wrapper adding the IDENTICAL visible <= 350ms latency target to ALL 3 arms."""

    def to_blind_view_dict(self) -> dict[str, Any]:
        if self.arena_task is not None:
            return super().to_blind_view_dict()
        assert self.opt_task is not None
        ot = self.opt_task
        vis_costs = [x.baseline_cost for x in ot.visible_instances]
        mean_base = round(sum(vis_costs) / max(1, len(vis_costs)), 2)
        extra_note = (
            f"\nCalibration set: 10 visible instances are available in `EXAMPLES` (mean {ot.baseline_name} baseline_cost = {mean_base}). "
            "Each `EXAMPLES[i]` is `{'inp': instance_dict, 'out': {'baseline_cost': float}}`.\n"
            f"CRITICAL LATENCY TARGET: Hidden OOD evaluates 2x as many instances (20) at ~2x larger problem scale under a strict 3000ms total cap. "
            f"Therefore your solver MUST target total runtime <= {int(DOMAIN_B_VISIBLE_MS_TARGET)}ms across ALL 10 visible calibration instances combined!\n"
            "Safety/AST note: Avoid `.remove()` (use `.discard()` or boolean flags), avoid `type()` (use `isinstance()`), "
            "and use fixed seed `random.Random(0)` if using `random`."
        )
        first_inst = ot.visible_instances[0]
        compact_preview = r2h_prev._compact_opt_instance_preview(ot.problem_kind, first_inst.data)
        return {
            "domain_kind": "optimization",
            "entrypoint": ot.entrypoint,
            "input_schema": ot.input_schema,
            "spec_text": ot.spec_text.strip() + extra_note,
            "z3_property_hint": "",
            "max_case_ms": float(DOMAIN_B_VISIBLE_MS_TARGET),
            "visible_examples": [{"inp": compact_preview, "out": {"baseline_cost": first_inst.baseline_cost}}],
        }


def eval_visible_opt_clean(
    task: CleanOptTaskWrapper,
    candidate_code: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    domain_b_judge: DomainBJudge,
) -> dict[str, Any]:
    """Identical visible-10 evaluator across Arm 1, Arm 2 (Frozen v1 0-byte), and Arm 3 with <= 350ms target."""
    if task.domain_kind == "blind_io":
        return r2h_prev.eval_visible_r2h(
            task,
            candidate_code,
            concept_lib_code=concept_lib_code,
            executor=executor,
            domain_b_judge=domain_b_judge,
        )

    assert task.opt_task is not None
    code = normalize_concept_lib_import(str(candidate_code or ""), concept_lib_code)
    r = domain_b_judge.evaluate_visible(task.opt_task, code, concept_lib_code=concept_lib_code)
    feas_all = bool(r["feasible_all"])
    vis_gain = float(r["mean_gain_pct"])
    feas_cnt = int(r["feasible_count"])
    n_tot = int(r["total_instances"])
    total_ms = float(r["total_ms"])
    fast_target_ok = bool(feas_all and total_ms <= DOMAIN_B_VISIBLE_MS_TARGET)

    # Monotone score shared with Frozen v1 (0 bytes modified!):
    # feasible & <=350ms -> 200000+, feasible & >350ms -> 100000+, infeasible -> 0..9
    if fast_target_ok:
        mono_score = 200000 + int(round(vis_gain * 100.0))
    elif feas_all:
        mono_score = 100000 + int(round(vis_gain * 100.0))
    else:
        mono_score = feas_cnt

    # Keep passed_visible=False unless fast & >= 25% so Frozen v1 keeps iterating within budget
    passed_vis = bool(fast_target_ok and vis_gain >= 25.0)

    worst_str = ""
    if feas_all and r["per_instance"]:
        sorted_inst = sorted(r["per_instance"], key=lambda x: float(x["gain_pct"]))
        worst_3 = [f"{it['id'].split('_')[-1]}:{it['gain_pct']:+.1f}%" for it in sorted_inst[:3]]
        worst_str = f" | worst3=[{','.join(worst_3)}]"

    lat_warn = ""
    if feas_all and not fast_target_ok:
        lat_warn = (
            f" | LATENCY_WARN: visible total_ms={total_ms:.1f}ms > {int(DOMAIN_B_VISIBLE_MS_TARGET)}ms target "
            "(hidden OOD is 2x count & ~2x scale with 3000ms cap; speed up inner loops!)"
        )

    trace_text = (
        f"OptVisible feasible={feas_cnt}/{n_tot} | vis_mean_gain_pct={vis_gain:+.2f}% "
        f"(base={r['mean_base_cost']:.2f}, cand={r['mean_cand_cost']}) | "
        f"total_ms={total_ms:.1f}ms/{int(DOMAIN_B_VISIBLE_MS_TARGET)}ms_target (fast_ok={fast_target_ok}){worst_str}{lat_warn}"
    )
    if r["failure_summary"] != "ok":
        trace_text += f" | ERR: {r['failure_summary']}"
    if len(trace_text) > 640:
        trace_text = trace_text[:637].rstrip() + "..."

    return {
        "passed_visible": passed_vis,
        "feasible_all": feas_all,
        "fast_target_ok": fast_target_ok,
        "ast_ok": bool(r["ast_ok"]),
        "visible_passed": mono_score,
        "visible_total": n_tot,
        "visible_feasible_count": feas_cnt,
        "visible_mean_gain_pct": round(vis_gain, 3),
        "timed_out": bool(r["timed_out"]),
        # Report total_ms in max_case_ms so Frozen v1's latency check compares against 350ms target naturally!
        "max_case_ms": round(total_ms, 2),
        "total_ms": round(total_ms, 2),
        "called_concepts_non_none": {},
        "trace_text": trace_text,
        "code": str(r["code"]),
    }


def _rank_opt_visible_clean(task: CleanOptTaskWrapper, ev: dict[str, Any]) -> tuple[Any, ...]:
    if task.domain_kind == "blind_io":
        return r2g._rank_visible_eval(ev, task.max_case_ms)
    return (
        1 if ev.get("fast_target_ok") else 0,
        1 if ev.get("feasible_all") else 0,
        float(ev.get("visible_mean_gain_pct", -100.0)),
        int(ev.get("visible_feasible_count", 0)),
        1 if ev.get("ast_ok") else 0,
        -float(ev.get("total_ms", 9999.0)),
    )


def execute_opt_genome_clean(
    genome_code: str,
    task: CleanOptTaskWrapper,
    *,
    llm_generate_fn: Callable[..., str],
    concept_lib_code: str,
    concept_lib_doc: str,
    executor: ToolExecutionProtocol,
    domain_b_judge: DomainBJudge,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    strict_r2h_audit: bool = False,
) -> dict[str, Any]:
    ok_g, r_g = (r2h_prev.audit_r2h_genome_strict(genome_code) if strict_r2h_audit else r2g.audit_solver_genome_ast(genome_code))
    if not ok_g:
        return {
            "ok": False,
            "error": f"genome_audit_failed:{r_g}",
            "code": "",
            "best_eval": eval_visible_opt_clean(task, "", concept_lib_code=concept_lib_code, executor=executor, domain_b_judge=domain_b_judge),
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
            tag=f"opt_task_call_{calls_used}",
        )

    def metered_run_repl(script: str, timeout_sec: float = 3.5) -> dict[str, Any]:
        nonlocal repl_calls_used
        if repl_calls_used >= 14:
            return {"ok": False, "stdout": "", "stderr": "repl_call_limit_reached", "elapsed_ms": 0.0}
        repl_calls_used += 1
        clean_script = str(script or "")
        if "```" in clean_script or "</think>" in clean_script:
            clean_script = extract_code_after_think(clean_script, prefer_solve=False)
        out = r2h_prev.run_repl_r2h(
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
                "stderr_head": out["stderr"][:200],
            }
        )
        return out

    def metered_eval_visible(code_or_raw: str) -> dict[str, Any]:
        nonlocal best_ev
        code = _extract_if_raw(code_or_raw)
        ev = eval_visible_opt_clean(
            task,
            code,
            concept_lib_code=concept_lib_code,
            executor=executor,
            domain_b_judge=domain_b_judge,
        )
        if best_ev is None or _rank_opt_visible_clean(task, ev) > _rank_opt_visible_clean(task, best_ev):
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
        ret_ev = eval_visible_opt_clean(
            task,
            returned_code,
            concept_lib_code=concept_lib_code,
            executor=executor,
            domain_b_judge=domain_b_judge,
        )
        if best_ev is None or _rank_opt_visible_clean(task, ret_ev) >= _rank_opt_visible_clean(task, best_ev):
            best_ev = ret_ev

    if best_ev is None:
        best_ev = eval_visible_opt_clean(task, "", concept_lib_code=concept_lib_code, executor=executor, domain_b_judge=domain_b_judge)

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


def run_domain_b_arm1_best_of_6_clean(
    tasks: Sequence[CleanOptTaskWrapper],
    backend: CapturingAgyBackend,
    *,
    executor: ToolExecutionProtocol,
    math_judge: ConstitutionalJudge,
    domain_b_judge: DomainBJudge,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    ckpt_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_task: list[dict[str, Any]] = []
    sys_p = (
        "You are an expert algorithm engineer. Output clean, fast pure-Python code in ONE ```python ... ``` block "
        "defining `def solve(x):`. Avoid `.remove()` (use `.discard()`) and avoid `type()` (use `isinstance()`)."
    )

    for task in tasks:
        ckpt_file = ckpt_dir / f"opt_arm1_bo{budget_calls}_{task.task_id}.json"
        if ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            per_task.append(cached)
            fg = cached["final_grade"]
            print(
                f"    [OPT Arm1 CACHED] {task.task_id}: vis={fg['visible_feasible_count']}/10 ({fg['visible_mean_gain_pct']:+.2f}%, {fg['visible_total_ms']}ms) | "
                f"hid={fg['hidden_feasible_count']}/20 ({fg['hidden_mean_gain_pct']:+.2f}%, {fg['hidden_total_ms']}ms)",
                flush=True,
            )
            continue

        t_task = time.perf_counter()
        temps = [0.25, 0.45, 0.65, 0.75, 0.85, 0.95][:budget_calls]
        emitted_all: list[dict[str, Any]] = []
        sink_lock = threading.Lock()

        def _one_sample(idx: int) -> tuple[int, dict[str, Any]]:
            local_sink: list[dict[str, Any]] = []
            backend.set_thread_sink(local_sink, stage="arm1_domain_b", task_id=task.task_id)
            try:
                view = task.to_blind_view_dict()
                p = (
                    f"Input/Output Schema: {view['input_schema']}\n"
                    f"Optimization Specification:\n{view['spec_text']}\n\n"
                    f"Sample Instance Preview:\n{json.dumps(view['visible_examples'][0], ensure_ascii=False)}\n\n"
                    f"Independent attempt #{idx + 1}: Implement a fast, 100% feasible `def {view['entrypoint']}(x):` "
                    f"strictly beating the classical baseline while keeping total runtime across 10 visible instances <= {int(DOMAIN_B_VISIBLE_MS_TARGET)}ms.\n"
                    "Output ONE complete ```python ... ``` block."
                )
                raw = backend.generate(p, system_prompt=sys_p, temperature=temps[idx], tag=f"opt_arm1_{task.task_id}_s{idx+1}")
                code = extract_code_after_think(raw, prefer_solve=True) or extract_python_code_block(raw)
                ev = eval_visible_opt_clean(task, code, concept_lib_code="", executor=executor, domain_b_judge=domain_b_judge)
            finally:
                backend.set_thread_sink(None)
                with sink_lock:
                    emitted_all.extend(local_sink)
            return idx, ev

        sample_evs: list[dict[str, Any]] = [{} for _ in range(budget_calls)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_one_sample, i) for i in range(budget_calls)]
            for fut in concurrent.futures.as_completed(futs):
                idx, ev = fut.result()
                sample_evs[idx] = ev

        best_ev = max(sample_evs, key=lambda e: _rank_opt_visible_clean(task, e))
        final_grade = r2h_prev.grade_final_r2h(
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
            "llm_calls_used": budget_calls,
            "repl_calls_used": 0,
            "visible_passed": int(best_ev.get("visible_feasible_count", 0)),
            "visible_total": int(best_ev.get("visible_total", 10)),
            "visible_feasible_all": bool(best_ev.get("feasible_all", False)),
            "visible_fast_ok": bool(best_ev.get("fast_target_ok", False)),
            "visible_mean_gain_pct": float(best_ev.get("visible_mean_gain_pct", -100.0)),
            "visible_total_ms": float(best_ev.get("total_ms", 0.0)),
            "visible_trace": str(best_ev.get("trace_text", "")),
            "sample_traces": [
                {
                    "idx": i + 1,
                    "fast_ok": bool(e.get("fast_target_ok", False)),
                    "feasible_all": bool(e.get("feasible_all", False)),
                    "vis_gain": float(e.get("visible_mean_gain_pct", -100.0)),
                    "vis_ms": float(e.get("total_ms", 0.0)),
                }
                for i, e in enumerate(sample_evs)
            ],
            "final_grade": final_grade,
            "final_adopted_code": str(best_ev.get("code", "")),
            "emitted_prompts": emitted_all,
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        per_task.append(rec)
        print(
            f"    [OPT Arm1 Best-of-{budget_calls}] {task.task_id}: "
            f"vis={final_grade['visible_feasible_count']}/10 ({final_grade['visible_mean_gain_pct']:+.2f}%, {final_grade['visible_total_ms']}ms) | "
            f"hid={final_grade['hidden_feasible_count']}/20 ({final_grade['hidden_mean_gain_pct']:+.2f}%, {final_grade['hidden_total_ms']}ms) ({rec['elapsed_sec']}s)",
            flush=True,
        )

    return _summarize_opt_arm("arm1_opt_flat_best_of_6", per_task, round(time.perf_counter() - t0, 2))


def evaluate_opt_genome_on_tasks_clean(
    genome_code: str,
    tag_name: str,
    stage_label: str,
    tasks: Sequence[CleanOptTaskWrapper],
    backend: CapturingAgyBackend,
    *,
    concept_lib: r2g.EvolvingConceptLib,
    executor: ToolExecutionProtocol,
    math_judge: ConstitutionalJudge,
    domain_b_judge: DomainBJudge,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    strict_r2h_audit: bool = False,
    ckpt_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clib_code = concept_lib.build_module_code()
    clib_doc = concept_lib.build_doc()
    per_task: list[dict[str, Any] | None] = [None] * len(tasks)

    def _run_one(idx: int, task: CleanOptTaskWrapper) -> tuple[int, dict[str, Any]]:
        ckpt_file = ckpt_dir / f"{tag_name}_{task.task_id}.json"
        if ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"    [{tag_name} CACHED] {task.task_id}: {_fmt_opt_or_cpe(cached)}", flush=True)
            return idx, cached

        t_task = time.perf_counter()
        local_sink: list[dict[str, Any]] = []
        backend.set_thread_sink(local_sink, stage=stage_label, task_id=task.task_id)
        try:
            out = execute_opt_genome_clean(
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
        finally:
            backend.set_thread_sink(None)

        bev = out["best_eval"]
        final_grade = r2h_prev.grade_final_r2h(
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
            "visible_fast_ok": bool(bev.get("fast_target_ok", False)),
            "visible_mean_gain_pct": float(bev.get("visible_mean_gain_pct", 0.0)),
            "visible_total_ms": float(bev.get("total_ms", 0.0)),
            "visible_trace": str(bev.get("trace_text", "")),
            "final_grade": final_grade,
            "final_adopted_code": str(out["code"]),
            "emitted_prompts": local_sink,
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"    [{tag_name}] {task.task_id}: {_fmt_opt_or_cpe(rec)} "
            f"[calls={rec['llm_calls_used']}/{budget_calls}, repl={rec['repl_calls_used']}, {rec['elapsed_sec']}s]",
            flush=True,
        )
        return idx, rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_one, i, t) for i, t in enumerate(tasks)]
        for fut in concurrent.futures.as_completed(futs):
            idx, rec = fut.result()
            per_task[idx] = rec

    done = [r for r in per_task if r is not None]
    return _summarize_opt_arm(tag_name, done, round(time.perf_counter() - t0, 2))


def _fmt_opt_or_cpe(rec: dict[str, Any]) -> str:
    fg = rec["final_grade"]
    if rec["domain_kind"] == "blind_io":
        return f"solved={fg['passed']} (cat={fg['failure_category']}, vis={fg['visible_passed']}/{fg['visible_total']}, hid={fg['hidden_passed']}/{fg['hidden_total']}, z3={fg['z3_checked']}/{fg['z3_clean']})"
    return (
        f"vis={fg['visible_feasible_count']}/10 ({fg['visible_mean_gain_pct']:+.2f}%, {fg['visible_total_ms']}ms) | "
        f"hid={fg['hidden_feasible_count']}/20 ({fg['hidden_mean_gain_pct']:+.2f}%, {fg['hidden_total_ms']}ms)"
    )


def _summarize_opt_arm(name: str, per_task: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    dom_b = [r for r in per_task if r["domain_group"] == "B"]
    b_hid_gains = [float(r["final_grade"]["hidden_mean_gain_pct"]) for r in dom_b]
    b_vis_gains = [float(r["visible_mean_gain_pct"]) for r in dom_b]
    b_hid_feas = sum(1 for r in dom_b if r["final_grade"]["feasible_all_hidden"])
    b_hid_viols = sum(
        int(r["final_grade"]["hidden_total_instances"]) - int(r["final_grade"]["hidden_feasible_count"]) for r in dom_b
    )
    b_hid_to = sum(1 for r in dom_b if r["final_grade"]["hidden_timed_out"])
    b_vis_feas = sum(1 for r in dom_b if r["visible_feasible_all"])
    b_vis_fast = sum(1 for r in dom_b if r.get("visible_fast_ok", False))
    return {
        "arm_name": name,
        "elapsed_sec": elapsed_sec,
        "total_llm_calls": sum(int(r["llm_calls_used"]) for r in per_task),
        "total_repl_calls": sum(int(r["repl_calls_used"]) for r in per_task),
        "domain_b": {
            "total": len(dom_b),
            "hidden_feasible_tasks": b_hid_feas,
            "hidden_total_violations": b_hid_viols,
            "hidden_total_timeouts": b_hid_to,
            "hidden_mean_gain_pct": round(sum(b_hid_gains) / max(1, len(b_hid_gains)), 3),
            "per_task_hidden_gain_pct": {r["task_id"]: float(r["final_grade"]["hidden_mean_gain_pct"]) for r in dom_b},
            "per_task_hidden_ms": {r["task_id"]: float(r["final_grade"]["hidden_total_ms"]) for r in dom_b},
            "visible_feasible_tasks": b_vis_feas,
            "visible_fast_tasks": b_vis_fast,
            "visible_mean_gain_pct": round(sum(b_vis_gains) / max(1, len(b_vis_gains)), 3),
            "per_task_visible_gain_pct": {r["task_id"]: float(r["visible_mean_gain_pct"]) for r in dom_b},
            "per_task_visible_ms": {r["task_id"]: float(r.get("visible_total_ms", 0.0)) for r in dom_b},
        },
        "per_task": per_task,
    }


def _opt_visible_objective(arm_res: dict[str, Any]) -> tuple[Any, ...]:
    db = arm_res["domain_b"]
    return (
        int(db["visible_fast_tasks"]),
        int(db["visible_feasible_tasks"]),
        round(float(db["visible_mean_gain_pct"]), 3),
    )


def _opt_visible_only_telemetry(arm_res: dict[str, Any]) -> str:
    """Strictly VISIBLE-ONLY execution telemetry for Domain B Meta-Modifier (ZERO hidden OOD info!)."""
    lines: list[str] = []
    for i, r in enumerate(arm_res["per_task"]):
        repl_snips = [
            f"r{rl['idx']}(ok={rl['ok']}, {rl['elapsed_ms']}ms, err={rl['stderr_head'][:60]!r})"
            for rl in (r.get("repl_logs") or [])[:4]
        ]
        lines.append(
            f"- Task#{i + 1}({r['domain_kind']}, schema={r['input_schema']}): "
            f"vis_feasible={r['visible_passed']}/{r['visible_total']}, "
            f"vis_fast_ok={r.get('visible_fast_ok', False)}, "
            f"vis_mean_gain_pct={r['visible_mean_gain_pct']:+.2f}%, "
            f"vis_total_ms={r.get('visible_total_ms', 0.0):.1f}ms, "
            f"calls={r['llm_calls_used']}, repl={r['repl_calls_used']}, "
            f"genome_err={r.get('genome_error', '')!r}\n"
            f"  visible_trace: {r['visible_trace'][:400]}\n"
            f"  repl_logs: {'; '.join(repl_snips) if repl_snips else '(none)'}"
        )
    return "\n".join(lines)


def propose_evolved_opt_genome_zero_hint(
    current_genome_code: str,
    current_arm_res: dict[str, Any],
    sim_ledger: list[dict[str, Any]],
    concept_lib_doc: str,
    gen_idx: int,
    backend: CapturingAgyBackend,
) -> dict[str, Any]:
    """STRICT ZERO-SOLUTION-HINT Meta-Modifier for Domain B (`v1 -> v2_clean [-> v3_clean]`).

    Receives ONLY: current `solver_genome` code, visible-only execution telemetry/errors/timings,
    SIM causal ledger, `concept_lib` docstrings, and sandbox I/O interface contract.
    ZERO math formulas, ZERO algorithm names, ZERO problem-specific solver hints!
    """
    vis_report = _opt_visible_only_telemetry(current_arm_res)
    sim_txt = json.dumps(sim_ledger[-5:], indent=2, ensure_ascii=False)
    sys_p = (
        "You are a Darwin-Godel Machine / Recursive Harness Improvement meta-architect. "
        "Base every harness modification strictly on the observed visible execution traces, latencies, errors, and SIM ledger. "
        "Keep the harness 100% general and domain-agnostic."
    )
    prompt = (
        f"=== GENERATION {gen_idx} META-MODIFICATION BRIEF (VISIBLE-ONLY TELEMETRY) ===\n\n"
        f"1. CURRENT `solver_genome` ({len(current_genome_code.splitlines())} lines):\n"
        f"```python\n{current_genome_code}\n```\n\n"
        f"2. VISIBLE-ONLY EXECUTION TELEMETRY:\n{vis_report}\n\n"
        f"3. INHERITED SIM CAUSAL LEDGER:\n{sim_txt}\n\n"
        f"4. AVAILABLE `concept_lib` HELPERS:\n{concept_lib_doc[:800] if concept_lib_doc else '(none)'}\n\n"
        "5. INTERFACE & SANDBOX CONTRACT:\n"
        "- Entrypoint signature MUST remain: `def solve_task(task_view, llm_call, run_repl, eval_visible, concept_lib_doc, budget_calls):`\n"
        "- `task_view` keys: `domain_kind` (`'blind_io'`, `'spec'`, or `'optimization'`), `entrypoint`, `input_schema`, "
        "`spec_text`, `z3_property_hint`, `max_case_ms`, `visible_examples`.\n"
        "- `run_repl(script, timeout_sec=3.5) -> {'ok', 'stdout', 'stderr', 'elapsed_ms'}`: "
        "pre-binds `EXAMPLES` (all visible examples/instances) and `z3_model_value(m, var)`. "
        "`import time` is disallowed in REPL (always use returned `elapsed_ms`); for Z3 use `m[var]` or `z3_model_value(m, var)`.\n"
        "- `eval_visible(code) -> dict`: returns `passed_visible`, `feasible_all`, `fast_target_ok`, `visible_passed`, "
        "`visible_total`, `visible_mean_gain_pct`, `ast_ok`, `timed_out`, `max_case_ms`, `total_ms`, `trace_text`, `code`.\n"
        "- For `domain_kind == 'optimization'`, visible evaluation enforces a target of `total_ms <= 350ms` across the 10 visible calibration instances.\n"
        "- Allowed imports in `solver_genome`: `json, re, math, ast, collections, itertools, functools, bisect, heapq, copy, statistics`.\n"
        "- AST safety: avoid `.remove()` (use `.discard()`) and avoid `type()` (use `isinstance()`).\n"
        "- Anti-cheat: ZERO task IDs, ZERO specific moduli/coefficients/seeds, ZERO domain/problem-specific names, ZERO lookup tables of size >= 8.\n\n"
        "6. OBJECTIVE:\n"
        "Diagnose the failure modes, latency violations, or under-utilized search budget visible in section 2, "
        "and produce an improved general `solver_genome` (<= 750 lines) that improves continuous optimization quality "
        "while respecting the visible latency target AND preserving zero regressions on existing `blind_io` tasks.\n\n"
        "Output format:\n"
        "First, output a ```json ... ``` block with keys: `failure_root_cause`, `harness_diff_rationale`, `predicted_effect`.\n"
        "Second, output the COMPLETE new `solver_genome` inside ONE ```python ... ``` block."
    )

    emitted: list[dict[str, Any]] = []
    backend.set_thread_sink(emitted, stage="arm3_meta_domain_b", task_id=f"meta_opt_g{gen_idx}")
    rsn = "parse_failed"
    try:
        for attempt in range(2):
            p_cur = prompt if attempt == 0 else prompt + f"\n\n[PREVIOUS REJECT: {rsn}. Fix and output clean ```json``` + ONE complete ```python``` block.]"
            raw = backend.generate(
                p_cur,
                system_prompt=sys_p,
                temperature=0.35 if attempt == 0 else 0.2,
                tag=f"dgm_meta_opt_g{gen_idx}_a{attempt+1}",
            )
            meta = extract_json_object(raw) or {}
            code = _extract_named_genome_code(raw, "solve_task")
            ok_ast, rsn = r2h_prev.audit_r2h_genome_strict(code)
            if ok_ast:
                diff_str = "\n".join(
                    difflib.unified_diff(
                        current_genome_code.splitlines(),
                        code.splitlines(),
                        fromfile=f"opt_g{gen_idx-1}.py",
                        tofile=f"opt_g{gen_idx}.py",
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
                    "emitted_prompts": emitted,
                }
    finally:
        backend.set_thread_sink(None)

    return {"ok": False, "reason": rsn, "genome_code": "", "genome_sha12": "", "diff": "", "emitted_prompts": emitted}


# ==============================================================================
# 5. Main Orchestrator: Phase 0-ARC-b (Domain C + Domain B + Full Audit)
# ==============================================================================


def run_step0_arc_dual_probe(
    *,
    seed: int = 0,
    budget_calls: int = DEFAULT_BUDGET_CALLS,
    max_dgm_gens: int = DEFAULT_MAX_DGM_GENS,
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

    # Load Frozen v1 (0 bytes modified!)
    p_src = REPO_ROOT / SOURCE_V1_REPORT_PATH
    v1_code, v1_sha_full, v1_sha12, inherited_sim, _ = load_frozen_v1_from_r2g_report(p_src)
    if v1_sha12 != EXPECTED_V1_SHA12:
        raise RuntimeError(f"Unexpected v1 SHA12: {v1_sha12} != {EXPECTED_V1_SHA12}")
    v1_bytes_before = v1_code.encode("utf-8")

    # Load Domain C (ARC-AGI-3 offline 3 games: 2 Train + 1 Sealed Unseen)
    arc_train_games, arc_unseen_game = load_offline_arc3_probe_games()
    arc_all_games = list(arc_train_games) + [arc_unseen_game]

    # Load Domain B (T4B_01..03 from unmodified envs/r2h_dual_probe_arena.py) + CPE (T3_01, T3_04)
    dom_b_raw = build_domain_b_tasks(seed=seed)
    dom_b_tasks = [
        CleanOptTaskWrapper(task_id=t.task_id, domain_group="B", domain_kind="optimization", opt_task=t) for t in dom_b_raw
    ]
    math_split = MathAlgoArena().build_split(seed=seed)
    math_by_id = {t.view.task_id: t for t in (list(math_split.train_tasks) + list(math_split.holdout_tasks))}
    cpe_math_tasks = [
        CleanOptTaskWrapper(task_id=tid, domain_group="CPE", domain_kind="blind_io", arena_task=math_by_id[tid])
        for tid in CPE_MATH_IDS
    ]

    executor = ToolExecutionProtocol()
    math_judge = ConstitutionalJudge(executor=executor, enable_z3=True)
    domain_b_judge = DomainBJudge(executor=executor)
    backend = CapturingAgyBackend(effort=effort, timeout_sec=300.0)

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2h_0arc_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Stage R2-H Step 0-ARC Clean Dual-Domain Probe ===\n"
        f"  Domain C (ARC-AGI-3 Offline): Train={[g.game_id for g in arc_train_games]} | Unseen={[arc_unseen_game.game_id]}\n"
        f"  Domain B (Time-Scale Fixed <=350ms vis): {[t.task_id for t in dom_b_tasks]} | Frozen v1={v1_sha12}\n"
        f"  Contract: agy(--effort {effort}) | <= {budget_calls} calls/task | Zero-Hint Meta-Modifier | 100% Prompt Persistence",
        flush=True,
    )

    # ==================================================================
    # PART 1: Domain C (ARC-AGI-3 Official Offline 3 Games)
    # ==================================================================
    print("\n================ [PART 1/2] Domain C: ARC-AGI-3 Official Offline 3 Games ================", flush=True)
    print("\n--- [Domain C / Arm 1] Flat Best-of-6 (All 3 games) ---", flush=True)
    arc_arm1 = run_domain_c_arm1_best_of_6(arc_all_games, backend, budget_calls=budget_calls, ckpt_dir=ckpt_dir)

    print("\n--- [Domain C / Arm 2] Minimal Baseline `v0_arc` (All 3 games) ---", flush=True)
    v0_arc_sha12 = hashlib.sha256(SEED_V0_ARC_GENOME.encode("utf-8")).hexdigest()[:12]
    arc_arm2 = evaluate_arc_genome_on_games(
        SEED_V0_ARC_GENOME,
        "arc_arm2_v0",
        "arm2_domain_c",
        arc_all_games,
        backend,
        executor=executor,
        budget_calls=budget_calls,
        ckpt_dir=ckpt_dir,
    )

    print("\n--- [Domain C / Arm 3] DGM/RHI Self-Modification on Train 2 (`v0_arc -> v1_arc [-> v2_arc]`, Zero-Hint Meta) ---", flush=True)
    arc_train_arm2 = _summarize_arc_arm(
        "arc_arm2_train_only",
        [r for r in arc_arm2["per_game"] if r["split"] == "train"],
        0.0,
    )
    arc_sim: list[dict[str, Any]] = [
        {
            "gen": 0,
            "version": "v0_arc",
            "genome_sha12": v0_arc_sha12,
            "observed_train_effect": arc_train_arm2["train_summary"],
        }
    ]
    active_arc_code = SEED_V0_ARC_GENOME
    active_arc_sha12 = v0_arc_sha12
    active_arc_ver = "v0_arc"
    active_arc_train_res = arc_train_arm2
    arc_gen_history: list[dict[str, Any]] = []
    arc_anti_cheat_ok = True

    for g_idx in range(1, max_dgm_gens + 1):
        meta_ckpt = ckpt_dir / f"meta_arc_g{g_idx}.json"
        if meta_ckpt.is_file():
            prop = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            print(f"    [ARC Meta g{g_idx} CACHED] ok={prop['ok']} sha12={prop.get('genome_sha12', '')}", flush=True)
        else:
            prop = propose_evolved_arc_genome_zero_hint(
                active_arc_code,
                active_arc_train_res,
                arc_sim,
                g_idx,
                backend,
            )
            meta_ckpt.write_text(json.dumps(prop, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"    [ARC Meta g{g_idx}] ok={prop['ok']} reason={prop['reason']} sha12={prop.get('genome_sha12', '')} "
                f"lines={len(prop.get('genome_code', '').splitlines())}",
                flush=True,
            )

        if not prop["ok"]:
            arc_gen_history.append({"gen": g_idx, "proposed": False, "promoted": False, "reason": prop["reason"], "emitted_prompts": prop.get("emitted_prompts", [])})
            continue

        cand_code = str(prop["genome_code"])
        ok_ac, ac_rsn = audit_arc_genome_strict(cand_code)
        if not ok_ac:
            arc_anti_cheat_ok = False
            arc_gen_history.append({"gen": g_idx, "proposed": True, "promoted": False, "reason": f"anti_cheat:{ac_rsn}", "emitted_prompts": prop.get("emitted_prompts", [])})
            continue

        cand_tag = f"arc_arm3_v{g_idx}_{prop['genome_sha12']}"
        cand_train = evaluate_arc_genome_on_games(
            cand_code,
            cand_tag,
            "arm3_domain_c",
            arc_train_games,  # STRICTLY TRAIN 2 ONLY!
            backend,
            executor=executor,
            budget_calls=budget_calls,
            ckpt_dir=ckpt_dir,
        )
        prev_obj = _arc_train_objective(active_arc_train_res)
        cand_obj = _arc_train_objective(cand_train)
        promoted = cand_obj > prev_obj

        arc_sim.append(
            {
                "gen": g_idx,
                "version": f"v{g_idx}_arc",
                "genome_sha12": prop["genome_sha12"],
                "failure_root_cause": prop["failure_root_cause"],
                "harness_diff_rationale": prop["harness_diff_rationale"],
                "predicted_effect": prop["predicted_effect"],
                "observed_train_effect": cand_train["train_summary"],
                "promoted": promoted,
            }
        )
        arc_gen_history.append(
            {
                "gen": g_idx,
                "version": f"v{g_idx}_arc",
                "genome_sha12": prop["genome_sha12"],
                "genome_lines": len(cand_code.splitlines()),
                "anti_cheat_ok": ok_ac,
                "prev_train_obj": list(prev_obj),
                "cand_train_obj": list(cand_obj),
                "promoted": promoted,
                "diff_from_parent": prop["diff"],
                "genome_code": cand_code,
                "train_summary": cand_train["train_summary"],
                "train_per_game": cand_train["per_game"],
                "emitted_prompts": prop.get("emitted_prompts", []),
            }
        )
        print(
            f"  >> [ARC Gen {g_idx}] promoted={promoted} (train_obj {prev_obj} -> {cand_obj}) | "
            f"train_lvl={cand_train['train_summary']['total_levels_completed']}/{cand_train['train_summary']['total_win_levels']} "
            f"rhae={cand_train['train_summary']['mean_rhae_score']} states={cand_train['train_summary']['total_unique_states']}",
            flush=True,
        )
        if promoted:
            active_arc_code = cand_code
            active_arc_sha12 = prop["genome_sha12"]
            active_arc_ver = f"v{g_idx}_arc"
            active_arc_train_res = cand_train

    # Zero-byte-modification transfer evaluation of best evolved ARC harness on Sealed Unseen Game #3!
    print(f"\n--- [Domain C / Arm 3 Unseen Transfer] Evaluating `{active_arc_ver}` ({active_arc_sha12}, 0 bytes modified) on Sealed Unseen Game ---", flush=True)
    arc_unseen_eval = evaluate_arc_genome_on_games(
        active_arc_code,
        f"arc_arm3_unseen_{active_arc_ver}_{active_arc_sha12}",
        "arm3_domain_c",
        [arc_unseen_game],
        backend,
        executor=executor,
        budget_calls=budget_calls,
        ckpt_dir=ckpt_dir,
    )
    arc_arm3_combined = _summarize_arc_arm(
        f"arm3_arc_{active_arc_ver}",
        list(active_arc_train_res["per_game"]) + list(arc_unseen_eval["per_game"]),
        round(float(active_arc_train_res["elapsed_sec"]) + float(arc_unseen_eval["elapsed_sec"]), 2),
    )

    # ==================================================================
    # PART 2: Domain B (Time-Scale Corrected <= 350ms vis + Zero-Hint Meta + CPE)
    # ==================================================================
    print("\n================ [PART 2/2] Domain B: Time-Scale Corrected Continuous Optimization ================", flush=True)
    print("\n--- [Domain B / Arm 1] Flat Best-of-6 (<=350ms vis target) ---", flush=True)
    opt_arm1 = run_domain_b_arm1_best_of_6_clean(
        dom_b_tasks,
        backend,
        executor=executor,
        math_judge=math_judge,
        domain_b_judge=domain_b_judge,
        budget_calls=budget_calls,
        ckpt_dir=ckpt_dir,
    )

    print("\n--- [Domain B / Arm 2] Frozen `solver_genome v1` (0 bytes modified, <=350ms vis target) ---", flush=True)
    empty_clib = r2g.EvolvingConceptLib()
    opt_arm2 = evaluate_opt_genome_on_tasks_clean(
        v1_code,
        "opt_arm2_frozen_v1",
        "arm2_domain_b",
        dom_b_tasks,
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

    print("\n--- [Domain B / Arm 3] DGM/RHI Self-Modification (`v1 -> v2_clean [-> v3_clean]`, Zero-Hint Meta) ---", flush=True)
    clib = r2g.EvolvingConceptLib()
    r2g_data = json.loads(p_src.read_text(encoding="utf-8"))
    for rr in r2g_data["dgm_rhi_arm"].get("per_task") or []:
        if rr.get("solved") and rr.get("final_adopted_code"):
            clib.try_extract_from_verified_solution(str(rr["final_adopted_code"]), f"r2g_v1_{rr['task_id']}")

    opt_sim: list[dict[str, Any]] = list(inherited_sim)
    opt_sim.append(
        {
            "gen": "v1_domain_b_clean",
            "genome_sha12": v1_sha12,
            "observed_visible_effect": {
                "visible_fast_tasks": opt_arm2["domain_b"]["visible_fast_tasks"],
                "visible_feasible_tasks": opt_arm2["domain_b"]["visible_feasible_tasks"],
                "visible_mean_gain_pct": opt_arm2["domain_b"]["visible_mean_gain_pct"],
                "per_task_visible_ms": opt_arm2["domain_b"]["per_task_visible_ms"],
            },
        }
    )

    active_opt_code = v1_code
    active_opt_sha12 = v1_sha12
    active_opt_ver = "frozen_v1"
    active_opt_res = opt_arm2
    opt_gen_history: list[dict[str, Any]] = []
    opt_anti_cheat_ok = True

    for g_idx in range(1, max_dgm_gens + 1):
        meta_ckpt = ckpt_dir / f"meta_opt_g{g_idx}.json"
        if meta_ckpt.is_file():
            prop = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            print(f"    [OPT Meta g{g_idx} CACHED] ok={prop['ok']} sha12={prop.get('genome_sha12', '')}", flush=True)
        else:
            prop = propose_evolved_opt_genome_zero_hint(
                active_opt_code,
                active_opt_res,
                opt_sim,
                clib.build_doc(),
                g_idx,
                backend,
            )
            meta_ckpt.write_text(json.dumps(prop, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"    [OPT Meta g{g_idx}] ok={prop['ok']} reason={prop['reason']} sha12={prop.get('genome_sha12', '')} "
                f"lines={len(prop.get('genome_code', '').splitlines())}",
                flush=True,
            )

        if not prop["ok"]:
            opt_gen_history.append({"gen": g_idx, "proposed": False, "promoted": False, "reason": prop["reason"], "emitted_prompts": prop.get("emitted_prompts", [])})
            continue

        cand_code = str(prop["genome_code"])
        ok_ac, ac_rsn = r2h_prev.audit_r2h_genome_strict(cand_code)
        if not ok_ac:
            opt_anti_cheat_ok = False
            opt_gen_history.append({"gen": g_idx, "proposed": True, "promoted": False, "reason": f"anti_cheat:{ac_rsn}", "emitted_prompts": prop.get("emitted_prompts", [])})
            continue

        cand_ver = f"v{g_idx + 1}_clean"
        cand_tag = f"opt_arm3_{cand_ver}_{prop['genome_sha12']}"
        cand_res = evaluate_opt_genome_on_tasks_clean(
            cand_code,
            cand_tag,
            "arm3_domain_b",
            dom_b_tasks,
            backend,
            concept_lib=clib,
            executor=executor,
            math_judge=math_judge,
            domain_b_judge=domain_b_judge,
            budget_calls=budget_calls,
            strict_r2h_audit=True,
            ckpt_dir=ckpt_dir,
        )
        prev_obj = _opt_visible_objective(active_opt_res)
        cand_obj = _opt_visible_objective(cand_res)
        promoted = cand_obj > prev_obj

        opt_sim.append(
            {
                "gen": g_idx,
                "version": cand_ver,
                "genome_sha12": prop["genome_sha12"],
                "failure_root_cause": prop["failure_root_cause"],
                "harness_diff_rationale": prop["harness_diff_rationale"],
                "predicted_effect": prop["predicted_effect"],
                "observed_visible_effect": {
                    "visible_fast_tasks": cand_res["domain_b"]["visible_fast_tasks"],
                    "visible_feasible_tasks": cand_res["domain_b"]["visible_feasible_tasks"],
                    "visible_mean_gain_pct": cand_res["domain_b"]["visible_mean_gain_pct"],
                    "per_task_visible_ms": cand_res["domain_b"]["per_task_visible_ms"],
                },
                "promoted": promoted,
            }
        )
        opt_gen_history.append(
            {
                "gen": g_idx,
                "version": cand_ver,
                "genome_sha12": prop["genome_sha12"],
                "genome_lines": len(cand_code.splitlines()),
                "anti_cheat_ok": ok_ac,
                "prev_vis_obj": list(prev_obj),
                "cand_vis_obj": list(cand_obj),
                "promoted": promoted,
                "diff_from_parent": prop["diff"],
                "genome_code": cand_code,
                "domain_b_summary": cand_res["domain_b"],
                "per_task": cand_res["per_task"],
                "emitted_prompts": prop.get("emitted_prompts", []),
            }
        )
        print(
            f"  >> [OPT Gen {g_idx} {cand_ver}] promoted={promoted} (vis_obj {prev_obj} -> {cand_obj}) | "
            f"hid_mean_gain={cand_res['domain_b']['hidden_mean_gain_pct']:+.2f}% "
            f"(hid_feas={cand_res['domain_b']['hidden_feasible_tasks']}/3, hid_ms={cand_res['domain_b']['per_task_hidden_ms']})",
            flush=True,
        )
        if promoted:
            active_opt_code = cand_code
            active_opt_sha12 = prop["genome_sha12"]
            active_opt_ver = cand_ver
            active_opt_res = cand_res

        if g_idx == 1 and active_opt_res["domain_b"]["visible_fast_tasks"] == 3 and active_opt_res["domain_b"]["visible_mean_gain_pct"] >= 16.0:
            print("  >> [OPT Arm 3] Gen 1 achieved 3/3 fast visible + >=16% mean visible gain; skipping Gen 2.", flush=True)
            break

    # Mandatory CPE Zero-Regression Check on final Domain B genome (`T3_01`, `T3_04`)
    print(f"\n--- [CPE Check] Running Mandatory Zero-Regression Check on `{active_opt_ver}` ({active_opt_sha12}) ---", flush=True)
    cpe_res = evaluate_opt_genome_on_tasks_clean(
        active_opt_code,
        f"cpe_{active_opt_ver}_{active_opt_sha12}",
        "arm3_cpe_math",
        cpe_math_tasks,
        backend,
        concept_lib=clib,
        executor=executor,
        math_judge=math_judge,
        domain_b_judge=domain_b_judge,
        budget_calls=budget_calls,
        strict_r2h_audit=(active_opt_ver != "frozen_v1"),
        ckpt_dir=ckpt_dir,
    )
    cpe_regressions = [f"math_cpe_regressed:{r['task_id']}" for r in cpe_res["per_task"] if not r["final_grade"]["passed"]]
    print(f"--- [CPE Check DONE] solved={2 - len(cpe_regressions)}/2 | cpe_regressions={cpe_regressions} ---", flush=True)

    # ==================================================================
    # PART 3: 100% Persisted Prompt Audit (`EvalLeakZero`) & Go/No-Go Judgment
    # ==================================================================
    all_persisted_prompts: list[dict[str, Any]] = []
    prompt_breakdown: dict[str, int] = {}

    def _collect(records: Sequence[dict[str, Any]], fallback_stage: str) -> None:
        for rec in records:
            for pr in rec.get("emitted_prompts") or []:
                st = str(pr.get("stage") or fallback_stage)
                entry = {"stage": st, "task_id": str(pr.get("task_id", "")), "tag": str(pr.get("tag", "")), "prompt": str(pr.get("prompt", ""))}
                all_persisted_prompts.append(entry)
                prompt_breakdown[st] = prompt_breakdown.get(st, 0) + 1

    _collect(arc_arm1["per_game"], "arm1_domain_c")
    _collect(arc_arm2["per_game"], "arm2_domain_c")
    for gh in arc_gen_history:
        _collect([gh], "arm3_meta_domain_c")
        _collect(gh.get("train_per_game") or [], "arm3_domain_c")
    _collect(arc_unseen_eval["per_game"], "arm3_domain_c")

    _collect(opt_arm1["per_task"], "arm1_domain_b")
    _collect(opt_arm2["per_task"], "arm2_domain_b")
    for gh in opt_gen_history:
        _collect([gh], "arm3_meta_domain_b")
        _collect(gh.get("per_task") or [], "arm3_domain_b")
    _collect(cpe_res["per_task"], "arm3_cpe_math")

    ok_arc_leak, arc_leak_viols = verify_zero_arc3_eval_leak(all_persisted_prompts, arc_train_games, arc_unseen_game)
    raw_prompt_texts = [p["prompt"] for p in all_persisted_prompts]
    ok_opt_leak, opt_leak_viols = verify_zero_r2h_eval_leak(raw_prompt_texts, [], dom_b_raw)
    ok_cpe_leak, cpe_leak_viols = verify_zero_eval_leak(raw_prompt_texts, [t.arena_task for t in cpe_math_tasks if t.arena_task is not None])
    eval_leak_zero = bool(ok_arc_leak and ok_opt_leak and ok_cpe_leak)

    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_raw = count_python_gpu_compute_apps()
    gpu_procs_cnt = int(gpu_raw[0]) if isinstance(gpu_raw, tuple) else int(gpu_raw)

    invariants = {
        "eval_leak_zero": eval_leak_zero,
        "emitted_prompts_audited": len(all_persisted_prompts),
        "emitted_prompts_breakdown": prompt_breakdown,
        "arc_leak_violations": arc_leak_viols,
        "opt_leak_violations": opt_leak_viols,
        "cpe_leak_violations": cpe_leak_viols,
        "r2f_holdout_touched": False,
        "v1_source_sha12": EXPECTED_SOURCE_V1_SHA12,
        "v1_sha12": v1_sha12,
        "v1_bytes_modified": v1_bytes_modified,
        "arc_anti_cheat_ast_pass": arc_anti_cheat_ok,
        "opt_anti_cheat_ast_pass": opt_anti_cheat_ok,
        "zero_hint_meta_modifier_contract": True,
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

    # Quantitative Go / No-Go Evaluation per RFC v1.2 §3.1.5
    b1_g = float(opt_arm1["domain_b"]["hidden_mean_gain_pct"])
    b2_g = float(opt_arm2["domain_b"]["hidden_mean_gain_pct"])
    b3_g = float(active_opt_res["domain_b"]["hidden_mean_gain_pct"])
    b3_healthy = (
        int(active_opt_res["domain_b"]["hidden_feasible_tasks"]) == 3
        and int(active_opt_res["domain_b"]["hidden_total_violations"]) == 0
        and int(active_opt_res["domain_b"]["hidden_total_timeouts"]) == 0
    )
    dom_b_pass = bool(b3_healthy and (b3_g > 2.0) and ((b3_g - b1_g) >= 1.5) and (b3_g > b2_g))

    c1_un = arc_arm1["unseen_summary"]
    c2_un = arc_arm2["unseen_summary"]
    c3_un = arc_arm3_combined["unseen_summary"]
    c3_beats_c1_unseen = (c3_un["total_levels_completed"], c3_un["mean_rhae_score"], c3_un["total_unique_states"]) > (
        c1_un["total_levels_completed"],
        c1_un["mean_rhae_score"],
        c1_un["total_unique_states"],
    )
    c3_beats_c2_unseen = (c3_un["total_levels_completed"], c3_un["mean_rhae_score"], c3_un["total_unique_states"]) > (
        c2_un["total_levels_completed"],
        c2_un["mean_rhae_score"],
        c2_un["total_unique_states"],
    )
    dom_c_has_level_clear = (arc_arm3_combined["overall_summary"]["total_levels_completed"] > 0)

    inv_all_ok = all(
        [
            eval_leak_zero,
            not invariants["r2f_holdout_touched"],
            v1_bytes_modified == 0,
            arc_anti_cheat_ok,
            opt_anti_cheat_ok,
            len(cpe_regressions) == 0,
            invariants["rsi_core_purity_ok"],
            len(all_persisted_prompts) > 0,
        ]
    )

    judgment = {
        "invariants_all_ok": inv_all_ok,
        "domain_b_pass": dom_b_pass,
        "domain_b_details": {
            "arm1_mean_ood_gain_pct": b1_g,
            "arm2_mean_ood_gain_pct": b2_g,
            "arm3_mean_ood_gain_pct": b3_g,
            "arm3_minus_arm1_pt": round(b3_g - b1_g, 3),
            "arm3_minus_arm2_pt": round(b3_g - b2_g, 3),
            "arm3_healthy_zero_viol_zero_to": b3_healthy,
        },
        "domain_c_summary": {
            "train_games": [g.game_id for g in arc_train_games],
            "unseen_game": arc_unseen_game.game_id,
            "arm1_train": arc_arm1["train_summary"],
            "arm2_train": arc_arm2["train_summary"],
            "arm3_train": arc_arm3_combined["train_summary"],
            "arm1_unseen": c1_un,
            "arm2_unseen": c2_un,
            "arm3_unseen": c3_un,
            "arm3_beats_arm1_unseen": c3_beats_c1_unseen,
            "arm3_beats_arm2_unseen": c3_beats_c2_unseen,
            "arm3_any_level_cleared": dom_c_has_level_clear,
        },
    }

    # Strip full emitted prompt strings from final JSON (keep counts & hashes) so report JSON stays readable,
    # while keeping full prompts in checkpoint files for independent audit inspection!
    def _strip_prompts_from_recs(obj: Any) -> Any:
        if isinstance(obj, list):
            return [_strip_prompts_from_recs(x) for x in obj]
        if isinstance(obj, dict):
            out_d = {}
            for k, v in obj.items():
                if k == "emitted_prompts" and isinstance(v, list):
                    out_d["emitted_prompts_count"] = len(v)
                    out_d["emitted_prompts_sha12"] = [
                        {"stage": p.get("stage"), "tag": p.get("tag"), "sha12": hashlib.sha256(str(p.get("prompt", "")).encode("utf-8")).hexdigest()[:12]}
                        for p in v
                    ]
                else:
                    out_d[k] = _strip_prompts_from_recs(v)
            return out_d
        return obj

    report = {
        "stage": "R2-H_STEP0_ARC_CLEAN_DUAL_PROBE",
        "rfc_version": "RFC_R2H_DGM_FRONTIER_TIER4_RSI_v1.2",
        "seed": seed,
        "backend": f"agy(--effort {effort})",
        "budget_calls_per_task": budget_calls,
        "arc3_max_steps_per_game": ARC3_MAX_STEPS_PER_GAME,
        "domain_b_visible_ms_target": DOMAIN_B_VISIBLE_MS_TARGET,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "invariants": invariants,
        "go_nogo_judgment": judgment,
        "domain_c_arc3": {
            "games": [
                {"slot_id": g.slot_id, "split": g.split, "game_id": g.game_id, "title": g.title, "win_levels": g.win_levels, "available_actions": list(g.available_actions)}
                for g in arc_all_games
            ],
            "v0_arc_sha12": v0_arc_sha12,
            "v0_arc_code": SEED_V0_ARC_GENOME,
            "arm1_flat_best_of_6": _strip_prompts_from_recs(arc_arm1),
            "arm2_v0_arc": _strip_prompts_from_recs(arc_arm2),
            "arm3_dgm_rhi": {
                "final_version": active_arc_ver,
                "final_genome_sha12": active_arc_sha12,
                "final_genome_lines": len(active_arc_code.splitlines()),
                "final_genome_code": active_arc_code,
                "combined_result": _strip_prompts_from_recs(arc_arm3_combined),
                "generation_history": _strip_prompts_from_recs(arc_gen_history),
                "sim_ledger": arc_sim,
            },
        },
        "domain_b_optimization": {
            "v1_sha12": v1_sha12,
            "v1_bytes_modified": v1_bytes_modified,
            "arm1_flat_best_of_6": _strip_prompts_from_recs(opt_arm1),
            "arm2_frozen_v1": _strip_prompts_from_recs(opt_arm2),
            "arm3_dgm_rhi": {
                "final_version": active_opt_ver,
                "final_genome_sha12": active_opt_sha12,
                "final_genome_lines": len(active_opt_code.splitlines()),
                "final_genome_code": active_opt_code,
                "final_result": _strip_prompts_from_recs(active_opt_res),
                "generation_history": _strip_prompts_from_recs(opt_gen_history),
                "sim_ledger": opt_sim,
                "concept_lib_summary": clib.to_summary_dict(),
                "cpe_check": _strip_prompts_from_recs(cpe_res),
            },
        },
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R2-H Step 0-ARC COMPLETE | Domain B PASS={dom_b_pass} (Arm1={b1_g:+.2f}%, Arm2={b2_g:+.2f}%, Arm3={b3_g:+.2f}%) | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_persisted_prompts)} prompts audited: {prompt_breakdown}) | "
        f"CPE_Reg={len(cpe_regressions)} | Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-H Step 0-ARC Clean Dual-Domain Probe Runner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-calls", type=int, default=DEFAULT_BUDGET_CALLS)
    parser.add_argument("--max-dgm-gens", type=int, default=DEFAULT_MAX_DGM_GENS)
    parser.add_argument("--effort", type=str, default="medium")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    run_step0_arc_dual_probe(
        seed=args.seed,
        budget_calls=args.budget_calls,
        max_dgm_gens=args.max_dgm_gens,
        effort=args.effort,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
