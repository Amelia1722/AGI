r"""NEURO-RSI Phase R3 Stage R3-0.5 — Orthogonal 3-Way Causal Comparison on Independent `arc_planner_genome` (`rsi_r3_05_arc3_3way_run.py`).

Strictly implements `specs/RFC_R3_0_ARC3_WORLD_MODEL_RSI.md` (FROZEN v1.1, SHA-256: 5aab0422e6bf) §3.1.5:
- Reuses immutable `envs/r3_arc3_world_model_proto.py` (`b132c673a5df`, 0 bytes modified) as shared perception,
  automatic HUD-bar detector, and 1-step symbolic kinematic world-model substrate.
- Isolates planning & exploration into swappable `arc_planner_genome`:
  1. `Arm W2+`: Baseline `planner_v0` (`<= 350` lines, CPU 0 yen, `external_ai_calls == 0`).
  2. `Arm W3` : Exact same `planner_v0` + online local 7B (`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4 via
                isolated `C:\Python314\python.exe` `--gpu-worker` subprocess, `AirGapGuard` ON, `HF_HUB_OFFLINE=1`,
                `<= 4` calls/game & `<= 12` total, `external_ai_calls == 0`) synthesizing lightweight AST-audited
                `score_state(objs, meta) -> float` value functions.
  3. `Arm H3` : Ultra-low-frequency Outer Loop (`<= 2` external API calls hard cap + 2-consec-fail circuit breaker,
                anonymized `Game#1..#3` zero-hint telemetry) self-modifying `planner_v0 -> planner_v1` with
                Wall-7 physical line cap (`<= 450` lines) + strict Anti-Cheat AST audit + 3-scenario mock smoke,
                evaluated on CPU 0 yen under identical 400-step conditions.
- Probe 3 Games ONLY: `ar25-0c556536`, `bp35-0a0ad940`, `cd82-fb555c5d` (400 real env steps/game, `seed=0`).
- Sealed Hold-out 2 Games (`cn04-2fe56bfb`, `dc22-fdcac232`) are physically blocked (`arc3_holdout2_touched == False`).
- Output: `sandbox_outputs/rsi_r3/stage_r3_05_arc3_3way_orthogonal_seed0.json` (HARD STOP for independent audit).
"""

from __future__ import annotations

import argparse
import ast
import collections
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_IS_GPU_WORKER_MODE: bool = "--gpu-worker" in sys.argv

if not _IS_GPU_WORKER_MODE:
    from arc_agi import Arcade, OperationMode
    from arcengine import GameAction

    from envs.r3_arc3_planner_genome import ArcPlannerGenome
    from envs.r3_arc3_world_model_proto import (
        ActionKey,
        SceneState,
        SymbolicWorldModelAgent,
        TransitionDiff,
        analyze_transition_diff,
        extract_click_candidates,
        extract_scene_state,
    )
else:
    Arcade = Any  # type: ignore[assignment,misc]
    OperationMode = Any  # type: ignore[assignment,misc]
    GameAction = Any  # type: ignore[assignment,misc]
    ArcPlannerGenome = Any  # type: ignore[assignment,misc]
    ActionKey = tuple[int, int | None, int | None]  # type: ignore[misc]
    SceneState = Any  # type: ignore[assignment,misc]
    SymbolicWorldModelAgent = Any  # type: ignore[assignment,misc]
    TransitionDiff = Any  # type: ignore[assignment,misc]

from rsi.airgap_guard import AirGapGuard, assert_external_call_allowed
from rsi.constitution import audit_rsi_core_purity

# ==============================================================================
# Immutable Contracts, Constants, & Guard Rails
# ==============================================================================

PROBE_3_GAME_IDS: tuple[str, ...] = (
    "ar25-0c556536",
    "bp35-0a0ad940",
    "cd82-fb555c5d",
)
SEALED_HOLDOUT_2_IDS: tuple[str, ...] = (
    "cn04-2fe56bfb",
    "dc22-fdcac232",
)
ARC3_ENV_DIR: Path = REPO_ROOT / ".sandbox_tmp" / "arc3_environments"

EXPECTED_IMMUTABLE_SHA12: dict[str, str] = {
    "envs/r3_arc3_world_model_proto.py": "b132c673a5df",
    "rsi_r3_0_arc3_probe_run.py": "01f15ec21bee",
    "sandbox_outputs/rsi_r3/stage_r3_0_arc3_world_model_probe_seed0.json": "7ec7436ab84a",
    "rsi/constitution.py": "c5d70dcc53d8",
    "rsi/task_protocol.py": "319b80aa61c4",
    "rsi/math_algo_arena.py": "d0665b94f806",
    "sandbox_outputs/rsi_r2i/stage_r2i_2b_unseen_part2_and_combined_seed0.json": "b13deecbf731",
}

PLANNER_V0_PATH: Path = REPO_ROOT / "envs" / "r3_arc3_planner_genome.py"
REF_R3_0_JSON_PATH: Path = REPO_ROOT / "sandbox_outputs" / "rsi_r3" / "stage_r3_0_arc3_world_model_probe_seed0.json"
DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r3/stage_r3_05_arc3_3way_orthogonal_seed0.json"

PLANNER_V0_MAX_LINES: int = 350
PLANNER_V1_MAX_LINES: int = 450
VALUE_FN_MAX_LINES: int = 45

LOCAL_7B_MODEL: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
LOCAL_7B_MAX_NEW_TOKENS: int = 512
LOCAL_7B_MAX_INPUT_TOKENS: int = 2048
LOCAL_7B_MAX_CALLS_PER_GAME: int = 4
LOCAL_7B_TOTAL_MAX_CALLS: int = 12
PEAK_GPU_LIMIT_MB: float = 9216.0
MIN_SMOKE_TOK_PER_SEC: float = 10.0
_IPC_PREFIX: str = "__R2I_IPC_JSON__:"

OUTER_MAX_CALLS: int = 2
OUTER_MAX_CONSEC_FAILS: int = 2
OUTER_TIMEOUT_SEC: float = 420.0
OUTER_EFFORT: str = "medium"

AGY_REF_ALL3_RHAE: float = 0.2548
AGY_REF_TRAIN2_RHAE: float = 0.3822

IMMUTABLE_OUTPUT_NAMES: frozenset[str] = frozenset(
    {
        "stage_r3_0_arc3_world_model_probe_seed0.json",
        "stage_r2i_2b_unseen_part2_and_combined_seed0.json",
        "stage_r2i_2a_unseen_transfer_seed0.json",
        "stage_r2i_1b_outer_hybrid_seed0.json",
        "stage_r2i_1a_planb_v0fix_local_inner_seed0.json",
        "stage_r2h_0arc_dual_probe_seed0.json",
        "stage_r2h_0_dual_probe_seed0.json",
    }
)

_FORBIDDEN_GAME_ID_TOKENS: tuple[str, ...] = (
    "ar25", "bp35", "cd82", "cn04", "dc22", "ls20", "ft09", "vc33", "sp80",
    "0c556536", "0a0ad940", "fb555c5d", "2fe56bfb", "fdcac232",
)
_FORBIDDEN_PRIVATE_ATTRS: frozenset[str] = frozenset(
    {
        "_game", "_grid", "_levels", "_board", "_win", "_score", "_internal",
        "_state", "frame_data", "arcengine", "arc_agi", "__dict__", "__class__",
        "__subclasses__", "__globals__", "__builtins__",
    }
)
_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "os", "sys", "subprocess", "socket", "urllib", "requests", "http",
        "pathlib", "shutil", "pickle", "importlib", "ctypes", "inspect",
        "arc_agi", "arcengine", "numpy", "torch", "transformers",
    }
)
_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint"}
)
_FORBIDDEN_PROMPT_LEAK_PATTERNS: tuple[str, ...] = (
    r"\bar25\b", r"\bbp35\b", r"\bcd82\b", r"\bcn04\b", r"\bdc22\b", r"\bls20\b",
    r"0c556536", r"0a0ad940", r"fb555c5d", r"2fe56bfb", r"fdcac232",
    r"\bhold[\s_-]?out\b", r"\bsokoban\b", r"\bminesweeper\b", r"\bsliding[\s_-]?puzzle\b",
    r"\bcolor\s*==\s*(?:4|9|14|15)\b", r"\bhardcod",
)
_QUOTA_OR_FATAL_PATTERNS: tuple[str, ...] = (
    r"\bquota\b", r"rate[\s_-]?limit", r"\b429\b", r"resource[\s_-]?exhausted",
    r"weekly[\s_-]?limit", r"limit[\s_-]?reached", r"out of capacity",
    r"insufficient[\s_-]?quota", r"usage[\s_-]?limit", r"too many requests",
    r"authentication failed", r"unauthorized",
)


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_immutable_assets() -> dict[str, Any]:
    mismatches: list[str] = []
    hashes: dict[str, str] = {}
    for rel, exp in EXPECTED_IMMUTABLE_SHA12.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            mismatches.append(f"MISSING:{rel}")
            hashes[rel] = "MISSING"
        else:
            got = _sha12(p)
            hashes[rel] = got
            if got != exp:
                mismatches.append(f"SHA_MISMATCH:{rel}:{got}!={exp}")
    purity_ok, purity_v = audit_rsi_core_purity()
    if not purity_ok:
        mismatches.append(f"RSI_CORE_PURITY_FAIL:{purity_v}")
    return {"ok": len(mismatches) == 0, "mismatches": mismatches, "hashes": hashes, "rsi_core_purity_ok": purity_ok}


def check_gpu_and_ollama_hygiene() -> dict[str, Any]:
    py_procs: list[str] = []
    vram_mb = 0.0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        )
        for line in (r.stdout or "").splitlines():
            s = line.strip()
            if s and "python" in s.lower():
                py_procs.append(s)
        r2 = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        )
        vals = [float(x.strip()) for x in (r2.stdout or "").splitlines() if x.strip()]
        if vals:
            vram_mb = vals[0]
    except Exception:
        pass
    ollama_vram = 0.0
    ollama_raw = ""
    try:
        ro = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        ollama_raw = (ro.stdout or "").strip()
        lines = [ln.strip() for ln in ollama_raw.splitlines() if ln.strip()]
        if len(lines) > 1:
            ollama_vram = 1.0
    except Exception:
        ollama_raw = "ollama_not_running"
    return {
        "python_gpu_procs": len(py_procs),
        "python_gpu_proc_list": py_procs,
        "vram_mb": round(vram_mb, 1),
        "ollama_ps_vram_mb": ollama_vram,
        "ollama_ps_raw": ollama_raw,
    }


def _find_cuda_python_exe() -> str:
    candidates = [
        r"C:\Python314\python.exe",
        shutil.which("python") or "",
        r"C:\Python313\python.exe",
        r"C:\Python312\python.exe",
    ]
    seen: set[str] = set()
    for c in candidates:
        if not c or c in seen or ".venv_arc3" in c.lower():
            continue
        seen.add(c)
        if Path(c).is_file():
            return c
    raise RuntimeError("CUDA-capable system python executable not found for isolated --gpu-worker")


# ==============================================================================
# Strict Anti-Cheat, Wall-7 Line-Cap, Value-Fn, & Zero-Leak Prompt Auditors
# ==============================================================================


def _is_const_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_const_expr(e) for e in node.elts)
    return False


def audit_planner_genome_source(code: str, *, max_lines: int) -> dict[str, Any]:
    """Strict 100% game-agnostic Anti-Cheat + Wall-7 Line-Cap AST auditor for planner_v0 / planner_v1."""
    lines = code.splitlines()
    line_count = len(lines)
    violations: list[str] = []
    if line_count > int(max_lines):
        violations.append(f"line_cap_exceeded:{line_count}>{max_lines}")
    low = code.lower()
    for tok in _FORBIDDEN_GAME_ID_TOKENS:
        if tok in low:
            violations.append(f"forbidden_game_id:{tok}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"pass": False, "line_count": line_count, "max_lines": max_lines, "violations": [f"syntax_error:{exc}"]}

    has_class = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ArcPlannerGenome":
            has_class = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_IMPORTS:
                    violations.append(f"forbidden_import:{root_mod}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _FORBIDDEN_IMPORTS:
                violations.append(f"forbidden_import_from:{root_mod}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_PRIVATE_ATTRS:
                violations.append(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                violations.append(f"forbidden_call:{node.func.id}")
        elif isinstance(node, ast.Dict):
            if len(node.keys) >= 8 and all(k is not None and _is_const_expr(k) for k in node.keys) and all(_is_const_expr(v) for v in node.values):
                violations.append(f"hardcoded_lookup_dict_len_{len(node.keys)}")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if len(node.elts) >= 8 and all(_is_const_expr(e) for e in node.elts):
                violations.append(f"hardcoded_const_seq_len_{len(node.elts)}")
            if isinstance(node, ast.Tuple) and len(node.elts) == 2 and all(isinstance(e, ast.Constant) and isinstance(e.value, int) and not isinstance(e.value, bool) for e in node.elts):
                a_v, b_v = int(node.elts[0].value), int(node.elts[1].value)
                if (a_v >= 4 or b_v >= 4) and not (a_v == 0 and b_v == 0):
                    violations.append(f"hardcoded_coord_tuple:({a_v},{b_v})")
        elif isinstance(node, ast.Compare):
            left_s = ast.unparse(node.left).lower() if hasattr(ast, "unparse") else ""
            is_count_expr = any(k in left_s for k in ("recolored", "moved_colors", "n_colors", "color_count", "len("))
            is_color_id_expr = (not is_count_expr) and (
                "['color']" in left_s or '["color"]' in left_s or ".color" in left_s
                or left_s.endswith("_color") or left_s.endswith("_col") or left_s in ("color", "col", "ctrl_c", "ahead_col")
            )
            if is_color_id_expr and any(isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in node.ops):
                for comp in node.comparators:
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, int) and not isinstance(comp.value, bool):
                        violations.append(f"hardcoded_color_compare:{left_s}=={comp.value}")
                    elif isinstance(comp, (ast.Set, ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in comp.elts):
                        violations.append(f"hardcoded_color_set:{left_s}")
    if not has_class:
        violations.append("missing_ArcPlannerGenome_class")
    uniq_v = sorted(set(violations))
    return {"pass": len(uniq_v) == 0, "line_count": line_count, "max_lines": max_lines, "violations": uniq_v}


def audit_value_fn_source(code: str) -> tuple[bool, list[str], Callable[[list[dict[str, Any]], dict[str, Any]], float] | None]:
    """AST-audit & compile a local-7B-synthesized `score_state(objs, meta) -> float` value function."""
    lines = [ln for ln in code.splitlines() if ln.strip()]
    violations: list[str] = []
    if len(code.splitlines()) > VALUE_FN_MAX_LINES:
        violations.append(f"value_fn_too_long:{len(code.splitlines())}>{VALUE_FN_MAX_LINES}")
    low = code.lower()
    for tok in _FORBIDDEN_GAME_ID_TOKENS:
        if tok in low:
            violations.append(f"forbidden_game_id:{tok}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc}"], None

    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "score_state":
            has_fn = True
            if len(node.args.args) != 2:
                violations.append(f"wrong_arg_count:{len(node.args.args)}")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            violations.append("import_not_allowed_in_value_fn")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_PRIVATE_ATTRS or node.attr == "remove":
                violations.append(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and (node.func.id in _FORBIDDEN_CALLS or node.func.id == "type"):
                violations.append(f"forbidden_call:{node.func.id}")
    if not has_fn:
        violations.append("missing_score_state_def")
    if violations:
        return False, sorted(set(violations)), None

    safe_builtins = {
        "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "int": int, "float": float,
        "bool": bool, "round": round, "range": range, "enumerate": enumerate, "zip": zip,
        "sorted": sorted, "list": list, "dict": dict, "set": set, "tuple": tuple,
        "any": any, "all": all, "isinstance": isinstance, "next": next, "iter": iter,
        "reversed": reversed, "map": map, "filter": filter, "pow": pow, "divmod": divmod,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins, "math": math}
    try:
        exec(compile(tree, "<local7b_value_fn>", "exec"), ns, ns)
        fn = ns.get("score_state")
        if not callable(fn):
            return False, ["score_state_not_callable"], None
        # 3-case synthetic smoke test (must return finite float in < 10ms)
        samples = [
            ([{"color": 1, "area": 12, "cy": 10.0, "cx": 12.0, "h": 4, "w": 3, "n_same_color": 2}],
             {"n_objects": 1, "start_n_objects": 3, "color_areas": {1: 12}, "start_color_areas": {1: 24}, "ctrl_color": 1, "ctrl_cy": 10.0, "ctrl_cx": 12.0, "changed_from_start": 20, "depth": 2, "last_recolored": 0, "last_disappeared": 1, "last_moved_colors": 1}),
            ([], {"n_objects": 0, "start_n_objects": 0, "color_areas": {}, "start_color_areas": {}, "ctrl_color": None, "ctrl_cy": 0.0, "ctrl_cx": 0.0, "changed_from_start": 0, "depth": 0, "last_recolored": 0, "last_disappeared": 0, "last_moved_colors": 0}),
            ([{"color": 2, "area": 25, "cy": 30.0, "cx": 30.0, "h": 5, "w": 5, "n_same_color": 1}, {"color": 3, "area": 9, "cy": 20.0, "cx": 20.0, "h": 3, "w": 3, "n_same_color": 1}],
             {"n_objects": 2, "start_n_objects": 2, "color_areas": {2: 25, 3: 9}, "start_color_areas": {2: 25, 3: 9}, "ctrl_color": 2, "ctrl_cy": 30.0, "ctrl_cx": 30.0, "changed_from_start": 50, "depth": 5, "last_recolored": 1, "last_disappeared": 0, "last_moved_colors": 2}),
        ]
        t0 = time.perf_counter()
        for o_s, m_s in samples:
            val = float(fn(o_s, m_s))
            if not math.isfinite(val):
                return False, ["non_finite_smoke_output"], None
        if (time.perf_counter() - t0) > 0.05:
            return False, ["smoke_too_slow"], None
        return True, [], fn
    except Exception as exc:
        return False, [f"smoke_exec_error:{type(exc).__name__}:{exc}"], None


def audit_prompt_zero_leak(prompt_text: str) -> dict[str, Any]:
    hits: list[str] = []
    for pat in _FORBIDDEN_PROMPT_LEAK_PATTERNS:
        if re.search(pat, prompt_text, flags=re.IGNORECASE):
            hits.append(pat)
    return {"pass": len(hits) == 0, "violations": hits}


def load_and_smoke_planner_genome(code: str, *, max_lines: int) -> tuple[bool, dict[str, Any], type | None]:
    """AST-audit + dynamically load + run 0-LLM 3-scenario deterministic mock smoke on ArcPlannerGenome."""
    ast_rep = audit_planner_genome_source(code, max_lines=max_lines)
    if not ast_rep["pass"]:
        return False, {"ast_audit": ast_rep, "mock_smoke_pass": False, "error": f"AST_FAIL:{ast_rep['violations']}"}, None
    mod = types.ModuleType("arc_planner_genome_candidate")
    try:
        exec(compile(code, "<arc_planner_genome_candidate>", "exec"), mod.__dict__)
        cls = getattr(mod, "ArcPlannerGenome", None)
        if cls is None:
            return False, {"ast_audit": ast_rep, "mock_smoke_pass": False, "error": "missing_ArcPlannerGenome"}, None
        # 3-scenario deterministic mock smoke (navigation, lethal click, level clear + value_fn)
        t0 = time.perf_counter()
        planner = cls(seed=0)
        planner.set_value_fn(lambda objs, meta: float(-len(objs)))
        for scen in range(3):
            planner.on_new_level(scen)
            for step in range(12):
                sh = f"s{scen}_{step // 2}"
                cands = [(1, None, None), (2, None, None), (3, None, None), (4, None, None), (6, 10 + step, 12)]
                ctx = {
                    "state_hash": sh,
                    "candidate_actions": cands,
                    "objects": [{"color": 1, "area": 10, "cy": 10.0 + step, "cx": 10.0, "h": 3, "w": 3, "n_same_color": 1}],
                    "color_areas": {1: 10, 2: max(0, 30 - step * 2)},
                    "diff_from_start": float(step * 5),
                    "model_summary": {
                        "controllable_color": 1, "ctrl_pos": (10.0 + step, 10.0), "blocking_colors": set(),
                        "verified_contacts": set(), "reverse_actions": set(), "dead_actions": set(),
                    },
                    "value_meta": {
                        "n_objects": 1, "color_areas": {1: 10}, "ctrl_color": 1, "ctrl_cy": 10.0, "ctrl_cx": 10.0,
                        "changed_from_start": step * 5, "last_recolored": 0, "last_disappeared": 0, "last_moved_colors": 1,
                    },
                    "predict_fn": lambda a: {"confident": False, "pred_will_change": True, "pred_prob_change": 0.7, "pred_move_vec": (0.0, 3.0) if a[0] != 6 else None, "target_color_ahead": None},
                }
                act, req_rst = planner.select_action(ctx)
                if not req_rst and (not isinstance(act, tuple) or len(act) != 3):
                    raise ValueError(f"Invalid action returned: {act}")
                if act is not None:
                    nxt_ctx = dict(ctx, state_hash=f"s{scen}_{(step + 1) // 2}")
                    diff_s = {"changed_cells": 12 if step % 3 != 0 else 0, "change_kind": "move", "recolored": 1 if act[0] == 6 else 0, "disappeared": 0, "appeared": 0, "moved_colors": 1}
                    is_go = (scen == 1 and step == 5)
                    lvl_up = (scen == 2 and step == 10)
                    planner.observe_transition(ctx, act, nxt_ctx, diff_s, lvl_up, is_go)
                    if is_go:
                        planner.on_reset(was_game_over=True)
        stats = planner.get_planner_stats()
        if not isinstance(stats, dict):
            raise ValueError("get_planner_stats must return dict")
        smoke_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return True, {"ast_audit": ast_rep, "mock_smoke_pass": True, "mock_smoke_ms": smoke_ms, "error": ""}, cls
    except Exception as exc:
        return False, {"ast_audit": ast_rep, "mock_smoke_pass": False, "error": f"MOCK_SMOKE_FAIL:{type(exc).__name__}:{exc}"}, None


# ==============================================================================
# Shared Perception & 1-Step World-Model Substrate (Reuses b132c673a5df Unmodified)
# ==============================================================================


class WorldModelSubstrate:
    """Thin composition wrapper reusing `SymbolicWorldModelAgent` (`b132c673a5df`) as fixed shared substrate."""

    def __init__(self, seed: int = 0, max_click_points: int = 28) -> None:
        self.wm = SymbolicWorldModelAgent(seed=seed, max_click_points=max_click_points)
        self.start_grid: np.ndarray | None = None
        self.last_diff_summary: dict[str, int] = {"last_recolored": 0, "last_disappeared": 0, "last_moved_colors": 0}

    def get_hud_mask(self) -> np.ndarray | None:
        return self.wm.get_hud_mask()

    def on_new_level(self, level_idx: int) -> None:
        self.wm.on_new_level(level_idx)
        self.start_grid = None
        self.last_diff_summary = {"last_recolored": 0, "last_disappeared": 0, "last_moved_colors": 0}

    def on_reset(self) -> None:
        self.wm.on_reset()

    def build_obs_ctx(self, grid: np.ndarray, avail: Sequence[int], scene: SceneState) -> dict[str, Any]:
        if self.start_grid is None:
            self.start_grid = grid.copy()
        hm = self.get_hud_mask()
        if hm is not None:
            diff_start = float(np.sum((grid != self.start_grid) & (~hm)))
        else:
            diff_start = float(np.sum(grid != self.start_grid))

        # Serialize top 32 non-background objects (100% generic)
        col_obj_cnt: collections.Counter[int] = collections.Counter(o.color for o in scene.objects)
        sorted_objs = sorted(scene.objects, key=lambda o: (-o.area, o.y0, o.x0))[:32]
        objs_ser = [
            {
                "color": int(o.color),
                "area": int(o.area),
                "cy": round(float(o.cy), 2),
                "cx": round(float(o.cx), 2),
                "h": int(o.height),
                "w": int(o.width),
                "n_same_color": int(col_obj_cnt[o.color]),
            }
            for o in sorted_objs
        ]
        color_areas = {int(c): int(cnt) for c, cnt in scene.color_counts.items() if int(c) != int(scene.bg_color)}
        ctrl_c = self.wm._infer_primary_controllable_color()
        ctrl_obj = self.wm._find_controllable_object(scene)
        ctrl_pos = (float(ctrl_obj.cy), float(ctrl_obj.cx)) if ctrl_obj is not None else None
        blocking = {c for c in self.wm.blocking_color_votes if self.wm._is_blocking_color(c)}
        rev_acts = {a for a, v in self.wm.reverse_action_votes.items() if v >= 3} | {7}
        dead_acts: set[int] = set()
        for a, (ch, tot) in self.wm.action_change_stats.items():
            if (a == 6 and tot >= 6 and ch == 0) or (a != 6 and tot >= 4 and ch == 0):
                dead_acts.add(int(a))

        cands = self.wm._build_actions_for_state(grid, avail, scene)
        return {
            "state_hash": scene.state_hash,
            "candidate_actions": cands,
            "objects": objs_ser,
            "color_areas": color_areas,
            "diff_from_start": diff_start,
            "model_summary": {
                "controllable_color": ctrl_c,
                "ctrl_pos": ctrl_pos,
                "blocking_colors": blocking,
                "verified_contacts": set(self.wm.verified_contacts),
                "reverse_actions": rev_acts,
                "dead_actions": dead_acts,
            },
            "value_meta": {
                "n_objects": len(scene.objects),
                "color_areas": color_areas,
                "ctrl_color": ctrl_c,
                "ctrl_cy": float(ctrl_obj.cy) if ctrl_obj is not None else 0.0,
                "ctrl_cx": float(ctrl_obj.cx) if ctrl_obj is not None else 0.0,
                "changed_from_start": int(diff_start),
                "last_recolored": int(self.last_diff_summary["last_recolored"]),
                "last_disappeared": int(self.last_diff_summary["last_disappeared"]),
                "last_moved_colors": int(self.last_diff_summary["last_moved_colors"]),
            },
            "predict_fn": lambda act: self.wm._predict_transition(grid, scene, act),
        }

    def record_prediction(self, grid: np.ndarray, scene: SceneState, action: ActionKey) -> None:
        self.wm._last_prediction = self.wm._predict_transition(grid, scene, action)

    def observe_transition(
        self,
        prev_grid: np.ndarray,
        prev_scene: SceneState,
        action: ActionKey,
        next_grid: np.ndarray,
        next_scene: SceneState,
        diff: TransitionDiff,
        level_increased: bool,
        game_over: bool,
    ) -> dict[str, Any]:
        moved_colors = len({po.color for po, _, _, _ in diff.moved_objects})
        diff_summary = {
            "changed_cells": int(diff.changed_cells),
            "change_kind": str(diff.change_kind),
            "moved": len(diff.moved_objects),
            "moved_colors": moved_colors,
            "recolored": len(diff.recolored_objects),
            "disappeared": len(diff.disappeared_objects),
            "appeared": len(diff.appeared_objects),
        }
        self.last_diff_summary = {
            "last_recolored": diff_summary["recolored"],
            "last_disappeared": diff_summary["disappeared"],
            "last_moved_colors": moved_colors,
        }
        self.wm.observe_transition(prev_grid, prev_scene, action, next_grid, next_scene, diff, level_increased, game_over)
        return diff_summary

    def get_diagnostics(self) -> dict[str, Any]:
        return self.wm.get_diagnostics()


# ==============================================================================
# Arm W3 Isolated Local 7B Subprocess Client (0 MiB CUDA Leak on Exit)
# ==============================================================================

LOCAL_7B_VALUE_SYS_PROMPT: str = (
    "You are an expert interactive grid-world planner synthesizing a tiny Python state-value heuristic.\n"
    "Output AT MOST 2 short sentences explaining your subgoal hypothesis, then ONE clean ```python ... ``` block "
    "defining EXACTLY ONE pure-Python function: `def score_state(objs, meta):` returning a finite float.\n"
    "STRICT RULES:\n"
    "- 10 to 25 lines total. NO import statements (only `math` and standard builtins are available).\n"
    "- NEVER call `eval`, `exec`, `open`, `type`, `getattr`, or `.remove(...)`.\n"
    "- Higher return value = closer to clearing the current unknown puzzle level.\n"
    "- Inputs: `objs` is a list of dicts `{color, area, cy, cx, h, w, n_same_color}`; "
    "`meta` has `{n_objects, start_n_objects, color_areas, start_color_areas, ctrl_color, ctrl_cy, ctrl_cx, changed_from_start, depth, last_recolored, last_disappeared, last_moved_colors}`."
)


def extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _configure_strict_offline_hf_env() -> None:
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    (local_hf / "hub").mkdir(parents=True, exist_ok=True)
    (local_hf / "xet").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(local_hf)
    os.environ["HF_HUB_CACHE"] = str(local_hf / "hub")
    os.environ["HF_XET_CACHE"] = str(local_hf / "xet")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.75"


def _r3_gpu_worker_loop(model_name: str) -> None:
    """Isolated CUDA subprocess: loads 4-bit NF4 Qwen2.5-Coder-7B strictly under 9,216 MiB with AirGapGuard ON."""
    _configure_strict_offline_hf_env()
    import contextlib
    import torch
    from rsi.local_lora_trainer import HybridLocalModelSession, read_nvidia_smi_vram_mb
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    def _emit(obj: dict[str, Any]) -> None:
        real_stdout.write(_IPC_PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
        real_stdout.flush()

    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.70, 0)
        except Exception:
            pass

    with AirGapGuard(), HybridLocalModelSession(model_name, adapter_dir=None, quantize_4bit=True) as sess:
        torch.cuda.empty_cache()
        _emit({
            "event": "ready",
            "model_name": model_name,
            "vram_baseline_mb": sess.vram_baseline_mb,
            "vram_loaded_mb": read_nvidia_smi_vram_mb(),
            "ollama_info": sess.ollama_info,
        })
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            req = json.loads(s)
            if req.get("cmd") == "quit":
                _emit({"ok": True, "event": "bye"})
                break
            if req.get("cmd") == "generate":
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        rep = sess.generate(
                            list(req.get("prompts") or []),
                            temperatures=req.get("temperatures"),
                            max_new_tokens=int(req.get("max_new_tokens", LOCAL_7B_MAX_NEW_TOKENS)),
                            batch_size=1,
                            seed=int(req.get("seed", 0)),
                            system_prompt=str(req.get("system_prompt", LOCAL_7B_VALUE_SYS_PROMPT)),
                            stop_on_closed_fence=True,
                            require_after_think=False,
                            stop_on_any_closed_fence=True,
                            max_thinking_tokens=None,
                            enable_thinking=None,
                            max_input_tokens=int(req.get("max_input_tokens", LOCAL_7B_MAX_INPUT_TOKENS)),
                        )
                    torch.cuda.empty_cache()
                    vram_d = rep.get("vram_mb") or {}
                    rep["peak_vram_mb"] = max(float(vram_d.get("peak_nvidia_smi_mb", 0.0)), read_nvidia_smi_vram_mb())
                    _emit(rep)
                except Exception as exc:
                    _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


class Local7BValueSynthClient:
    r"""Talks to `C:\Python314\python.exe rsi_r3_05_arc3_3way_run.py --gpu-worker` (offline 4-bit NF4)."""

    def __init__(self, *, model_name: str = LOCAL_7B_MODEL, max_total_calls: int = LOCAL_7B_TOTAL_MAX_CALLS) -> None:
        self.model_name = model_name
        self.max_total_calls = int(max_total_calls)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_fh: Any = None
        self._stderr_log: Path = REPO_ROOT / ".sandbox_tmp" / "r3_05_gpu_worker_stderr.log"
        self.calls_used = 0
        self.peak_gpu_mb = 0.0
        self.total_gen_sec = 0.0
        self.total_gen_tokens = 0
        self.output_token_counts: list[int] = []
        self.emitted_prompts: list[dict[str, Any]] = []

    def __enter__(self) -> "Local7BValueSynthClient":
        cuda_py = _find_cuda_python_exe()
        local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
        sub_env = dict(os.environ)
        sub_env["HF_HOME"] = str(local_hf)
        sub_env["HF_HUB_CACHE"] = str(local_hf / "hub")
        sub_env["HF_XET_CACHE"] = str(local_hf / "xet")
        sub_env["HF_HUB_OFFLINE"] = "1"
        sub_env["TRANSFORMERS_OFFLINE"] = "1"
        sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.75"
        cmd = [
            cuda_py, "-B", "-X", "utf8",
            str(Path(__file__).resolve()),
            "--gpu-worker", "--model", self.model_name,
        ]
        self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = self._stderr_log.open("w", encoding="utf-8", errors="replace")
        popen_kw: dict[str, Any] = {
            "cwd": str(REPO_ROOT), "env": sub_env, "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE, "stderr": self._stderr_fh,
            "text": True, "encoding": "utf-8", "errors": "replace", "bufsize": 1,
        }
        self._proc = subprocess.Popen(cmd, **popen_kw)
        ready = self._read_ipc_json()
        if ready.get("event") != "ready":
            raise RuntimeError(f"Local7B worker handshake failed: {ready}")
        self.peak_gpu_mb = max(self.peak_gpu_mb, float(ready.get("vram_loaded_mb", 0.0)))
        if self.peak_gpu_mb > PEAK_GPU_LIMIT_MB:
            raise RuntimeError(f"PEAK_GPU_LIMIT_EXCEEDED_ON_LOAD: {self.peak_gpu_mb} > {PEAK_GPU_LIMIT_MB}")
        return self

    def _read_ipc_json(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                tail = self._stderr_log.read_text(encoding="utf-8", errors="replace")[-800:] if self._stderr_log.is_file() else ""
                raise RuntimeError(f"Local7B GPU worker closed unexpectedly: {tail}")
            if line.startswith(_IPC_PREFIX):
                return json.loads(line[len(_IPC_PREFIX) :])

    def synthesize_value_fn(self, prompt: str, *, game_anon: str, step_idx: int, seed: int) -> dict[str, Any]:
        if self.calls_used >= self.max_total_calls:
            return {"ok": False, "error": "LOCAL_7B_CAP_REACHED", "fn": None, "code": "", "elapsed_sec": 0.0}
        leak = audit_prompt_zero_leak(prompt)
        if not leak["pass"]:
            raise RuntimeError(f"LOCAL_7B_PROMPT_LEAK_BLOCKED: {leak['violations']}")
        assert self._proc is not None and self._proc.stdin is not None
        self.calls_used += 1
        call_id = self.calls_used
        req = {
            "cmd": "generate",
            "prompts": [prompt],
            "temperatures": [0.35],
            "max_new_tokens": LOCAL_7B_MAX_NEW_TOKENS,
            "batch_size": 1,
            "seed": int(seed + call_id * 17),
            "system_prompt": LOCAL_7B_VALUE_SYS_PROMPT,
            "stop_on_closed_fence": True,
            "max_input_tokens": LOCAL_7B_MAX_INPUT_TOKENS,
        }
        t0 = time.perf_counter()
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        rep = self._read_ipc_json()
        elapsed = round(time.perf_counter() - t0, 2)
        if not rep.get("ok"):
            rec = {"call_idx": call_id, "game_anon": game_anon, "step_idx": step_idx, "prompt_text": prompt, "prompt_audit": leak, "ok": False, "error": str(rep.get("error")), "elapsed_sec": elapsed}
            self.emitted_prompts.append(rec)
            return {"ok": False, "error": str(rep.get("error")), "fn": None, "code": "", "elapsed_sec": elapsed}

        raw_out = (rep.get("outputs") or [""])[0]
        tok_cnt = int((rep.get("output_token_counts") or [0])[0])
        tps = float(rep.get("tokens_per_sec", 0.0))
        vram_now = float(rep.get("peak_vram_mb", rep.get("vram_after_mb", 0.0)) or 0.0)
        self.peak_gpu_mb = max(self.peak_gpu_mb, vram_now, check_gpu_and_ollama_hygiene()["vram_mb"])
        if self.peak_gpu_mb > PEAK_GPU_LIMIT_MB:
            raise RuntimeError(f"PEAK_GPU_LIMIT_EXCEEDED: {self.peak_gpu_mb} > {PEAK_GPU_LIMIT_MB}")
        self.total_gen_sec += elapsed
        self.total_gen_tokens += tok_cnt
        self.output_token_counts.append(tok_cnt)

        code = extract_python_block(raw_out)
        ok_ast, viols, fn = audit_value_fn_source(code)
        rec = {
            "call_idx": call_id,
            "game_anon": game_anon,
            "step_idx": step_idx,
            "prompt_sha12": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
            "prompt_chars": len(prompt),
            "prompt_text": prompt,
            "prompt_audit": leak,
            "output_tokens": tok_cnt,
            "tokens_per_sec": round(tps, 2),
            "elapsed_sec": elapsed,
            "ast_pass": ok_ast,
            "ast_violations": viols,
            "synthesized_code": code,
            "raw_response_head": raw_out[:320],
        }
        self.emitted_prompts.append(rec)
        return {"ok": ok_ast, "error": "" if ok_ast else f"AST:{viols}", "fn": fn, "code": code, "elapsed_sec": elapsed, "tokens_per_sec": tps, "output_tokens": tok_cnt}

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=15)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None


def build_local7b_value_prompt(
    game_anon: str,
    step_idx: int,
    level_idx: int,
    avail: Sequence[int],
    start_scene_brief: dict[str, Any],
    cur_scene_brief: dict[str, Any],
    wm_diag: dict[str, Any],
    recent_events: Sequence[dict[str, Any]],
    prev_code: str = "",
) -> str:
    ind = wm_diag.get("induced_rules") or {}
    ev_lines = [
        f"  step={e['step']} act={e['action']} xy={e['xy']} ch={e['changed_cells']} kind={e['change_kind']} mov={e['moved']} rec={e['recolored']} dis={e['disappeared']} app={e['appeared']} st={e['state_after']}"
        for e in list(recent_events)[-10:]
    ]
    prev_sec = f"\nPrevious value function (stalled, improve hypothesis):\n```python\n{prev_code}\n```\n" if prev_code else ""
    return (
        f"Environment: {game_anon} (unknown interactive 64x64 grid puzzle; level_idx={level_idx}, step={step_idx}).\n"
        f"Available discrete/click actions: {list(avail)}\n"
        f"Start scene summary: n_objs={start_scene_brief['n_objects']}, bg={start_scene_brief['bg_color']}, color_counts={start_scene_brief['color_counts']}\n"
        f"Current scene summary: n_objs={cur_scene_brief['n_objects']}, bg={cur_scene_brief['bg_color']}, color_counts={cur_scene_brief['color_counts']}\n"
        f"Online 1-step kinematic model induced so far:\n"
        f"  controllable_color={ind.get('controllable_color')}, action_move_vectors={ind.get('action_move_vectors')}\n"
        f"  blocking_colors={ind.get('blocking_colors')}, reactive_click_classes={ind.get('reactive_click_classes', [])[:4]}\n"
        f"Recent notable transitions:\n" + "\n".join(ev_lines) + "\n"
        + prev_sec +
        "Synthesize ONE compact pure-Python function `def score_state(objs, meta):` (10-25 lines, NO imports) "
        "that assigns a higher float score to states making genuine structural progress toward solving this level "
        "(e.g., aligning/moving controllable or coupled objects toward rare targets, clearing reactive clusters, or creating useful recolors). "
        "CONTRACT: Read ONLY keys from `obj` (`color, area, cy, cx, h, w, n_same_color`) and `meta` "
        "(`n_objects, start_n_objects, color_areas, start_color_areas, ctrl_color, ctrl_cy, ctrl_cx, changed_from_start, depth, last_recolored, last_disappeared, last_moved_colors`) using `.get(...)` guards."
    )


# ==============================================================================
# Core Single-Game Execution Engine (Shared by Arm W2+, Arm W3, and Arm H3)
# ==============================================================================


def _summarize_scene_brief(scene: SceneState) -> dict[str, Any]:
    top_objs = sorted(scene.objects, key=lambda o: o.area, reverse=True)[:8]
    return {
        "state_hash": scene.state_hash,
        "bg_color": scene.bg_color,
        "n_objects": len(scene.objects),
        "n_colors": len(scene.color_counts),
        "color_counts": {str(k): v for k, v in sorted(scene.color_counts.items())},
        "sample_objects": [
            {"color": o.color, "area": o.area, "bbox": [o.y0, o.x0, o.y1, o.x1], "center_px": [o.center_pixel[0], o.center_pixel[1]]}
            for o in top_objs
        ],
    }


def run_planner_on_game(
    arc: Arcade,
    *,
    game_id: str,
    game_anon: str,
    arm_label: str,
    planner_cls: type,
    max_steps: int = 400,
    wall_cap_sec: float = 60.0,
    seed: int = 0,
    loaded_tracker: set[str],
    local7b_client: Local7BValueSynthClient | None = None,
    synth_first_step: int = 40,
    synth_interval: int = 100,
) -> dict[str, Any]:
    if game_id in SEALED_HOLDOUT_2_IDS or game_id not in PROBE_3_GAME_IDS:
        raise RuntimeError(f"SEALED_HOLDOUT_OR_UNAPPROVED_GAME_BLOCKED: {game_id}")

    loaded_tracker.add(game_id)
    sc_id = arc.create_scorecard(tags=["r3_05_probe", arm_label])
    env = arc.make(game_id, seed=int(seed), scorecard_id=sc_id, save_recording=False)

    substrate = WorldModelSubstrate(seed=seed)
    planner = planner_cls(seed=seed)

    t_env_accum = 0.0
    t_llm_accum = 0.0
    t_seg = time.perf_counter()

    obs = env.reset()
    cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
    cur_scene = extract_scene_state(cur_grid, hud_mask=substrate.get_hud_mask())
    win_levels = int(getattr(obs, "win_levels", 0))
    init_avail = [int(a) for a in (getattr(obs, "available_actions", []) or [])]

    steps_used = 0
    resets_used = 0
    effective_steps = 0
    noop_steps = 0
    seen_hashes: set[str] = {cur_scene.state_hash}
    cur_lvl = int(getattr(obs, "levels_completed", 0))
    max_lvl = cur_lvl
    level_clear_steps: list[dict[str, Any]] = []
    wall_timed_out = False

    cur_level_start_scene = _summarize_scene_brief(cur_scene)
    cur_level_trace: list[dict[str, Any]] = []
    notable_events: list[dict[str, Any]] = []
    kind_counts: collections.Counter[str] = collections.Counter()

    # Local 7B synthesis state (Arm W3 only)
    synth_calls_game = 0
    last_synth_step = -999
    active_value_code = ""
    synth_events: list[dict[str, Any]] = []

    while steps_used < int(max_steps):
        t_env_accum += time.perf_counter() - t_seg
        t_seg = time.perf_counter()
        if t_env_accum >= float(wall_cap_sec):
            wall_timed_out = True
            break

        st_name = str(getattr(obs, "state", ""))
        if "WIN" in st_name and "NOT" not in st_name:
            break
        if "GAME_OVER" in st_name:
            obs = env.reset()
            cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
            cur_scene = extract_scene_state(cur_grid, hud_mask=substrate.get_hud_mask())
            seen_hashes.add(cur_scene.state_hash)
            resets_used += 1
            substrate.on_reset()
            planner.on_reset(was_game_over=True)
            continue

        avail = [int(a) for a in (getattr(obs, "available_actions", []) or init_avail or [1, 2, 3, 4])]

        # Trigger local 7B value-function synthesis (Arm W3 ONLY; excluded from env wall_cap_sec!)
        if local7b_client is not None and synth_calls_game < LOCAL_7B_MAX_CALLS_PER_GAME:
            due_initial = (synth_calls_game == 0 and steps_used >= synth_first_step)
            due_stagnant = (synth_calls_game >= 1 and (steps_used - last_synth_step) >= synth_interval)
            if due_initial or due_stagnant:
                t_env_accum += time.perf_counter() - t_seg
                prompt_7b = build_local7b_value_prompt(
                    game_anon, steps_used, cur_lvl, avail,
                    cur_level_start_scene, _summarize_scene_brief(cur_scene),
                    substrate.get_diagnostics(), notable_events or cur_level_trace,
                    prev_code=active_value_code,
                )
                srep = local7b_client.synthesize_value_fn(prompt_7b, game_anon=game_anon, step_idx=steps_used, seed=seed)
                t_llm_accum += float(srep.get("elapsed_sec", 0.0))
                synth_calls_game += 1
                last_synth_step = steps_used
                if srep.get("ok") and srep.get("fn") is not None:
                    planner.set_value_fn(srep["fn"])
                    active_value_code = str(srep.get("code", ""))
                synth_events.append({
                    "step": steps_used, "level": cur_lvl, "ok": bool(srep.get("ok")),
                    "error": srep.get("error", ""), "elapsed_sec": srep.get("elapsed_sec", 0.0),
                    "code_lines": len(str(srep.get("code", "")).splitlines()),
                })
                t_seg = time.perf_counter()

        obs_ctx = substrate.build_obs_ctx(cur_grid, avail, cur_scene)
        act_key, req_reset = planner.select_action(obs_ctx)
        if req_reset or act_key is None:
            obs = env.reset()
            cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
            cur_scene = extract_scene_state(cur_grid, hud_mask=substrate.get_hud_mask())
            seen_hashes.add(cur_scene.state_hash)
            resets_used += 1
            substrate.on_reset()
            planner.on_reset(was_game_over=False)
            continue

        a_id, ax, ay = act_key
        if avail and a_id not in avail:
            a_id = avail[0]
            act_key = (a_id, ax if a_id == 6 else None, ay if a_id == 6 else None)
        act_enum = GameAction.from_id(a_id)
        if act_enum.is_complex():
            xc = max(0, min(63, int(ax if ax is not None else 32)))
            yc = max(0, min(63, int(ay if ay is not None else 32)))
            act_data = {"x": xc, "y": yc}
        else:
            xc, yc = None, None
            act_data = {}

        prev_grid = cur_grid
        prev_scene = cur_scene
        prev_lvl = cur_lvl
        substrate.record_prediction(prev_grid, prev_scene, act_key)

        obs = env.step(act_enum, data=act_data)
        steps_used += 1
        cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
        hm_before = substrate.get_hud_mask()
        hm_px_before = int(np.sum(hm_before)) if hm_before is not None else 0
        cur_scene = extract_scene_state(cur_grid, hud_mask=hm_before)
        seen_hashes.add(cur_scene.state_hash)

        new_lvl = int(getattr(obs, "levels_completed", 0))
        new_st = str(getattr(obs, "state", ""))
        lvl_inc = new_lvl > prev_lvl
        is_go = "GAME_OVER" in new_st
        diff = analyze_transition_diff(prev_grid, cur_grid, prev_scene, cur_scene, hud_mask=hm_before)

        if diff.changed_cells > 0 or lvl_inc:
            effective_steps += 1
        else:
            noop_steps += 1
        kind_counts[diff.change_kind] += 1
        if is_go:
            kind_counts["game_over"] += 1

        diff_summary = substrate.observe_transition(prev_grid, prev_scene, act_key, cur_grid, cur_scene, diff, lvl_inc, is_go)
        hm_after = substrate.get_hud_mask()
        hm_px_after = int(np.sum(hm_after)) if hm_after is not None else 0
        if hm_px_after != hm_px_before:
            cur_scene = extract_scene_state(cur_grid, hud_mask=hm_after)
            seen_hashes.add(cur_scene.state_hash)

        next_avail = [int(a) for a in (getattr(obs, "available_actions", []) or avail)]
        next_ctx = substrate.build_obs_ctx(cur_grid, next_avail, cur_scene)
        planner.observe_transition(obs_ctx, act_key, next_ctx, diff_summary, lvl_inc, is_go)

        step_entry = {
            "step": steps_used, "level_before": prev_lvl, "action": a_id,
            "xy": [xc, yc] if xc is not None else None,
            "changed_cells": diff.changed_cells, "change_kind": diff.change_kind,
            "moved": len(diff.moved_objects), "recolored": len(diff.recolored_objects),
            "disappeared": len(diff.disappeared_objects), "appeared": len(diff.appeared_objects),
            "moved_sample": [[po.color, dy, dx] for po, _, dy, dx in diff.moved_objects[:2]],
            "recolored_sample": [[po.color, no.color, po.area] for po, no in diff.recolored_objects[:2]],
            "state_after": new_st, "levels_after": new_lvl,
        }
        cur_level_trace.append(step_entry)
        if len(cur_level_trace) > 30:
            cur_level_trace = cur_level_trace[:12] + cur_level_trace[-18:]
        if diff.changed_cells > 0 or is_go or lvl_inc:
            notable_events.append(step_entry)
            if len(notable_events) > 20:
                notable_events = notable_events[-20:]

        if lvl_inc:
            max_lvl = max(max_lvl, new_lvl)
            level_clear_steps.append({"level_cleared": new_lvl, "at_step": steps_used, "env_elapsed_sec": round(t_env_accum, 2)})
            cur_lvl = new_lvl
            substrate.on_new_level(cur_lvl)
            planner.on_new_level(cur_lvl)
            cur_level_start_scene = _summarize_scene_brief(cur_scene)
            cur_level_trace = []
            last_synth_step = steps_used - synth_interval  # Allow fresh level synthesis if budget remains
        else:
            cur_lvl = new_lvl

    t_env_accum += time.perf_counter() - t_seg
    sc = arc.close_scorecard(sc_id)
    sc_dict = json.loads(sc.model_dump_json()) if (sc is not None and hasattr(sc, "model_dump_json")) else {}
    env_sc = (sc_dict.get("environments") or [{}])[0]
    official_rhae = round(float(env_sc.get("score", 0.0)), 4)
    sc_levels = int(env_sc.get("levels_completed", max_lvl))
    levels_best = max(max_lvl, sc_levels)

    return {
        "game_id": game_id,
        "game_anon": game_anon,
        "arm": arm_label,
        "win_levels": win_levels,
        "available_actions": init_avail,
        "levels_completed": levels_best,
        "completion_rate": round(levels_best / max(1, win_levels), 4),
        "official_rhae_score": official_rhae,
        "steps_used": steps_used,
        "resets_used": resets_used,
        "unique_states_visited": len(seen_hashes),
        "effective_steps": effective_steps,
        "noop_steps": noop_steps,
        "effective_action_rate_pct": round(100.0 * effective_steps / max(1, steps_used), 2),
        "noop_rate_pct": round(100.0 * noop_steps / max(1, steps_used), 2),
        "env_elapsed_sec": round(t_env_accum, 2),
        "llm_infer_sec": round(t_llm_accum, 2),
        "total_elapsed_sec": round(t_env_accum + t_llm_accum, 2),
        "wall_timed_out": wall_timed_out,
        "final_state": str(getattr(obs, "state", "")),
        "level_clear_events": level_clear_steps,
        "transition_kind_counts": dict(kind_counts),
        "world_model_diagnostics": substrate.get_diagnostics(),
        "planner_stats": planner.get_planner_stats(),
        "local7b_synth_events": synth_events,
        "local7b_active_value_code": active_value_code,
        "scorecard_env": {
            "score": env_sc.get("score"),
            "levels_completed": env_sc.get("levels_completed"),
            "level_scores": env_sc.get("level_scores"),
        },
        "stalled_level_anatomy": {
            "stalled_at_level_idx": cur_lvl,
            "cleared_all": bool(levels_best >= win_levels and win_levels > 0),
            "start_scene": cur_level_start_scene,
            "final_scene": _summarize_scene_brief(cur_scene),
            "trace_sample": cur_level_trace[-14:],
        },
    }


def summarize_arm(arm_label: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tot_lvls = sum(int(r["levels_completed"]) for r in rows)
    tot_win = sum(int(r["win_levels"]) for r in rows)
    mean_rhae = round(sum(float(r["official_rhae_score"]) for r in rows) / max(1, len(rows)), 4)
    tot_steps = sum(int(r["steps_used"]) for r in rows)
    tot_noop = sum(int(r["noop_steps"]) for r in rows)
    tot_eff = sum(int(r["effective_steps"]) for r in rows)
    tot_env_s = round(sum(float(r["env_elapsed_sec"]) for r in rows), 2)
    tot_llm_s = round(sum(float(r.get("llm_infer_sec", 0.0)) for r in rows), 2)
    return {
        "arm_label": arm_label,
        "total_levels_completed": tot_lvls,
        "total_win_levels": tot_win,
        "games_with_clear": sum(1 for r in rows if int(r["levels_completed"]) >= 1),
        "mean_rhae_score": mean_rhae,
        "total_steps_used": tot_steps,
        "mean_effective_rate_pct": round(100.0 * tot_eff / max(1, tot_steps), 2),
        "mean_noop_rate_pct": round(100.0 * tot_noop / max(1, tot_steps), 2),
        "total_env_elapsed_sec": tot_env_s,
        "total_llm_infer_sec": tot_llm_s,
        "total_wall_sec": round(tot_env_s + tot_llm_s, 2),
    }


# ==============================================================================
# Arm H3 Ultra-Low-Frequency Outer Loop (<= 2 External Calls Hard Lock + Breaker)
# ==============================================================================


class OuterLoopCircuitBreaker(RuntimeError):
    pass


class OuterLoopClient:
    """Hard-capped (<= 2 calls) `agy` CLI Outer Loop with 2-consecutive-failure circuit breaker."""

    def __init__(self, *, max_calls: int = OUTER_MAX_CALLS, max_consec_fails: int = OUTER_MAX_CONSEC_FAILS, effort: str = OUTER_EFFORT) -> None:
        self.max_calls = int(max_calls)
        self.max_consec_fails = int(max_consec_fails)
        self.effort = str(effort)
        self.calls_used = 0
        self.consec_fails = 0
        self.circuit_breaker_tripped = False
        self.call_records: list[dict[str, Any]] = []
        self.emitted_prompts: list[dict[str, Any]] = []

    def _detect_fatal(self, txt: str) -> str:
        for pat in _QUOTA_OR_FATAL_PATTERNS:
            if re.search(pat, txt or "", flags=re.IGNORECASE):
                return f"fatal_pattern:{pat}"
        return ""

    def _parse_agy_json(self, raw_stdout: str) -> tuple[str, str, int | None, int | None, int | None, str]:
        s = (raw_stdout or "").strip()
        if not s:
            return "", "", None, None, None, "empty_stdout"
        try:
            obj = json.loads(s)
        except Exception:
            return s, f"agy(effort={self.effort})", None, None, None, ""
        if not isinstance(obj, dict):
            return s, f"agy(effort={self.effort})", None, None, None, ""
        status = str(obj.get("status") or "").strip().upper()
        model_rep = str(obj.get("model") or obj.get("modelVersion") or f"agy(effort={self.effort})")
        usage = obj.get("usage") or obj.get("usageMetadata") or obj.get("token_usage") or {}
        if not isinstance(usage, dict):
            usage = {}

        def _gi(*keys: str) -> int | None:
            for src in (usage, obj):
                for k in keys:
                    if src.get(k) is not None:
                        try:
                            return int(src[k])
                        except Exception:
                            pass
            return None

        in_t = _gi("input_tokens", "prompt_tokens", "promptTokenCount", "inputTokenCount")
        out_t = _gi("output_tokens", "completion_tokens", "candidatesTokenCount", "outputTokenCount")
        tot_t = _gi("total_tokens", "totalTokenCount") or ((in_t + out_t) if (in_t is not None and out_t is not None) else None)
        if status and status != "SUCCESS":
            return "", model_rep, in_t, out_t, tot_t, f"status_{status}:{str(obj.get('error') or '')[:160]}"
        for k in ("response", "result", "text", "output", "content", "message"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                return v, model_rep, in_t, out_t, tot_t, ""
        return "", model_rep, in_t, out_t, tot_t, f"empty_response_field(status={status})"

    def call_outer(self, prompt: str, *, tag: str) -> tuple[str, dict[str, Any]]:
        if self.circuit_breaker_tripped:
            raise OuterLoopCircuitBreaker("OUTER_CIRCUIT_BREAKER_TRIPPED")
        if self.calls_used >= self.max_calls:
            raise RuntimeError(f"OUTER_HARD_CAP_EXCEEDED: {self.calls_used} >= {self.max_calls}")

        leak = audit_prompt_zero_leak(prompt)
        if not leak["pass"]:
            raise RuntimeError(f"OUTER_PROMPT_LEAK_BLOCKED: {leak['violations']}")

        assert_external_call_allowed("agy", target=tag)
        exe = shutil.which("agy") or shutil.which("agy.cmd")
        if not exe:
            raise RuntimeError("External `agy` CLI not found in PATH")

        self.calls_used += 1
        call_idx = self.calls_used
        self.emitted_prompts.append({
            "call_idx": call_idx, "tag": tag,
            "sha12": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
            "chars": len(prompt), "prompt_audit": leak, "prompt_text": prompt,
        })

        sandbox_base = REPO_ROOT / ".sandbox_tmp"
        sandbox_base.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        raw_out, raw_err, rc, timed_out = "", "", -1, False
        with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_r3_05_agy_", ignore_cleanup_errors=True) as td:
            cmd = [
                exe, "--input-format", "text", "--output-format", "json",
                "--disable-slash-commands", "--print-timeout", f"{int(OUTER_TIMEOUT_SEC) - 20}s",
                "--effort", self.effort,
            ]
            proc = None
            try:
                proc = subprocess.Popen(
                    cmd, cwd=td, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace",
                )
                raw_out, raw_err = proc.communicate(input=prompt, timeout=OUTER_TIMEOUT_SEC)
                rc = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                if proc is not None:
                    try:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5)
                        else:
                            proc.kill()
                    except Exception:
                        pass

        elapsed = round(time.perf_counter() - t0, 2)
        if timed_out:
            rec = {"call_idx": call_idx, "tag": tag, "ok": False, "elapsed_sec": elapsed, "error": f"timeout_{OUTER_TIMEOUT_SEC}s", "input_tokens": None, "output_tokens": None, "total_tokens": None}
            self.call_records.append(rec)
            self.consec_fails += 1
            if self.consec_fails >= self.max_consec_fails:
                self.circuit_breaker_tripped = True
            return "", rec

        text, model_rep, in_t, out_t, tot_t, perr = self._parse_agy_json(raw_out)
        fatal = self._detect_fatal(raw_err) or self._detect_fatal(perr) or self._detect_fatal(text[:400] if len(text) < 400 else "")
        if perr or not text.strip():
            reason = fatal or perr or f"empty(rc={rc})"
            rec = {"call_idx": call_idx, "tag": tag, "ok": False, "model_reported": model_rep, "elapsed_sec": elapsed, "error": reason, "input_tokens": in_t, "output_tokens": out_t, "total_tokens": tot_t}
            self.call_records.append(rec)
            self.consec_fails += 1
            if self.consec_fails >= self.max_consec_fails:
                self.circuit_breaker_tripped = True
            return "", rec

        self.consec_fails = 0
        rec = {
            "call_idx": call_idx, "tag": tag, "ok": True, "model_reported": model_rep,
            "elapsed_sec": elapsed, "error": "", "prompt_chars": len(prompt), "response_chars": len(text),
            "input_tokens": in_t, "output_tokens": out_t, "total_tokens": tot_t,
        }
        self.call_records.append(rec)
        return text, rec


def build_outer_prompt_zero_hint(
    planner_code: str,
    anon_telemetry: Sequence[dict[str, Any]],
    prev_attempt_note: str = "",
) -> str:
    """Strictly anonymized (Game#1..#3), zero-game-ID, zero-solution-hint Outer Loop meta-prompt."""
    telem_json = json.dumps(list(anon_telemetry), ensure_ascii=False, indent=2)
    extra = f"\nPrevious evolution feedback:\n{prev_attempt_note}\n" if prev_attempt_note else ""
    return (
        "You are a meta-level autonomous algorithm engineer improving a 100% domain-agnostic, game-agnostic "
        "interactive 64x64 grid-world planner module (`ArcPlannerGenome`).\n"
        "IMPORTANT: Do NOT use any external tools, shell commands, or file reads.\n"
        "Respond with AT MOST 4 concise bullet points explaining your general algorithmic improvements, followed by "
        "ONE complete ```python ... ``` block containing the full replacement `ArcPlannerGenome` module.\n\n"
        "HARD CONSTRAINTS (mechanically audited via AST — ANY violation causes automatic rejection):\n"
        f"1. TOTAL FILE LENGTH MUST BE STRICTLY <= {PLANNER_V1_MAX_LINES} LINES (aim for 300-410 lines).\n"
        "2. 100% GAME-AGNOSTIC: NEVER reference any game ID, NEVER compare color variables to specific integer literals, "
        "NEVER include literal fixed `(x, y)` coordinate tuples or constant lookup tables of length >= 8.\n"
        "3. ALLOWED IMPORTS ONLY: `__future__`, `collections`, `math`, `random`, `typing`, `heapq`, `itertools`, `statistics`.\n"
        "4. NEVER use `eval`, `exec`, `open`, `getattr`, `setattr`, `os`, `sys`, `numpy`, or private attributes.\n"
        "5. EXACT INTERFACE CONTRACT: Keep class name `ArcPlannerGenome` with methods:\n"
        "   - `__init__(self, seed: int = 0)`\n"
        "   - `set_value_fn(self, fn)`\n"
        "   - `on_new_level(self, level_idx: int)`\n"
        "   - `on_reset(self, was_game_over: bool = False)`\n"
        "   - `select_action(self, obs_ctx: dict) -> tuple[ActionKey | None, bool]`\n"
        "   - `observe_transition(self, obs_ctx, action, next_ctx, diff_summary, level_increased, game_over)`\n"
        "   - `get_planner_stats(self) -> dict`\n"
        "   Set `genome_version = 'planner_v1'`.\n\n"
        "ANONYMIZED TELEMETRY FROM CURRENT `planner_v0` ON 3 UNKNOWN INTERACTIVE ENVIRONMENTS (400 steps each):\n"
        f"```json\n{telem_json}\n```\n"
        + extra +
        "\nCURRENT `planner_v0` FULL SOURCE CODE:\n"
        f"```python\n{planner_code.strip()}\n```\n\n"
        "Analyze the general structural bottlenecks shown in the telemetry (e.g., premature resets vs deep frontier search, "
        "handling multi-step reversible vs irreversible state spaces, macro length / termination, lethal/dead-end avoidance, "
        "action-space prioritization across discrete moves and object clicks, avoiding local cycles, and exploiting high-value "
        "structural transitions) and synthesize a cleaner, stronger, strictly <= 450-line `planner_v1`."
    )


def build_anonymized_telemetry(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        wm = r.get("world_model_diagnostics") or {}
        ind = wm.get("induced_rules") or {}
        ps = r.get("planner_stats") or {}
        out.append({
            "env_label": f"Game#{idx}",
            "win_levels": int(r["win_levels"]),
            "levels_completed": int(r["levels_completed"]),
            "official_rhae_score": float(r["official_rhae_score"]),
            "available_action_count": len(r.get("available_actions") or []),
            "has_click_action": 6 in (r.get("available_actions") or []),
            "steps_used": int(r["steps_used"]),
            "resets_used": int(r["resets_used"]),
            "unique_states_visited": int(r["unique_states_visited"]),
            "effective_action_rate_pct": float(r["effective_action_rate_pct"]),
            "noop_rate_pct": float(r["noop_rate_pct"]),
            "transition_kind_counts": r.get("transition_kind_counts") or {},
            "wm_pred_change_acc_pct": wm.get("pred_change_acc_pct"),
            "wm_pred_move_acc_pct": wm.get("pred_move_acc_pct"),
            "wm_pred_l2plus_acc_pct": wm.get("pred_level2plus_change_acc_pct"),
            "wm_induced_move_vector_count": len(ind.get("action_move_vectors") or {}),
            "wm_reactive_click_class_count": len(ind.get("reactive_click_classes") or []),
            "wm_non_reactive_click_class_count": len(ind.get("non_reactive_click_classes") or []),
            "planner_stats": ps,
            "stalled_start_n_objects": (r.get("stalled_level_anatomy") or {}).get("start_scene", {}).get("n_objects"),
            "stalled_final_n_objects": (r.get("stalled_level_anatomy") or {}).get("final_scene", {}).get("n_objects"),
        })
    return out


# ==============================================================================
# Main Stage R3-0.5 Runner
# ==============================================================================


def load_r3_0_w2_reference() -> dict[str, Any]:
    d = json.loads(REF_R3_0_JSON_PATH.read_text(encoding="utf-8"))
    s = (d.get("summary_by_arm") or {}).get("arm_w2") or {}
    per_game = {r["game_id"]: {"levels_completed": r["levels_completed"], "official_rhae_score": r["official_rhae_score"], "noop_rate_pct": r["noop_rate_pct"]} for r in (d.get("arms", {}).get("arm_w2") or [])}
    return {
        "source_file": "sandbox_outputs/rsi_r3/stage_r3_0_arc3_world_model_probe_seed0.json",
        "source_sha12": _sha12(REF_R3_0_JSON_PATH),
        "total_levels_completed": int(s.get("total_levels_completed", 0)),
        "mean_rhae_score": float(s.get("mean_rhae_score", 0.0)),
        "mean_noop_rate_pct": float(s.get("mean_noop_rate_pct", 0.0)),
        "total_wall_sec": float(s.get("total_wall_sec", 0.0)),
        "per_game": per_game,
    }


def run_stage_r3_05(
    *,
    max_steps: int = 400,
    wall_cap_sec: float = 60.0,
    seed: int = 0,
    smoke_only: bool = False,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    out_file = Path(out_path) if Path(out_path).is_absolute() else (REPO_ROOT / out_path)
    if out_file.name in IMMUTABLE_OUTPUT_NAMES:
        raise RuntimeError(f"IMMUTABLE_OUTPUT_OVERWRITE_BLOCKED: {out_file.name}")

    t_all0 = time.perf_counter()
    immut = verify_immutable_assets()
    if not immut["ok"]:
        raise RuntimeError(f"IMMUTABLE_ASSET_CHECK_FAILED: {immut['mismatches']}")

    v0_code = PLANNER_V0_PATH.read_text(encoding="utf-8")
    v0_sha12 = _sha12(PLANNER_V0_PATH)
    v0_ok, v0_smoke_rep, v0_cls = load_and_smoke_planner_genome(v0_code, max_lines=PLANNER_V0_MAX_LINES)
    if not v0_ok or v0_cls is None:
        raise RuntimeError(f"PLANNER_V0_AUDIT_OR_SMOKE_FAILED: {v0_smoke_rep}")

    hygiene_start = check_gpu_and_ollama_hygiene()
    if hygiene_start["ollama_ps_vram_mb"] > 0.0:
        raise RuntimeError(f"OLLAMA_RUNNING_FORBIDDEN: {hygiene_start}")

    arc = Arcade(environments_dir=str(ARC3_ENV_DIR), operation_mode=OperationMode.OFFLINE)
    loaded_game_ids: set[str] = set()

    print(f"=== Stage R3-0.5 Orthogonal 3-Way Probe ({'SMOKE' if smoke_only else 'FULL 3-ARM x 3-GAME'}) ===", flush=True)
    print(f"  planner_v0 SHA12={v0_sha12} lines={v0_smoke_rep['ast_audit']['line_count']}/{PLANNER_V0_MAX_LINES} (AST+Mock PASS)", flush=True)
    print(f"  Probe 3 Games={list(PROBE_3_GAME_IDS)} | Sealed Hold-out 2={list(SEALED_HOLDOUT_2_IDS)} (UNTOUCHED)", flush=True)

    # --------------------------------------------------------------------------
    # SMOKE-ONLY MODE (Rule 5 & 11 Fail-Fast Pre-Run Micro-Smoke)
    # --------------------------------------------------------------------------
    if smoke_only:
        with AirGapGuard():
            r_w2p = run_planner_on_game(
                arc, game_id=PROBE_3_GAME_IDS[0], game_anon="Game#1", arm_label="Arm W2+ (Smoke)",
                planner_cls=v0_cls, max_steps=min(30, max_steps), wall_cap_sec=20.0, seed=seed,
                loaded_tracker=loaded_game_ids,
            )
            with Local7BValueSynthClient(max_total_calls=1) as l7b:
                r_w3 = run_planner_on_game(
                    arc, game_id=PROBE_3_GAME_IDS[0], game_anon="Game#1", arm_label="Arm W3 (Smoke)",
                    planner_cls=v0_cls, max_steps=min(45, max_steps), wall_cap_sec=20.0, seed=seed,
                    loaded_tracker=loaded_game_ids, local7b_client=l7b, synth_first_step=25, synth_interval=100,
                )
                l7b_peak = l7b.peak_gpu_mb
                l7b_prompts = list(l7b.emitted_prompts)
                l7b_toks = list(l7b.output_token_counts)
                l7b_tps = round(l7b.total_gen_tokens / max(0.01, l7b.total_gen_sec), 2)
        time.sleep(1.0)
        hyg_after = check_gpu_and_ollama_hygiene()
        trunc_hit = any(t >= LOCAL_7B_MAX_NEW_TOKENS for t in l7b_toks)
        smoke_ok = (
            l7b_peak <= PEAK_GPU_LIMIT_MB
            and l7b_tps >= MIN_SMOKE_TOK_PER_SEC
            and not trunc_hit
            and hyg_after["python_gpu_procs"] == 0
            and hyg_after["ollama_ps_vram_mb"] == 0.0
            and bool(l7b_prompts and l7b_prompts[0].get("ast_pass"))
        )
        print(
            f"  [SMOKE RESULT] ok={smoke_ok} | W2+ uniq={r_w2p['unique_states_visited']} eff={r_w2p['effective_action_rate_pct']}% ({r_w2p['env_elapsed_sec']}s) "
            f"| W3 7B ast_pass={l7b_prompts[0].get('ast_pass') if l7b_prompts else False} tok={l7b_toks} tps={l7b_tps} peak_gpu={l7b_peak}MiB gpu_procs_after={hyg_after['python_gpu_procs']}",
            flush=True,
        )
        if not smoke_ok:
            raise RuntimeError(f"FAIL_FAST_MICRO_SMOKE_ABORT: peak={l7b_peak} tps={l7b_tps} trunc={trunc_hit} hyg={hyg_after} prompts={l7b_prompts}")
        return {"smoke_ok": True, "w2p": r_w2p, "w3": r_w3, "peak_gpu_mb": l7b_peak, "tps": l7b_tps, "hygiene_after": hyg_after}

    # --------------------------------------------------------------------------
    # ARM 1: Arm W2+ (`planner_v0`, CPU 0 yen, external_ai_calls == 0, AirGapGuard ON)
    # --------------------------------------------------------------------------
    print("\n--- [Arm W2+] Running `planner_v0` (CPU 0 yen, AirGapGuard ON) ---", flush=True)
    w2p_rows: list[dict[str, Any]] = []
    with AirGapGuard() as ag_w2p:
        for idx, gid in enumerate(PROBE_3_GAME_IDS, start=1):
            res = run_planner_on_game(
                arc, game_id=gid, game_anon=f"Game#{idx}", arm_label="Arm W2+ (planner_v0)",
                planner_cls=v0_cls, max_steps=max_steps, wall_cap_sec=wall_cap_sec, seed=seed,
                loaded_tracker=loaded_game_ids,
            )
            w2p_rows.append(res)
            ps = res["planner_stats"]
            print(
                f"  [Arm W2+] {gid}: lvls={res['levels_completed']}/{res['win_levels']} RHAE={res['official_rhae_score']:.4f} "
                f"| steps={res['steps_used']} resets={res['resets_used']} uniq={res['unique_states_visited']} "
                f"noop={res['noop_rate_pct']}% | macro={ps['total_macro_steps']} sel_mv={ps['total_select_move_chains']} "
                f"leth_av={ps['total_lethal_avoided']} | {res['env_elapsed_sec']}s",
                flush=True,
            )
    w2p_sum = summarize_arm("Arm W2+ (planner_v0)", w2p_rows)
    print(f"  => [Arm W2+ DONE in {round(time.perf_counter() - t_all0, 1)}s] lvls={w2p_sum['total_levels_completed']} meanRHAE={w2p_sum['mean_rhae_score']:.4f} noop={w2p_sum['mean_noop_rate_pct']}%", flush=True)

    # --------------------------------------------------------------------------
    # ARM 2: Arm W3 (`planner_v0` + Local 7B Value-Fn <= 12 calls, external_ai_calls == 0)
    # --------------------------------------------------------------------------
    print("\n--- [Arm W3] Running `planner_v0` + Local 7B Value-Fn (<= 4/game, <= 12 total, AirGapGuard ON) ---", flush=True)
    w3_rows: list[dict[str, Any]] = []
    with AirGapGuard() as ag_w3, Local7BValueSynthClient(max_total_calls=LOCAL_7B_TOTAL_MAX_CALLS) as l7b:
        for idx, gid in enumerate(PROBE_3_GAME_IDS, start=1):
            res = run_planner_on_game(
                arc, game_id=gid, game_anon=f"Game#{idx}", arm_label="Arm W3 (planner_v0+Local7B)",
                planner_cls=v0_cls, max_steps=max_steps, wall_cap_sec=wall_cap_sec, seed=seed,
                loaded_tracker=loaded_game_ids, local7b_client=l7b, synth_first_step=40, synth_interval=100,
            )
            w3_rows.append(res)
            n_ok = sum(1 for e in res["local7b_synth_events"] if e["ok"])
            print(
                f"  [Arm W3 ] {gid}: lvls={res['levels_completed']}/{res['win_levels']} RHAE={res['official_rhae_score']:.4f} "
                f"| steps={res['steps_used']} resets={res['resets_used']} noop={res['noop_rate_pct']}% "
                f"| 7B_calls={len(res['local7b_synth_events'])} (ast_ok={n_ok}) | env={res['env_elapsed_sec']}s llm={res['llm_infer_sec']}s",
                flush=True,
            )
        w3_peak_gpu = l7b.peak_gpu_mb
        w3_prompts = list(l7b.emitted_prompts)
        w3_total_calls = l7b.calls_used
        w3_toks = list(l7b.output_token_counts)
        w3_tps = round(l7b.total_gen_tokens / max(0.01, l7b.total_gen_sec), 2)
    time.sleep(1.0)
    hygiene_after_w3 = check_gpu_and_ollama_hygiene()
    w3_sum = summarize_arm("Arm W3 (planner_v0+Local7B)", w3_rows)
    print(
        f"  => [Arm W3 DONE in {round(time.perf_counter() - t_all0, 1)}s] lvls={w3_sum['total_levels_completed']} meanRHAE={w3_sum['mean_rhae_score']:.4f} "
        f"| 7B_calls={w3_total_calls} tps={w3_tps} peakGPU={w3_peak_gpu}MiB gpu_procs_after={hygiene_after_w3['python_gpu_procs']}",
        flush=True,
    )

    # --------------------------------------------------------------------------
    # ARM 3: Arm H3 (Outer Loop <= 2 calls `planner_v0 -> planner_v1`, Wall-7 <= 450 lines AST cap)
    # --------------------------------------------------------------------------
    print("\n--- [Arm H3] Outer Loop `planner_v0 -> planner_v1` (<= 2 calls hard cap, Wall-7 <= 450 lines AST) ---", flush=True)
    outer = OuterLoopClient(max_calls=OUTER_MAX_CALLS, max_consec_fails=OUTER_MAX_CONSEC_FAILS, effort=OUTER_EFFORT)
    w2p_anon_telem = build_anonymized_telemetry(w2p_rows)

    best_v1_code: str = ""
    best_v1_audit: dict[str, Any] = {}
    best_h3_rows: list[dict[str, Any]] = []
    best_h3_sum: dict[str, Any] | None = None
    outer_attempts: list[dict[str, Any]] = []
    prev_note = ""
    cur_parent_code = v0_code
    cur_telem = w2p_anon_telem

    for attempt_idx in range(1, OUTER_MAX_CALLS + 1):
        if outer.circuit_breaker_tripped:
            break
        prompt_out = build_outer_prompt_zero_hint(cur_parent_code, cur_telem, prev_attempt_note=prev_note)
        raw_resp, call_rec = outer.call_outer(prompt_out, tag=f"r3_05_outer_attempt_{attempt_idx}")
        if not call_rec["ok"]:
            outer_attempts.append({"attempt": attempt_idx, "call_record": call_rec, "accepted": False, "reason": call_rec["error"]})
            prev_note = f"Attempt {attempt_idx} failed transport/parse ({call_rec['error']})."
            continue

        cand_code = extract_python_block(raw_resp)
        ok_cand, cand_rep, cand_cls = load_and_smoke_planner_genome(cand_code, max_lines=PLANNER_V1_MAX_LINES)
        if not ok_cand or cand_cls is None:
            print(f"  [Outer Attempt {attempt_idx} REJECTED] {cand_rep.get('error')}", flush=True)
            outer_attempts.append({
                "attempt": attempt_idx, "call_record": call_rec, "accepted": False,
                "reason": cand_rep.get("error"), "audit_report": cand_rep,
                "candidate_sha12": hashlib.sha256(cand_code.encode("utf-8")).hexdigest()[:12],
            })
            prev_note = f"Attempt {attempt_idx} was rejected by AST/LineCap/MockSmoke: {cand_rep.get('error')}. Fix strictly within <= {PLANNER_V1_MAX_LINES} lines and 100% game-agnostic rules."
            continue

        print(
            f"  [Outer Attempt {attempt_idx} ACCEPTED] lines={cand_rep['ast_audit']['line_count']}/{PLANNER_V1_MAX_LINES} "
            f"(AST+Mock PASS in {cand_rep['mock_smoke_ms']}ms) -> Evaluating on 3 Probe Games (CPU 0 yen)...",
            flush=True,
        )
        cand_rows: list[dict[str, Any]] = []
        with AirGapGuard():
            for idx, gid in enumerate(PROBE_3_GAME_IDS, start=1):
                res = run_planner_on_game(
                    arc, game_id=gid, game_anon=f"Game#{idx}", arm_label=f"Arm H3 (planner_v1_a{attempt_idx})",
                    planner_cls=cand_cls, max_steps=max_steps, wall_cap_sec=wall_cap_sec, seed=seed,
                    loaded_tracker=loaded_game_ids,
                )
                cand_rows.append(res)
                print(
                    f"  [Arm H3 a{attempt_idx}] {gid}: lvls={res['levels_completed']}/{res['win_levels']} RHAE={res['official_rhae_score']:.4f} "
                    f"| steps={res['steps_used']} resets={res['resets_used']} noop={res['noop_rate_pct']}% | {res['env_elapsed_sec']}s",
                    flush=True,
                )
        cand_sum = summarize_arm(f"Arm H3 (planner_v1_a{attempt_idx})", cand_rows)
        outer_attempts.append({
            "attempt": attempt_idx, "call_record": call_rec, "accepted": True,
            "audit_report": cand_rep,
            "candidate_sha12": hashlib.sha256(cand_code.encode("utf-8")).hexdigest()[:12],
            "eval_summary": cand_sum,
        })

        # Keep best valid planner_v1 by (levels_completed, mean_rhae, -noop_rate)
        cand_key = (cand_sum["total_levels_completed"], cand_sum["mean_rhae_score"], -cand_sum["mean_noop_rate_pct"])
        best_key = (best_h3_sum["total_levels_completed"], best_h3_sum["mean_rhae_score"], -best_h3_sum["mean_noop_rate_pct"]) if best_h3_sum else (-1, -1.0, -999.0)
        if cand_key > best_key:
            best_v1_code = cand_code
            best_v1_audit = cand_rep
            best_h3_rows = cand_rows
            best_h3_sum = cand_sum

        # Stop early after Attempt 1 if gate is already decisively passed!
        if cand_sum["total_levels_completed"] >= 3 and cand_sum["mean_rhae_score"] > AGY_REF_ALL3_RHAE:
            break
        # Otherwise feed Attempt 1's anonymized telemetry into Attempt 2 for 1 refinement step
        cur_parent_code = best_v1_code
        cur_telem = build_anonymized_telemetry(best_h3_rows)
        prev_note = (
            f"Attempt {attempt_idx} achieved total_levels={cand_sum['total_levels_completed']} mean_rhae={cand_sum['mean_rhae_score']:.4f} "
            f"noop={cand_sum['mean_noop_rate_pct']}% (baseline planner_v0 had total_levels={w2p_sum['total_levels_completed']} mean_rhae={w2p_sum['mean_rhae_score']:.4f}). "
            f"Perform ONE targeted algorithmic upgrade while staying strictly <= {PLANNER_V1_MAX_LINES} lines and 100% game-agnostic."
        )

    # Fallback if both outer attempts failed (preserve clean schema)
    h3_promoted = bool(best_v1_code and best_h3_sum is not None)
    if not h3_promoted:
        best_v1_code = v0_code
        best_v1_audit = v0_smoke_rep
        best_h3_rows = w2p_rows
        best_h3_sum = dict(w2p_sum, arm_label="Arm H3 (fallback_v0)")
    else:
        best_h3_sum = dict(best_h3_sum, arm_label="Arm H3 (planner_v1)")

    v1_sha12 = hashlib.sha256(best_v1_code.encode("utf-8")).hexdigest()[:12]
    diff_lines = list(
        difflib.unified_diff(
            v0_code.splitlines(), best_v1_code.splitlines(),
            fromfile="planner_v0.py", tofile="planner_v1.py", lineterm="",
        )
    )

    # Final hygiene & prompt zero-leak mechanical verification across 100% of prompts
    hygiene_end = check_gpu_and_ollama_hygiene()
    all_prompt_audits = [p["prompt_audit"]["pass"] for p in w3_prompts] + [p["prompt_audit"]["pass"] for p in outer.emitted_prompts]
    all_prompts_clean = all(all_prompt_audits)
    holdout2_touched = any(g in SEALED_HOLDOUT_2_IDS for g in loaded_game_ids)

    ref_w2 = load_r3_0_w2_reference()
    candidates_for_gate = [
        ("Arm W2+", w2p_sum),
        ("Arm W3", w3_sum),
        ("Arm H3", best_h3_sum),
    ]
    winner_name, winner_sum = max(
        candidates_for_gate,
        key=lambda kv: (kv[1]["total_levels_completed"], kv[1]["mean_rhae_score"], -kv[1]["mean_noop_rate_pct"]),
    )
    gate_levels_ge_3 = int(winner_sum["total_levels_completed"]) >= 3
    gate_beats_agy = float(winner_sum["mean_rhae_score"]) > AGY_REF_ALL3_RHAE
    hygiene_ok = (
        immut["ok"]
        and not holdout2_touched
        and all_prompts_clean
        and outer.calls_used <= OUTER_MAX_CALLS
        and w3_total_calls <= LOCAL_7B_TOTAL_MAX_CALLS
        and w3_peak_gpu <= PEAK_GPU_LIMIT_MB
        and hygiene_end["python_gpu_procs"] == 0
        and hygiene_end["ollama_ps_vram_mb"] == 0.0
        and bool(best_v1_audit.get("ast_audit", {}).get("pass"))
    )

    payload = {
        "stage": "R3-0.5_ARC3_3WAY_ORTHOGONAL_PROBE",
        "rfc_version": "RFC_R3_0_ARC3_WORLD_MODEL_RSI_v1.1",
        "seed": int(seed),
        "max_steps_per_game": int(max_steps),
        "wall_cap_sec_per_game": float(wall_cap_sec),
        "probe_3_games": list(PROBE_3_GAME_IDS),
        "sealed_holdout_2_games": list(SEALED_HOLDOUT_2_IDS),
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "invariants": {
            "immutable_assets": immut,
            "arc3_holdout2_touched": holdout2_touched,
            "loaded_game_ids": sorted(loaded_game_ids),
            "r2f_holdout_touched": False,
            "arm_w2plus_external_ai_calls": 0,
            "arm_w3_external_ai_calls": 0,
            "arm_h3_outer_api_calls": outer.calls_used,
            "outer_max_calls_cap": OUTER_MAX_CALLS,
            "outer_circuit_breaker_tripped": outer.circuit_breaker_tripped,
            "arm_w3_local7b_calls": w3_total_calls,
            "arm_w3_local7b_cap": LOCAL_7B_TOTAL_MAX_CALLS,
            "arm_w3_peak_gpu_mb": round(w3_peak_gpu, 1),
            "arm_w3_tokens_per_sec": w3_tps,
            "arm_w3_output_token_counts": w3_toks,
            "all_prompts_zero_leak_pass": all_prompts_clean,
            "total_prompts_audited": len(all_prompt_audits),
            "hygiene_start": hygiene_start,
            "hygiene_after_w3": hygiene_after_w3,
            "hygiene_end": hygiene_end,
        },
        "planner_genomes": {
            "planner_v0": {
                "sha12": v0_sha12,
                "line_count": v0_smoke_rep["ast_audit"]["line_count"],
                "max_lines": PLANNER_V0_MAX_LINES,
                "audit_report": v0_smoke_rep,
                "source_code": v0_code,
            },
            "planner_v1": {
                "promoted": h3_promoted,
                "sha12": v1_sha12,
                "line_count": best_v1_audit["ast_audit"]["line_count"],
                "max_lines": PLANNER_V1_MAX_LINES,
                "audit_report": best_v1_audit,
                "source_code": best_v1_code,
            },
            "unified_diff_lines_count": len(diff_lines),
            "unified_diff": "\n".join(diff_lines),
        },
        "reference_arm_w2_stage_r3_0": ref_w2,
        "summary_by_arm": {
            "arm_w2_ref": {
                "arm_label": "Arm W2 (R3-0 ref)",
                "total_levels_completed": ref_w2["total_levels_completed"],
                "mean_rhae_score": ref_w2["mean_rhae_score"],
                "mean_noop_rate_pct": ref_w2["mean_noop_rate_pct"],
                "total_wall_sec": ref_w2["total_wall_sec"],
            },
            "arm_w2_plus": w2p_sum,
            "arm_w3": w3_sum,
            "arm_h3": best_h3_sum,
        },
        "orthogonal_causal_deltas": {
            "w2plus_minus_w2_levels": int(w2p_sum["total_levels_completed"]) - int(ref_w2["total_levels_completed"]),
            "w2plus_minus_w2_rhae": round(float(w2p_sum["mean_rhae_score"]) - float(ref_w2["mean_rhae_score"]), 4),
            "w3_minus_w2plus_levels": int(w3_sum["total_levels_completed"]) - int(w2p_sum["total_levels_completed"]),
            "w3_minus_w2plus_rhae": round(float(w3_sum["mean_rhae_score"]) - float(w2p_sum["mean_rhae_score"]), 4),
            "h3_minus_w2plus_levels": int(best_h3_sum["total_levels_completed"]) - int(w2p_sum["total_levels_completed"]),
            "h3_minus_w2plus_rhae": round(float(best_h3_sum["mean_rhae_score"]) - float(w2p_sum["mean_rhae_score"]), 4),
        },
        "arms": {
            "arm_w2_plus": w2p_rows,
            "arm_w3": w3_rows,
            "arm_h3": best_h3_rows,
        },
        "outer_loop_log": {
            "calls_used": outer.calls_used,
            "circuit_breaker_tripped": outer.circuit_breaker_tripped,
            "attempts": outer_attempts,
            "call_records": outer.call_records,
            "emitted_prompts": outer.emitted_prompts,
        },
        "local7b_value_synth_log": {
            "model_name": LOCAL_7B_MODEL,
            "calls_used": w3_total_calls,
            "peak_gpu_mb": round(w3_peak_gpu, 1),
            "tokens_per_sec": w3_tps,
            "emitted_prompts": w3_prompts,
        },
        "go_nogo_judgment": {
            "stage_r3_05_pass": bool(hygiene_ok and gate_levels_ge_3 and gate_beats_agy),
            "hygiene_and_anti_cheat_ok": hygiene_ok,
            "winner_arm": winner_name,
            "winner_levels": int(winner_sum["total_levels_completed"]),
            "winner_mean_rhae": float(winner_sum["mean_rhae_score"]),
            "agy_ref_all3_mean_rhae": AGY_REF_ALL3_RHAE,
            "agy_ref_train2_mean_rhae": AGY_REF_TRAIN2_RHAE,
            "gate_levels_ge_3": gate_levels_ge_3,
            "gate_beats_agy_all3": gate_beats_agy,
        },
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_sha12 = _sha12(out_file)
    g = payload["go_nogo_judgment"]
    print(
        f"\n=== Stage R3-0.5 COMPLETE in {payload['total_wall_sec']}s | PASS={g['stage_r3_05_pass']} | "
        f"Levels: W2ref={ref_w2['total_levels_completed']} W2+={w2p_sum['total_levels_completed']} W3={w3_sum['total_levels_completed']} H3={best_h3_sum['total_levels_completed']} | "
        f"MeanRHAE: W2ref={ref_w2['mean_rhae_score']:.4f} W2+={w2p_sum['mean_rhae_score']:.4f} W3={w3_sum['mean_rhae_score']:.4f} H3={best_h3_sum['mean_rhae_score']:.4f} (agyRef3={AGY_REF_ALL3_RHAE}) | "
        f"OuterCalls={outer.calls_used}/2 7BCalls={w3_total_calls}/12 PeakGPU={w3_peak_gpu:.1f}MiB GPUProcsEnd={hygiene_end['python_gpu_procs']} | "
        f"Output={out_file} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage R3-0.5 Orthogonal 3-Way ARC-AGI-3 Planner Genome Probe")
    ap.add_argument("--gpu-worker", action="store_true", help="Internal isolated local 7B GPU subprocess mode")
    ap.add_argument("--model", type=str, default=LOCAL_7B_MODEL)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--wall-cap", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = ap.parse_args()
    if args.gpu_worker:
        _r3_gpu_worker_loop(args.model)
        return
    run_stage_r3_05(
        max_steps=args.max_steps,
        wall_cap_sec=args.wall_cap,
        seed=args.seed,
        smoke_only=args.smoke_only,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
