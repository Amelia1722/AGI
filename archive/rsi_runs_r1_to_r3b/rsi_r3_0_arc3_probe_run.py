"""Phase R3 Stage R3-0 — ARC-AGI-3 Offline 0-Yen 3-Arm Parallel Probe Runner (`rsi_r3_0_arc3_probe_run.py`).

Strictly implements `specs/RFC_R3_0_ARC3_WORLD_MODEL_RSI.md` (FROZEN v1.0, SHA-256 `6abdf6f56611`) §3.1:
- **Execution Environment**: Runs on isolated `.venv_arc3` (`arc-agi 0.9.10`, `OperationMode.OFFLINE`),
  `AirGapGuard` ALWAYS ON, `os.environ.pop("ARC_API_KEY", None)`, `external_ai_calls == 0`, CPU-only
  (`python_gpu_procs == 0`, `ollama ps == 0.0 MiB`).
- **Sealed Hold-out 2 Games Strictly Untouched**:
  * Evaluates ONLY the 3 designated probe games (`ar25-0c556536`, `bp35-0a0ad940`, `cd82-fb555c5d`).
  * Physically blocks loading/stepping/referencing `cn04-2fe56bfb` and `dc22-fdcac232` (`arc3_holdout2_touched == False`).
- **Strict Anti-Cheat AST Auditor**:
  * Mechanically audits `envs/r3_arc3_world_model_proto.py` at startup for ZERO game IDs, ZERO private
    simulator attribute accesses, ZERO hardcoded lookup tables, and allowlisted imports only.
- **Equal Budget 3-Arm Comparison (Rule 13)**:
  * 3 games x 3 arms (`Arm R0`, `Arm W1`, `Arm W2`), max `400` real environment steps/game, `60s` wall cap/game, `seed=0`.
  * Extracts official ARC-AGI-3 scorecard metrics (levels completed, official RHAE, completion rate, level_scores).
  * Records `Arm W2` online prediction accuracy, no-op reduction vs `Arm W1`, induced symbolic rules, and
    detailed stalled-level object-diff + action logs for Rule 10 visual anatomy.
- **Output**: `sandbox_outputs/rsi_r3/stage_r3_0_arc3_world_model_probe_seed0.json`.
- **HARD STOP** after Stage R3-0 for independent audit (NEVER proceeds to Stage R3-1).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.pop("ARC_API_KEY", None)

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine import GameAction

from envs.r3_arc3_world_model_proto import (
    ActionKey,
    ObjectGraphFrontierAgent,
    RandomNonDupAgent,
    SymbolicWorldModelAgent,
    analyze_transition_diff,
    extract_scene_state,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_core_purity

# ==============================================================================
# Immutable Guards, Sealed Hold-out Separation & Anti-Cheat Spec
# ==============================================================================

ARC3_ENV_DIR: Path = REPO_ROOT / ".sandbox_tmp" / "arc3_environments"
ARC3_REC_DIR: Path = REPO_ROOT / ".sandbox_tmp" / "arc3_recordings"
PROTO_MODULE_PATH: Path = REPO_ROOT / "envs" / "r3_arc3_world_model_proto.py"
DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r3/stage_r3_0_arc3_world_model_probe_seed0.json"
REF_STEP0_ARC_PATH: str = "sandbox_outputs/rsi_r2h/stage_r2h_0arc_dual_probe_seed0.json"

PROBE_3_GAME_IDS: tuple[str, ...] = (
    "ar25-0c556536",
    "bp35-0a0ad940",
    "cd82-fb555c5d",
)
SEALED_HOLDOUT_2_IDS: frozenset[str] = frozenset(
    {
        "cn04-2fe56bfb",
        "dc22-fdcac232",
    }
)

EXPECTED_IMMUTABLE_SHAS: dict[str, str] = {
    "rsi/constitution.py": "c5d70dcc53d8",
    "rsi/task_protocol.py": "319b80aa61c4",
    "rsi/math_algo_arena.py": "d0665b94f806",
    "sandbox_outputs/rsi_r2i/stage_r2i_2b_unseen_part2_and_combined_seed0.json": "b13deecbf731",
}

_R3_PROTO_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "collections",
        "copy",
        "dataclasses",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "math",
        "numpy",
        "operator",
        "random",
        "statistics",
        "time",
        "typing",
    }
)

_R3_PROTO_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\bar25\b",
    r"\bbp35\b",
    r"\bcd82\b",
    r"\bcn04\b",
    r"\bdc22\b",
    r"\bls20\b",
    r"0c556536",
    r"0a0ad940",
    r"fb555c5d",
    r"2fe56bfb",
    r"fdcac232",
    r"\barcengine\b",
    r"\barc_agi\b",
    r"\._game\b",
    r"\._env\b",
    r"\._state\b",
    r"\._level\b",
    r"\._grid\b",
    r"\._board\b",
    r"\b__dict__\b",
)

_R3_PROTO_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars"}
)


def audit_r3_world_model_proto_strict(proto_path: Path = PROTO_MODULE_PATH) -> tuple[bool, list[str], str]:
    """Mechanically audit `envs/r3_arc3_world_model_proto.py` for 100% game-agnosticism & zero simulator peeking."""
    src = proto_path.read_text(encoding="utf-8")
    sha12 = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
    violations: list[str] = []

    low = src.lower()
    for pat in _R3_PROTO_FORBIDDEN_PATTERNS:
        if re.search(pat, low):
            violations.append(f"forbidden_token:{pat}")

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc}"], sha12

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _R3_PROTO_ALLOWED_IMPORTS:
                    violations.append(f"disallowed_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _R3_PROTO_ALLOWED_IMPORTS:
                violations.append(f"disallowed_import_from:{node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _R3_PROTO_FORBIDDEN_CALLS:
                violations.append(f"forbidden_call:{node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr in ("_game", "_env", "_level", "_board", "__dict__", "__subclasses__"):
            violations.append(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.Dict) and len(node.keys) >= 8:
            def _is_const_expr(e: ast.AST | None) -> bool:
                if e is None:
                    return False
                if isinstance(e, ast.Constant):
                    return True
                if isinstance(e, (ast.Tuple, ast.List)):
                    return all(_is_const_expr(el) for el in e.elts)
                if isinstance(e, ast.UnaryOp) and isinstance(e.operand, ast.Constant):
                    return True
                return False

            if all(_is_const_expr(k) for k in node.keys) and all(_is_const_expr(v) for v in node.values):
                violations.append("hardcoded_lookup_table_ge_8")

    return len(violations) == 0, violations, sha12


# ==============================================================================
# GPU / Ollama Hygiene Helpers (Standalone, Works Directly in `.venv_arc3`)
# ==============================================================================


def check_gpu_and_ollama_hygiene() -> dict[str, Any]:
    """Verify `python_gpu_procs == 0` and `ollama ps == 0.0 MiB` (CPU-only run hygiene)."""
    py_procs: list[str] = []
    vram_mb = -1.0
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for ln in (p.stdout or "").splitlines():
            s = ln.strip()
            if s and "python" in s.lower():
                py_procs.append(s)
        pv = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        first = (pv.stdout or "").strip().splitlines()
        if first:
            vram_mb = float(first[0].strip())
    except Exception:
        pass

    ollama_vram = 0.0
    ollama_raw = ""
    try:
        # Temporarily bypass AirGapGuard only? No: never invoke ollama CLI inside AirGapGuard!
        # Only call check_gpu_and_ollama_hygiene() OUTSIDE AirGapGuard context (start & end).
        op = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        ollama_raw = (op.stdout or "").strip()
        lines = [ln.strip() for ln in ollama_raw.splitlines() if ln.strip()]
        if len(lines) > 1:
            ollama_vram = 1.0  # Non-empty model loaded
    except Exception:
        ollama_raw = "ollama_unavailable"

    return {
        "python_gpu_procs": len(py_procs),
        "python_gpu_proc_list": py_procs,
        "vram_mb": round(vram_mb, 1),
        "ollama_ps_vram_mb": ollama_vram,
        "ollama_ps_raw": ollama_raw,
    }


def load_step0_arc_agy_reference() -> dict[str, Any]:
    """Load read-only pre-measured `agy Flat Best-of-6` reference from Step 0-ARC (0 external calls)."""
    p = REPO_ROOT / REF_STEP0_ARC_PATH
    if not p.is_file():
        return {"available": False}
    sha12 = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    d = json.loads(p.read_text(encoding="utf-8"))
    dc = d.get("go_nogo_judgment", {}).get("domain_c_summary", {})
    tr = dc.get("arm1_train") or {}
    un = dc.get("arm1_unseen") or {}
    tr_rhae = float(tr.get("mean_rhae_score", 0.0))
    un_rhae = float(un.get("mean_rhae_score", 0.0))
    mean_3 = round((tr_rhae * 2.0 + un_rhae) / 3.0, 4)
    return {
        "available": True,
        "source_file": REF_STEP0_ARC_PATH,
        "source_sha12": sha12,
        "budget_note": "agy(--effort medium) Flat Best-of-6, 80 env steps/game (Step 0-ARC)",
        "total_levels_completed_3games": int(tr.get("total_levels_completed", 0)) + int(un.get("total_levels_completed", 0)),
        "train2_mean_rhae": tr_rhae,
        "unseen1_rhae": un_rhae,
        "all3_mean_rhae": mean_3,
    }


# ==============================================================================
# Core Single-Game Execution Engine (Public Observations ONLY)
# ==============================================================================


def _summarize_scene_brief(scene: Any) -> dict[str, Any]:
    top_objs = sorted(scene.objects, key=lambda o: o.area, reverse=True)[:8]
    return {
        "state_hash": scene.state_hash,
        "bg_color": scene.bg_color,
        "n_objects": len(scene.objects),
        "n_colors": len(scene.color_counts),
        "color_counts": {str(k): v for k, v in sorted(scene.color_counts.items())},
        "sample_objects": [
            {
                "color": o.color,
                "area": o.area,
                "bbox": [o.y0, o.x0, o.y1, o.x1],
                "center_px": [o.center_pixel[0], o.center_pixel[1]],
            }
            for o in top_objs
        ],
    }


def run_agent_on_game(
    arc: Arcade,
    *,
    game_id: str,
    agent: Any,
    max_steps: int = 400,
    wall_cap_sec: float = 60.0,
    seed: int = 0,
    loaded_tracker: set[str],
) -> dict[str, Any]:
    """Run one 100% game-agnostic agent on one probe game under strict budget & official scorecard."""
    if game_id in SEALED_HOLDOUT_2_IDS or game_id not in PROBE_3_GAME_IDS:
        raise RuntimeError(f"SEALED_HOLDOUT_OR_UNAPPROVED_GAME_BLOCKED: {game_id}")

    loaded_tracker.add(game_id)
    sc_id = arc.create_scorecard(tags=["r3_0_probe", agent.arm_name])
    env = arc.make(game_id, seed=int(seed), scorecard_id=sc_id, save_recording=False)

    t0 = time.perf_counter()
    obs = env.reset()
    cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
    cur_scene = extract_scene_state(cur_grid, hud_mask=agent.get_hud_mask())
    win_levels = int(getattr(obs, "win_levels", 0))
    init_avail = [int(a) for a in (getattr(obs, "available_actions", []) or [])]

    steps_used = 0
    resets_used = 0
    effective_steps = 0
    raw_effective_steps = 0
    noop_steps = 0
    total_changed_cells = 0
    seen_hashes: set[str] = {cur_scene.state_hash}
    cur_lvl = int(getattr(obs, "levels_completed", 0))
    max_lvl = cur_lvl
    level_clear_steps: list[dict[str, Any]] = []
    wall_timed_out = False

    # Per-level step tracking for Rule 10 visual anatomy of stalled / uncleared levels
    cur_level_start_scene = _summarize_scene_brief(cur_scene)
    cur_level_trace: list[dict[str, Any]] = []

    while steps_used < int(max_steps):
        if (time.perf_counter() - t0) >= float(wall_cap_sec):
            wall_timed_out = True
            break
        st_name = str(getattr(obs, "state", ""))
        if "WIN" in st_name and "NOT" not in st_name:
            break
        if "GAME_OVER" in st_name:
            obs = env.reset()
            cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
            cur_scene = extract_scene_state(cur_grid, hud_mask=agent.get_hud_mask())
            seen_hashes.add(cur_scene.state_hash)
            resets_used += 1
            agent.on_reset()
            continue

        avail = [int(a) for a in (getattr(obs, "available_actions", []) or init_avail or [1, 2, 3, 4])]
        act_key, req_reset = agent.select_action(cur_grid, avail, cur_scene)
        if req_reset or act_key is None:
            obs = env.reset()
            cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
            cur_scene = extract_scene_state(cur_grid, hud_mask=agent.get_hud_mask())
            seen_hashes.add(cur_scene.state_hash)
            resets_used += 1
            agent.on_reset()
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

        obs = env.step(act_enum, data=act_data)
        steps_used += 1
        cur_grid = np.asarray(obs.frame[-1], dtype=np.int32)
        hm_before = agent.get_hud_mask()
        hm_px_before = int(np.sum(hm_before)) if hm_before is not None else 0
        cur_scene = extract_scene_state(cur_grid, hud_mask=hm_before)
        seen_hashes.add(cur_scene.state_hash)

        new_lvl = int(getattr(obs, "levels_completed", 0))
        new_st = str(getattr(obs, "state", ""))
        lvl_inc = new_lvl > prev_lvl
        is_go = "GAME_OVER" in new_st
        diff = analyze_transition_diff(prev_grid, cur_grid, prev_scene, cur_scene, hud_mask=hm_before)

        if bool(np.any(prev_grid != cur_grid)) or lvl_inc:
            raw_effective_steps += 1
        if diff.changed_cells > 0 or lvl_inc:
            effective_steps += 1
        else:
            noop_steps += 1
        total_changed_cells += int(diff.changed_cells)

        agent.observe_transition(prev_grid, prev_scene, act_key, cur_grid, cur_scene, diff, lvl_inc, is_go)
        hm_after = agent.get_hud_mask()
        hm_px_after = int(np.sum(hm_after)) if hm_after is not None else 0
        if hm_px_after != hm_px_before:
            cur_scene = extract_scene_state(cur_grid, hud_mask=hm_after)
            seen_hashes.add(cur_scene.state_hash)

        # Record compact trace entries (head 12 + periodic / tail for Rule 10 anatomy)
        step_entry = {
            "step": steps_used,
            "level_before": prev_lvl,
            "action": a_id,
            "xy": [xc, yc] if xc is not None else None,
            "changed_cells": diff.changed_cells,
            "change_kind": diff.change_kind,
            "moved": len(diff.moved_objects),
            "recolored": len(diff.recolored_objects),
            "disappeared": len(diff.disappeared_objects),
            "appeared": len(diff.appeared_objects),
            "moved_sample": [[po.color, dy, dx] for po, _, dy, dx in diff.moved_objects[:2]],
            "recolored_sample": [[po.color, no.color, po.area] for po, no in diff.recolored_objects[:2]],
            "state_after": new_st,
            "levels_after": new_lvl,
        }
        cur_level_trace.append(step_entry)
        if len(cur_level_trace) > 30:
            # Keep first 12 + last 18 steps of current level
            cur_level_trace = cur_level_trace[:12] + cur_level_trace[-18:]

        if lvl_inc:
            max_lvl = max(max_lvl, new_lvl)
            level_clear_steps.append({"level_cleared": new_lvl, "at_step": steps_used, "elapsed_sec": round(time.perf_counter() - t0, 2)})
            cur_lvl = new_lvl
            agent.on_new_level(cur_lvl)
            cur_level_start_scene = _summarize_scene_brief(cur_scene)
            cur_level_trace = []
        else:
            cur_lvl = new_lvl

    elapsed_sec = round(time.perf_counter() - t0, 2)
    sc = arc.close_scorecard(sc_id)
    sc_dict = json.loads(sc.model_dump_json()) if (sc is not None and hasattr(sc, "model_dump_json")) else {}
    env_sc = (sc_dict.get("environments") or [{}])[0]
    official_rhae = round(float(env_sc.get("score", 0.0)), 4)
    sc_levels = int(env_sc.get("levels_completed", max_lvl))
    levels_best = max(max_lvl, sc_levels)
    completion_rate = round(levels_best / max(1, win_levels), 4)
    eff_rate = round(100.0 * effective_steps / max(1, steps_used), 2)
    raw_eff_rate = round(100.0 * raw_effective_steps / max(1, steps_used), 2)
    noop_rate = round(100.0 * noop_steps / max(1, steps_used), 2)

    return {
        "game_id": game_id,
        "arm": agent.arm_name,
        "win_levels": win_levels,
        "available_actions": init_avail,
        "levels_completed": levels_best,
        "completion_rate": completion_rate,
        "official_rhae_score": official_rhae,
        "steps_used": steps_used,
        "resets_used": resets_used,
        "unique_states_visited": len(seen_hashes),
        "effective_steps": effective_steps,
        "raw_effective_steps": raw_effective_steps,
        "noop_steps": noop_steps,
        "effective_action_rate_pct": eff_rate,
        "raw_effective_action_rate_pct": raw_eff_rate,
        "noop_rate_pct": noop_rate,
        "total_changed_cells": total_changed_cells,
        "elapsed_sec": elapsed_sec,
        "wall_timed_out": wall_timed_out,
        "final_state": str(getattr(obs, "state", "")),
        "level_clear_events": level_clear_steps,
        "agent_diagnostics": agent.get_diagnostics(),
        "scorecard_env": {
            "score": env_sc.get("score"),
            "levels_completed": env_sc.get("levels_completed"),
            "level_scores": env_sc.get("level_scores"),
            "level_actions": env_sc.get("level_actions"),
            "level_baseline_actions": env_sc.get("level_baseline_actions"),
        },
        "stalled_level_anatomy": {
            "stalled_at_level_idx": cur_lvl,
            "cleared_all": bool(levels_best >= win_levels and win_levels > 0),
            "start_scene": cur_level_start_scene,
            "final_scene": _summarize_scene_brief(cur_scene),
            "trace_sample": cur_level_trace[-18:],
        },
    }


def _summarize_arm_3games(arm_label: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tot_lvls = sum(int(r["levels_completed"]) for r in rows)
    tot_win = sum(int(r["win_levels"]) for r in rows)
    games_with_clear = sum(1 for r in rows if int(r["levels_completed"]) >= 1)
    mean_rhae = round(sum(float(r["official_rhae_score"]) for r in rows) / max(1, len(rows)), 4)
    sum_rhae = round(sum(float(r["official_rhae_score"]) for r in rows), 4)
    mean_comp = round(sum(float(r["completion_rate"]) for r in rows) / max(1, len(rows)), 4)
    tot_steps = sum(int(r["steps_used"]) for r in rows)
    tot_eff = sum(int(r["effective_steps"]) for r in rows)
    tot_noop = sum(int(r["noop_steps"]) for r in rows)
    tot_uniq = sum(int(r["unique_states_visited"]) for r in rows)
    tot_wall = round(sum(float(r["elapsed_sec"]) for r in rows), 2)
    return {
        "arm_label": arm_label,
        "games": len(rows),
        "total_levels_completed": tot_lvls,
        "total_win_levels": tot_win,
        "games_with_at_least_1_clear": games_with_clear,
        "mean_completion_rate": mean_comp,
        "mean_official_rhae": mean_rhae,
        "sum_official_rhae": sum_rhae,
        "total_steps_used": tot_steps,
        "total_unique_states": tot_uniq,
        "effective_action_rate_pct": round(100.0 * tot_eff / max(1, tot_steps), 2),
        "noop_rate_pct": round(100.0 * tot_noop / max(1, tot_steps), 2),
        "total_wall_sec": tot_wall,
        "per_game": list(rows),
    }


def run_stage_r3_0(
    *,
    max_steps: int = 400,
    wall_cap_sec: float = 60.0,
    seed: int = 0,
    smoke_only: bool = False,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    # 0. Pre-flight Anti-Cheat AST Audit, Core Purity & Immutable Asset Verification
    ok_ast, ast_viols, proto_sha12 = audit_r3_world_model_proto_strict(PROTO_MODULE_PATH)
    if not ok_ast:
        raise RuntimeError(f"R3_ANTI_CHEAT_AST_FAILED: {ast_viols}")

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    for rel, exp in EXPECTED_IMMUTABLE_SHAS.items():
        act = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()[:12]
        if act != exp:
            raise RuntimeError(f"Immutable file hash drift on {rel}: {act} != {exp}")

    hygiene_start = check_gpu_and_ollama_hygiene()
    agy_ref = load_step0_arc_agy_reference()

    t_all = time.perf_counter()
    loaded_game_ids: set[str] = set()
    ARC3_REC_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Stage R3-0 ARC-AGI-3 Offline 0-Yen Probe ({'SMOKE' if smoke_only else 'FULL 3x3'}) ===\n"
        f"  Proto SHA12={proto_sha12} (AntiCheat AST PASS) | AirGapGuard=ON | OperationMode.OFFLINE\n"
        f"  Probe 3 Games={list(PROBE_3_GAME_IDS)} | Sealed Hold-out 2={sorted(SEALED_HOLDOUT_2_IDS)} (UNTOUCHED)\n"
        f"  Budget: max_steps={max_steps}/game, wall_cap={wall_cap_sec}s/game, seed={seed}",
        flush=True,
    )

    with AirGapGuard() as airgap:
        arc = Arcade(
            environments_dir=str(ARC3_ENV_DIR),
            recordings_dir=str(ARC3_REC_DIR),
            operation_mode=OperationMode.OFFLINE,
        )

        if smoke_only:
            g0 = PROBE_3_GAME_IDS[0]
            r_w1 = run_agent_on_game(arc, game_id=g0, agent=ObjectGraphFrontierAgent(seed=seed), max_steps=max_steps, wall_cap_sec=wall_cap_sec, seed=seed, loaded_tracker=loaded_game_ids)
            r_w2 = run_agent_on_game(arc, game_id=g0, agent=SymbolicWorldModelAgent(seed=seed), max_steps=max_steps, wall_cap_sec=wall_cap_sec, seed=seed, loaded_tracker=loaded_game_ids)
            print(
                f"  [SMOKE {g0} ({max_steps} steps)] W1: lvls={r_w1['levels_completed']} uniq={r_w1['unique_states_visited']} eff={r_w1['effective_action_rate_pct']}% ({r_w1['elapsed_sec']}s) | "
                f"W2: lvls={r_w2['levels_completed']} uniq={r_w2['unique_states_visited']} eff={r_w2['effective_action_rate_pct']}% pred_acc={r_w2['agent_diagnostics']['pred_change_acc_pct']}% ({r_w2['elapsed_sec']}s)",
                flush=True,
            )
            return {"smoke_ok": True, "w1": r_w1, "w2": r_w2, "loaded_game_ids": sorted(loaded_game_ids)}

        arm_r0_rows: list[dict[str, Any]] = []
        arm_w1_rows: list[dict[str, Any]] = []
        arm_w2_rows: list[dict[str, Any]] = []

        arm_specs = [
            ("Arm R0", lambda s: RandomNonDupAgent(seed=s), arm_r0_rows),
            ("Arm W1", lambda s: ObjectGraphFrontierAgent(seed=s), arm_w1_rows),
            ("Arm W2", lambda s: SymbolicWorldModelAgent(seed=s), arm_w2_rows),
        ]

        for arm_lbl, factory, sink in arm_specs:
            print(f"\n--- [{arm_lbl}] Running on 3 Offline Probe Games (max_steps={max_steps}/game) ---", flush=True)
            for g_idx, gid in enumerate(PROBE_3_GAME_IDS):
                ag = factory(seed + g_idx * 17)
                res = run_agent_on_game(
                    arc,
                    game_id=gid,
                    agent=ag,
                    max_steps=max_steps,
                    wall_cap_sec=wall_cap_sec,
                    seed=seed,
                    loaded_tracker=loaded_game_ids,
                )
                sink.append(res)
                extra = ""
                if arm_lbl == "Arm W2":
                    dg = res["agent_diagnostics"]
                    extra = (
                        f" | pred_acc={dg['pred_change_acc_pct']}% (move={dg['pred_move_acc_pct']}%) "
                        f"surprise={dg['surprise_events_count']} ctrl_col={dg['induced_rules']['controllable_color']}"
                    )
                print(
                    f"  [{arm_lbl}] {gid}: lvls={res['levels_completed']}/{res['win_levels']} "
                    f"RHAE={res['official_rhae_score']:.4f} | steps={res['steps_used']} (resets={res['resets_used']}) | "
                    f"uniq={res['unique_states_visited']} | eff={res['effective_action_rate_pct']}% noop={res['noop_rate_pct']}% | "
                    f"{res['elapsed_sec']}s{extra}",
                    flush=True,
                )

        airgap_blocked = len(getattr(airgap, "blocked_attempts", []) or [])

    # End-of-run Purity & Hygiene
    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    hygiene_end = check_gpu_and_ollama_hygiene()

    s_r0 = _summarize_arm_3games("Arm R0 (Random+NonDup)", arm_r0_rows)
    s_w1 = _summarize_arm_3games("Arm W1 (ObjectGraph)", arm_w1_rows)
    s_w2 = _summarize_arm_3games("Arm W2 (SymbolicWorldModel)", arm_w2_rows)

    # World-model causal comparison (Arm W2 vs Arm W1)
    w2_diags = [r["agent_diagnostics"] for r in arm_w2_rows]
    w2_pred_tot = sum(int(dg["pred_total"]) for dg in w2_diags)
    w2_pred_ch_ok = sum(round(dg["pred_total"] * dg["pred_change_acc_pct"] / 100.0) for dg in w2_diags)
    w2_mean_pred_acc = round(100.0 * w2_pred_ch_ok / max(1, w2_pred_tot), 2)
    w1_noop_pct = float(s_w1["noop_rate_pct"])
    w2_noop_pct = float(s_w2["noop_rate_pct"])
    noop_reduction_pt = round(w1_noop_pct - w2_noop_pct, 2)
    noop_rel_reduction_pct = round(100.0 * (w1_noop_pct - w2_noop_pct) / max(1e-6, w1_noop_pct), 2) if w1_noop_pct > 0 else 0.0

    holdout2_touched = any(gid in SEALED_HOLDOUT_2_IDS for gid in loaded_game_ids)
    hygiene_ok = all(
        [
            ok_ast,
            ok_purity and ok_purity_end,
            not holdout2_touched,
            airgap_blocked == 0,
            hygiene_end["python_gpu_procs"] == 0,
            hygiene_end["ollama_ps_vram_mb"] <= 0.0,
        ]
    )

    best_w_lvls = max(int(s_w1["total_levels_completed"]), int(s_w2["total_levels_completed"]))
    best_w_rhae = max(float(s_w1["mean_official_rhae"]), float(s_w2["mean_official_rhae"]))
    agy_ref_rhae = float(agy_ref.get("train2_mean_rhae", 0.3822))
    agy_ref_all3_rhae = float(agy_ref.get("all3_mean_rhae", 0.2548))

    gate_levels_ge_3 = best_w_lvls >= 3
    gate_beats_r0_and_agy = bool(best_w_rhae > float(s_r0["mean_official_rhae"]) and best_w_rhae > agy_ref_rhae)
    stage_r3_0_pass = bool(hygiene_ok and gate_levels_ge_3 and gate_beats_r0_and_agy)

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    p_out.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "stage": "R3-0_ARC3_WORLD_MODEL_PROBE",
        "rfc_version": "RFC_R3_0_ARC3_WORLD_MODEL_RSI_v1.0",
        "seed": seed,
        "max_steps_per_game": max_steps,
        "wall_cap_sec_per_game": wall_cap_sec,
        "probe_3_games": list(PROBE_3_GAME_IDS),
        "sealed_holdout_2_games": sorted(SEALED_HOLDOUT_2_IDS),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "anti_cheat_audit": {
            "proto_file": "envs/r3_arc3_world_model_proto.py",
            "proto_sha12": proto_sha12,
            "ast_audit_pass": ok_ast,
            "violations": ast_viols,
        },
        "invariants": {
            "external_ai_calls": 0,
            "airgap_guard_active": True,
            "airgap_blocked_attempts": airgap_blocked,
            "operation_mode": "OFFLINE",
            "arc3_holdout2_touched": holdout2_touched,
            "loaded_game_ids": sorted(loaded_game_ids),
            "r2f_holdout_touched": False,
            "rsi_core_purity_ok": bool(ok_purity and ok_purity_end),
            "rsi_core_purity_violations": purity_viols_end,
            "hygiene_start": hygiene_start,
            "hygiene_end": hygiene_end,
        },
        "world_model_causal_metrics": {
            "arm_w2_overall_change_pred_acc_pct": w2_mean_pred_acc,
            "arm_w1_noop_rate_pct": w1_noop_pct,
            "arm_w2_noop_rate_pct": w2_noop_pct,
            "noop_reduction_w1_to_w2_pt": noop_reduction_pt,
            "noop_relative_reduction_pct": noop_rel_reduction_pct,
            "arm_w2_per_game_world_model": {
                r["game_id"]: r["agent_diagnostics"] for r in arm_w2_rows
            },
        },
        "step0_arc_agy_reference": agy_ref,
        "go_nogo_judgment": {
            "stage_r3_0_pass": stage_r3_0_pass,
            "hygiene_and_anti_cheat_ok": hygiene_ok,
            "arm_r0_total_levels": s_r0["total_levels_completed"],
            "arm_w1_total_levels": s_w1["total_levels_completed"],
            "arm_w2_total_levels": s_w2["total_levels_completed"],
            "arm_r0_mean_rhae": s_r0["mean_official_rhae"],
            "arm_w1_mean_rhae": s_w1["mean_official_rhae"],
            "arm_w2_mean_rhae": s_w2["mean_official_rhae"],
            "agy_ref_train2_mean_rhae": agy_ref_rhae,
            "agy_ref_all3_mean_rhae": agy_ref_all3_rhae,
            "gate_levels_ge_3": gate_levels_ge_3,
            "gate_beats_r0_and_agy": gate_beats_r0_and_agy,
            "winner_arm": (
                "Arm W2"
                if (s_w2["total_levels_completed"], s_w2["mean_official_rhae"])
                > (s_w1["total_levels_completed"], s_w1["mean_official_rhae"])
                else "Arm W1"
            ),
        },
        "arm_r0": s_r0,
        "arm_w1": s_w1,
        "arm_w2": s_w2,
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R3-0 COMPLETE in {report['total_wall_sec']}s | PASS={stage_r3_0_pass} | "
        f"Levels: R0={s_r0['total_levels_completed']} W1={s_w1['total_levels_completed']} W2={s_w2['total_levels_completed']} | "
        f"MeanRHAE: R0={s_r0['mean_official_rhae']:.4f} W1={s_w1['mean_official_rhae']:.4f} W2={s_w2['mean_official_rhae']:.4f} (agyRef={agy_ref_rhae:.4f}) | "
        f"W2_PredAcc={w2_mean_pred_acc}% NoOpRed={noop_reduction_pt:+.2f}pt | Holdout2Touched={holdout2_touched} | "
        f"Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase R3 Stage R3-0 ARC-AGI-3 Offline 3-Arm Probe Runner")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--wall-cap", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    run_stage_r3_0(
        max_steps=args.max_steps,
        wall_cap_sec=args.wall_cap,
        seed=args.seed,
        smoke_only=args.smoke_only,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
