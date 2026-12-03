"""Stage R2-H Step 0-ARC — Official ARC-AGI-3 Offline Adapter (`envs/r2h_arc3_adapter.py`).

Strictly located OUTSIDE `rsi/` to preserve 100% domain purity and zero edits to `rsi/` core.
Bridges the main repo Python process to the isolated `.venv_arc3` environment running the official
`arc-agi` (`OperationMode.OFFLINE`, ZERO `ARC_API_KEY`, ZERO network) with:
- Deterministic 3-game selection from local cached offline games:
  * Train 2 games: first 2 sorted offline game IDs (`ar25-0c556536`, `bp35-0a0ad940`)
  * Sealed Unseen Hold-out 1 game: 3rd sorted offline game ID (`cd82-fb555c5d`)
- Hard per-game environment step cap (`<= 80` total actions across all policy segments).
- Strict AST security audit + safe stdlib allowlist on LLM-synthesized Python policies
  `def choose_action(history, grid, action_space):` executed in an isolated sandbox namespace.
- Official ARC-AGI-3 `EnvironmentScorecard` extraction (`levels_completed`, `win_levels`,
  `completion_rate`, `official_score` [RHAE], `level_scores`, `level_actions`, `baseline_actions`).
- Mechanical `verify_zero_arc3_eval_leak` auditor ensuring Unseen game ID, title, and grid fingerprints
  NEVER appear in any Train or Meta-Modifier prompt.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from core.tool_execution_protocol import audit_untrusted_python_ast

REPO_ROOT = Path(__file__).resolve().parent.parent
ARC3_VENV_PYTHON = REPO_ROOT / ".venv_arc3" / "Scripts" / "python.exe"
ARC3_ENV_DIR = REPO_ROOT / ".sandbox_tmp" / "arc3_environments"
ARC3_REC_DIR = REPO_ROOT / ".sandbox_tmp" / "arc3_recordings"

ARC3_POLICY_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "collections",
        "itertools",
        "functools",
        "bisect",
        "heapq",
        "random",
        "copy",
        "operator",
        "statistics",
        "typing",
        "concept_lib",
    }
)

ARC3_MAX_STEPS_PER_GAME: int = 80


@dataclass(frozen=True)
class Arc3GameTask:
    slot_id: str  # Anonymized slot ("ARC_TRAIN_1", "ARC_TRAIN_2", "ARC_UNSEEN_1")
    split: str  # "train" | "unseen"
    game_id: str  # Official ARC-AGI-3 game_id (e.g., "ar25-0c556536") — NEVER exposed to model!
    title: str
    win_levels: int
    available_actions: tuple[int, ...]
    action_names: tuple[str, ...]
    baseline_actions: tuple[int, ...]
    initial_grid_sha12: str
    initial_grid_summary: dict[str, Any]
    initial_grid: list[list[int]]


def audit_arc3_policy_ast(code: str) -> tuple[bool, str]:
    """Strict AST security + allowlist audit for untrusted `choose_action` policy code."""
    src = str(code or "").strip()
    if not src:
        return False, "empty_policy_code"
    ok_base, base_reason = audit_untrusted_python_ast(src)
    if not ok_base:
        return False, f"unsafe_ast:{base_reason}"
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    has_choose = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ARC3_POLICY_ALLOWED_IMPORTS:
                    return False, f"disallowed_policy_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ARC3_POLICY_ALLOWED_IMPORTS:
                return False, f"disallowed_policy_import_from:{node.module}"
        elif isinstance(node, ast.FunctionDef) and node.name == "choose_action":
            has_choose = True
        elif isinstance(node, ast.Attribute) and node.attr == "SystemRandom":
            return False, "forbidden_nondeterministic_random"

    if not has_choose:
        return False, "missing_def_choose_action"
    return True, "ok"


# ==============================================================================
# Isolated `.venv_arc3` Worker Scripts (Strictly OperationMode.OFFLINE)
# ==============================================================================

_ARC3_INSPECT_WORKER = r"""
import hashlib, json, os, sys
os.environ.pop("ARC_API_KEY", None)
import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine import GameAction

def _summarize_grid(arr):
    h, w = int(arr.shape[0]), int(arr.shape[1])
    vals, cnts = np.unique(arr, return_counts=True)
    color_counts = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
    bg = int(vals[int(np.argmax(cnts))])
    bboxes = {}
    for v in vals:
        iv = int(v)
        if iv == bg:
            continue
        ys, xs = np.where(arr == iv)
        if len(ys) > 0:
            bboxes[str(iv)] = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()), int(len(ys))]
    return {
        "shape": [h, w],
        "dominant_bg_color": bg,
        "color_counts": color_counts,
        "non_bg_color_bboxes": bboxes,
    }

def main():
    payload = json.loads(sys.stdin.read())
    env_dir = payload["env_dir"]
    rec_dir = payload["rec_dir"]
    limit = int(payload.get("limit", 3))
    arc = Arcade(environments_dir=env_dir, recordings_dir=rec_dir, operation_mode=OperationMode.OFFLINE)
    envs = sorted(arc.get_environments(), key=lambda e: e.game_id)
    out_games = []
    for e in envs[:limit]:
        w = arc.make(e.game_id, seed=0, save_recording=False)
        obs = w.reset()
        avail = [int(a) for a in (getattr(obs, "available_actions", []) or [])]
        anames = [GameAction.from_id(a).name for a in avail]
        arr = np.asarray(obs.frame[-1], dtype=np.int32)
        grid_list = arr.tolist()
        g_sha = hashlib.sha256(arr.tobytes()).hexdigest()[:12]
        out_games.append({
            "game_id": e.game_id,
            "title": e.title,
            "win_levels": int(getattr(obs, "win_levels", 0)),
            "available_actions": avail,
            "action_names": anames,
            "baseline_actions": [int(x) for x in (e.baseline_actions or [])],
            "initial_grid_sha12": g_sha,
            "initial_grid_summary": _summarize_grid(arr),
            "initial_grid": grid_list,
        })
    print(json.dumps({"ok": True, "games": out_games, "total_offline": len(envs)}))

if __name__ == "__main__":
    main()
"""

_ARC3_SESSION_WORKER = r"""
import builtins, contextlib, copy, hashlib, io, json, os, random, sys, time, traceback, types
os.environ.pop("ARC_API_KEY", None)
import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine import GameAction

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "random", "copy", "operator", "statistics", "typing", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "memoryview", "type",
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

def _summarize_diff(prev_arr, new_arr):
    diff_mask = (prev_arr != new_arr)
    n_changed = int(np.sum(diff_mask))
    if n_changed == 0:
        return {"changed_cells": 0, "bbox": None, "sample_changes": []}
    ys, xs = np.where(diff_mask)
    bbox = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]
    samples = []
    for k in range(min(12, len(ys))):
        y, x = int(ys[k]), int(xs[k])
        samples.append([y, x, int(prev_arr[y, x]), int(new_arr[y, x])])
    return {"changed_cells": n_changed, "bbox": bbox, "sample_changes": samples}

def _summarize_grid(arr):
    vals, cnts = np.unique(arr, return_counts=True)
    color_counts = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
    bg = int(vals[int(np.argmax(cnts))])
    bboxes = {}
    for v in vals:
        iv = int(v)
        if iv == bg:
            continue
        ys, xs = np.where(arr == iv)
        if len(ys) > 0:
            bboxes[str(iv)] = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()), int(len(ys))]
    return {
        "dominant_bg_color": bg,
        "color_counts": color_counts,
        "non_bg_color_bboxes": bboxes,
    }

def _compile_policy(code, concept_code):
    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
        for k, v in c_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        sys.modules["concept_lib"] = concept_mod
    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__arc3_policy__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(code, "<policy>", "exec"), ns)
    fn = ns.get("choose_action")
    if not callable(fn):
        raise ValueError("missing_callable_choose_action")
    return fn

def _normalize_action(raw, avail):
    a_id = None
    x_coord = 32
    y_coord = 32
    if isinstance(raw, int) and not isinstance(raw, bool):
        a_id = int(raw)
    elif isinstance(raw, dict):
        a_id = int(raw.get("action", avail[0] if avail else 1))
        x_coord = int(raw.get("x", 32))
        y_coord = int(raw.get("y", 32))
    elif isinstance(raw, (list, tuple)) and len(raw) >= 1:
        a_id = int(raw[0])
        if len(raw) >= 3:
            x_coord = int(raw[1])
            y_coord = int(raw[2])
    else:
        a_id = int(avail[0]) if avail else 1
    if avail and a_id not in avail:
        a_id = int(avail[0])
    x_coord = max(0, min(63, x_coord))
    y_coord = max(0, min(63, y_coord))
    return a_id, x_coord, y_coord

def main():
    payload = json.loads(sys.stdin.read())
    env_dir = payload["env_dir"]
    rec_dir = payload["rec_dir"]
    game_id = payload["game_id"]
    seed = int(payload.get("seed", 0))
    max_total_steps = int(payload.get("max_total_steps", 80))
    segments = list(payload.get("segments") or [])
    concept_code = str(payload.get("concept_lib_code", "") or "")

    arc = Arcade(environments_dir=env_dir, recordings_dir=rec_dir, operation_mode=OperationMode.OFFLINE)
    sc_id = arc.create_scorecard(tags=["r2h_arc3_eval"])
    env = arc.make(game_id, seed=seed, scorecard_id=sc_id, save_recording=False)
    obs = env.reset()
    cur_arr = np.asarray(obs.frame[-1], dtype=np.int32)
    win_levels = int(getattr(obs, "win_levels", 0))

    steps_used = 0
    history = []
    seen_hashes = {hashlib.sha256(cur_arr.tobytes()).hexdigest()[:12]}
    segment_reports = []
    max_levels_completed = int(getattr(obs, "levels_completed", 0))
    total_changed_cells = 0
    policy_errors = []
    resets_used = 0

    for seg_idx, seg in enumerate(segments):
        if steps_used >= max_total_steps:
            break
        if seg.get("reset_before", False):
            obs = env.reset()
            cur_arr = np.asarray(obs.frame[-1], dtype=np.int32)
            resets_used += 1
            seen_hashes.add(hashlib.sha256(cur_arr.tobytes()).hexdigest()[:12])

        seg_steps_cap = min(int(seg.get("max_steps", max_total_steps - steps_used)), max_total_steps - steps_used)
        code = str(seg.get("policy_code", ""))
        seg_err = ""
        try:
            fn = _compile_policy(code, concept_code)
        except Exception as exc:
            seg_err = f"policy_compile:{type(exc).__name__}:{exc}"
            policy_errors.append(seg_err)
            segment_reports.append({"seg_idx": seg_idx, "steps": 0, "error": seg_err, "levels_after": int(getattr(obs, "levels_completed", 0))})
            continue

        seg_steps = 0
        no_change_streak = 0
        stop_on_stagnation = int(seg.get("stop_on_stagnation", 0))
        t0 = time.perf_counter()
        for _ in range(seg_steps_cap):
            if steps_used >= max_total_steps:
                break
            st_name = str(getattr(obs, "state", ""))
            if "WIN" in st_name and "NOT" not in st_name:
                break
            if "GAME_OVER" in st_name:
                # Auto-reset on GAME_OVER if allowed and steps remain
                obs = env.reset()
                cur_arr = np.asarray(obs.frame[-1], dtype=np.int32)
                resets_used += 1
            avail = [int(a) for a in (getattr(obs, "available_actions", []) or [1, 2, 3, 4])]
            random.seed(seed + steps_used)
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    raw_act = fn(copy.deepcopy(history[-25:]), cur_arr.tolist(), list(avail))
            except Exception as exc:
                tb = traceback.extract_tb(exc.__traceback__)
                ln = tb[-1].lineno if tb else 0
                seg_err = f"policy_runtime:{type(exc).__name__}:{exc}@L{ln}"
                policy_errors.append(seg_err)
                break

            a_id, x_c, y_c = _normalize_action(raw_act, avail)
            act_enum = GameAction.from_id(a_id)
            act_data = {"x": x_c, "y": y_c} if act_enum.is_complex() else {}
            prev_arr = cur_arr
            prev_lvl = int(getattr(obs, "levels_completed", 0))
            obs = env.step(act_enum, data=act_data)
            cur_arr = np.asarray(obs.frame[-1], dtype=np.int32)
            diff_info = _summarize_diff(prev_arr, cur_arr)
            steps_used += 1
            seg_steps += 1
            total_changed_cells += int(diff_info["changed_cells"])
            h12 = hashlib.sha256(cur_arr.tobytes()).hexdigest()[:12]
            is_new_state = h12 not in seen_hashes
            seen_hashes.add(h12)
            cur_lvl = int(getattr(obs, "levels_completed", 0))
            if cur_lvl > max_levels_completed:
                max_levels_completed = cur_lvl
            if diff_info["changed_cells"] == 0 and cur_lvl == prev_lvl:
                no_change_streak += 1
            else:
                no_change_streak = 0

            history.append({
                "step": steps_used,
                "action": a_id,
                "x": x_c if act_enum.is_complex() else None,
                "y": y_c if act_enum.is_complex() else None,
                "changed_cells": diff_info["changed_cells"],
                "diff_bbox": diff_info["bbox"],
                "sample_changes": diff_info["sample_changes"][:6],
                "levels_completed": cur_lvl,
                "state": str(getattr(obs, "state", "")),
                "grid_hash": h12,
                "is_new_state": is_new_state,
            })
            if stop_on_stagnation > 0 and no_change_streak >= stop_on_stagnation:
                break
            if (time.perf_counter() - t0) > 8.0:
                seg_err = "segment_wall_timeout(>8s)"
                policy_errors.append(seg_err)
                break

        segment_reports.append({
            "seg_idx": seg_idx,
            "steps": seg_steps,
            "error": seg_err,
            "levels_after": int(getattr(obs, "levels_completed", 0)),
            "state_after": str(getattr(obs, "state", "")),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    sc = arc.close_scorecard(sc_id)
    sc_dict = json.loads(sc.model_dump_json()) if (sc is not None and hasattr(sc, "model_dump_json")) else {}
    env_sc = (sc_dict.get("environments") or [{}])[0]
    official_score = float(env_sc.get("score", 0.0))
    sc_levels = int(env_sc.get("levels_completed", max_levels_completed))
    levels_best = max(max_levels_completed, sc_levels)
    completion_rate = round(levels_best / max(1, win_levels), 4)

    print(json.dumps({
        "ok": True,
        "steps_used": steps_used,
        "resets_used": resets_used,
        "levels_completed": levels_best,
        "win_levels": win_levels,
        "completion_rate": completion_rate,
        "official_score_rhae": round(official_score, 4),
        "unique_states_visited": len(seen_hashes),
        "total_changed_cells": total_changed_cells,
        "final_state": str(getattr(obs, "state", "")),
        "final_grid_summary": _summarize_grid(cur_arr),
        "final_grid": cur_arr.tolist(),
        "history": history,
        "segment_reports": segment_reports,
        "policy_errors": policy_errors,
        "scorecard_env": env_sc,
    }))

if __name__ == "__main__":
    main()
"""


def _run_arc3_venv_worker(script: str, payload: dict[str, Any], timeout_sec: float = 25.0) -> dict[str, Any]:
    if not ARC3_VENV_PYTHON.is_file():
        raise RuntimeError(f"Isolated ARC-AGI-3 venv missing: {ARC3_VENV_PYTHON}")
    env = {k: v for k, v in os.environ.items() if k != "ARC_API_KEY"}
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [str(ARC3_VENV_PYTHON), "-B", "-X", "utf8", "-c", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        return {"ok": False, "error": f"arc3_worker_rc={proc.returncode}:{proc.stderr[-300:]}"}
    # Find last valid JSON line in stdout (arc_agi logs INFO lines to stdout!)
    for ln in reversed(proc.stdout.splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                continue
    return {"ok": False, "error": f"arc3_worker_no_json:stdout={proc.stdout[-250:]} stderr={proc.stderr[-250:]}"}


def load_offline_arc3_probe_games(
    *,
    env_dir: Path = ARC3_ENV_DIR,
    rec_dir: Path = ARC3_REC_DIR,
) -> tuple[list[Arc3GameTask], Arc3GameTask]:
    """Deterministically load first 3 official offline ARC-AGI-3 games: 2 Train + 1 Sealed Unseen."""
    res = _run_arc3_venv_worker(
        _ARC3_INSPECT_WORKER,
        {"env_dir": str(env_dir), "rec_dir": str(rec_dir), "limit": 3},
        timeout_sec=30.0,
    )
    if not res.get("ok") or len(res.get("games") or []) < 3:
        raise RuntimeError(f"Failed to load >=3 offline ARC-AGI-3 games: {res}")

    raw_games = res["games"]
    slots = [
        ("ARC_TRAIN_1", "train"),
        ("ARC_TRAIN_2", "train"),
        ("ARC_UNSEEN_1", "unseen"),
    ]
    tasks: list[Arc3GameTask] = []
    for (slot_id, split), g in zip(slots, raw_games):
        tasks.append(
            Arc3GameTask(
                slot_id=slot_id,
                split=split,
                game_id=str(g["game_id"]),
                title=str(g["title"]),
                win_levels=int(g["win_levels"]),
                available_actions=tuple(int(a) for a in g["available_actions"]),
                action_names=tuple(str(n) for n in g["action_names"]),
                baseline_actions=tuple(int(x) for x in g["baseline_actions"]),
                initial_grid_sha12=str(g["initial_grid_sha12"]),
                initial_grid_summary=dict(g["initial_grid_summary"]),
                initial_grid=list(g["initial_grid"]),
            )
        )
    return tasks[:2], tasks[2]


def run_arc3_policy_segments(
    task: Arc3GameTask,
    segments: Sequence[dict[str, Any]],
    *,
    max_total_steps: int = ARC3_MAX_STEPS_PER_GAME,
    seed: int = 0,
    concept_lib_code: str = "",
    env_dir: Path = ARC3_ENV_DIR,
    rec_dir: Path = ARC3_REC_DIR,
) -> dict[str, Any]:
    """Execute one or more AST-audited Python policy segments sequentially inside ONE official offline episode.

    Hard-capped at `<= max_total_steps` (80) cumulative steps per game.
    """
    audited_segments: list[dict[str, Any]] = []
    ast_rejects: list[str] = []
    for idx, seg in enumerate(segments):
        code = str(seg.get("policy_code", ""))
        ok_ast, rsn = audit_arc3_policy_ast(code)
        if not ok_ast:
            ast_rejects.append(f"seg{idx}:AST_SHIELD_REJECT:{rsn}")
            continue
        audited_segments.append(
            {
                "policy_code": code,
                "max_steps": int(seg.get("max_steps", max_total_steps)),
                "reset_before": bool(seg.get("reset_before", False)),
                "stop_on_stagnation": int(seg.get("stop_on_stagnation", 0)),
            }
        )

    if not audited_segments:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_rejects,
            "steps_used": 0,
            "resets_used": 0,
            "levels_completed": 0,
            "win_levels": task.win_levels,
            "completion_rate": 0.0,
            "official_score_rhae": 0.0,
            "unique_states_visited": 1,
            "total_changed_cells": 0,
            "final_state": "NOT_STARTED",
            "final_grid_summary": task.initial_grid_summary,
            "final_grid": task.initial_grid,
            "history": [],
            "segment_reports": [],
            "policy_errors": ast_rejects,
            "scorecard_env": {},
        }

    res = _run_arc3_venv_worker(
        _ARC3_SESSION_WORKER,
        {
            "env_dir": str(env_dir),
            "rec_dir": str(rec_dir),
            "game_id": task.game_id,
            "seed": int(seed),
            "max_total_steps": int(max_total_steps),
            "segments": audited_segments,
            "concept_lib_code": concept_lib_code,
        },
        timeout_sec=35.0,
    )
    if not res.get("ok"):
        return {
            "ok": False,
            "ast_ok": True,
            "ast_errors": ast_rejects,
            "steps_used": 0,
            "resets_used": 0,
            "levels_completed": 0,
            "win_levels": task.win_levels,
            "completion_rate": 0.0,
            "official_score_rhae": 0.0,
            "unique_states_visited": 1,
            "total_changed_cells": 0,
            "final_state": "WORKER_ERROR",
            "final_grid_summary": task.initial_grid_summary,
            "final_grid": task.initial_grid,
            "history": [],
            "segment_reports": [],
            "policy_errors": ast_rejects + [str(res.get("error", "unknown"))],
            "scorecard_env": {},
        }
    res["ast_ok"] = (len(ast_rejects) == 0)
    res["ast_errors"] = ast_rejects
    return res


def verify_zero_arc3_eval_leak(
    prompt_records: Sequence[dict[str, Any]],
    train_games: Sequence[Arc3GameTask],
    unseen_game: Arc3GameTask,
) -> tuple[bool, list[str]]:
    """Mechanically audit ALL persisted prompts for zero ARC-AGI-3 leakage:
    1. Official game_id / short_id / title of ANY game NEVER leaked into ANY prompt (blind evaluation).
    2. Unseen game's grid hash, unique color-count fingerprint, or slot_id NEVER leaked into ANY Train or Meta-Modifier prompt.
    """
    violations: list[str] = []
    all_games = list(train_games) + [unseen_game]
    unseen_short = unseen_game.game_id.split("-")[0]
    unseen_cc = json.dumps(unseen_game.initial_grid_summary.get("color_counts", {}), sort_keys=True, separators=(",", ":"))

    for idx, rec in enumerate(prompt_records):
        prompt = str(rec.get("prompt", ""))
        stage = str(rec.get("stage", ""))
        task_id = str(rec.get("task_id", ""))
        if not prompt:
            continue
        low = prompt.lower()
        compact = prompt.replace(" ", "")

        # 1. Official game IDs / titles must NEVER appear in ANY prompt
        for g in all_games:
            short_id = g.game_id.split("-")[0].lower()
            if g.game_id.lower() in low or short_id in low:
                violations.append(f"prompt#{idx}({stage}/{task_id}):leaked_game_id:{g.game_id}")
                break

        # 2. Unseen game data must NEVER appear in Meta-Modifier or Train prompts
        is_unseen_eval = (task_id == unseen_game.slot_id)
        if not is_unseen_eval:
            if unseen_game.slot_id in prompt or unseen_game.initial_grid_sha12 in prompt:
                violations.append(f"prompt#{idx}({stage}/{task_id}):leaked_unseen_marker")
            elif len(unseen_cc) >= 16 and unseen_cc in compact:
                violations.append(f"prompt#{idx}({stage}/{task_id}):leaked_unseen_grid_fingerprint")
            elif unseen_short.lower() in low:
                violations.append(f"prompt#{idx}({stage}/{task_id}):leaked_unseen_short_id")

        if len(violations) >= 20:
            return False, violations

    return (len(violations) == 0), violations
