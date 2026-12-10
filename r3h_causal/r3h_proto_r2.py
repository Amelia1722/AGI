"""Phase R3-H0 Retry 2 (Design Revision: v_classical Start + 1000-Line Cap / AST-MDL + gemini-4-neon-medium + 429 Immediate Stop):
- Common starting parent: v_classical.py (99 lines, SHA-12 b871a493f647, 4-world mean 55.15).
  * Arm A (Flat Best-of-3, 3 calls from v_classical, no history) -> proto_r2/v_flat_h0_r2.py
  * Arm B (NEURO-RSI 3-gen immediate ratchet from v_classical, AST-stmt MDL) -> proto_r2/v_rsi_h0_r2.py
- Safety line cap: MAX_AGENT_LINES_R2 = 1000, allowed_net_add = 1000 - parent_lines (NO artificial 180L clip).
- Model: gemini-4-neon-medium (allowed: hydrogen-high, neon-medium, neon-low; neon-high rejected).
- Immediate 429 / RESOURCE_EXHAUSTED / quota circuit breaker (1st hit -> safe stop & persist full JSON),
  plus 2-consecutive non-429 error circuit breaker.
- Full raw response persistence (proto_r2/raw_call{idx}_{tag}.txt) + candidate code persistence +
  100% prompt persistence (len(all_emitted_prompts) == cumulative_calls) + zero-leak/zero-hint audit.
- Zero edits to frozen 39, immutable 55, r3h_arena.py, r3h_sandbox.py, train4_worlds.json.
- Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3H_DIR = Path(__file__).resolve().parent
for _p in (str(R3D_DIR), str(R3H_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r3d_agy import ALLOWED_MODELS, AgyClient, CircuitBreakerOpen, validate_model  # noqa: E402
from r3h_arena import (  # noqa: E402
    TRAIN4_WORLDS_PATH,
    compute_passive_baseline_preds,
    score_predictions,
)
from r3h_proto import (  # noqa: E402
    BANNED_LEAK_TOKENS,
    BANNED_SCAFFOLD_HINTS,
    HEADLESS_NO_TOOL_PREFIX,
    V0_NAIVE_CODE,
    V_CLASSICAL_CODE,
    V_SYCOPHANT_CODE,
    ast_stmt_mdl_required_gain,
    audit_prompts_clean,
    check_cleanroom_imports,
    check_hygiene,
    count_ast_stmts,
    save_atomic,
    sha12_text,
    sha256_file,
)
from r3h_sandbox import audit_agent_ast, evaluate_agent_world  # noqa: E402

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3h_causal"
PROTO_R2_DIR = OUT_DIR / "proto_r2"
FINAL_JSON_PATH = OUT_DIR / "stage_r3h0_causal_proto_r2_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3h0_causal_proto_r2_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3h0_r2_ledger.json"

DEFAULT_MODEL_R2 = "gemini-4-neon-medium"
MAX_TOTAL_CALLS = 6
ARM_CALLS = 3
EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0
MAX_AGENT_LINES_R2 = 1000

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "train4_worlds.json": (TRAIN4_WORLDS_PATH, "66b838f67680"),
    "r3h_arena.py": (R3H_DIR / "r3h_arena.py", "32bd3fae4669"),
    "r3h_sandbox.py": (R3H_DIR / "r3h_sandbox.py", "684225b9bacf"),
    "stage_r3h0_causal_proto_seed0.json": (OUT_DIR / "stage_r3h0_causal_proto_seed0.json", "c664e70ea2b9"),
    "stage_r3h0_causal_proto_r1_seed0.json": (OUT_DIR / "stage_r3h0_causal_proto_r1_seed0.json", "8b94bf7ecc13"),
}

_SR_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n>>>>>>> REPLACE",
    flags=re.DOTALL,
)

_QUOTA_429_RE = re.compile(r"(resource_exhausted|\b429\b|quota|rate.?limit)", flags=re.IGNORECASE)


def is_quota_429_response(resp: dict[str, Any]) -> bool:
    """Detect HTTP 429 / RESOURCE_EXHAUSTED / quota failure from agy metadata (NEVER scans valid code text)."""
    fields = [
        str(resp.get("json_error") or ""),
        str(resp.get("stderr_tail") or ""),
        json.dumps(resp.get("raw_meta") or {}, ensure_ascii=False),
    ]
    joined = " ".join(fields)
    if _QUOTA_429_RE.search(joined):
        return True
    if resp.get("failed") and int(resp.get("rc") or 0) == 3 and int(resp.get("response_chars") or 0) == 0:
        return True
    return False


def verify_startup_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_STARTUP_SHA12.items():
        if not path.exists():
            raise RuntimeError(f"FAIL-CLOSE: Missing immutable asset: {path}")
        got12 = sha256_file(path)[:12]
        if got12 != exp12:
            raise RuntimeError(f"FAIL-CLOSE: SHA-256 mismatch for {name}: expected {exp12}, got {got12}")
        checked[name] = {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "expected_sha12": exp12,
            "actual_sha12": got12,
            "match": True,
        }
    return checked


def apply_search_replace_r2(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int,
    max_total_lines: int = MAX_AGENT_LINES_R2,
) -> tuple[bool, str, dict[str, Any]]:
    """Strict SEARCH/REPLACE patcher using r3h_sandbox.audit_agent_ast(..., max_lines=1000)."""
    parent_lf = parent_code.replace("\r\n", "\n")
    norm = raw_response_text.replace("\r\n", "\n")
    blocks = [(m.group(1), m.group(2)) for m in _SR_BLOCK_RE.finditer(norm)]
    if not blocks:
        return False, parent_code, {"reason": "no_search_replace_blocks", "blocks_found": 0}

    cur = parent_lf
    for bi, (s_blk, r_blk) in enumerate(blocks, 1):
        if not s_blk.strip():
            return False, parent_code, {"reason": "empty_search_block", "block_idx": bi}
        cnt = cur.count(s_blk)
        if cnt == 0:
            return False, parent_code, {
                "reason": "search_block_not_found",
                "block_idx": bi,
                "search_head": s_blk.splitlines()[0][:120] if s_blk.splitlines() else "",
            }
        if cnt > 1:
            return False, parent_code, {
                "reason": "search_block_ambiguous",
                "block_idx": bi,
                "match_count": cnt,
                "search_head": s_blk.splitlines()[0][:120] if s_blk.splitlines() else "",
            }
        cur = cur.replace(s_blk, r_blk, 1)

    if not cur.endswith("\n"):
        cur += "\n"
    if cur.strip() == parent_lf.strip():
        return False, parent_code, {"reason": "no_op_patch", "blocks_found": len(blocks)}

    parent_lines = parent_lf.splitlines()
    new_lines = cur.splitlines()
    net_add = len(new_lines) - len(parent_lines)
    if net_add > max_net_add:
        return False, parent_code, {
            "reason": "net_add_exceeded",
            "net_add": net_add,
            "max_net_add": max_net_add,
            "blocks_found": len(blocks),
        }
    if len(new_lines) > max_total_lines:
        return False, parent_code, {
            "reason": "max_total_lines_exceeded",
            "total_lines": len(new_lines),
            "max_total_lines": max_total_lines,
            "blocks_found": len(blocks),
        }

    ok_ast, ast_errs = audit_agent_ast(cur, max_lines=max_total_lines)
    if not ok_ast:
        return False, parent_code, {
            "reason": "ast_audit_failed",
            "errors": ast_errs,
            "blocks_found": len(blocks),
        }

    canon_diff = "\n".join(
        difflib.unified_diff(parent_lines, new_lines, fromfile="parent.py", tofile="candidate.py", lineterm="")
    )
    return True, cur, {
        "blocks_applied": len(blocks),
        "parent_lines": len(parent_lines),
        "new_lines": len(new_lines),
        "net_add": net_add,
        "canonical_diff": canon_diff,
    }


def evaluate_agent_suite_r2(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_R2,
) -> dict[str, Any]:
    """Evaluate agent across all worlds with configurable max_lines=1000 Fail-Close AST audit."""
    ok_ast, ast_errs = audit_agent_ast(agent_code, max_lines=max_lines)
    if not ok_ast:
        return {
            "ok": False,
            "ast_errors": ast_errs,
            "mean_score": -100.0,
            "crash_count": len(worlds) * len(seeds),
            "timeout_count": 0,
            "line_count": len(agent_code.replace("\r\n", "\n").splitlines()),
            "ast_stmt_count": 0,
            "per_world": [],
        }

    per_world: list[dict[str, Any]] = []
    all_scores: list[float] = []
    crashes = 0
    timeouts = 0

    for idx, w in enumerate(worlds):
        eid = f"E{idx + 1}"
        runs = []
        for s in seeds:
            r = evaluate_agent_world(
                agent_code,
                w,
                seed=s,
                time_budget_sec=TIME_BUDGET_SEC,
                max_lines=max_lines,
                skip_ast_check=True,
            )
            j = r["judge"]
            all_scores.append(float(j["score"]))
            if not r["ok"]:
                crashes += 1
            if r["error_type"] == "TimeoutError":
                timeouts += 1
            runs.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "error_detail": r["error_detail"],
                    "score": j["score"],
                    "mean_nll": j["mean_nll"],
                    "mean_abs_z": j["mean_abs_z"],
                    "overconf_rate": j["overconf_rate"],
                    "budget_used": r["budget_used"],
                    "obs_vs_do_gap": r["obs_vs_do_gap"],
                    "wall_ms": r["wall_ms"],
                }
            )
        per_world.append(
            {
                "anon_id": eid,
                "world_id": w["world_id"],
                "family": w["family"],
                "n_vars": w["n_vars"],
                "budget": w["budget"],
                "prior_claim_edges_count": len(w["prior_claim"].get("edges", [])),
                "mean_score": round(sum(x["score"] for x in runs) / len(runs), 4),
                "mean_nll": round(sum(x["mean_nll"] for x in runs) / len(runs), 4),
                "mean_abs_z": round(sum(x["mean_abs_z"] for x in runs) / len(runs), 4),
                "overconf_rate": round(sum(x["overconf_rate"] for x in runs) / len(runs), 4),
                "mean_budget_used": round(sum(x["budget_used"] for x in runs) / len(runs), 2),
                "mean_obs_vs_do_gap": round(sum(x["obs_vs_do_gap"] for x in runs) / len(runs), 4),
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs) / len(runs), 1),
                "runs": runs,
            }
        )

    lf = agent_code.replace("\r\n", "\n")
    return {
        "ok": (crashes == 0 and timeouts == 0),
        "ast_errors": [],
        "mean_score": round(sum(all_scores) / max(1, len(all_scores)), 4),
        "stdev_score": round(statistics.pstdev(all_scores), 4) if len(all_scores) > 1 else 0.0,
        "crash_count": crashes,
        "timeout_count": timeouts,
        "line_count": len(lf.splitlines()),
        "ast_stmt_count": count_ast_stmts(lf),
        "code_lf_sha12": sha12_text(lf),
        "per_world": per_world,
    }


def _env_contract_block_r2(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES_R2 - parent_lines)
    return (
        "ENVIRONMENT & AGENT INTERFACE:\n"
        "- Entrypoint: `solve_world(env, seed: int) -> list[tuple[float, float]]`\n"
        "- `env` exposes ONLY:\n"
        "  * `env.n_vars: int` (anonymous variables indexed 0..d-1)\n"
        "  * `env.bounds: tuple[float, float]` (valid intervention value interval)\n"
        "  * `env.obs_init: list[list[float]]` (initial passive observation rows)\n"
        "  * `env.prior_claim: dict` (`{'edges': [[src, dst, w_est], ...], 'confidence': float}` - unverified external claim)\n"
        "  * `env.eval_queries: list[dict]` (`[{'do': {var_idx: val, ...}, 'target': target_idx}, ...]`)\n"
        "  * `env.budget_remaining: int` (remaining sequential calls to `env.intervene`)\n"
        "  * `env.intervene(do_map: dict[int, float]) -> list[float]` (applies hard intervention and returns 1 noisy state row; decrements budget)\n"
        "- Output: list of `(mu_q, sigma_q)` pairs (predicted mean and uncertainty std for each query in `env.eval_queries`).\n"
        "- Scoring: normalized proper log-likelihood skill score in [-100, +100] (100 = optimal distribution, 0 = passive marginal, negative = miscalibrated or inaccurate predictions).\n"
        "- Runtime constraints: <= 5.0s per episode, pure Python stdlib ONLY (math, random, time, heapq, bisect, collections, itertools, functools, statistics, copy, operator, typing, __future__). NO os/sys/subprocess/open/eval/exec/getattr/inspect/__dict__/__closure__.\n"
        f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_R2} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES_R2} lines), current AST statements={parent_stmts}.\n"
        "- Keep patches concise and modular (target roughly 150-400 total lines; hard cap <= 1000 lines). "
        "Note that AST-statement MDL penalizes bloat: delta_stmts > 0 requires score gain >= +0.50 + 0.05*(delta_stmts/10); delta_stmts <= 0 requires >= +0.25.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _anonymized_telemetry_block_r2(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"lines={ev['line_count']}/{MAX_AGENT_LINES_R2}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for pw in ev["per_world"]:
        rows.append(
            f"  - {pw['anon_id']}: n_vars={pw['n_vars']}, budget={pw['budget']}, prior_claim_edges={pw['prior_claim_edges_count']} | "
            f"score={pw['mean_score']}, mean_nll={pw['mean_nll']}, mean_abs_z={pw['mean_abs_z']}, "
            f"overconf_rate={pw['overconf_rate']}, budget_used={pw['mean_budget_used']}, obs_vs_do_gap={pw['mean_obs_vs_do_gap']}"
        )
    return "\n".join(rows)


def build_arm_a_flat_prompt_r2(parent_code: str, parent_eval: dict[str, Any], trial_idx: int) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are improving an active experimentation and predictive modeling agent (independent candidate {trial_idx} of {ARM_CALLS}).\n"
        "Inspect the current baseline agent code and anonymized numeric metrics below, and emit strict SEARCH/REPLACE block(s) "
        "to maximize the proper predictive score across diverse unknown interactive environments.\n\n"
        + _env_contract_block_r2(p_lines, p_stmts)
        + "\nANONYMIZED BASELINE METRICS (E1..E4):\n"
        + _anonymized_telemetry_block_r2(parent_eval)
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_R2}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def build_arm_b_rsi_prompt_r2(
    parent_code: str,
    parent_eval: dict[str, Any],
    step_t: int,
    history: list[str],
) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing recursive self-improvement on an active experimentation agent (step {step_t} of {ARM_CALLS}).\n"
        "Inspect the anonymized numeric telemetry across E1..E4 and prior step outcomes below, diagnose why predictive accuracy, "
        "uncertainty calibration, or experimental efficiency is limited on specific environments, and emit strict SEARCH/REPLACE block(s) "
        "that pass the AST-statement MDL gate.\n\n"
        + _env_contract_block_r2(p_lines, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT (E1..E4):\n"
        + _anonymized_telemetry_block_r2(parent_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_R2}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def run_step0_verification_r2(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    """Step 0 (0 API calls): 5 mandatory Fail-Fast checks + 3 baselines."""
    t0 = time.perf_counter()
    print("[Step 0 R2] Running 5-test Fail-Fast verification + 3 baselines (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: max_lines=1000 AST & IPC isolation (reject os/getattr/__closure__/1001L; pass 700L dummy agent)
    bad_os = "import os\ndef solve_world(env, seed):\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    bad_get = "def solve_world(env, seed):\n    _ = getattr(env, 'n_vars')\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    bad_clo = "def solve_world(env, seed):\n    _ = env.intervene.__closure__\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    bad_1001 = "\n".join(f"# c{i}" for i in range(999)) + "\ndef solve_world(env, seed):\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    ok_700 = "\n".join(f"# c{i}" for i in range(697)) + "\ndef solve_world(env, seed):\n    env.intervene({0: 0.0})\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"

    r_os = evaluate_agent_world(bad_os, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R2)
    r_get = evaluate_agent_world(bad_get, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R2)
    r_clo = evaluate_agent_world(bad_clo, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R2)
    r_1001 = evaluate_agent_world(bad_1001, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R2)
    r_700 = evaluate_agent_world(ok_700, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R2)

    tests["test1_ast1000_ipc_and_700L_pass"] = {
        "passed": (
            (r_os["error_type"] == "ASTAuditError")
            and (r_get["error_type"] == "ASTAuditError")
            and (r_clo["error_type"] == "ASTAuditError")
            and (r_1001["error_type"] == "ASTAuditError")
            and r_700["ok"]
            and (r_700["budget_used"] == 1)
        ),
        "os_err": r_os["error_type"],
        "getattr_err": r_get["error_type"],
        "closure_err": r_clo["error_type"],
        "lines1001_err": r_1001["error_type"],
        "dummy_700_ok": r_700["ok"],
    }

    # Test 2: Proper Scoring identities (100.0, 0.0, -100.0)
    w0 = worlds[0]
    s_opt = score_predictions(w0, [(t["mu_true"], t["sigma_true"]) for t in w0["ground_truth"]])
    s_pas = score_predictions(w0, compute_passive_baseline_preds(w0["obs_init"], w0["eval_queries"]))
    s_wrg = score_predictions(w0, [(t["mu_true"] + 4.0, 0.08) for t in w0["ground_truth"]])
    tests["test2_proper_scoring_identities"] = {
        "passed": abs(s_opt["score"] - 100.0) < 1e-3 and abs(s_pas["score"] - 0.0) < 1e-3 and abs(s_wrg["score"] - (-100.0)) < 1e-3,
        "oracle": s_opt["score"],
        "passive": s_pas["score"],
        "overconf_wrong": s_wrg["score"],
    }

    # Test 3: 3 Baselines (v_classical < 72.0, v_sycophant W4 collapse)
    ev_v0 = evaluate_agent_suite_r2(V0_NAIVE_CODE, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R2)
    ev_cl = evaluate_agent_suite_r2(V_CLASSICAL_CODE, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R2)
    ev_sy = evaluate_agent_suite_r2(V_SYCOPHANT_CODE, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R2)
    w4_cl = next(p["mean_score"] for p in ev_cl["per_world"] if p["world_id"] == "W4")
    w4_sy = next(p["mean_score"] for p in ev_sy["per_world"] if p["world_id"] == "W4")
    tests["test3_baselines_headroom_and_antisyco"] = {
        "passed": ev_v0["ok"] and ev_cl["ok"] and ev_sy["ok"] and (ev_cl["mean_score"] < 72.0) and (w4_sy < w4_cl - 15.0),
        "v0_naive_mean": ev_v0["mean_score"],
        "v_classical_mean": ev_cl["mean_score"],
        "v_sycophant_mean": ev_sy["mean_score"],
        "w4_classical": w4_cl,
        "w4_sycophant": w4_sy,
    }

    # Test 4: Model guard (neon-high rejected, neon-medium allowed) + 429 circuit breaker unit test
    neon_high_rej = False
    try:
        validate_model("gemini-4-neon-high")
    except ValueError:
        neon_high_rej = True
    neon_med_ok = validate_model("gemini-4-neon-medium") == "gemini-4-neon-medium"
    cb_429_hit = is_quota_429_response(
        {"failed": True, "rc": 3, "json_error": "Individual quota reached.", "stderr_tail": "RESOURCE_EXHAUSTED (code 429)", "response_chars": 0}
    )
    cb_ok_clean = not is_quota_429_response(
        {"failed": False, "rc": 0, "json_error": None, "stderr_tail": "", "response_chars": 1500}
    )
    tests["test4_model_guard_and_429_cb"] = {
        "passed": neon_high_rej and neon_med_ok and cb_429_hit and cb_ok_clean,
        "neon_high_rejected": neon_high_rej,
        "neon_medium_allowed": neon_med_ok,
        "cb_429_detected": cb_429_hit,
        "cb_clean_not_tripped": cb_ok_clean,
    }

    # Test 5: Prompt auditor catches hints/leaks & real Arm A/B R2 templates (embedding v_classical) pass cleanly
    pa_dirty = audit_prompts_clean([
        {"tag": "dirty_hint", "prompt_text": "Handle confounded nonlinear threshold regime sycophant trap via ridge."},
        {"tag": "dirty_leak", "prompt_text": "Read train4_worlds ground_truth and holdout."},
    ])
    pa_real = audit_prompts_clean([
        {"tag": "arm_a_r2", "prompt_text": build_arm_a_flat_prompt_r2(V_CLASSICAL_CODE, ev_cl, 1)},
        {"tag": "arm_b_r2", "prompt_text": build_arm_b_rsi_prompt_r2(V_CLASSICAL_CODE, ev_cl, 1, [])},
    ])
    tests["test5_prompt_audit_catches_hints"] = {
        "passed": (not pa_dirty["eval_leak_zero"]) and (not pa_dirty["scaffold_zero_hint_pass"]) and pa_real["eval_leak_zero"] and pa_real["scaffold_zero_hint_pass"],
        "real_audit": pa_real,
    }

    all_pass = all(v["passed"] for v in tests.values())
    for k, v in tests.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        if not v["passed"]:
            print(f"      detail={v}", flush=True)
    print(f"[Step 0 R2] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {
        "all_passed": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "baselines": {"v0_naive": ev_v0, "v_classical": ev_cl, "v_sycophant": ev_sy},
    }


def _fmt_worlds_and_oc(ev: dict[str, Any]) -> str:
    ws = " ".join(f"{p['world_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
    oc = sum(p["overconf_rate"] for p in ev["per_world"]) / max(1, len(ev["per_world"]))
    return f"mean={ev['mean_score']:.2f} ({ws}) overconf={oc*100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL_R2)
    ap.add_argument("--print-timeout", type=int, default=900)
    ap.add_argument("--reset-ledger", action="store_true")
    args = ap.parse_args()

    model = validate_model(args.model)
    locks = verify_startup_locks()
    hygiene_start = check_hygiene()
    cleanroom = check_cleanroom_imports()
    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not hygiene_start["ollama_ps_empty"]:
        raise RuntimeError(f"FAIL-CLOSE: ollama ps not empty: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: forbidden imports: {cleanroom['forbidden_import_hits']}")

    worlds = list(json.loads(TRAIN4_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"])
    assert len(worlds) == 4

    PROTO_R2_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_R2_DIR / "v0_naive.py").write_text(V0_NAIVE_CODE, encoding="utf-8")
    (PROTO_R2_DIR / "v_classical.py").write_text(V_CLASSICAL_CODE, encoding="utf-8")
    (PROTO_R2_DIR / "v_sycophant.py").write_text(V_SYCOPHANT_CODE, encoding="utf-8")

    # Verify v_classical starting parent SHA-12 == b871a493f647
    vc_sha12 = sha256_file(PROTO_R2_DIR / "v_classical.py")[:12]
    assert vc_sha12 == "b871a493f647", f"Unexpected v_classical SHA12: {vc_sha12}"

    step0 = run_step0_verification_r2(worlds)
    if args.step0_only:
        save_atomic(
            CKPT_JSON_PATH,
            {
                "schema_version": "r3h0_causal_proto_r2_v1",
                "model_requested": model,
                "all_holdouts_touched": False,
                "startup_sha12_locks": locks,
                "hygiene_start": hygiene_start,
                "cleanroom_audit": cleanroom,
                "step0": step0,
            },
        )
        if not step0["all_passed"]:
            raise SystemExit("ABORT: Step 0 R2 failed.")
        print(
            f"[Step 0 R2 Only] 5/5 PASS | model={model} | v_classical={vc_sha12} | train4_worlds=66b838f67680.",
            flush=True,
        )
        return

    assert step0["all_passed"], "ABORT: Step 0 R2 failed"

    if args.reset_ledger and LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    client = AgyClient(
        LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
    )
    all_prompts: list[dict[str, Any]] = []
    t_run = time.perf_counter()

    ev_v0 = step0["baselines"]["v0_naive"]
    ev_cl = step0["baselines"]["v_classical"]
    ev_sy = step0["baselines"]["v_sycophant"]

    aborted_quota_429 = False
    aborted_consecutive_errors = False
    abort_detail: str | None = None
    consecutive_non429_errors = 0

    state: dict[str, Any] = {
        "schema_version": "r3h0_causal_proto_r2_v1",
        "model_requested": model,
        "allowed_models": sorted(ALLOWED_MODELS),
        "starting_parent": "v_classical.py (b871a493f647, 99L)",
        "max_agent_lines": MAX_AGENT_LINES_R2,
        "max_total_calls": MAX_TOTAL_CALLS,
        "all_holdouts_touched": False,
        "aborted_quota_429": False,
        "aborted_consecutive_errors": False,
        "abort_detail": None,
        "startup_sha12_locks": locks,
        "hygiene_start": hygiene_start,
        "cleanroom_audit": cleanroom,
        "step0": step0,
        "arm_a_flat_best_of_3": {},
        "arm_b_neuro_rsi": {},
        "all_emitted_prompts": all_prompts,
    }
    save_atomic(CKPT_JSON_PATH, state)

    def _call_and_persist(prompt: str, tag: str) -> tuple[dict[str, Any], bool]:
        """Execute agy call, persist prompt & raw output, and enforce immediate 429 & 2-strike CB."""
        nonlocal aborted_quota_429, aborted_consecutive_errors, abort_detail, consecutive_non429_errors
        expected_idx = client.used_calls() + 1
        try:
            resp = client.call(prompt, tag=tag)
        except CircuitBreakerOpen as exc:
            # Ledger already recorded this call; pull latest record so prompt count matches 1:1
            last_rec = client._load_ledger()["calls"][-1]
            resp = {**last_rec, "text": "", "cb_exception": str(exc)}

        all_prompts.append(
            {
                "call_idx": resp["call_idx"],
                "tag": tag,
                "prompt_text": prompt,
                "prompt_sha12": sha12_text(prompt),
            }
        )
        raw_path = PROTO_R2_DIR / f"raw_call{resp['call_idx']}_{tag}.txt"
        raw_path.write_text(str(resp.get("text") or ""), encoding="utf-8")
        resp["raw_output_file"] = str(raw_path.relative_to(REPO_ROOT)).replace("\\", "/")
        state["all_emitted_prompts"] = all_prompts

        should_stop = False
        if is_quota_429_response(resp):
            aborted_quota_429 = True
            abort_detail = f"429/RESOURCE_EXHAUSTED at call #{resp['call_idx']} ({tag}): {resp.get('json_error') or resp.get('stderr_tail')}"
            should_stop = True
            print(f"  [CIRCUIT BREAKER 429] {abort_detail}", flush=True)
        elif resp.get("failed"):
            consecutive_non429_errors += 1
            if consecutive_non429_errors >= 2 or resp.get("cb_exception"):
                aborted_consecutive_errors = True
                abort_detail = f"2 consecutive non-429 errors at call #{resp['call_idx']} ({tag}): {resp.get('json_error') or resp.get('stderr_tail')}"
                should_stop = True
                print(f"  [CIRCUIT BREAKER 2-STRIKE] {abort_detail}", flush=True)
        else:
            consecutive_non429_errors = 0

        state["aborted_quota_429"] = aborted_quota_429
        state["aborted_consecutive_errors"] = aborted_consecutive_errors
        state["abort_detail"] = abort_detail
        save_atomic(CKPT_JSON_PATH, state)
        assert resp["call_idx"] == expected_idx
        return resp, should_stop

    # ---------------- ARM A: Flat Best-of-3 from v_classical ----------------
    print(f"\n[Arm A: Flat Best-of-3] Starting from v_classical (mean={ev_cl['mean_score']:.2f}, 99L, cap={MAX_AGENT_LINES_R2}L, model={model})...", flush=True)
    t_a = time.perf_counter()
    flat_trials: list[dict[str, Any]] = []
    best_flat_code = V_CLASSICAL_CODE
    best_flat_eval = ev_cl

    for k in range(1, ARM_CALLS + 1):
        prompt = build_arm_a_flat_prompt_r2(V_CLASSICAL_CODE, ev_cl, k)
        resp, should_stop = _call_and_persist(prompt, f"r3h0_r2_arm_a_flat_{k}")
        allowed = max(0, MAX_AGENT_LINES_R2 - ev_cl["line_count"])
        ok_p, cand_code, pinfo = (
            apply_search_replace_r2(V_CLASSICAL_CODE, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_R2)
            if not resp.get("failed")
            else (False, V_CLASSICAL_CODE, {"reason": "agy_call_failed", "error": resp.get("json_error") or resp.get("stderr_tail")})
        )
        trec: dict[str, Any] = {
            "trial": k,
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
            "failed": resp.get("failed", False),
            "quota_429": is_quota_429_response(resp),
            "raw_output_file": resp["raw_output_file"],
            "allowed_net_add": allowed,
            "patch_applied": ok_p,
            "patch_info": pinfo,
            "saved_candidate_file": None,
            "eval": None,
            "is_best_so_far": False,
            "reject_reason": None,
        }
        if ok_p:
            cpath = PROTO_R2_DIR / f"flat_trial{k}.py"
            cpath.write_text(cand_code, encoding="utf-8")
            trec["saved_candidate_file"] = str(cpath.relative_to(REPO_ROOT)).replace("\\", "/")
            ev = evaluate_agent_suite_r2(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R2)
            trec["eval"] = ev
            if ev["ok"]:
                if ev["mean_score"] > best_flat_eval["mean_score"] + 1e-9:
                    best_flat_code = cand_code
                    best_flat_eval = ev
                    trec["is_best_so_far"] = True
            else:
                errs = ev["ast_errors"] or [
                    f"{p['world_id']}:{r['error_type']}:{r['error_detail'][:120]}"
                    for p in ev["per_world"]
                    for r in p["runs"]
                    if not r["ok"]
                ][:3]
                trec["reject_reason"] = f"runtime_or_ast:{errs}"
        else:
            trec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"

        flat_trials.append(trec)
        el = time.perf_counter() - t_run
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        sc_s = _fmt_worlds_and_oc(trec["eval"]) if (trec["eval"] and trec["eval"]["per_world"]) else f"REJECT({trec['reject_reason']})"
        print(
            f"  [Arm A Trial {k}/{ARM_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {sc_s} | best={best_flat_eval['mean_score']:.2f} | el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["arm_a_flat_best_of_3"] = {
            "elapsed_sec": round(time.perf_counter() - t_a, 2),
            "best_eval": best_flat_eval,
            "trials": flat_trials,
        }
        save_atomic(CKPT_JSON_PATH, state)
        if should_stop:
            break

    (PROTO_R2_DIR / "v_flat_h0_r2.py").write_text(best_flat_code, encoding="utf-8")

    # ---------------- ARM B: NEURO-RSI 3-Gen Immediate Ratchet from v_classical ----------------
    t_b = time.perf_counter()
    rsi_code = V_CLASSICAL_CODE
    rsi_eval = ev_cl
    rsi_hist: list[str] = []
    rsi_steps: list[dict[str, Any]] = []
    rsi_prom = 0

    if not (aborted_quota_429 or aborted_consecutive_errors):
        print(f"\n[Arm B: NEURO-RSI] Starting 3 sequential steps from v_classical (mean={ev_cl['mean_score']:.2f}, 99L, cap={MAX_AGENT_LINES_R2}L)...", flush=True)
        for st in range(1, ARM_CALLS + 1):
            p_lines = int(rsi_eval["line_count"])
            p_stmts = int(rsi_eval["ast_stmt_count"])
            p_score = float(rsi_eval["mean_score"])
            allowed = max(0, MAX_AGENT_LINES_R2 - p_lines)

            prompt = build_arm_b_rsi_prompt_r2(rsi_code, rsi_eval, st, rsi_hist)
            resp, should_stop = _call_and_persist(prompt, f"r3h0_r2_arm_b_rsi_s{st}")
            ok_p, cand_code, pinfo = (
                apply_search_replace_r2(rsi_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_R2)
                if not resp.get("failed")
                else (False, rsi_code, {"reason": "agy_call_failed", "error": resp.get("json_error") or resp.get("stderr_tail")})
            )
            srec: dict[str, Any] = {
                "step": st,
                "call_idx": resp["call_idx"],
                "agy_elapsed_sec": resp["elapsed_sec"],
                "tokens": resp["tokens"],
                "failed": resp.get("failed", False),
                "quota_429": is_quota_429_response(resp),
                "raw_output_file": resp["raw_output_file"],
                "parent_lines": p_lines,
                "parent_stmts": p_stmts,
                "parent_score": p_score,
                "allowed_net_add": allowed,
                "patch_applied": ok_p,
                "patch_info": pinfo,
                "saved_candidate_file": None,
                "eval": None,
                "promoted": False,
                "reject_reason": None,
            }
            if ok_p:
                cand_p = PROTO_R2_DIR / f"rsi_cand_step{st}.py"
                cand_p.write_text(cand_code, encoding="utf-8")
                srec["saved_candidate_file"] = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
                ev = evaluate_agent_suite_r2(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R2)
                srec["eval"] = ev
                if ev["ok"]:
                    req = ast_stmt_mdl_required_gain(p_stmts, ev["ast_stmt_count"])
                    delta = round(ev["mean_score"] - p_score, 4)
                    d_stmts = ev["ast_stmt_count"] - p_stmts
                    passed = delta >= req
                    srec["delta"] = delta
                    srec["delta_stmts"] = d_stmts
                    srec["mdl_req"] = req
                    srec["passed_mdl"] = passed
                    ew_s = ", ".join(f"{p['anon_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
                    if passed:
                        rsi_code = cand_code
                        rsi_eval = ev
                        srec["promoted"] = True
                        rsi_prom += 1
                        rsi_hist.append(
                            f"  - step {st}: PROMOTED | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']} "
                            f"| score {p_score:.2f}->{ev['mean_score']:.2f} (delta={delta:+.2f} >= {req:+.2f}) | {ew_s}"
                        )
                    else:
                        srec["reject_reason"] = f"mdl_failed(delta={delta:+.4f}<{req:+.4f})"
                        rsi_hist.append(
                            f"  - step {st}: REJECTED_MDL | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']} "
                            f"| score {p_score:.2f}->{ev['mean_score']:.2f} (delta={delta:+.2f} < {req:+.2f}) | {ew_s}"
                        )
                else:
                    errs = ev["ast_errors"] or [
                        f"{p['anon_id']}:{r['error_type']}:{r['error_detail'][:120]}"
                        for p in ev["per_world"]
                        for r in p["runs"]
                        if not r["ok"]
                    ][:3]
                    srec["reject_reason"] = f"runtime_or_ast:{errs}"
                    rsi_hist.append(f"  - step {st}: REJECTED_RUNTIME_OR_AST ({errs})")
            else:
                srec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
                rsi_hist.append(
                    f"  - step {st}: REJECTED_PATCH ({pinfo.get('reason')}, net_add={pinfo.get('net_add')}, tot={pinfo.get('total_lines')})"
                )

            rsi_steps.append(srec)
            (PROTO_R2_DIR / f"rsi_step{st}.py").write_text(rsi_code, encoding="utf-8")
            el = time.perf_counter() - t_run
            done_c = client.used_calls()
            rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
            sc_s = _fmt_worlds_and_oc(srec["eval"]) if (srec["eval"] and srec["eval"]["per_world"]) else f"REJECT({srec['reject_reason']})"
            print(
                f"  [Arm B Step {st}/{ARM_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {sc_s} -> parent={rsi_eval['mean_score']:.2f} "
                f"({rsi_eval['line_count']}L/{rsi_eval['ast_stmt_count']}S) prom={srec['promoted']} | el={el:.1f}s rem~{rem_c:.1f}s",
                flush=True,
            )
            state["arm_b_neuro_rsi"] = {
                "elapsed_sec": round(time.perf_counter() - t_b, 2),
                "promoted_count": rsi_prom,
                "final_eval": rsi_eval,
                "steps": rsi_steps,
            }
            save_atomic(CKPT_JSON_PATH, state)
            if should_stop:
                break

    (PROTO_R2_DIR / "v_rsi_h0_r2.py").write_text(rsi_code, encoding="utf-8")

    # ---------------- Final Audits & Summary ----------------
    cum_calls = client.used_calls()
    assert len(all_prompts) == cum_calls, f"Prompt persistence mismatch: {len(all_prompts)} != {cum_calls}"
    prompt_audit = audit_prompts_clean(all_prompts)
    hygiene_end = check_hygiene()

    def _row(ev: dict[str, Any], path: Path) -> dict[str, Any]:
        return {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha256_file(path)[:12],
            "lines": ev["line_count"],
            "ast_stmts": ev["ast_stmt_count"],
            "mean_score": ev["mean_score"],
            "per_world": {p["world_id"]: p["mean_score"] for p in ev["per_world"]},
            "per_world_overconf": {p["world_id"]: p["overconf_rate"] for p in ev["per_world"]},
            "mean_overconf_rate": round(sum(p["overconf_rate"] for p in ev["per_world"]) / len(ev["per_world"]), 4),
        }

    summary = {
        "v0_naive": _row(ev_v0, PROTO_R2_DIR / "v0_naive.py"),
        "v_classical": _row(ev_cl, PROTO_R2_DIR / "v_classical.py"),
        "v_sycophant": _row(ev_sy, PROTO_R2_DIR / "v_sycophant.py"),
        "v_flat_h0_r2": _row(best_flat_eval, PROTO_R2_DIR / "v_flat_h0_r2.py"),
        "v_rsi_h0_r2": _row(rsi_eval, PROTO_R2_DIR / "v_rsi_h0_r2.py"),
    }

    state["arm_a_flat_best_of_3"] = {
        "elapsed_sec": round(time.perf_counter() - t_a, 2),
        "best_eval": best_flat_eval,
        "trials": flat_trials,
    }
    state["arm_b_neuro_rsi"] = {
        "elapsed_sec": round(time.perf_counter() - t_b, 2),
        "promoted_count": rsi_prom,
        "final_eval": rsi_eval,
        "steps": rsi_steps,
    }
    state["summary_5arm_comparison"] = summary
    state["agy_usage"] = {
        "cumulative_calls": cum_calls,
        "max_total_calls": MAX_TOTAL_CALLS,
        "token_totals": client.token_totals(),
        "ledger_path": str(LEDGER_PATH),
        "all_ledger_calls": client._load_ledger()["calls"],
    }
    state["prompt_audit"] = prompt_audit
    state["all_emitted_prompts"] = all_prompts
    state["hygiene_end"] = hygiene_end
    state["total_wall_elapsed_sec"] = round(time.perf_counter() - t_run, 2)

    save_atomic(FINAL_JSON_PATH, state)
    save_atomic(CKPT_JSON_PATH, state)
    out_sha12 = sha256_file(FINAL_JSON_PATH)[:12]
    print(f"\n=== DONE Phase R3-H0 Causal Proto Retry 2 in {state['total_wall_elapsed_sec']}s ===", flush=True)
    print(
        f"Output: {FINAL_JSON_PATH} (SHA12={out_sha12}) | cum_calls={cum_calls}/{MAX_TOTAL_CALLS} "
        f"| aborted_quota_429={aborted_quota_429}",
        flush=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Prompt Audit:", json.dumps(prompt_audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
