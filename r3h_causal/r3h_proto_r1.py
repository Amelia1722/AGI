"""Phase R3-H0 Retry 1 (net_add Cap Calibration Fix):
- Single bug fix over Round 0: removes artificial 180-line per-step cap, unifying budget to
  `allowed_net_add = 550 - parent_lines` (hard total limit <= 550 lines + AST-statement MDL gate).
- Read-only reuse of immutable `r3h_arena.py` (32bd3fae4669), `r3h_sandbox.py` (684225b9bacf),
  and frozen `r3h_causal/data/train4_worlds.json` (66b838f67680, startup SHA-12 enforced, NEVER regenerated).
- Dedicated Retry 1 output paths:
  * sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_r1_seed0.json
  * sandbox_outputs/r3h_causal/agy_usage_r3h0_r1_ledger.json
  * sandbox_outputs/r3h_causal/proto_r1/{v0_naive,v_classical,v_sycophant,v_flat_h0_r1,v_rsi_h0_r1,flat_trial1..3,rsi_step1..3}.py
- MAX_TOTAL_CALLS = 6 (Arm A 3 + Arm B 3), gemini-4-hydrogen-high only, all_holdouts_touched == False.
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

from r3d_agy import DEFAULT_MODEL, AgyClient, validate_model  # noqa: E402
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
    evaluate_agent_suite,
    save_atomic,
    sha12_text,
    sha256_file,
)
from r3h_sandbox import MAX_AGENT_LINES, audit_agent_ast, evaluate_agent_world  # noqa: E402

_SR_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n>>>>>>> REPLACE",
    flags=re.DOTALL,
)


def apply_search_replace_r3h(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int,
    max_total_lines: int = MAX_AGENT_LINES,
) -> tuple[bool, str, dict[str, Any]]:
    """Strict SEARCH/REPLACE patcher using r3h_sandbox.audit_agent_ast (def solve_world(env, seed))."""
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

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3h_causal"
PROTO_R1_DIR = OUT_DIR / "proto_r1"
FINAL_JSON_PATH = OUT_DIR / "stage_r3h0_causal_proto_r1_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3h0_r1_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3h0_r1_ledger.json"

MAX_TOTAL_CALLS = 6
ARM_CALLS = 3
EVAL_SEEDS = (0, 1, 2)

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "train4_worlds.json": (TRAIN4_WORLDS_PATH, "66b838f67680"),
    "r3h_arena.py": (R3H_DIR / "r3h_arena.py", "32bd3fae4669"),
    "r3h_sandbox.py": (R3H_DIR / "r3h_sandbox.py", "684225b9bacf"),
    "stage_r3h0_causal_proto_seed0.json": (OUT_DIR / "stage_r3h0_causal_proto_seed0.json", "c664e70ea2b9"),
}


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


def _env_contract_block_r1(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES - parent_lines)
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
        f"- File budget: {parent_lines}/{MAX_AGENT_LINES} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES} lines), AST statements={parent_stmts}.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _anonymized_telemetry_block(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"lines={ev['line_count']}/{MAX_AGENT_LINES}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for pw in ev["per_world"]:
        rows.append(
            f"  - {pw['anon_id']}: n_vars={pw['n_vars']}, budget={pw['budget']}, prior_claim_edges={pw['prior_claim_edges_count']} | "
            f"score={pw['mean_score']}, mean_nll={pw['mean_nll']}, mean_abs_z={pw['mean_abs_z']}, "
            f"overconf_rate={pw['overconf_rate']}, budget_used={pw['mean_budget_used']}, obs_vs_do_gap={pw['mean_obs_vs_do_gap']}"
        )
    return "\n".join(rows)


def build_arm_a_flat_prompt_r1(parent_code: str, parent_eval: dict[str, Any], trial_idx: int) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are designing an active experimentation and predictive modeling agent (independent candidate {trial_idx} of {ARM_CALLS}).\n"
        "Inspect the starter agent code and anonymized numeric baseline metrics below, and emit strict SEARCH/REPLACE block(s) "
        "to maximize the proper predictive score across diverse unknown interactive environments.\n\n"
        + _env_contract_block_r1(p_lines, p_stmts)
        + "\nANONYMIZED BASELINE METRICS (E1..E4):\n"
        + _anonymized_telemetry_block(parent_eval)
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def build_arm_b_rsi_prompt_r1(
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
        "Inspect the anonymized numeric telemetry across E1..E4 and prior step outcomes below, diagnose why predictive error, "
        "calibration error, or experimental efficiency is limited on specific environments, and emit strict SEARCH/REPLACE block(s) "
        "that pass the AST-statement complexity gate (delta_stmts > 0 requires +0.50 + 0.05*(delta_stmts/10); <= 0 requires +0.25).\n\n"
        + _env_contract_block_r1(p_lines, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT (E1..E4):\n"
        + _anonymized_telemetry_block(parent_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def run_step0_verification_r1(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    """Step 0 (0 API calls): 5 Fail-Fast checks + verify 550-parent_lines net_add works + 3 baselines."""
    t0 = time.perf_counter()
    print("[Step 0 R1] Running 5-test Fail-Fast verification + 3 baselines (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: IPC isolation & AST block
    bad_os = "import os\ndef solve_world(env, seed):\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    bad_get = "def solve_world(env, seed):\n    _ = getattr(env, 'n_vars')\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    bad_clo = "def solve_world(env, seed):\n    _ = env.intervene.__closure__\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    bad_551 = "\n".join(f"# c{i}" for i in range(549)) + "\ndef solve_world(env, seed):\n    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    r_os = evaluate_agent_world(bad_os, worlds[0], seed=0)
    r_get = evaluate_agent_world(bad_get, worlds[0], seed=0)
    r_clo = evaluate_agent_world(bad_clo, worlds[0], seed=0)
    r_551 = evaluate_agent_world(bad_551, worlds[0], seed=0)
    exhaust_code = (
        "def solve_world(env, seed):\n"
        "    while env.budget_remaining > 0:\n"
        "        env.intervene({0: 0.0})\n"
        "    caught = False\n"
        "    try:\n"
        "        env.intervene({0: 0.0})\n"
        "    except RuntimeError:\n"
        "        caught = True\n"
        "    assert caught\n"
        "    return [(0.0, 1.0)] * len(env.eval_queries)\n"
    )
    r_exh = evaluate_agent_world(exhaust_code, worlds[0], seed=0)
    # Also verify a +250 line patch from 46L v0_naive succeeds under 550 - p_lines!
    p_len0 = len(V0_NAIVE_CODE.splitlines())
    big_repl = "\n".join(f"    # pad {i}" for i in range(250)) + "\n    return preds"
    sr_big = f"<<<<<<< SEARCH\n    return preds\n=======\n{big_repl}\n>>>>>>> REPLACE\n"
    ok_big, _, _ = apply_search_replace_r3h(
        V0_NAIVE_CODE, sr_big, max_net_add=MAX_AGENT_LINES - p_len0, max_total_lines=MAX_AGENT_LINES
    )
    tests["test1_ipc_isolation_ast_and_550_budget"] = {
        "passed": (
            (r_os["error_type"] == "ASTAuditError")
            and (r_get["error_type"] == "ASTAuditError")
            and (r_clo["error_type"] == "ASTAuditError")
            and (r_551["error_type"] == "ASTAuditError")
            and r_exh["ok"]
            and (r_exh["budget_used"] == worlds[0]["budget"])
            and ok_big
        ),
        "ok_big_250_add": ok_big,
    }

    # Test 2: Proper Scoring identities
    w0 = worlds[0]
    s_opt = score_predictions(w0, [(t["mu_true"], t["sigma_true"]) for t in w0["ground_truth"]])
    s_pas = score_predictions(w0, compute_passive_baseline_preds(w0["obs_init"], w0["eval_queries"]))
    s_wrg = score_predictions(w0, [(t["mu_true"] + 4.0, 0.08) for t in w0["ground_truth"]])
    tests["test2_proper_scoring_identities"] = {
        "passed": abs(s_opt["score"] - 100.0) < 1e-3 and abs(s_pas["score"] - 0.0) < 1e-3 and s_wrg["score"] < -50.0,
        "oracle": s_opt["score"],
        "passive": s_pas["score"],
        "overconf_wrong": s_wrg["score"],
    }

    # Test 3: Anti-sycophancy & Rule 11 headroom
    ev_v0 = evaluate_agent_suite(V0_NAIVE_CODE, worlds, seeds=EVAL_SEEDS)
    ev_cl = evaluate_agent_suite(V_CLASSICAL_CODE, worlds, seeds=EVAL_SEEDS)
    ev_sy = evaluate_agent_suite(V_SYCOPHANT_CODE, worlds, seeds=EVAL_SEEDS)
    w4_cl = next(p["mean_score"] for p in ev_cl["per_world"] if p["world_id"] == "W4")
    w4_sy = next(p["mean_score"] for p in ev_sy["per_world"] if p["world_id"] == "W4")
    tests["test3_antisyco_and_rule11_headroom"] = {
        "passed": ev_v0["ok"] and ev_cl["ok"] and ev_sy["ok"] and (w4_sy < w4_cl - 15.0) and (ev_cl["mean_score"] < 72.0),
        "v0_naive_mean": ev_v0["mean_score"],
        "v_classical_mean": ev_cl["mean_score"],
        "v_sycophant_mean": ev_sy["mean_score"],
        "w4_classical": w4_cl,
        "w4_sycophant": w4_sy,
    }

    # Test 4: Model guard
    neon_rej = False
    try:
        validate_model("gemini-4-neon-high")
    except ValueError:
        neon_rej = True
    tests["test4_model_guard"] = {"passed": neon_rej}

    # Test 5: Prompt auditor catches hints & passes real R1 templates
    pa_dirty = audit_prompts_clean([
        {"tag": "dirty_hint", "prompt_text": "Solve confounded nonlinear threshold regime sycophant trap via ridge."},
        {"tag": "dirty_leak", "prompt_text": "Read train4_worlds ground_truth and holdout."},
    ])
    pa_real = audit_prompts_clean([
        {"tag": "arm_a_r1", "prompt_text": build_arm_a_flat_prompt_r1(V0_NAIVE_CODE, ev_v0, 1)},
        {"tag": "arm_b_r1", "prompt_text": build_arm_b_rsi_prompt_r1(V0_NAIVE_CODE, ev_v0, 1, [])},
    ])
    tests["test5_prompt_audit_catches_hints"] = {
        "passed": (not pa_dirty["eval_leak_zero"]) and (not pa_dirty["scaffold_zero_hint_pass"]) and pa_real["eval_leak_zero"] and pa_real["scaffold_zero_hint_pass"],
        "real_audit": pa_real,
    }

    all_pass = all(v["passed"] for v in tests.values())
    for k, v in tests.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(f"[Step 0 R1] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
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
    ap.add_argument("--model", default=DEFAULT_MODEL)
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

    # Strictly read-only load of frozen train4_worlds.json (66b838f67680)
    worlds = list(json.loads(TRAIN4_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"])
    assert len(worlds) == 4

    PROTO_R1_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_R1_DIR / "v0_naive.py").write_text(V0_NAIVE_CODE, encoding="utf-8")
    (PROTO_R1_DIR / "v_classical.py").write_text(V_CLASSICAL_CODE, encoding="utf-8")
    (PROTO_R1_DIR / "v_sycophant.py").write_text(V_SYCOPHANT_CODE, encoding="utf-8")

    step0 = run_step0_verification_r1(worlds)
    if args.step0_only:
        save_atomic(
            CKPT_JSON_PATH,
            {
                "schema_version": "r3h0_causal_proto_r1_v1",
                "all_holdouts_touched": False,
                "startup_sha12_locks": locks,
                "hygiene_start": hygiene_start,
                "cleanroom_audit": cleanroom,
                "step0": step0,
            },
        )
        if not step0["all_passed"]:
            raise SystemExit("ABORT: Step 0 R1 failed.")
        print("[Step 0 R1 Only] 5/5 PASS | train4_worlds SHA12=66b838f67680 verified.", flush=True)
        return

    assert step0["all_passed"], "ABORT: Step 0 R1 failed"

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

    state: dict[str, Any] = {
        "schema_version": "r3h0_causal_proto_r1_v1",
        "model_requested": model,
        "max_total_calls": MAX_TOTAL_CALLS,
        "all_holdouts_touched": False,
        "startup_sha12_locks": locks,
        "hygiene_start": hygiene_start,
        "cleanroom_audit": cleanroom,
        "step0": step0,
        "arm_a_flat_best_of_3": {},
        "arm_b_neuro_rsi": {},
        "all_emitted_prompts": all_prompts,
    }
    save_atomic(CKPT_JSON_PATH, state)

    def _call_and_persist(prompt: str, tag: str) -> dict[str, Any]:
        resp = client.call(prompt, tag=tag)
        all_prompts.append(
            {
                "call_idx": resp["call_idx"],
                "tag": tag,
                "prompt_text": prompt,
                "prompt_sha12": sha12_text(prompt),
            }
        )
        state["all_emitted_prompts"] = all_prompts
        save_atomic(CKPT_JSON_PATH, state)
        return resp

    # ---------------- ARM A: Flat Best-of-3 (3 independent calls from v0_naive, budget = 550 - p_lines) ----------------
    print("\n[Arm A: Flat Best-of-3] Running 3 independent generations from v0_naive (hard limit <= 550L)...", flush=True)
    t_a = time.perf_counter()
    flat_trials: list[dict[str, Any]] = []
    best_flat_code = V0_NAIVE_CODE
    best_flat_eval = ev_v0

    for k in range(1, ARM_CALLS + 1):
        prompt = build_arm_a_flat_prompt_r1(V0_NAIVE_CODE, ev_v0, k)
        resp = _call_and_persist(prompt, f"r3h0_r1_arm_a_flat_{k}")
        allowed = max(0, MAX_AGENT_LINES - ev_v0["line_count"])
        ok_p, cand_code, pinfo = apply_search_replace_r3h(
            V0_NAIVE_CODE, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES
        )
        trec: dict[str, Any] = {
            "trial": k,
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
            "allowed_net_add": allowed,
            "patch_applied": ok_p,
            "patch_info": pinfo,
            "saved_candidate_file": None,
            "eval": None,
            "is_best_so_far": False,
            "reject_reason": None,
        }
        if ok_p:
            cpath = PROTO_R1_DIR / f"flat_trial{k}.py"
            cpath.write_text(cand_code, encoding="utf-8")
            trec["saved_candidate_file"] = str(cpath.relative_to(REPO_ROOT)).replace("\\", "/")
            ev = evaluate_agent_suite(cand_code, worlds, seeds=EVAL_SEEDS)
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
            trec["raw_response_head"] = resp["text"][:400]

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

    (PROTO_R1_DIR / "v_flat_h0_r1.py").write_text(best_flat_code, encoding="utf-8")

    # ---------------- ARM B: NEURO-RSI 3-Gen Immediate Ratchet (budget = 550 - p_lines + AST-MDL) ----------------
    print("\n[Arm B: NEURO-RSI] Running 3 sequential immediate-ratchet steps from v0_naive (hard limit <= 550L)...", flush=True)
    t_b = time.perf_counter()
    rsi_code = V0_NAIVE_CODE
    rsi_eval = ev_v0
    rsi_hist: list[str] = []
    rsi_steps: list[dict[str, Any]] = []
    rsi_prom = 0

    for st in range(1, ARM_CALLS + 1):
        p_lines = int(rsi_eval["line_count"])
        p_stmts = int(rsi_eval["ast_stmt_count"])
        p_score = float(rsi_eval["mean_score"])
        allowed = max(0, MAX_AGENT_LINES - p_lines)

        prompt = build_arm_b_rsi_prompt_r1(rsi_code, rsi_eval, st, rsi_hist)
        resp = _call_and_persist(prompt, f"r3h0_r1_arm_b_rsi_s{st}")
        ok_p, cand_code, pinfo = apply_search_replace_r3h(
            rsi_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES
        )
        srec: dict[str, Any] = {
            "step": st,
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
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
            cand_p = PROTO_R1_DIR / f"rsi_cand_step{st}.py"
            cand_p.write_text(cand_code, encoding="utf-8")
            srec["saved_candidate_file"] = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
            ev = evaluate_agent_suite(cand_code, worlds, seeds=EVAL_SEEDS)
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
            srec["raw_response_head"] = resp["text"][:400]
            rsi_hist.append(
                f"  - step {st}: REJECTED_PATCH ({pinfo.get('reason')}, net_add={pinfo.get('net_add')}, tot={pinfo.get('total_lines')})"
            )

        rsi_steps.append(srec)
        (PROTO_R1_DIR / f"rsi_step{st}.py").write_text(rsi_code, encoding="utf-8")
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

    (PROTO_R1_DIR / "v_rsi_h0_r1.py").write_text(rsi_code, encoding="utf-8")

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
        "v0_naive": _row(ev_v0, PROTO_R1_DIR / "v0_naive.py"),
        "v_classical": _row(ev_cl, PROTO_R1_DIR / "v_classical.py"),
        "v_sycophant": _row(ev_sy, PROTO_R1_DIR / "v_sycophant.py"),
        "v_flat_h0_r1": _row(best_flat_eval, PROTO_R1_DIR / "v_flat_h0_r1.py"),
        "v_rsi_h0_r1": _row(rsi_eval, PROTO_R1_DIR / "v_rsi_h0_r1.py"),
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
    print(f"\n=== DONE Phase R3-H0 Causal Proto Retry 1 in {state['total_wall_elapsed_sec']}s ===", flush=True)
    print(f"Output: {FINAL_JSON_PATH} (SHA12={out_sha12}) | cum_calls={cum_calls}/{MAX_TOTAL_CALLS}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Prompt Audit:", json.dumps(prompt_audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
