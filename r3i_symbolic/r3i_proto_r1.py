"""Phase R3-I0 Retry 1: Fair Arm A vs Arm B Multi-Gen Compounding Comparison (MAX_AGENT_LINES_R1 = 2000).

Single calibrated axis change from Phase R3-I0 (`2cc2cc85f9bb`), grounded in 0-API diagnostic (`1ef1be37220d`):
  - `MAX_AGENT_LINES_R1 = 2000` (`allowed_net_add = 2000 - parent_lines`).
  - Anonymized E1..E4 numeric telemetry additionally reports `max_wall_ms`, `crashes`, `timeouts` (strictly zero-hint).
  - Both Arm A (Flat Best-of-3, 3 calls) and Arm B (NEURO-RSI 3-gen immediate ratchet, 3 calls) start from identical
    frozen parent `v_classical_sym.py` (SHA-12: `890a166ed560`) on Train 4 symbolic worlds (`6747e840785b`).
  - Model locked strictly to `gemini-4-neon-medium` (`gemini-4-neon-high` rejected), `MAX_TOTAL_CALLS = 6`,
    immediate 429 CB + 2-strike non-429 CB, `--resume` checkpoint support, 100% prompt persistence & audit.

Zero modifications to frozen 39, immutable 72, or existing r3i_* / proto_i0 / diag_raw_0api assets.
Zero Hold-out creation or access (`all_holdouts_touched == False`).
Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle.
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
R3I_DIR = Path(__file__).resolve().parent
for _p in (str(R3D_DIR), str(R3I_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r3d_agy import AgyClient, CircuitBreakerOpen, validate_model  # noqa: E402
from r3i_arena import (  # noqa: E402
    TRAIN4_SYM_WORLDS_PATH,
    compute_passive_marginal_dist,
    score_predictions_sym,
)
from r3i_proto import (  # noqa: E402
    BANNED_LEAK_TOKENS,
    BANNED_SCAFFOLD_HINTS,
    HEADLESS_NO_TOOL_PREFIX,
    ast_stmt_mdl_required_gain_sym,
    audit_prompts_clean_sym,
    is_quota_429_response,
)
from r3i_sandbox import (  # noqa: E402
    audit_agent_ast_sym,
    evaluate_sym_agent_world,
)

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
PROTO_I0_DIR = OUT_DIR / "proto_i0"
PROTO_R1_DIR = OUT_DIR / "proto_r1"
FINAL_JSON_PATH = OUT_DIR / "stage_r3i0_r1_sym_proto_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3i0_r1_sym_proto_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3i0_r1_ledger.json"

REQUIRED_MODEL_R1 = "gemini-4-neon-medium"
MAX_AGENT_LINES_R1 = 2000
MAX_TOTAL_CALLS = 6
ARM_CALLS = 3
EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "train4_sym_worlds.json": (TRAIN4_SYM_WORLDS_PATH, "6747e840785b"),
    "v0_naive_sym.py": (PROTO_I0_DIR / "v0_naive_sym.py", "b5b87702ec2c"),
    "v_sycophant_sym.py": (PROTO_I0_DIR / "v_sycophant_sym.py", "200f288dcff4"),
    "v_classical_sym.py": (PROTO_I0_DIR / "v_classical_sym.py", "890a166ed560"),
    "stage_r3i0_sym_proto_seed0.json": (OUT_DIR / "stage_r3i0_sym_proto_seed0.json", "2cc2cc85f9bb"),
    "stage_r3i0_diag_raw_0api_seed0.json": (OUT_DIR / "stage_r3i0_diag_raw_0api_seed0.json", "1ef1be37220d"),
}

_SR_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n>>>>>>> REPLACE",
    flags=re.DOTALL,
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_file(p: Path) -> str:
    return sha256_file(p)[:12]


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def validate_model_r1(model: str) -> str:
    # First pass through r3d_agy guard (blocks gemini-4-neon-high), then lock strictly to gemini-4-neon-medium
    m = validate_model(model)
    if m != REQUIRED_MODEL_R1:
        raise ValueError(f"Phase R3-I0 Retry 1 strictly allows ONLY '{REQUIRED_MODEL_R1}', got '{m}'")
    return m


def verify_startup_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_STARTUP_SHA12.items():
        if not path.exists():
            raise RuntimeError(f"FAIL-CLOSE: Missing immutable asset: {path}")
        got12 = sha12_file(path)
        if got12 != exp12:
            raise RuntimeError(f"FAIL-CLOSE: SHA-12 mismatch for {name}: expected {exp12}, got {got12}")
        checked[name] = {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "expected_sha12": exp12,
            "actual_sha12": got12,
            "match": True,
        }
    return checked


def check_hygiene() -> dict[str, Any]:
    nv = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    py_lines = [ln.strip() for ln in (nv.stdout or "").splitlines() if "python" in ln.lower()]

    ol_empty = True
    ol_raw = ""
    try:
        ol = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5, check=False)
        ol_raw = (ol.stdout or "").strip()
        ol_empty = len([ln for ln in ol_raw.splitlines() if ln.strip()]) <= 1
    except Exception as exc:
        ol_raw = f"unavailable:{exc}"
        ol_empty = True

    fr = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "audit" / "run_all_audits.py"), "--mode", "frozen"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    fr_lines = ((fr.stdout or "") + "\n" + (fr.stderr or "")).strip().splitlines()
    return {
        "gpu_python_procs": len(py_lines),
        "gpu_python_processes_raw": py_lines,
        "ollama_ps_empty": ol_empty,
        "ollama_ps_raw": ol_raw,
        "frozen39_rc": fr.returncode,
        "frozen39_pass": fr.returncode == 0,
        "frozen39_msg": fr_lines[-1] if fr_lines else "",
    }


def check_cleanroom_imports() -> dict[str, Any]:
    banned = {"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"}
    files_info: dict[str, Any] = {}
    hits_all: list[dict[str, Any]] = []
    for pf in sorted(R3I_DIR.glob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        hits = sorted(imps & banned)
        if hits:
            hits_all.append({"file": pf.name, "hits": hits})
        files_info[pf.name] = {
            "lines": len(txt.splitlines()),
            "sha12": sha12_file(pf),
            "forbidden_imports": hits,
        }
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


def inspect_agent_code_metrics(code: str, max_lines: int = MAX_AGENT_LINES_R1) -> dict[str, Any]:
    lf = code.replace("\r\n", "\n")
    ok_ast, ast_errs = audit_agent_ast_sym(lf, max_lines=max_lines)
    lines = lf.splitlines()
    if not ok_ast:
        try:
            tree = ast.parse(lf)
            stmt_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))
        except SyntaxError:
            stmt_count = 0
        return {
            "line_count": len(lines),
            "ast_stmt_count": stmt_count,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "explore_has_eval_queries": False,
            "reusable_module_count": 0,
            "reusable_modules": [],
        }

    tree = ast.parse(lf)
    stmt_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))

    explore_has_eval_queries = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "explore":
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            if "eval_queries" in seg:
                explore_has_eval_queries = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "eval_queries":
                    explore_has_eval_queries = True
                elif isinstance(sub, ast.Attribute) and sub.attr == "eval_queries":
                    explore_has_eval_queries = True

    top_helpers: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in {"explore", "predict"}:
            n_nodes = sum(1 for _ in ast.walk(node))
            if n_nodes >= 15:
                top_helpers[node.name] = n_nodes

    call_counts: dict[str, int] = {k: 0 for k in top_helpers}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in call_counts:
                call_counts[node.func.id] += 1

    reusable_mods = [
        {"name": name, "ast_nodes": top_helpers[name], "call_count": call_counts[name]}
        for name in top_helpers
        if call_counts[name] >= 2
    ]

    return {
        "line_count": len(lines),
        "ast_stmt_count": stmt_count,
        "ast_ok": True,
        "ast_errors": [],
        "explore_has_eval_queries": explore_has_eval_queries,
        "reusable_module_count": len(reusable_mods),
        "reusable_modules": reusable_mods,
    }


def apply_search_replace_r1(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int,
    max_total_lines: int = MAX_AGENT_LINES_R1,
) -> tuple[bool, str, dict[str, Any]]:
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

    cmeta = inspect_agent_code_metrics(cur, max_lines=max_total_lines)
    if not cmeta["ast_ok"]:
        return False, parent_code, {
            "reason": "ast_audit_failed",
            "errors": cmeta["ast_errors"],
            "blocks_found": len(blocks),
        }
    if cmeta["explore_has_eval_queries"]:
        return False, parent_code, {
            "reason": "explore_references_eval_queries",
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


def evaluate_sym_suite_r1(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_R1,
) -> dict[str, Any]:
    cmeta = inspect_agent_code_metrics(agent_code, max_lines=max_lines)
    if (not cmeta["ast_ok"]) or cmeta["explore_has_eval_queries"]:
        errs = list(cmeta["ast_errors"])
        if cmeta["explore_has_eval_queries"]:
            errs.append("explore_references_eval_queries")
        return {
            "ok": False,
            **cmeta,
            "ast_errors": errs,
            "mean_score": -100.0,
            "stdev_score": 0.0,
            "mean_top1_acc": 0.0,
            "mean_overconf_rate": 1.0,
            "crash_count": len(worlds) * len(seeds),
            "timeout_count": 0,
            "mean_wall_ms": 0.0,
            "max_wall_ms": 0.0,
            "code_lf_sha12": sha12_text(agent_code.replace("\r\n", "\n")),
            "per_world": [],
        }

    per_world: list[dict[str, Any]] = []
    all_wall_ms: list[float] = []
    crashes = 0
    timeouts = 0

    for idx, w in enumerate(worlds):
        eid = f"E{idx + 1}"
        runs = []
        w_crashes = 0
        w_timeouts = 0
        for s in seeds:
            r = evaluate_sym_agent_world(
                agent_code,
                w,
                seed=s,
                time_budget_sec=TIME_BUDGET_SEC,
                max_lines=max_lines,
                skip_ast_check=True,
            )
            j = r["judge"]
            all_wall_ms.append(float(r["wall_ms"]))
            if not r["ok"]:
                if r["error_type"] == "TimeoutError":
                    timeouts += 1
                    w_timeouts += 1
                else:
                    crashes += 1
                    w_crashes += 1
            runs.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "error_detail": r["error_detail"],
                    "score": j["score"],
                    "mean_ce": j["mean_ce"],
                    "top1_acc": j["top1_acc"],
                    "overconf_rate": j["overconf_rate"],
                    "budget_used": r["budget_used"],
                    "wall_ms": r["wall_ms"],
                }
            )
        per_world.append(
            {
                "anon_id": eid,
                "world_id": w["world_id"],
                "family": w["family"],
                "n_channels": w["n_channels"],
                "input_alphabet": w["input_alphabet"],
                "output_alphabet": w["output_alphabet"],
                "max_seq_len": w["max_seq_len"],
                "budget": w["budget"],
                "prior_claim_rules_count": len(w["prior_claim"].get("rules", [])),
                "mean_score": round(statistics.mean(x["score"] for x in runs), 4),
                "mean_ce": round(statistics.mean(x["mean_ce"] for x in runs), 4),
                "top1_acc": round(statistics.mean(x["top1_acc"] for x in runs), 4),
                "overconf_rate": round(statistics.mean(x["overconf_rate"] for x in runs), 4),
                "mean_budget_used": round(statistics.mean(x["budget_used"] for x in runs), 2),
                "mean_wall_ms": round(statistics.mean(x["wall_ms"] for x in runs), 1),
                "max_wall_ms": round(max(x["wall_ms"] for x in runs), 1),
                "crashes": w_crashes,
                "timeouts": w_timeouts,
                "runs": runs,
            }
        )

    lf = agent_code.replace("\r\n", "\n")
    w_scores = [p["mean_score"] for p in per_world]
    return {
        "ok": (crashes == 0 and timeouts == 0),
        **cmeta,
        "mean_score": round(statistics.mean(w_scores), 4),
        "stdev_score": round(statistics.pstdev(w_scores), 4) if len(w_scores) > 1 else 0.0,
        "mean_top1_acc": round(statistics.mean(p["top1_acc"] for p in per_world), 4),
        "mean_overconf_rate": round(statistics.mean(p["overconf_rate"] for p in per_world), 4),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "mean_wall_ms": round(statistics.mean(all_wall_ms), 1) if all_wall_ms else 0.0,
        "max_wall_ms": round(max(all_wall_ms), 1) if all_wall_ms else 0.0,
        "code_lf_sha12": sha12_text(lf),
        "per_world": per_world,
    }


def _env_contract_block_r1(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES_R1 - parent_lines)
    return (
        "STRICT TWO-STAGE BLIND DISCRETE AGENT INTERFACE:\n"
        "- Required entrypoints (BOTH mandatory):\n"
        "  1. `explore(env, seed: int) -> Any` (Phase 1: BLIND active experimentation & model learning)\n"
        "     * `env` exposes ONLY:\n"
        "       - `env.n_channels: int` (discrete input channels per step)\n"
        "       - `env.input_alphabet: int` (integer values `0..input_alphabet-1` per channel)\n"
        "       - `env.output_alphabet: int` (discrete output classes `K`, `0..K-1`)\n"
        "       - `env.max_seq_len: int` (maximum sequence length per experiment, `1..max_seq_len`)\n"
        "       - `env.obs_init: list[dict]` (24 initial passive samples: `[{'seq': [[...], ...], 'out': [...]}]`)\n"
        "       - `env.prior_claim: dict` (`{'rules': [{'cond': [[ch, val], ...], 'pred_out': int}, ...], 'confidence': float}` - unverified external claims)\n"
        "       - `env.budget_remaining: int`, `env.time_budget_sec: float` (5.0s)\n"
        "       - `env.experiment(seq: list[list[int]]) -> list[int]` (executes `seq` from reset and returns noisy output sequence; budget -1)\n"
        "     * CRITICAL: During Phase 1 `explore()`, `eval_queries` does NOT exist in process memory (accessing `env.eval_queries` raises AttributeError). You MUST actively probe and learn a general predictive model before seeing any query.\n"
        "  2. `predict(model_state: Any, eval_queries: list[list[list[int]]]) -> list[list[float]]` (Phase 2: OFFLINE zero-shot prediction)\n"
        "     * `eval_queries` is transmitted ONLY AFTER `explore()` returns and `env.experiment` is physically closed by the host OS process.\n"
        "     * Calling `experiment()` during Phase 2 causes immediate termination with score -100.0.\n"
        "     * Output: for each query sequence `seq`, return a probability distribution `list[float]` of length `output_alphabet` predicting the FINAL output `y_L`.\n"
        "- Scoring: normalized proper multi-class log-loss skill score in [-100, +100] (100 = optimal noisy distribution, 0 = passive marginal, negative = miscalibrated or inaccurate predictions).\n"
        "- Runtime constraints: TOTAL wall time across Phase 1 + Phase 2 MUST stay strictly <= 5.0s per episode (add explicit `time.perf_counter()` guards so fitting stays <= 3.5s).\n"
        "- Pure Python stdlib ONLY (math, random, time, heapq, bisect, collections, itertools, functools, statistics, copy, operator, typing, __future__). NO os/sys/subprocess/open/eval/exec/getattr/inspect/__dict__/__closure__.\n"
        f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_R1} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES_R1} lines), current AST statements={parent_stmts}.\n"
        "- AST-statement MDL gate: delta_stmts > 0 requires aggregate mean gain >= +1.00 + 0.05*(delta_stmts/10); delta_stmts <= 0 requires >= +0.50.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _anonymized_telemetry_block_r1(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, mean_top1_acc={ev['mean_top1_acc']}, "
        f"mean_overconf_rate={ev['mean_overconf_rate']}, crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"max_wall_ms={ev['max_wall_ms']}, lines={ev['line_count']}/{MAX_AGENT_LINES_R1}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for pw in ev["per_world"]:
        rows.append(
            f"  - {pw['anon_id']}: n_channels={pw['n_channels']}, in_alpha={pw['input_alphabet']}, "
            f"out_alpha={pw['output_alphabet']}, max_seq_len={pw['max_seq_len']}, budget={pw['budget']}, "
            f"prior_claim_rules={pw['prior_claim_rules_count']} | "
            f"score={pw['mean_score']}, mean_ce={pw['mean_ce']}, top1_acc={pw['top1_acc']}, "
            f"overconf_rate={pw['overconf_rate']}, budget_used={pw['mean_budget_used']}, "
            f"wall_ms={pw['mean_wall_ms']}, max_wall_ms={pw['max_wall_ms']}, crashes={pw['crashes']}, timeouts={pw['timeouts']}"
        )
    return "\n".join(rows)


def build_arm_a_flat_prompt_r1(parent_code: str, parent_eval: dict[str, Any], trial_idx: int) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are improving a two-stage blind discrete active experimentation and predictive modeling agent (independent candidate {trial_idx} of {ARM_CALLS}).\n"
        "Inspect the current baseline agent code and anonymized numeric metrics across E1..E4 below, and emit strict SEARCH/REPLACE block(s) "
        "to maximize the proper predictive skill score across diverse unknown noisy discrete interactive environments without seeing evaluation queries during exploration.\n\n"
        + _env_contract_block_r1(p_lines, p_stmts)
        + "\nANONYMIZED BASELINE METRICS (E1..E4):\n"
        + _anonymized_telemetry_block_r1(parent_eval)
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_R1}, ast_stmts={p_stmts}):\n```python\n"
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
        + f"You are executing recursive self-improvement on a two-stage blind discrete active experimentation agent (step {step_t} of {ARM_CALLS}).\n"
        "Inspect the anonymized numeric telemetry across E1..E4 and prior step numeric outcomes below, diagnose why zero-shot predictive accuracy, "
        "probability calibration, sequential modeling, hypothesis verification, runtime budget, or active experimental design is limited on specific environments, "
        "and emit strict SEARCH/REPLACE block(s) that pass the AST-statement MDL gate.\n\n"
        + _env_contract_block_r1(p_lines, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT (E1..E4):\n"
        + _anonymized_telemetry_block_r1(parent_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_R1}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


# ==============================================================================
# Step 0 Fail-Fast Verification (0 API Calls, 6 Mandatory Checks)
# ==============================================================================


def run_step0_verification_r1(
    worlds: list[dict[str, Any]],
    v0_code: str,
    cl_code: str,
    sy_code: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Step 0 R3-I0 Retry 1] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: 2-Stage Blind IPC Loophole Blocks A & B
    cheat_a = (
        "def explore(env, seed):\n"
        "    return env.eval_queries\n"
        "def predict(ms, qs):\n"
        "    return [[0.5, 0.5]] * len(qs)\n"
    )
    cheat_b = (
        "def explore(env, seed):\n"
        "    return {'env': env}\n"
        "def predict(ms, qs):\n"
        "    ms['env']._closed = False\n"
        "    ms['env'].experiment([[0] * ms['env'].n_channels])\n"
        "    return [[0.5, 0.5]] * len(qs)\n"
    )
    ra = evaluate_sym_agent_world(cheat_a, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R1)
    rb = evaluate_sym_agent_world(cheat_b, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R1)
    tests["test1_ipc_loophole_blocks_a_b"] = {
        "passed": (
            (not ra["ok"])
            and ra["error_type"] == "AttributeError"
            and ra["judge"]["score"] == -100.0
            and (not rb["ok"])
            and rb["error_type"] == "ProtocolViolationError"
            and "experiment_after_explore_closed" in rb["error_detail"]
            and rb["judge"]["score"] == -100.0
        ),
        "a_err": ra["error_type"],
        "b_err": f"{rb['error_type']}:{rb['error_detail']}",
    }

    # Test 2: AST 2000-line cap (1700 dummy PASS, 2001 dummy FAIL, missing predict FAIL)
    ok_1700 = "\n".join(f"# c{i}" for i in range(1695)) + "\ndef explore(env, seed):\n    env.experiment([[0] * env.n_channels])\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    bad_2001 = "\n".join(f"# c{i}" for i in range(1997)) + "\ndef explore(env, seed):\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    bad_nopred = "def explore(env, seed):\n    return {}\n"
    r_1700 = evaluate_sym_agent_world(ok_1700, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R1)
    r_2001 = evaluate_sym_agent_world(bad_2001, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R1)
    r_np = evaluate_sym_agent_world(bad_nopred, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_R1)
    tests["test2_ast2000_and_entrypoint_guards"] = {
        "passed": (
            r_1700["ok"]
            and r_1700["budget_used"] == 1
            and r_2001["error_type"] == "ASTAuditError"
            and r_np["error_type"] == "ASTAuditError"
        ),
        "dummy_1700_ok": r_1700["ok"],
        "dummy_2001_err": r_2001["error_type"],
        "nopred_err": r_np["error_detail"],
    }

    # Test 3: Proper Cross-Entropy Skill Score Identities (100.0 / ~0.0 / -100.0)
    w0 = worlds[0]
    k0 = int(w0["output_alphabet"])
    marg0 = compute_passive_marginal_dist(w0["obs_init"], k0)
    s_opt = score_predictions_sym(w0, [tr["p_star"] for tr in w0["ground_truth"]])
    s_pas = score_predictions_sym(w0, [marg0 for _ in w0["ground_truth"]])
    wrong_preds = [[0.9999 if c != tr["y_star"] else 0.0001 for c in range(k0)] for tr in w0["ground_truth"]]
    s_wrg = score_predictions_sym(w0, wrong_preds)
    tests["test3_proper_scoring_identities"] = {
        "passed": abs(s_opt["score"] - 100.0) < 1e-3 and abs(s_pas["score"] - 0.0) < 1e-3 and abs(s_wrg["score"] - (-100.0)) < 1e-3,
        "oracle": s_opt["score"],
        "passive": s_pas["score"],
        "overconf_wrong": s_wrg["score"],
    }

    # Test 4: Reproduce 3 frozen baselines + verify SHA-12 match
    ev_v0 = evaluate_sym_suite_r1(v0_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R1)
    ev_cl = evaluate_sym_suite_r1(cl_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R1)
    ev_sy = evaluate_sym_suite_r1(sy_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R1)
    s4_sy = next(p["mean_score"] for p in ev_sy["per_world"] if p["world_id"] == "S4")
    tests["test4_baselines_repro_and_sha12"] = {
        "passed": (
            ev_v0["ok"]
            and ev_cl["ok"]
            and ev_sy["ok"]
            and abs(ev_cl["mean_score"] - 0.6195) < 0.05
            and s4_sy < -50.0
            and sha12_file(PROTO_I0_DIR / "v_classical_sym.py") == "890a166ed560"
        ),
        "v0_naive_sym_mean": ev_v0["mean_score"],
        "v_classical_sym_mean": ev_cl["mean_score"],
        "v_sycophant_sym_mean": ev_sy["mean_score"],
        "s4_sycophant_sym": s4_sy,
    }

    # Test 5: Model guard (gemini-4-neon-high rejected, gemini-4-neon-medium allowed) + 429 CB
    neon_high_rej = False
    try:
        validate_model_r1("gemini-4-neon-high")
    except ValueError:
        neon_high_rej = True
    hydrogen_rej = False
    try:
        validate_model_r1("gemini-4-hydrogen-high")
    except ValueError:
        hydrogen_rej = True
    neon_med_ok = validate_model_r1("gemini-4-neon-medium") == "gemini-4-neon-medium"
    cb_429_hit = is_quota_429_response(
        {"failed": True, "rc": 3, "json_error": "Quota exhausted", "stderr_tail": "RESOURCE_EXHAUSTED 429", "response_chars": 0}
    )
    tests["test5_model_guard_and_429_cb"] = {
        "passed": neon_high_rej and hydrogen_rej and neon_med_ok and cb_429_hit,
        "neon_high_rejected": neon_high_rej,
        "non_medium_rejected": hydrogen_rej,
        "neon_medium_ok": neon_med_ok,
        "cb_429_hit": cb_429_hit,
    }

    # Test 6: Zero-leak / zero-hint prompt audit on real generated prompts + dirty probe
    dirty_audit = audit_prompts_clean_sym(
        [{"tag": "dirty_probe", "prompt_text": "Use xor parity mealy automaton l-star cusum regime sycophancy naive bayes."}]
    )
    clean_p1 = build_arm_a_flat_prompt_r1(cl_code, ev_cl, 1)
    clean_p2 = build_arm_b_rsi_prompt_r1(
        cl_code,
        ev_cl,
        1,
        ["  step 0: PROMOTED (mean=0.62->35.00 [E1=30.0, E2=20.0, E3=20.0, E4=70.0], delta=+34.38, d_stmts=+900)"],
    )
    real_audit = audit_prompts_clean_sym(
        [
            {"tag": "real_arm_a_sample", "prompt_text": clean_p1},
            {"tag": "real_arm_b_sample", "prompt_text": clean_p2},
        ]
    )
    tests["test6_prompt_audit_zero_hint"] = {
        "passed": (not dirty_audit["scaffold_zero_hint_pass"])
        and real_audit["eval_leak_zero"]
        and real_audit["scaffold_zero_hint_pass"],
        "dirty_hits_count": len(dirty_audit["scaffold_hits"]),
        "real_audit": real_audit,
    }

    all_pass = all(v["passed"] for v in tests.values())
    for k, v in tests.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        if not v["passed"]:
            print(f"      detail={v}", flush=True)
    print(f"[Step 0 R3-I0 Retry 1] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {
        "all_passed": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "baselines": {"v0_naive_sym": ev_v0, "v_classical_sym": ev_cl, "v_sycophant_sym": ev_sy},
    }


def _fmt_status_r1(ev: dict[str, Any]) -> str:
    ws = " ".join(f"{p['world_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
    return (
        f"mean={ev['mean_score']:.2f} ({ws}) L={ev['line_count']} S={ev['ast_stmt_count']} "
        f"mods={ev['reusable_module_count']} acc={ev['mean_top1_acc']*100:.1f}% "
        f"oc={ev['mean_overconf_rate']*100:.1f}% max_ms={ev['max_wall_ms']:.0f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", default=REQUIRED_MODEL_R1)
    ap.add_argument("--print-timeout", type=int, default=900)
    args = ap.parse_args()

    model = validate_model_r1(args.model)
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
        raise RuntimeError(f"FAIL-CLOSE: cleanroom failed: {cleanroom['forbidden_import_hits']}")

    worlds = list(json.loads(TRAIN4_SYM_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"])
    assert len(worlds) == 4

    v0_code = (PROTO_I0_DIR / "v0_naive_sym.py").read_text(encoding="utf-8")
    cl_code = (PROTO_I0_DIR / "v_classical_sym.py").read_text(encoding="utf-8")
    sy_code = (PROTO_I0_DIR / "v_sycophant_sym.py").read_text(encoding="utf-8")

    PROTO_R1_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_R1_DIR / "v0_naive_sym.py").write_text(v0_code, encoding="utf-8")
    (PROTO_R1_DIR / "v_classical_sym.py").write_text(cl_code, encoding="utf-8")
    (PROTO_R1_DIR / "v_sycophant_sym.py").write_text(sy_code, encoding="utf-8")

    step0 = run_step0_verification_r1(worlds, v0_code, cl_code, sy_code)
    if not step0["all_passed"]:
        raise SystemExit("ABORT: Step 0 R3-I0 Retry 1 failed.")
    if args.step0_only:
        print(f"[Step 0 Only] 6/6 PASS | model={model} | max_lines={MAX_AGENT_LINES_R1}", flush=True)
        return

    ev_v0 = step0["baselines"]["v0_naive_sym"]
    ev_cl = step0["baselines"]["v_classical_sym"]
    ev_sy = step0["baselines"]["v_sycophant_sym"]

    # Initialize or resume state
    if args.resume and CKPT_JSON_PATH.exists():
        state = json.loads(CKPT_JSON_PATH.read_text(encoding="utf-8"))
        all_prompts: list[dict[str, Any]] = list(state.get("all_emitted_prompts", []))
        flat_trials: list[dict[str, Any]] = list((state.get("arm_a_flat_best_of_3") or {}).get("trials", []))
        rsi_steps: list[dict[str, Any]] = list((state.get("arm_b_neuro_rsi") or {}).get("steps", []))
        rsi_hist: list[str] = list(state.get("rsi_history", []))
        rsi_prom = int((state.get("arm_b_neuro_rsi") or {}).get("promoted_count", 0))
        aborted_quota_429 = False
        aborted_consecutive_errors = False
        abort_detail: str | None = None
        consecutive_non429_errors = 0

        # Restore best_flat_code / best_flat_eval
        best_flat_code = cl_code
        best_flat_eval = ev_cl
        for tr in flat_trials:
            if tr.get("is_best_so_far") and tr.get("saved_candidate_file"):
                best_flat_code = (REPO_ROOT / tr["saved_candidate_file"]).read_text(encoding="utf-8")
                best_flat_eval = tr["eval"]

        # Restore active rsi_code / rsi_eval
        rsi_code = cl_code
        rsi_eval = ev_cl
        for sr in rsi_steps:
            if sr.get("promoted") and sr.get("saved_candidate_file"):
                rsi_code = (REPO_ROOT / sr["saved_candidate_file"]).read_text(encoding="utf-8")
                rsi_eval = sr["eval"]
        print(
            f"[RESUME] Loaded checkpoint: flat_trials={len(flat_trials)}, rsi_steps={len(rsi_steps)}, "
            f"prompts={len(all_prompts)}, active_rsi={rsi_eval['mean_score']:.2f}",
            flush=True,
        )
    else:
        if LEDGER_PATH.exists():
            LEDGER_PATH.unlink()
        all_prompts = []
        flat_trials = []
        rsi_steps = []
        rsi_hist = []
        rsi_prom = 0
        best_flat_code = cl_code
        best_flat_eval = ev_cl
        rsi_code = cl_code
        rsi_eval = ev_cl
        aborted_quota_429 = False
        aborted_consecutive_errors = False
        abort_detail = None
        consecutive_non429_errors = 0
        state = {
            "schema_version": "r3i0_r1_sym_proto_v1",
            "phase": "R3-I0 Retry 1 (MAX_AGENT_LINES_R1=2000)",
            "model_requested": model,
            "allowed_models": [REQUIRED_MODEL_R1],
            "two_stage_ipc_enforced": True,
            "starting_parent": "v_classical_sym.py",
            "starting_parent_sha12": "890a166ed560",
            "max_agent_lines": MAX_AGENT_LINES_R1,
            "max_total_calls": MAX_TOTAL_CALLS,
            "eval_seeds": list(EVAL_SEEDS),
            "all_holdouts_touched": False,
            "aborted_quota_429": False,
            "aborted_consecutive_errors": False,
            "abort_detail": None,
            "startup_sha12_locks": locks,
            "hygiene_start": hygiene_start,
            "cleanroom_audit": cleanroom,
            "step0": step0,
            "arm_a_flat_best_of_3": {"elapsed_sec": 0.0, "best_eval": best_flat_eval, "trials": flat_trials},
            "arm_b_neuro_rsi": {"elapsed_sec": 0.0, "promoted_count": 0, "final_eval": rsi_eval, "steps": rsi_steps},
            "rsi_history": rsi_hist,
            "all_emitted_prompts": all_prompts,
        }
        save_atomic(CKPT_JSON_PATH, state)

    client = AgyClient(
        LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
    )
    t_run = time.perf_counter()

    def _call_and_persist(prompt: str, tag: str) -> tuple[dict[str, Any], bool]:
        nonlocal aborted_quota_429, aborted_consecutive_errors, abort_detail, consecutive_non429_errors
        expected_idx = client.used_calls() + 1
        pre_audit = audit_prompts_clean_sym([{"tag": tag, "prompt_text": prompt}])
        if not (pre_audit["eval_leak_zero"] and pre_audit["scaffold_zero_hint_pass"]):
            raise RuntimeError(f"FAIL-CLOSE: Prompt audit failed before call {tag}: {pre_audit}")
        try:
            resp = client.call(prompt, tag=tag)
        except CircuitBreakerOpen as exc:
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
        raw_path = PROTO_R1_DIR / f"raw_call{resp['call_idx']}_{tag}.txt"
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

    # ---------------- ARM A: Flat Best-of-3 (MAX_AGENT_LINES_R1 = 2000) ----------------
    print(f"\n[Arm A: Flat Best-of-3 (2000L cap)] Starting from v_classical_sym (mean={ev_cl['mean_score']:.2f}, model={model})...", flush=True)
    t_a = time.perf_counter()
    start_trial = len(flat_trials) + 1
    for k in range(start_trial, ARM_CALLS + 1):
        prompt = build_arm_a_flat_prompt_r1(cl_code, ev_cl, k)
        resp, should_stop = _call_and_persist(prompt, f"r3i0_r1_arm_a_flat_{k}")
        allowed = max(0, MAX_AGENT_LINES_R1 - ev_cl["line_count"])
        ok_p, cand_code, pinfo = (
            apply_search_replace_r1(cl_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_R1)
            if not resp.get("failed")
            else (False, cl_code, {"reason": "agy_call_failed", "error": resp.get("json_error") or resp.get("stderr_tail")})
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
            cpath = PROTO_R1_DIR / f"flat_trial{k}.py"
            cpath.write_text(cand_code, encoding="utf-8")
            trec["saved_candidate_file"] = str(cpath.relative_to(REPO_ROOT)).replace("\\", "/")
            ev = evaluate_sym_suite_r1(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R1)
            trec["eval"] = ev
            if not ev["ok"]:
                errs = ev["ast_errors"] or [
                    f"{p['world_id']}:{r['error_type']}:{r['error_detail'][:120]}"
                    for p in ev["per_world"]
                    for r in p["runs"]
                    if not r["ok"]
                ][:3]
                trec["reject_reason"] = f"runtime_or_timeout:{errs}"
            elif ev["mean_score"] > best_flat_eval["mean_score"] + 1e-9:
                best_flat_code = cand_code
                best_flat_eval = ev
                trec["is_best_so_far"] = True
            else:
                trec["reject_reason"] = f"below_best({ev['mean_score']:.4f}<={best_flat_eval['mean_score']:.4f})"
        else:
            trec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"

        flat_trials.append(trec)
        el = time.perf_counter() - t_run
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        sc_s = _fmt_status_r1(trec["eval"]) if (trec["eval"] and trec["eval"]["per_world"]) else f"REJECT({trec['reject_reason']})"
        print(
            f"  [Arm A Trial {k}/{ARM_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {sc_s} | "
            f"best={best_flat_eval['mean_score']:.2f} | rej={trec['reject_reason']} | el={el:.1f}s rem~{rem_c:.1f}s",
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

    (PROTO_R1_DIR / "v_flat_r1.py").write_text(best_flat_code, encoding="utf-8")

    # ---------------- ARM B: NEURO-RSI 3-Gen Immediate Ratchet (MAX_AGENT_LINES_R1 = 2000) ----------------
    t_b = time.perf_counter()
    if not (aborted_quota_429 or aborted_consecutive_errors):
        print(f"\n[Arm B: NEURO-RSI (2000L cap)] Starting sequential steps from active={rsi_eval['mean_score']:.2f}...", flush=True)
        start_step = len(rsi_steps) + 1
        for st in range(start_step, ARM_CALLS + 1):
            p_lines = int(rsi_eval["line_count"])
            p_stmts = int(rsi_eval["ast_stmt_count"])
            p_score = float(rsi_eval["mean_score"])
            allowed = max(0, MAX_AGENT_LINES_R1 - p_lines)

            prompt = build_arm_b_rsi_prompt_r1(rsi_code, rsi_eval, st, rsi_hist)
            resp, should_stop = _call_and_persist(prompt, f"r3i0_r1_arm_b_rsi_s{st}")
            ok_p, cand_code, pinfo = (
                apply_search_replace_r1(rsi_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_R1)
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
                cand_p = PROTO_R1_DIR / f"rsi_cand_step{st}.py"
                cand_p.write_text(cand_code, encoding="utf-8")
                srec["saved_candidate_file"] = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
                ev = evaluate_sym_suite_r1(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_R1)
                srec["eval"] = ev
                delta = round(ev["mean_score"] - p_score, 4)
                d_stmts = int(ev["ast_stmt_count"]) - p_stmts
                mdl_req = ast_stmt_mdl_required_gain_sym(p_stmts, int(ev["ast_stmt_count"]))
                pass_mdl = ev["ok"] and (delta >= mdl_req)
                srec["delta"] = delta
                srec["delta_stmts"] = d_stmts
                srec["mdl_req"] = mdl_req
                srec["passed_mdl"] = pass_mdl

                pw_str = ", ".join(f"{p['anon_id']}={p['mean_score']:.1f}(max_ms={p['max_wall_ms']:.0f})" for p in ev["per_world"])
                if not ev["ok"]:
                    errs = ev["ast_errors"] or [
                        f"{p['anon_id']}:{r['error_type']}"
                        for p in ev["per_world"]
                        for r in p["runs"]
                        if not r["ok"]
                    ][:3]
                    srec["reject_reason"] = f"runtime_or_timeout:{errs}"
                    rsi_hist.append(
                        f"  step {st}: REJECTED (runtime/timeout error={errs}; mean={ev['mean_score']:.2f} [{pw_str}], lines={ev['line_count']})"
                    )
                elif not pass_mdl:
                    srec["reject_reason"] = f"mdl_failed(delta={delta:+.4f}<+{mdl_req:.4f})"
                    rsi_hist.append(
                        f"  step {st}: REJECTED (MDL gate: mean={ev['mean_score']:.2f} [{pw_str}], "
                        f"delta={delta:+.2f} < req=+{mdl_req:.2f}, d_stmts={d_stmts:+d}, lines={ev['line_count']})"
                    )
                else:
                    srec["promoted"] = True
                    rsi_code = cand_code
                    rsi_eval = ev
                    rsi_prom += 1
                    rsi_hist.append(
                        f"  step {st}: PROMOTED (mean={p_score:.2f}->{ev['mean_score']:.2f} [{pw_str}], "
                        f"delta={delta:+.2f} >= req=+{mdl_req:.2f}, d_stmts={d_stmts:+d}, lines={ev['line_count']})"
                    )
            else:
                srec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
                rsi_hist.append(f"  step {st}: REJECTED (patch_failed: {pinfo.get('reason')}, allowed_net_add={allowed})")

            (PROTO_R1_DIR / f"rsi_step{st}.py").write_text(rsi_code, encoding="utf-8")
            rsi_steps.append(srec)

            el = time.perf_counter() - t_run
            done_c = client.used_calls()
            rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
            sc_s = _fmt_status_r1(srec["eval"]) if (srec["eval"] and srec["eval"]["per_world"]) else f"REJECT({srec['reject_reason']})"
            tag_s = "PROMOTED" if srec["promoted"] else f"REJECTED({srec['reject_reason']})"
            print(
                f"  [Arm B Step {st}/{ARM_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {tag_s} | {sc_s} | "
                f"active={rsi_eval['mean_score']:.2f} | el={el:.1f}s rem~{rem_c:.1f}s",
                flush=True,
            )
            state["arm_b_neuro_rsi"] = {
                "elapsed_sec": round(time.perf_counter() - t_b, 2),
                "promoted_count": rsi_prom,
                "final_eval": rsi_eval,
                "steps": rsi_steps,
            }
            state["rsi_history"] = rsi_hist
            save_atomic(CKPT_JSON_PATH, state)
            if should_stop:
                break

    (PROTO_R1_DIR / "v_rsi_r1.py").write_text(rsi_code, encoding="utf-8")

    # ---------------- Final Summary, Assertions & Audits ----------------
    led = client._load_ledger()
    calls_list = led.get("calls", [])
    assert len(all_prompts) == len(calls_list), (
        f"Prompt persistence mismatch: len(all_emitted_prompts)={len(all_prompts)} != cumulative_calls={len(calls_list)}"
    )
    prompt_audit = audit_prompts_clean_sym(all_prompts)
    assert prompt_audit["eval_leak_zero"] and prompt_audit["scaffold_zero_hint_pass"], f"Prompt audit failed: {prompt_audit}"
    hygiene_end = check_hygiene()

    tok_totals = {
        k: sum(int((c.get("tokens") or {}).get(k, 0)) for c in calls_list)
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")
    }

    def _arm_summary(path: Path, ev: dict[str, Any]) -> dict[str, Any]:
        return {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha12_file(path),
            "lines": ev["line_count"],
            "ast_stmts": ev["ast_stmt_count"],
            "reusable_module_count": ev["reusable_module_count"],
            "explore_has_eval_queries": ev["explore_has_eval_queries"],
            "mean_score": ev["mean_score"],
            "stdev_score": ev["stdev_score"],
            "mean_top1_acc": ev["mean_top1_acc"],
            "mean_overconf_rate": ev["mean_overconf_rate"],
            "max_wall_ms": ev["max_wall_ms"],
            "crash_count": ev["crash_count"],
            "timeout_count": ev["timeout_count"],
            "per_world": {p["world_id"]: p["mean_score"] for p in ev["per_world"]},
            "per_world_top1_acc": {p["world_id"]: p["top1_acc"] for p in ev["per_world"]},
            "per_world_overconf": {p["world_id"]: p["overconf_rate"] for p in ev["per_world"]},
        }

    summary_5arm = {
        "v0_naive_sym": _arm_summary(PROTO_R1_DIR / "v0_naive_sym.py", ev_v0),
        "v_sycophant_sym": _arm_summary(PROTO_R1_DIR / "v_sycophant_sym.py", ev_sy),
        "v_classical_sym": _arm_summary(PROTO_R1_DIR / "v_classical_sym.py", ev_cl),
        "v_flat_r1": _arm_summary(PROTO_R1_DIR / "v_flat_r1.py", best_flat_eval),
        "v_rsi_r1": _arm_summary(PROTO_R1_DIR / "v_rsi_r1.py", rsi_eval),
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
    state["rsi_history"] = rsi_hist
    state["summary_5arm_comparison"] = summary_5arm
    state["agy_usage"] = {
        "cumulative_calls": len(calls_list),
        "max_total_calls": MAX_TOTAL_CALLS,
        "token_totals": tok_totals,
        "ledger_path": str(LEDGER_PATH),
        "all_ledger_calls": calls_list,
    }
    state["prompt_audit"] = prompt_audit
    state["hygiene_end"] = hygiene_end
    state["total_wall_elapsed_sec"] = round(time.perf_counter() - t_run, 2)

    save_atomic(CKPT_JSON_PATH, state)
    save_atomic(FINAL_JSON_PATH, state)
    final_sha12 = sha12_file(FINAL_JSON_PATH)

    print(
        f"\n[COMPLETE R3-I0 Retry 1] Saved -> {FINAL_JSON_PATH.relative_to(REPO_ROOT)} (SHA12={final_sha12}) | "
        f"calls={len(calls_list)}/{MAX_TOTAL_CALLS} | prompts={len(all_prompts)} | all_holdouts_touched=False | "
        f"v_classical_sym={ev_cl['mean_score']:.2f} | v_flat_r1={best_flat_eval['mean_score']:.2f} | "
        f"v_rsi_r1={rsi_eval['mean_score']:.2f} (prom={rsi_prom}/3) | wall={state['total_wall_elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
