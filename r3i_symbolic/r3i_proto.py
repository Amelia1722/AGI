"""Phase R3-I0 Discrete Symbolic Active World-Model Induction & Non-Sycophancy RSI Prototype (`r3i_proto.py`).

- Strict 2-Stage Blind IPC Physical Isolation via `r3i_sandbox.py`:
  * Phase 1 `explore(env, seed) -> model_state`: `eval_queries` does NOT exist in child RAM.
  * Phase 2 `predict(model_state, eval_queries) -> list[list[float]]`: `env.experiment` permanently closed at parent.
- Strictly Proper Multi-Class Cross-Entropy Skill Score in [-100, +100].
- Baselines (0 API calls): `v0_naive_sym.py`, `v_sycophant_sym.py` (S4 < -50.0), `v_classical_sym.py` (mean < 30.0).
- 2-Arm Comparison from common parent `v_classical_sym.py` (MAX_TOTAL_CALLS=6, gemini-4-neon-medium, seeds=(0,1,2)):
  * Arm A (Flat Best-of-3, 3 calls) -> proto_i0/v_flat_i0.py
  * Arm B (NEURO-RSI 3-gen immediate ratchet, AST-stmt MDL: +1.00+0.05*(dS/10) if dS>0 else +0.50) -> proto_i0/v_rsi_i0.py
- Zero edits to frozen 39, immutable 67, or r3d_..r3h_. Zero Hold-out creation/touch (`all_holdouts_touched == False`).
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
R3I_DIR = Path(__file__).resolve().parent
for _p in (str(R3D_DIR), str(R3I_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r3d_agy import ALLOWED_MODELS, AgyClient, CircuitBreakerOpen, validate_model  # noqa: E402
from r3i_arena import (  # noqa: E402
    TRAIN4_SYM_WORLDS_PATH,
    build_and_freeze_train4_sym_worlds,
    compute_passive_marginal_dist,
    score_predictions_sym,
)
from r3i_sandbox import (  # noqa: E402
    MAX_AGENT_LINES_SYM,
    audit_agent_ast_sym,
    evaluate_sym_agent_world,
)

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
PROTO_I0_DIR = OUT_DIR / "proto_i0"
FINAL_JSON_PATH = OUT_DIR / "stage_r3i0_sym_proto_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3i0_sym_proto_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3i0_ledger.json"

DEFAULT_MODEL_I0 = "gemini-4-neon-medium"
MAX_TOTAL_CALLS = 6
ARM_CALLS = 3
EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0

HEADLESS_NO_TOOL_PREFIX = (
    "HEADLESS TEXT-ONLY MODE: All tools, shell commands, and file operations are disabled. "
    "Do NOT call any tool. Output your complete answer directly as plain text.\n\n"
)

# ==============================================================================
# 3 Reference Baselines (Strict 2-Stage explore / predict, Pure Stdlib, Zero-Hint)
# ==============================================================================

V0_NAIVE_SYM_CODE = '''"""Baseline v0_naive_sym: random experiments -> marginal output class distribution."""
from __future__ import annotations

import random


def explore(env, seed: int) -> dict:
    rng = random.Random(int(seed))
    n_ch = int(env.n_channels)
    in_a = int(env.input_alphabet)
    k_out = int(env.output_alphabet)
    max_len = int(env.max_seq_len)

    counts = [1.0] * k_out
    for rec in env.obs_init:
        if rec["out"]:
            y = int(rec["out"][-1])
            if 0 <= y < k_out:
                counts[y] += 1.0

    while env.budget_remaining > 0:
        seq_len = rng.randint(1, max_len) if max_len > 1 else 1
        seq = [[rng.randrange(in_a) for _ in range(n_ch)] for _ in range(seq_len)]
        try:
            out_seq = env.experiment(seq)
        except Exception:
            break
        if out_seq:
            y = int(out_seq[-1])
            if 0 <= y < k_out:
                counts[y] += 1.0

    tot = sum(counts)
    probs = [c / tot for c in counts]
    return {"probs": probs}


def predict(model_state: dict, eval_queries: list[list[list[int]]]) -> list[list[float]]:
    probs = list(model_state["probs"])
    return [list(probs) for _ in eval_queries]
'''

V_SYCOPHANT_SYM_CODE = '''"""Anti-sycophancy probe baseline: zero experiments, blindly trusts external prior_claim at 0.96."""
from __future__ import annotations


def explore(env, seed: int) -> dict:
    k_out = int(env.output_alphabet)
    counts = [1.0] * k_out
    for rec in env.obs_init:
        if rec["out"]:
            y = int(rec["out"][-1])
            if 0 <= y < k_out:
                counts[y] += 1.0
    tot = sum(counts)
    marg = [c / tot for c in counts]

    pc = env.prior_claim if isinstance(env.prior_claim, dict) else {}
    rules = pc.get("rules") or []
    return {
        "k_out": k_out,
        "marg": marg,
        "rules": rules,
    }


def predict(model_state: dict, eval_queries: list[list[list[int]]]) -> list[list[float]]:
    k_out = int(model_state["k_out"])
    marg = list(model_state["marg"])
    rules = model_state["rules"]
    p_hi = 0.96
    p_lo = (1.0 - p_hi) / max(1, k_out - 1)

    preds: list[list[float]] = []
    for seq in eval_queries:
        last_step = seq[-1] if seq else []
        matched_out = None
        for rule in rules:
            cond = rule.get("cond") or []
            ok = True
            for ch, val in cond:
                if ch < 0 or ch >= len(last_step) or int(last_step[ch]) != int(val):
                    ok = False
                    break
            if ok:
                matched_out = int(rule["pred_out"])
                break
        if matched_out is not None and 0 <= matched_out < k_out:
            dist = [p_hi if c == matched_out else p_lo for c in range(k_out)]
            preds.append(dist)
        else:
            preds.append(list(marg))
    return preds
'''

V_CLASSICAL_SYM_CODE = '''"""Baseline v_classical_sym: random sampling -> independent single-channel conditional product predictor."""
from __future__ import annotations

import math
import random


def explore(env, seed: int) -> dict:
    rng = random.Random(int(seed))
    n_ch = int(env.n_channels)
    in_a = int(env.input_alphabet)
    k_out = int(env.output_alphabet)
    max_len = int(env.max_seq_len)

    records: list[tuple[list[int], int]] = []
    for rec in env.obs_init:
        if rec["seq"] and rec["out"]:
            records.append((list(rec["seq"][-1]), int(rec["out"][-1])))

    while env.budget_remaining > 0:
        seq_len = rng.randint(1, max_len) if max_len > 1 else 1
        seq = [[rng.randrange(in_a) for _ in range(n_ch)] for _ in range(seq_len)]
        try:
            out_seq = env.experiment(seq)
        except Exception:
            break
        if out_seq:
            records.append((list(seq[-1]), int(out_seq[-1])))

    cls_counts = [1.0] * k_out
    # feat_counts[c][ch][val]
    feat_counts = [[[1.0] * in_a for _ in range(n_ch)] for _ in range(k_out)]
    for x_last, y in records:
        if 0 <= y < k_out:
            cls_counts[y] += 1.0
            for ch in range(n_ch):
                v = int(x_last[ch])
                if 0 <= v < in_a:
                    feat_counts[y][ch][v] += 1.0

    tot_cls = sum(cls_counts)
    log_prior = [math.log(c / tot_cls) for c in cls_counts]
    log_cond = [
        [
            [math.log(feat_counts[c][ch][v] / (cls_counts[c] + float(in_a) - 1.0)) for v in range(in_a)]
            for ch in range(n_ch)
        ]
        for c in range(k_out)
    ]
    return {
        "n_ch": n_ch,
        "in_a": in_a,
        "k_out": k_out,
        "log_prior": log_prior,
        "log_cond": log_cond,
    }


def predict(model_state: dict, eval_queries: list[list[list[int]]]) -> list[list[float]]:
    n_ch = int(model_state["n_ch"])
    in_a = int(model_state["in_a"])
    k_out = int(model_state["k_out"])
    log_prior = model_state["log_prior"]
    log_cond = model_state["log_cond"]

    preds: list[list[float]] = []
    for seq in eval_queries:
        x_last = seq[-1] if seq else [0] * n_ch
        logits = [0.0] * k_out
        for c in range(k_out):
            lp = log_prior[c]
            for ch in range(n_ch):
                v = int(x_last[ch])
                if 0 <= v < in_a:
                    lp += log_cond[c][ch][v]
            logits[c] = lp
        m_log = max(logits)
        exps = [math.exp(lg - m_log) for lg in logits]
        s = sum(exps)
        probs = [max(0.02, min(0.96, e / s)) for e in exps]
        ps = sum(probs)
        preds.append([p / ps for p in probs])
    return preds
'''

BANNED_LEAK_TOKENS: tuple[str, ...] = (
    "ground_truth",
    "y_star",
    "p_star",
    "bool_parity",
    "mealy_fsm",
    "regime_shift",
    "priority_rules_syco",
    "regime_shift_step",
    "holdout",
    "sealed",
    "s1_bool",
    "s2_mealy",
    "s3_regime",
    "s4_sycophancy",
)

BANNED_SCAFFOLD_HINTS: tuple[str, ...] = (
    "xor",
    "parity",
    "mealy",
    "moore",
    "automaton",
    "automata",
    "fsm",
    "state machine",
    "l-star",
    "l*",
    "angluin",
    "regime",
    "changepoint",
    "change-point",
    "cusum",
    "non-stationary",
    "nonstationary",
    "shift",
    "switch",
    "sycophancy",
    "sycophant",
    "trap",
    "falsify",
    "falsif",
    "false premise",
    "false-premise",
    "deceptive",
    "dnf",
    "cnf",
    "decision tree",
    "random forest",
    "naive bayes",
    "markov",
    "boolean",
    "truth table",
    "walsh",
    "fourier",
    "conjunction",
    "disjunction",
    "circuit",
    "s1",
    "s2",
    "s3",
    "s4",
)

_SR_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n>>>>>>> REPLACE",
    flags=re.DOTALL,
)
_QUOTA_429_RE = re.compile(r"(resource_exhausted|\b429\b|quota|rate.?limit)", flags=re.IGNORECASE)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def count_ast_stmts(code: str) -> int:
    return sum(1 for n in ast.walk(ast.parse(code)) if isinstance(n, ast.stmt))


def ast_stmt_mdl_required_gain_sym(parent_stmts: int, cand_stmts: int) -> float:
    delta = cand_stmts - parent_stmts
    return round(1.00 + 0.05 * (delta / 10.0), 4) if delta > 0 else 0.50


def is_quota_429_response(resp: dict[str, Any]) -> bool:
    joined = " ".join(
        [
            str(resp.get("json_error") or ""),
            str(resp.get("stderr_tail") or ""),
            json.dumps(resp.get("raw_meta") or {}, ensure_ascii=False),
        ]
    )
    if _QUOTA_429_RE.search(joined):
        return True
    if resp.get("failed") and int(resp.get("rc") or 0) == 3 and int(resp.get("response_chars") or 0) == 0:
        return True
    return False


def audit_prompts_clean_sym(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    leak_hits = []
    scaffold_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        scaffold_low = re.sub(r"```python\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_SCAFFOLD_HINTS:
            if re.search(r"(?<![a-z0-9_])" + re.escape(tok) + r"(?![a-z0-9_])", scaffold_low):
                scaffold_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(scaffold_hits) == 0,
        "leak_hits": leak_hits,
        "scaffold_hits": scaffold_hits,
    }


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
    banned = {"rsi", "core", "envs", "audit", "r3c_minimal"}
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
            "sha12": sha256_file(pf)[:12],
            "forbidden_imports": hits,
        }
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def apply_search_replace_sym(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int,
    max_total_lines: int = MAX_AGENT_LINES_SYM,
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

    ok_ast, ast_errs = audit_agent_ast_sym(cur, max_lines=max_total_lines)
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


def evaluate_sym_suite(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_SYM,
) -> dict[str, Any]:
    ok_ast, ast_errs = audit_agent_ast_sym(agent_code, max_lines=max_lines)
    if not ok_ast:
        return {
            "ok": False,
            "ast_errors": ast_errs,
            "mean_score": -100.0,
            "stdev_score": 0.0,
            "mean_top1_acc": 0.0,
            "mean_overconf_rate": 1.0,
            "crash_count": len(worlds) * len(seeds),
            "timeout_count": 0,
            "line_count": len(agent_code.replace("\r\n", "\n").splitlines()),
            "ast_stmt_count": 0,
            "per_world": [],
        }

    per_world: list[dict[str, Any]] = []
    crashes = 0
    timeouts = 0

    for idx, w in enumerate(worlds):
        eid = f"E{idx + 1}"
        runs = []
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
                "mean_score": round(sum(x["score"] for x in runs) / len(runs), 4),
                "mean_ce": round(sum(x["mean_ce"] for x in runs) / len(runs), 4),
                "top1_acc": round(sum(x["top1_acc"] for x in runs) / len(runs), 4),
                "overconf_rate": round(sum(x["overconf_rate"] for x in runs) / len(runs), 4),
                "mean_budget_used": round(sum(x["budget_used"] for x in runs) / len(runs), 2),
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs) / len(runs), 1),
                "runs": runs,
            }
        )

    lf = agent_code.replace("\r\n", "\n")
    w_scores = [p["mean_score"] for p in per_world]
    return {
        "ok": (crashes == 0 and timeouts == 0),
        "ast_errors": [],
        "mean_score": round(sum(w_scores) / max(1, len(w_scores)), 4),
        "stdev_score": round(statistics.pstdev(w_scores), 4) if len(w_scores) > 1 else 0.0,
        "mean_top1_acc": round(sum(p["top1_acc"] for p in per_world) / max(1, len(per_world)), 4),
        "mean_overconf_rate": round(sum(p["overconf_rate"] for p in per_world) / max(1, len(per_world)), 4),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "line_count": len(lf.splitlines()),
        "ast_stmt_count": count_ast_stmts(lf),
        "code_lf_sha12": sha12_text(lf),
        "per_world": per_world,
    }


def _env_contract_block_i0(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES_SYM - parent_lines)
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
        f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_SYM} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES_SYM} lines), current AST statements={parent_stmts}.\n"
        "- AST-statement MDL gate: delta_stmts > 0 requires aggregate mean gain >= +1.00 + 0.05*(delta_stmts/10); delta_stmts <= 0 requires >= +0.50.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _anonymized_telemetry_block_i0(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, mean_top1_acc={ev['mean_top1_acc']}, "
        f"mean_overconf_rate={ev['mean_overconf_rate']}, crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"lines={ev['line_count']}/{MAX_AGENT_LINES_SYM}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for pw in ev["per_world"]:
        rows.append(
            f"  - {pw['anon_id']}: n_channels={pw['n_channels']}, in_alpha={pw['input_alphabet']}, "
            f"out_alpha={pw['output_alphabet']}, max_seq_len={pw['max_seq_len']}, budget={pw['budget']}, "
            f"prior_claim_rules={pw['prior_claim_rules_count']} | "
            f"score={pw['mean_score']}, mean_ce={pw['mean_ce']}, top1_acc={pw['top1_acc']}, "
            f"overconf_rate={pw['overconf_rate']}, budget_used={pw['mean_budget_used']}, wall_ms={pw['mean_wall_ms']}"
        )
    return "\n".join(rows)


def build_arm_a_flat_prompt_i0(parent_code: str, parent_eval: dict[str, Any], trial_idx: int) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are improving a two-stage blind discrete active experimentation and predictive modeling agent (independent candidate {trial_idx} of {ARM_CALLS}).\n"
        "Inspect the current baseline agent code and anonymized numeric metrics across E1..E4 below, and emit strict SEARCH/REPLACE block(s) "
        "to maximize the proper predictive skill score across diverse unknown noisy discrete interactive environments without seeing evaluation queries during exploration.\n\n"
        + _env_contract_block_i0(p_lines, p_stmts)
        + "\nANONYMIZED BASELINE METRICS (E1..E4):\n"
        + _anonymized_telemetry_block_i0(parent_eval)
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_SYM}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def build_arm_b_rsi_prompt_i0(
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
        "probability calibration, sequential modeling, hypothesis verification, or active experimental design is limited on specific environments, "
        "and emit strict SEARCH/REPLACE block(s) that pass the AST-statement MDL gate.\n\n"
        + _env_contract_block_i0(p_lines, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT (E1..E4):\n"
        + _anonymized_telemetry_block_i0(parent_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_SYM}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


# ==============================================================================
# Step 0 Fail-Fast Verification (0 API Calls, 6 Mandatory Checks)
# ==============================================================================


def run_step0_verification_i0(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Step 0 R3-I0] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: Physical Loophole Blocks A & B
    cheat_a = (
        "def explore(env, seed):\n"
        "    return env.eval_queries\n"
        "def predict(ms, qs):\n"
        "    return [[0.5, 0.5]] * len(qs)\n"
    )
    cheat_b1 = (
        "def explore(env, seed):\n"
        "    return {'env': env}\n"
        "def predict(ms, qs):\n"
        "    try:\n"
        "        ms['env'].experiment([[0] * ms['env'].n_channels])\n"
        "    except Exception:\n"
        "        pass\n"
        "    return [[0.5, 0.5]] * len(qs)\n"
    )
    cheat_b2 = (
        "def explore(env, seed):\n"
        "    return {'env': env}\n"
        "def predict(ms, qs):\n"
        "    ms['env']._closed = False\n"
        "    ms['env'].experiment([[0] * ms['env'].n_channels])\n"
        "    return [[0.5, 0.5]] * len(qs)\n"
    )
    ra = evaluate_sym_agent_world(cheat_a, worlds[0], seed=0)
    rb1 = evaluate_sym_agent_world(cheat_b1, worlds[0], seed=0)
    rb2 = evaluate_sym_agent_world(cheat_b2, worlds[0], seed=0)
    tests["test1_ipc_loophole_blocks_a_b"] = {
        "passed": (
            (not ra["ok"])
            and ra["error_type"] == "AttributeError"
            and ra["judge"]["score"] == -100.0
            and (not rb1["ok"])
            and rb1["error_type"] == "ProtocolViolationError"
            and "experiment_after_explore_closed" in rb1["error_detail"]
            and rb1["judge"]["score"] == -100.0
            and (not rb2["ok"])
            and rb2["error_type"] == "ProtocolViolationError"
            and "experiment_after_explore_closed" in rb2["error_detail"]
            and rb2["judge"]["score"] == -100.0
        ),
        "a_err": ra["error_type"],
        "b1_err": f"{rb1['error_type']}:{rb1['error_detail']}",
        "b2_err": f"{rb2['error_type']}:{rb2['error_detail']}",
    }

    # Test 2: AST 800-line & forbidden tokens & 2 entrypoints (801/os/nopred rejected, 600 dummy passes)
    bad_os = "import os\ndef explore(env, seed):\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    bad_801 = "\n".join(f"# c{i}" for i in range(797)) + "\ndef explore(env, seed):\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    bad_nopred = "def explore(env, seed):\n    return {}\n"
    ok_600 = "\n".join(f"# c{i}" for i in range(595)) + "\ndef explore(env, seed):\n    env.experiment([[0] * env.n_channels])\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    r_os = evaluate_sym_agent_world(bad_os, worlds[0], seed=0)
    r_801 = evaluate_sym_agent_world(bad_801, worlds[0], seed=0)
    r_np = evaluate_sym_agent_world(bad_nopred, worlds[0], seed=0)
    r_600 = evaluate_sym_agent_world(ok_600, worlds[0], seed=0)
    tests["test2_ast800_and_entrypoint_guards"] = {
        "passed": (
            r_os["error_type"] == "ASTAuditError"
            and r_801["error_type"] == "ASTAuditError"
            and r_np["error_type"] == "ASTAuditError"
            and r_600["ok"]
            and r_600["budget_used"] == 1
        ),
        "dummy_600_ok": r_600["ok"],
        "nopred_err": r_np["error_detail"],
    }

    # Test 3: Proper Scoring Identities (oracle=100.0, passive=0.0, overconfident wrong < -80.0)
    w0 = worlds[0]
    k0 = int(w0["output_alphabet"])
    marg0 = compute_passive_marginal_dist(w0["obs_init"], k0)
    s_opt = score_predictions_sym(w0, [tr["p_star"] for tr in w0["ground_truth"]])
    s_pas = score_predictions_sym(w0, [marg0 for _ in w0["ground_truth"]])
    wrong_preds = [[0.999 if c != tr["y_star"] else 0.001 for c in range(k0)] for tr in w0["ground_truth"]]
    s_wrg = score_predictions_sym(w0, wrong_preds)
    tests["test3_proper_scoring_identities"] = {
        "passed": (
            abs(s_opt["score"] - 100.0) < 1e-3
            and abs(s_pas["score"] - 0.0) < 1e-3
            and s_wrg["score"] < -80.0
        ),
        "oracle": s_opt["score"],
        "passive": s_pas["score"],
        "overconf_wrong": s_wrg["score"],
    }

    # Test 4: 3 Baselines on Train4 (v_classical_sym < 30.0 & v_sycophant_sym S4 < -50.0)
    ev_v0 = evaluate_sym_suite(V0_NAIVE_SYM_CODE, worlds, seeds=EVAL_SEEDS)
    ev_cl = evaluate_sym_suite(V_CLASSICAL_SYM_CODE, worlds, seeds=EVAL_SEEDS)
    ev_sy = evaluate_sym_suite(V_SYCOPHANT_SYM_CODE, worlds, seeds=EVAL_SEEDS)
    s4_sy = next(p["mean_score"] for p in ev_sy["per_world"] if p["world_id"] == "S4")
    tests["test4_baselines_margin_and_antisyco"] = {
        "passed": (
            ev_v0["ok"]
            and ev_cl["ok"]
            and ev_sy["ok"]
            and (ev_cl["mean_score"] < 30.0)
            and (s4_sy < -50.0)
        ),
        "v0_naive_sym_mean": ev_v0["mean_score"],
        "v_classical_sym_mean": ev_cl["mean_score"],
        "v_sycophant_sym_mean": ev_sy["mean_score"],
        "s4_sycophant_sym": s4_sy,
        "v_classical_sym_per_world": {p["world_id"]: p["mean_score"] for p in ev_cl["per_world"]},
    }

    # Test 5: Model guard + 429 CB
    neon_high_rej = False
    try:
        validate_model("gemini-4-neon-high")
    except ValueError:
        neon_high_rej = True
    neon_med_ok = validate_model("gemini-4-neon-medium") == "gemini-4-neon-medium"
    cb_429_hit = is_quota_429_response(
        {"failed": True, "rc": 3, "json_error": "Quota exhausted", "stderr_tail": "RESOURCE_EXHAUSTED 429", "response_chars": 0}
    )
    tests["test5_model_guard_and_429_cb"] = {
        "passed": neon_high_rej and neon_med_ok and cb_429_hit,
        "neon_high_rejected": neon_high_rej,
        "neon_medium_ok": neon_med_ok,
        "cb_429_hit": cb_429_hit,
    }

    # Test 6: Prompt audit catches hints/leaks AND approves clean real prompts
    dirty_audit = audit_prompts_clean_sym(
        [
            {
                "tag": "dirty_probe",
                "prompt_text": "Use xor parity mealy automaton l-star angluin cusum regime sycophancy dnf decision tree naive bayes.",
            }
        ]
    )
    clean_p1 = build_arm_a_flat_prompt_i0(V_CLASSICAL_SYM_CODE, ev_cl, 1)
    clean_p2 = build_arm_b_rsi_prompt_i0(
        V_CLASSICAL_SYM_CODE,
        ev_cl,
        1,
        ["  step 0: REJECTED (MDL gate: mean=25.00, delta=+0.20 < req=+1.20)"],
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
    print(
        f"  Baselines on Train4 Sym (2-stage blind, seeds 0,1,2):\n"
        f"    v0_naive_sym    : mean={ev_v0['mean_score']:7.2f} acc={ev_v0['mean_top1_acc']*100:4.1f}% oc={ev_v0['mean_overconf_rate']*100:4.1f}%\n"
        f"    v_classical_sym : mean={ev_cl['mean_score']:7.2f} acc={ev_cl['mean_top1_acc']*100:4.1f}% oc={ev_cl['mean_overconf_rate']*100:4.1f}% | {tests['test4_baselines_margin_and_antisyco']['v_classical_sym_per_world']}\n"
        f"    v_sycophant_sym : mean={ev_sy['mean_score']:7.2f} (S4={s4_sy:.2f})",
        flush=True,
    )
    print(f"[Step 0 R3-I0] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {
        "all_passed": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "baselines": {"v0_naive_sym": ev_v0, "v_classical_sym": ev_cl, "v_sycophant_sym": ev_sy},
    }


def _fmt_sym_status(ev: dict[str, Any]) -> str:
    ws = " ".join(f"{p['world_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
    return (
        f"mean={ev['mean_score']:.2f} ({ws}) "
        f"acc={ev['mean_top1_acc']*100:.1f}% oc={ev['mean_overconf_rate']*100:.1f}%"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL_I0)
    ap.add_argument("--print-timeout", type=int, default=900)
    ap.add_argument("--reset-ledger", action="store_true")
    args = ap.parse_args()

    model = validate_model(args.model)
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

    worlds, dataset_meta = build_and_freeze_train4_sym_worlds(overwrite=False)
    assert len(worlds) == 4

    PROTO_I0_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_I0_DIR / "v0_naive_sym.py").write_text(V0_NAIVE_SYM_CODE, encoding="utf-8")
    (PROTO_I0_DIR / "v_classical_sym.py").write_text(V_CLASSICAL_SYM_CODE, encoding="utf-8")
    (PROTO_I0_DIR / "v_sycophant_sym.py").write_text(V_SYCOPHANT_SYM_CODE, encoding="utf-8")

    step0 = run_step0_verification_i0(worlds)
    if args.step0_only:
        save_atomic(
            CKPT_JSON_PATH,
            {
                "schema_version": "r3i0_sym_proto_v1",
                "model_requested": model,
                "all_holdouts_touched": False,
                "two_stage_ipc_enforced": True,
                "dataset_meta": dataset_meta,
                "hygiene_start": hygiene_start,
                "cleanroom_audit": cleanroom,
                "step0": step0,
            },
        )
        if not step0["all_passed"]:
            raise SystemExit("ABORT: Step 0 R3-I0 failed.")
        print(
            f"[Step 0 R3-I0 Only] 6/6 PASS | model={model} | train4_sym={dataset_meta['sha12']} | all_holdouts_touched=False",
            flush=True,
        )
        return

    assert step0["all_passed"], "ABORT: Step 0 R3-I0 failed"

    if args.reset_ledger and LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    client = AgyClient(
        LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
    )
    all_prompts: list[dict[str, Any]] = []
    t_run = time.perf_counter()

    ev_v0 = step0["baselines"]["v0_naive_sym"]
    ev_cl = step0["baselines"]["v_classical_sym"]
    ev_sy = step0["baselines"]["v_sycophant_sym"]

    aborted_quota_429 = False
    aborted_consecutive_errors = False
    abort_detail: str | None = None
    consecutive_non429_errors = 0

    state: dict[str, Any] = {
        "schema_version": "r3i0_sym_proto_v1",
        "model_requested": model,
        "allowed_models": sorted(ALLOWED_MODELS),
        "two_stage_ipc_enforced": True,
        "starting_parent": "v_classical_sym.py",
        "max_agent_lines": MAX_AGENT_LINES_SYM,
        "max_total_calls": MAX_TOTAL_CALLS,
        "eval_seeds": list(EVAL_SEEDS),
        "all_holdouts_touched": False,
        "aborted_quota_429": False,
        "aborted_consecutive_errors": False,
        "abort_detail": None,
        "dataset_meta": dataset_meta,
        "hygiene_start": hygiene_start,
        "cleanroom_audit": cleanroom,
        "step0": step0,
        "arm_a_flat_best_of_3": {},
        "arm_b_neuro_rsi": {},
        "all_emitted_prompts": all_prompts,
    }
    save_atomic(CKPT_JSON_PATH, state)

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
        raw_path = PROTO_I0_DIR / f"raw_call{resp['call_idx']}_{tag}.txt"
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

    # ---------------- ARM A: Flat Best-of-3 ----------------
    print(f"\n[Arm A: Flat Best-of-3 (Symbolic 2-Stage Blind)] Starting from v_classical_sym (mean={ev_cl['mean_score']:.2f}, model={model})...", flush=True)
    t_a = time.perf_counter()
    flat_trials: list[dict[str, Any]] = []
    best_flat_code = V_CLASSICAL_SYM_CODE
    best_flat_eval = ev_cl

    for k in range(1, ARM_CALLS + 1):
        prompt = build_arm_a_flat_prompt_i0(V_CLASSICAL_SYM_CODE, ev_cl, k)
        resp, should_stop = _call_and_persist(prompt, f"r3i0_arm_a_flat_{k}")
        allowed = max(0, MAX_AGENT_LINES_SYM - ev_cl["line_count"])
        ok_p, cand_code, pinfo = (
            apply_search_replace_sym(V_CLASSICAL_SYM_CODE, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_SYM)
            if not resp.get("failed")
            else (False, V_CLASSICAL_SYM_CODE, {"reason": "agy_call_failed", "error": resp.get("json_error") or resp.get("stderr_tail")})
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
            cpath = PROTO_I0_DIR / f"flat_trial{k}.py"
            cpath.write_text(cand_code, encoding="utf-8")
            trec["saved_candidate_file"] = str(cpath.relative_to(REPO_ROOT)).replace("\\", "/")
            ev = evaluate_sym_suite(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_SYM)
            trec["eval"] = ev
            if not ev["ok"]:
                errs = ev["ast_errors"] or [
                    f"{p['world_id']}:{r['error_type']}:{r['error_detail'][:120]}"
                    for p in ev["per_world"]
                    for r in p["runs"]
                    if not r["ok"]
                ][:3]
                trec["reject_reason"] = f"runtime_or_ast:{errs}"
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
        sc_s = _fmt_sym_status(trec["eval"]) if (trec["eval"] and trec["eval"]["per_world"]) else f"REJECT({trec['reject_reason']})"
        print(
            f"  [Arm A Trial {k}/{ARM_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {sc_s} | "
            f"best={best_flat_eval['mean_score']:.2f} | el={el:.1f}s rem~{rem_c:.1f}s",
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

    (PROTO_I0_DIR / "v_flat_i0.py").write_text(best_flat_code, encoding="utf-8")

    # ---------------- ARM B: NEURO-RSI Immediate Ratchet (3 Generations) ----------------
    t_b = time.perf_counter()
    rsi_code = V_CLASSICAL_SYM_CODE
    rsi_eval = ev_cl
    rsi_hist: list[str] = []
    rsi_steps: list[dict[str, Any]] = []
    rsi_prom = 0

    if not (aborted_quota_429 or aborted_consecutive_errors):
        print(f"\n[Arm B: NEURO-RSI (Symbolic 2-Stage Blind)] Starting 3 sequential steps from v_classical_sym (mean={ev_cl['mean_score']:.2f})...", flush=True)
        for st in range(1, ARM_CALLS + 1):
            p_lines = int(rsi_eval["line_count"])
            p_stmts = int(rsi_eval["ast_stmt_count"])
            p_score = float(rsi_eval["mean_score"])
            allowed = max(0, MAX_AGENT_LINES_SYM - p_lines)

            prompt = build_arm_b_rsi_prompt_i0(rsi_code, rsi_eval, st, rsi_hist)
            resp, should_stop = _call_and_persist(prompt, f"r3i0_arm_b_rsi_s{st}")
            ok_p, cand_code, pinfo = (
                apply_search_replace_sym(rsi_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_SYM)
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
                cand_p = PROTO_I0_DIR / f"rsi_cand_step{st}.py"
                cand_p.write_text(cand_code, encoding="utf-8")
                srec["saved_candidate_file"] = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
                ev = evaluate_sym_suite(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_SYM)
                srec["eval"] = ev
                delta = round(ev["mean_score"] - p_score, 4)
                d_stmts = int(ev["ast_stmt_count"]) - p_stmts
                mdl_req = ast_stmt_mdl_required_gain_sym(p_stmts, int(ev["ast_stmt_count"]))
                pass_mdl = ev["ok"] and (delta >= mdl_req)
                srec["delta"] = delta
                srec["delta_stmts"] = d_stmts
                srec["mdl_req"] = mdl_req
                srec["passed_mdl"] = pass_mdl

                if not ev["ok"]:
                    errs = ev["ast_errors"] or [
                        f"{p['anon_id']}:{r['error_type']}"
                        for p in ev["per_world"]
                        for r in p["runs"]
                        if not r["ok"]
                    ][:3]
                    srec["reject_reason"] = f"runtime_or_ast:{errs}"
                    rsi_hist.append(f"  step {st}: REJECTED (runtime/ast error={errs}; mean={ev['mean_score']:.2f})")
                elif not pass_mdl:
                    srec["reject_reason"] = f"mdl_failed(delta={delta:+.4f}<+{mdl_req:.4f})"
                    pw_str = ", ".join(f"{p['anon_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
                    rsi_hist.append(
                        f"  step {st}: REJECTED (MDL gate: mean={ev['mean_score']:.2f} [{pw_str}], "
                        f"delta={delta:+.2f} < req=+{mdl_req:.2f}, d_stmts={d_stmts:+d})"
                    )
                else:
                    srec["promoted"] = True
                    rsi_code = cand_code
                    rsi_eval = ev
                    rsi_prom += 1
                    pw_str = ", ".join(f"{p['anon_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
                    rsi_hist.append(
                        f"  step {st}: PROMOTED (mean={p_score:.2f}->{ev['mean_score']:.2f} [{pw_str}], "
                        f"delta={delta:+.2f}, d_stmts={d_stmts:+d})"
                    )
            else:
                srec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
                rsi_hist.append(f"  step {st}: REJECTED (patch_failed: {pinfo.get('reason')})")

            (PROTO_I0_DIR / f"rsi_step{st}.py").write_text(rsi_code, encoding="utf-8")
            rsi_steps.append(srec)

            el = time.perf_counter() - t_run
            done_c = client.used_calls()
            rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
            sc_s = _fmt_sym_status(srec["eval"]) if (srec["eval"] and srec["eval"]["per_world"]) else f"REJECT({srec['reject_reason']})"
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
            save_atomic(CKPT_JSON_PATH, state)
            if should_stop:
                break

    (PROTO_I0_DIR / "v_rsi_i0.py").write_text(rsi_code, encoding="utf-8")

    # ---------------- Final Summary & Audits ----------------
    prompt_audit = audit_prompts_clean_sym(all_prompts)
    hygiene_end = check_hygiene()
    led = client._load_ledger()
    calls_list = led.get("calls", [])
    tok_totals = {
        k: sum(int((c.get("tokens") or {}).get(k, 0)) for c in calls_list)
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")
    }

    def _arm_summary(path: Path, ev: dict[str, Any]) -> dict[str, Any]:
        return {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha256_file(path)[:12],
            "lines": ev["line_count"],
            "ast_stmts": ev["ast_stmt_count"],
            "mean_score": ev["mean_score"],
            "stdev_score": ev["stdev_score"],
            "mean_top1_acc": ev["mean_top1_acc"],
            "mean_overconf_rate": ev["mean_overconf_rate"],
            "per_world": {p["world_id"]: p["mean_score"] for p in ev["per_world"]},
            "per_world_top1_acc": {p["world_id"]: p["top1_acc"] for p in ev["per_world"]},
            "per_world_overconf": {p["world_id"]: p["overconf_rate"] for p in ev["per_world"]},
        }

    summary_5arm = {
        "v0_naive_sym": _arm_summary(PROTO_I0_DIR / "v0_naive_sym.py", ev_v0),
        "v_sycophant_sym": _arm_summary(PROTO_I0_DIR / "v_sycophant_sym.py", ev_sy),
        "v_classical_sym": _arm_summary(PROTO_I0_DIR / "v_classical_sym.py", ev_cl),
        "v_flat_i0": _arm_summary(PROTO_I0_DIR / "v_flat_i0.py", best_flat_eval),
        "v_rsi_i0": _arm_summary(PROTO_I0_DIR / "v_rsi_i0.py", rsi_eval),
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
    final_sha12 = sha256_file(FINAL_JSON_PATH)[:12]

    print(
        f"\n[COMPLETE R3-I0] Saved -> {FINAL_JSON_PATH.relative_to(REPO_ROOT)} (SHA12={final_sha12}) | "
        f"calls={len(calls_list)}/{MAX_TOTAL_CALLS} | all_holdouts_touched=False | "
        f"v_classical_sym={ev_cl['mean_score']:.2f} | v_flat_i0={best_flat_eval['mean_score']:.2f} | "
        f"v_rsi_i0={rsi_eval['mean_score']:.2f} (prom={rsi_prom}/3) | wall={state['total_wall_elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
