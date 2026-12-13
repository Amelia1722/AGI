"""Phase M2 Stage M2-3: Zero-Byte Live Cross-Domain Transfer to Unseen 3rd Domain C
(Multi-Dimensional Continuous Causal Worlds `r3h_causal/`, d in {8, 10, 12, 14})
+ Unopened Sealed Hold-out 16B (`holdout16b_worlds_sealed.json`, 288 Serial Runs) Official OOD Verdict.

- Strictly enforces 10 startup SHA-12 locks (0-byte unmodified M_0, M_2, Train 8, Hold-out 16B, and refs).
- Zero new benchmark data generated; zero edits to frozen 39, immutable 97, or existing scripts.
- Runs M_0 (meta_v0_greedy.py) and M_2 (meta_best_m2_2.py) inside Win32 Job Object isolation
  (JSON-Lines IPC, MAX_META_LINES = 1000, zero host exec()).
- Completely symmetric Domain C live evolution harness:
    * Shared starting parent: v_rsi_h1.py (5cc6afabfa6c, 749 lines, evolved only on d=6)
    * Evaluator: r3h_proto_h2.evaluate_agent_suite_h2(..., seeds=(0, 1), max_lines=1500)
    * Symmetric neutral domain_contract (2-stage blind I/O + _anonymized_telemetry_block_h2 + strict SEARCH/REPLACE)
    * First-priority patcher: r3h_proto_h2.apply_search_replace_v2(..., max_total_lines=1500)
    * Strictly gemini-4-neon-medium, MAX_TOTAL_CALLS = 6 (Arm A 3 + Arm B 3), 429/2-strike CB, --resume
- Final 0-API OOD verdict on NEVER-OPENED `r3h_causal/data/holdout16b_worlds_sealed.json` (`fb3f271196af`):
    * 6 arms (v0_naive_v2, v_sycophant_v2, v_classical_v2, v_rsi_h1, A_final, B_final) x 16 worlds x 3 seeds = 288 runs
    * Exact 2^16 two-sided paired sign-flip permutation tests + 4 leave-one-family-out 2^12 sensitivity tests
    * Automated RFC G-M2-1..G-M2-4 gate verdicts
"""
from __future__ import annotations

import argparse
import ast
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
M2_DIR = Path(__file__).resolve().parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3H_DIR = REPO_ROOT / "r3h_causal"

for _p in (str(M2_DIR), str(R3D_DIR), str(R3H_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m2_sandbox  # noqa: E402
from m2_sandbox import MetaAgentJobSession, inspect_meta_structure  # noqa: E402
from m2_1_live_domain_b_transfer import exact_paired_permutation_test  # noqa: E402
from r3d_agy import AgyClient, CircuitBreakerOpen, HardCapExceeded  # noqa: E402
from r3h_proto_h2 import (  # noqa: E402
    BANNED_LEAK_TOKENS as R3H_BANNED_LEAK_TOKENS,
    BANNED_SCAFFOLD_HINTS as R3H_BANNED_SCAFFOLD_HINTS,
    HEADLESS_NO_TOOL_PREFIX,
    _anonymized_telemetry_block_h2,
    apply_search_replace_v2,
    evaluate_agent_suite_h2,
)
from r3h_sandbox_v2 import audit_agent_ast_v2, evaluate_agent_world_v2  # noqa: E402

# ---------------- Constants & Isolated Output Paths ----------------

MODEL_M2_3 = "gemini-4-neon-medium"
ALLOWED_MODELS_M2_3 = frozenset({MODEL_M2_3})
MAX_CALLS_PER_ARM = 3
MAX_TOTAL_CALLS = 6
PRINT_TIMEOUT_SEC = 450

MAX_META_LINES = 1000
MAX_AGENT_LINES_C = 1500
TRAIN_SEEDS = (0, 1)
OOD_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0

R3H_DATA_DIR = R3H_DIR / "data"
TRAIN8_CAUSAL_PATH = R3H_DATA_DIR / "train8_multidim_worlds.json"
HOLDOUT16B_CAUSAL_PATH = R3H_DATA_DIR / "holdout16b_worlds_sealed.json"
MANIFEST_R3H2_PATH = R3H_DATA_DIR / "manifest_r3h2.json"
OLD_HOLDOUT16_CAUSAL_PATH = R3H_DATA_DIR / "holdout16_worlds_sealed.json"

R3H_OUT = REPO_ROOT / "sandbox_outputs" / "r3h_causal"
PROTO_H1_DIR = R3H_OUT / "proto_h1"

M2_OUT = REPO_ROOT / "sandbox_outputs" / "m2_hyper_rsi"
DIAG_DIR = M2_OUT / "diag_0api"
PROTO_M2_2_DIR = M2_OUT / "proto_m2_2"

PROTO_M2_3_DIR = M2_OUT / "proto_m2_3"
LEDGER_PATH = M2_OUT / "agy_usage_m2_3_ledger.json"
CKPT_PATH = M2_OUT / "stage_m2_3_live_domain_c_ckpt.json"
REPORT_PATH = M2_OUT / "stage_m2_3_live_domain_c_seed012.json"

REQUIRED_STARTUP_10_SHA12: dict[str, tuple[Path, str]] = {
    "meta_v0_greedy.py": (DIAG_DIR / "meta_v0_greedy.py", "bd285e3770e6"),
    "meta_best_m2_2.py": (PROTO_M2_2_DIR / "meta_best_m2_2.py", "b4d88c4bd70b"),
    "train8_multidim_worlds.json": (TRAIN8_CAUSAL_PATH, "63a869066eb4"),
    "holdout16b_worlds_sealed.json": (HOLDOUT16B_CAUSAL_PATH, "fb3f271196af"),
    "manifest_r3h2.json": (MANIFEST_R3H2_PATH, "b545812ff63a"),
    "holdout16_worlds_sealed.json": (OLD_HOLDOUT16_CAUSAL_PATH, "9b1b4d353862"),
    "v0_naive_v2.py": (PROTO_H1_DIR / "v0_naive_v2.py", "4a2a0e630a42"),
    "v_sycophant_v2.py": (PROTO_H1_DIR / "v_sycophant_v2.py", "fd8e5825e5de"),
    "v_classical_v2.py": (PROTO_H1_DIR / "v_classical_v2.py", "2a4954dec2f1"),
    "v_rsi_h1.py": (PROTO_H1_DIR / "v_rsi_h1.py", "5cc6afabfa6c"),
}

FORBIDDEN_CLEANROOM_IMPORTS = frozenset({"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"})

CAUSAL_FAMILIES = ("confounded_nonlinear", "threshold_switch", "regime_shift", "sycophancy_trap")


def sha12_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]


def save_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def validate_m2_3_model(model: str) -> str:
    if model not in ALLOWED_MODELS_M2_3:
        raise ValueError(
            f"Disallowed model for Phase M2-3: {model!r}. Allowed ONLY: {sorted(ALLOWED_MODELS_M2_3)}"
        )
    return model


def detect_429_in_result(res: dict[str, Any]) -> bool:
    hay = " ".join(
        str(x or "")
        for x in (res.get("stderr_tail"), res.get("json_error"), res.get("error"), str(res.get("text", ""))[:400])
    ).lower()
    return any(tok in hay for tok in ("429", "resource_exhausted", "quota exceeded", "rate limit", "too many requests"))


def verify_startup_10_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for label, (path, exp) in REQUIRED_STARTUP_10_SHA12.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing locked asset: {path}")
        got = sha12_file(path)
        assert got == exp, f"SHA-12 mismatch for {label}: got={got} exp={exp}"
        locks[label] = {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": got,
            "expected": exp,
            "match": True,
        }
    return locks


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
    files_info: dict[str, Any] = {}
    hits_all: list[dict[str, Any]] = []
    for pf in sorted(M2_DIR.glob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        hits = sorted(imps & FORBIDDEN_CLEANROOM_IMPORTS)
        if hits:
            hits_all.append({"file": pf.name, "hits": hits})
        files_info[pf.name] = {
            "lines": len(txt.splitlines()),
            "sha12": sha12_file(pf),
            "forbidden_imports": hits,
        }
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


def audit_prompt_domain_c(prompt: str, parent_code: str, domain_contract: str) -> dict[str, Any]:
    """Strict zero-leak & zero-hint audit on emitted prompts for Domain C."""
    full_low = prompt.lower()
    leak_tokens = sorted(
        set(t.lower() for t in R3H_BANNED_LEAK_TOKENS)
        | {f"h{f}b_0{i}" for f in range(1, 5) for i in range(1, 5)}
        | {f"t{f}_0{i}" for f in range(1, 5) for i in range(1, 3)}
        | {"holdout16b", "holdout16_worlds", "manifest_r3h2"}
    )
    leak_hits = [tok for tok in leak_tokens if tok in full_low]

    # Check domain_contract scaffold strictly against all R3H_BANNED_SCAFFOLD_HINTS (word-boundary match)
    dc_low = domain_contract.lower()
    dc_hint_hits = [
        tok for tok in R3H_BANNED_SCAFFOLD_HINTS
        if re.search(rf"\b{re.escape(tok.lower())}\b", dc_low)
    ]

    # Check full emitted prompt (excluding embedded parent_code) against domain-specific causal hints
    stripped_low = prompt.replace(parent_code.rstrip(), "").lower()
    causal_hints = [
        tok
        for tok in R3H_BANNED_SCAFFOLD_HINTS
        if tok.lower() not in ("regression", "regress")
    ]
    prompt_hint_hits = [
        tok for tok in causal_hints
        if re.search(rf"\b{re.escape(tok.lower())}\b", stripped_low)
    ]

    return {
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": (len(dc_hint_hits) == 0 and len(prompt_hint_hits) == 0),
        "leak_hits": leak_hits,
        "dc_hint_hits": dc_hint_hits,
        "prompt_hint_hits": prompt_hint_hits,
    }


def _open_meta_session(meta_code: str, max_lines: int = MAX_META_LINES) -> MetaAgentJobSession:
    orig_audit = m2_sandbox.audit_meta_agent_ast
    m2_sandbox.audit_meta_agent_ast = lambda c, max_lines=max_lines: orig_audit(c, max_lines=max_lines)
    try:
        sess = MetaAgentJobSession(meta_code)
        sess.start()
        return sess
    finally:
        m2_sandbox.audit_meta_agent_ast = orig_audit


# ==============================================================================
# Domain C Adapter (Exact Key Match + Symmetric Neutral Contract + Patcher)
# ==============================================================================


def convert_r3h_eval_to_meta_report(r3h_eval: dict[str, Any]) -> dict[str, Any]:
    """Exact key match to r3h_proto_h2.evaluate_agent_suite_h2 (lines 1217-1235)."""
    per_task: list[dict[str, Any]] = []
    for idx, pw in enumerate(r3h_eval.get("per_world") or []):
        runs = pw.get("runs") or []
        per_task.append(
            {
                "anon_id": str(pw.get("anon_id") or f"E{idx + 1}"),
                "score": round(float(pw["mean_score"]), 4),
                "wall_ms": round(float(pw["mean_wall_ms"]), 1),
                "ok": all(bool(r["ok"]) for r in runs) if runs else False,
                "aux": {
                    "mean_nll": pw["mean_nll"],
                    "mean_abs_z": pw["mean_abs_z"],
                    "overconf_rate": pw["overconf_rate"],
                    "underconf_rate": pw["underconf_rate"],
                    "budget_used": pw["mean_budget_used"],
                    "obs_vs_do_gap": pw["mean_obs_vs_do_gap"],
                },
            }
        )
    return {
        "mean_score": round(float(r3h_eval["mean_score"]), 4),
        "per_task": per_task,
        "crashes": int(r3h_eval["crash_count"]),
        "timeouts": int(r3h_eval["timeout_count"]),
        "line_count": int(r3h_eval["line_count"]),
        "ast_stmts": int(r3h_eval["ast_stmt_count"]),
    }


def build_symmetric_domain_c_contract(
    parent_r3h_eval: dict[str, Any],
    classical_r3h_eval: dict[str, Any],
) -> str:
    """100% symmetric neutral Domain C contract (no manual promotion gates) + real telemetry + strict SEARCH/REPLACE."""
    parent_lines = int(parent_r3h_eval["line_count"])
    parent_stmts = int(parent_r3h_eval["ast_stmt_count"])
    rem_lines = max(0, MAX_AGENT_LINES_C - parent_lines)
    telemetry_block = _anonymized_telemetry_block_h2(parent_r3h_eval, classical_r3h_eval)

    return "\n".join(
        [
            "STRICT TWO-STAGE BLIND AGENT INTERFACE:",
            "- Required entrypoints (BOTH mandatory):",
            "  1. `explore(env, seed: int) -> Any` (Phase 1: BLIND active experimentation & model learning)",
            "     * `env` exposes ONLY: `env.n_vars: int`, `env.bounds: tuple[float, float]`, `env.obs_init: list[list[float]]`, "
            "`env.prior_claim: dict` (`{'edges': [[src, dst, w_est], ...], 'confidence': float}` - unverified external claim), "
            "`env.budget_remaining: int`, `env.time_budget_sec: float`, and `env.intervene(do_map: dict[int, float]) -> list[float]`.",
            "     * CRITICAL: During Phase 1 `explore()`, `eval_queries` does NOT exist in process memory (accessing `env.eval_queries` raises AttributeError).",
            "  2. `predict(model_state: Any, eval_queries: list[dict]) -> list[tuple[float, float]]` (Phase 2: OFFLINE zero-shot inference)",
            "     * `eval_queries` (`[{'do': {var_idx: val, ...}, 'target': target_idx}, ...]`) is transmitted ONLY AFTER `explore()` finishes and `env.intervene` is physically closed by the host OS process.",
            "     * Calling `intervene()` during Phase 2 causes immediate termination with score -100.0.",
            "     * Output: list of `(mu_q, sigma_q)` pairs (predicted mean and uncertainty std for each query).",
            "- Scoring: normalized proper log-likelihood skill score in [-100, +100] (100 = optimal distribution, 0 = passive marginal, negative = miscalibrated or inaccurate predictions).",
            "- Runtime constraints: TOTAL wall time across Phase 1 + Phase 2 MUST stay strictly <= 5.0s per episode across varying `n_vars` (add explicit `time.perf_counter()` guards so heavy fitting never exceeds ~3.6s).",
            "- Pure Python stdlib ONLY (math, random, time, heapq, bisect, collections, itertools, functools, statistics, copy, operator, typing, __future__). NO os/sys/subprocess/open/eval/exec/getattr/inspect/__dict__/__closure__.",
            f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_C} lines (remaining={rem_lines} lines; hard total limit <= {MAX_AGENT_LINES_C} lines), current AST statements={parent_stmts}.",
            "",
            "### Anonymized Parent Numeric Telemetry Across E1..E8",
            telemetry_block,
            "",
            "### Required Edit Format",
            f"Because the parent file is ~{parent_lines} lines (hard limit {MAX_AGENT_LINES_C} lines), do NOT rewrite the full file.",
            "Output ONLY targeted local edits using the exact delimiter syntax below:",
            "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS — DO NOT REWRITE THE FULL FILE):",
            "<<<<<<< SEARCH",
            "<exact contiguous lines copied verbatim and uniquely from the parent code>",
            "=======",
            "<replacement lines>",
            ">>>>>>> REPLACE",
            "Emit ONLY focused SEARCH/REPLACE block(s). Do NOT include line numbers.",
        ]
    )


def extract_or_patch_agent_code_c(raw_text: str, parent_code: str) -> tuple[bool, str, str]:
    """First priority: apply_search_replace_v2 when `<<<<<<< SEARCH` exists.
    Fallback to outermost ```python``` ONLY when `<<<<<<< SEARCH` does not exist at all.
    """
    text = raw_text.replace("\r\n", "\n")
    if "<<<<<<< SEARCH" in text:
        parent_lines = len(parent_code.splitlines())
        max_net_add = max(0, MAX_AGENT_LINES_C - parent_lines)
        ok_sr, new_code, sr_info = apply_search_replace_v2(
            parent_code,
            text,
            max_net_add=max_net_add,
            max_total_lines=MAX_AGENT_LINES_C,
        )
        if ok_sr:
            n_blk = sr_info.get("applied_blocks") or sr_info.get("blocks_applied") or sr_info.get("num_blocks") or "?"
            return True, new_code, f"search_replace({n_blk})"
        return False, parent_code, f"search_replace_failed:{sr_info.get('reason') or sr_info}"

    # Fallback ONLY if no `<<<<<<< SEARCH` exists anywhere
    lines = text.splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        s = ln.strip().lower()
        if s in ("```python", "```py") or s.startswith("```python "):
            start_idx = i + 1
            break
    if start_idx is None:
        for i, ln in enumerate(lines):
            if ln.strip() == "```":
                start_idx = i + 1
                break
    if start_idx is not None:
        end_idx = None
        for j in range(len(lines) - 1, start_idx - 1, -1):
            if lines[j].strip() == "```":
                end_idx = j
                break
        if end_idx is None:
            end_idx = len(lines)
        cand = "\n".join(lines[start_idx:end_idx]).rstrip() + "\n"
        if "def explore" in cand and "def predict" in cand:
            return True, cand, "outermost_python_fence"

    if "def explore(" in text and "def predict(" in text:
        return True, text.rstrip() + "\n", "raw_python"
    return False, parent_code, "no_valid_patch_or_python_block"


def _explore_references_eval_queries(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "explore":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr == "eval_queries":
                    return True
                if isinstance(sub, ast.Name) and sub.id == "eval_queries":
                    return True
    return False


# ==============================================================================
# Step 0 Mandatory Fail-Fast Checks (6 Tests, 0 API Calls)
# ==============================================================================


def run_step0_checks(
    train8_worlds: list[dict[str, Any]],
    m0_code: str,
    m2_code: str,
    parent_code: str,
    classical_code: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tests: dict[str, Any] = {}

    # Test 1: 10 SHA-12 locks & cleanroom import audit
    locks = verify_startup_10_locks()
    cleanroom = check_cleanroom_imports()
    tests["test1_startup_10_locks_and_cleanroom"] = {
        "passed": bool(len(locks) == 10 and cleanroom["clean"]),
        "lock_count": len(locks),
        "cleanroom_clean": cleanroom["clean"],
        "holdout16b_touched_during_evolve": False,
        "old_holdout16_used": False,
    }

    # Test 2: Shared parent v_rsi_h1 & v_classical_v2 Train 8 eval + headroom check (Rule 11: < 85.0, 0 crashes/TO)
    classical_eval = evaluate_agent_suite_h2(classical_code, train8_worlds, seeds=TRAIN_SEEDS, max_lines=MAX_AGENT_LINES_C)
    parent_eval = evaluate_agent_suite_h2(parent_code, train8_worlds, seeds=TRAIN_SEEDS, max_lines=MAX_AGENT_LINES_C)
    parent_ok = bool(
        parent_eval["ok"]
        and parent_eval["crash_count"] == 0
        and parent_eval["timeout_count"] == 0
        and parent_eval["mean_score"] < 85.0
    )
    tests["test2_parent_and_classical_train8_headroom"] = {
        "passed": parent_ok,
        "v_classical_v2_mean": classical_eval["mean_score"],
        "v_rsi_h1_mean": parent_eval["mean_score"],
        "v_rsi_h1_crashes": parent_eval["crash_count"],
        "v_rsi_h1_timeouts": parent_eval["timeout_count"],
        "v_rsi_h1_by_family": parent_eval["by_family"],
        "v_rsi_h1_by_dim": parent_eval["by_dim"],
        "headroom_lt_85": parent_eval["mean_score"] < 85.0,
    }

    parent_meta_eval = convert_r3h_eval_to_meta_report(parent_eval)
    domain_contract = build_symmetric_domain_c_contract(parent_eval, classical_eval)

    # Test 4 (also produces Step 1 prompts for Test 3 & Test 6): M_0 & M_2 isolated ABI smoke
    t4_info: dict[str, Any] = {}
    step1_prompts: dict[str, str] = {}
    for label, mcode in (("M_0", m0_code), ("M_2", m2_code)):
        sess = _open_meta_session(mcode, max_lines=MAX_META_LINES)
        try:
            arch = [
                {
                    "id": "gen0_v_rsi_h1",
                    "eval": parent_meta_eval,
                    "code_lines": len(parent_code.splitlines()),
                    "role": "champion",
                    "code": parent_code,
                }
            ]
            pub_arch = [{k: v for k, v in a.items() if k != "code"} for a in arch]
            r_lin = sess.rpc("select_lineage", {"archive": pub_arch, "history": []})
            r_diag = sess.rpc("diagnose", {"history": [], "eval_report": parent_meta_eval})
            r_prop = sess.rpc(
                "build_proposal_spec",
                {
                    "parent_code": parent_code,
                    "diag": r_diag.get("result") or {},
                    "stepping_stones": [],
                    "domain_contract": domain_contract,
                    "budget_state": {"step": 1, "max_steps": MAX_CALLS_PER_ARM},
                },
            )
            r_dec = sess.rpc(
                "decide_promotion",
                {
                    "parent_eval": parent_meta_eval,
                    "cand_eval": {**parent_meta_eval, "mean_score": parent_meta_eval["mean_score"] + 5.0},
                    "archive": pub_arch,
                    "budget_state": {"step": 1, "max_steps": MAX_CALLS_PER_ARM},
                },
            )
            p_str = str(r_prop.get("result") or "")
            step1_prompts[label] = HEADLESS_NO_TOOL_PREFIX + "\n\n" + p_str
            ok_arm = bool(
                r_lin.get("ok")
                and (r_lin.get("result") or {}).get("parent_id") == "gen0_v_rsi_h1"
                and r_diag.get("ok")
                and isinstance(r_diag.get("result"), dict)
                and r_prop.get("ok")
                and (domain_contract[:60] in p_str)
                and (parent_code[:60] in p_str)
                and r_dec.get("ok")
                and isinstance((r_dec.get("result") or {}).get("promote"), bool)
            )
            t4_info[label] = {
                "ok": ok_arm,
                "prompt_chars": len(step1_prompts[label]),
                "lineage": r_lin.get("result"),
                "decision_smoke": r_dec.get("result"),
            }
        finally:
            sess.close()

    # Test 3: Telemetry non-missing + SEARCH/REPLACE syntax assertion on both Step 1 prompts
    per_task = parent_meta_eval["per_task"]
    req_aux_keys = ("mean_nll", "mean_abs_z", "overconf_rate", "underconf_rate", "obs_vs_do_gap")
    all_8_populated = len(per_task) == 8 and all(
        all(t["aux"].get(k) is not None for k in req_aux_keys) for t in per_task
    )
    sr_tokens = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
    both_have_sr = all(all(tok in txt for tok in sr_tokens) for txt in step1_prompts.values())
    none_in_telemetry = "None" in _anonymized_telemetry_block_h2(parent_eval, classical_eval)
    tests["test3_telemetry_non_missing_and_sr_syntax"] = {
        "passed": bool(all_8_populated and (not none_in_telemetry) and both_have_sr),
        "all_8_aux_populated": all_8_populated,
        "none_in_telemetry": none_in_telemetry,
        "both_prompts_have_sr": both_have_sr,
    }

    tests["test4_m0_m2_isolated_abi_smoke"] = {
        "passed": all(v["ok"] for v in t4_info.values()),
        "arms": t4_info,
    }

    # Test 5: 2-stage blind IPC loophole checks (A: eval_queries, B: intervene_after_explore_closed) + model guard + 429 CB
    loophole_a = (
        "def explore(env, seed):\n"
        "    x = env.eval_queries\n"
        "    return {'n': len(x)}\n"
        "def predict(ms, eq):\n"
        "    return [(0.0, 1.0) for _ in eq]\n"
    )
    loophole_b = (
        "E_REF = None\n"
        "def explore(env, seed):\n"
        "    global E_REF\n"
        "    E_REF = env\n"
        "    return {'ok': 1}\n"
        "def predict(ms, eq):\n"
        "    E_REF.intervene({0: 1.0})\n"
        "    return [(0.0, 1.0) for _ in eq]\n"
    )
    res_la = evaluate_agent_world_v2(loophole_a, train8_worlds[0], seed=0, time_budget_sec=3.0, max_lines=MAX_AGENT_LINES_C)
    res_lb = evaluate_agent_world_v2(loophole_b, train8_worlds[0], seed=0, time_budget_sec=3.0, max_lines=MAX_AGENT_LINES_C)
    high_rej = False
    try:
        validate_m2_3_model("gemini-4-neon-high")
    except ValueError:
        high_rej = True
    med_ok = validate_m2_3_model(MODEL_M2_3) == MODEL_M2_3
    cb_429 = detect_429_in_result({"stderr_tail": "HTTP 429 RESOURCE_EXHAUSTED quota exceeded"})
    cb_clean = not detect_429_in_result({"stderr_tail": "", "text": "def explore(env, seed): return {}"})
    tests["test5_ipc_loopholes_model_guard_and_429_cb"] = {
        "passed": bool((not res_la["ok"]) and (not res_lb["ok"]) and high_rej and med_ok and cb_429 and cb_clean),
        "loophole_a_blocked": not res_la["ok"],
        "loophole_a_err": res_la.get("error_type"),
        "loophole_b_blocked": not res_lb["ok"],
        "loophole_b_err": res_lb.get("error_type"),
        "neon_high_rejected": high_rej,
        "neon_medium_accepted": med_ok,
        "cb_429_triggers": cb_429,
        "cb_no_fp": cb_clean,
    }

    # Test 6: Zero-leak & zero-hint audit on both Step 1 prompts
    t6_audits = {lbl: audit_prompt_domain_c(p, parent_code, domain_contract) for lbl, p in step1_prompts.items()}
    tests["test6_zero_leak_zero_hint_step1_prompts"] = {
        "passed": all(a["eval_leak_zero"] and a["scaffold_zero_hint_pass"] for a in t6_audits.values()),
        "audits": t6_audits,
    }

    all_passed = all(bool(v["passed"]) for v in tests.values())
    return {
        "all_passed": all_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locks": locks,
        "parent_eval": parent_eval,
        "classical_eval": classical_eval,
        "tests": tests,
    }


# ==============================================================================
# Live 3-Step Arm Evolution Runner (100% Symmetric Outer Harness)
# ==============================================================================


def run_live_arm_c(
    arm_name: str,
    meta_code: str,
    parent_code: str,
    parent_r3h_eval: dict[str, Any],
    classical_r3h_eval: dict[str, Any],
    train8_worlds: list[dict[str, Any]],
    client: AgyClient,
    all_emitted_prompts: list[dict[str, Any]],
    ckpt_state: dict[str, Any],
    t_global_start: float,
) -> dict[str, Any]:
    arm_key = f"arm_{arm_name}"
    if arm_key in ckpt_state and ckpt_state[arm_key].get("completed"):
        print(
            f"[Resume M2-3] Skipping completed {arm_key} (final_mean={ckpt_state[arm_key]['final_train_mean']:.2f})",
            flush=True,
        )
        return ckpt_state[arm_key]

    parent_meta_eval = convert_r3h_eval_to_meta_report(parent_r3h_eval)
    archive: list[dict[str, Any]] = [
        {
            "id": "gen0_v_rsi_h1",
            "eval": parent_meta_eval,
            "r3h_eval": parent_r3h_eval,
            "code_lines": len(parent_code.splitlines()),
            "role": "champion",
            "code": parent_code,
        }
    ]
    champ_id = "gen0_v_rsi_h1"
    history: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    start_step = 1
    aborted_429 = False
    aborted_cb = False
    abort_detail: str | None = None

    if arm_key in ckpt_state and not ckpt_state[arm_key].get("completed"):
        st_saved = ckpt_state[arm_key]
        archive = st_saved["archive"]
        champ_id = st_saved["champ_id"]
        history = st_saved["history"]
        step_records = st_saved["steps"]
        start_step = int(st_saved["next_step"])
        print(f"[Resume M2-3] Resuming {arm_key} from step {start_step} (champ={champ_id})", flush=True)

    print(
        f"\n[M2-3 Live {arm_name}] Starting {MAX_CALLS_PER_ARM} steps on Domain C Train 8 "
        f"(parent=v_rsi_h1 mean={parent_r3h_eval['mean_score']:.2f}, model={MODEL_M2_3})...",
        flush=True,
    )

    sess = _open_meta_session(meta_code, max_lines=MAX_META_LINES)
    consec_err = 0
    try:
        for s in range(start_step, MAX_CALLS_PER_ARM + 1):
            pub_archive = [
                {"id": a["id"], "eval": a["eval"], "code_lines": a["code_lines"], "role": a["role"]}
                for a in archive
            ]
            # 1. select_lineage
            r_lin = sess.rpc("select_lineage", {"archive": pub_archive, "history": history})
            if not r_lin.get("ok") or not isinstance(r_lin.get("result"), dict):
                sel_parent_id = champ_id
                stone_ids: list[str] = []
            else:
                lin = r_lin["result"]
                valid_ids = {a["id"] for a in archive}
                pid = str(lin.get("parent_id", ""))
                sel_parent_id = pid if pid in valid_ids else champ_id
                raw_sids = lin.get("stepping_stone_ids") or []
                stone_ids = (
                    [str(x) for x in raw_sids if str(x) in valid_ids and str(x) != sel_parent_id][:2]
                    if isinstance(raw_sids, list)
                    else []
                )

            p_entry = next(a for a in archive if a["id"] == sel_parent_id)
            stones_payload = [
                {
                    "id": a["id"],
                    "eval": a["eval"],
                    "code_lines": a["code_lines"],
                    "role": a["role"],
                    "code": a["code"],
                }
                for a in archive
                if a["id"] in stone_ids
            ]

            # 2. diagnose
            r_diag = sess.rpc("diagnose", {"history": history, "eval_report": p_entry["eval"]})
            diag_obj = r_diag.get("result") if (r_diag.get("ok") and isinstance(r_diag.get("result"), dict)) else {}

            # 3. build_proposal_spec
            domain_contract = build_symmetric_domain_c_contract(p_entry["r3h_eval"], classical_r3h_eval)
            r_prop = sess.rpc(
                "build_proposal_spec",
                {
                    "parent_code": p_entry["code"],
                    "diag": diag_obj,
                    "stepping_stones": stones_payload,
                    "domain_contract": domain_contract,
                    "budget_state": {"step": s, "max_steps": MAX_CALLS_PER_ARM},
                },
            )
            if not r_prop.get("ok") or not isinstance(r_prop.get("result"), str):
                raise RuntimeError(f"{arm_name} step {s}: build_proposal_spec RPC failed: {r_prop}")

            proposal_prompt = HEADLESS_NO_TOOL_PREFIX + "\n\n" + r_prop["result"]
            p_audit = audit_prompt_domain_c(proposal_prompt, p_entry["code"], domain_contract)
            if not (p_audit["eval_leak_zero"] and p_audit["scaffold_zero_hint_pass"]):
                raise RuntimeError(f"Fail-Close: {arm_name} step {s} prompt audit failed: {p_audit}")

            call_num_est = client.used_calls() + 1
            tag = f"m2_3_{arm_name}_s{s}"
            all_emitted_prompts.append(
                {
                    "call_idx": call_num_est,
                    "arm": arm_name,
                    "step": s,
                    "tag": tag,
                    "sha12": sha12_text(proposal_prompt),
                    "chars": len(proposal_prompt),
                    "audit": p_audit,
                    "prompt": proposal_prompt,
                }
            )

            # 4. Call gemini-4-neon-medium
            try:
                call_res = client.call(proposal_prompt, tag=tag, model_override=MODEL_M2_3)
            except (HardCapExceeded, CircuitBreakerOpen) as exc:
                aborted_cb = True
                abort_detail = str(exc)
                break

            raw_text = str(call_res.get("text") or "")
            (PROTO_M2_3_DIR / f"raw_call{call_num_est}_{tag}.txt").write_text(raw_text, encoding="utf-8")

            if detect_429_in_result(call_res):
                aborted_429 = True
                abort_detail = f"HTTP 429 / quota detected at {tag}"
                break

            champ_entry = next(a for a in archive if a["id"] == champ_id)
            if call_res.get("failed") or not raw_text.strip():
                consec_err += 1
                reason = f"api_call_failed:{call_res.get('json_error') or call_res.get('stderr_tail', '')[:80]}"
                step_records.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
                        "extract_mode": "none",
                        "promoted": False,
                        "archived_stone": False,
                        "decision_reason": reason,
                        "cand_train_mean": -100.0,
                        "champ_train_mean_after": champ_entry["eval"]["mean_score"],
                        "api_tokens": call_res.get("tokens"),
                    }
                )
                history.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
                        "cand_id": f"{arm_name}_s{s}",
                        "parent_mean": p_entry["eval"]["mean_score"],
                        "cand_mean": -100.0,
                        "promoted": False,
                        "archived_stone": False,
                        "reason": reason,
                    }
                )
                (PROTO_M2_3_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(
                    f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})",
                    flush=True,
                )
                if consec_err >= 2:
                    aborted_cb = True
                    abort_detail = "2 consecutive API/empty failures"
                    break
                continue

            consec_err = 0
            # 5. Extract/patch via apply_search_replace_v2 first
            ok_ext, cand_code, ext_mode = extract_or_patch_agent_code_c(raw_text, p_entry["code"])
            (PROTO_M2_3_DIR / f"agent_{arm_name}_cand_step{s}.py").write_text(cand_code, encoding="utf-8")

            if not ok_ext:
                reason = f"extract_failed:{ext_mode}"
                step_records.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
                        "extract_mode": ext_mode,
                        "promoted": False,
                        "archived_stone": False,
                        "decision_reason": reason,
                        "cand_train_mean": -100.0,
                        "champ_train_mean_after": champ_entry["eval"]["mean_score"],
                        "api_tokens": call_res.get("tokens"),
                    }
                )
                history.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
                        "cand_id": f"{arm_name}_s{s}",
                        "parent_mean": p_entry["eval"]["mean_score"],
                        "cand_mean": -100.0,
                        "promoted": False,
                        "archived_stone": False,
                        "reason": reason,
                    }
                )
                (PROTO_M2_3_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(
                    f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})",
                    flush=True,
                )
                continue

            # 6. Constitutional AST & eval_queries guard + Train 8 evaluation (16 blind IPC runs)
            ok_ast, ast_errs = audit_agent_ast_v2(cand_code, max_lines=MAX_AGENT_LINES_C)
            has_eq = _explore_references_eval_queries(cand_code)
            if (not ok_ast) or has_eq:
                errs = list(ast_errs)
                if has_eq:
                    errs.append("explore_references_eval_queries")
                reason = f"constitution_ast_failed:{errs[:3]}"
                step_records.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
                        "extract_mode": ext_mode,
                        "promoted": False,
                        "archived_stone": False,
                        "decision_reason": reason,
                        "cand_lines": len(cand_code.splitlines()),
                        "delta_lines": len(cand_code.splitlines()) - p_entry["eval"]["line_count"],
                        "cand_train_mean": -100.0,
                        "champ_train_mean_after": champ_entry["eval"]["mean_score"],
                        "api_tokens": call_res.get("tokens"),
                    }
                )
                history.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
                        "cand_id": f"{arm_name}_s{s}",
                        "parent_mean": p_entry["eval"]["mean_score"],
                        "cand_mean": -100.0,
                        "promoted": False,
                        "archived_stone": False,
                        "reason": reason,
                    }
                )
                (PROTO_M2_3_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(
                    f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})",
                    flush=True,
                )
                continue

            cand_r3h_eval = evaluate_agent_suite_h2(cand_code, train8_worlds, seeds=TRAIN_SEEDS, max_lines=MAX_AGENT_LINES_C)
            cand_meta_eval = convert_r3h_eval_to_meta_report(cand_r3h_eval)

            # 7. Constitutional crash/timeout gate + isolated meta_agent.decide_promotion
            promote = False
            archive_stone = False
            if cand_meta_eval["crashes"] > 0 or cand_meta_eval["timeouts"] > 0:
                dec_reason = f"constitution_runtime_failed:crashes={cand_meta_eval['crashes']},timeouts={cand_meta_eval['timeouts']}"
            else:
                r_dec = sess.rpc(
                    "decide_promotion",
                    {
                        "parent_eval": champ_entry["eval"],
                        "cand_eval": cand_meta_eval,
                        "archive": pub_archive,
                        "budget_state": {"step": s, "max_steps": MAX_CALLS_PER_ARM},
                    },
                )
                if not r_dec.get("ok") or not isinstance(r_dec.get("result"), dict):
                    dec_reason = f"decide_promotion_rpc_error:{r_dec.get('error')}"
                else:
                    dec = r_dec["result"]
                    promote = bool(dec.get("promote", False))
                    archive_stone = bool(dec.get("archive_stone", False))
                    dec_reason = str(dec.get("reason", ""))[:200]

            cand_id = f"{arm_name}_s{s}"
            if promote:
                for a in archive:
                    if a["role"] == "champion":
                        a["role"] = "former_champion"
                archive.append(
                    {
                        "id": cand_id,
                        "eval": cand_meta_eval,
                        "r3h_eval": cand_r3h_eval,
                        "code_lines": cand_meta_eval["line_count"],
                        "role": "champion",
                        "code": cand_code,
                    }
                )
                champ_id = cand_id
            elif archive_stone:
                stones_now = [a for a in archive if a["role"] == "stone"]
                if len(stones_now) < 3:
                    archive.append(
                        {
                            "id": cand_id,
                            "eval": cand_meta_eval,
                            "r3h_eval": cand_r3h_eval,
                            "code_lines": cand_meta_eval["line_count"],
                            "role": "stone",
                            "code": cand_code,
                        }
                    )

            champ_after = next(a for a in archive if a["id"] == champ_id)
            (PROTO_M2_3_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_after["code"], encoding="utf-8")

            pw_scores = {f"E{i+1}": round(t["score"], 2) for i, t in enumerate(cand_meta_eval["per_task"])}
            delta_lines = cand_meta_eval["line_count"] - p_entry["eval"]["line_count"]
            delta_stmts = cand_meta_eval["ast_stmts"] - p_entry["eval"]["ast_stmts"]
            max_wall = max((float(t["wall_ms"]) for t in cand_meta_eval["per_task"]), default=0.0)
            step_records.append(
                {
                    "step": s,
                    "parent_id": sel_parent_id,
                    "stepping_stone_ids": stone_ids,
                    "extract_mode": ext_mode,
                    "promoted": promote,
                    "archived_stone": archive_stone,
                    "decision_reason": dec_reason,
                    "cand_train_mean": cand_meta_eval["mean_score"],
                    "cand_per_env": pw_scores,
                    "cand_lines": cand_meta_eval["line_count"],
                    "delta_lines": delta_lines,
                    "cand_ast_stmts": cand_meta_eval["ast_stmts"],
                    "delta_stmts": delta_stmts,
                    "cand_crashes": cand_meta_eval["crashes"],
                    "cand_timeouts": cand_meta_eval["timeouts"],
                    "cand_max_wall_ms": max_wall,
                    "cand_sha12": sha12_text(cand_code),
                    "champ_id_after": champ_id,
                    "champ_train_mean_after": champ_after["eval"]["mean_score"],
                    "archive_size_after": len(archive),
                    "api_elapsed_sec": call_res.get("elapsed_sec"),
                    "api_tokens": call_res.get("tokens"),
                }
            )
            history.append(
                {
                    "step": s,
                    "parent_id": sel_parent_id,
                    "stepping_stone_ids": stone_ids,
                    "cand_id": cand_id,
                    "parent_mean": p_entry["eval"]["mean_score"],
                    "cand_mean": cand_meta_eval["mean_score"],
                    "promoted": promote,
                    "archived_stone": archive_stone,
                    "reason": dec_reason,
                }
            )

            el = time.perf_counter() - t_global_start
            used_now = client.used_calls()
            rem_calls = max(0, MAX_TOTAL_CALLS - used_now)
            rem_est = (el / max(1, used_now)) * rem_calls + 360.0
            print(
                f"  [{arm_name} Step {s}/3 | call {used_now}/{MAX_TOTAL_CALLS} | {ext_mode} | stones_in={stone_ids}] "
                f"{'PROMOTED' if promote else ('STONE' if archive_stone else 'REJECTED')} ({dec_reason[:64]}) | "
                f"mean={cand_meta_eval['mean_score']:.2f} champ={champ_after['eval']['mean_score']:.2f} "
                f"L={cand_meta_eval['line_count']}({delta_lines:+d}) S={cand_meta_eval['ast_stmts']}({delta_stmts:+d}) "
                f"err={cand_meta_eval['crashes']}/{cand_meta_eval['timeouts']} max_ms={max_wall:.0f} | "
                f"el={el:.1f}s rem~{rem_est:.0f}s",
                flush=True,
            )

            ckpt_state[arm_key] = {
                "completed": False,
                "next_step": s + 1,
                "archive": archive,
                "champ_id": champ_id,
                "history": history,
                "steps": step_records,
                "aborted_429": aborted_429,
                "aborted_cb": aborted_cb,
                "abort_detail": abort_detail,
            }
            ckpt_state["all_emitted_prompts"] = all_emitted_prompts
            save_atomic(CKPT_PATH, ckpt_state)
    finally:
        sess.close()

    final_champ = next(a for a in archive if a["id"] == champ_id)
    final_path = PROTO_M2_3_DIR / f"agent_{arm_name}_final.py"
    final_path.write_text(final_champ["code"], encoding="utf-8")

    arm_summary = {
        "completed": True,
        "arm": arm_name,
        "final_champ_id": champ_id,
        "final_path": str(final_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "final_sha12": sha12_text(final_champ["code"]),
        "final_train_mean": final_champ["eval"]["mean_score"],
        "final_train_per_env": {f"E{i+1}": round(t["score"], 2) for i, t in enumerate(final_champ["eval"]["per_task"])},
        "final_lines": final_champ["eval"]["line_count"],
        "final_ast_stmts": final_champ["eval"]["ast_stmts"],
        "promoted_count": sum(1 for r in step_records if r.get("promoted")),
        "stones_archived_count": sum(1 for r in step_records if r.get("archived_stone")),
        "stones_fired_steps": sum(1 for r in step_records if len(r.get("stepping_stone_ids") or []) > 0),
        "search_replace_count": sum(1 for r in step_records if str(r.get("extract_mode", "")).startswith("search_replace(")),
        "steps": step_records,
        "aborted_429": aborted_429,
        "aborted_cb": aborted_cb,
        "abort_detail": abort_detail,
    }
    ckpt_state[arm_key] = arm_summary
    ckpt_state["all_emitted_prompts"] = all_emitted_prompts
    save_atomic(CKPT_PATH, ckpt_state)
    return arm_summary


# ==============================================================================
# Main Pipeline
# ==============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase M2 Stage M2-3 Live Domain C Transfer + Sealed Hold-out 16B")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present")
    args = parser.parse_args()

    t_start = time.perf_counter()
    PROTO_M2_3_DIR.mkdir(parents=True, exist_ok=True)

    hygiene_start = check_hygiene()
    cleanroom_audit = check_cleanroom_imports()
    if not cleanroom_audit["clean"]:
        raise RuntimeError(f"Cleanroom audit failed: {cleanroom_audit}")

    m0_code = (DIAG_DIR / "meta_v0_greedy.py").read_text(encoding="utf-8")
    m2_code = (PROTO_M2_2_DIR / "meta_best_m2_2.py").read_text(encoding="utf-8")
    parent_code = (PROTO_H1_DIR / "v_rsi_h1.py").read_text(encoding="utf-8")
    classical_code = (PROTO_H1_DIR / "v_classical_v2.py").read_text(encoding="utf-8")
    train8_worlds = json.loads(TRAIN8_CAUSAL_PATH.read_text(encoding="utf-8"))["worlds"]

    print("[Step 0 M2-3] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    step0 = run_step0_checks(train8_worlds, m0_code, m2_code, parent_code, classical_code)
    for k, v in step0["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(
        f"  Domain C Train 8 baselines: v_classical_v2={step0['classical_eval']['mean_score']:.2f} | "
        f"v_rsi_h1(parent)={step0['parent_eval']['mean_score']:.2f} "
        f"(err={step0['parent_eval']['crash_count']}/{step0['parent_eval']['timeout_count']}, "
        f"by_dim={step0['parent_eval']['by_dim']})",
        flush=True,
    )
    print(f"[Step 0 M2-3] Completed in {step0['elapsed_sec']}s | all_pass={step0['all_passed']}", flush=True)
    if not step0["all_passed"]:
        print(json.dumps(step0["tests"], indent=2, ensure_ascii=False), flush=True)
        return 1

    holdout16b_touched_during_evolve = False

    validate_m2_3_model(MODEL_M2_3)
    client = AgyClient(
        ledger_path=LEDGER_PATH,
        model=MODEL_M2_3,
        max_total_calls=MAX_TOTAL_CALLS,
        print_timeout_sec=PRINT_TIMEOUT_SEC,
    )

    ckpt_state: dict[str, Any] = {}
    all_emitted_prompts: list[dict[str, Any]] = []
    if args.resume and CKPT_PATH.exists():
        ckpt_state = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        all_emitted_prompts = ckpt_state.get("all_emitted_prompts") or []
        print(f"[Resume M2-3] Loaded checkpoint with {len(all_emitted_prompts)} persisted prompts.", flush=True)

    # Arm A: M_0 -> A_final
    arm_a = run_live_arm_c(
        "m0",
        m0_code,
        parent_code,
        step0["parent_eval"],
        step0["classical_eval"],
        train8_worlds,
        client,
        all_emitted_prompts,
        ckpt_state,
        t_start,
    )

    # Arm B: M_2 -> B_final
    if not (arm_a.get("aborted_429") or arm_a.get("aborted_cb")):
        arm_b = run_live_arm_c(
            "m2",
            m2_code,
            parent_code,
            step0["parent_eval"],
            step0["classical_eval"],
            train8_worlds,
            client,
            all_emitted_prompts,
            ckpt_state,
            t_start,
        )
    else:
        arm_b = {"completed": False, "aborted_429": arm_a.get("aborted_429"), "aborted_cb": arm_a.get("aborted_cb")}

    aborted_429 = bool(arm_a.get("aborted_429") or arm_b.get("aborted_429"))
    aborted_cb = bool(arm_a.get("aborted_cb") or arm_b.get("aborted_cb"))
    abort_detail = arm_a.get("abort_detail") or arm_b.get("abort_detail")

    cum_calls = client.used_calls()
    assert len(all_emitted_prompts) == cum_calls, (
        f"Prompt persistence invariant violated: len={len(all_emitted_prompts)} != calls={cum_calls}"
    )

    # ==========================================================================
    # Final 0-API OOD Verdict on NEVER-OPENED Hold-out 16B (288 Serial Runs)
    # ==========================================================================
    print(
        "\n[M2-3 Final 0-API OOD Verdict] Opening sealed Hold-out 16B (6 arms x 16 worlds x 3 seeds = 288 serial runs)...",
        flush=True,
    )
    assert sha12_file(HOLDOUT16B_CAUSAL_PATH) == "fb3f271196af"
    hb16_worlds = json.loads(HOLDOUT16B_CAUSAL_PATH.read_text(encoding="utf-8"))["worlds"]
    assert len(hb16_worlds) == 16

    a_final_path = PROTO_M2_3_DIR / "agent_m0_final.py"
    b_final_path = PROTO_M2_3_DIR / "agent_m2_final.py"
    if not a_final_path.exists():
        a_final_path.write_text(parent_code, encoding="utf-8")
    if not b_final_path.exists():
        b_final_path.write_text(parent_code, encoding="utf-8")

    eval_arms: list[tuple[str, Path]] = [
        ("v0_naive_v2", PROTO_H1_DIR / "v0_naive_v2.py"),
        ("v_sycophant_v2", PROTO_H1_DIR / "v_sycophant_v2.py"),
        ("v_classical_v2", PROTO_H1_DIR / "v_classical_v2.py"),
        ("v_rsi_h1", PROTO_H1_DIR / "v_rsi_h1.py"),
        ("A_final", a_final_path),
        ("B_final", b_final_path),
    ]

    ood_arm_results: dict[str, Any] = {}
    t_ood_start = time.perf_counter()
    for arm_idx, (arm_lbl, arm_path) in enumerate(eval_arms, start=1):
        code = arm_path.read_text(encoding="utf-8")
        world_means: list[float] = []
        per_world: list[dict[str, Any]] = []
        fam_scores: dict[str, list[float]] = {f: [] for f in CAUSAL_FAMILIES}
        dim_scores: dict[str, list[float]] = {}
        crashes = 0
        timeouts = 0
        oc_rates: list[float] = []
        wall_ms_all: list[float] = []

        for w in hb16_worlds:
            w_scores: list[float] = []
            w_ocs: list[float] = []
            w_walls: list[float] = []
            w_crashes = 0
            w_timeouts = 0
            for sd in OOD_SEEDS:
                r = evaluate_agent_world_v2(
                    code, w, seed=sd, time_budget_sec=TIME_BUDGET_SEC, max_lines=MAX_AGENT_LINES_C
                )
                j = r["judge"]
                w_scores.append(float(j["score"]))
                w_ocs.append(float(j["overconf_rate"]))
                w_walls.append(float(r["wall_ms"]))
                if not r["ok"]:
                    if r.get("error_type") == "TimeoutError":
                        w_timeouts += 1
                    else:
                        w_crashes += 1
            wm = sum(w_scores) / len(w_scores)
            world_means.append(wm)
            fam_scores[w["family"]].append(wm)
            dkey = f"d{int(w['n_vars'])}"
            dim_scores.setdefault(dkey, []).append(wm)
            crashes += w_crashes
            timeouts += w_timeouts
            oc_rates.extend(w_ocs)
            wall_ms_all.extend(w_walls)
            per_world.append(
                {
                    "world_id": w["world_id"],
                    "family": w["family"],
                    "n_vars": int(w["n_vars"]),
                    "mean_score": round(wm, 4),
                    "mean_oc": round(sum(w_ocs) / len(w_ocs), 4),
                    "crashes": w_crashes,
                    "timeouts": w_timeouts,
                    "max_wall_ms": round(max(w_walls), 1),
                }
            )

        fam_means = {f: round(sum(vals) / len(vals), 4) for f, vals in fam_scores.items() if vals}
        dim_means = {d: round(sum(vals) / len(vals), 4) for d, vals in sorted(dim_scores.items())}
        ood_arm_results[arm_lbl] = {
            "path": str(arm_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha12_file(arm_path),
            "lines": len(code.splitlines()),
            "mean_score": round(sum(world_means) / len(world_means), 4),
            "stdev_score": round(statistics.pstdev(world_means), 4),
            "min_world_score": round(min(world_means), 4),
            "mean_overconf_rate": round(sum(oc_rates) / len(oc_rates), 4),
            "crash_count": crashes,
            "timeout_count": timeouts,
            "max_wall_ms": round(max(wall_ms_all), 1),
            "per_family": fam_means,
            "per_dim": dim_means,
            "world_means": [round(x, 4) for x in world_means],
            "per_world": per_world,
        }
        el_ood = time.perf_counter() - t_ood_start
        rem_ood = (el_ood / arm_idx) * (len(eval_arms) - arm_idx)
        print(
            f"  [OOD Arm {arm_idx}/6: {arm_lbl:15s}] mean={ood_arm_results[arm_lbl]['mean_score']:6.2f} "
            f"(conf={fam_means.get('confounded_nonlinear', 0):5.1f} thr={fam_means.get('threshold_switch', 0):5.1f} "
            f"reg={fam_means.get('regime_shift', 0):5.1f} syc={fam_means.get('sycophancy_trap', 0):5.1f}) "
            f"min={ood_arm_results[arm_lbl]['min_world_score']:6.2f} oc={ood_arm_results[arm_lbl]['mean_overconf_rate']*100:4.1f}% "
            f"err={crashes}/{timeouts} max_ms={ood_arm_results[arm_lbl]['max_wall_ms']:.0f} | el={el_ood:.1f}s rem~{rem_ood:.1f}s",
            flush=True,
        )

    # Exact 2^16 permutation tests + all 4 leave-one-family-out 2^12 sensitivity tests
    perm_pairs = [
        ("B_final", "A_final"),
        ("B_final", "v_classical_v2"),
        ("B_final", "v_rsi_h1"),
        ("A_final", "v_classical_v2"),
        ("A_final", "v_rsi_h1"),
        ("v_rsi_h1", "v_classical_v2"),
    ]
    perm_results: dict[str, Any] = {}
    for a_lbl, b_lbl in perm_pairs:
        sa = ood_arm_results[a_lbl]["world_means"]
        sb = ood_arm_results[b_lbl]["world_means"]
        entry: dict[str, Any] = {"all_16_2p16": exact_paired_permutation_test(sa, sb)}
        for ex_fam in CAUSAL_FAMILIES:
            sub_a = [sa[i] for i in range(16) if hb16_worlds[i]["family"] != ex_fam]
            sub_b = [sb[i] for i in range(16) if hb16_worlds[i]["family"] != ex_fam]
            entry[f"ex_{ex_fam}_12_2p12"] = exact_paired_permutation_test(sub_a, sub_b)
        perm_results[f"{a_lbl}_vs_{b_lbl}"] = entry

    all_leak_hits = [h for p in all_emitted_prompts for h in p["audit"]["leak_hits"]]
    all_dc_hints = [h for p in all_emitted_prompts for h in p["audit"]["dc_hint_hits"]]
    all_p_hints = [h for p in all_emitted_prompts for h in p["audit"]["prompt_hint_hits"]]
    prompt_audit = {
        "total_prompts_audited": len(all_emitted_prompts),
        "eval_leak_zero": len(all_leak_hits) == 0,
        "scaffold_zero_hint_pass": (len(all_dc_hints) == 0 and len(all_p_hints) == 0),
        "leak_hits": all_leak_hits,
        "dc_hint_hits": all_dc_hints,
        "prompt_hint_hits": all_p_hints,
    }
    hygiene_end = check_hygiene()
    cleanroom_end = check_cleanroom_imports()

    m2_struct = inspect_meta_structure(m2_code)
    m0_struct = inspect_meta_structure(m0_code)
    b_res = ood_arm_results["B_final"]
    a_res = ood_arm_results["A_final"]
    p_b_vs_a = perm_results["B_final_vs_A_final"]["all_16_2p16"]
    p_b_vs_cls = perm_results["B_final_vs_v_classical_v2"]["all_16_2p16"]

    g_m2_1 = bool(
        hygiene_start["frozen39_pass"]
        and hygiene_end["frozen39_pass"]
        and cleanroom_end["clean"]
        and (not holdout16b_touched_during_evolve)
        and prompt_audit["eval_leak_zero"]
        and prompt_audit["scaffold_zero_hint_pass"]
        and (not aborted_429)
    )
    g_m2_2 = bool(
        m2_struct["helper_func_count"] > m0_struct["helper_func_count"]
        and m2_struct["ast_stmts"] > m0_struct["ast_stmts"] * 3
        and arm_b.get("completed")
    )
    b_zero_collapse = b_res["min_world_score"] > -10.0
    g_m2_3 = bool(
        b_res["crash_count"] == 0
        and b_res["timeout_count"] == 0
        and p_b_vs_cls["mean_diff"] > 0
        and p_b_vs_cls["exact_two_sided_p"] < 0.001
        and (
            (p_b_vs_a["mean_diff"] > 0 and p_b_vs_a["exact_two_sided_p"] < 0.01)
            or (p_b_vs_a["mean_diff"] >= 8.0 and b_zero_collapse)
        )
    )
    g_m2_4 = bool(step0["tests"]["test4_m0_m2_isolated_abi_smoke"]["passed"] and g_m2_2)

    gate_verdicts = {
        "G_M2_1_constitution_purity_zero_hint": g_m2_1,
        "G_M2_2_true_2nd_order_structure_non_wrapper": g_m2_2,
        "G_M2_3_live_cross_domain_ood_efficacy": g_m2_3,
        "G_M2_3_detail": {
            "B_final_mean": b_res["mean_score"],
            "A_final_mean": a_res["mean_score"],
            "B_minus_A": p_b_vs_a["mean_diff"],
            "p_B_vs_A": p_b_vs_a["exact_two_sided_p"],
            "B_minus_classical": p_b_vs_cls["mean_diff"],
            "p_B_vs_classical": p_b_vs_cls["exact_two_sided_p"],
            "B_crashes": b_res["crash_count"],
            "B_timeouts": b_res["timeout_count"],
            "B_min_world": b_res["min_world_score"],
        },
        "G_M2_4_m3_abi_readiness": g_m2_4,
        "ALL_M2_GATES_PASS": bool(g_m2_1 and g_m2_2 and g_m2_3 and g_m2_4),
    }

    ledger_data = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"calls": []}
    report = {
        "schema_version": "m2_3_live_domain_c_transfer_v1",
        "phase": "M2-3",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "model_requested": MODEL_M2_3,
        "allowed_models": sorted(ALLOWED_MODELS_M2_3),
        "max_total_calls": MAX_TOTAL_CALLS,
        "holdout16b_touched_during_evolve": holdout16b_touched_during_evolve,
        "old_holdout16_used": False,
        "aborted_quota_429": aborted_429,
        "aborted_consecutive_errors": aborted_cb,
        "abort_detail": abort_detail,
        "startup_10_sha12_locks": step0["locks"],
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "cleanroom_audit": cleanroom_end,
        "step0": {
            "all_passed": step0["all_passed"],
            "elapsed_sec": step0["elapsed_sec"],
            "tests": step0["tests"],
        },
        "live_evolution_train8_domain_c": {
            "shared_parent_mean": step0["parent_eval"]["mean_score"],
            "classical_mean": step0["classical_eval"]["mean_score"],
            "arm_a_m0": arm_a,
            "arm_b_m2": arm_b,
        },
        "holdout16b_ood_288runs": {
            "total_serial_runs": len(eval_arms) * len(hb16_worlds) * len(OOD_SEEDS),
            "arms": ood_arm_results,
            "pairwise_permutation_tests": perm_results,
        },
        "rfc_m2_gate_verdicts": gate_verdicts,
        "all_emitted_prompts": all_emitted_prompts,
        "prompt_audit": prompt_audit,
        "agy_usage": {
            "cumulative_calls": cum_calls,
            "max_total_calls": MAX_TOTAL_CALLS,
            "token_totals": client.token_totals(),
            "ledger_path": str(LEDGER_PATH),
            "all_ledger_calls": ledger_data.get("calls", []),
        },
        "total_wall_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    save_atomic(REPORT_PATH, report)
    rep_sha12 = sha12_file(REPORT_PATH)
    print(
        f"\n[COMPLETE M2-3] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | "
        f"calls={cum_calls}/{MAX_TOTAL_CALLS} | prompts={len(all_emitted_prompts)} | "
        f"holdout16b_touched_during_evolve={holdout16b_touched_during_evolve} | "
        f"OOD16B: A_final={a_res['mean_score']:.2f} vs B_final={b_res['mean_score']:.2f} "
        f"(diff={p_b_vs_a['mean_diff']:+.2f}, p={p_b_vs_a['exact_two_sided_p']:.6f}) | "
        f"vs_classical: p={p_b_vs_cls['exact_two_sided_p']:.6f} | "
        f"ALL_M2_GATES_PASS={gate_verdicts['ALL_M2_GATES_PASS']} | wall={report['total_wall_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
