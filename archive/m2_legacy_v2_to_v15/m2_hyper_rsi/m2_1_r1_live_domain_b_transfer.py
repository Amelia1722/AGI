"""Phase M2 Stage M2-1 Retry 1: Surgical 2-Fix Live Cross-Domain Transfer (M_0 vs M_best)
on Domain B Train 8 + Sealed Hold-out 16B 384-Run OOD Showdown.

Surgical fixes (100% symmetric for M_0 and M_best; RFC §5 single allowed design fix):
  1. Execution-trace wiring fix: exact key match to `evaluate_sym_suite_i2` (`top1_acc`,
     `overconf_rate`, `crashes`, `timeouts`, `trace_summary`) + direct reuse of
     `r3i_proto_i2_train8._trace_telemetry_block_i2(parent_r3i_eval)`.
  2. Strict SEARCH/REPLACE patch format specification in symmetric `domain_contract`
     + first-priority `apply_search_replace_i1` in `extract_or_patch_agent_code`.

Zero modifications to frozen 39, immutable 93, existing `m2_1_live_domain_b_transfer.py`,
`proto_m2_1/`, or `stage_m2_1_live_transfer_seed012.json` (`ca94339ae1c5`).
"""
from __future__ import annotations

import argparse
import ast
import ctypes
from ctypes import wintypes
import hashlib
import json
import msvcrt
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
M2_DIR = Path(__file__).resolve().parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3I_DIR = REPO_ROOT / "r3i_symbolic"

for _p in (str(M2_DIR), str(R3D_DIR), str(R3I_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m2_sandbox  # noqa: E402
from m2_sandbox import MetaAgentJobSession, inspect_meta_structure  # noqa: E402
from m2_1_live_domain_b_transfer import (  # noqa: E402
    exact_paired_permutation_test,
    run_agent_on_hb16_world,
)
from r3d_agy import AgyClient, CircuitBreakerOpen, HardCapExceeded  # noqa: E402
from r3i_proto import (  # noqa: E402
    HEADLESS_NO_TOOL_PREFIX,
    is_quota_429_response,
)
from r3i_proto_i1_mini import apply_search_replace_i1, inspect_agent_code_metrics  # noqa: E402
from r3i_proto_i2_train8 import (  # noqa: E402
    BANNED_LEAK_TOKENS_I2,
    BANNED_SCAFFOLD_HINTS_I2,
    _trace_telemetry_block_i2,
    evaluate_sym_suite_i2,
    evaluate_train8_world_with_trace,
)

# ---------------- Constants & Isolated Output Paths ----------------

MODEL_M2_1 = "gemini-4-neon-medium"
ALLOWED_MODELS_M2_1 = frozenset({MODEL_M2_1})
MAX_CALLS_PER_ARM = 3
MAX_TOTAL_CALLS = 6
PRINT_TIMEOUT_SEC = 450

MAX_META_LINES = 1000
MAX_AGENT_LINES = 2000
EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0

R3I_DATA_DIR = R3I_DIR / "data"
TRAIN8_SYM_PATH = R3I_DATA_DIR / "train8_sym_worlds.json"
OLD_HOLDOUT16_PATH = R3I_DATA_DIR / "holdout16_sym_worlds_sealed.json"
HOLDOUT16B_PATH = R3I_DATA_DIR / "holdout16b_sym_worlds_sealed.json"
MANIFEST_16B_PATH = R3I_DATA_DIR / "manifest_r3i_16b.json"

R3I_OUT = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
M2_OUT = REPO_ROOT / "sandbox_outputs" / "m2_hyper_rsi"
DIAG_DIR = M2_OUT / "diag_0api"
OLD_M2_1_REPORT = M2_OUT / "stage_m2_1_live_transfer_seed012.json"

PROTO_R1_DIR = M2_OUT / "proto_m2_1_r1"
LEDGER_PATH = M2_OUT / "agy_usage_m2_1_r1_ledger.json"
CKPT_PATH = M2_OUT / "stage_m2_1_r1_live_transfer_ckpt.json"
REPORT_PATH = M2_OUT / "stage_m2_1_r1_live_transfer_seed012.json"

REQUIRED_STARTUP_13_SHA12: dict[str, tuple[Path, str]] = {
    "meta_v0_greedy.py": (DIAG_DIR / "meta_v0_greedy.py", "bd285e3770e6"),
    "cand_m2_0_r1_s3.py": (DIAG_DIR / "cand_m2_0_r1_s3.py", "f3bec03e7747"),
    "train8_sym_worlds.json": (TRAIN8_SYM_PATH, "fe6dde4ecb9b"),
    "holdout16_sym_worlds_sealed.json": (OLD_HOLDOUT16_PATH, "6f36fc24ba5a"),
    "v0_naive_sym.py": (R3I_OUT / "proto_i0" / "v0_naive_sym.py", "b5b87702ec2c"),
    "v_sycophant_sym.py": (R3I_OUT / "proto_i0" / "v_sycophant_sym.py", "200f288dcff4"),
    "v_classical_sym.py": (R3I_OUT / "proto_i0" / "v_classical_sym.py", "890a166ed560"),
    "v_flat_r1.py": (R3I_OUT / "proto_r1" / "v_flat_r1.py", "54a455fb256c"),
    "v_rsi_r1.py": (R3I_OUT / "proto_r1" / "v_rsi_r1.py", "7ee9fc81fb7b"),
    "v_rsi_i2.py": (R3I_OUT / "proto_i2" / "v_rsi_i2.py", "09f700380f43"),
    "holdout16b_sym_worlds_sealed.json": (HOLDOUT16B_PATH, "156563a22dd0"),
    "manifest_r3i_16b.json": (MANIFEST_16B_PATH, "b00162070663"),
    "stage_m2_1_live_transfer_seed012.json": (OLD_M2_1_REPORT, "ca94339ae1c5"),
}

BANNED_LEAK_TOKENS_R1: tuple[str, ...] = tuple(
    sorted(
        set(BANNED_LEAK_TOKENS_I2)
        | {f"hb{f}_0{i}" for f in range(1, 5) for i in range(1, 5)}
        | {"holdout16b", "holdout16_sym", "manifest_r3i_16b"}
    )
)

BANNED_SCAFFOLD_HINTS_R1: tuple[str, ...] = tuple(
    sorted(
        set(BANNED_SCAFFOLD_HINTS_I2)
        | {f"hb{f}_0{i}" for f in range(1, 5) for i in range(1, 5)}
    )
)

FORBIDDEN_CLEANROOM_IMPORTS = frozenset({"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"})


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_file(p: Path) -> str:
    return sha256_file(p)[:12]


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]


def save_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def validate_m2_1_model(model: str) -> str:
    if model not in ALLOWED_MODELS_M2_1:
        raise ValueError(
            f"Disallowed model for Phase M2-1 R1: {model!r}. Allowed ONLY: {sorted(ALLOWED_MODELS_M2_1)}"
        )
    return model


def verify_startup_13_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for label, (path, exp) in REQUIRED_STARTUP_13_SHA12.items():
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


def audit_prompt_m2_1_r1(prompt: str, parent_code: str) -> dict[str, Any]:
    full_low = prompt.lower()
    leak_hits = [tok for tok in BANNED_LEAK_TOKENS_R1 if tok in full_low]
    stripped = prompt.replace(parent_code.rstrip(), "")
    st_low = stripped.lower()
    hint_hits = [tok for tok in BANNED_SCAFFOLD_HINTS_R1 if tok in st_low]
    return {
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(hint_hits) == 0,
        "leak_hits": leak_hits,
        "hint_hits": hint_hits,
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
# Surgical Fix 1: Exact Key Wiring & Reuse of _trace_telemetry_block_i2
# ==============================================================================


def convert_r3i_eval_to_meta_report(r3i_eval: dict[str, Any]) -> dict[str, Any]:
    """Exact key match to r3i_proto_i2_train8.evaluate_sym_suite_i2 output."""
    per_task: list[dict[str, Any]] = []
    for idx, pw in enumerate(r3i_eval.get("per_world") or []):
        tr = pw.get("trace_summary") or {}
        cal = tr.get("calibration") or {}
        tj = tr.get("trajectory") or {}
        aux_compact = {
            "top1_acc": round(float(pw["top1_acc"]), 4),
            "overconf_rate": round(float(pw["overconf_rate"]), 4),
            "ece": cal.get("ece"),
            "brier": cal.get("brier"),
            "conf_right": cal.get("mean_conf_right"),
            "conf_wrong": cal.get("mean_conf_wrong"),
            "prior_match": tr.get("prior_match_slice"),
            "seq_len": tr.get("seq_len_slice"),
            "traj_consistency": tj.get("traj_consistency"),
        }
        per_task.append(
            {
                "anon_id": str(pw.get("anon_id") or f"E{idx + 1}"),
                "score": round(float(pw["mean_score"]), 4),
                "wall_ms": round(float(pw["mean_wall_ms"]), 1),
                "ok": bool(pw["crashes"] == 0 and pw["timeouts"] == 0),
                "aux": aux_compact,
            }
        )
    return {
        "mean_score": round(float(r3i_eval["mean_score"]), 4),
        "per_task": per_task,
        "crashes": int(r3i_eval["crash_count"]),
        "timeouts": int(r3i_eval["timeout_count"]),
        "line_count": int(r3i_eval["line_count"]),
        "ast_stmts": int(r3i_eval["ast_stmt_count"]),
    }


def build_symmetric_domain_b_contract(parent_r3i_eval: dict[str, Any]) -> str:
    """Identical neutral Domain B contract + real _trace_telemetry_block_i2 + strict SEARCH/REPLACE format."""
    parent_lines = int(parent_r3i_eval.get("line_count", 1290))
    rem_lines = max(0, MAX_AGENT_LINES - parent_lines)
    telemetry_block = _trace_telemetry_block_i2(parent_r3i_eval)

    return "\n".join(
        [
            "Implement a pure Python standard-library module (<= 2000 lines) defining two top-level functions:",
            "  1. `explore(env, seed: int) -> dict` (returns JSON-serializable `model_state`)",
            "     - `env` attributes: `n_channels`, `input_alphabet`, `output_alphabet`, `max_seq_len`,",
            "       `obs_init` (list of `{seq, out}`), `prior_claim` (optional dict), `budget_remaining`, `time_budget_sec`.",
            "     - `env.experiment(seq: list[list[int]]) -> list[int]` queries the environment (up to budget_remaining).",
            "     - Strict 2-stage blind IPC: `eval_queries` does NOT exist during `explore()`; never reference `eval_queries` inside `explore()`.",
            "  2. `predict(model_state: dict, eval_queries: list[list[list[int]]]) -> list[list[float]]`",
            "     - For each query sequence, return a valid probability distribution over `0..output_alphabet-1` summing to 1.0.",
            "     - Scored by multi-class cross-entropy skill score (100 = optimal noisy oracle, 0 = passive marginal, negative = worse than marginal).",
            "     - Hard runtime cap: <= 5.0 seconds per episode (explore + predict combined). Zero crashes and zero timeouts required.",
            f"  - File size budget: current parent is {parent_lines}/{MAX_AGENT_LINES} lines (remaining={rem_lines} lines; hard cap <= {MAX_AGENT_LINES} lines).",
            "",
            "### Parent Generic Execution-Trace Telemetry Across Anonymous Environments (E1..E8)",
            telemetry_block,
            "",
            "### Required Edit Format",
            f"Because the parent file is ~{parent_lines} lines (hard limit {MAX_AGENT_LINES} lines), do NOT rewrite the full file.",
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


# ==============================================================================
# Surgical Fix 2: First-Priority Battle-Tested apply_search_replace_i1
# ==============================================================================


def extract_or_patch_agent_code(raw_text: str, parent_code: str) -> tuple[bool, str, str]:
    """First priority: apply_search_replace_i1 when `<<<<<<< SEARCH` is present.
    Fallback to outermost ```python ... ``` ONLY when `<<<<<<< SEARCH` does not appear at all.
    """
    text = raw_text.replace("\r\n", "\n")

    if "<<<<<<< SEARCH" in text:
        parent_lines = len(parent_code.splitlines())
        max_net_add = max(0, MAX_AGENT_LINES - parent_lines)
        ok_sr, new_code, sr_info = apply_search_replace_i1(
            parent_code,
            text,
            max_net_add=max_net_add,
            max_total_lines=MAX_AGENT_LINES,
        )
        if ok_sr:
            n_blk = sr_info.get("applied_blocks") or sr_info.get("blocks_applied") or "?"
            return True, new_code, f"search_replace({n_blk})"
        return False, parent_code, f"search_replace_failed:{sr_info.get('reason') or sr_info}"

    # Fallback ONLY if no `<<<<<<< SEARCH` exists anywhere in response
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


# ==============================================================================
# Step 0 Mandatory Fail-Fast Checks (6 Tests, 0 API Calls)
# ==============================================================================


def run_step0_checks(
    train8_worlds: list[dict[str, Any]],
    m0_code: str,
    mbest_code: str,
    parent_code: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tests: dict[str, Any] = {}

    # Test 1: 13 startup SHA-12 locks & cleanroom import audit
    locks = verify_startup_13_locks()
    cleanroom = check_cleanroom_imports()
    tests["test1_startup_13_locks_and_cleanroom"] = {
        "passed": bool(len(locks) == 13 and cleanroom["clean"]),
        "lock_count": len(locks),
        "cleanroom_clean": cleanroom["clean"],
    }

    # Evaluate shared parent v_rsi_r1 on Train 8 once (24 blind IPC runs, 0 API)
    parent_r3i_eval = evaluate_sym_suite_i2(parent_code, train8_worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES)
    assert parent_r3i_eval["ok"] and parent_r3i_eval["crash_count"] == 0 and parent_r3i_eval["timeout_count"] == 0
    parent_meta_eval = convert_r3i_eval_to_meta_report(parent_r3i_eval)
    domain_contract = build_symmetric_domain_b_contract(parent_r3i_eval)

    # Test 4 (also generates Step 1 prompts for Test 2, 3, 6): Win32 Job Object isolated 4-func ABI smoke
    t4_info: dict[str, Any] = {}
    step1_prompts: dict[str, str] = {}
    for label, mcode in (("M_0", m0_code), ("M_best", mbest_code)):
        sess = _open_meta_session(mcode, max_lines=MAX_META_LINES)
        try:
            arch = [
                {
                    "id": "gen0_v_rsi_r1",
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
                and (r_lin.get("result") or {}).get("parent_id") == "gen0_v_rsi_r1"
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

    # Test 2: Mechanical telemetry non-missing assertion (CRITICAL regression guard)
    per_task = parent_meta_eval["per_task"]
    all_8_non_empty = len(per_task) == 8 and all(
        (t["aux"]["top1_acc"] > 0.0)
        and (t["aux"]["ece"] is not None)
        and (t["aux"]["brier"] is not None)
        and bool(t["aux"]["traj_consistency"])
        for t in per_task
    )
    bad_markers = ("ece=None", "early=None", "acc=0.0%")
    prompt_marker_hits = {
        lbl: [mk for mk in bad_markers if mk in txt] for lbl, txt in step1_prompts.items()
    }
    tests["test2_telemetry_non_missing_assert"] = {
        "passed": bool(all_8_non_empty and all(len(h) == 0 for h in prompt_marker_hits.values())),
        "all_8_meta_report_fields_populated": all_8_non_empty,
        "bad_marker_hits": prompt_marker_hits,
        "sample_E1_aux": per_task[0]["aux"],
        "sample_E5_aux": per_task[4]["aux"],
    }

    # Test 3: SEARCH/REPLACE syntax presence in both prompts + roundtrip apply_search_replace_i1 + eval_queries reject
    sr_tokens = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
    both_have_sr = all(all(tok in txt for tok in sr_tokens) for txt in step1_prompts.values())
    dummy_parent = (
        "def explore(env, seed):\n"
        "    return {'x': 1}\n\n"
        "def predict(model_state, eval_queries):\n"
        "    return [[0.5, 0.5] for _ in eval_queries]\n"
    )
    sr_resp = "<<<<<<< SEARCH\n    return {'x': 1}\n=======\n    return {'x': 2}\n>>>>>>> REPLACE"
    ok_sr, code_sr, mode_sr = extract_or_patch_agent_code(sr_resp, dummy_parent)
    bad_explore = (
        "def explore(env, seed):\n"
        "    _ = env.eval_queries\n"
        "    return {}\n\n"
        "def predict(ms, eq):\n"
        "    return [[0.5, 0.5] for _ in eq]\n"
    )
    cmeta_bad = inspect_agent_code_metrics(bad_explore, max_lines=MAX_AGENT_LINES)
    tests["test3_search_replace_prompt_and_patcher_roundtrip"] = {
        "passed": bool(
            both_have_sr
            and ok_sr
            and mode_sr.startswith("search_replace(")
            and "return {'x': 2}" in code_sr
            and cmeta_bad["explore_has_eval_queries"] is True
        ),
        "both_prompts_have_sr_delimiters": both_have_sr,
        "sr_mode": mode_sr,
        "bad_explore_caught": cmeta_bad["explore_has_eval_queries"],
    }

    tests["test4_m0_mbest_isolated_abi_smoke"] = {
        "passed": all(v["ok"] for v in t4_info.values()),
        "arms": t4_info,
    }

    # Test 5: 2-stage blind IPC loophole check + model guard + 429 CB
    loophole_a = (
        "def explore(env, seed):\n"
        "    x = env.eval_queries\n"
        "    return {'n': len(x)}\n"
        "def predict(ms, eq):\n"
        "    return [[0.5, 0.5] for _ in eq]\n"
    )
    res_la = evaluate_train8_world_with_trace(loophole_a, train8_worlds[0], seed=0, time_budget_sec=3.0)
    high_rej = False
    try:
        validate_m2_1_model("gemini-4-neon-high")
    except ValueError:
        high_rej = True
    med_ok = validate_m2_1_model(MODEL_M2_1) == MODEL_M2_1
    cb_429 = is_quota_429_response({"stderr_tail": "HTTP 429 RESOURCE_EXHAUSTED quota exceeded"})
    cb_clean = not is_quota_429_response({"stderr_tail": "", "text": "def explore(env, seed): return {}"})
    tests["test5_ipc_loophole_model_guard_and_429_cb"] = {
        "passed": bool((not res_la["ok"]) and high_rej and med_ok and cb_429 and cb_clean),
        "loophole_a_blocked": not res_la["ok"],
        "loophole_a_err": res_la.get("error_type"),
        "neon_high_rejected": high_rej,
        "neon_medium_accepted": med_ok,
        "cb_429_triggers": cb_429,
        "cb_no_fp": cb_clean,
    }

    # Test 6: Zero-leak / zero-hint audit on real Step 1 prompts for BOTH M_0 & M_best
    t6_audits = {lbl: audit_prompt_m2_1_r1(p, parent_code) for lbl, p in step1_prompts.items()}
    tests["test6_zero_leak_zero_hint_step1_prompts"] = {
        "passed": all(a["eval_leak_zero"] and a["scaffold_zero_hint_pass"] for a in t6_audits.values()),
        "audits": t6_audits,
    }

    all_passed = all(bool(v["passed"]) for v in tests.values())
    return {
        "all_passed": all_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locks": locks,
        "parent_r3i_eval": parent_r3i_eval,
        "tests": tests,
    }


# ==============================================================================
# Live 3-Step Arm Evolution Runner (100% Symmetric Outer Harness)
# ==============================================================================


def run_live_arm(
    arm_name: str,
    meta_code: str,
    parent_code: str,
    parent_r3i_eval: dict[str, Any],
    train8_worlds: list[dict[str, Any]],
    client: AgyClient,
    all_emitted_prompts: list[dict[str, Any]],
    ckpt_state: dict[str, Any],
    t_global_start: float,
) -> dict[str, Any]:
    arm_key = f"arm_{arm_name}"
    if arm_key in ckpt_state and ckpt_state[arm_key].get("completed"):
        print(
            f"[Resume M2-1 R1] Skipping completed {arm_key} (final_mean={ckpt_state[arm_key]['final_train_mean']:.2f})",
            flush=True,
        )
        return ckpt_state[arm_key]

    parent_meta_eval = convert_r3i_eval_to_meta_report(parent_r3i_eval)
    archive: list[dict[str, Any]] = [
        {
            "id": "gen0_v_rsi_r1",
            "eval": parent_meta_eval,
            "r3i_eval": parent_r3i_eval,
            "code_lines": len(parent_code.splitlines()),
            "role": "champion",
            "code": parent_code,
        }
    ]
    champ_id = "gen0_v_rsi_r1"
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
        print(f"[Resume M2-1 R1] Resuming {arm_key} from step {start_step} (champ={champ_id})", flush=True)

    print(
        f"\n[M2-1 R1 Live {arm_name}] Starting {MAX_CALLS_PER_ARM} steps on Domain B Train 8 "
        f"(parent=v_rsi_r1 mean={parent_r3i_eval['mean_score']:.2f}, model={MODEL_M2_1})...",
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
            domain_contract = build_symmetric_domain_b_contract(p_entry["r3i_eval"])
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
            p_audit = audit_prompt_m2_1_r1(proposal_prompt, p_entry["code"])
            if not (p_audit["eval_leak_zero"] and p_audit["scaffold_zero_hint_pass"]):
                raise RuntimeError(f"Fail-Close: {arm_name} step {s} prompt audit failed: {p_audit}")

            call_num_est = client.used_calls() + 1
            tag = f"m2_1_r1_{arm_name}_s{s}"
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
                call_res = client.call(proposal_prompt, tag=tag, model_override=MODEL_M2_1)
            except (HardCapExceeded, CircuitBreakerOpen) as exc:
                aborted_cb = True
                abort_detail = str(exc)
                break

            raw_text = str(call_res.get("text") or "")
            raw_path = PROTO_R1_DIR / f"raw_call{call_num_est}_{tag}.txt"
            raw_path.write_text(raw_text, encoding="utf-8")

            if is_quota_429_response(call_res):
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
                (PROTO_R1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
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
            # 5. Extract/patch via apply_search_replace_i1 first
            ok_ext, cand_code, ext_mode = extract_or_patch_agent_code(raw_text, p_entry["code"])
            cand_path = PROTO_R1_DIR / f"agent_{arm_name}_cand_step{s}.py"
            cand_path.write_text(cand_code, encoding="utf-8")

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
                (PROTO_R1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(
                    f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})",
                    flush=True,
                )
                continue

            # 6. Constitutional AST & eval_queries guard + Train 8 evaluation (24 blind IPC runs)
            cmeta = inspect_agent_code_metrics(cand_code, max_lines=MAX_AGENT_LINES)
            if (not cmeta["ast_ok"]) or cmeta["explore_has_eval_queries"]:
                errs = list(cmeta["ast_errors"])
                if cmeta["explore_has_eval_queries"]:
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
                        "cand_lines": cmeta["line_count"],
                        "delta_lines": cmeta["line_count"] - p_entry["eval"]["line_count"],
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
                (PROTO_R1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(
                    f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})",
                    flush=True,
                )
                continue

            cand_r3i_eval = evaluate_sym_suite_i2(cand_code, train8_worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES)
            cand_meta_eval = convert_r3i_eval_to_meta_report(cand_r3i_eval)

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
                        "r3i_eval": cand_r3i_eval,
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
                            "r3i_eval": cand_r3i_eval,
                            "code_lines": cand_meta_eval["line_count"],
                            "role": "stone",
                            "code": cand_code,
                        }
                    )

            champ_after = next(a for a in archive if a["id"] == champ_id)
            (PROTO_R1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_after["code"], encoding="utf-8")

            pw_scores = {f"E{i+1}": round(t["score"], 2) for i, t in enumerate(cand_meta_eval["per_task"])}
            delta_lines = cand_meta_eval["line_count"] - p_entry["eval"]["line_count"]
            delta_stmts = cand_meta_eval["ast_stmts"] - p_entry["eval"]["ast_stmts"]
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
                    "cand_max_wall_ms": cand_r3i_eval["max_wall_ms"],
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
            rem_est = (el / max(1, used_now)) * rem_calls + 450.0
            print(
                f"  [{arm_name} Step {s}/3 | call {used_now}/{MAX_TOTAL_CALLS} | {ext_mode}] "
                f"{'PROMOTED' if promote else ('STONE' if archive_stone else 'REJECTED')} ({dec_reason[:64]}) | "
                f"mean={cand_meta_eval['mean_score']:.2f} champ={champ_after['eval']['mean_score']:.2f} "
                f"L={cand_meta_eval['line_count']}({delta_lines:+d}) S={cand_meta_eval['ast_stmts']}({delta_stmts:+d}) "
                f"err={cand_meta_eval['crashes']}/{cand_meta_eval['timeouts']} max_ms={cand_r3i_eval['max_wall_ms']:.0f} | "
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
    final_path = PROTO_R1_DIR / f"agent_{arm_name}_final.py"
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
    parser = argparse.ArgumentParser(description="Phase M2 Stage M2-1 Retry 1 Live Cross-Domain Transfer + Hold-out 16B")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present")
    args = parser.parse_args()

    t_start = time.perf_counter()
    PROTO_R1_DIR.mkdir(parents=True, exist_ok=True)

    hygiene_start = check_hygiene()
    cleanroom_audit = check_cleanroom_imports()
    if not cleanroom_audit["clean"]:
        raise RuntimeError(f"Cleanroom audit failed: {cleanroom_audit}")

    m0_code = (DIAG_DIR / "meta_v0_greedy.py").read_text(encoding="utf-8")
    mbest_code = (DIAG_DIR / "cand_m2_0_r1_s3.py").read_text(encoding="utf-8")
    parent_code = (R3I_OUT / "proto_r1" / "v_rsi_r1.py").read_text(encoding="utf-8")
    train8_worlds = json.loads(TRAIN8_SYM_PATH.read_text(encoding="utf-8"))["worlds"]

    print("[Step 0 M2-1 R1] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    step0 = run_step0_checks(train8_worlds, m0_code, mbest_code, parent_code)
    for k, v in step0["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(
        f"  Shared parent v_rsi_r1 on Train 8: mean={step0['parent_r3i_eval']['mean_score']:.2f} | "
        f"13 locks verified | Hold-out 16B untouched during evolve",
        flush=True,
    )
    print(f"[Step 0 M2-1 R1] Completed in {step0['elapsed_sec']}s | all_pass={step0['all_passed']}", flush=True)
    if not step0["all_passed"]:
        print(json.dumps(step0["tests"], indent=2, ensure_ascii=False), flush=True)
        return 1

    holdout16b_touched_during_evolve = False

    validate_m2_1_model(MODEL_M2_1)
    client = AgyClient(
        ledger_path=LEDGER_PATH,
        model=MODEL_M2_1,
        max_total_calls=MAX_TOTAL_CALLS,
        print_timeout_sec=PRINT_TIMEOUT_SEC,
    )

    ckpt_state: dict[str, Any] = {}
    all_emitted_prompts: list[dict[str, Any]] = []
    if args.resume and CKPT_PATH.exists():
        ckpt_state = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        all_emitted_prompts = ckpt_state.get("all_emitted_prompts") or []
        print(f"[Resume M2-1 R1] Loaded checkpoint with {len(all_emitted_prompts)} persisted prompts.", flush=True)

    # Arm A: M_0 -> A_final
    arm_a = run_live_arm(
        "m0",
        m0_code,
        parent_code,
        step0["parent_r3i_eval"],
        train8_worlds,
        client,
        all_emitted_prompts,
        ckpt_state,
        t_start,
    )

    # Arm B: M_best -> B_final
    if not (arm_a.get("aborted_429") or arm_a.get("aborted_cb")):
        arm_b = run_live_arm(
            "mbest",
            mbest_code,
            parent_code,
            step0["parent_r3i_eval"],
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
    # Final 0-API OOD Showdown on Sealed Hold-out 16B (384 Serial Runs)
    # ==========================================================================
    print(
        "\n[M2-1 R1 Final 0-API OOD Showdown] Opening Hold-out 16B (8 arms x 16 worlds x 3 seeds = 384 serial runs)...",
        flush=True,
    )
    hb16_worlds = json.loads(HOLDOUT16B_PATH.read_text(encoding="utf-8"))["worlds"]
    assert len(hb16_worlds) == 16

    a_final_path = PROTO_R1_DIR / "agent_m0_final.py"
    b_final_path = PROTO_R1_DIR / "agent_mbest_final.py"
    if not a_final_path.exists():
        a_final_path.write_text(parent_code, encoding="utf-8")
    if not b_final_path.exists():
        b_final_path.write_text(parent_code, encoding="utf-8")

    eval_arms: list[tuple[str, Path]] = [
        ("v0_naive_sym", R3I_OUT / "proto_i0" / "v0_naive_sym.py"),
        ("v_sycophant_sym", R3I_OUT / "proto_i0" / "v_sycophant_sym.py"),
        ("v_classical_sym", R3I_OUT / "proto_i0" / "v_classical_sym.py"),
        ("v_flat_r1", R3I_OUT / "proto_r1" / "v_flat_r1.py"),
        ("v_rsi_r1", R3I_OUT / "proto_r1" / "v_rsi_r1.py"),
        ("v_rsi_i2", R3I_OUT / "proto_i2" / "v_rsi_i2.py"),
        ("A_final", a_final_path),
        ("B_final", b_final_path),
    ]

    ood_arm_results: dict[str, Any] = {}
    t_ood_start = time.perf_counter()
    for arm_idx, (arm_lbl, arm_path) in enumerate(eval_arms, start=1):
        code = arm_path.read_text(encoding="utf-8")
        cmeta = inspect_agent_code_metrics(code, max_lines=MAX_AGENT_LINES)
        world_means: list[float] = []
        per_world: list[dict[str, Any]] = []
        fam_scores: dict[str, list[float]] = {"HB1": [], "HB2": [], "HB3": [], "HB4": []}
        crashes = 0
        timeouts = 0
        oc_rates: list[float] = []
        accs: list[float] = []
        wall_ms_all: list[float] = []

        for w in hb16_worlds:
            w_scores: list[float] = []
            w_accs: list[float] = []
            w_ocs: list[float] = []
            w_walls: list[float] = []
            w_crashes = 0
            w_timeouts = 0
            for sd in EVAL_SEEDS:
                r = run_agent_on_hb16_world(code, w, seed=sd, time_budget_sec=TIME_BUDGET_SEC, max_lines=MAX_AGENT_LINES)
                j = r["judge"]
                w_scores.append(float(j["score"]))
                w_accs.append(float(j["top1_acc"]))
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
            crashes += w_crashes
            timeouts += w_timeouts
            accs.extend(w_accs)
            oc_rates.extend(w_ocs)
            wall_ms_all.extend(w_walls)
            per_world.append(
                {
                    "world_id": w["world_id"],
                    "family": w["family"],
                    "mean_score": round(wm, 4),
                    "mean_acc": round(sum(w_accs) / len(w_accs), 4),
                    "mean_oc": round(sum(w_ocs) / len(w_ocs), 4),
                    "crashes": w_crashes,
                    "timeouts": w_timeouts,
                    "max_wall_ms": round(max(w_walls), 1),
                }
            )

        fam_means = {f: round(sum(vals) / len(vals), 4) for f, vals in fam_scores.items()}
        ood_arm_results[arm_lbl] = {
            "path": str(arm_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha12_file(arm_path),
            "lines": cmeta["line_count"],
            "ast_stmts": cmeta["ast_stmt_count"],
            "mean_score": round(sum(world_means) / len(world_means), 4),
            "stdev_score": round(statistics.pstdev(world_means), 4),
            "min_world_score": round(min(world_means), 4),
            "mean_top1_acc": round(sum(accs) / len(accs), 4),
            "mean_overconf_rate": round(sum(oc_rates) / len(oc_rates), 4),
            "crash_count": crashes,
            "timeout_count": timeouts,
            "max_wall_ms": round(max(wall_ms_all), 1),
            "per_family": fam_means,
            "world_means": [round(x, 4) for x in world_means],
            "per_world": per_world,
        }
        el_ood = time.perf_counter() - t_ood_start
        rem_arms = len(eval_arms) - arm_idx
        rem_ood = (el_ood / arm_idx) * rem_arms
        print(
            f"  [OOD Arm {arm_idx}/8: {arm_lbl:15s}] mean={ood_arm_results[arm_lbl]['mean_score']:6.2f} "
            f"(HB1={fam_means['HB1']:6.2f} HB2={fam_means['HB2']:6.2f} HB3={fam_means['HB3']:6.2f} HB4={fam_means['HB4']:6.2f}) "
            f"min={ood_arm_results[arm_lbl]['min_world_score']:6.2f} oc={ood_arm_results[arm_lbl]['mean_overconf_rate']*100:4.1f}% "
            f"err={crashes}/{timeouts} max_ms={ood_arm_results[arm_lbl]['max_wall_ms']:.0f} | el={el_ood:.1f}s rem~{rem_ood:.1f}s",
            flush=True,
        )

    perm_pairs = [
        ("B_final", "A_final"),
        ("B_final", "v_classical_sym"),
        ("B_final", "v_flat_r1"),
        ("B_final", "v_rsi_r1"),
        ("B_final", "v_rsi_i2"),
        ("A_final", "v_classical_sym"),
        ("A_final", "v_rsi_r1"),
        ("v_rsi_i2", "v_rsi_r1"),
    ]
    perm_results: dict[str, Any] = {}
    for a_lbl, b_lbl in perm_pairs:
        sa = ood_arm_results[a_lbl]["world_means"]
        sb = ood_arm_results[b_lbl]["world_means"]
        key = f"{a_lbl}_vs_{b_lbl}"
        ex_hb4_a = [sa[i] for i in range(16) if hb16_worlds[i]["family"] != "HB4"]
        ex_hb4_b = [sb[i] for i in range(16) if hb16_worlds[i]["family"] != "HB4"]
        ex_hb2_a = [sa[i] for i in range(16) if hb16_worlds[i]["family"] != "HB2"]
        ex_hb2_b = [sb[i] for i in range(16) if hb16_worlds[i]["family"] != "HB2"]
        perm_results[key] = {
            "all_16_2p16": exact_paired_permutation_test(sa, sb),
            "ex_hb4_12_2p12": exact_paired_permutation_test(ex_hb4_a, ex_hb4_b),
            "ex_hb2_12_2p12": exact_paired_permutation_test(ex_hb2_a, ex_hb2_b),
        }

    all_leak_hits = [h for p in all_emitted_prompts for h in p["audit"]["leak_hits"]]
    all_hint_hits = [h for p in all_emitted_prompts for h in p["audit"]["hint_hits"]]
    prompt_audit = {
        "total_prompts_audited": len(all_emitted_prompts),
        "eval_leak_zero": len(all_leak_hits) == 0,
        "scaffold_zero_hint_pass": len(all_hint_hits) == 0,
        "leak_hits": all_leak_hits,
        "hint_hits": all_hint_hits,
    }
    hygiene_end = check_hygiene()
    cleanroom_end = check_cleanroom_imports()

    mbest_struct = inspect_meta_structure(mbest_code)
    m0_struct = inspect_meta_structure(m0_code)
    b_res = ood_arm_results["B_final"]
    a_res = ood_arm_results["A_final"]
    p_b_vs_a = perm_results["B_final_vs_A_final"]["all_16_2p16"]
    p_b_vs_cls = perm_results["B_final_vs_v_classical_sym"]["all_16_2p16"]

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
        mbest_struct["helper_func_count"] > m0_struct["helper_func_count"]
        and mbest_struct["ast_stmts"] > m0_struct["ast_stmts"] * 3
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
    g_m2_4 = bool(step0["tests"]["test4_m0_mbest_isolated_abi_smoke"]["passed"] and g_m2_2)

    gate_verdicts = {
        "G_M2_1_constitution_purity_zero_hint": g_m2_1,
        "G_M2_2_true_2nd_order_structure_non_wrapper": g_m2_2,
        "G_M2_3_live_cross_domain_ood_efficacy": g_m2_3,
        "G_M2_3_detail": {
            "B_final_mean": b_res["mean_score"],
            "A_final_mean": a_res["mean_score"],
            "B_minus_A": p_b_vs_a["mean_diff"],
            "p_B_vs_A": p_b_vs_a["exact_two_sided_p"],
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
        "schema_version": "m2_1_r1_live_domain_b_transfer_v1",
        "phase": "M2-1-R1",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "model_requested": MODEL_M2_1,
        "allowed_models": sorted(ALLOWED_MODELS_M2_1),
        "max_total_calls": MAX_TOTAL_CALLS,
        "holdout16b_touched_during_evolve": holdout16b_touched_during_evolve,
        "old_holdout16_used": False,
        "aborted_quota_429": aborted_429,
        "aborted_consecutive_errors": aborted_cb,
        "abort_detail": abort_detail,
        "startup_13_sha12_locks": step0["locks"],
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "cleanroom_audit": cleanroom_end,
        "step0": {
            "all_passed": step0["all_passed"],
            "elapsed_sec": step0["elapsed_sec"],
            "tests": step0["tests"],
        },
        "live_evolution_train8": {
            "shared_parent_mean": step0["parent_r3i_eval"]["mean_score"],
            "arm_a_m0": arm_a,
            "arm_b_mbest": arm_b,
        },
        "holdout16b_ood_384runs": {
            "total_serial_runs": len(eval_arms) * len(hb16_worlds) * len(EVAL_SEEDS),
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
        f"\n[COMPLETE M2-1 R1] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | "
        f"calls={cum_calls}/{MAX_TOTAL_CALLS} | prompts={len(all_emitted_prompts)} | "
        f"holdout16b_touched_during_evolve={holdout16b_touched_during_evolve} | "
        f"OOD16B: A_final={a_res['mean_score']:.2f} vs B_final={b_res['mean_score']:.2f} "
        f"(diff={p_b_vs_a['mean_diff']:+.2f}, p={p_b_vs_a['exact_two_sided_p']:.6f}) | "
        f"v_rsi_i2={ood_arm_results['v_rsi_i2']['mean_score']:.2f} | "
        f"ALL_M2_GATES_PASS={gate_verdicts['ALL_M2_GATES_PASS']} | wall={report['total_wall_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
