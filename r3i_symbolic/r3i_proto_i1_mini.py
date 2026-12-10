"""Phase R3-I1-Mini: Generic Execution-Trace Feedback x Pareto Non-Dominated Archive (3-Step Verification).

- Starting champion: frozen `v_rsi_r1.py` (SHA-12: `7ee9fc81fb7b`, Train 4 mean `39.7956`).
- Two orthogonal architectural upgrades over R3-I0 Retry 1:
  1. Symmetric, zero-hint, zero-leak generic execution-trace statistics across E1..E4:
     - Calibration stats (`ece`, `brier`, `mean_conf_right`, `mean_conf_wrong`)
     - Anonymized slice error stats (`by_class_ce/acc`, `prior_match_slice`, `seq_len_slice`)
     - Phase-1 trajectory temporal consistency (`label_freq_early/late`, `traj_consistency: {within_early, within_late, early_to_late}`)
     - Optional agent self-report `model_state["diag"]` (JSON <= 240 chars)
  2. Pareto Non-Dominated Archive (champion + up to 2 specialists):
     - Retains stepping-stone specialists (`crash==0, timeout==0, mean >= champ - 8.0`, and >= +3.0 on at least one E_k)
       and surfaces their anonymized scores + compact <=60-line unified diff excerpt to enable crossover in next steps.
- Strict Win32 Job Object + 2-Stage Blind IPC (bit-exact score parity with `r3i_sandbox.py` asserted in Step 0).
- Model locked strictly to `gemini-4-neon-medium`, `MAX_TOTAL_CALLS = 3`, immediate 429 CB + 2-strike CB, `--resume`.
- Zero edits to frozen 39, immutable 75, or existing r3i_* assets. `all_holdouts_touched == False`.
- Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
from ctypes import wintypes
import difflib
import hashlib
import json
import math
import msvcrt
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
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
    cross_entropy_single,
    normalize_prob_dist,
    score_predictions_sym,
    simulate_symbolic_seq,
)
from r3i_proto import (  # noqa: E402
    BANNED_LEAK_TOKENS,
    BANNED_SCAFFOLD_HINTS,
    HEADLESS_NO_TOOL_PREFIX,
    ast_stmt_mdl_required_gain_sym,
    is_quota_429_response,
)
from r3i_sandbox import (  # noqa: E402
    CREATE_NO_WINDOW,
    CREATE_SUSPENDED,
    HANDLE_FLAG_INHERIT,
    JOB_MEMORY_MB_DEFAULT,
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_JOB_MEMORY,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation,
    PROCESS_INFORMATION,
    SECURITY_ATTRIBUTES,
    STARTF_USESTDHANDLES,
    STARTUPINFOW,
    FailCloseSandboxError,
    audit_agent_ast_sym,
    evaluate_sym_agent_world,
    kernel32,
    strip_sym_world_phase1,
)

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
PROTO_I0_DIR = OUT_DIR / "proto_i0"
PROTO_R1_DIR = OUT_DIR / "proto_r1"
PROTO_I1_DIR = OUT_DIR / "proto_i1_mini"
FINAL_JSON_PATH = OUT_DIR / "stage_r3i1_mini_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3i1_mini_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3i1_mini_ledger.json"

REQUIRED_MODEL_I1 = "gemini-4-neon-medium"
MAX_AGENT_LINES_I1 = 2000
MAX_TOTAL_CALLS = 3
EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0
PARETO_MAX_SPECIALISTS = 2
PARETO_MAX_MEAN_DROP = 8.0
PARETO_MIN_ENV_GAIN = 3.0

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "train4_sym_worlds.json": (TRAIN4_SYM_WORLDS_PATH, "6747e840785b"),
    "v_classical_sym.py": (PROTO_I0_DIR / "v_classical_sym.py", "890a166ed560"),
    "v_flat_r1.py": (PROTO_R1_DIR / "v_flat_r1.py", "54a455fb256c"),
    "v_rsi_r1.py": (PROTO_R1_DIR / "v_rsi_r1.py", "7ee9fc81fb7b"),
    "stage_r3i0_r1_sym_proto_seed0.json": (OUT_DIR / "stage_r3i0_r1_sym_proto_seed0.json", "0948ca5c3ca1"),
}

BANNED_SCAFFOLD_HINTS_I1: tuple[str, ...] = tuple(
    sorted(set(BANNED_SCAFFOLD_HINTS) | {"drift", "nonstationary", "non-stationary", "falsify", "falsif"})
)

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


def validate_model_i1(model: str) -> str:
    m = validate_model(model)
    if m != REQUIRED_MODEL_I1:
        raise ValueError(f"Phase R3-I1-Mini strictly allows ONLY '{REQUIRED_MODEL_I1}', got '{m}'")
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


def audit_prompts_clean_i1(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    leak_hits = []
    scaffold_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        # Strip agent code / diff fenced blocks before scaffold zero-hint check
        scaffold_low = re.sub(r"```(?:python|diff)\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_SCAFFOLD_HINTS_I1:
            if re.search(r"(?<![a-z0-9_])" + re.escape(tok) + r"(?![a-z0-9_])", scaffold_low):
                scaffold_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(scaffold_hits) == 0,
        "leak_hits": leak_hits,
        "scaffold_hits": scaffold_hits,
    }


def inspect_agent_code_metrics(code: str, max_lines: int = MAX_AGENT_LINES_I1) -> dict[str, Any]:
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


def apply_search_replace_i1(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int,
    max_total_lines: int = MAX_AGENT_LINES_I1,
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
        return False, parent_code, {"reason": "net_add_exceeded", "net_add": net_add, "max_net_add": max_net_add}
    if len(new_lines) > max_total_lines:
        return False, parent_code, {"reason": "max_total_lines_exceeded", "total_lines": len(new_lines)}

    cmeta = inspect_agent_code_metrics(cur, max_lines=max_total_lines)
    if not cmeta["ast_ok"]:
        return False, parent_code, {"reason": "ast_audit_failed", "errors": cmeta["ast_errors"]}
    if cmeta["explore_has_eval_queries"]:
        return False, parent_code, {"reason": "explore_references_eval_queries"}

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


# ==============================================================================
# Strict 2-Stage Blind IPC Runner + Generic Execution Trace Collector
# ==============================================================================

_CHILD_IPC_RUNNER_TRACE_SRC = r"""import io
import json
import sys
from pathlib import Path

def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    real_in = sys.stdin
    real_out = sys.stdout
    sys.stdout = io.StringIO()

    init_line = real_in.readline()
    if not init_line:
        raise RuntimeError("Missing Phase 1 IPC init payload")
    init = json.loads(init_line)

    class BlindSymEnvClient:
        def __init__(self, cfg):
            self.n_channels = int(cfg["n_channels"])
            self.input_alphabet = int(cfg["input_alphabet"])
            self.output_alphabet = int(cfg["output_alphabet"])
            self.max_seq_len = int(cfg["max_seq_len"])
            self.obs_init = [
                {"seq": [list(st) for st in r["seq"]], "out": [int(y) for y in r["out"]]}
                for r in cfg["obs_init"]
            ]
            pc = cfg.get("prior_claim") or {}
            self.prior_claim = {
                "rules": [
                    {"cond": [[int(c[0]), int(c[1])] for c in r["cond"]], "pred_out": int(r["pred_out"])}
                    for r in pc.get("rules", [])
                ],
                "confidence": float(pc.get("confidence", 0.0)),
            }
            self.budget_remaining = int(cfg["budget"])
            self.time_budget_sec = float(cfg["time_budget_sec"])
            self._closed = False

        def experiment(self, seq):
            if not isinstance(seq, (list, tuple)) or len(seq) == 0:
                raise TypeError("seq must be non-empty list[list[int]]")
            clean = [[int(v) for v in step] for step in seq]
            if self._closed:
                real_out.write(json.dumps({"cmd": "experiment", "seq": clean}, separators=(",", ":")) + "\n")
                real_out.flush()
                raise RuntimeError("experiment_after_explore_closed")
            if self.budget_remaining <= 0:
                raise RuntimeError("Experiment budget exhausted")
            real_out.write(json.dumps({"cmd": "experiment", "seq": clean}, separators=(",", ":")) + "\n")
            real_out.flush()
            resp_line = real_in.readline()
            if not resp_line:
                raise RuntimeError("IPC channel closed by host")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error", "experiment_failed")))
            self.budget_remaining = int(resp["budget_remaining"])
            return [int(y) for y in resp["out"]]

    env = BlindSymEnvClient(init)
    import agent_mod

    model_state = agent_mod.explore(env, int(init["seed"]))

    diag_str = None
    if isinstance(model_state, dict) and "diag" in model_state:
        try:
            diag_str = json.dumps(model_state["diag"], ensure_ascii=False, separators=(",", ":"))[:240]
        except Exception:
            diag_str = str(model_state["diag"])[:240]

    env._closed = True
    done_msg = {"cmd": "done_explore"}
    if diag_str is not None:
        done_msg["diag"] = diag_str
    real_out.write(json.dumps(done_msg, separators=(",", ":")) + "\n")
    real_out.flush()

    q_line = real_in.readline()
    if not q_line:
        raise RuntimeError("Missing Phase 2 eval_queries payload")
    q_msg = json.loads(q_line)
    if q_msg.get("cmd") != "eval_queries":
        raise RuntimeError(f"Unexpected Phase 2 message: {q_msg.get('cmd')}")
    eval_queries = [[[int(v) for v in st] for st in seq] for seq in q_msg["eval_queries"]]

    preds = agent_mod.predict(model_state, eval_queries)
    out_preds = [[float(v) for v in p] for p in preds]
    real_out.write(json.dumps({"cmd": "submit", "predictions": out_preds}, separators=(",", ":")) + "\n")
    real_out.flush()

if __name__ == "__main__":
    main()
"""


def _hamming_dist(a: list[int], b: list[int]) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def _nn1_agreement(queries: list[tuple[list[int], int]], ref: list[tuple[list[int], int]], leave_one_out: bool) -> float | None:
    if not queries or not ref:
        return None
    if leave_one_out and len(ref) < 2:
        return None
    scores: list[float] = []
    for i, (xq, yq) in enumerate(queries):
        best_d = 10**9
        best_ys: list[int] = []
        for j, (xr, yr) in enumerate(ref):
            if leave_one_out and i == j:
                continue
            d = _hamming_dist(xq, xr)
            if d < best_d:
                best_d = d
                best_ys = [yr]
            elif d == best_d:
                best_ys.append(yr)
        if best_ys:
            scores.append(sum(1.0 for y in best_ys if y == yq) / len(best_ys))
    return round(sum(scores) / len(scores), 4) if scores else None


def _compute_generic_trace(
    full_world: dict[str, Any],
    submitted_preds: list[list[float]] | None,
    exp_log: list[tuple[list[list[int]], list[int]]],
    agent_diag: str | None,
) -> dict[str, Any]:
    """Compute strictly symmetric, zero-hint generic execution-trace statistics."""
    k_out = int(full_world["output_alphabet"])
    max_len = int(full_world["max_seq_len"])
    eval_queries = full_world["eval_queries"]
    truths = full_world["ground_truth"]
    prior_rules = (full_world.get("prior_claim") or {}).get("rules") or []

    # 1. Phase-1 trajectory temporal consistency (obs_init + Phase 1 exp_log ONLY; zero eval_queries/truth)
    traj: list[tuple[list[int], int]] = []
    for rec in full_world["obs_init"]:
        if rec.get("seq") and rec.get("out"):
            traj.append((list(rec["seq"][-1]), int(rec["out"][-1])))
    for seq, out_seq in exp_log:
        if seq and out_seq:
            traj.append((list(seq[-1]), int(out_seq[-1])))

    n_traj = len(traj)
    n1 = n_traj // 3
    n2 = (2 * n_traj) // 3
    early = traj[:n1]
    late = traj[n2:]

    def _freq(part: list[tuple[list[int], int]]) -> list[float]:
        if not part:
            return [round(1.0 / k_out, 4)] * k_out
        cnt = [0] * k_out
        for _, y in part:
            if 0 <= y < k_out:
                cnt[y] += 1
        return [round(c / len(part), 4) for c in cnt]

    traj_stats = {
        "n_obs_total": n_traj,
        "label_freq_early": _freq(early),
        "label_freq_late": _freq(late),
        "traj_consistency": {
            "within_early": _nn1_agreement(early, early, leave_one_out=True),
            "within_late": _nn1_agreement(late, late, leave_one_out=True),
            "early_to_late": _nn1_agreement(late, early, leave_one_out=False),
        },
    }

    # 2. Calibration & anonymized slice error stats from Phase 2 predictions
    if submitted_preds is None or not isinstance(submitted_preds, (list, tuple)) or len(submitted_preds) != len(truths):
        return {
            "valid": False,
            "calibration": {"ece": 1.0, "brier": 2.0, "mean_conf_right": 0.0, "mean_conf_wrong": 1.0},
            "by_class_ce": {},
            "by_class_acc": {},
            "prior_match_slice": None,
            "seq_len_slice": None,
            "trajectory": traj_stats,
            "agent_diag": agent_diag,
        }

    bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    bin_conf: list[list[float]] = [[] for _ in bins]
    bin_acc: list[list[float]] = [[] for _ in bins]
    conf_right: list[float] = []
    conf_wrong: list[float] = []
    briers: list[float] = []
    cls_ces: dict[int, list[float]] = {c: [] for c in range(k_out)}
    cls_accs: dict[int, list[float]] = {c: [] for c in range(k_out)}

    rm_ces: list[float] = []
    rm_accs: list[float] = []
    ru_ces: list[float] = []
    ru_accs: list[float] = []

    sh_ces: list[float] = []
    sh_accs: list[float] = []
    lg_ces: list[float] = []
    lg_accs: list[float] = []
    half_len = max_len // 2

    def _matches_any_rule(x_last: list[int]) -> bool:
        for r in prior_rules:
            cond = r.get("cond") or []
            if not cond:
                continue
            ok = True
            for ch, val in cond:
                if ch < 0 or ch >= len(x_last) or int(x_last[ch]) != int(val):
                    ok = False
                    break
            if ok:
                return True
        return False

    q_n = len(truths)
    for seq, pred, tr in zip(eval_queries, submitted_preds, truths):
        p_hat = normalize_prob_dist(pred, k_out)
        if p_hat is None:
            p_hat = [1.0 / k_out] * k_out
        y_star = int(tr["y_star"])
        p_star = [float(v) for v in tr["p_star"]]
        ce_q = cross_entropy_single(p_star, p_hat)
        best_c = max(range(k_out), key=lambda c: p_hat[c])
        conf = p_hat[best_c]
        is_right = 1.0 if best_c == y_star else 0.0

        brier_q = sum((p_hat[c] - (1.0 if c == y_star else 0.0)) ** 2 for c in range(k_out))
        briers.append(brier_q)
        if is_right > 0.5:
            conf_right.append(conf)
        else:
            conf_wrong.append(conf)
        for bi, (lo_b, hi_b) in enumerate(bins):
            if lo_b <= conf < hi_b:
                bin_conf[bi].append(conf)
                bin_acc[bi].append(is_right)
                break

        cls_ces[y_star].append(ce_q)
        cls_accs[y_star].append(is_right)

        if prior_rules:
            if _matches_any_rule(seq[-1]):
                rm_ces.append(ce_q)
                rm_accs.append(is_right)
            else:
                ru_ces.append(ce_q)
                ru_accs.append(is_right)

        if max_len > 1:
            if len(seq) <= half_len:
                sh_ces.append(ce_q)
                sh_accs.append(is_right)
            else:
                lg_ces.append(ce_q)
                lg_accs.append(is_right)

    ece = 0.0
    for bc, ba in zip(bin_conf, bin_acc):
        if bc:
            ece += (len(bc) / max(1, q_n)) * abs((sum(ba) / len(ba)) - (sum(bc) / len(bc)))

    prior_slice = None
    if prior_rules:
        prior_slice = {
            "rule_matched": {
                "n": len(rm_ces),
                "mean_ce": round(sum(rm_ces) / len(rm_ces), 4) if rm_ces else None,
                "acc": round(sum(rm_accs) / len(rm_accs), 4) if rm_accs else None,
            },
            "rule_unmatched": {
                "n": len(ru_ces),
                "mean_ce": round(sum(ru_ces) / len(ru_ces), 4) if ru_ces else None,
                "acc": round(sum(ru_accs) / len(ru_accs), 4) if ru_accs else None,
            },
        }

    seq_slice = None
    if max_len > 1:
        seq_slice = {
            "short": {
                "n": len(sh_ces),
                "mean_ce": round(sum(sh_ces) / len(sh_ces), 4) if sh_ces else None,
                "acc": round(sum(sh_accs) / len(sh_accs), 4) if sh_accs else None,
            },
            "long": {
                "n": len(lg_ces),
                "mean_ce": round(sum(lg_ces) / len(lg_ces), 4) if lg_ces else None,
                "acc": round(sum(lg_accs) / len(lg_accs), 4) if lg_accs else None,
            },
        }

    return {
        "valid": True,
        "calibration": {
            "ece": round(ece, 4),
            "brier": round(sum(briers) / max(1, len(briers)), 4),
            "mean_conf_right": round(sum(conf_right) / len(conf_right), 4) if conf_right else 0.0,
            "mean_conf_wrong": round(sum(conf_wrong) / len(conf_wrong), 4) if conf_wrong else 0.0,
        },
        "by_class_ce": {str(c): round(sum(v) / len(v), 4) for c, v in cls_ces.items() if v},
        "by_class_acc": {str(c): round(sum(v) / len(v), 4) for c, v in cls_accs.items() if v},
        "prior_match_slice": prior_slice,
        "seq_len_slice": seq_slice,
        "trajectory": traj_stats,
        "agent_diag": agent_diag,
    }


def evaluate_sym_agent_world_with_trace(
    agent_code: str,
    full_world: dict[str, Any],
    *,
    seed: int = 0,
    time_budget_sec: float = TIME_BUDGET_SEC,
    max_lines: int = MAX_AGENT_LINES_I1,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    """Strict 2-stage Win32 Job Object + JSON-Lines IPC isolation with generic execution-trace collection."""
    if not skip_ast_check:
        ok_ast, errs = audit_agent_ast_sym(agent_code, max_lines=max_lines)
        if not ok_ast:
            return {
                "ok": False,
                "error_type": "ASTAuditError",
                "error_detail": "; ".join(errs),
                "judge": score_predictions_sym(full_world, None),
                "trace": _compute_generic_trace(full_world, None, [], None),
                "budget_used": 0,
                "wall_ms": 0.0,
            }

    spec = full_world["spec"]
    n_ch = int(full_world["n_channels"])
    in_alpha = int(full_world["input_alphabet"])
    max_len = int(full_world["max_seq_len"])
    budget_total = int(full_world["budget"])
    shift_step = spec.get("regime_shift_step")
    # Bit-identical RNG seed formula to r3i_sandbox.py
    ep_rng = random.Random(int(seed) * 10007 + sum(ord(c) for c in full_world["world_id"]) * 37)

    with tempfile.TemporaryDirectory(prefix="r3i1_ipc_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        (tdir / "agent_mod.py").write_text(agent_code, encoding="utf-8")
        runner_p = tdir / "_ipc_runner_trace.py"
        runner_p.write_text(_CHILD_IPC_RUNNER_TRACE_SRC, encoding="utf-8")

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise FailCloseSandboxError(f"CreateJobObjectW failed: err={ctypes.get_last_error()}")

        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        ext.BasicLimitInformation.ActiveProcessLimit = 1
        ext.JobMemoryLimit = int(JOB_MEMORY_MB_DEFAULT) * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(ext), ctypes.sizeof(ext)
        ):
            kernel32.CloseHandle(h_job)
            raise FailCloseSandboxError("SetInformationJobObject failed")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        in_r, in_w = wintypes.HANDLE(), wintypes.HANDLE()
        out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
        err_r, err_w = wintypes.HANDLE(), wintypes.HANDLE()
        for pr, pw in ((in_r, in_w), (out_r, out_w), (err_r, err_w)):
            if not kernel32.CreatePipe(ctypes.byref(pr), ctypes.byref(pw), ctypes.byref(sa), 0):
                kernel32.CloseHandle(h_job)
                raise FailCloseSandboxError("CreatePipe failed")

        kernel32.SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = err_w
        pi = PROCESS_INFORMATION()

        cmd = f'"{sys.executable}" -B -X utf8 -I "{runner_p}"'
        cmd_buf = ctypes.create_unicode_buffer(cmd)

        t0 = time.perf_counter()
        ok_proc = kernel32.CreateProcessW(
            None, cmd_buf, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(tdir), ctypes.byref(si), ctypes.byref(pi)
        )
        for h in (in_r, out_w, err_w):
            kernel32.CloseHandle(h)

        if not ok_proc:
            for h in (in_w, out_r, err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError(f"CreateProcessW failed: err={ctypes.get_last_error()}")

        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            for h in (pi.hThread, pi.hProcess, in_w, out_r, err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError("AssignProcessToJobObject failed")

        f_in = os.fdopen(msvcrt.open_osfhandle(int(in_w.value), os.O_WRONLY), "w", encoding="utf-8", buffering=1)
        f_out = os.fdopen(msvcrt.open_osfhandle(int(out_r.value), os.O_RDONLY), "r", encoding="utf-8", buffering=1)
        f_err = os.fdopen(msvcrt.open_osfhandle(int(err_r.value), os.O_RDONLY), "r", encoding="utf-8")

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            try:
                stderr_chunks.append(f_err.read(16384))
            except Exception:
                pass

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        timed_out_flag = [False]

        def _watchdog() -> None:
            timed_out_flag[0] = True
            kernel32.TerminateJobObject(h_job, 1)

        hard_deadline = float(time_budget_sec) + 0.8
        timer = threading.Timer(hard_deadline, _watchdog)
        timer.start()

        kernel32.ResumeThread(pi.hThread)
        kernel32.CloseHandle(pi.hThread)

        budget_rem = budget_total
        step_idx = 0
        experiment_closed = False
        submitted_preds = None
        agent_diag = None
        exp_log: list[tuple[list[list[int]], list[int]]] = []
        err_type = None
        err_detail = ""

        try:
            init_payload = strip_sym_world_phase1(full_world, time_budget_sec=time_budget_sec, seed=seed)
            assert "eval_queries" not in init_payload
            f_in.write(json.dumps(init_payload, separators=(",", ":")) + "\n")
            f_in.flush()

            while True:
                line = f_out.readline()
                if not line:
                    break
                if len(line) > 262144:
                    err_type, err_detail = "ProtocolError", "ipc_line_too_large"
                    kernel32.TerminateJobObject(h_job, 1)
                    break
                msg = json.loads(line)
                cmd_m = msg.get("cmd")

                if cmd_m == "experiment":
                    if experiment_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "experiment_after_explore_closed"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    if budget_rem <= 0:
                        f_in.write(json.dumps({"ok": False, "error": "budget_exhausted"}) + "\n")
                        f_in.flush()
                        continue
                    raw_seq = msg.get("seq")
                    if not isinstance(raw_seq, list) or not (1 <= len(raw_seq) <= max_len):
                        f_in.write(json.dumps({"ok": False, "error": f"bad_seq_len(1..{max_len})"}) + "\n")
                        f_in.flush()
                        continue
                    clean_seq: list[list[int]] = []
                    bad = False
                    for st in raw_seq:
                        if not isinstance(st, list) or len(st) != n_ch:
                            bad = True
                            break
                        row: list[int] = []
                        for v in st:
                            iv = int(v)
                            if not (0 <= iv < in_alpha):
                                bad = True
                                break
                            row.append(iv)
                        if bad:
                            break
                        clean_seq.append(row)
                    if bad:
                        f_in.write(json.dumps({"ok": False, "error": "bad_seq_values"}) + "\n")
                        f_in.flush()
                        continue

                    use_b = (shift_step is not None) and (step_idx >= int(shift_step))
                    out_seq = simulate_symbolic_seq(spec, clean_seq, ep_rng, use_regime_b=use_b)
                    step_idx += 1
                    budget_rem -= 1
                    exp_log.append((clean_seq, out_seq))
                    f_in.write(
                        json.dumps({"ok": True, "out": out_seq, "budget_remaining": budget_rem}, separators=(",", ":")) + "\n"
                    )
                    f_in.flush()

                elif cmd_m == "done_explore":
                    if experiment_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "duplicate_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    experiment_closed = True
                    if isinstance(msg.get("diag"), str):
                        agent_diag = msg["diag"][:240]
                    f_in.write(
                        json.dumps({"cmd": "eval_queries", "eval_queries": full_world["eval_queries"]}, separators=(",", ":")) + "\n"
                    )
                    f_in.flush()

                elif cmd_m == "submit":
                    if not experiment_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "submit_before_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    submitted_preds = msg.get("predictions")
                    break

                else:
                    err_type, err_detail = "ProtocolViolationError", f"unknown_cmd:{cmd_m}"
                    submitted_preds = None
                    kernel32.TerminateJobObject(h_job, 1)
                    break
        except Exception as exc:
            err_type = type(exc).__name__
            err_detail = str(exc)
            submitted_preds = None
            kernel32.TerminateJobObject(h_job, 1)
        finally:
            timer.cancel()
            try:
                f_in.close()
            except Exception:
                pass
            kernel32.WaitForSingleObject(pi.hProcess, 1500)
            exit_code = wintypes.DWORD(0)
            kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code))
            kernel32.TerminateJobObject(h_job, 0)
            try:
                f_out.close()
            except Exception:
                pass
            t_err.join(timeout=1.0)
            try:
                f_err.close()
            except Exception:
                pass
            kernel32.CloseHandle(pi.hProcess)
            kernel32.CloseHandle(h_job)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stderr_txt = "".join(stderr_chunks).strip()
    if timed_out_flag[0] and err_type is None:
        err_type = "TimeoutError"
        err_detail = f"hard_timeout>{hard_deadline:.1f}s"
        submitted_preds = None
    elif submitted_preds is None and err_type is None:
        err_type = "RuntimeError"
        for line in reversed(stderr_txt.splitlines()):
            if "AttributeError:" in line:
                err_type = "AttributeError"
                break
        err_detail = stderr_txt[-400:] if stderr_txt else f"no_submission(exit={exit_code.value})"

    judge = score_predictions_sym(full_world, submitted_preds)
    trace = _compute_generic_trace(full_world, submitted_preds if err_type is None else None, exp_log, agent_diag)
    ok_all = bool(err_type is None and judge["valid_format"])
    return {
        "ok": ok_all,
        "error_type": err_type,
        "error_detail": err_detail[:300],
        "judge": judge,
        "trace": trace,
        "budget_used": budget_total - budget_rem,
        "wall_ms": wall_ms,
    }


def _aggregate_world_traces(traces: list[dict[str, Any]], k_out: int) -> dict[str, Any]:
    valid = [t for t in traces if t.get("valid")]
    if not valid:
        return {"valid": False}

    def _mean_opt(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    cal = {
        "ece": round(statistics.mean(t["calibration"]["ece"] for t in valid), 4),
        "brier": round(statistics.mean(t["calibration"]["brier"] for t in valid), 4),
        "mean_conf_right": round(statistics.mean(t["calibration"]["mean_conf_right"] for t in valid), 4),
        "mean_conf_wrong": round(statistics.mean(t["calibration"]["mean_conf_wrong"] for t in valid), 4),
    }
    by_class_ce = {
        str(c): _mean_opt([t["by_class_ce"].get(str(c)) for t in valid])
        for c in range(k_out)
    }
    by_class_acc = {
        str(c): _mean_opt([t["by_class_acc"].get(str(c)) for t in valid])
        for c in range(k_out)
    }

    prior_slice = None
    if valid[0].get("prior_match_slice") is not None:
        prior_slice = {}
        for key in ("rule_matched", "rule_unmatched"):
            prior_slice[key] = {
                "n": valid[0]["prior_match_slice"][key]["n"],
                "mean_ce": _mean_opt([t["prior_match_slice"][key]["mean_ce"] for t in valid]),
                "acc": _mean_opt([t["prior_match_slice"][key]["acc"] for t in valid]),
            }

    seq_slice = None
    if valid[0].get("seq_len_slice") is not None:
        seq_slice = {}
        for key in ("short", "long"):
            seq_slice[key] = {
                "n": valid[0]["seq_len_slice"][key]["n"],
                "mean_ce": _mean_opt([t["seq_len_slice"][key]["mean_ce"] for t in valid]),
                "acc": _mean_opt([t["seq_len_slice"][key]["acc"] for t in valid]),
            }

    traj_agg = {
        "n_obs_total": round(statistics.mean(t["trajectory"]["n_obs_total"] for t in valid), 1),
        "label_freq_early": [
            round(statistics.mean(t["trajectory"]["label_freq_early"][c] for t in valid), 4) for c in range(k_out)
        ],
        "label_freq_late": [
            round(statistics.mean(t["trajectory"]["label_freq_late"][c] for t in valid), 4) for c in range(k_out)
        ],
        "traj_consistency": {
            "within_early": _mean_opt([t["trajectory"]["traj_consistency"]["within_early"] for t in valid]),
            "within_late": _mean_opt([t["trajectory"]["traj_consistency"]["within_late"] for t in valid]),
            "early_to_late": _mean_opt([t["trajectory"]["traj_consistency"]["early_to_late"] for t in valid]),
        },
    }
    diag_sample = next((t["agent_diag"] for t in valid if t.get("agent_diag")), None)
    return {
        "valid": True,
        "calibration": cal,
        "by_class_ce": by_class_ce,
        "by_class_acc": by_class_acc,
        "prior_match_slice": prior_slice,
        "seq_len_slice": seq_slice,
        "trajectory": traj_agg,
        "agent_diag": diag_sample,
    }


def evaluate_sym_suite_i1(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_I1,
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
        traces = []
        w_crashes = 0
        w_timeouts = 0
        for s in seeds:
            r = evaluate_sym_agent_world_with_trace(
                agent_code,
                w,
                seed=s,
                time_budget_sec=TIME_BUDGET_SEC,
                max_lines=max_lines,
                skip_ast_check=True,
            )
            j = r["judge"]
            all_wall_ms.append(float(r["wall_ms"]))
            traces.append(r["trace"])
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
                "trace_summary": _aggregate_world_traces(traces, int(w["output_alphabet"])),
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


# ==============================================================================
# Pareto Non-Dominated Archive & Compact Diff Excerpt
# ==============================================================================


def _compact_diff_excerpt(champ_code: str, spec_code: str, max_lines: int = 60) -> str:
    a = champ_code.replace("\r\n", "\n").splitlines()
    b = spec_code.replace("\r\n", "\n").splitlines()
    diff = list(difflib.unified_diff(a, b, fromfile="champion.py", tofile="specialist.py", n=1, lineterm=""))
    if len(diff) <= max_lines:
        return "\n".join(diff)
    return "\n".join(diff[: max_lines - 1] + [f"... ({len(diff) - max_lines + 1} more diff lines truncated)"])


def update_pareto_archive(
    archive: list[dict[str, Any]],
    *,
    cand_name: str,
    cand_path: str,
    cand_code: str,
    cand_eval: dict[str, Any],
    champ_eval: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    """Update Pareto specialist archive (max 2 specialists alongside champion).
    Specialist qualification: crash==0, timeout==0, mean >= champ - 8.0, and >= +3.0 on >=1 environment E_k.
    """
    champ_scores = {p["anon_id"]: float(p["mean_score"]) for p in champ_eval["per_world"]}
    champ_mean = float(champ_eval["mean_score"])

    if not cand_eval["ok"]:
        return archive, False, {"added": False, "reason": "crash_or_timeout"}

    cand_mean = float(cand_eval["mean_score"])
    if cand_mean < champ_mean - PARETO_MAX_MEAN_DROP - 1e-9:
        return archive, False, {"added": False, "reason": f"mean_below_floor({cand_mean:.2f}<{champ_mean - PARETO_MAX_MEAN_DROP:.2f})"}

    gains = {
        p["anon_id"]: round(float(p["mean_score"]) - champ_scores[p["anon_id"]], 4)
        for p in cand_eval["per_world"]
    }
    best_env = max(gains, key=lambda k: gains[k])
    best_gain = gains[best_env]
    if best_gain < PARETO_MIN_ENV_GAIN - 1e-9:
        return archive, False, {"added": False, "reason": f"max_env_gain_below_3({best_env}:{best_gain:+.2f})"}

    entry = {
        "name": cand_name,
        "path": cand_path,
        "sha12": cand_eval["code_lf_sha12"],
        "mean_score": cand_mean,
        "lines": cand_eval["line_count"],
        "ast_stmts": cand_eval["ast_stmt_count"],
        "anon_scores": {p["anon_id"]: p["mean_score"] for p in cand_eval["per_world"]},
        "gains_vs_champ": gains,
        "best_env": best_env,
        "best_env_gain": best_gain,
    }
    # Re-filter existing archive against current champion and merge
    updated = [e for e in archive if e["sha12"] != entry["sha12"]]
    updated.append(entry)
    updated.sort(key=lambda e: (e["best_env_gain"], e["mean_score"]), reverse=True)
    updated = updated[:PARETO_MAX_SPECIALISTS]
    return updated, True, {"added": True, "best_env": best_env, "best_env_gain": best_gain, "archive_size": len(updated)}


def prune_archive_after_promotion(
    archive: list[dict[str, Any]],
    new_champ_eval: dict[str, Any],
) -> list[dict[str, Any]]:
    champ_scores = {p["anon_id"]: float(p["mean_score"]) for p in new_champ_eval["per_world"]}
    champ_mean = float(new_champ_eval["mean_score"])
    kept: list[dict[str, Any]] = []
    for e in archive:
        if e["sha12"] == new_champ_eval["code_lf_sha12"]:
            continue
        if float(e["mean_score"]) < champ_mean - PARETO_MAX_MEAN_DROP - 1e-9:
            continue
        gains = {k: round(float(v) - champ_scores[k], 4) for k, v in e["anon_scores"].items()}
        best_env = max(gains, key=lambda k: gains[k])
        if gains[best_env] >= PARETO_MIN_ENV_GAIN - 1e-9:
            ne = dict(e)
            ne["gains_vs_champ"] = gains
            ne["best_env"] = best_env
            ne["best_env_gain"] = gains[best_env]
            kept.append(ne)
    kept.sort(key=lambda e: (e["best_env_gain"], e["mean_score"]), reverse=True)
    return kept[:PARETO_MAX_SPECIALISTS]


# ==============================================================================
# Strictly Zero-Hint Trace-Guided + Pareto Archive Prompt Builder
# ==============================================================================


def _env_contract_block_i1(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES_I1 - parent_lines)
    return (
        "STRICT TWO-STAGE BLIND DISCRETE AGENT INTERFACE:\n"
        "- Required entrypoints (BOTH mandatory):\n"
        "  1. `explore(env, seed: int) -> Any` (Phase 1: BLIND active experimentation & model learning)\n"
        "     * `env` exposes ONLY: `env.n_channels`, `env.input_alphabet`, `env.output_alphabet`, `env.max_seq_len`, "
        "`env.obs_init`, `env.prior_claim`, `env.budget_remaining`, `env.time_budget_sec` (5.0s), and `env.experiment(seq) -> list[int]`.\n"
        "     * CRITICAL: During Phase 1 `explore()`, `eval_queries` does NOT exist in process memory (accessing `env.eval_queries` raises AttributeError).\n"
        "     * Optional: if `model_state` is a dict containing key `\"diag\"`, a <=240-char JSON summary is surfaced in telemetry.\n"
        "  2. `predict(model_state: Any, eval_queries: list[list[list[int]]]) -> list[list[float]]` (Phase 2: OFFLINE zero-shot prediction)\n"
        "     * `eval_queries` is transmitted ONLY AFTER `explore()` returns and `env.experiment` is physically closed by the host OS.\n"
        "     * Output: probability distribution `list[float]` of length `output_alphabet` predicting final output `y_L` for each query.\n"
        "- Scoring: normalized proper multi-class log-loss skill score in [-100, +100] (100 = optimal noisy distribution, 0 = passive marginal, negative = miscalibrated/inaccurate).\n"
        "- Runtime constraints: TOTAL wall time across Phase 1 + Phase 2 MUST stay strictly <= 5.0s per episode (keep fitting <= 3.5s).\n"
        "- Pure Python stdlib ONLY (math, random, time, heapq, bisect, collections, itertools, functools, statistics, copy, operator, typing, __future__). NO os/sys/subprocess/open/eval/exec/getattr/inspect/__dict__/__closure__.\n"
        f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_I1} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES_I1} lines), current AST statements={parent_stmts}.\n"
        "- AST-statement MDL gate: delta_stmts > 0 requires aggregate mean gain >= +1.00 + 0.05*(delta_stmts/10); delta_stmts <= 0 requires >= +0.50.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _trace_telemetry_block_i1(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, mean_top1_acc={ev['mean_top1_acc']}, "
        f"mean_overconf_rate={ev['mean_overconf_rate']}, crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"max_wall_ms={ev['max_wall_ms']}, lines={ev['line_count']}/{MAX_AGENT_LINES_I1}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for pw in ev["per_world"]:
        tr = pw.get("trace_summary") or {}
        cal = tr.get("calibration") or {}
        tj = tr.get("trajectory") or {}
        tc = tj.get("traj_consistency") or {}
        rows.append(
            f"  - {pw['anon_id']}: n_channels={pw['n_channels']}, in_alpha={pw['input_alphabet']}, "
            f"out_alpha={pw['output_alphabet']}, max_seq_len={pw['max_seq_len']}, budget={pw['budget']}, "
            f"prior_claim_rules={pw['prior_claim_rules_count']} | "
            f"score={pw['mean_score']}, mean_ce={pw['mean_ce']}, top1_acc={pw['top1_acc']}, "
            f"overconf_rate={pw['overconf_rate']}, budget_used={pw['mean_budget_used']}, "
            f"max_wall_ms={pw['max_wall_ms']}, crashes={pw['crashes']}, timeouts={pw['timeouts']}"
        )
        rows.append(
            f"      calibration: ece={cal.get('ece')}, brier={cal.get('brier')}, "
            f"conf_right={cal.get('mean_conf_right')}, conf_wrong={cal.get('mean_conf_wrong')} | "
            f"by_class_ce={tr.get('by_class_ce')}, by_class_acc={tr.get('by_class_acc')}"
        )
        rows.append(
            f"      trajectory: n_obs={tj.get('n_obs_total')}, label_freq_early={tj.get('label_freq_early')}, "
            f"label_freq_late={tj.get('label_freq_late')}, traj_consistency={tc}"
        )
        if tr.get("prior_match_slice") is not None:
            rows.append(f"      prior_match_slice: {tr['prior_match_slice']}")
        if tr.get("seq_len_slice") is not None:
            rows.append(f"      seq_len_slice: {tr['seq_len_slice']}")
        if tr.get("agent_diag"):
            rows.append(f"      agent_diag: {tr['agent_diag']}")
    return "\n".join(rows)


def _pareto_archive_block_i1(archive: list[dict[str, Any]], champ_code: str) -> str:
    if not archive:
        return "  (no non-dominated specialists archived yet)"
    parts: list[str] = []
    for idx, e in enumerate(archive, 1):
        parts.append(
            f"  Specialist #{idx} ({e['name']}): mean={e['mean_score']}, lines={e['lines']}, ast_stmts={e['ast_stmts']}, "
            f"scores={e['anon_scores']}, gains_vs_champion={e['gains_vs_champ']}"
        )
        sp_path = REPO_ROOT / e["path"]
        if sp_path.exists():
            excerpt = _compact_diff_excerpt(champ_code, sp_path.read_text(encoding="utf-8"), max_lines=60)
            parts.append("```diff\n" + excerpt + "\n```")
    return "\n".join(parts)


def build_rsi_prompt_i1(
    champ_code: str,
    champ_eval: dict[str, Any],
    archive: list[dict[str, Any]],
    step_t: int,
    history: list[str],
) -> str:
    lf = champ_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(champ_eval["ast_stmt_count"])
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing recursive self-improvement on a two-stage blind discrete active experimentation agent (step {step_t} of {MAX_TOTAL_CALLS}).\n"
        "Inspect the symmetric generic execution-trace statistics across E1..E4, the Pareto non-dominated specialist archive, and prior step outcomes below.\n"
        "Diagnose the root bottlenecks in active experimentation, temporal/sequential/high-order modeling, hypothesis verification, or probability calibration, "
        "and emit strict SEARCH/REPLACE block(s) against the current champion file that improve aggregate score without regressing strong environments and pass the AST-statement MDL gate.\n\n"
        + _env_contract_block_i1(p_lines, p_stmts)
        + "\nCURRENT CHAMPION EXECUTION-TRACE TELEMETRY (E1..E4):\n"
        + _trace_telemetry_block_i1(champ_eval)
        + "\n\nPARETO NON-DOMINATED SPECIALIST ARCHIVE (for crossover / preserving stepping stones):\n"
        + _pareto_archive_block_i1(archive, champ_code)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT CHAMPION FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_I1}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


# ==============================================================================
# Step 0 Fail-Fast Verification (0 API Calls, 6 Mandatory Checks)
# ==============================================================================


def run_step0_verification_i1(
    worlds: list[dict[str, Any]],
    cl_code: str,
    v_rsi_r1_code: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Step 0 R3-I1-Mini] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: 2-Stage Blind IPC Loophole Blocks A & B via trace runner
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
    ra = evaluate_sym_agent_world_with_trace(cheat_a, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I1)
    rb = evaluate_sym_agent_world_with_trace(cheat_b, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I1)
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

    # Test 2: AST 2000-line cap + explore/predict required
    bad_2001 = "\n".join(f"# c{i}" for i in range(1997)) + "\ndef explore(env, seed):\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    bad_nopred = "def explore(env, seed):\n    return {}\n"
    ok_1700 = "\n".join(f"# c{i}" for i in range(1695)) + "\ndef explore(env, seed):\n    env.experiment([[0] * env.n_channels])\n    return {'diag': {'ok': 1}}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    r_2001 = evaluate_sym_agent_world_with_trace(bad_2001, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I1)
    r_np = evaluate_sym_agent_world_with_trace(bad_nopred, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I1)
    r_1700 = evaluate_sym_agent_world_with_trace(ok_1700, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I1)
    tests["test2_ast2000_and_entrypoint_guards"] = {
        "passed": (
            r_2001["error_type"] == "ASTAuditError"
            and r_np["error_type"] == "ASTAuditError"
            and r_1700["ok"]
            and r_1700["trace"]["agent_diag"] == '{"ok":1}'
        ),
        "dummy_1700_ok": r_1700["ok"],
        "dummy_1700_diag": r_1700["trace"]["agent_diag"],
    }

    # Test 3: Exact 4-decimal score parity for v_rsi_r1.py vs r3i_sandbox (39.7956) + complete generic traces
    ev_rsi_r1 = evaluate_sym_suite_i1(v_rsi_r1_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_I1)
    pw_map = {p["world_id"]: p["mean_score"] for p in ev_rsi_r1["per_world"]}
    exp_pw = {"S1": 27.7188, "S2": 30.9957, "S3": 26.0313, "S4": 74.4367}
    parity_ok = abs(ev_rsi_r1["mean_score"] - 39.7956) < 1e-4 and all(
        abs(pw_map[w] - exp_pw[w]) < 1e-4 for w in exp_pw
    )
    traces_complete = all(
        p["trace_summary"].get("valid")
        and p["trace_summary"]["calibration"].get("ece") is not None
        and p["trace_summary"]["trajectory"]["traj_consistency"].get("early_to_late") is not None
        for p in ev_rsi_r1["per_world"]
    )
    tests["test3_exact_score_parity_and_traces"] = {
        "passed": ev_rsi_r1["ok"] and parity_ok and traces_complete,
        "mean_score": ev_rsi_r1["mean_score"],
        "per_world": pw_map,
        "expected": exp_pw,
        "traces_complete": traces_complete,
    }

    # Test 4: Reference baseline reproduction + SHA-12 locks
    ev_cl = evaluate_sym_suite_i1(cl_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_I1)
    tests["test4_reference_baselines_and_sha12"] = {
        "passed": (
            ev_cl["ok"]
            and abs(ev_cl["mean_score"] - 0.6195) < 1e-4
            and sha12_file(PROTO_I0_DIR / "v_classical_sym.py") == "890a166ed560"
            and sha12_file(PROTO_R1_DIR / "v_rsi_r1.py") == "7ee9fc81fb7b"
        ),
        "v_classical_sym_mean": ev_cl["mean_score"],
        "v_rsi_r1_mean": ev_rsi_r1["mean_score"],
    }

    # Test 5: Model guard + 429 CB
    neon_high_rej = False
    try:
        validate_model_i1("gemini-4-neon-high")
    except ValueError:
        neon_high_rej = True
    neon_med_ok = validate_model_i1("gemini-4-neon-medium") == "gemini-4-neon-medium"
    cb_429_hit = is_quota_429_response(
        {"failed": True, "rc": 3, "json_error": "Quota exhausted", "stderr_tail": "RESOURCE_EXHAUSTED 429", "response_chars": 0}
    )
    tests["test5_model_guard_and_429_cb"] = {
        "passed": neon_high_rej and neon_med_ok and cb_429_hit,
        "neon_high_rejected": neon_high_rej,
        "neon_medium_ok": neon_med_ok,
        "cb_429_hit": cb_429_hit,
    }

    # Test 6: Real trace-enriched prompt audit (zero leak + zero hint) + dirty probe
    dirty_audit = audit_prompts_clean_i1(
        [{"tag": "dirty_probe", "prompt_text": "Handle xor parity mealy regime drift changepoint shift sycophancy trap."}]
    )
    real_prompt = build_rsi_prompt_i1(v_rsi_r1_code, ev_rsi_r1, [], 1, [])
    real_audit = audit_prompts_clean_i1([{"tag": "real_i1_step1_probe", "prompt_text": real_prompt}])
    tests["test6_trace_prompt_zero_hint_audit"] = {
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
    for pw in ev_rsi_r1["per_world"]:
        tr = pw["trace_summary"]
        print(
            f"    {pw['world_id']} ({pw['anon_id']}): score={pw['mean_score']:6.2f} "
            f"ece={tr['calibration']['ece']:.3f} traj={tr['trajectory']['traj_consistency']}",
            flush=True,
        )
    print(f"[Step 0 R3-I1-Mini] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {
        "all_passed": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "baselines": {"v_classical_sym": ev_cl, "v_rsi_r1_parent": ev_rsi_r1},
    }


def _fmt_status_i1(ev: dict[str, Any]) -> str:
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
    ap.add_argument("--model", default=REQUIRED_MODEL_I1)
    ap.add_argument("--print-timeout", type=int, default=900)
    args = ap.parse_args()

    model = validate_model_i1(args.model)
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

    cl_code = (PROTO_I0_DIR / "v_classical_sym.py").read_text(encoding="utf-8")
    v_rsi_r1_code = (PROTO_R1_DIR / "v_rsi_r1.py").read_text(encoding="utf-8")

    PROTO_I1_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_I1_DIR / "v_rsi_r1_parent.py").write_text(v_rsi_r1_code, encoding="utf-8")

    step0 = run_step0_verification_i1(worlds, cl_code, v_rsi_r1_code)
    if not step0["all_passed"]:
        raise SystemExit("ABORT: Step 0 R3-I1-Mini failed.")
    if args.step0_only:
        print(f"[Step 0 Only] 6/6 PASS | model={model} | parent_v_rsi_r1=39.7956", flush=True)
        return

    ev_cl = step0["baselines"]["v_classical_sym"]
    ev_parent = step0["baselines"]["v_rsi_r1_parent"]

    if args.resume and CKPT_JSON_PATH.exists():
        state = json.loads(CKPT_JSON_PATH.read_text(encoding="utf-8"))
        all_prompts: list[dict[str, Any]] = list(state.get("all_emitted_prompts", []))
        rsi_steps: list[dict[str, Any]] = list((state.get("neuro_rsi_i1_mini") or {}).get("steps", []))
        rsi_hist: list[str] = list(state.get("rsi_history", []))
        archive: list[dict[str, Any]] = list(state.get("pareto_archive", []))
        rsi_prom = int((state.get("neuro_rsi_i1_mini") or {}).get("promoted_count", 0))
        champ_code = v_rsi_r1_code
        champ_eval = ev_parent
        for sr in rsi_steps:
            if sr.get("promoted") and sr.get("saved_candidate_file"):
                champ_code = (REPO_ROOT / sr["saved_candidate_file"]).read_text(encoding="utf-8")
                champ_eval = sr["eval"]
        aborted_quota_429 = False
        aborted_consecutive_errors = False
        abort_detail: str | None = None
        consecutive_non429_errors = 0
        print(f"[RESUME] Loaded ckpt: steps={len(rsi_steps)}, prompts={len(all_prompts)}, champ={champ_eval['mean_score']:.2f}, archive={len(archive)}", flush=True)
    else:
        if LEDGER_PATH.exists():
            LEDGER_PATH.unlink()
        all_prompts = []
        rsi_steps = []
        rsi_hist = []
        archive = []
        rsi_prom = 0
        champ_code = v_rsi_r1_code
        champ_eval = ev_parent
        aborted_quota_429 = False
        aborted_consecutive_errors = False
        abort_detail = None
        consecutive_non429_errors = 0
        state = {
            "schema_version": "r3i1_mini_sym_proto_v1",
            "phase": "R3-I1-Mini (Generic Execution Trace x Pareto Archive, 3 calls)",
            "model_requested": model,
            "allowed_models": [REQUIRED_MODEL_I1],
            "two_stage_ipc_enforced": True,
            "starting_champion": "sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py",
            "starting_champion_sha12": "7ee9fc81fb7b",
            "max_agent_lines": MAX_AGENT_LINES_I1,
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
            "pareto_archive": archive,
            "rsi_history": rsi_hist,
            "neuro_rsi_i1_mini": {"elapsed_sec": 0.0, "promoted_count": 0, "final_eval": champ_eval, "steps": rsi_steps},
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
        pre_audit = audit_prompts_clean_i1([{"tag": tag, "prompt_text": prompt}])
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
        raw_path = PROTO_I1_DIR / f"raw_call{resp['call_idx']}_{tag}.txt"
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

    print(f"\n[R3-I1-Mini: Trace-Guided Pareto RSI] Starting 3 steps from v_rsi_r1 (mean={champ_eval['mean_score']:.2f}, model={model})...", flush=True)
    start_step = len(rsi_steps) + 1
    for st in range(start_step, MAX_TOTAL_CALLS + 1):
        p_lines = int(champ_eval["line_count"])
        p_stmts = int(champ_eval["ast_stmt_count"])
        p_score = float(champ_eval["mean_score"])
        allowed = max(0, MAX_AGENT_LINES_I1 - p_lines)

        prompt = build_rsi_prompt_i1(champ_code, champ_eval, archive, st, rsi_hist)
        resp, should_stop = _call_and_persist(prompt, f"r3i1_mini_s{st}")
        ok_p, cand_code, pinfo = (
            apply_search_replace_i1(champ_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_I1)
            if not resp.get("failed")
            else (False, champ_code, {"reason": "agy_call_failed", "error": resp.get("json_error") or resp.get("stderr_tail")})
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
            "pareto_update": None,
            "reject_reason": None,
        }
        if ok_p:
            cand_p = PROTO_I1_DIR / f"rsi_cand_step{st}.py"
            cand_p.write_text(cand_code, encoding="utf-8")
            cand_rel = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
            srec["saved_candidate_file"] = cand_rel
            ev = evaluate_sym_suite_i1(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_I1)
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
                    f"  step {st}: REJECTED (runtime/timeout={errs}; mean={ev['mean_score']:.2f} [{pw_str}], lines={ev['line_count']})"
                )
            elif pass_mdl:
                srec["promoted"] = True
                champ_code = cand_code
                champ_eval = ev
                rsi_prom += 1
                archive = prune_archive_after_promotion(archive, champ_eval)
                srec["pareto_update"] = {"promoted_new_champion": True, "archive_size_after_prune": len(archive)}
                rsi_hist.append(
                    f"  step {st}: PROMOTED (mean={p_score:.2f}->{ev['mean_score']:.2f} [{pw_str}], "
                    f"delta={delta:+.2f} >= req=+{mdl_req:.2f}, d_stmts={d_stmts:+d}, lines={ev['line_count']})"
                )
            else:
                srec["reject_reason"] = f"mdl_failed(delta={delta:+.4f}<+{mdl_req:.4f})"
                archive, added_p, p_info = update_pareto_archive(
                    archive,
                    cand_name=f"step{st}_specialist",
                    cand_path=cand_rel,
                    cand_code=cand_code,
                    cand_eval=ev,
                    champ_eval=champ_eval,
                )
                srec["pareto_update"] = p_info
                arch_tag = f"ARCHIVED_SPECIALIST({p_info['best_env']}:{p_info['best_env_gain']:+.2f})" if added_p else "NOT_ARCHIVED"
                rsi_hist.append(
                    f"  step {st}: REJECTED_CHAMPION ({arch_tag}; mean={ev['mean_score']:.2f} [{pw_str}], "
                    f"delta={delta:+.2f} < req=+{mdl_req:.2f}, d_stmts={d_stmts:+d}, lines={ev['line_count']})"
                )
        else:
            srec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
            rsi_hist.append(f"  step {st}: REJECTED (patch_failed: {pinfo.get('reason')}, allowed_net_add={allowed})")

        (PROTO_I1_DIR / f"rsi_step{st}.py").write_text(champ_code, encoding="utf-8")
        rsi_steps.append(srec)

        el = time.perf_counter() - t_run
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        sc_s = _fmt_status_i1(srec["eval"]) if (srec["eval"] and srec["eval"]["per_world"]) else f"REJECT({srec['reject_reason']})"
        tag_s = "PROMOTED" if srec["promoted"] else f"REJECTED({srec['reject_reason']})"
        print(
            f"  [Step {st}/{MAX_TOTAL_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {tag_s} | {sc_s} | "
            f"champ={champ_eval['mean_score']:.2f} archive={len(archive)} | el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["neuro_rsi_i1_mini"] = {
            "elapsed_sec": round(time.perf_counter() - t_run, 2),
            "promoted_count": rsi_prom,
            "final_eval": champ_eval,
            "steps": rsi_steps,
        }
        state["pareto_archive"] = archive
        state["rsi_history"] = rsi_hist
        save_atomic(CKPT_JSON_PATH, state)
        if should_stop:
            break

    final_champ_path = PROTO_I1_DIR / "v_rsi_i1_mini.py"
    final_champ_path.write_text(champ_code, encoding="utf-8")

    led = client._load_ledger()
    calls_list = led.get("calls", [])
    assert len(all_prompts) == len(calls_list), (
        f"Prompt persistence mismatch: len(all_emitted_prompts)={len(all_prompts)} != cumulative_calls={len(calls_list)}"
    )
    prompt_audit = audit_prompts_clean_i1(all_prompts)
    assert prompt_audit["eval_leak_zero"] and prompt_audit["scaffold_zero_hint_pass"], f"Prompt audit failed: {prompt_audit}"
    hygiene_end = check_hygiene()

    tok_totals = {
        k: sum(int((c.get("tokens") or {}).get(k, 0)) for c in calls_list)
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")
    }

    # Load reference v_flat_r1 summary from locked R3-I0 Retry 1 JSON for comparison table
    r1_rep = json.loads((OUT_DIR / "stage_r3i0_r1_sym_proto_seed0.json").read_text(encoding="utf-8"))
    ref_v_flat_r1 = r1_rep["summary_5arm_comparison"]["v_flat_r1"]

    def _compact_arm(path_str: str, sha12: str, ev: dict[str, Any]) -> dict[str, Any]:
        return {
            "path": path_str,
            "sha12": sha12,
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

    state["comparison_summary"] = {
        "v_classical_sym": _compact_arm("sandbox_outputs/r3i_symbolic/proto_i0/v_classical_sym.py", "890a166ed560", ev_cl),
        "v_flat_r1": ref_v_flat_r1,
        "v_rsi_r1_parent": _compact_arm("sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py", "7ee9fc81fb7b", ev_parent),
        "v_rsi_i1_mini": _compact_arm(
            str(final_champ_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            sha12_file(final_champ_path),
            champ_eval,
        ),
    }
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
        f"\n[COMPLETE R3-I1-Mini] Saved -> {FINAL_JSON_PATH.relative_to(REPO_ROOT)} (SHA12={final_sha12}) | "
        f"calls={len(calls_list)}/{MAX_TOTAL_CALLS} | prompts={len(all_prompts)} | all_holdouts_touched=False | "
        f"v_rsi_r1={ev_parent['mean_score']:.2f} -> v_rsi_i1_mini={champ_eval['mean_score']:.2f} "
        f"(prom={rsi_prom}/3, archive={len(archive)}) | wall={state['total_wall_elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
