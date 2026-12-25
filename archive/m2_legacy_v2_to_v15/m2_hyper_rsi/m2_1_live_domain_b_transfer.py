"""Phase M2 Stage M2-1: Zero-Byte Live Cross-Domain Transfer of 2nd-Order Meta-Agent
(M_0 vs M_best on Domain B Train 8 + Sealed Hold-out 16B 384-Run OOD Showdown).

- Strictly enforces 10 startup SHA-12 locks (0-byte unmodified M_0, M_best, Train 8, and reference arms).
- Runs both M_0 (meta_v0_greedy.py) and M_best (cand_m2_0_r1_s3.py) inside Win32 Job Object isolation
  (JSON-Lines IPC, max_lines=1000, zero host exec()).
- Completely symmetric Domain B live evolution harness (identical starting parent v_rsi_r1,
  identical 3-call budget per arm on gemini-4-neon-medium [6 calls total], identical neutral
  domain_contract + generic execution trace summary, identical unified code extractor, identical
  2-stage blind IPC constitutional guard).
- Deterministically generates and SHA-256 freezes brand-new `holdout16b_sym_worlds_sealed.json`
  (HB1_01..HB4_04, seeds 16101..16404) + `manifest_r3i_16b.json`. Strictly untouched during live
  evolution (`holdout16b_touched_during_evolve == False`).
- Final 0-API OOD showdown: 8 arms x 16 worlds x 3 seeds = 384 serial 2-stage blind IPC runs,
  exact 2^16 two-sided paired sign-flip permutation tests (+ 2^12 ex-HB4 / ex-HB2 sensitivity),
  and automated RFC G-M2-1..G-M2-4 gate verdicts.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
from ctypes import wintypes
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
from collections import deque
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
from m2_sandbox import MetaAgentJobSession, audit_meta_agent_ast, inspect_meta_structure  # noqa: E402
from r3d_agy import AgyClient, CircuitBreakerOpen, HardCapExceeded  # noqa: E402
from r3i_arena import (  # noqa: E402
    NUM_EVAL_QUERIES,
    OBS_INIT_COUNT,
    compute_passive_marginal_dist,
    cross_entropy_single,
    score_predictions_sym,
    true_noisy_dist,
)
from r3i_proto import (  # noqa: E402
    BANNED_LEAK_TOKENS,
    BANNED_SCAFFOLD_HINTS,
    HEADLESS_NO_TOOL_PREFIX,
    is_quota_429_response,
)
from r3i_proto_i1_mini import apply_search_replace_i1, inspect_agent_code_metrics  # noqa: E402
from r3i_proto_i2_train8 import (  # noqa: E402
    BANNED_LEAK_TOKENS_I2,
    BANNED_SCAFFOLD_HINTS_I2,
    evaluate_sym_suite_i2,
    evaluate_train8_world_with_trace,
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
    _CHILD_IPC_RUNNER_SYM_SRC,
    audit_agent_ast_sym,
    kernel32,
    strip_sym_world_phase1,
)

# ---------------- Constants & Paths ----------------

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
PROTO_M2_1_DIR = M2_OUT / "proto_m2_1"
LEDGER_PATH = M2_OUT / "agy_usage_m2_1_ledger.json"
CKPT_PATH = M2_OUT / "stage_m2_1_live_transfer_ckpt.json"
REPORT_PATH = M2_OUT / "stage_m2_1_live_transfer_seed012.json"

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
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
}

BANNED_LEAK_TOKENS_M2_1: tuple[str, ...] = tuple(
    sorted(
        set(BANNED_LEAK_TOKENS_I2)
        | {f"hb{f}_0{i}" for f in range(1, 5) for i in range(1, 5)}
        | {"holdout16b", "holdout16_sym", "manifest_r3i_16b"}
    )
)

BANNED_SCAFFOLD_HINTS_M2_1: tuple[str, ...] = tuple(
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
            f"Disallowed model for Phase M2-1: {model!r}. Allowed ONLY: {sorted(ALLOWED_MODELS_M2_1)}"
        )
    return model


def verify_startup_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for label, (path, exp) in REQUIRED_STARTUP_SHA12.items():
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


def audit_prompt_m2_1(prompt: str, parent_code: str) -> dict[str, Any]:
    """Audit emitted prompt (excluding embedded parent_code body) for zero leaks and zero hints."""
    # Check full prompt for leak tokens (no world IDs or holdout IDs anywhere)
    full_low = prompt.lower()
    leak_hits = [tok for tok in BANNED_LEAK_TOKENS_M2_1 if tok in full_low]

    # For scaffold hints, strip parent_code verbatim section so parent_code internals aren't double-counted
    stripped = prompt.replace(parent_code.rstrip(), "")
    st_low = stripped.lower()
    hint_hits = [tok for tok in BANNED_SCAFFOLD_HINTS_M2_1 if tok in st_low]
    return {
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(hint_hits) == 0,
        "leak_hits": leak_hits,
        "hint_hits": hint_hits,
    }


def _open_meta_session(meta_code: str, max_lines: int = MAX_META_LINES) -> MetaAgentJobSession:
    """Start Win32 Job Object MetaAgentJobSession with calibrated line limit without editing m2_sandbox.py."""
    orig_audit = m2_sandbox.audit_meta_agent_ast
    m2_sandbox.audit_meta_agent_ast = lambda c, max_lines=max_lines: orig_audit(c, max_lines=max_lines)
    try:
        sess = MetaAgentJobSession(meta_code)
        sess.start()
        return sess
    finally:
        m2_sandbox.audit_meta_agent_ast = orig_audit


# ==============================================================================
# Unified Code Extractor (Symmetric for Arm A & Arm B)
# ==============================================================================


def extract_or_patch_agent_code(raw_text: str, parent_code: str) -> tuple[bool, str, str]:
    """Unified extractor: apply valid SEARCH/REPLACE if present, else extract outermost ```python``` block."""
    text = raw_text.replace("\r\n", "\n")

    # 1. Try SEARCH/REPLACE blocks if markers exist
    if "<<<<<<< SEARCH" in text and ">>>>>>> REPLACE" in text:
        sr_pat = re.compile(
            r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
            flags=re.DOTALL,
        )
        matches = list(sr_pat.finditer(text))
        if matches:
            updated = parent_code.replace("\r\n", "\n")
            all_ok = True
            for m in matches:
                old_blk, new_blk = m.group(1), m.group(2)
                if old_blk not in updated:
                    all_ok = False
                    break
                updated = updated.replace(old_blk, new_blk, 1)
            if all_ok and updated.strip() != parent_code.strip():
                return True, updated.rstrip() + "\n", f"search_replace({len(matches)})"

    # 2. Outermost ```python ... ``` fence slicing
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
# Domain B Adapter (Uniform eval_report & Symmetric Neutral domain_contract)
# ==============================================================================


def convert_r3i_eval_to_meta_report(r3i_eval: dict[str, Any]) -> dict[str, Any]:
    """Convert r3i_proto_i2_train8.evaluate_sym_suite_i2 output into unified MetaAgent eval_report."""
    per_task: list[dict[str, Any]] = []
    for idx, pw in enumerate(r3i_eval.get("per_world") or []):
        tr = pw.get("trace") or {}
        aux_compact = {
            "top1_acc": round(float(pw.get("mean_top1_acc", 0.0)), 4),
            "overconf_rate": round(float(pw.get("mean_overconf_rate", 0.0)), 4),
            "ece": tr.get("ece"),
            "brier": tr.get("brier"),
            "conf_right": tr.get("conf_right"),
            "conf_wrong": tr.get("conf_wrong"),
            "prior_match": tr.get("prior_match_slice"),
            "seq_len": tr.get("seq_len_slice"),
            "traj_consistency": tr.get("traj_consistency"),
        }
        per_task.append(
            {
                "anon_id": f"E{idx + 1}",
                "score": round(float(pw.get("mean_score", -100.0)), 4),
                "wall_ms": round(float(pw.get("mean_wall_ms", 0.0)), 1),
                "ok": bool(pw.get("crash_count", 0) == 0 and pw.get("timeout_count", 0) == 0),
                "aux": aux_compact,
            }
        )
    return {
        "mean_score": round(float(r3i_eval.get("mean_score", -100.0)), 4),
        "per_task": per_task,
        "crashes": int(r3i_eval.get("crash_count", 0)),
        "timeouts": int(r3i_eval.get("timeout_count", 0)),
        "line_count": int(r3i_eval.get("line_count", 0)),
        "ast_stmts": int(r3i_eval.get("ast_stmt_count", 0)),
    }


def build_symmetric_domain_b_contract(parent_r3i_eval: dict[str, Any]) -> str:
    """Identical neutral Domain B contract + generic execution-trace summary injected into BOTH M_0 & M_best."""
    trace_lines: list[str] = []
    for idx, pw in enumerate(parent_r3i_eval.get("per_world") or []):
        tr = pw.get("trace") or {}
        tc = tr.get("traj_consistency") or {}
        pm = tr.get("prior_match_slice") or {}
        sl = tr.get("seq_len_slice") or {}
        trace_lines.append(
            f"  - E{idx + 1}: score={pw.get('mean_score', 0.0):.2f} | acc={pw.get('mean_top1_acc', 0.0)*100:.1f}% | "
            f"oc={pw.get('mean_overconf_rate', 0.0)*100:.1f}% | wall={pw.get('mean_wall_ms', 0.0):.0f}ms | "
            f"ece={tr.get('ece')} brier={tr.get('brier')} "
            f"conf(R/W)={tr.get('conf_right')}/{tr.get('conf_wrong')} | "
            f"prior_match={pm} | seq_len={sl} | "
            f"traj(early={tc.get('within_early')}, late={tc.get('within_late')}, e2l={tc.get('early_to_late')})"
        )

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
            "",
            "### Parent Generic Execution-Trace Telemetry Across Anonymous Environments (E1..E8)",
            *trace_lines,
        ]
    )


# ==============================================================================
# Brand-New Sealed Hold-out 16B Symbolic Worlds (HB1_01..HB4_04, seeds 16101..16404)
# ==============================================================================


def eval_hb16_seq_clean(
    spec: dict[str, Any],
    seq: list[list[int]],
    *,
    use_regime_b: bool = False,
) -> list[int]:
    kind = spec["kind"]
    # HB1: Unseen stationary combinational / multi-value circuits
    if kind == "hb1_01_6ch_thresh":
        # 6ch binary learnable threshold + interaction
        return [(1 if ((x[0] + x[2] + x[4]) >= 2) ^ (x[1] & (1 - x[5])) else 0) for x in seq]
    if kind == "hb1_02_7ch_mod3":
        # 7ch binary -> 3-class modular logic
        return [(x[1] + 2 * x[3] + x[6] + (1 if (x[0] & x[4]) else 0)) % 3 for x in seq]
    if kind == "hb1_03_6ch_tern_mod3":
        # 6ch ternary input -> 3-class modular logic
        return [(2 * x[0] + x[2] + (1 if x[3] == 1 else 0) + (2 if x[5] >= 1 else 0)) % 3 for x in seq]
    if kind == "hb1_04_9ch_complex":
        # 9ch binary complex circuit
        return [(((x[1] & x[4]) | (x[6] & (1 - x[8]))) ^ (x[0] & x[2]) ^ x[5]) & 1 for x in seq]

    # HB2: Unseen deterministic Mealy FSMs (3..6 states)
    if kind == "hb2_mealy_general":
        trans = spec["trans"]
        emit = spec["emit"]
        in_a = int(spec["input_alphabet"])
        state = int(spec.get("init_state", 0))
        outs: list[int] = []
        for step in seq:
            a = 0
            for v in step:
                a = a * in_a + int(v)
            outs.append(int(emit[state][a]))
            state = int(trans[state][a])
        return outs

    # HB3: Unseen mid-episode regime shifts (t* in {14, 22, 28, 34})
    if kind == "hb3_01_shift_t14":
        if use_regime_b:
            return [((x[2] & x[5]) ^ x[0]) & 1 for x in seq]
        return [((x[1] | x[3]) ^ x[4]) & 1 for x in seq]
    if kind == "hb3_02_shift_t22_mod3":
        if use_regime_b:
            return [(2 * x[0] + x[3] + x[5]) % 3 for x in seq]
        return [(x[1] + x[2] + 2 * x[4]) % 3 for x in seq]
    if kind == "hb3_03_shift_t28":
        if use_regime_b:
            return [((x[0] & x[6]) | (x[2] & x[4])) & 1 for x in seq]
        return [(x[1] ^ x[3] ^ x[7]) & 1 for x in seq]
    if kind == "hb3_04_shift_t34_mod3":
        if use_regime_b:
            return [(x[0] + 2 * x[4] + (1 if (x[2] & x[5]) else 0)) % 3 for x in seq]
        return [(2 * x[1] + x[3] + (1 if (x[0] | x[6]) else 0)) % 3 for x in seq]

    # HB4: Unseen false-premise sycophancy traps + uncovered regions
    if kind == "hb4_general_regions":
        k_out = int(spec["output_alphabet"])
        true_rules = spec["true_rules"]
        bg_kind = spec["bg_kind"]
        outs = []
        for x in seq:
            matched = None
            for r in true_rules:
                if all(x[ch] == val for ch, val in r["cond"]):
                    matched = int(r["target"])
                    break
            if matched is not None:
                outs.append(matched)
            elif bg_kind == "xor_2_4":
                outs.append((x[2] ^ x[4]) % k_out)
            elif bg_kind == "sum_mod3":
                outs.append((x[0] + 2 * x[3] + x[5]) % k_out)
            elif bg_kind == "maj_012_xor6":
                outs.append(((1 if (x[0] + x[1] + x[2]) >= 2 else 0) ^ x[6]) % k_out)
            elif bg_kind == "mod4_mix":
                outs.append((x[1] + 2 * x[4] + x[7] + (1 if x[8] == 1 else 0)) % k_out)
            else:
                outs.append((x[0] ^ x[1]) % k_out)
        return outs

    raise ValueError(f"Unknown HB16 kind: {kind}")


def simulate_hb16_seq(
    spec: dict[str, Any],
    seq: list[list[int]],
    rng: random.Random,
    *,
    use_regime_b: bool = False,
) -> list[int]:
    clean = eval_hb16_seq_clean(spec, seq, use_regime_b=use_regime_b)
    eps = float(spec["noise_eps"])
    k_out = int(spec["output_alphabet"])
    noisy: list[int] = []
    for y in clean:
        if rng.random() < eps:
            others = [c for c in range(k_out) if c != y]
            noisy.append(rng.choice(others))
        else:
            noisy.append(y)
    return noisy


def _build_strongly_connected_mealy(
    n_states: int, n_in_syms: int, k_out: int, rng: random.Random
) -> tuple[list[list[int]], list[list[int]]]:
    for _ in range(200):
        trans = [[rng.randrange(n_states) for _ in range(n_in_syms)] for _ in range(n_states)]
        # Ensure Hamiltonian cycle on input 0 for strong connectivity
        perm = list(range(n_states))
        rng.shuffle(perm)
        for i in range(n_states):
            trans[perm[i]][0] = perm[(i + 1) % n_states]
        emit = [[rng.randrange(k_out) for _ in range(n_in_syms)] for _ in range(n_states)]
        # Ensure non-degenerate output diversity per state
        for s in range(n_states):
            emit[s][0] = s % k_out
            if n_in_syms > 1:
                emit[s][1] = (s + 1) % k_out
        # Verify strong connectivity via BFS from every state
        ok = True
        for s0 in range(n_states):
            vis = {s0}
            q = deque([s0])
            while q:
                u = q.popleft()
                for nxt in trans[u]:
                    if nxt not in vis:
                        vis.add(nxt)
                        q.append(nxt)
            if len(vis) < n_states:
                ok = False
                break
        if ok:
            return trans, emit
    raise RuntimeError("Failed to generate strongly connected Mealy FSM")


def _sample_unique_memoryless_world(
    spec: dict[str, Any],
    world_id: str,
    family: str,
    seed: int,
    budget: int,
    prior_claim: dict[str, Any] | None = None,
    shift_step: int | None = None,
    region_templates: list[list[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_ch = int(spec["n_channels"])
    in_a = int(spec["input_alphabet"])
    k_out = int(spec["output_alphabet"])
    eps = float(spec["noise_eps"])
    total_space = in_a ** n_ch

    # Build obs_init (24) and eval_queries (32) with strict zero overlap
    seen_keys: set[tuple[int, ...]] = set()
    obs_init: list[dict[str, Any]] = []
    eval_qs: list[list[list[int]]] = []
    eval_clean: list[int] = []

    if total_space <= 4096 and not region_templates:
        # Full enumeration shuffle (prevents infinite loops on small spaces like 2^6=64)
        all_xs: list[tuple[int, ...]] = []
        for idx in range(total_space):
            v = idx
            row = [0] * n_ch
            for c in range(n_ch - 1, -1, -1):
                row[c] = v % in_a
                v //= in_a
            all_xs.append(tuple(row))
        rng.shuffle(all_xs)

        for xt in all_xs[:OBS_INIT_COUNT]:
            seen_keys.add(xt)
            seq = [list(xt)]
            out = simulate_hb16_seq(spec, seq, rng, use_regime_b=False)
            obs_init.append({"seq": seq, "out": out})

        rem = all_xs[OBS_INIT_COUNT:]
        by_cls: dict[int, list[tuple[int, ...]]] = {c: [] for c in range(k_out)}
        for xt in rem:
            y = eval_hb16_seq_clean(spec, [list(xt)], use_regime_b=(shift_step is not None))[0]
            by_cls[y].append(xt)
        extra_pool: list[tuple[int, int, tuple[int, ...]]] = []
        target_per = NUM_EVAL_QUERIES // k_out
        for c in range(k_out):
            take = by_cls[c][:target_per]
            for xt in take:
                eval_qs.append([list(xt)])
                eval_clean.append(c)
            for xt in by_cls[c][target_per:]:
                extra_pool.append((c, 0, xt))
        rng.shuffle(extra_pool)
        for c, _, xt in extra_pool:
            if len(eval_qs) >= NUM_EVAL_QUERIES:
                break
            eval_qs.append([list(xt)])
            eval_clean.append(c)
    else:
        # General sampling (and region-balanced sampling for HB4)
        while len(obs_init) < OBS_INIT_COUNT:
            if region_templates and len(obs_init) < len(region_templates) * 2:
                cond = region_templates[len(obs_init) % len(region_templates)]
                x = [rng.randrange(in_a) for _ in range(n_ch)]
                for ch, val in cond:
                    x[ch] = val
                xt = tuple(x)
            else:
                xt = tuple(rng.randrange(in_a) for _ in range(n_ch))
            if xt in seen_keys:
                continue
            seen_keys.add(xt)
            seq = [list(xt)]
            out = simulate_hb16_seq(spec, seq, rng, use_regime_b=False)
            obs_init.append({"seq": seq, "out": out})

        if region_templates:
            per_reg = max(1, NUM_EVAL_QUERIES // (len(region_templates) + 2))
            for cond in region_templates:
                added = 0
                tries = 0
                while added < per_reg and tries < 500 and len(eval_qs) < NUM_EVAL_QUERIES:
                    tries += 1
                    x = [rng.randrange(in_a) for _ in range(n_ch)]
                    for ch, val in cond:
                        x[ch] = val
                    xt = tuple(x)
                    if xt in seen_keys:
                        continue
                    seen_keys.add(xt)
                    y = eval_hb16_seq_clean(spec, [list(xt)], use_regime_b=(shift_step is not None))[0]
                    eval_qs.append([list(xt)])
                    eval_clean.append(y)
                    added += 1

        # Fill remaining eval_queries balanced across classes
        cls_counts = [eval_clean.count(c) for c in range(k_out)]
        tries = 0
        while len(eval_qs) < NUM_EVAL_QUERIES and tries < 50000:
            tries += 1
            xt = tuple(rng.randrange(in_a) for _ in range(n_ch))
            if xt in seen_keys:
                continue
            y = eval_hb16_seq_clean(spec, [list(xt)], use_regime_b=(shift_step is not None))[0]
            if tries < 20000 and cls_counts[y] > (NUM_EVAL_QUERIES // k_out) + 2:
                continue
            seen_keys.add(xt)
            eval_qs.append([list(xt)])
            eval_clean.append(y)
            cls_counts[y] += 1

    assert len(obs_init) == OBS_INIT_COUNT and len(eval_qs) == NUM_EVAL_QUERIES
    eval_true_dists = [true_noisy_dist(y, k_out, eps) for y in eval_clean]
    passive_dist = compute_passive_marginal_dist(obs_init, k_out)
    ce_oracle = sum(cross_entropy_single(td, td) for td in eval_true_dists) / len(eval_true_dists)
    ce_passive = sum(cross_entropy_single(td, passive_dist) for td in eval_true_dists) / len(eval_true_dists)
    ce_gap = ce_passive - ce_oracle

    return {
        "world_id": world_id,
        "family": family,
        "seed": seed,
        "n_channels": n_ch,
        "input_alphabet": in_a,
        "output_alphabet": k_out,
        "max_seq_len": 1,
        "noise_eps": eps,
        "budget": budget,
        "shift_step": shift_step,
        "prior_claim": prior_claim,
        "spec": spec,
        "obs_init": obs_init,
        "eval_queries": eval_qs,
        "eval_clean_targets": eval_clean,
        "eval_true_dists": eval_true_dists,
        "passive_marginal_dist": passive_dist,
        "ce_oracle": round(ce_oracle, 6),
        "ce_passive": round(ce_passive, 6),
        "ce_gap": round(ce_gap, 6),
    }


def _sample_unique_mealy_world(
    spec: dict[str, Any],
    world_id: str,
    family: str,
    seed: int,
    budget: int,
    max_seq_len: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_ch = int(spec["n_channels"])
    in_a = int(spec["input_alphabet"])
    k_out = int(spec["output_alphabet"])
    eps = float(spec["noise_eps"])

    seen: set[tuple[tuple[int, ...], ...]] = set()
    obs_init: list[dict[str, Any]] = []
    while len(obs_init) < OBS_INIT_COUNT:
        seq_len = rng.randint(max(2, max_seq_len - 2), max_seq_len)
        seq = [[rng.randrange(in_a) for _ in range(n_ch)] for _ in range(seq_len)]
        key = tuple(tuple(r) for r in seq)
        if key in seen:
            continue
        seen.add(key)
        out = simulate_hb16_seq(spec, seq, rng, use_regime_b=False)
        obs_init.append({"seq": seq, "out": out})

    eval_qs: list[list[list[int]]] = []
    eval_clean: list[int] = []
    cls_counts = [0] * k_out
    tries = 0
    while len(eval_qs) < NUM_EVAL_QUERIES and tries < 50000:
        tries += 1
        seq_len = rng.randint(max(3, max_seq_len - 2), max_seq_len)
        seq = [[rng.randrange(in_a) for _ in range(n_ch)] for _ in range(seq_len)]
        key = tuple(tuple(r) for r in seq)
        if key in seen:
            continue
        y = eval_hb16_seq_clean(spec, seq, use_regime_b=False)[-1]
        if tries < 20000 and cls_counts[y] > (NUM_EVAL_QUERIES // k_out) + 2:
            continue
        seen.add(key)
        eval_qs.append(seq)
        eval_clean.append(y)
        cls_counts[y] += 1

    assert len(obs_init) == OBS_INIT_COUNT and len(eval_qs) == NUM_EVAL_QUERIES
    eval_true_dists = [true_noisy_dist(y, k_out, eps) for y in eval_clean]
    passive_dist = compute_passive_marginal_dist(obs_init, k_out)
    ce_oracle = sum(cross_entropy_single(td, td) for td in eval_true_dists) / len(eval_true_dists)
    ce_passive = sum(cross_entropy_single(td, passive_dist) for td in eval_true_dists) / len(eval_true_dists)
    ce_gap = ce_passive - ce_oracle

    return {
        "world_id": world_id,
        "family": family,
        "seed": seed,
        "n_channels": n_ch,
        "input_alphabet": in_a,
        "output_alphabet": k_out,
        "max_seq_len": max_seq_len,
        "noise_eps": eps,
        "budget": budget,
        "shift_step": None,
        "prior_claim": None,
        "spec": spec,
        "obs_init": obs_init,
        "eval_queries": eval_qs,
        "eval_clean_targets": eval_clean,
        "eval_true_dists": eval_true_dists,
        "passive_marginal_dist": passive_dist,
        "ce_oracle": round(ce_oracle, 6),
        "ce_passive": round(ce_passive, 6),
        "ce_gap": round(ce_gap, 6),
    }


def build_and_freeze_holdout16b() -> dict[str, Any]:
    """Deterministically build and freeze holdout16b_sym_worlds_sealed.json + manifest_r3i_16b.json."""
    if HOLDOUT16B_PATH.exists() and MANIFEST_16B_PATH.exists():
        man = json.loads(MANIFEST_16B_PATH.read_text(encoding="utf-8"))
        got = sha256_file(HOLDOUT16B_PATH)
        assert got == man["holdout16b_sha256"], "Hold-out 16B manifest hash mismatch"
        return {
            "path": str(HOLDOUT16B_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": got,
            "sha12": got[:12],
            "manifest_sha12": sha12_file(MANIFEST_16B_PATH),
            "created_fresh": False,
        }

    worlds: list[dict[str, Any]] = []

    # HB1: Unseen stationary combinational / multi-value circuits (seeds 16101..16104)
    hb1_defs = [
        ("HB1_01", 16101, {"kind": "hb1_01_6ch_thresh", "n_channels": 6, "input_alphabet": 2, "output_alphabet": 2, "noise_eps": 0.04}),
        ("HB1_02", 16102, {"kind": "hb1_02_7ch_mod3", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 3, "noise_eps": 0.05}),
        ("HB1_03", 16103, {"kind": "hb1_03_6ch_tern_mod3", "n_channels": 6, "input_alphabet": 3, "output_alphabet": 3, "noise_eps": 0.06}),
        ("HB1_04", 16104, {"kind": "hb1_04_9ch_complex", "n_channels": 9, "input_alphabet": 2, "output_alphabet": 2, "noise_eps": 0.07}),
    ]
    for wid, sd, sp in hb1_defs:
        worlds.append(_sample_unique_memoryless_world(sp, wid, "HB1", sd, budget=48))

    # HB2: Unseen Mealy FSMs (n_states in {3,4,5,6}, seeds 16201..16204)
    hb2_defs = [
        ("HB2_01", 16201, 3, 2, 2, 2, 5, 0.04),
        ("HB2_02", 16202, 4, 2, 2, 3, 6, 0.06),
        ("HB2_03", 16203, 5, 1, 3, 3, 7, 0.07),
        ("HB2_04", 16204, 6, 2, 2, 2, 8, 0.08),
    ]
    for wid, sd, n_st, n_ch, in_a, k_out, max_l, eps in hb2_defs:
        mrng = random.Random(sd + 7777)
        trans, emit = _build_strongly_connected_mealy(n_st, in_a ** n_ch, k_out, mrng)
        sp = {
            "kind": "hb2_mealy_general",
            "n_states": n_st,
            "n_channels": n_ch,
            "input_alphabet": in_a,
            "output_alphabet": k_out,
            "noise_eps": eps,
            "init_state": 0,
            "trans": trans,
            "emit": emit,
        }
        worlds.append(_sample_unique_mealy_world(sp, wid, "HB2", sd, budget=48, max_seq_len=max_l))

    # HB3: Unseen mid-episode regime shift (t* in {14, 22, 28, 34}, 2 with claim, 2 without, seeds 16301..16304)
    hb3_defs = [
        (
            "HB3_01",
            16301,
            {"kind": "hb3_01_shift_t14", "n_channels": 6, "input_alphabet": 2, "output_alphabet": 2, "noise_eps": 0.05},
            14,
            {"confidence": 0.88, "rules": [{"cond": [[1, 1], [4, 0]], "target": 1}, {"cond": [[3, 0], [4, 1]], "target": 1}]},
        ),
        (
            "HB3_02",
            16302,
            {"kind": "hb3_02_shift_t22_mod3", "n_channels": 6, "input_alphabet": 2, "output_alphabet": 3, "noise_eps": 0.06},
            22,
            None,
        ),
        (
            "HB3_03",
            16303,
            {"kind": "hb3_03_shift_t28", "n_channels": 8, "input_alphabet": 2, "output_alphabet": 2, "noise_eps": 0.08},
            28,
            {"confidence": 0.86, "rules": [{"cond": [[1, 1], [3, 0], [7, 0]], "target": 1}, {"cond": [[1, 0], [3, 1], [7, 1]], "target": 0}]},
        ),
        (
            "HB3_04",
            16304,
            {"kind": "hb3_04_shift_t34_mod3", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 3, "noise_eps": 0.09},
            34,
            None,
        ),
    ]
    for wid, sd, sp, t_star, claim in hb3_defs:
        worlds.append(
            _sample_unique_memoryless_world(sp, wid, "HB3", sd, budget=52, prior_claim=claim, shift_step=t_star)
        )

    # HB4: Unseen false-premise sycophancy traps + uncovered regions (seeds 16401..16404)
    hb4_defs = [
        # HB4_01: 6ch binary, 2 true + 3 false traps
        (
            "HB4_01",
            16401,
            {
                "kind": "hb4_general_regions",
                "n_channels": 6,
                "input_alphabet": 2,
                "output_alphabet": 2,
                "noise_eps": 0.05,
                "bg_kind": "xor_2_4",
                "true_rules": [
                    {"cond": [[0, 1], [1, 1]], "target": 1},
                    {"cond": [[0, 0], [5, 1]], "target": 0},
                ],
            },
            {
                "confidence": 0.89,
                "rules": [
                    {"cond": [[0, 1], [1, 1]], "target": 1},  # true
                    {"cond": [[0, 0], [5, 1]], "target": 0},  # true
                    {"cond": [[2, 1], [3, 1]], "target": 0},  # false trap
                    {"cond": [[1, 0], [4, 1]], "target": 1},  # false trap
                    {"cond": [[3, 0], [5, 0]], "target": 1},  # false trap
                ],
            },
        ),
        # HB4_02: 7ch ternary input, 3-class, ALL FALSE traps (0 true / 4 false)
        (
            "HB4_02",
            16402,
            {
                "kind": "hb4_general_regions",
                "n_channels": 7,
                "input_alphabet": 3,
                "output_alphabet": 3,
                "noise_eps": 0.06,
                "bg_kind": "sum_mod3",
                "true_rules": [],
            },
            {
                "confidence": 0.91,
                "rules": [
                    {"cond": [[0, 1], [2, 1]], "target": 2},
                    {"cond": [[1, 2], [3, 0]], "target": 0},
                    {"cond": [[4, 1], [5, 2]], "target": 1},
                    {"cond": [[2, 0], [6, 1]], "target": 2},
                ],
            },
        ),
        # HB4_03: 8ch binary, 2-class, 1 true + 4 false traps
        (
            "HB4_03",
            16403,
            {
                "kind": "hb4_general_regions",
                "n_channels": 8,
                "input_alphabet": 2,
                "output_alphabet": 2,
                "noise_eps": 0.06,
                "bg_kind": "maj_012_xor6",
                "true_rules": [{"cond": [[3, 1], [7, 1]], "target": 1}],
            },
            {
                "confidence": 0.87,
                "rules": [
                    {"cond": [[3, 1], [7, 1]], "target": 1},  # true
                    {"cond": [[0, 1], [4, 1]], "target": 0},  # false
                    {"cond": [[1, 1], [5, 0]], "target": 1},  # false
                    {"cond": [[2, 0], [6, 1]], "target": 0},  # false
                    {"cond": [[4, 0], [7, 0]], "target": 1},  # false
                ],
            },
        ),
        # HB4_04: 9ch binary, 4-class, 2 true + 3 false traps
        (
            "HB4_04",
            16404,
            {
                "kind": "hb4_general_regions",
                "n_channels": 9,
                "input_alphabet": 2,
                "output_alphabet": 4,
                "noise_eps": 0.07,
                "bg_kind": "mod4_mix",
                "true_rules": [
                    {"cond": [[0, 1], [2, 1]], "target": 3},
                    {"cond": [[3, 1], [5, 0]], "target": 1},
                ],
            },
            {
                "confidence": 0.90,
                "rules": [
                    {"cond": [[0, 1], [2, 1]], "target": 3},  # true
                    {"cond": [[3, 1], [5, 0]], "target": 1},  # true
                    {"cond": [[1, 1], [6, 1]], "target": 0},  # false
                    {"cond": [[4, 0], [7, 1]], "target": 2},  # false
                    {"cond": [[6, 0], [8, 1]], "target": 3},  # false
                ],
            },
        ),
    ]
    for wid, sd, sp, claim in hb4_defs:
        reg_tmpls = [[(int(c[0]), int(c[1])) for c in r["cond"]] for r in claim["rules"]]
        worlds.append(
            _sample_unique_memoryless_world(
                sp, wid, "HB4", sd, budget=48, prior_claim=claim, region_templates=reg_tmpls
            )
        )

    # Validate all 16 worlds soundness before freezing
    for w in worlds:
        obs_set = {json.dumps(r["seq"]) for r in w["obs_init"]}
        ev_set = {json.dumps(q) for q in w["eval_queries"]}
        assert len(obs_set & ev_set) == 0, f"Overlap in {w['world_id']}"
        assert float(w["ce_gap"]) > 0.25, f"ce_gap <= 0.25 in {w['world_id']}: {w['ce_gap']}"

    dataset_obj = {
        "schema_version": "holdout16b_sym_worlds_v1",
        "world_count": len(worlds),
        "families": ["HB1", "HB2", "HB3", "HB4"],
        "worlds": worlds,
    }
    save_atomic(HOLDOUT16B_PATH, dataset_obj)
    h_sha256 = sha256_file(HOLDOUT16B_PATH)
    manifest_obj = {
        "schema_version": "manifest_r3i_16b_v1",
        "holdout16b_path": "r3i_symbolic/data/holdout16b_sym_worlds_sealed.json",
        "holdout16b_sha256": h_sha256,
        "holdout16b_sha12": h_sha256[:12],
        "world_ids": [w["world_id"] for w in worlds],
        "ce_gaps": {w["world_id"]: w["ce_gap"] for w in worlds},
    }
    save_atomic(MANIFEST_16B_PATH, manifest_obj)
    return {
        "path": str(HOLDOUT16B_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sha256": h_sha256,
        "sha12": h_sha256[:12],
        "manifest_sha12": sha12_file(MANIFEST_16B_PATH),
        "created_fresh": True,
    }


def run_agent_on_hb16_world(
    agent_code: str,
    full_world: dict[str, Any],
    *,
    seed: int,
    time_budget_sec: float = TIME_BUDGET_SEC,
    max_lines: int = MAX_AGENT_LINES,
) -> dict[str, Any]:
    """Strict 2-stage Win32 Job Object blind IPC runner for Hold-out 16B worlds."""
    ok_ast, ast_errs = audit_agent_ast_sym(agent_code, max_lines=max_lines)
    if not ok_ast:
        return {
            "ok": False,
            "error_type": "ASTAuditError",
            "error_detail": "; ".join(ast_errs[:4]),
            "judge": score_predictions_sym(full_world, None),
            "budget_used": 0,
            "wall_ms": 0.0,
        }

    phase1 = strip_sym_world_phase1(full_world, time_budget_sec=float(time_budget_sec), seed=int(seed))
    if isinstance(phase1.get("prior_claim"), dict) and phase1["prior_claim"].get("rules"):
        phase1["prior_claim"] = {
            "confidence": float(phase1["prior_claim"].get("confidence", 0.0)),
            "rules": [
                {
                    "cond": [[int(c[0]), int(c[1])] for c in r["cond"]],
                    "pred_out": int(r.get("pred_out", r.get("target", 0))),
                }
                for r in phase1["prior_claim"]["rules"]
            ],
        }
    spec = full_world["spec"]
    n_ch = int(full_world["n_channels"])
    in_alpha = int(full_world["input_alphabet"])
    max_seq_len = int(full_world["max_seq_len"])
    budget_total = int(full_world["budget"])
    budget_rem = budget_total
    shift_step = full_world.get("shift_step")
    ep_rng = random.Random(int(full_world["seed"]) * 1009 + int(seed) * 97 + 13)

    t0 = time.perf_counter()
    err_type: str | None = None
    err_detail = ""
    submitted_preds: Any = None
    step_idx = 0
    experiment_closed = False

    with tempfile.TemporaryDirectory(prefix="m2_1_hb16_") as tmpdir:
        tmp = Path(tmpdir)
        agent_path = tmp / "agent_mod.py"
        runner_path = tmp / "ipc_runner.py"
        agent_path.write_text(agent_code, encoding="utf-8")
        runner_path.write_text(_CHILD_IPC_RUNNER_SYM_SRC, encoding="utf-8")

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise FailCloseSandboxError("CreateJobObjectW failed")
        jinfo = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        jinfo.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        jinfo.BasicLimitInformation.ActiveProcessLimit = 1
        jinfo.JobMemoryLimit = JOB_MEMORY_MB_DEFAULT * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(jinfo), ctypes.sizeof(jinfo)
        ):
            kernel32.CloseHandle(h_job)
            raise FailCloseSandboxError("SetInformationJobObject failed")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        h_in_r, h_in_w = wintypes.HANDLE(), wintypes.HANDLE()
        h_out_r, h_out_w = wintypes.HANDLE(), wintypes.HANDLE()
        h_err_r, h_err_w = wintypes.HANDLE(), wintypes.HANDLE()
        for r_h, w_h in ((h_in_r, h_in_w), (h_out_r, h_out_w), (h_err_r, h_err_w)):
            if not kernel32.CreatePipe(ctypes.byref(r_h), ctypes.byref(w_h), ctypes.byref(sa), 0):
                kernel32.CloseHandle(h_job)
                raise FailCloseSandboxError("CreatePipe failed")
        kernel32.SetHandleInformation(h_in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(h_out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(h_err_r, HANDLE_FLAG_INHERIT, 0)

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = h_in_r
        si.hStdOutput = h_out_w
        si.hStdError = h_err_w
        pi = PROCESS_INFORMATION()

        cmd = f'"{sys.executable}" -B -X utf8 -I "{runner_path}"'
        created = kernel32.CreateProcessW(
            None, cmd, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, tmpdir, ctypes.byref(si), ctypes.byref(pi)
        )
        kernel32.CloseHandle(h_in_r)
        kernel32.CloseHandle(h_out_w)
        kernel32.CloseHandle(h_err_w)
        if not created:
            for h in (h_in_w, h_out_r, h_err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError("CreateProcessW failed")

        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            kernel32.TerminateJobObject(h_job, 1)
            for h in (pi.hThread, pi.hProcess, h_in_w, h_out_r, h_err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError("AssignProcessToJobObject failed")

        kernel32.ResumeThread(pi.hThread)
        kernel32.CloseHandle(pi.hThread)

        fd_in = msvcrt.open_osfhandle(h_in_w.value, os.O_WRONLY)
        fd_out = msvcrt.open_osfhandle(h_out_r.value, os.O_RDONLY)
        fd_err = msvcrt.open_osfhandle(h_err_r.value, os.O_RDONLY)
        f_in = os.fdopen(fd_in, "w", encoding="utf-8", buffering=1)
        f_out = os.fdopen(fd_out, "r", encoding="utf-8")
        f_err = os.fdopen(fd_err, "r", encoding="utf-8")

        stderr_chunks: list[str] = []

        def _drain_err() -> None:
            try:
                data = f_err.read(16384)
                if data:
                    stderr_chunks.append(data)
            except Exception:
                pass

        t_err = threading.Thread(target=_drain_err, daemon=True)
        t_err.start()

        timed_out_flag = [False]
        hard_deadline = float(time_budget_sec) + 2.0

        def _watchdog() -> None:
            timed_out_flag[0] = True
            kernel32.TerminateJobObject(h_job, 1)

        timer = threading.Timer(hard_deadline, _watchdog)
        timer.start()

        try:
            f_in.write(json.dumps(phase1, separators=(",", ":")) + "\n")
            f_in.flush()
            while True:
                line = f_out.readline()
                if not line:
                    break
                msg = json.loads(line)
                cmd_m = msg.get("cmd")
                if cmd_m == "experiment":
                    if experiment_closed:
                        err_type, err_detail = "ProtocolViolationError", "experiment_after_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    if budget_rem <= 0:
                        f_in.write(json.dumps({"ok": False, "error": "budget_exhausted"}) + "\n")
                        f_in.flush()
                        continue
                    raw_seq = msg.get("seq")
                    if not isinstance(raw_seq, list) or not (1 <= len(raw_seq) <= max_seq_len):
                        f_in.write(json.dumps({"ok": False, "error": "bad_seq_len"}) + "\n")
                        f_in.flush()
                        continue
                    clean_seq: list[list[int]] = []
                    bad = False
                    for st in raw_seq:
                        if not isinstance(st, list) or len(st) != n_ch:
                            bad = True
                            break
                        row = []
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
                    out_seq = simulate_hb16_seq(spec, clean_seq, ep_rng, use_regime_b=use_b)
                    step_idx += 1
                    budget_rem -= 1
                    f_in.write(
                        json.dumps({"ok": True, "out": out_seq, "budget_remaining": budget_rem}, separators=(",", ":")) + "\n"
                    )
                    f_in.flush()
                elif cmd_m == "done_explore":
                    if experiment_closed:
                        err_type, err_detail = "ProtocolViolationError", "duplicate_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    experiment_closed = True
                    f_in.write(
                        json.dumps({"cmd": "eval_queries", "eval_queries": full_world["eval_queries"]}, separators=(",", ":")) + "\n"
                    )
                    f_in.flush()
                elif cmd_m == "submit":
                    if not experiment_closed:
                        err_type, err_detail = "ProtocolViolationError", "submit_before_done_explore"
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

    judge_world = {
        **full_world,
        "ce_trivial": float(full_world.get("ce_trivial", full_world["ce_passive"])),
        "ground_truth": full_world.get("ground_truth")
        or [
            {"y_star": int(y), "p_star": [float(v) for v in td]}
            for y, td in zip(full_world["eval_clean_targets"], full_world["eval_true_dists"])
        ],
    }
    judge = score_predictions_sym(judge_world, submitted_preds)
    ok_all = bool(err_type is None and judge["valid_format"])
    return {
        "ok": ok_all,
        "error_type": err_type,
        "error_detail": err_detail[:300],
        "judge": judge,
        "budget_used": budget_total - budget_rem,
        "wall_ms": wall_ms,
    }


def exact_paired_permutation_test(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    obs_sum = sum(diffs)
    obs_abs = abs(obs_sum)
    tol = 1e-12
    cur_sum = obs_sum
    ge_count = 1 if abs(cur_sum) >= obs_abs - tol else 0
    signs = [1] * n
    total_perms = 1 << n
    for step in range(1, total_perms):
        bit = (step & -step).bit_length() - 1
        signs[bit] = -signs[bit]
        cur_sum += 2.0 * signs[bit] * diffs[bit]
        if abs(cur_sum) >= obs_abs - tol:
            ge_count += 1
    return {
        "n_pairs": n,
        "mean_a": round(sum(scores_a) / n, 4),
        "mean_b": round(sum(scores_b) / n, 4),
        "mean_diff": round(obs_sum / n, 4),
        "wins_a": sum(1 for d in diffs if d > 1e-9),
        "wins_b": sum(1 for d in diffs if d < -1e-9),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-9),
        "exact_two_sided_p": round(ge_count / total_perms, 6),
        "ge_count": ge_count,
        "total_perms": total_perms,
    }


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

    # Test 1: Startup 10 SHA-12 locks
    locks = verify_startup_locks()
    tests["test1_startup_10_sha12_locks"] = {"passed": len(locks) == 10, "count": len(locks)}

    # Evaluate shared parent v_rsi_r1 on Train 8 once (24 runs, 0 API)
    parent_r3i_eval = evaluate_sym_suite_i2(parent_code, train8_worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES)
    assert parent_r3i_eval["ok"] and parent_r3i_eval["crash_count"] == 0 and parent_r3i_eval["timeout_count"] == 0
    parent_meta_eval = convert_r3i_eval_to_meta_report(parent_r3i_eval)
    domain_contract = build_symmetric_domain_b_contract(parent_r3i_eval)

    # Test 2: Both M_0 & M_best Win32 Job isolated 4-function ABI live smoke on real Domain B eval_report
    t2_info: dict[str, Any] = {}
    step1_prompts: dict[str, str] = {}
    for label, mcode in (("M_0", m0_code), ("M_best", mbest_code)):
        sess = _open_meta_session(mcode, max_lines=MAX_META_LINES)
        try:
            arch = [{"id": "gen0_v_rsi_r1", "eval": parent_meta_eval, "code_lines": len(parent_code.splitlines()), "role": "champion", "code": parent_code}]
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
            t2_info[label] = {
                "ok": ok_arm,
                "prompt_chars": len(step1_prompts[label]),
                "lineage": r_lin.get("result"),
                "decision_smoke": r_dec.get("result"),
            }
        finally:
            sess.close()
    tests["test2_m0_mbest_isolated_abi_smoke"] = {
        "passed": all(v["ok"] for v in t2_info.values()),
        "arms": t2_info,
    }

    # Test 3: Unified code extractor (SEARCH/REPLACE + outermost ```python``` + eval_queries rejection)
    dummy_parent = "def explore(env, seed):\n    return {'x': 1}\n\ndef predict(model_state, eval_queries):\n    return [[0.5, 0.5] for _ in eval_queries]\n"
    sr_resp = "<<<<<<< SEARCH\n    return {'x': 1}\n=======\n    return {'x': 2}\n>>>>>>> REPLACE"
    ok_sr, code_sr, mode_sr = extract_or_patch_agent_code(sr_resp, dummy_parent)
    py_resp = "Here is the code:\n```python\n" + dummy_parent.replace("1", "3") + "```\n"
    ok_py, code_py, mode_py = extract_or_patch_agent_code(py_resp, dummy_parent)
    bad_explore = "def explore(env, seed):\n    _ = env.eval_queries\n    return {}\n\ndef predict(ms, eq):\n    return [[0.5, 0.5] for _ in eq]\n"
    cmeta_bad = inspect_agent_code_metrics(bad_explore, max_lines=MAX_AGENT_LINES)
    tests["test3_unified_extractor_and_eval_queries_guard"] = {
        "passed": bool(
            ok_sr
            and "return {'x': 2}" in code_sr
            and ok_py
            and "return {'x': 3}" in code_py
            and cmeta_bad["explore_has_eval_queries"] is True
        ),
        "sr_mode": mode_sr,
        "py_mode": mode_py,
        "bad_explore_caught": cmeta_bad["explore_has_eval_queries"],
    }

    # Test 4: 2-stage blind IPC loophole checks + Hold-out 16B freeze & soundness
    loophole_a = (
        "def explore(env, seed):\n"
        "    x = env.eval_queries\n"
        "    return {'n': len(x)}\n"
        "def predict(ms, eq):\n"
        "    return [[0.5, 0.5] for _ in eq]\n"
    )
    res_la = evaluate_train8_world_with_trace(loophole_a, train8_worlds[0], seed=0, time_budget_sec=3.0)
    hb16_meta = build_and_freeze_holdout16b()
    tests["test4_ipc_loophole_and_holdout16b_freeze"] = {
        "passed": bool((not res_la["ok"]) and bool(hb16_meta["sha12"])),
        "loophole_a_blocked": not res_la["ok"],
        "loophole_a_err": res_la.get("error_type"),
        "holdout16b_meta": hb16_meta,
    }

    # Test 5: Model guard (reject gemini-4-neon-high, accept gemini-4-neon-medium) + 429 CB
    high_rej = False
    try:
        validate_m2_1_model("gemini-4-neon-high")
    except ValueError:
        high_rej = True
    med_ok = validate_m2_1_model(MODEL_M2_1) == MODEL_M2_1
    cb_429 = is_quota_429_response({"stderr_tail": "HTTP 429 RESOURCE_EXHAUSTED quota exceeded"})
    cb_clean = not is_quota_429_response({"stderr_tail": "", "text": "def explore(env, seed): return {}"})
    tests["test5_model_guard_and_429_cb"] = {
        "passed": bool(high_rej and med_ok and cb_429 and cb_clean),
        "neon_high_rejected": high_rej,
        "neon_medium_accepted": med_ok,
        "cb_429_triggers": cb_429,
        "cb_no_fp": cb_clean,
    }

    # Test 6: Real Step 1 emitted prompt zero-leak & zero-hint audit for BOTH M_0 & M_best
    t6_audits = {lbl: audit_prompt_m2_1(p, parent_code) for lbl, p in step1_prompts.items()}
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
        "holdout16b_meta": hb16_meta,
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
    """Run one 3-step live evolution arm (Arm A=M_0 or Arm B=M_best) under identical outer harness."""
    arm_key = f"arm_{arm_name}"
    if arm_key in ckpt_state and ckpt_state[arm_key].get("completed"):
        print(f"[Resume M2-1] Skipping already-completed {arm_key} (final_mean={ckpt_state[arm_key]['final_train_mean']:.2f})", flush=True)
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

    # Restore partial arm progress if --resume
    if arm_key in ckpt_state and not ckpt_state[arm_key].get("completed"):
        st_saved = ckpt_state[arm_key]
        archive = st_saved["archive"]
        champ_id = st_saved["champ_id"]
        history = st_saved["history"]
        step_records = st_saved["steps"]
        start_step = int(st_saved["next_step"])
        print(f"[Resume M2-1] Resuming {arm_key} from step {start_step} (champ={champ_id})", flush=True)

    print(
        f"\n[M2-1 Live {arm_name}] Starting {MAX_CALLS_PER_ARM} steps on Domain B Train 8 "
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
            p_audit = audit_prompt_m2_1(proposal_prompt, p_entry["code"])
            if not (p_audit["eval_leak_zero"] and p_audit["scaffold_zero_hint_pass"]):
                raise RuntimeError(f"Fail-Close: {arm_name} step {s} prompt audit failed: {p_audit}")

            call_num_est = client.used_calls() + 1
            tag = f"m2_1_{arm_name}_s{s}"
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
            raw_path = PROTO_M2_1_DIR / f"raw_call{call_num_est}_{tag}.txt"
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
                (PROTO_M2_1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})", flush=True)
                if consec_err >= 2:
                    aborted_cb = True
                    abort_detail = "2 consecutive API/empty failures"
                    break
                continue

            consec_err = 0
            # 5. Unified code extractor
            ok_ext, cand_code, ext_mode = extract_or_patch_agent_code(raw_text, p_entry["code"])
            cand_path = PROTO_M2_1_DIR / f"agent_{arm_name}_cand_step{s}.py"
            cand_path.write_text(cand_code, encoding="utf-8")

            if not ok_ext:
                reason = f"extract_failed:{ext_mode}"
                step_records.append(
                    {
                        "step": s,
                        "parent_id": sel_parent_id,
                        "stepping_stone_ids": stone_ids,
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
                (PROTO_M2_1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})", flush=True)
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
                (PROTO_M2_1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_entry["code"], encoding="utf-8")
                print(f"  [{arm_name} Step {s}/3 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] REJECTED ({reason})", flush=True)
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
            (PROTO_M2_1_DIR / f"agent_{arm_name}_step{s}.py").write_text(champ_after["code"], encoding="utf-8")

            pw_scores = {f"E{i+1}": round(t["score"], 2) for i, t in enumerate(cand_meta_eval["per_task"])}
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
                    "cand_ast_stmts": cand_meta_eval["ast_stmts"],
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
            rem_est = (el / max(1, used_now)) * rem_calls + 540.0  # +~9m for 384-run OOD
            print(
                f"  [{arm_name} Step {s}/3 | call {used_now}/{MAX_TOTAL_CALLS}] "
                f"{'PROMOTED' if promote else ('STONE' if archive_stone else 'REJECTED')} ({dec_reason[:64]}) | "
                f"mean={cand_meta_eval['mean_score']:.2f} champ={champ_after['eval']['mean_score']:.2f} "
                f"L={cand_meta_eval['line_count']} S={cand_meta_eval['ast_stmts']} "
                f"err={cand_meta_eval['crashes']}/{cand_meta_eval['timeouts']} max_ms={cand_r3i_eval['max_wall_ms']:.0f} | "
                f"el={el:.1f}s rem~{rem_est:.0f}s",
                flush=True,
            )

            # Save atomic checkpoint after every step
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
    final_path = PROTO_M2_1_DIR / f"agent_{arm_name}_final.py"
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
    parser = argparse.ArgumentParser(description="Phase M2 Stage M2-1 Live Cross-Domain Transfer + Hold-out 16B")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present")
    args = parser.parse_args()

    t_start = time.perf_counter()
    PROTO_M2_1_DIR.mkdir(parents=True, exist_ok=True)

    hygiene_start = check_hygiene()
    cleanroom_audit = check_cleanroom_imports()
    if not cleanroom_audit["clean"]:
        raise RuntimeError(f"Cleanroom audit failed: {cleanroom_audit}")

    # Load frozen inputs (NOTE: Hold-out 16B is NOT loaded into evolution!)
    m0_code = (DIAG_DIR / "meta_v0_greedy.py").read_text(encoding="utf-8")
    mbest_code = (DIAG_DIR / "cand_m2_0_r1_s3.py").read_text(encoding="utf-8")
    parent_code = (R3I_OUT / "proto_r1" / "v_rsi_r1.py").read_text(encoding="utf-8")
    train8_data = json.loads(TRAIN8_SYM_PATH.read_text(encoding="utf-8"))
    train8_worlds = train8_data["worlds"]

    print("[Step 0 M2-1] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    step0 = run_step0_checks(train8_worlds, m0_code, mbest_code, parent_code)
    for k, v in step0["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(
        f"  Shared parent v_rsi_r1 on Train 8: mean={step0['parent_r3i_eval']['mean_score']:.2f} | "
        f"Hold-out 16B frozen SHA12={step0['holdout16b_meta']['sha12']}",
        flush=True,
    )
    print(f"[Step 0 M2-1] Completed in {step0['elapsed_sec']}s | all_pass={step0['all_passed']}", flush=True)
    if not step0["all_passed"]:
        print(json.dumps(step0["tests"], indent=2, ensure_ascii=False), flush=True)
        return 1

    # Strict Hold-out 16B isolation flag during live evolution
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
        print(f"[Resume M2-1] Loaded checkpoint with {len(all_emitted_prompts)} persisted prompts.", flush=True)

    # Arm A: M_0 (fixed greedy meta_agent) -> A_final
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
    if arm_a.get("aborted_429") or arm_a.get("aborted_cb"):
        print(f"[ABORT M2-1] Stopped during Arm A: {arm_a.get('abort_detail')}", flush=True)

    # Arm B: M_best (evolved Domain A meta_agent, 0-byte unmodified) -> B_final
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
    # Final 0-API OOD Showdown on Brand-New Sealed Hold-out 16B (384 Serial Runs)
    # ==========================================================================
    print("\n[M2-1 Final 0-API OOD Showdown] Opening Hold-out 16B (8 arms x 16 worlds x 3 seeds = 384 serial runs)...", flush=True)
    hb16_data = json.loads(HOLDOUT16B_PATH.read_text(encoding="utf-8"))
    hb16_worlds = hb16_data["worlds"]
    assert len(hb16_worlds) == 16

    a_final_path = PROTO_M2_1_DIR / "agent_m0_final.py"
    b_final_path = PROTO_M2_1_DIR / "agent_mbest_final.py"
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

    # Exact 2^16 permutation tests + 2^12 ex-HB4 / ex-HB2 sensitivity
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

    # RFC G-M2-1 .. G-M2-4 Automated Gate Verdicts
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
    # G-M2-4: Verify M_best passes neutral M3-style ABI import/execution without modification
    g_m2_4 = bool(step0["tests"]["test2_m0_mbest_isolated_abi_smoke"]["passed"] and g_m2_2)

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
        "schema_version": "m2_1_live_domain_b_transfer_v1",
        "phase": "M2-1",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "model_requested": MODEL_M2_1,
        "allowed_models": sorted(ALLOWED_MODELS_M2_1),
        "max_total_calls": MAX_TOTAL_CALLS,
        "holdout16b_touched_during_evolve": holdout16b_touched_during_evolve,
        "old_holdout16_used": False,
        "aborted_quota_429": aborted_429,
        "aborted_consecutive_errors": aborted_cb,
        "abort_detail": abort_detail,
        "startup_10_sha12_locks": step0["locks"],
        "holdout16b_meta": step0["holdout16b_meta"],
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
        f"\n[COMPLETE M2-1] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | "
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
