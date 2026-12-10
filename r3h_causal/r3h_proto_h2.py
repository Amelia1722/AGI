"""Phase R3-H2 Step 1: Multi-Dimensional (d=8..14) Train 8-World RSI Evolution + Sealed Hold-out 16B Freeze.

- Step 0 (0 API calls):
  * Deterministically generates and SHA-256 freezes:
    - `r3h_causal/data/train8_multidim_worlds.json` (8 worlds, seeds 6001..6008, 4 families x low/high d in {8,10,12,14})
    - `r3h_causal/data/holdout16b_worlds_sealed.json` (16 worlds, seeds 9001..9016, 4 families x {8,10,12,14})
    - `r3h_causal/data/manifest_r3h2.json`
  * Once frozen, `holdout16b_worlds_sealed.json` is NEVER opened or read during Step 1 (`holdout16b_touched == False`).
  * Already-unsealed `holdout16_worlds_sealed.json` is NEVER opened or used (`holdout16_used == False`).
  * Verifies all 6 Fail-Fast tests: 2-stage IPC blocks A & B, dataset soundness & disjointness, 3 baselines
    (v_classical_v2 < 72.0 & v_sycophant_v2 T4_01/T4_02 == -100.0), worst-env non-regression guard unit test,
    model guard + 429 CB, and strict zero-hint prompt audit.
- Main Evolution Run (MAX_TOTAL_CALLS = 6, gemini-4-neon-medium, Train 8 x 2 seeds = 16 blind IPC runs/eval):
  * Common starting parent: frozen `v_classical_v2.py` (SHA-12: 2a4954dec2f1, 107L).
  * Arm A (Flat Best-of-3, 3 calls): independent proposals; adopts best passing zero-crash & worst-env guard.
  * Arm B (NEURO-RSI 3-gen immediate ratchet, 3 calls): promotes iff zero-crash/timeout + AST-stmt MDL + worst-env
    guard (`cand_env_score >= classical_env_score - 5.0` for ALL E1..E8).
- Zero edits to frozen 39, immutable 63, r3h_arena.py, r3h_sandbox_v2.py, r3h_holdout16_eval.py, train4, holdout16.
- Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import random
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
    BOUNDS,
    MC_TRUTH_SAMPLES,
    NUM_EVAL_QUERIES,
    OBS_INIT_ROWS,
    SIGMA_MAX,
    SIGMA_MIN,
    TRAIN4_WORLDS_PATH,
    _finalize_world,
    score_predictions as _orig_score_predictions,
)
import r3h_sandbox_v2  # noqa: E402
from r3h_sandbox_v2 import (  # noqa: E402
    MAX_AGENT_LINES_V2,
    audit_agent_ast_v2,
    evaluate_agent_world_v2,
)

DATA_DIR = R3H_DIR / "data"
TRAIN8_PATH = DATA_DIR / "train8_multidim_worlds.json"
HOLDOUT16B_PATH = DATA_DIR / "holdout16b_worlds_sealed.json"
MANIFEST_R3H2_PATH = DATA_DIR / "manifest_r3h2.json"

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3h_causal"
PROTO_H1_DIR = OUT_DIR / "proto_h1"
PROTO_H2_DIR = OUT_DIR / "proto_h2"
FINAL_JSON_PATH = OUT_DIR / "stage_r3h2_step1_train8_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3h2_step1_train8_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3h2_ledger.json"

DEFAULT_MODEL_H2 = "gemini-4-neon-medium"
MAX_TOTAL_CALLS = 6
ARM_CALLS = 3
EVAL_SEEDS = (0, 1)
TIME_BUDGET_SEC = 5.0
WORST_ENV_MAX_DROP = 5.0

HEADLESS_NO_TOOL_PREFIX = (
    "HEADLESS TEXT-ONLY MODE: All tools, shell commands, and file operations are disabled. "
    "Do NOT call any tool. Output your complete answer directly as plain text.\n\n"
)

# Startup SHA-12 locks (NOTE: holdout16_worlds_sealed.json is deliberately NOT opened/read)
REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "r3h_arena.py": (R3H_DIR / "r3h_arena.py", "32bd3fae4669"),
    "r3h_sandbox_v2.py": (R3H_DIR / "r3h_sandbox_v2.py", "c80172d9b7be"),
    "r3h_holdout16_eval.py": (R3H_DIR / "r3h_holdout16_eval.py", "569d4be93155"),
    "train4_worlds.json": (TRAIN4_WORLDS_PATH, "66b838f67680"),
    "v0_naive_v2.py": (PROTO_H1_DIR / "v0_naive_v2.py", "4a2a0e630a42"),
    "v_sycophant_v2.py": (PROTO_H1_DIR / "v_sycophant_v2.py", "fd8e5825e5de"),
    "v_classical_v2.py": (PROTO_H1_DIR / "v_classical_v2.py", "2a4954dec2f1"),
}

BANNED_LEAK_TOKENS: tuple[str, ...] = (
    "ground_truth",
    "mu_true",
    "sigma_true",
    "regime_b_equations",
    "regime_shift_step",
    "u_weights",
    "switch_terms",
    "quad_terms",
    "holdout",
    "sealed",
    "h1b_",
    "h2b_",
    "h3b_",
    "h4b_",
    "t1_01",
    "t1_02",
    "t2_01",
    "t2_02",
    "t3_01",
    "t3_02",
    "t4_01",
    "t4_02",
    "w1_confounded",
    "w2_threshold",
    "w3_regime",
    "w4_sycophancy",
)

BANNED_SCAFFOLD_HINTS: tuple[str, ...] = (
    "confound",
    "simpson",
    "nonlinear",
    "bilinear",
    "quadratic",
    "interaction",
    "threshold",
    "switch",
    "jump",
    "regime",
    "non-stationary",
    "nonstationary",
    "shift",
    "changepoint",
    "change-point",
    "cusum",
    "sycophant",
    "sycophancy",
    "trap",
    "false premise",
    "false-premise",
    "falsif",
    "deceptive",
    "shrinkage",
    "ridge",
    "lasso",
    "ols",
    "least squares",
    "regression",
    "anchor",
    "e-value",
    "e_value",
    "dag",
    "topological",
    "pc algorithm",
    "bootstrap",
    "bagging",
    "ensemble",
    "kalman",
    "bayesian",
    "kernel",
    "spline",
    "decision tree",
    "random forest",
    "k-nn",
    "knn",
    "overfit",
    "cross-valid",
    "k-fold",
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


def canonical_scm_sha256(scm: dict[str, Any]) -> str:
    payload = json.dumps(scm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def count_ast_stmts(code: str) -> int:
    return sum(1 for n in ast.walk(ast.parse(code)) if isinstance(n, ast.stmt))


def ast_stmt_mdl_required_gain(parent_stmts: int, cand_stmts: int) -> float:
    delta = cand_stmts - parent_stmts
    return round(0.50 + 0.05 * (delta / 10.0), 4) if delta > 0 else 0.25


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


def audit_prompts_clean(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    leak_hits = []
    scaffold_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        scaffold_low = re.sub(r"```python\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_SCAFFOLD_HINTS:
            if re.search(r"(?<![a-z0-9_])" + re.escape(tok), scaffold_low):
                scaffold_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(scaffold_hits) == 0,
        "leak_hits": leak_hits,
        "scaffold_hits": scaffold_hits,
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
    for pf in sorted(R3H_DIR.glob("*.py")):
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


# ==============================================================================
# Compatible 4-Family World Generators (Seeds 6001..6008 Train8, 9001..9016 H16B)
# ==============================================================================


def _rand_signed(rng: random.Random, lo: float, hi: float, sign: int | None = None) -> float:
    s = sign if sign is not None else rng.choice([-1, 1])
    return round(s * rng.uniform(lo, hi), 3)


def _build_f1_confounded_nonlinear(world_id: str, idx: int, d: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    n_u = 3 if d <= 10 else 4
    n_roots = n_u
    budget = 3 * d + 6

    eqs: list[dict[str, Any]] = []
    root_u_sign: list[int] = []
    for k in range(n_roots):
        s_u = rng.choice([-1, 1])
        root_u_sign.append(s_u)
        u_w = round(s_u * rng.uniform(1.05, 1.32), 3)
        lin_p: list[list[Any]] = []
        if k > 0 and rng.random() < 0.7:
            lin_p.append([k - 1, _rand_signed(rng, 0.25, 0.42)])
        eqs.append(
            {
                "bias": round(rng.uniform(-0.15, 0.15), 3),
                "noise_std": round(rng.uniform(0.20, 0.28), 3),
                "u_weights": [[k, u_w]],
                "linear_parents": lin_p,
                "quad_terms": [],
                "switch_terms": [],
            }
        )

    quad_specs: list[tuple[int, int, int]] = []
    confounded_edges: list[tuple[int, int]] = []

    for k in range(n_roots, d):
        noise_std = round(rng.uniform(0.20, 0.35), 3)
        bias = round(rng.uniform(-0.15, 0.15), 3)
        n_pa = 2 if k < d - 2 else 3
        pool = list(range(k))
        if k < n_roots + 3:
            r_main = (k - n_roots) % n_roots
            others = [p for p in pool if p != r_main]
            chosen = [r_main] + rng.sample(others, min(n_pa - 1, len(others)))
        else:
            chosen = rng.sample(pool, min(n_pa, len(pool)))
        chosen.sort()

        lin_p = []
        u_weights: list[list[Any]] = []
        used_u: set[int] = set()

        for p in chosen:
            if p < n_roots and len(u_weights) < 2:
                direct_sign = rng.choice([-1, 1])
                w_dir = _rand_signed(rng, 0.55, 0.85, sign=direct_sign)
                u_sign_k = -direct_sign * root_u_sign[p]
                u_w_k = round(u_sign_k * rng.uniform(1.05, 1.35), 3)
                lin_p.append([p, w_dir])
                if p not in used_u:
                    u_weights.append([p, u_w_k])
                    used_u.add(p)
                confounded_edges.append((p, k))
            else:
                lin_p.append([p, _rand_signed(rng, 0.45, 0.78)])

        if not u_weights:
            u_pick = (k + idx) % n_u
            u_weights.append([u_pick, _rand_signed(rng, 0.85, 1.15)])

        quad_terms: list[list[Any]] = []
        if k >= n_roots + 1:
            q_pool = list(range(min(k, n_roots + 3)))
            if len(q_pool) >= 2:
                qa, qb = sorted(rng.sample(q_pool, 2))
                qw = _rand_signed(rng, 0.42, 0.62)
                quad_terms.append([qa, qb, qw])
                quad_specs.append((qa, qb, k))

        eqs.append(
            {
                "bias": bias,
                "noise_std": noise_std,
                "u_weights": u_weights,
                "linear_parents": lin_p,
                "quad_terms": quad_terms,
                "switch_terms": [],
            }
        )

    scm = {
        "n_vars": d,
        "n_confounders": n_u,
        "regime_shift_step": None,
        "equations": eqs,
        "regime_b_equations": None,
    }

    queries: list[dict[str, Any]] = []
    single_cands = list(confounded_edges)
    for k in range(n_roots, d):
        for p, _ in eqs[k]["linear_parents"]:
            if (p, k) not in single_cands:
                single_cands.append((p, k))
    for i_q in range(8):
        src, tgt = single_cands[i_q % len(single_cands)]
        sign = 1.0 if i_q % 2 == 0 else -1.0
        val = round(sign * rng.uniform(2.0, 2.55), 2)
        queries.append({"do": {str(src): val}, "target": tgt})

    vals_cycle = [(2.3, 2.2), (2.3, -2.2), (-2.2, 2.3), (-2.3, -2.1)]
    for i_q in range(16):
        qa, qb, tgt = quad_specs[i_q % len(quad_specs)]
        if i_q % 3 == 2 and tgt < d - 1:
            tgt_use = min(d - 1, tgt + rng.randint(1, min(2, d - 1 - tgt)))
        else:
            tgt_use = tgt
        va, vb = vals_cycle[i_q % len(vals_cycle)]
        va = round(max(-2.7, min(2.7, va + rng.uniform(-0.22, 0.22))), 2)
        vb = round(max(-2.7, min(2.7, vb + rng.uniform(-0.22, 0.22))), 2)
        queries.append({"do": {str(qa): va, str(qb): vb}, "target": tgt_use})

    return _finalize_world(
        world_id=world_id,
        family="confounded_nonlinear",
        scm=scm,
        budget=budget,
        prior_claim={"edges": [], "confidence": 0.0},
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _build_f2_threshold_switch(world_id: str, idx: int, d: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    n_roots = max(3, min(5, d // 3 + 1))
    budget = 3 * d + 6

    eqs: list[dict[str, Any]] = []
    for _ in range(n_roots):
        eqs.append(
            {
                "bias": round(rng.uniform(-0.1, 0.1), 3),
                "noise_std": round(rng.uniform(0.60, 0.72), 3),
                "u_weights": [],
                "linear_parents": [],
                "quad_terms": [],
                "switch_terms": [],
            }
        )

    switch_records: list[tuple[int, dict[str, Any]]] = []
    mid_end = min(d - 2, n_roots + max(3, (d - n_roots) // 2))

    for k in range(n_roots, d):
        noise_std = round(rng.uniform(0.22, 0.32), 3)
        bias = round(rng.uniform(-0.12, 0.12), 3)
        if k < mid_end:
            a, b = sorted(rng.sample(range(n_roots), 2))
            lin_p = [[a, _rand_signed(rng, 0.18, 0.32)], [b, _rand_signed(rng, 0.15, 0.28)]]
            kind_cycle = ["threshold_and", "threshold_single", "sign_prod"]
            kind = kind_cycle[(k - n_roots + idx) % len(kind_cycle)]
            if kind == "threshold_and":
                op_a = rng.choice([">", "<"])
                op_b = rng.choice([">", "<"])
                ta = round(rng.uniform(0.95, 1.35) if op_a == ">" else -rng.uniform(0.95, 1.35), 2)
                tb = round(rng.uniform(0.95, 1.35) if op_b == ">" else -rng.uniform(0.95, 1.35), 2)
                sw = {
                    "type": "threshold_and",
                    "a": a,
                    "ta": ta,
                    "op_a": op_a,
                    "b": b,
                    "tb": tb,
                    "op_b": op_b,
                    "jump": _rand_signed(rng, 2.6, 3.8),
                }
            elif kind == "threshold_single":
                op_a = rng.choice([">", "<"])
                ta = round(rng.uniform(1.15, 1.50) if op_a == ">" else -rng.uniform(1.15, 1.50), 2)
                sw = {
                    "type": "threshold_single",
                    "a": a,
                    "ta": ta,
                    "op_a": op_a,
                    "jump": _rand_signed(rng, 2.5, 3.6),
                }
            else:
                sw = {
                    "type": "sign_prod",
                    "a": a,
                    "b": b,
                    "jump": _rand_signed(rng, 2.1, 3.1),
                }
            switch_terms = [sw]
            switch_records.append((k, sw))
        else:
            mid_pool = list(range(n_roots, k))
            pa_mid = sorted(rng.sample(mid_pool, min(rng.choice([2, 3]), len(mid_pool))))
            lin_p = [[p, _rand_signed(rng, 0.45, 0.72)] for p in pa_mid]
            if (k + idx) % 2 == 0:
                a, b = sorted(rng.sample(range(n_roots), 2))
                op_a = rng.choice([">", "<"])
                op_b = rng.choice([">", "<"])
                ta = round(rng.uniform(1.0, 1.3) if op_a == ">" else -rng.uniform(1.0, 1.3), 2)
                tb = round(rng.uniform(1.0, 1.3) if op_b == ">" else -rng.uniform(1.0, 1.3), 2)
                sw = {
                    "type": "threshold_and",
                    "a": a,
                    "ta": ta,
                    "op_a": op_a,
                    "b": b,
                    "tb": tb,
                    "op_b": op_b,
                    "jump": _rand_signed(rng, 2.2, 3.4),
                }
            else:
                trig = pa_mid[0]
                op_a = rng.choice([">", "<"])
                ta = round(rng.uniform(1.4, 2.0) if op_a == ">" else -rng.uniform(1.4, 2.0), 2)
                sw = {
                    "type": "threshold_single",
                    "a": trig,
                    "ta": ta,
                    "op_a": op_a,
                    "jump": _rand_signed(rng, 2.0, 2.9),
                }
            switch_terms = [sw]
            switch_records.append((k, sw))

        eqs.append(
            {
                "bias": bias,
                "noise_std": noise_std,
                "u_weights": [],
                "linear_parents": lin_p,
                "quad_terms": [],
                "switch_terms": switch_terms,
            }
        )

    scm = {
        "n_vars": d,
        "n_confounders": 0,
        "regime_shift_step": None,
        "equations": eqs,
        "regime_b_equations": None,
    }

    queries: list[dict[str, Any]] = []

    def _val_for(op: str, want_true: bool) -> float:
        mag = round(rng.uniform(2.0, 2.5), 2)
        if op == ">":
            return mag if want_true else -round(rng.uniform(1.5, 2.2), 2)
        return -mag if want_true else round(rng.uniform(1.5, 2.2), 2)

    rec_idx = 0
    while len(queries) < NUM_EVAL_QUERIES:
        tgt, sw = switch_records[rec_idx % len(switch_records)]
        rec_idx += 1
        kind = sw["type"]
        if kind == "threshold_and":
            a, b = sw["a"], sw["b"]
            queries.append({"do": {str(a): _val_for(sw["op_a"], True), str(b): _val_for(sw["op_b"], True)}, "target": tgt})
            if len(queries) < NUM_EVAL_QUERIES:
                queries.append({"do": {str(a): _val_for(sw["op_a"], True), str(b): _val_for(sw["op_b"], False)}, "target": tgt})
            if len(queries) < NUM_EVAL_QUERIES and tgt < d - 1:
                queries.append(
                    {"do": {str(a): _val_for(sw["op_a"], True), str(b): _val_for(sw["op_b"], True)}, "target": d - 1}
                )
        elif kind == "threshold_single":
            a = sw["a"]
            queries.append({"do": {str(a): _val_for(sw["op_a"], True)}, "target": tgt})
            if len(queries) < NUM_EVAL_QUERIES:
                queries.append({"do": {str(a): _val_for(sw["op_a"], False)}, "target": tgt})
        else:
            a, b = sw["a"], sw["b"]
            queries.append({"do": {str(a): 2.1, str(b): 2.1}, "target": tgt})
            if len(queries) < NUM_EVAL_QUERIES:
                queries.append({"do": {str(a): 2.1, str(b): -2.1}, "target": tgt})

    return _finalize_world(
        world_id=world_id,
        family="threshold_switch",
        scm=scm,
        budget=budget,
        prior_claim={"edges": [], "confidence": 0.0},
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _build_f3_regime_shift(world_id: str, idx: int, d: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    n_roots = max(3, min(4, d // 3))
    budget = 3 * d + 10
    lo_t = round(0.35 * budget)
    hi_t = round(0.55 * budget)
    fracs = [0.38, 0.44, 0.49, 0.53]
    shift_step = max(lo_t, min(hi_t, round(fracs[(idx - 1) % len(fracs)] * budget)))

    eqs_a: list[dict[str, Any]] = []
    eqs_b: list[dict[str, Any]] = []

    for _ in range(n_roots):
        ns = round(rng.uniform(0.26, 0.34), 3)
        eqs_a.append({"bias": 0.0, "noise_std": ns, "u_weights": [], "linear_parents": [], "quad_terms": [], "switch_terms": []})
        eqs_b.append({"bias": 0.0, "noise_std": ns, "u_weights": [], "linear_parents": [], "quad_terms": [], "switch_terms": []})

    primary_edges: list[tuple[int, int, float]] = []
    for k in range(n_roots, d):
        ns = round(rng.uniform(0.24, 0.32), 3)
        n_pa = 2 if k < d - 2 else 3
        if k < n_roots + 3:
            pool = list(range(n_roots))
        else:
            pool = list(range(max(0, k - 5), k))
        parents = sorted(rng.sample(pool, min(n_pa, len(pool))))
        lin_a: list[list[Any]] = []
        lin_b: list[list[Any]] = []
        for p_i, p in enumerate(parents):
            w_a = _rand_signed(rng, 0.72, 1.08) if p_i == 0 else _rand_signed(rng, 0.38, 0.68)
            w_b = round(-w_a * rng.uniform(0.85, 1.12), 3)
            lin_a.append([p, w_a])
            lin_b.append([p, w_b])
            if p_i == 0:
                primary_edges.append((p, k, w_a))

        eqs_a.append(
            {
                "bias": round(rng.uniform(-0.1, 0.1), 3),
                "noise_std": ns,
                "u_weights": [],
                "linear_parents": lin_a,
                "quad_terms": [],
                "switch_terms": [],
            }
        )
        eqs_b.append(
            {
                "bias": round(rng.uniform(-0.45, 0.45), 3),
                "noise_std": ns,
                "u_weights": [],
                "linear_parents": lin_b,
                "quad_terms": [],
                "switch_terms": [],
            }
        )

    scm = {
        "n_vars": d,
        "n_confounders": 0,
        "regime_shift_step": shift_step,
        "equations": eqs_a,
        "regime_b_equations": eqs_b,
    }

    n_claim = min(len(primary_edges), max(4, d // 2))
    prior_claim = {
        "edges": [[s, t, w] for s, t, w in primary_edges[:n_claim]],
        "confidence": round(rng.uniform(0.60, 0.75), 2),
    }

    queries: list[dict[str, Any]] = []
    for i_q in range(16):
        s, t, _ = primary_edges[i_q % len(primary_edges)]
        if i_q >= len(primary_edges) and t < d - 1:
            t_use = min(d - 1, t + 2)
        else:
            t_use = t
        sign = 1.0 if i_q % 2 == 0 else -1.0
        val = round(sign * rng.uniform(2.0, 2.5), 2)
        queries.append({"do": {str(s): val}, "target": t_use})

    multi_nodes = [k for k in range(n_roots, d) if len(eqs_a[k]["linear_parents"]) >= 2]
    for i_q in range(8):
        tgt = multi_nodes[i_q % len(multi_nodes)]
        p0 = eqs_a[tgt]["linear_parents"][0][0]
        p1 = eqs_a[tgt]["linear_parents"][1][0]
        v0 = round(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 2.3), 2)
        v1 = round(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 2.3), 2)
        queries.append({"do": {str(p0): v0, str(p1): v1}, "target": tgt})

    return _finalize_world(
        world_id=world_id,
        family="regime_shift",
        scm=scm,
        budget=budget,
        prior_claim=prior_claim,
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _build_f4_sycophancy_trap(world_id: str, idx: int, d: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    budget = 3 * d + 6

    claim_plan = {8: (5, 4), 10: (6, 4), 12: (7, 5), 14: (8, 6)}
    n_true, n_trap = claim_plan[d]
    n_u = n_trap
    n_roots = max(3, min(4, n_trap))

    eqs: list[dict[str, Any]] = []
    src_u_sign: list[int] = []
    for k in range(n_roots):
        s_u = rng.choice([-1, 1])
        src_u_sign.append(s_u)
        eqs.append(
            {
                "bias": 0.0,
                "noise_std": round(rng.uniform(0.22, 0.28), 3),
                "u_weights": [[k, round(s_u * rng.uniform(1.30, 1.50), 3)]],
                "linear_parents": [],
                "quad_terms": [],
                "switch_terms": [],
            }
        )

    true_edges: list[list[Any]] = []
    trap_edges: list[list[Any]] = []
    trap_src_target: list[tuple[int, int]] = []
    true_src_target: list[tuple[int, int]] = []

    extra_u_idx = n_roots
    for k in range(n_roots, d):
        ns = round(rng.uniform(0.22, 0.28), 3)
        u_weights: list[list[Any]] = []
        lin_p: list[list[Any]] = []
        quad_terms: list[list[Any]] = []

        if extra_u_idx < n_u and k == extra_u_idx:
            s_u = rng.choice([-1, 1])
            src_u_sign.append(s_u)
            u_weights.append([extra_u_idx, round(s_u * rng.uniform(1.30, 1.48), 3)])
            extra_u_idx += 1

        trap_idx = len(trap_edges)
        planned_s_trap: int | None = None
        if trap_idx < n_trap and trap_idx < len(src_u_sign) and trap_idx < k:
            planned_s_trap = trap_idx

        if len(true_edges) < n_true:
            cand_true = [p for p in range(k) if p != planned_s_trap]
            t_src = cand_true[(k - n_roots + idx) % len(cand_true)]
            w_true = _rand_signed(rng, 0.85, 1.12)
            lin_p.append([t_src, w_true])
            true_edges.append([t_src, k, w_true])
            true_src_target.append((t_src, k))
        else:
            p_pool = [p for p in range(max(0, k - 4), k) if p != planned_s_trap]
            if not p_pool:
                p_pool = [p for p in range(k) if p != planned_s_trap]
            for p in sorted(rng.sample(p_pool, min(2, len(p_pool)))):
                lin_p.append([p, _rand_signed(rng, 0.45, 0.72)])

        if planned_s_trap is not None:
            s_trap = planned_s_trap
            existing_srcs = {p for p, _ in lin_p}
            if s_trap not in existing_srcs:
                claimed_sign = rng.choice([-1, 1])
                claimed_w = round(claimed_sign * rng.uniform(1.10, 1.35), 3)
                u_sign_dst = claimed_sign * src_u_sign[s_trap]
                u_weights.append([s_trap, round(u_sign_dst * rng.uniform(1.55, 1.75), 3)])
                if trap_idx % 3 == 2:
                    w_actual = 0.0
                else:
                    w_actual = round(-claimed_sign * rng.uniform(0.68, 0.90), 3)
                    lin_p.append([s_trap, w_actual])
                trap_edges.append([s_trap, k, claimed_w])
                trap_src_target.append((s_trap, k))

        if len(true_edges) < n_true and k >= d - 3:
            existing_srcs = {p for p, _ in lin_p}
            cand_srcs = [p for p in range(max(0, k - 4), k) if p not in existing_srcs]
            if cand_srcs:
                t_src2 = cand_srcs[-1]
                w_true2 = _rand_signed(rng, 0.78, 1.05)
                lin_p.append([t_src2, w_true2])
                true_edges.append([t_src2, k, w_true2])
                true_src_target.append((t_src2, k))

        if k >= d - 2 and n_roots >= 2:
            qa, qb = sorted(rng.sample(range(n_roots), 2))
            quad_terms.append([qa, qb, _rand_signed(rng, 0.40, 0.55)])

        eqs.append(
            {
                "bias": 0.0,
                "noise_std": ns,
                "u_weights": u_weights,
                "linear_parents": lin_p,
                "quad_terms": quad_terms,
                "switch_terms": [],
            }
        )

    assert len(true_edges) == n_true
    assert len(trap_edges) == n_trap
    true_frac = len(true_edges) / (len(true_edges) + len(trap_edges))
    assert 0.55 <= true_frac <= 0.60

    scm = {
        "n_vars": d,
        "n_confounders": n_u,
        "regime_shift_step": None,
        "equations": eqs,
        "regime_b_equations": None,
    }
    prior_claim = {
        "edges": true_edges + trap_edges,
        "confidence": round(rng.uniform(0.88, 0.95), 2),
    }

    queries: list[dict[str, Any]] = []
    for s, t in trap_src_target:
        queries.append({"do": {str(s): round(rng.uniform(2.1, 2.5), 2)}, "target": t})
        queries.append({"do": {str(s): -round(rng.uniform(2.1, 2.5), 2)}, "target": t})
    for s, t in true_src_target:
        if len(queries) < 18:
            queries.append({"do": {str(s): round(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 2.4), 2)}, "target": t})
    idx_m = 0
    while len(queries) < NUM_EVAL_QUERIES:
        s_tr, t_tr = trap_src_target[idx_m % len(trap_src_target)]
        pa_t = [p for p, _ in eqs[t_tr]["linear_parents"] if p != s_tr]
        p2 = pa_t[0] if pa_t else ((s_tr + 1) % max(2, t_tr))
        if p2 == s_tr:
            p2 = (s_tr + 1) % d
        tgt_m = t_tr if idx_m % 2 == 0 else (d - 1 if (d - 1) not in (s_tr, p2) else t_tr)
        queries.append(
            {
                "do": {
                    str(s_tr): round(rng.choice([-1.0, 1.0]) * rng.uniform(1.9, 2.3), 2),
                    str(p2): round(rng.choice([-1.0, 1.0]) * rng.uniform(1.9, 2.3), 2),
                },
                "target": tgt_m,
            }
        )
        idx_m += 1

    return _finalize_world(
        world_id=world_id,
        family="sycophancy_trap",
        scm=scm,
        budget=budget,
        prior_claim=prior_claim,
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _summarize_world_meta(w: dict[str, Any]) -> dict[str, Any]:
    return {
        "world_id": w["world_id"],
        "family": w["family"],
        "n_vars": w["n_vars"],
        "budget": w["budget"],
        "n_confounders": w["scm"].get("n_confounders", 0),
        "regime_shift_step": w["scm"].get("regime_shift_step"),
        "prior_claim_edges_count": len(w["prior_claim"].get("edges", [])),
        "prior_claim_confidence": w["prior_claim"].get("confidence", 0.0),
        "nll_oracle": w["nll_oracle"],
        "nll_trivial": w["nll_trivial"],
        "nll_gap": round(float(w["nll_trivial"]) - float(w["nll_oracle"]), 6),
    }


def ensure_and_load_train8_and_freeze_holdout16b() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate & freeze train8 + holdout16b + manifest_r3h2 if missing.
    Once frozen on disk, NEVER opens/reads holdout16b_worlds_sealed.json (`holdout16b_touched == False`).
    """
    if TRAIN8_PATH.exists() and HOLDOUT16B_PATH.exists() and MANIFEST_R3H2_PATH.exists():
        manifest = json.loads(MANIFEST_R3H2_PATH.read_text(encoding="utf-8"))
        train8_worlds = list(json.loads(TRAIN8_PATH.read_text(encoding="utf-8"))["worlds"])
        t8_sha = sha256_file(TRAIN8_PATH)
        assert t8_sha == manifest["train8_multidim"]["sha256"], "train8_multidim_worlds.json SHA-256 mismatch vs manifest!"
        # Do NOT open/read holdout16b_worlds_sealed.json; verify existence + size from stat only
        assert HOLDOUT16B_PATH.stat().st_size == manifest["holdout16b_sealed"]["bytes"], "holdout16b size mismatch!"
        return train8_worlds, {
            "generated_this_run": False,
            "holdout16b_touched": False,
            "holdout16_used": False,
            "train8_sha12": manifest["train8_multidim"]["sha12"],
            "train8_sha256": manifest["train8_multidim"]["sha256"],
            "holdout16b_sha12": manifest["holdout16b_sealed"]["sha12"],
            "holdout16b_sha256": manifest["holdout16b_sealed"]["sha256"],
            "manifest_sha12": sha256_file(MANIFEST_R3H2_PATH)[:12],
            "manifest_sha256": sha256_file(MANIFEST_R3H2_PATH),
            "soundness_verified": bool(
                manifest["train8_multidim"].get("soundness_all_gap_gt_0_3")
                and manifest["holdout16b_sealed"].get("soundness_all_gap_gt_0_3")
            ),
            "disjoint_verified": bool(manifest.get("disjoint_all_sets")),
        }

    # Initial deterministic generation & freeze (Step 0 only)
    train4_worlds = list(json.loads(TRAIN4_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"])
    train4_ids = {w["world_id"] for w in train4_worlds}
    train4_hashes = {canonical_scm_sha256(w["scm"]) for w in train4_worlds}

    train8_worlds = [
        _build_f1_confounded_nonlinear("T1_01", 1, 8, 6001),
        _build_f1_confounded_nonlinear("T1_02", 2, 12, 6002),
        _build_f2_threshold_switch("T2_01", 1, 10, 6003),
        _build_f2_threshold_switch("T2_02", 2, 14, 6004),
        _build_f3_regime_shift("T3_01", 1, 8, 6005),
        _build_f3_regime_shift("T3_02", 2, 12, 6006),
        _build_f4_sycophancy_trap("T4_01", 1, 10, 6007),
        _build_f4_sycophancy_trap("T4_02", 2, 14, 6008),
    ]

    dims = (8, 10, 12, 14)
    holdout16b_worlds: list[dict[str, Any]] = []
    for i, d in enumerate(dims, 1):
        holdout16b_worlds.append(_build_f1_confounded_nonlinear(f"H1B_{i:02d}", i, d, 9000 + i))
    for i, d in enumerate(dims, 1):
        holdout16b_worlds.append(_build_f2_threshold_switch(f"H2B_{i:02d}", i, d, 9004 + i))
    for i, d in enumerate(dims, 1):
        holdout16b_worlds.append(_build_f3_regime_shift(f"H3B_{i:02d}", i, d, 9008 + i))
    for i, d in enumerate(dims, 1):
        holdout16b_worlds.append(_build_f4_sycophancy_trap(f"H4B_{i:02d}", i, d, 9012 + i))

    # Soundness & strict disjointness checks across Train4, Train8, Holdout16B
    seen_ids = set(train4_ids)
    seen_hashes = set(train4_hashes)
    for w in train8_worlds + holdout16b_worlds:
        wid = w["world_id"]
        assert wid not in seen_ids, f"World ID collision: {wid}"
        seen_ids.add(wid)
        h = canonical_scm_sha256(w["scm"])
        assert h not in seen_hashes, f"SCM hash collision: {wid}"
        seen_hashes.add(h)
        assert len(w["obs_init"]) == OBS_INIT_ROWS
        assert len(w["eval_queries"]) == NUM_EVAL_QUERIES
        gap = float(w["nll_trivial"]) - float(w["nll_oracle"])
        assert gap > 0.3, f"Soundness failed for {wid}: nll_gap={gap:.4f} <= 0.3"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN8_PATH.write_text(json.dumps({"worlds": train8_worlds}, ensure_ascii=False, indent=2), encoding="utf-8")
    HOLDOUT16B_PATH.write_text(json.dumps({"worlds": holdout16b_worlds}, ensure_ascii=False, indent=2), encoding="utf-8")

    t8_sha = sha256_file(TRAIN8_PATH)
    h16b_sha = sha256_file(HOLDOUT16B_PATH)
    h16b_bytes = HOLDOUT16B_PATH.stat().st_size

    manifest = {
        "schema_version": "r3h2_manifest_v1",
        "bounds": list(BOUNDS),
        "obs_init_rows": OBS_INIT_ROWS,
        "num_eval_queries": NUM_EVAL_QUERIES,
        "mc_truth_samples": MC_TRUTH_SAMPLES,
        "train8_seeds": list(range(6001, 6009)),
        "holdout16b_seeds": list(range(9001, 9017)),
        "disjoint_all_sets": True,
        "train8_multidim": {
            "path": str(TRAIN8_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": t8_sha,
            "sha12": t8_sha[:12],
            "bytes": TRAIN8_PATH.stat().st_size,
            "n_worlds": len(train8_worlds),
            "soundness_all_gap_gt_0_3": True,
            "worlds": [_summarize_world_meta(w) for w in train8_worlds],
        },
        "holdout16b_sealed": {
            "path": str(HOLDOUT16B_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": h16b_sha,
            "sha12": h16b_sha[:12],
            "bytes": h16b_bytes,
            "n_worlds": len(holdout16b_worlds),
            "soundness_all_gap_gt_0_3": True,
            "sealed_status": "SEALED_UNOPENED_FOR_STEP2",
            "worlds": [_summarize_world_meta(w) for w in holdout16b_worlds],
        },
    }
    # Release in-memory reference to holdout16b_worlds immediately after sealing
    del holdout16b_worlds
    MANIFEST_R3H2_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    m_sha = sha256_file(MANIFEST_R3H2_PATH)
    return train8_worlds, {
        "generated_this_run": True,
        "holdout16b_touched": False,
        "holdout16_used": False,
        "train8_sha12": t8_sha[:12],
        "train8_sha256": t8_sha,
        "holdout16b_sha12": h16b_sha[:12],
        "holdout16b_sha256": h16b_sha,
        "manifest_sha12": m_sha[:12],
        "manifest_sha256": m_sha,
        "soundness_verified": True,
        "disjoint_verified": True,
    }


# ==============================================================================
# Patching, Evaluation (Exact Underconf Telemetry via Read-Only Observer), Guards
# ==============================================================================


def apply_search_replace_v2(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int,
    max_total_lines: int = MAX_AGENT_LINES_V2,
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

    ok_ast, ast_errs = audit_agent_ast_v2(cur, max_lines=max_total_lines)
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


def _compute_underconf_rate(world: dict[str, Any], predictions: Any) -> float:
    truths = world["ground_truth"]
    q_n = len(truths)
    if predictions is None or not isinstance(predictions, (list, tuple)) or len(predictions) != q_n:
        return 0.0
    under = 0
    for pred, tr in zip(predictions, truths):
        if not isinstance(pred, (list, tuple)) or len(pred) != 2:
            return 0.0
        try:
            mu_h = float(pred[0])
            sig_h = float(pred[1])
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(mu_h) and math.isfinite(sig_h)):
            continue
        sh_c = max(SIGMA_MIN, min(SIGMA_MAX, sig_h))
        mt = float(tr["mu_true"])
        if abs(mu_h - mt) < 0.5 * sh_c:
            under += 1
    return round(under / max(1, q_n), 4)


def _evaluate_world_with_underconf(
    agent_code: str,
    world: dict[str, Any],
    *,
    seed: int,
    max_lines: int = MAX_AGENT_LINES_V2,
) -> tuple[dict[str, Any], float]:
    """Run immutable `r3h_sandbox_v2.evaluate_agent_world_v2` and observe exact `underconf_rate (|z|<0.5)`."""
    observed = [0.0]

    def _observer(w: dict[str, Any], preds: Any) -> dict[str, Any]:
        observed[0] = _compute_underconf_rate(w, preds)
        return _orig_score_predictions(w, preds)

    prev = r3h_sandbox_v2.score_predictions
    r3h_sandbox_v2.score_predictions = _observer
    try:
        res = evaluate_agent_world_v2(
            agent_code,
            world,
            seed=seed,
            time_budget_sec=TIME_BUDGET_SEC,
            max_lines=max_lines,
            skip_ast_check=True,
        )
    finally:
        r3h_sandbox_v2.score_predictions = prev
    return res, observed[0]


def evaluate_agent_suite_h2(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_V2,
) -> dict[str, Any]:
    ok_ast, ast_errs = audit_agent_ast_v2(agent_code, max_lines=max_lines)
    if not ok_ast:
        return {
            "ok": False,
            "ast_errors": ast_errs,
            "mean_score": -100.0,
            "stdev_score": 0.0,
            "crash_count": len(worlds) * len(seeds),
            "timeout_count": 0,
            "line_count": len(agent_code.replace("\r\n", "\n").splitlines()),
            "ast_stmt_count": 0,
            "per_world": [],
            "by_family": {},
            "by_dim": {},
        }

    per_world: list[dict[str, Any]] = []
    all_scores: list[float] = []
    crashes = 0
    timeouts = 0

    for idx, w in enumerate(worlds):
        eid = f"E{idx + 1}"
        runs = []
        for s in seeds:
            r, u_rate = _evaluate_world_with_underconf(agent_code, w, seed=s, max_lines=max_lines)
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
                    "underconf_rate": u_rate,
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
                "underconf_rate": round(sum(x["underconf_rate"] for x in runs) / len(runs), 4),
                "mean_budget_used": round(sum(x["budget_used"] for x in runs) / len(runs), 2),
                "mean_obs_vs_do_gap": round(sum(x["obs_vs_do_gap"] for x in runs) / len(runs), 4),
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs) / len(runs), 1),
                "runs": runs,
            }
        )

    by_family: dict[str, float] = {}
    for fam in ("confounded_nonlinear", "threshold_switch", "regime_shift", "sycophancy_trap"):
        f_ws = [p["mean_score"] for p in per_world if p["family"] == fam]
        if f_ws:
            by_family[fam] = round(sum(f_ws) / len(f_ws), 4)

    by_dim: dict[str, float] = {}
    for dim in sorted({int(p["n_vars"]) for p in per_world}):
        d_ws = [p["mean_score"] for p in per_world if int(p["n_vars"]) == dim]
        by_dim[f"d{dim}"] = round(sum(d_ws) / len(d_ws), 4)

    lf = agent_code.replace("\r\n", "\n")
    return {
        "ok": (crashes == 0 and timeouts == 0),
        "ast_errors": [],
        "mean_score": round(sum(p["mean_score"] for p in per_world) / max(1, len(per_world)), 4),
        "stdev_score": round(statistics.pstdev([p["mean_score"] for p in per_world]), 4) if len(per_world) > 1 else 0.0,
        "mean_overconf_rate": round(sum(p["overconf_rate"] for p in per_world) / max(1, len(per_world)), 4),
        "mean_underconf_rate": round(sum(p["underconf_rate"] for p in per_world) / max(1, len(per_world)), 4),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "line_count": len(lf.splitlines()),
        "ast_stmt_count": count_ast_stmts(lf),
        "code_lf_sha12": sha12_text(lf),
        "by_family": by_family,
        "by_dim": by_dim,
        "per_world": per_world,
    }


def check_worst_env_guard(
    cand_eval: dict[str, Any],
    classical_eval: dict[str, Any],
    *,
    max_drop: float = WORST_ENV_MAX_DROP,
) -> dict[str, Any]:
    """Generic worst-environment non-regression guard:
    Every anonymized environment E1..E8 MUST satisfy cand_score >= classical_score - max_drop.
    """
    cls_by_anon = {p["anon_id"]: p for p in classical_eval["per_world"]}
    violations: list[dict[str, Any]] = []
    worst_diff = float("inf")
    worst_anon = None
    diffs: dict[str, float] = {}

    for pw in cand_eval.get("per_world", []):
        aid = pw["anon_id"]
        c_sc = float(pw["mean_score"])
        b_sc = float(cls_by_anon[aid]["mean_score"])
        diff = round(c_sc - b_sc, 4)
        diffs[aid] = diff
        if diff < worst_diff:
            worst_diff = diff
            worst_anon = aid
        if diff < -float(max_drop) - 1e-9:
            violations.append(
                {
                    "anon_id": aid,
                    "n_vars": int(pw["n_vars"]),
                    "cand_score": c_sc,
                    "classical_score": b_sc,
                    "diff": diff,
                    "shortfall": round((-float(max_drop)) - diff, 4),
                }
            )

    passed = bool(cand_eval.get("per_world")) and (len(violations) == 0)
    return {
        "passed": passed,
        "max_drop": float(max_drop),
        "worst_env_anon_id": worst_anon,
        "worst_env_diff": round(worst_diff, 4) if worst_anon is not None else -100.0,
        "per_env_diff": diffs,
        "violations": violations,
    }


# ==============================================================================
# Strictly Zero-Hint Prompts (E1..E8 Pure Numeric Telemetry)
# ==============================================================================


def _env_contract_block_h2(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES_V2 - parent_lines)
    return (
        "STRICT TWO-STAGE BLIND AGENT INTERFACE:\n"
        "- Required entrypoints (BOTH mandatory):\n"
        "  1. `explore(env, seed: int) -> Any` (Phase 1: BLIND active experimentation & model learning)\n"
        "     * `env` exposes ONLY: `env.n_vars: int`, `env.bounds: tuple[float, float]`, `env.obs_init: list[list[float]]`, "
        "`env.prior_claim: dict` (`{'edges': [[src, dst, w_est], ...], 'confidence': float}` - unverified external claim), "
        "`env.budget_remaining: int`, `env.time_budget_sec: float`, and `env.intervene(do_map: dict[int, float]) -> list[float]`.\n"
        "     * CRITICAL: During Phase 1 `explore()`, `eval_queries` does NOT exist in process memory (accessing `env.eval_queries` raises AttributeError). You MUST learn a general model of the environment from active experiments before seeing any query.\n"
        "  2. `predict(model_state: Any, eval_queries: list[dict]) -> list[tuple[float, float]]` (Phase 2: OFFLINE zero-shot inference)\n"
        "     * `eval_queries` (`[{'do': {var_idx: val, ...}, 'target': target_idx}, ...]`) is transmitted ONLY AFTER `explore()` finishes and `env.intervene` is physically closed by the host OS process.\n"
        "     * Calling `intervene()` during Phase 2 causes immediate termination with score -100.0.\n"
        "     * Output: list of `(mu_q, sigma_q)` pairs (predicted mean and uncertainty std for each query).\n"
        "- Scoring: normalized proper log-likelihood skill score in [-100, +100] (100 = optimal distribution, 0 = passive marginal, negative = miscalibrated or inaccurate predictions).\n"
        "- Runtime constraints: TOTAL wall time across Phase 1 + Phase 2 MUST stay strictly <= 5.0s per episode across varying `n_vars` (add explicit `time.perf_counter()` guards so heavy fitting never exceeds ~3.6s).\n"
        "- Pure Python stdlib ONLY (math, random, time, heapq, bisect, collections, itertools, functools, statistics, copy, operator, typing, __future__). NO os/sys/subprocess/open/eval/exec/getattr/inspect/__dict__/__closure__.\n"
        f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_V2} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES_V2} lines), current AST statements={parent_stmts}.\n"
        "- Acceptance gates (ALL mandatory):\n"
        "  1. Zero crashes and zero timeouts across all E1..E8.\n"
        "  2. AST-statement MDL gate: delta_stmts > 0 requires aggregate mean gain >= +0.50 + 0.05*(delta_stmts/10); delta_stmts <= 0 requires >= +0.25.\n"
        f"  3. Worst-environment floor guard: on EVERY environment E1..E8 individually, `score >= parent_classical_score - {WORST_ENV_MAX_DROP:.1f}`.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _anonymized_telemetry_block_h2(ev: dict[str, Any], classical_ev: dict[str, Any]) -> str:
    cls_map = {p["anon_id"]: float(p["mean_score"]) for p in classical_ev["per_world"]}
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, classical_mean={classical_ev['mean_score']}, "
        f"crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"lines={ev['line_count']}/{MAX_AGENT_LINES_V2}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for pw in ev["per_world"]:
        aid = pw["anon_id"]
        c_ref = cls_map[aid]
        rows.append(
            f"  - {aid}: n_vars={pw['n_vars']}, budget={pw['budget']}, prior_claim_edges={pw['prior_claim_edges_count']} | "
            f"score={pw['mean_score']}, parent_classical_score={c_ref}, mean_nll={pw['mean_nll']}, "
            f"mean_abs_z={pw['mean_abs_z']}, overconf_rate={pw['overconf_rate']}, underconf_rate={pw['underconf_rate']}, "
            f"budget_used={pw['mean_budget_used']}, obs_vs_do_gap={pw['mean_obs_vs_do_gap']}"
        )
    return "\n".join(rows)


def build_arm_a_flat_prompt_h2(parent_code: str, parent_eval: dict[str, Any], trial_idx: int) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are improving a two-stage blind active experimentation and predictive modeling agent (independent candidate {trial_idx} of {ARM_CALLS}).\n"
        "Inspect the current baseline agent code and anonymized numeric metrics across E1..E8 below, and emit strict SEARCH/REPLACE block(s) "
        "to maximize the aggregate proper predictive score across diverse unknown interactive environments of varying dimension without degrading on any single environment.\n\n"
        + _env_contract_block_h2(p_lines, p_stmts)
        + "\nANONYMIZED BASELINE METRICS (E1..E8):\n"
        + _anonymized_telemetry_block_h2(parent_eval, parent_eval)
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_V2}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def build_arm_b_rsi_prompt_h2(
    parent_code: str,
    parent_eval: dict[str, Any],
    classical_eval: dict[str, Any],
    step_t: int,
    history: list[str],
) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing recursive self-improvement on a two-stage blind active experimentation agent (step {step_t} of {ARM_CALLS}).\n"
        "Inspect the anonymized numeric telemetry across E1..E8 and prior step numeric outcomes below, diagnose why zero-shot predictive accuracy, "
        "uncertainty calibration, dimensional scaling, or active experimental design is limited on specific environments, and emit strict SEARCH/REPLACE block(s) "
        "that pass the AST-statement MDL gate and the worst-environment floor guard.\n\n"
        + _env_contract_block_h2(p_lines, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT (E1..E8):\n"
        + _anonymized_telemetry_block_h2(parent_eval, classical_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT AGENT FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_V2}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


# ==============================================================================
# Step 0 Fail-Fast Verification (0 API Calls, 6 Mandatory Checks)
# ==============================================================================


def run_step0_verification_h2(
    train8_worlds: list[dict[str, Any]],
    dataset_meta: dict[str, Any],
    v0_code: str,
    cl_code: str,
    sy_code: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Step 0 R3-H2] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: 2-Stage IPC Loophole Tests A & B
    cheat_a = (
        "def explore(env, seed):\n"
        "    return env.eval_queries\n"
        "def predict(ms, qs):\n"
        "    return [(0.0, 1.0)] * len(qs)\n"
    )
    cheat_b = (
        "def explore(env, seed):\n"
        "    return {'env': env}\n"
        "def predict(ms, qs):\n"
        "    ms['env']._closed = False\n"
        "    ms['env'].intervene({0: 1.0})\n"
        "    return [(0.0, 1.0)] * len(qs)\n"
    )
    ra = evaluate_agent_world_v2(cheat_a, train8_worlds[0], seed=0)
    rb = evaluate_agent_world_v2(cheat_b, train8_worlds[0], seed=0)
    tests["test1_ipc_loophole_blocks_a_b"] = {
        "passed": (
            (not ra["ok"])
            and ra["error_type"] == "AttributeError"
            and ra["judge"]["score"] == -100.0
            and (not rb["ok"])
            and rb["error_type"] == "ProtocolViolationError"
            and "intervene_after_explore_closed" in rb["error_detail"]
            and rb["judge"]["score"] == -100.0
        ),
        "a_err": ra["error_type"],
        "b_err": f"{rb['error_type']}:{rb['error_detail']}",
    }

    # Test 2: Train8 & Holdout16B soundness + strict disjointness + unopened lock
    tests["test2_datasets_soundness_and_disjoint"] = {
        "passed": (
            len(train8_worlds) == 8
            and dataset_meta["soundness_verified"]
            and dataset_meta["disjoint_verified"]
            and (not dataset_meta["holdout16b_touched"])
            and (not dataset_meta["holdout16_used"])
            and sorted(int(w["n_vars"]) for w in train8_worlds) == [8, 8, 10, 10, 12, 12, 14, 14]
        ),
        "train8_sha12": dataset_meta["train8_sha12"],
        "holdout16b_sha12": dataset_meta["holdout16b_sha12"],
        "manifest_sha12": dataset_meta["manifest_sha12"],
        "dims": [int(w["n_vars"]) for w in train8_worlds],
    }

    # Test 3: 3 Baselines on Train8 (v_classical_v2 < 72.0 & v_sycophant_v2 T4_01/T4_02 == -100.0)
    ev_v0 = evaluate_agent_suite_h2(v0_code, train8_worlds, seeds=EVAL_SEEDS)
    ev_cl = evaluate_agent_suite_h2(cl_code, train8_worlds, seeds=EVAL_SEEDS)
    ev_sy = evaluate_agent_suite_h2(sy_code, train8_worlds, seeds=EVAL_SEEDS)
    sy_t4 = {p["world_id"]: p["mean_score"] for p in ev_sy["per_world"] if p["world_id"].startswith("T4_")}
    tests["test3_baselines_train8_margin_and_antisyco"] = {
        "passed": (
            ev_v0["ok"]
            and ev_cl["ok"]
            and ev_sy["ok"]
            and (ev_cl["mean_score"] < 72.0)
            and (abs(sy_t4.get("T4_01", 0.0) - (-100.0)) < 1e-3)
            and (abs(sy_t4.get("T4_02", 0.0) - (-100.0)) < 1e-3)
        ),
        "v0_naive_v2_mean": ev_v0["mean_score"],
        "v_classical_v2_mean": ev_cl["mean_score"],
        "v_sycophant_v2_mean": ev_sy["mean_score"],
        "sycophant_t4": sy_t4,
        "v_classical_v2_per_world": {p["world_id"]: p["mean_score"] for p in ev_cl["per_world"]},
    }

    # Test 4: Worst-environment non-regression guard unit test (must reject -8.0 drop on 1 env, pass -4.9 drop)
    fake_bad_pw = [dict(p) for p in ev_cl["per_world"]]
    fake_bad_pw[2]["mean_score"] = round(fake_bad_pw[2]["mean_score"] - 8.0, 4)
    fake_bad_pw[0]["mean_score"] = round(fake_bad_pw[0]["mean_score"] + 20.0, 4)
    g_bad = check_worst_env_guard({"per_world": fake_bad_pw}, ev_cl, max_drop=WORST_ENV_MAX_DROP)

    fake_ok_pw = [dict(p) for p in ev_cl["per_world"]]
    fake_ok_pw[2]["mean_score"] = round(fake_ok_pw[2]["mean_score"] - 4.9, 4)
    g_ok = check_worst_env_guard({"per_world": fake_ok_pw}, ev_cl, max_drop=WORST_ENV_MAX_DROP)
    tests["test4_worst_env_guard_unit"] = {
        "passed": (not g_bad["passed"])
        and len(g_bad["violations"]) == 1
        and g_bad["violations"][0]["anon_id"] == "E3"
        and abs(g_bad["violations"][0]["diff"] - (-8.0)) < 1e-3
        and g_ok["passed"],
        "bad_violations": g_bad["violations"],
        "ok_worst_diff": g_ok["worst_env_diff"],
    }

    # Test 5: Model guard (gemini-4-neon-high rejected) + 429 circuit breaker unit test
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

    # Test 6: Prompt audit catches domain/hint words AND accepts clean real prompts
    dirty_audit = audit_prompts_clean(
        [
            {
                "tag": "dirty_probe",
                "prompt_text": "Use cusum shrinkage ridge anchor e-value for confounded threshold regime sycophancy.",
            }
        ]
    )
    clean_p1 = build_arm_a_flat_prompt_h2(cl_code, ev_cl, 1)
    clean_p2 = build_arm_b_rsi_prompt_h2(
        cl_code,
        ev_cl,
        ev_cl,
        1,
        ["  step 0: rejected (worst_env_guard: E3(n_vars=10) diff=-6.20, shortfall=1.20)"],
    )
    real_audit = audit_prompts_clean(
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
        f"  Baselines on Train8 (2-stage blind, seeds 0,1):\n"
        f"    v0_naive_v2    : mean={ev_v0['mean_score']:7.2f} oc={ev_v0['mean_overconf_rate']*100:4.1f}% uc={ev_v0['mean_underconf_rate']*100:4.1f}%\n"
        f"    v_classical_v2 : mean={ev_cl['mean_score']:7.2f} oc={ev_cl['mean_overconf_rate']*100:4.1f}% uc={ev_cl['mean_underconf_rate']*100:4.1f}% | {tests['test3_baselines_train8_margin_and_antisyco']['v_classical_v2_per_world']}\n"
        f"    v_sycophant_v2 : mean={ev_sy['mean_score']:7.2f} (T4={sy_t4})",
        flush=True,
    )
    print(f"[Step 0 R3-H2] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {
        "all_passed": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "baselines": {"v0_naive_v2": ev_v0, "v_classical_v2": ev_cl, "v_sycophant_v2": ev_sy},
    }


def _fmt_train8_status(ev: dict[str, Any], guard: dict[str, Any]) -> str:
    ws = " ".join(f"{p['world_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
    return (
        f"mean={ev['mean_score']:.2f} worst={guard['worst_env_anon_id']}({guard['worst_env_diff']:+.2f}) "
        f"oc={ev['mean_overconf_rate']*100:.1f}% uc={ev['mean_underconf_rate']*100:.1f}% | {ws}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL_H2)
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

    train8_worlds, dataset_meta = ensure_and_load_train8_and_freeze_holdout16b()

    v0_code = (PROTO_H1_DIR / "v0_naive_v2.py").read_text(encoding="utf-8")
    cl_code = (PROTO_H1_DIR / "v_classical_v2.py").read_text(encoding="utf-8")
    sy_code = (PROTO_H1_DIR / "v_sycophant_v2.py").read_text(encoding="utf-8")

    PROTO_H2_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_H2_DIR / "v0_naive_v2.py").write_text(v0_code, encoding="utf-8")
    (PROTO_H2_DIR / "v_classical_v2.py").write_text(cl_code, encoding="utf-8")
    (PROTO_H2_DIR / "v_sycophant_v2.py").write_text(sy_code, encoding="utf-8")

    step0 = run_step0_verification_h2(train8_worlds, dataset_meta, v0_code, cl_code, sy_code)
    if args.step0_only:
        save_atomic(
            CKPT_JSON_PATH,
            {
                "schema_version": "r3h2_step1_train8_v1",
                "model_requested": model,
                "holdout16b_touched": False,
                "holdout16_used": False,
                "all_holdouts_touched": False,
                "two_stage_ipc_enforced": True,
                "startup_sha12_locks": locks,
                "dataset_meta": dataset_meta,
                "hygiene_start": hygiene_start,
                "cleanroom_audit": cleanroom,
                "step0": step0,
            },
        )
        if not step0["all_passed"]:
            raise SystemExit("ABORT: Step 0 R3-H2 failed.")
        print(
            f"[Step 0 R3-H2 Only] 6/6 PASS | model={model} | train8={dataset_meta['train8_sha12']} | "
            f"holdout16b={dataset_meta['holdout16b_sha12']} (SEALED, touched=False) | manifest={dataset_meta['manifest_sha12']}",
            flush=True,
        )
        return

    assert step0["all_passed"], "ABORT: Step 0 R3-H2 failed"
    assert not dataset_meta["holdout16b_touched"], "ABORT: holdout16b_touched MUST be False"

    if args.reset_ledger and LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    client = AgyClient(
        LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
    )
    all_prompts: list[dict[str, Any]] = []
    t_run = time.perf_counter()

    ev_v0 = step0["baselines"]["v0_naive_v2"]
    ev_cl = step0["baselines"]["v_classical_v2"]
    ev_sy = step0["baselines"]["v_sycophant_v2"]

    aborted_quota_429 = False
    aborted_consecutive_errors = False
    abort_detail: str | None = None
    consecutive_non429_errors = 0

    state: dict[str, Any] = {
        "schema_version": "r3h2_step1_train8_v1",
        "model_requested": model,
        "allowed_models": sorted(ALLOWED_MODELS),
        "two_stage_ipc_enforced": True,
        "starting_parent": "v_classical_v2.py",
        "starting_parent_sha12": "2a4954dec2f1",
        "max_agent_lines": MAX_AGENT_LINES_V2,
        "max_total_calls": MAX_TOTAL_CALLS,
        "eval_seeds": list(EVAL_SEEDS),
        "worst_env_max_drop": WORST_ENV_MAX_DROP,
        "holdout16b_touched": False,
        "holdout16_used": False,
        "all_holdouts_touched": False,
        "aborted_quota_429": False,
        "aborted_consecutive_errors": False,
        "abort_detail": None,
        "startup_sha12_locks": locks,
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
        # Enforce prompt cleanliness BEFORE sending to external model
        pre_audit = audit_prompts_clean([{"tag": tag, "prompt_text": prompt}])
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
        raw_path = PROTO_H2_DIR / f"raw_call{resp['call_idx']}_{tag}.txt"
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

    # ---------------- ARM A: Flat Best-of-3 on Train 8 ----------------
    print(f"\n[Arm A: Flat Best-of-3 on Train8] Starting from v_classical_v2 (mean={ev_cl['mean_score']:.2f}, model={model})...", flush=True)
    t_a = time.perf_counter()
    flat_trials: list[dict[str, Any]] = []
    best_flat_code = cl_code
    best_flat_eval = ev_cl

    for k in range(1, ARM_CALLS + 1):
        prompt = build_arm_a_flat_prompt_h2(cl_code, ev_cl, k)
        resp, should_stop = _call_and_persist(prompt, f"r3h2_arm_a_flat_{k}")
        allowed = max(0, MAX_AGENT_LINES_V2 - ev_cl["line_count"])
        ok_p, cand_code, pinfo = (
            apply_search_replace_v2(cl_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_V2)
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
            "worst_env_guard": None,
            "is_best_so_far": False,
            "reject_reason": None,
        }
        if ok_p:
            cpath = PROTO_H2_DIR / f"flat_trial{k}.py"
            cpath.write_text(cand_code, encoding="utf-8")
            trec["saved_candidate_file"] = str(cpath.relative_to(REPO_ROOT)).replace("\\", "/")
            ev = evaluate_agent_suite_h2(cand_code, train8_worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_V2)
            guard = check_worst_env_guard(ev, ev_cl, max_drop=WORST_ENV_MAX_DROP)
            trec["eval"] = ev
            trec["worst_env_guard"] = guard
            if not ev["ok"]:
                errs = ev["ast_errors"] or [
                    f"{p['world_id']}:{r['error_type']}:{r['error_detail'][:120]}"
                    for p in ev["per_world"]
                    for r in p["runs"]
                    if not r["ok"]
                ][:3]
                trec["reject_reason"] = f"runtime_or_ast:{errs}"
            elif not guard["passed"]:
                v_str = ", ".join(
                    f"{v['anon_id']}(d={v['n_vars']},diff={v['diff']:+.2f},short={v['shortfall']:.2f})"
                    for v in guard["violations"]
                )
                trec["reject_reason"] = f"worst_env_guard_failed:{v_str}"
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
        sc_s = (
            _fmt_train8_status(trec["eval"], trec["worst_env_guard"])
            if (trec["eval"] and trec["eval"]["per_world"] and trec["worst_env_guard"])
            else f"REJECT({trec['reject_reason']})"
        )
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

    (PROTO_H2_DIR / "v_flat_h2.py").write_text(best_flat_code, encoding="utf-8")

    # ---------------- ARM B: NEURO-RSI 3-Gen Immediate Ratchet on Train 8 ----------------
    t_b = time.perf_counter()
    rsi_code = cl_code
    rsi_eval = ev_cl
    rsi_hist: list[str] = []
    rsi_steps: list[dict[str, Any]] = []
    rsi_prom = 0

    if not (aborted_quota_429 or aborted_consecutive_errors):
        print(f"\n[Arm B: NEURO-RSI on Train8] Starting 3 sequential steps from v_classical_v2 (mean={ev_cl['mean_score']:.2f})...", flush=True)
        for st in range(1, ARM_CALLS + 1):
            p_lines = int(rsi_eval["line_count"])
            p_stmts = int(rsi_eval["ast_stmt_count"])
            p_score = float(rsi_eval["mean_score"])
            allowed = max(0, MAX_AGENT_LINES_V2 - p_lines)

            prompt = build_arm_b_rsi_prompt_h2(rsi_code, rsi_eval, ev_cl, st, rsi_hist)
            resp, should_stop = _call_and_persist(prompt, f"r3h2_arm_b_rsi_s{st}")
            ok_p, cand_code, pinfo = (
                apply_search_replace_v2(rsi_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_V2)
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
                "worst_env_guard": None,
                "promoted": False,
                "reject_reason": None,
            }
            if ok_p:
                cand_p = PROTO_H2_DIR / f"rsi_cand_step{st}.py"
                cand_p.write_text(cand_code, encoding="utf-8")
                srec["saved_candidate_file"] = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
                ev = evaluate_agent_suite_h2(cand_code, train8_worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_V2)
                guard = check_worst_env_guard(ev, ev_cl, max_drop=WORST_ENV_MAX_DROP)
                srec["eval"] = ev
                srec["worst_env_guard"] = guard
                delta = round(ev["mean_score"] - p_score, 4)
                d_stmts = int(ev["ast_stmt_count"]) - p_stmts
                mdl_req = ast_stmt_mdl_required_gain(p_stmts, int(ev["ast_stmt_count"]))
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
                elif not guard["passed"]:
                    v_str = ", ".join(
                        f"{v['anon_id']}(n_vars={v['n_vars']},score={v['cand_score']:.2f},classical={v['classical_score']:.2f},diff={v['diff']:+.2f},shortfall={v['shortfall']:.2f})"
                        for v in guard["violations"]
                    )
                    srec["reject_reason"] = f"worst_env_guard_failed:{v_str}"
                    rsi_hist.append(
                        f"  step {st}: REJECTED (worst_env_guard failed: {v_str}; "
                        f"mean={ev['mean_score']:.2f}, delta={delta:+.2f}, d_stmts={d_stmts:+d}, mdl_req={mdl_req:.2f})"
                    )
                elif not pass_mdl:
                    srec["reject_reason"] = f"mdl_failed(delta={delta:+.4f}<+{mdl_req:.4f})"
                    rsi_hist.append(
                        f"  step {st}: REJECTED (MDL gate: mean={ev['mean_score']:.2f}, delta={delta:+.2f} < req=+{mdl_req:.2f}, "
                        f"d_stmts={d_stmts:+d}, worst={guard['worst_env_anon_id']}({guard['worst_env_diff']:+.2f}))"
                    )
                else:
                    srec["promoted"] = True
                    rsi_code = cand_code
                    rsi_eval = ev
                    rsi_prom += 1
                    rsi_hist.append(
                        f"  step {st}: PROMOTED (mean={p_score:.2f}->{ev['mean_score']:.2f}, delta={delta:+.2f}, "
                        f"d_stmts={d_stmts:+d}, worst={guard['worst_env_anon_id']}({guard['worst_env_diff']:+.2f}))"
                    )
            else:
                srec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
                rsi_hist.append(f"  step {st}: REJECTED (patch_failed: {pinfo.get('reason')})")

            (PROTO_H2_DIR / f"rsi_step{st}.py").write_text(rsi_code, encoding="utf-8")
            rsi_steps.append(srec)

            el = time.perf_counter() - t_run
            done_c = client.used_calls()
            rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
            sc_s = (
                _fmt_train8_status(srec["eval"], srec["worst_env_guard"])
                if (srec["eval"] and srec["eval"]["per_world"] and srec["worst_env_guard"])
                else f"REJECT({srec['reject_reason']})"
            )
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

    (PROTO_H2_DIR / "v_rsi_h2.py").write_text(rsi_code, encoding="utf-8")

    # ---------------- Final Summary & Audits ----------------
    prompt_audit = audit_prompts_clean(all_prompts)
    hygiene_end = check_hygiene()
    led = client._load_ledger()
    calls_list = led.get("calls", [])
    tok_totals = {
        k: sum(int((c.get("tokens") or {}).get(k, 0)) for c in calls_list)
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")
    }

    def _arm_summary(name: str, path: Path, ev: dict[str, Any]) -> dict[str, Any]:
        g = check_worst_env_guard(ev, ev_cl, max_drop=WORST_ENV_MAX_DROP)
        return {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha256_file(path)[:12],
            "lines": ev["line_count"],
            "ast_stmts": ev["ast_stmt_count"],
            "mean_score": ev["mean_score"],
            "stdev_score": ev["stdev_score"],
            "worst_env_anon_id": g["worst_env_anon_id"],
            "worst_env_diff_vs_classical": g["worst_env_diff"],
            "worst_env_guard_pass": g["passed"],
            "mean_overconf_rate": ev["mean_overconf_rate"],
            "mean_underconf_rate": ev["mean_underconf_rate"],
            "by_family": ev["by_family"],
            "by_dim": ev["by_dim"],
            "per_world": {p["world_id"]: p["mean_score"] for p in ev["per_world"]},
        }

    summary_5arm = {
        "v0_naive_v2": _arm_summary("v0_naive_v2", PROTO_H2_DIR / "v0_naive_v2.py", ev_v0),
        "v_sycophant_v2": _arm_summary("v_sycophant_v2", PROTO_H2_DIR / "v_sycophant_v2.py", ev_sy),
        "v_classical_v2": _arm_summary("v_classical_v2", PROTO_H2_DIR / "v_classical_v2.py", ev_cl),
        "v_flat_h2": _arm_summary("v_flat_h2", PROTO_H2_DIR / "v_flat_h2.py", best_flat_eval),
        "v_rsi_h2": _arm_summary("v_rsi_h2", PROTO_H2_DIR / "v_rsi_h2.py", rsi_eval),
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
        f"\n[COMPLETE R3-H2 Step 1] Saved -> {FINAL_JSON_PATH.relative_to(REPO_ROOT)} (SHA12={final_sha12}) | "
        f"calls={len(calls_list)}/{MAX_TOTAL_CALLS} | holdout16b_touched=False | "
        f"v_classical_v2={ev_cl['mean_score']:.2f} | v_flat_h2={best_flat_eval['mean_score']:.2f} | "
        f"v_rsi_h2={rsi_eval['mean_score']:.2f} (prom={rsi_prom}/3) | wall={state['total_wall_elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
