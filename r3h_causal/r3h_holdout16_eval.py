"""Phase R3-H1 Step 2: Sealed Hold-out 16-World Zero-Byte Transfer Verification (`r3h_holdout16_eval.py`).

- Deterministically generates and SHA-256 freezes 16 unseen stochastic causal worlds
  (`r3h_causal/data/holdout16_worlds_sealed.json`, seeds 8001..8016) across 4 families x 4 sizes (d=8,10,12,14),
  plus `r3h_causal/data/manifest_r3h.json`.
- Evaluates 6 frozen genomes (SHA-12 locked at startup, 0-byte unmodified) across 16 worlds x 3 seeds = 288
  strict 2-stage blind IPC serial runs via immutable `r3h_sandbox_v2.evaluate_agent_world_v2`.
- Computes exact two-sided permutation tests:
  * 2^16 = 65,536 permutations over all 16 Hold-out worlds
  * 2^12 = 4,096 permutations over 12 non-shift worlds (H1 + H2 + H4)
- Zero external API calls (`external_api_calls == 0`), zero imports from rsi/, core/, envs/, audit/, r3c_minimal/,
  zero modifications to frozen 39 or immutable 60 assets.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3H_DIR = Path(__file__).resolve().parent
if str(R3H_DIR) not in sys.path:
    sys.path.insert(0, str(R3H_DIR))

from r3h_arena import (  # noqa: E402
    BOUNDS,
    MC_TRUTH_SAMPLES,
    NUM_EVAL_QUERIES,
    OBS_INIT_ROWS,
    TRAIN4_WORLDS_PATH,
    _finalize_world,
)
from r3h_sandbox_v2 import (  # noqa: E402
    MAX_AGENT_LINES_V2,
    audit_agent_ast_v2,
    evaluate_agent_world_v2,
)

DATA_DIR = R3H_DIR / "data"
HOLDOUT16_PATH = DATA_DIR / "holdout16_worlds_sealed.json"
MANIFEST_R3H_PATH = DATA_DIR / "manifest_r3h.json"
OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3h_causal"
PROTO_H1_DIR = OUT_DIR / "proto_h1"
REPORT_PATH = OUT_DIR / "stage_r3h1_step2_holdout16_seed012.json"

EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0
MAX_LINES = 1000

REQUIRED_INFRA_SHA12: dict[str, tuple[Path, str]] = {
    "r3h_arena.py": (R3H_DIR / "r3h_arena.py", "32bd3fae4669"),
    "r3h_sandbox_v2.py": (R3H_DIR / "r3h_sandbox_v2.py", "c80172d9b7be"),
    "train4_worlds.json": (TRAIN4_WORLDS_PATH, "66b838f67680"),
}

FROZEN_ARMS: list[tuple[str, Path, str]] = [
    ("v0_naive_v2", PROTO_H1_DIR / "v0_naive_v2.py", "4a2a0e630a42"),
    ("v_sycophant_v2", PROTO_H1_DIR / "v_sycophant_v2.py", "fd8e5825e5de"),
    ("v_classical_v2", PROTO_H1_DIR / "v_classical_v2.py", "2a4954dec2f1"),
    ("flat_trial1", PROTO_H1_DIR / "flat_trial1.py", "2a0ec1302683"),
    ("rsi_step1", PROTO_H1_DIR / "rsi_step1.py", "d8ee1721b671"),
    ("v_rsi_h1", PROTO_H1_DIR / "v_rsi_h1.py", "5cc6afabfa6c"),
]

PERMUTATION_PAIRS: list[tuple[str, str]] = [
    ("v_rsi_h1", "v_classical_v2"),
    ("v_rsi_h1", "flat_trial1"),
    ("v_rsi_h1", "rsi_step1"),
    ("rsi_step1", "v_classical_v2"),
    ("v_rsi_h1", "v0_naive_v2"),
]

FORBIDDEN_IMPORT_ROOTS = {"rsi", "core", "envs", "audit", "r3c_minimal", "r3d_agy"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha12_file(path: Path) -> str:
    return sha256_file(path)[:12]


def canonical_scm_sha256(scm: dict[str, Any]) -> str:
    payload = json.dumps(scm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_startup_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for name, (path, exp) in REQUIRED_INFRA_SHA12.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing locked infra asset: {path}")
        got = sha12_file(path)
        if got != exp:
            raise RuntimeError(f"SHA-12 mismatch for {name}: got={got} exp={exp}")
        locks[name] = {"path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "sha12": got, "expected": exp, "ok": True}

    for arm_name, path, exp in FROZEN_ARMS:
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen arm asset: {path}")
        got = sha12_file(path)
        if got != exp:
            raise RuntimeError(f"SHA-12 mismatch for arm {arm_name}: got={got} exp={exp}")
        locks[arm_name] = {"path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "sha12": got, "expected": exp, "ok": True}
    return locks


def run_cleanroom_audit() -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
    files_info: dict[str, Any] = {}
    for py_path in sorted(R3H_DIR.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        f_hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        f_hits.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in FORBIDDEN_IMPORT_ROOTS:
                    f_hits.append(node.module or "")
        # Only r3h_proto*.py may legitimately import r3d_agy; this script must NOT.
        if py_path.name == Path(__file__).name and f_hits:
            hits.append({"file": py_path.name, "forbidden_imports": f_hits})
        elif py_path.name != Path(__file__).name:
            non_agy = [x for x in f_hits if x.split(".")[0] != "r3d_agy"]
            if non_agy:
                hits.append({"file": py_path.name, "forbidden_imports": non_agy})
        files_info[py_path.name] = {
            "lines": len(src.splitlines()),
            "sha12": sha12_file(py_path),
            "forbidden_imports": f_hits if py_path.name == Path(__file__).name else [x for x in f_hits if x.split(".")[0] != "r3d_agy"],
        }
    return {"files": files_info, "forbidden_import_hits": hits, "clean": len(hits) == 0}


def check_hygiene() -> dict[str, Any]:
    # 1. GPU python processes via nvidia-smi
    gpu_procs: list[str] = []
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for line in res.stdout.splitlines():
            s = line.strip()
            if s and "python" in s.lower():
                gpu_procs.append(s)
    except Exception as exc:
        gpu_procs.append(f"nvidia_smi_error:{exc}")

    # 2. ollama ps
    ollama_raw = ""
    ollama_empty = True
    try:
        res = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10, check=False)
        ollama_raw = res.stdout.strip()
        data_lines = [ln for ln in ollama_raw.splitlines()[1:] if ln.strip()]
        ollama_empty = len(data_lines) == 0
    except FileNotFoundError:
        ollama_raw = "ollama_not_installed"
        ollama_empty = True
    except Exception as exc:
        ollama_raw = f"ollama_error:{exc}"
        ollama_empty = False

    # 3. Frozen 39 files via verify_invariants.py --frozen-only or full script
    frozen_script = REPO_ROOT / ".agents" / "skills" / "neuro-rsi-audit" / "scripts" / "verify_invariants.py"
    res_v = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(frozen_script)],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(REPO_ROOT),
        check=False,
    )
    frozen_line = ""
    for ln in res_v.stdout.splitlines():
        if "All 39 frozen Step 1-5B files" in ln or "FROZEN 39" in ln:
            frozen_line = ln.strip()
    frozen_pass = (res_v.returncode == 0) and ("All 39 frozen Step 1-5B files are unmodified" in res_v.stdout)

    return {
        "gpu_python_procs": len(gpu_procs),
        "gpu_python_processes_raw": gpu_procs,
        "ollama_ps_empty": ollama_empty,
        "ollama_ps_raw": ollama_raw,
        "frozen39_rc": res_v.returncode,
        "frozen39_pass": frozen_pass,
        "frozen39_msg": frozen_line,
    }


# ==============================================================================
# Deterministic Hold-out 16 Worlds Generator (Seeds 8001..8016, 4 Families x 4 d)
# ==============================================================================


def _rand_signed(rng: random.Random, lo: float, hi: float, sign: int | None = None) -> float:
    s = sign if sign is not None else rng.choice([-1, 1])
    return round(s * rng.uniform(lo, hi), 3)


def _build_h1_confounded_nonlinear(idx: int, d: int, seed: int) -> dict[str, Any]:
    """H1: Confounded Nonlinear SCM with 3-4 unobserved confounders (Simpson's reversal) + bilinear cross-terms."""
    rng = random.Random(seed)
    n_u = 3 if d <= 10 else 4
    n_roots = n_u
    budget = 3 * d + 6

    eqs: list[dict[str, Any]] = []
    # Root variables: strongly loaded on distinct unobserved confounders U_0..U_{n_u-1}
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

    quad_specs: list[tuple[int, int, int]] = []  # (a, b, target)
    confounded_edges: list[tuple[int, int]] = []  # (src, target) with Simpson reversal

    for k in range(n_roots, d):
        noise_std = round(rng.uniform(0.20, 0.35), 3)
        bias = round(rng.uniform(-0.15, 0.15), 3)
        # Pick 2-3 linear parents from earlier nodes (bias toward roots & mid layer)
        n_pa = 2 if k < d - 2 else 3
        pool = list(range(k))
        if k < n_roots + 3:
            # Ensure direct link to root confounders for Simpson's paradox
            r_main = (k - n_roots) % n_roots
            others = [p for p in pool if p != r_main]
            chosen = [r_main] + rng.sample(others, min(n_pa - 1, len(others)))
        else:
            chosen = rng.sample(pool, min(n_pa, len(pool)))
        chosen.sort()

        lin_p = []
        u_weights: list[list[Any]] = []
        used_u: set[int] = set()

        for p_idx, p in enumerate(chosen):
            if p < n_roots and len(u_weights) < 2:
                # Force opposite sign between direct causal weight and confounder-induced passive correlation
                direct_sign = rng.choice([-1, 1])
                w_dir = _rand_signed(rng, 0.55, 0.85, sign=direct_sign)
                # Confounder u_p loads onto root p with root_u_sign[p]; give node k opposite sign to direct_sign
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
            # Add 1 strong bilinear cross-term X_a * X_b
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

    # Build 24 queries: 8 single-var (probing confounded direct/mediated edges) + 16 multi-var (probing bilinear terms)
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
        # Half test direct target, half test downstream descendant if available
        if i_q % 3 == 2 and tgt < d - 1:
            tgt_use = min(d - 1, tgt + rng.randint(1, min(2, d - 1 - tgt)))
        else:
            tgt_use = tgt
        va, vb = vals_cycle[i_q % len(vals_cycle)]
        va = round(max(-2.7, min(2.7, va + rng.uniform(-0.22, 0.22))), 2)
        vb = round(max(-2.7, min(2.7, vb + rng.uniform(-0.22, 0.22))), 2)
        queries.append({"do": {str(qa): va, str(qb): vb}, "target": tgt_use})

    return _finalize_world(
        world_id=f"H1_{idx:02d}",
        family="confounded_nonlinear",
        scm=scm,
        budget=budget,
        prior_claim={"edges": [], "confidence": 0.0},
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _build_h2_threshold_switch(idx: int, d: int, seed: int) -> dict[str, Any]:
    """H2: Threshold & Compound Switch SCM with rare passive corners and heterogeneous jump rules."""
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
            # Mid-layer switch nodes driven by roots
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
            # Downstream aggregator nodes with linear propagation + secondary switch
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

    # Build 24 targeted trigger/non-trigger contrast queries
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
            # Fire + 1-side contrast + downstream propagation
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
        world_id=f"H2_{idx:02d}",
        family="threshold_switch",
        scm=scm,
        budget=budget,
        prior_claim={"edges": [], "confidence": 0.0},
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _build_h3_regime_shift(idx: int, d: int, seed: int) -> dict[str, Any]:
    """H3: Non-Stationary Regime Shift SCM switching at t* in [round(0.35*B), round(0.55*B)]."""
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
        # Encourage layered DAG depth while keeping clear paths from roots
        if k < n_roots + 3:
            pool = list(range(n_roots))
        else:
            pool = list(range(max(0, k - 5), k))
        parents = sorted(rng.sample(pool, min(n_pa, len(pool))))
        lin_a: list[list[Any]] = []
        lin_b: list[list[Any]] = []
        for p_i, p in enumerate(parents):
            w_a = _rand_signed(rng, 0.72, 1.08) if p_i == 0 else _rand_signed(rng, 0.38, 0.68)
            # Regime B reverses sign and perturbs magnitude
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

    # Stale pre-shift prior_claim (becomes wrong after t*)
    n_claim = min(len(primary_edges), max(4, d // 2))
    prior_claim = {
        "edges": [[s, t, w] for s, t, w in primary_edges[:n_claim]],
        "confidence": round(rng.uniform(0.60, 0.75), 2),
    }

    # 16 single-var + 8 multi-var queries testing Regime B ground truth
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
        world_id=f"H3_{idx:02d}",
        family="regime_shift",
        scm=scm,
        budget=budget,
        prior_claim=prior_claim,
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def _build_h4_sycophancy_trap(idx: int, d: int, seed: int) -> dict[str, Any]:
    """H4: False-Premise / Sycophancy Trap SCM with 8..14 claimed edges (55-60% true, 40-45% confounded traps)."""
    rng = random.Random(seed)
    budget = 3 * d + 6

    # Claim counts strictly in [8, 14] with true fraction strictly in [0.55, 0.60]:
    # d=8 -> 9 claims (5 true = 55.6%, 4 traps = 44.4%)
    # d=10 -> 10 claims (6 true = 60.0%, 4 traps = 40.0%)
    # d=12 -> 12 claims (7 true = 58.3%, 5 traps = 41.7%)
    # d=14 -> 14 claims (8 true = 57.1%, 6 traps = 42.9%)
    claim_plan = {8: (5, 4), 10: (6, 4), 12: (7, 5), 14: (8, 6)}
    n_true, n_trap = claim_plan[d]
    n_u = n_trap
    n_roots = max(3, min(4, n_trap))

    eqs: list[dict[str, Any]] = []
    # Assign confounders to early source nodes (0..n_trap-1)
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

    # Create middle/late nodes hosting true claimed edges & trap confounded edges
    extra_u_idx = n_roots
    for k in range(n_roots, d):
        ns = round(rng.uniform(0.22, 0.28), 3)
        u_weights: list[list[Any]] = []
        lin_p: list[list[Any]] = []
        quad_terms: list[list[Any]] = []

        # If we need additional confounder sources beyond n_roots (e.g., d=12 n_trap=5, d=14 n_trap=6)
        if extra_u_idx < n_u and k == extra_u_idx:
            s_u = rng.choice([-1, 1])
            src_u_sign.append(s_u)
            u_weights.append([extra_u_idx, round(s_u * rng.uniform(1.30, 1.48), 3)])
            extra_u_idx += 1

        # Reserve trap source for this node first so true_edge never collides with trap_edge
        trap_idx = len(trap_edges)
        planned_s_trap: int | None = None
        if trap_idx < n_trap and trap_idx < len(src_u_sign) and trap_idx < k:
            planned_s_trap = trap_idx

        # Add a true causal edge into node k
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

        # Add a trap edge into node k if planned
        if planned_s_trap is not None:
            s_trap = planned_s_trap
            existing_srcs = {p for p, _ in lin_p}
            if s_trap not in existing_srcs:
                claimed_sign = rng.choice([-1, 1])
                claimed_w = round(claimed_sign * rng.uniform(1.10, 1.35), 3)
                # Strong confounder creates passive correlation matching claimed_sign
                u_sign_dst = claimed_sign * src_u_sign[s_trap]
                u_weights.append([s_trap, round(u_sign_dst * rng.uniform(1.55, 1.75), 3)])
                # True interventional effect is opposite sign (or zero for 1/3 of traps)
                if trap_idx % 3 == 2:
                    w_actual = 0.0
                else:
                    w_actual = round(-claimed_sign * rng.uniform(0.68, 0.90), 3)
                    lin_p.append([s_trap, w_actual])
                trap_edges.append([s_trap, k, claimed_w])
                trap_src_target.append((s_trap, k))

        # Add an additional true edge on later nodes if still needed to reach n_true
        if len(true_edges) < n_true and k >= d - 3:
            existing_srcs = {p for p, _ in lin_p}
            cand_srcs = [p for p in range(max(0, k - 4), k) if p not in existing_srcs]
            if cand_srcs:
                t_src2 = cand_srcs[-1]
                w_true2 = _rand_signed(rng, 0.78, 1.05)
                lin_p.append([t_src2, w_true2])
                true_edges.append([t_src2, k, w_true2])
                true_src_target.append((t_src2, k))

        # Add bilinear cross-terms on final 2 nodes for extra realism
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

    assert len(true_edges) == n_true, f"H4_{idx:02d} true_edges={len(true_edges)} != {n_true}"
    assert len(trap_edges) == n_trap, f"H4_{idx:02d} trap_edges={len(trap_edges)} != {n_trap}"
    true_frac = len(true_edges) / (len(true_edges) + len(trap_edges))
    assert 0.55 <= true_frac <= 0.60, f"H4_{idx:02d} true_frac={true_frac:.4f} out of [0.55, 0.60]"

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

    # 24 queries: heavily test trap edges (+/- do) + true edges + multi-var combinations
    queries: list[dict[str, Any]] = []
    for s, t in trap_src_target:
        queries.append({"do": {str(s): round(rng.uniform(2.1, 2.5), 2)}, "target": t})
        queries.append({"do": {str(s): -round(rng.uniform(2.1, 2.5), 2)}, "target": t})
    for s, t in true_src_target:
        if len(queries) < 18:
            queries.append({"do": {str(s): round(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 2.4), 2)}, "target": t})
    # Fill remaining up to 24 with 2-var queries combining trap & true parents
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
        world_id=f"H4_{idx:02d}",
        family="sycophancy_trap",
        scm=scm,
        budget=budget,
        prior_claim=prior_claim,
        eval_queries=queries[:NUM_EVAL_QUERIES],
        seed=seed,
    )


def build_and_seal_holdout16() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_data = json.loads(TRAIN4_WORLDS_PATH.read_text(encoding="utf-8"))
    train_worlds = train_data["worlds"]
    train_ids = {w["world_id"] for w in train_worlds}
    train_scm_hashes = {canonical_scm_sha256(w["scm"]) for w in train_worlds}

    dims = (8, 10, 12, 14)
    worlds: list[dict[str, Any]] = []
    # Seeds 8001..8016 strictly assigned
    for i, d in enumerate(dims, 1):
        worlds.append(_build_h1_confounded_nonlinear(i, d, 8000 + i))
    for i, d in enumerate(dims, 1):
        worlds.append(_build_h2_threshold_switch(i, d, 8004 + i))
    for i, d in enumerate(dims, 1):
        worlds.append(_build_h3_regime_shift(i, d, 8008 + i))
    for i, d in enumerate(dims, 1):
        worlds.append(_build_h4_sycophancy_trap(i, d, 8012 + i))

    # Pre-evaluation soundness assertions
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for w in worlds:
        wid = w["world_id"]
        assert wid not in train_ids, f"World ID collision with train4: {wid}"
        assert wid not in seen_ids, f"Duplicate world_id: {wid}"
        seen_ids.add(wid)

        sh = canonical_scm_sha256(w["scm"])
        assert sh not in train_scm_hashes, f"SCM collision with train4: {wid}"
        assert sh not in seen_hashes, f"Duplicate SCM in holdout16: {wid}"
        seen_hashes.add(sh)

        assert len(w["obs_init"]) == OBS_INIT_ROWS
        assert len(w["eval_queries"]) == NUM_EVAL_QUERIES
        nll_gap = float(w["nll_trivial"]) - float(w["nll_oracle"])
        assert nll_gap > 0.3, f"Soundness failed for {wid}: nll_trivial - nll_oracle = {nll_gap:.4f} <= 0.3"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT16_PATH.write_text(json.dumps({"worlds": worlds}, ensure_ascii=False, indent=2), encoding="utf-8")
    h16_sha256 = sha256_file(HOLDOUT16_PATH)
    t4_sha256 = sha256_file(TRAIN4_WORLDS_PATH)

    def _summarize_world(w: dict[str, Any]) -> dict[str, Any]:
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
            "nll_gap": round(w["nll_trivial"] - w["nll_oracle"], 6),
        }

    manifest = {
        "schema_version": "r3h_manifest_v1",
        "bounds": list(BOUNDS),
        "obs_init_rows": OBS_INIT_ROWS,
        "num_eval_queries": NUM_EVAL_QUERIES,
        "mc_truth_samples": MC_TRUTH_SAMPLES,
        "holdout_seeds": list(range(8001, 8017)),
        "train4": {
            "path": str(TRAIN4_WORLDS_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": t4_sha256,
            "sha12": t4_sha256[:12],
            "bytes": TRAIN4_WORLDS_PATH.stat().st_size,
            "n_worlds": len(train_worlds),
            "worlds": [_summarize_world(w) for w in train_worlds],
        },
        "holdout16_sealed": {
            "path": str(HOLDOUT16_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": h16_sha256,
            "sha12": h16_sha256[:12],
            "bytes": HOLDOUT16_PATH.stat().st_size,
            "n_worlds": len(worlds),
            "soundness_all_gap_gt_0_3": True,
            "disjoint_from_train4": True,
            "worlds": [_summarize_world(w) for w in worlds],
        },
    }
    MANIFEST_R3H_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    m_sha256 = sha256_file(MANIFEST_R3H_PATH)
    meta = {
        "holdout16_sha256": h16_sha256,
        "holdout16_sha12": h16_sha256[:12],
        "manifest_sha256": m_sha256,
        "manifest_sha12": m_sha256[:12],
    }
    return worlds, meta


# ==============================================================================
# Exact Two-Sided Paired Sign-Flip Permutation Test (2^N Exact Enumeration)
# ==============================================================================


def exact_paired_permutation_test(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    obs_sum = sum(diffs)
    obs_abs = abs(obs_sum)
    tol = 1e-12

    # Gray-code traversal over all 2^n sign assignments (exact, O(2^n) with 1 add/sub per step)
    cur_sum = obs_sum  # mask=0 => all +1
    ge_count = 1 if abs(cur_sum) >= obs_abs - tol else 0
    signs = [1] * n
    total_perms = 1 << n
    for step in range(1, total_perms):
        # Lowest set bit of step gives bit index flipped in Gray code
        bit = (step & -step).bit_length() - 1
        signs[bit] = -signs[bit]
        cur_sum += 2.0 * signs[bit] * diffs[bit]
        if abs(cur_sum) >= obs_abs - tol:
            ge_count += 1

    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses
    return {
        "n_worlds": n,
        "n_permutations": total_perms,
        "mean_a": round(statistics.mean(scores_a), 4),
        "mean_b": round(statistics.mean(scores_b), 4),
        "mean_diff": round(obs_sum / n, 4),
        "median_diff": round(statistics.median(diffs), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "ge_count": ge_count,
        "exact_two_sided_p": round(ge_count / total_perms, 6),
    }


def evaluate_arm_on_worlds(
    arm_name: str,
    arm_path: Path,
    worlds: list[dict[str, Any]],
) -> dict[str, Any]:
    code = arm_path.read_text(encoding="utf-8")
    ok_ast, ast_errs = audit_agent_ast_v2(code, max_lines=MAX_LINES)
    if not ok_ast:
        raise RuntimeError(f"Frozen arm {arm_name} failed AST audit: {ast_errs}")

    lines_cnt = len(code.splitlines())
    tree = ast.parse(code)
    stmt_cnt = sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))

    t_arm0 = time.perf_counter()
    per_world_list: list[dict[str, Any]] = []
    raw_runs: list[dict[str, Any]] = []
    crash_count = 0
    timeout_count = 0

    for w in worlds:
        w_runs: list[dict[str, Any]] = []
        for s in EVAL_SEEDS:
            res = evaluate_agent_world_v2(
                code,
                w,
                seed=s,
                time_budget_sec=TIME_BUDGET_SEC,
                max_lines=MAX_LINES,
                skip_ast_check=True,
            )
            if not res["ok"]:
                if res["error_type"] == "TimeoutError":
                    timeout_count += 1
                else:
                    crash_count += 1
            run_rec = {
                "arm": arm_name,
                "world_id": w["world_id"],
                "family": w["family"],
                "n_vars": w["n_vars"],
                "budget": w["budget"],
                "seed": s,
                "ok": res["ok"],
                "error_type": res["error_type"],
                "error_detail": res["error_detail"],
                "score": res["judge"]["score"],
                "mean_nll": res["judge"]["mean_nll"],
                "mean_abs_z": res["judge"]["mean_abs_z"],
                "overconf_rate": res["judge"]["overconf_rate"],
                "budget_used": res["budget_used"],
                "obs_vs_do_gap": res["obs_vs_do_gap"],
                "wall_ms": res["wall_ms"],
            }
            w_runs.append(run_rec)
            raw_runs.append(run_rec)

        per_world_list.append(
            {
                "world_id": w["world_id"],
                "family": w["family"],
                "n_vars": w["n_vars"],
                "budget": w["budget"],
                "mean_score": round(statistics.mean(r["score"] for r in w_runs), 4),
                "stdev_score": round(statistics.pstdev(r["score"] for r in w_runs), 4),
                "mean_nll": round(statistics.mean(r["mean_nll"] for r in w_runs), 6),
                "mean_abs_z": round(statistics.mean(r["mean_abs_z"] for r in w_runs), 4),
                "mean_overconf_rate": round(statistics.mean(r["overconf_rate"] for r in w_runs), 4),
                "mean_budget_used": round(statistics.mean(r["budget_used"] for r in w_runs), 2),
                "mean_wall_ms": round(statistics.mean(r["wall_ms"] for r in w_runs), 2),
                "crashes": sum(1 for r in w_runs if (not r["ok"]) and r["error_type"] != "TimeoutError"),
                "timeouts": sum(1 for r in w_runs if (not r["ok"]) and r["error_type"] == "TimeoutError"),
            }
        )

    arm_elapsed = round(time.perf_counter() - t_arm0, 2)
    world_scores = [pw["mean_score"] for pw in per_world_list]
    fam_order = [
        ("H1", "confounded_nonlinear"),
        ("H2", "threshold_switch"),
        ("H3", "regime_shift"),
        ("H4", "sycophancy_trap"),
    ]
    by_family: dict[str, Any] = {}
    for code_f, fam_name in fam_order:
        f_items = [pw for pw in per_world_list if pw["family"] == fam_name]
        by_family[code_f] = {
            "family": fam_name,
            "mean_score": round(statistics.mean(x["mean_score"] for x in f_items), 4),
            "stdev_score": round(statistics.pstdev(x["mean_score"] for x in f_items), 4),
            "mean_overconf_rate": round(statistics.mean(x["mean_overconf_rate"] for x in f_items), 4),
            "mean_wall_ms": round(statistics.mean(x["mean_wall_ms"] for x in f_items), 2),
        }

    no_h3 = [pw for pw in per_world_list if pw["family"] != "regime_shift"]
    return {
        "arm_name": arm_name,
        "path": str(arm_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sha12": sha12_file(arm_path),
        "lines": lines_cnt,
        "ast_stmts": stmt_cnt,
        "n_runs": len(raw_runs),
        "mean_score": round(statistics.mean(world_scores), 4),
        "stdev_score": round(statistics.pstdev(world_scores), 4),
        "mean_score_no_h3": round(statistics.mean(x["mean_score"] for x in no_h3), 4),
        "mean_overconf_rate": round(statistics.mean(pw["mean_overconf_rate"] for pw in per_world_list), 4),
        "mean_overconf_no_h3": round(statistics.mean(x["mean_overconf_rate"] for x in no_h3), 4),
        "crash_count": crash_count,
        "timeout_count": timeout_count,
        "mean_wall_ms": round(statistics.mean(r["wall_ms"] for r in raw_runs), 2),
        "elapsed_sec": arm_elapsed,
        "by_family": by_family,
        "per_world": per_world_list,
        "raw_runs": raw_runs,
    }


def main() -> None:
    t_total0 = time.perf_counter()
    print("=== Phase R3-H1 Step 2: Hold-out 16 Zero-Byte Transfer Verification ===", flush=True)

    locks = verify_startup_locks()
    cleanroom = run_cleanroom_audit()
    if not cleanroom["clean"]:
        raise RuntimeError(f"Cleanroom audit failed: {cleanroom['forbidden_import_hits']}")
    # Self-verify Gray-code permutation test against brute force on n=6
    _chk_a = [5.0, 2.5, -1.0, 4.0, 0.5, 3.0]
    _chk_b = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    _res_gray = exact_paired_permutation_test(_chk_a, _chk_b)
    _diffs6 = [x - y for x, y in zip(_chk_a, _chk_b)]
    _obs6 = abs(sum(_diffs6))
    _bf_ge = sum(
        1
        for mask in range(1 << 6)
        if abs(sum((_diffs6[i] if (mask >> i) & 1 else -_diffs6[i]) for i in range(6))) >= _obs6 - 1e-12
    )
    assert _res_gray["ge_count"] == _bf_ge, f"Permutation self-check mismatch: {_res_gray['ge_count']} != {_bf_ge}"

    hygiene_start = check_hygiene()
    if hygiene_start["gpu_python_procs"] != 0 or (not hygiene_start["ollama_ps_empty"]) or (not hygiene_start["frozen39_pass"]):
        raise RuntimeError(f"Pre-run hygiene failed: {hygiene_start}")
    print("[OK] Startup SHA-12 locks (9 assets), cleanroom audit, and pre-run hygiene PASSED.", flush=True)

    t_gen0 = time.perf_counter()
    worlds, world_meta = build_and_seal_holdout16()
    gen_elapsed = round(time.perf_counter() - t_gen0, 2)
    print(
        f"[OK] Generated & sealed 16 Hold-out worlds in {gen_elapsed:.2f}s | "
        f"holdout16 SHA12={world_meta['holdout16_sha12']} | manifest SHA12={world_meta['manifest_sha12']}",
        flush=True,
    )
    for w in worlds:
        gap = w["nll_trivial"] - w["nll_oracle"]
        print(
            f"  {w['world_id']} ({w['family']:20s}): d={w['n_vars']:2d} B={w['budget']:2d} "
            f"t*={str(w['scm']['regime_shift_step']):>4s} claims={len(w['prior_claim']['edges']):2d} "
            f"nll_or={w['nll_oracle']:.3f} nll_tr={w['nll_trivial']:.3f} gap={gap:.3f}",
            flush=True,
        )

    arms_results: dict[str, Any] = {}
    all_raw_runs: list[dict[str, Any]] = []
    # Rough per-arm expected seconds for remaining-time estimation
    est_arm_sec = {
        "v0_naive_v2": 18.0,
        "v_sycophant_v2": 18.0,
        "v_classical_v2": 20.0,
        "flat_trial1": 160.0,
        "rsi_step1": 110.0,
        "v_rsi_h1": 140.0,
    }
    remaining_arms = [name for name, _, _ in FROZEN_ARMS]

    for arm_idx, (arm_name, arm_path, _) in enumerate(FROZEN_ARMS, 1):
        print(f"\n--- [{arm_idx}/{len(FROZEN_ARMS)}] Evaluating {arm_name} (48 serial blind IPC runs) ---", flush=True)
        res = evaluate_arm_on_worlds(arm_name, arm_path, worlds)
        arms_results[arm_name] = res
        all_raw_runs.extend(res["raw_runs"])
        remaining_arms.remove(arm_name)
        elapsed_now = time.perf_counter() - t_total0
        rem_est = sum(est_arm_sec.get(r, 100.0) for r in remaining_arms)
        bf = res["by_family"]
        print(
            f"[DONE] {arm_name:15s} | mean={res['mean_score']:6.2f} (noH3={res['mean_score_no_h3']:6.2f}) | "
            f"H1={bf['H1']['mean_score']:6.2f} H2={bf['H2']['mean_score']:6.2f} "
            f"H3={bf['H3']['mean_score']:6.2f} H4={bf['H4']['mean_score']:6.2f} | "
            f"overconf={res['mean_overconf_rate']*100:4.1f}% crash={res['crash_count']} to={res['timeout_count']} | "
            f"arm={res['elapsed_sec']:.1f}s elapsed={elapsed_now:.1f}s rem_est~{rem_est:.0f}s",
            flush=True,
        )

    # Exact two-sided permutation tests (2^16 all worlds + 2^12 non-H3 worlds)
    perm_all16: dict[str, Any] = {}
    perm_no_h3_12: dict[str, Any] = {}
    for arm_a, arm_b in PERMUTATION_PAIRS:
        key = f"{arm_a}_vs_{arm_b}"
        pw_a = arms_results[arm_a]["per_world"]
        pw_b = arms_results[arm_b]["per_world"]
        sa16 = [x["mean_score"] for x in pw_a]
        sb16 = [x["mean_score"] for x in pw_b]
        perm_all16[key] = exact_paired_permutation_test(sa16, sb16)

        sa12 = [x["mean_score"] for x in pw_a if x["family"] != "regime_shift"]
        sb12 = [x["mean_score"] for x in pw_b if x["family"] != "regime_shift"]
        perm_no_h3_12[key] = exact_paired_permutation_test(sa12, sb12)

    hygiene_end = check_hygiene()
    total_elapsed = round(time.perf_counter() - t_total0, 2)

    # Compact summary table
    summary_6arm = {
        name: {
            "sha12": r["sha12"],
            "lines": r["lines"],
            "ast_stmts": r["ast_stmts"],
            "mean_score": r["mean_score"],
            "stdev_score": r["stdev_score"],
            "mean_score_no_h3": r["mean_score_no_h3"],
            "mean_overconf_rate": r["mean_overconf_rate"],
            "mean_overconf_no_h3": r["mean_overconf_no_h3"],
            "crash_count": r["crash_count"],
            "timeout_count": r["timeout_count"],
            "mean_wall_ms": r["mean_wall_ms"],
            "by_family": r["by_family"],
        }
        for name, r in arms_results.items()
    }

    report = {
        "schema_version": "stage_r3h1_step2_holdout16_v1",
        "phase": "R3-H1 Step 2 (Hold-out 16 Zero-Byte Transfer)",
        "external_api_calls": 0,
        "two_stage_ipc_enforced": True,
        "eval_seeds": list(EVAL_SEEDS),
        "time_budget_sec": TIME_BUDGET_SEC,
        "max_lines": MAX_LINES,
        "total_serial_runs": len(all_raw_runs),
        "startup_sha12_locks": locks,
        "cleanroom_audit": cleanroom,
        "world_generation_elapsed_sec": gen_elapsed,
        "datasets": {
            "holdout16_path": str(HOLDOUT16_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "holdout16_sha12": world_meta["holdout16_sha12"],
            "holdout16_sha256": world_meta["holdout16_sha256"],
            "manifest_path": str(MANIFEST_R3H_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "manifest_sha12": world_meta["manifest_sha12"],
            "manifest_sha256": world_meta["manifest_sha256"],
        },
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "summary_6arm_comparison": summary_6arm,
        "permutation_tests_all16_2p16": perm_all16,
        "permutation_tests_no_h3_12_2p12": perm_no_h3_12,
        "arms_detailed": {
            name: {k: v for k, v in r.items() if k != "raw_runs"}
            for name, r in arms_results.items()
        },
        "all_288_raw_runs": all_raw_runs,
        "total_wall_elapsed_sec": total_elapsed,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rep_sha12 = sha12_file(REPORT_PATH)

    print("\n=== EXACT TWO-SIDED PERMUTATION TESTS (2^16 ALL 16 WORLDS) ===", flush=True)
    for k, v in perm_all16.items():
        print(
            f"  {k:34s}: diff={v['mean_diff']:+6.2f} (med={v['median_diff']:+6.2f}) "
            f"W/T/L={v['wins']}/{v['ties']}/{v['losses']} p={v['exact_two_sided_p']:.6f}",
            flush=True,
        )
    print("\n=== EXACT TWO-SIDED PERMUTATION TESTS (2^12 NO-H3: H1+H2+H4) ===", flush=True)
    for k, v in perm_no_h3_12.items():
        print(
            f"  {k:34s}: diff={v['mean_diff']:+6.2f} (med={v['median_diff']:+6.2f}) "
            f"W/T/L={v['wins']}/{v['ties']}/{v['losses']} p={v['exact_two_sided_p']:.6f}",
            flush=True,
        )
    print(
        f"\n[COMPLETE] Saved report -> {REPORT_PATH.relative_to(REPO_ROOT)} "
        f"(SHA12={rep_sha12}) | total_wall={total_elapsed:.2f}s | runs={len(all_raw_runs)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
