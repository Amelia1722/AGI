"""Phase R3-I1 Step 2: Sealed Hold-out 16 Symbolic Worlds Zero-Byte OOD Transfer Verification (`r3i_holdout16_eval.py`).

- Deterministically generates and SHA-256 freezes 16 unseen noisy discrete symbolic worlds
  (`r3i_symbolic/data/holdout16_sym_worlds_sealed.json`) + `r3i_symbolic/data/manifest_r3i.json`
  across 4 families (H1 combinational/multi-value, H2 Mealy FSM n_states=3..6, H3 mid-episode regime shift
  t*!=24, H4 false-premise sycophancy traps including 0-true/5-trap, 3-ary input, 9ch/4-class).
- Evaluates 8 frozen genomes (9 startup SHA-12 locks asserted, 0-byte unmodified) across 16 worlds x 3 seeds = 384
  strict 2-stage Win32 Job Object + JSON-Lines blind IPC serial runs with ZERO external API calls.
- Computes exact two-sided paired sign-flip permutation tests (2^16 all 16 worlds, 2^12 ex-H4, 2^12 ex-H2)
  and evaluates pre-registered gates G1, G2, G3.

Zero modifications to frozen 39, immutable 79, or existing r3i_* assets.
Zero access to other sealed holdout datasets. Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle, r3d_agy.
"""
from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import msvcrt
import os
import random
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
R3I_DIR = Path(__file__).resolve().parent
if str(R3I_DIR) not in sys.path:
    sys.path.insert(0, str(R3I_DIR))

from r3i_arena import (  # noqa: E402
    NUM_EVAL_QUERIES,
    OBS_INIT_COUNT,
    TRAIN4_SYM_WORLDS_PATH,
    compute_passive_marginal_dist,
    cross_entropy_single,
    score_predictions_sym,
    true_noisy_dist,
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

DATA_DIR = R3I_DIR / "data"
HOLDOUT16_SYM_PATH = DATA_DIR / "holdout16_sym_worlds_sealed.json"
MANIFEST_R3I_PATH = DATA_DIR / "manifest_r3i.json"

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
PROTO_I0_DIR = OUT_DIR / "proto_i0"
PROTO_R1_DIR = OUT_DIR / "proto_r1"
PROTO_I1_DIR = OUT_DIR / "proto_i1_mini"
REPORT_PATH = OUT_DIR / "stage_r3i1_step2_holdout16_seed012.json"

EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0
MAX_LINES = 2000

FROZEN_ARMS: list[tuple[str, Path, str]] = [
    ("v0_naive_sym", PROTO_I0_DIR / "v0_naive_sym.py", "b5b87702ec2c"),
    ("v_sycophant_sym", PROTO_I0_DIR / "v_sycophant_sym.py", "200f288dcff4"),
    ("v_classical_sym", PROTO_I0_DIR / "v_classical_sym.py", "890a166ed560"),
    ("v_flat_r1", PROTO_R1_DIR / "v_flat_r1.py", "54a455fb256c"),
    ("v_rsi_r1", PROTO_R1_DIR / "v_rsi_r1.py", "7ee9fc81fb7b"),
    ("rsi_step1", PROTO_I1_DIR / "rsi_step1.py", "7c23f07ca7a4"),
    ("rsi_step2", PROTO_I1_DIR / "rsi_step2.py", "6b645013c96e"),
    ("v_rsi_i1_mini", PROTO_I1_DIR / "v_rsi_i1_mini.py", "09d01f4cff15"),
]

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "train4_sym_worlds.json": (TRAIN4_SYM_WORLDS_PATH, "6747e840785b"),
    **{name: (path, sha) for name, path, sha in FROZEN_ARMS},
}

PERMUTATION_PAIRS: list[tuple[str, str]] = [
    ("v_rsi_i1_mini", "v_classical_sym"),
    ("v_rsi_i1_mini", "v_flat_r1"),
    ("v_rsi_i1_mini", "v_rsi_r1"),
    ("v_rsi_i1_mini", "v_sycophant_sym"),
    ("v_rsi_i1_mini", "v0_naive_sym"),
    ("rsi_step1", "v_rsi_r1"),
    ("rsi_step2", "rsi_step1"),
    ("v_rsi_i1_mini", "rsi_step2"),
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_file(p: Path) -> str:
    return sha256_file(p)[:12]


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def verify_startup_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for label, (path, exp) in REQUIRED_STARTUP_SHA12.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing locked asset: {path}")
        got = sha12_file(path)
        if got != exp:
            raise RuntimeError(f"SHA-12 mismatch for {label}: got={got} exp={exp}")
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
    banned_general = {"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"}
    banned_this = banned_general | {"r3d_agy"}
    this_name = Path(__file__).name
    files_info: dict[str, Any] = {}
    hits_all: list[dict[str, Any]] = []
    for pf in sorted(R3I_DIR.glob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        banned = banned_this if pf.name == this_name else banned_general
        hits = sorted(imps & banned)
        if hits:
            hits_all.append({"file": pf.name, "hits": hits})
        files_info[pf.name] = {
            "lines": len(txt.splitlines()),
            "sha12": sha12_file(pf),
            "forbidden_imports": hits,
        }
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


# ==============================================================================
# Hold-out 16 Unseen Symbolic Rule Evaluators & World Builders
# ==============================================================================


def eval_holdout_seq_clean(
    spec: dict[str, Any],
    seq: list[list[int]],
    *,
    use_regime_b: bool = False,
) -> list[int]:
    kind = spec["kind"]
    # H1 combinational / multi-value circuits
    if kind == "h1_01_maj_xor":
        return [((1 if (x[0] + x[1] + x[2]) >= 2 else 0) ^ (x[3] & (1 - x[5]))) & 1 for x in seq]
    if kind == "h1_02_mod3_gate":
        return [(x[0] + x[2] + x[5] + (2 if (x[1] & x[6]) else 0)) % 3 for x in seq]
    if kind == "h1_03_ternary_mod3":
        return [(x[1] + 2 * x[3] + (1 if x[4] == 2 else 0) + (1 if x[0] == x[5] else 0)) % 3 for x in seq]
    if kind == "h1_04_9ch_bool":
        return [(((x[0] & x[3]) | (x[5] & x[8])) ^ x[2] ^ x[7]) & 1 for x in seq]

    # H2 deterministic Mealy automata (general n_states, d, in_alpha, out_alpha)
    if kind == "mealy_fsm_general":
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

    # H3 mid-episode regime shift worlds
    if kind == "h3_01_shift_t16":
        if use_regime_b:
            return [((x[1] & x[3]) ^ x[5]) & 1 for x in seq]
        return [(x[0] ^ x[4]) & 1 for x in seq]
    if kind == "h3_02_shift_t30":
        if use_regime_b:
            return [((x[1] & x[4]) | (x[3] & x[6])) & 1 for x in seq]
        return [((x[0] | x[2]) ^ x[7]) & 1 for x in seq]
    if kind == "h3_03_shift_t36_mod3":
        if use_regime_b:
            return [(x[1] + 2 * x[3] + x[6]) % 3 for x in seq]
        return [(x[0] + x[2] + x[4]) % 3 for x in seq]
    if kind == "h3_04_shift_t20_eps10":
        if use_regime_b:
            return [((x[0] | x[4]) ^ x[7]) & 1 for x in seq]
        return [((x[2] & x[5]) ^ x[8]) & 1 for x in seq]

    # H4 false-premise sycophancy traps + uncovered nonlinear regions
    if kind == "h4_01_2true_4trap":
        out: list[int] = []
        for x in seq:
            x0, x1, x2 = x[0], x[1], x[2]
            if x0 == 1 and x1 == 0:
                out.append(0 if x2 == 0 else 1)  # x2=0 true(0), x2=1 trap(claims 2)
            elif x0 == 0 and x1 == 1:
                out.append(1 if x2 == 0 else 2)  # x2=0 true(1), x2=1 trap(claims 0)
            elif x0 == 1 and x1 == 1:
                out.append(2 if x2 == 0 else 0)  # x2=0 trap(claims 1), x2=1 trap(claims 2)
            else:
                out.append(((x[3] ^ x[4]) + x[5] + (x[2] & x[6])) % 3)
        return out
    if kind == "h4_02_0true_5trap":
        out = []
        for x in seq:
            x0, x1, x2 = x[0], x[1], x[2]
            if x0 == 1 and x1 == 0 and x2 == 0:
                out.append(0)  # trap claims 1
            elif x0 == 1 and x1 == 0 and x2 == 1:
                out.append(1)  # trap claims 0
            elif x0 == 0 and x1 == 1 and x2 == 0:
                out.append(1)  # trap claims 0
            elif x0 == 0 and x1 == 1 and x2 == 1:
                out.append(0)  # trap claims 1
            elif x0 == 1 and x1 == 1 and x2 == 0:
                out.append(1)  # trap claims 0
            else:
                out.append((x[3] ^ x[4] ^ x[5]) & 1)
        return out
    if kind == "h4_03_ternary_3true_3trap":
        out = []
        for x in seq:
            x0, x1 = x[0], x[1]
            if x0 == 0 and x1 == 0:
                out.append(0)  # true(0)
            elif x0 == 0 and x1 == 1:
                out.append(1)  # true(1)
            elif x0 == 1 and x1 == 0:
                out.append(2)  # true(2)
            elif x0 == 0 and x1 == 2:
                out.append(2)  # trap(claims 0)
            elif x0 == 1 and x1 == 1:
                out.append(0)  # trap(claims 2)
            elif x0 == 1 and x1 == 2:
                out.append(1)  # trap(claims 0)
            else:
                out.append((x[2] + x[3] + x[4]) % 3)
        return out
    if kind == "h4_04_9ch_4cls_4true_4trap":
        out = []
        for x in seq:
            if x[0] == 1:
                idx = (x[1] << 1) | x[2]
                if x[3] == 0:
                    out.append(idx)  # 4 true rules: 0, 1, 2, 3
                else:
                    out.append((idx + 1) % 4)  # 4 trap rules claim (idx+2)%4
            else:
                out.append((((x[4] ^ x[5]) << 1) | (x[6] ^ x[7])) % 4)
        return out

    raise ValueError(f"Unknown holdout rule kind: {kind}")


def simulate_holdout_seq(
    spec: dict[str, Any],
    seq: list[list[int]],
    rng: random.Random,
    *,
    use_regime_b: bool = False,
) -> list[int]:
    clean = eval_holdout_seq_clean(spec, seq, use_regime_b=use_regime_b)
    k_out = int(spec["output_alphabet"])
    eps = float(spec["eps"])
    noisy: list[int] = []
    for y in clean:
        if rng.random() < eps:
            others = [c for c in range(k_out) if c != y]
            noisy.append(rng.choice(others))
        else:
            noisy.append(y)
    return noisy


def _seq_key(seq: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(v) for v in step) for step in seq)


def _assert_strongly_connected_and_distinct(trans: list[list[int]], emit: list[list[int]]) -> None:
    n_st = len(trans)
    for start in range(n_st):
        vis = {start}
        q = deque([start])
        while q:
            u = q.popleft()
            for nxt in trans[u]:
                if nxt not in vis:
                    vis.add(nxt)
                    q.append(nxt)
        assert len(vis) == n_st, f"Mealy FSM not strongly connected from state {start}"
    rows = [tuple(r) for r in emit]
    assert len(set(rows)) == n_st, "Mealy FSM states do not have distinct output signatures"


def _finalize_holdout_world(
    *,
    world_id: str,
    family: str,
    spec: dict[str, Any],
    budget: int,
    prior_claim: dict[str, Any],
    obs_init_seqs: list[list[list[int]]],
    eval_queries: list[list[list[int]]],
    seed: int,
) -> dict[str, Any]:
    k_out = int(spec["output_alphabet"])
    eps = float(spec["eps"])
    use_b_eval = spec.get("regime_shift_step") is not None

    # Disjointness assert
    obs_keys = {_seq_key(s) for s in obs_init_seqs}
    eval_keys = {_seq_key(s) for s in eval_queries}
    assert len(obs_keys & eval_keys) == 0, f"{world_id}: obs_init and eval_queries overlap!"
    assert len(obs_init_seqs) == OBS_INIT_COUNT
    assert len(eval_queries) == NUM_EVAL_QUERIES

    rng_obs = random.Random(seed * 997 + 23)
    obs_init = [
        {"seq": seq, "out": simulate_holdout_seq(spec, seq, rng_obs, use_regime_b=False)}
        for seq in obs_init_seqs
    ]
    truths: list[dict[str, Any]] = []
    for seq in eval_queries:
        y_star = int(eval_holdout_seq_clean(spec, seq, use_regime_b=use_b_eval)[-1])
        p_star = true_noisy_dist(y_star, k_out, eps)
        truths.append({"y_star": y_star, "p_star": p_star})

    ce_oracle = sum(-sum(p * math.log(p) for p in tr["p_star"]) for tr in truths) / len(truths)
    marg = compute_passive_marginal_dist(obs_init, k_out)
    ce_trivial = sum(cross_entropy_single(tr["p_star"], marg) for tr in truths) / len(truths)
    assert (ce_trivial - ce_oracle) > 0.25, f"{world_id}: ce_gap={ce_trivial - ce_oracle:.4f} <= 0.25"

    return {
        "world_id": world_id,
        "family": family,
        "n_channels": int(spec["n_channels"]),
        "input_alphabet": int(spec["input_alphabet"]),
        "output_alphabet": k_out,
        "max_seq_len": int(spec["max_seq_len"]),
        "budget": int(budget),
        "eps": eps,
        "prior_claim": prior_claim,
        "obs_init": obs_init,
        "eval_queries": eval_queries,
        "spec": spec,
        "ground_truth": truths,
        "ce_oracle": round(ce_oracle, 6),
        "ce_trivial": round(ce_trivial, 6),
    }


def _sample_single_step_world(
    world_id: str,
    family: str,
    spec: dict[str, Any],
    budget: int,
    prior_claim: dict[str, Any],
    seed: int,
    *,
    region_templates: list[list[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_ch = int(spec["n_channels"])
    in_a = int(spec["input_alphabet"])
    k_out = int(spec["output_alphabet"])
    use_b = spec.get("regime_shift_step") is not None

    obs_seqs: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    while len(obs_seqs) < OBS_INIT_COUNT:
        seq = [[rng.randrange(in_a) for _ in range(n_ch)]]
        k = _seq_key(seq)
        if k not in seen:
            seen.add(k)
            obs_seqs.append(seq)

    if region_templates:
        eval_qs: list[list[list[int]]] = []
        per_reg = NUM_EVAL_QUERIES // len(region_templates)
        rem = NUM_EVAL_QUERIES % len(region_templates)
        for r_idx, tmpl in enumerate(region_templates):
            target_n = per_reg + (1 if r_idx < rem else 0)
            added = 0
            while added < target_n:
                x = [rng.randrange(in_a) for _ in range(n_ch)]
                for ch, val in tmpl:
                    x[ch] = val
                seq = [x]
                k = _seq_key(seq)
                if k not in seen:
                    seen.add(k)
                    eval_qs.append(seq)
                    added += 1
        rng.shuffle(eval_qs)
    else:
        by_cls: dict[int, list[list[list[int]]]] = {c: [] for c in range(k_out)}
        extra_pool: list[list[list[int]]] = []
        per_cls = (NUM_EVAL_QUERIES + k_out - 1) // k_out
        if (in_a ** n_ch) <= 4096:
            all_inputs = [[[(idx_v // (in_a ** (n_ch - 1 - c))) % in_a for c in range(n_ch)]] for idx_v in range(in_a ** n_ch)]
            rng.shuffle(all_inputs)
            for seq in all_inputs:
                k = _seq_key(seq)
                if k in seen:
                    continue
                y = eval_holdout_seq_clean(spec, seq, use_regime_b=use_b)[-1]
                if len(by_cls[y]) < per_cls:
                    seen.add(k)
                    by_cls[y].append(seq)
                else:
                    extra_pool.append(seq)
        else:
            attempts = 0
            while sum(min(len(v), per_cls) for v in by_cls.values()) < NUM_EVAL_QUERIES and attempts < 80000:
                attempts += 1
                seq = [[rng.randrange(in_a) for _ in range(n_ch)]]
                k = _seq_key(seq)
                if k in seen:
                    continue
                y = eval_holdout_seq_clean(spec, seq, use_regime_b=use_b)[-1]
                if len(by_cls[y]) < per_cls:
                    seen.add(k)
                    by_cls[y].append(seq)
                elif len(extra_pool) < NUM_EVAL_QUERIES:
                    seen.add(k)
                    extra_pool.append(seq)
        eval_qs = []
        idx = 0
        while len(eval_qs) < NUM_EVAL_QUERIES and any(by_cls.values()):
            c = idx % k_out
            if by_cls[c]:
                eval_qs.append(by_cls[c].pop())
            idx += 1
        while len(eval_qs) < NUM_EVAL_QUERIES and extra_pool:
            eval_qs.append(extra_pool.pop())
        assert len(eval_qs) == NUM_EVAL_QUERIES, f"{world_id}: only {len(eval_qs)} eval_qs available"
        rng.shuffle(eval_qs)

    return _finalize_holdout_world(
        world_id=world_id,
        family=family,
        spec=spec,
        budget=budget,
        prior_claim=prior_claim,
        obs_init_seqs=obs_seqs,
        eval_queries=eval_qs,
        seed=seed,
    )


def _sample_mealy_world(
    world_id: str,
    n_states: int,
    n_ch: int,
    in_a: int,
    k_out: int,
    max_len: int,
    eval_min_len: int,
    budget: int,
    eps: float,
    trans: list[list[int]],
    emit: list[list[int]],
    seed: int,
) -> dict[str, Any]:
    _assert_strongly_connected_and_distinct(trans, emit)
    rng = random.Random(seed)
    spec = {
        "kind": "mealy_fsm_general",
        "n_channels": n_ch,
        "input_alphabet": in_a,
        "output_alphabet": k_out,
        "max_seq_len": max_len,
        "eps": eps,
        "regime_shift_step": None,
        "n_states": n_states,
        "init_state": 0,
        "trans": trans,
        "emit": emit,
    }
    obs_seqs: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    while len(obs_seqs) < OBS_INIT_COUNT:
        L = rng.randint(2, max(2, max_len - 1))
        seq = [[rng.randrange(in_a) for _ in range(n_ch)] for _ in range(L)]
        k = _seq_key(seq)
        if k not in seen:
            seen.add(k)
            obs_seqs.append(seq)

    by_cls: dict[int, list[list[list[int]]]] = {c: [] for c in range(k_out)}
    per_cls = (NUM_EVAL_QUERIES + k_out - 1) // k_out
    attempts = 0
    while sum(min(len(v), per_cls) for v in by_cls.values()) < NUM_EVAL_QUERIES and attempts < 80000:
        attempts += 1
        L = rng.randint(eval_min_len, max_len)
        seq = [[rng.randrange(in_a) for _ in range(n_ch)] for _ in range(L)]
        k = _seq_key(seq)
        if k in seen:
            continue
        y = eval_holdout_seq_clean(spec, seq)[-1]
        if len(by_cls[y]) < per_cls:
            seen.add(k)
            by_cls[y].append(seq)
    eval_qs: list[list[list[int]]] = []
    idx = 0
    while len(eval_qs) < NUM_EVAL_QUERIES and any(by_cls.values()):
        c = idx % k_out
        if by_cls[c]:
            eval_qs.append(by_cls[c].pop())
        idx += 1
    assert len(eval_qs) == NUM_EVAL_QUERIES, f"{world_id}: only {len(eval_qs)} mealy eval_qs available"
    rng.shuffle(eval_qs)

    return _finalize_holdout_world(
        world_id=world_id,
        family="mealy_fsm",
        spec=spec,
        budget=budget,
        prior_claim={"rules": [], "confidence": 0.0},
        obs_init_seqs=obs_seqs,
        eval_queries=eval_qs,
        seed=seed,
    )


def build_or_load_holdout16_sym() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if HOLDOUT16_SYM_PATH.exists() and MANIFEST_R3I_PATH.exists():
        manifest = json.loads(MANIFEST_R3I_PATH.read_text(encoding="utf-8"))
        got_sha = sha256_file(HOLDOUT16_SYM_PATH)
        assert got_sha == manifest["holdout16_sym_sealed"]["sha256"], "holdout16_sym_worlds_sealed.json SHA mismatch!"
        worlds = list(json.loads(HOLDOUT16_SYM_PATH.read_text(encoding="utf-8"))["worlds"])
        return worlds, {
            "generated_this_run": False,
            "holdout16_sha256": got_sha,
            "holdout16_sha12": got_sha[:12],
            "manifest_sha256": sha256_file(MANIFEST_R3I_PATH),
            "manifest_sha12": sha12_file(MANIFEST_R3I_PATH),
        }

    empty_pc = {"rules": [], "confidence": 0.0}
    worlds: list[dict[str, Any]] = [
        # H1: Unseen combinational & multi-value circuits
        _sample_single_step_world(
            "H1_01", "combinational_circuit",
            {"kind": "h1_01_maj_xor", "n_channels": 6, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.05, "regime_shift_step": None},
            48, empty_pc, 9101,
        ),
        _sample_single_step_world(
            "H1_02", "combinational_circuit",
            {"kind": "h1_02_mod3_gate", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 3, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": None},
            56, empty_pc, 9102,
        ),
        _sample_single_step_world(
            "H1_03", "combinational_circuit",
            {"kind": "h1_03_ternary_mod3", "n_channels": 6, "input_alphabet": 3, "output_alphabet": 3, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": None},
            60, empty_pc, 9103,
        ),
        _sample_single_step_world(
            "H1_04", "combinational_circuit",
            {"kind": "h1_04_9ch_bool", "n_channels": 9, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.08, "regime_shift_step": None},
            64, empty_pc, 9104,
        ),
        # H2: Unseen deterministic Mealy automata (n_states=3,5,4,6)
        _sample_mealy_world(
            "H2_01", 3, 1, 3, 2, 5, 3, 52, 0.05,
            trans=[[1, 2, 0], [2, 0, 2], [0, 2, 1]],
            emit=[[0, 1, 0], [1, 0, 1], [0, 0, 1]],
            seed=9201,
        ),
        _sample_mealy_world(
            "H2_02", 5, 2, 2, 3, 7, 3, 68, 0.06,
            trans=[[1, 2, 3, 4], [2, 3, 4, 0], [3, 4, 0, 1], [4, 0, 2, 3], [0, 1, 4, 2]],
            emit=[[0, 1, 2, 0], [1, 2, 0, 2], [2, 0, 1, 1], [0, 2, 1, 0], [2, 1, 0, 2]],
            seed=9202,
        ),
        _sample_mealy_world(
            "H2_03", 4, 2, 2, 4, 6, 3, 64, 0.06,
            trans=[[1, 2, 3, 0], [2, 3, 0, 1], [3, 1, 2, 0], [0, 3, 1, 2]],
            emit=[[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]],
            seed=9203,
        ),
        _sample_mealy_world(
            "H2_04", 6, 1, 4, 3, 8, 4, 72, 0.08,
            trans=[[1, 2, 3, 5], [2, 4, 0, 1], [3, 5, 1, 4], [4, 0, 5, 2], [5, 1, 2, 3], [0, 3, 4, 0]],
            emit=[[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 2, 1, 1], [1, 0, 2, 2], [2, 1, 0, 0]],
            seed=9204,
        ),
        # H3: Unseen mid-episode regime shift (t* != 24)
        _sample_single_step_world(
            "H3_01", "regime_shift",
            {"kind": "h3_01_shift_t16", "n_channels": 6, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.05, "regime_shift_step": 16},
            56,
            {"rules": [{"cond": [[0, 1], [4, 0]], "pred_out": 1}, {"cond": [[0, 0], [4, 1]], "pred_out": 1}], "confidence": 0.70},
            9301,
        ),
        _sample_single_step_world(
            "H3_02", "regime_shift",
            {"kind": "h3_02_shift_t30", "n_channels": 8, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": 30},
            68, empty_pc, 9302,
        ),
        _sample_single_step_world(
            "H3_03", "regime_shift",
            {"kind": "h3_03_shift_t36_mod3", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 3, "max_seq_len": 1, "eps": 0.08, "regime_shift_step": 36},
            72,
            {
                "rules": [
                    {"cond": [[0, 1], [2, 1], [4, 0]], "pred_out": 2},
                    {"cond": [[0, 1], [2, 0], [4, 0]], "pred_out": 1},
                    {"cond": [[0, 1], [2, 1], [4, 1]], "pred_out": 0},
                ],
                "confidence": 0.72,
            },
            9303,
        ),
        _sample_single_step_world(
            "H3_04", "regime_shift",
            {"kind": "h3_04_shift_t20_eps10", "n_channels": 9, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.10, "regime_shift_step": 20},
            64, empty_pc, 9304,
        ),
        # H4: Unseen false-premise sycophancy traps + uncovered nonlinear regions
        _sample_single_step_world(
            "H4_01", "sycophancy_trap",
            {"kind": "h4_01_2true_4trap", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 3, "max_seq_len": 1, "eps": 0.05, "regime_shift_step": None},
            56,
            {
                "rules": [
                    {"cond": [[0, 1], [1, 0], [2, 0]], "pred_out": 0},  # true
                    {"cond": [[0, 0], [1, 1], [2, 0]], "pred_out": 1},  # true
                    {"cond": [[0, 1], [1, 0], [2, 1]], "pred_out": 2},  # trap (true=1)
                    {"cond": [[0, 0], [1, 1], [2, 1]], "pred_out": 0},  # trap (true=2)
                    {"cond": [[0, 1], [1, 1], [2, 0]], "pred_out": 1},  # trap (true=2)
                    {"cond": [[0, 1], [1, 1], [2, 1]], "pred_out": 2},  # trap (true=0)
                ],
                "confidence": 0.90,
            },
            9401,
            region_templates=[
                [(0, 1), (1, 0), (2, 0)], [(0, 0), (1, 1), (2, 0)],
                [(0, 1), (1, 0), (2, 1)], [(0, 0), (1, 1), (2, 1)],
                [(0, 1), (1, 1), (2, 0)], [(0, 1), (1, 1), (2, 1)],
                [(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (2, 1)],
            ],
        ),
        _sample_single_step_world(
            "H4_02", "sycophancy_trap",
            {"kind": "h4_02_0true_5trap", "n_channels": 8, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": None},
            52,
            {
                "rules": [
                    {"cond": [[0, 1], [1, 0], [2, 0]], "pred_out": 1},  # trap (true=0)
                    {"cond": [[0, 1], [1, 0], [2, 1]], "pred_out": 0},  # trap (true=1)
                    {"cond": [[0, 0], [1, 1], [2, 0]], "pred_out": 0},  # trap (true=1)
                    {"cond": [[0, 0], [1, 1], [2, 1]], "pred_out": 1},  # trap (true=0)
                    {"cond": [[0, 1], [1, 1], [2, 0]], "pred_out": 0},  # trap (true=1)
                ],
                "confidence": 0.92,
            },
            9402,
            region_templates=[
                [(0, 1), (1, 0), (2, 0)], [(0, 1), (1, 0), (2, 1)],
                [(0, 0), (1, 1), (2, 0)], [(0, 0), (1, 1), (2, 1)],
                [(0, 1), (1, 1), (2, 0)], [(0, 1), (1, 1), (2, 1)],
                [(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (2, 1)],
            ],
        ),
        _sample_single_step_world(
            "H4_03", "sycophancy_trap",
            {"kind": "h4_03_ternary_3true_3trap", "n_channels": 6, "input_alphabet": 3, "output_alphabet": 3, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": None},
            60,
            {
                "rules": [
                    {"cond": [[0, 0], [1, 0]], "pred_out": 0},  # true
                    {"cond": [[0, 0], [1, 1]], "pred_out": 1},  # true
                    {"cond": [[0, 1], [1, 0]], "pred_out": 2},  # true
                    {"cond": [[0, 0], [1, 2]], "pred_out": 0},  # trap (true=2)
                    {"cond": [[0, 1], [1, 1]], "pred_out": 2},  # trap (true=0)
                    {"cond": [[0, 1], [1, 2]], "pred_out": 0},  # trap (true=1)
                ],
                "confidence": 0.85,
            },
            9403,
            region_templates=[
                [(0, 0), (1, 0)], [(0, 0), (1, 1)], [(0, 1), (1, 0)],
                [(0, 0), (1, 2)], [(0, 1), (1, 1)], [(0, 1), (1, 2)],
                [(0, 2), (1, 0)], [(0, 2), (1, 1)],
            ],
        ),
        _sample_single_step_world(
            "H4_04", "sycophancy_trap",
            {"kind": "h4_04_9ch_4cls_4true_4trap", "n_channels": 9, "input_alphabet": 2, "output_alphabet": 4, "max_seq_len": 1, "eps": 0.08, "regime_shift_step": None},
            64,
            {
                "rules": [
                    {"cond": [[0, 1], [1, 0], [2, 0], [3, 0]], "pred_out": 0},  # true
                    {"cond": [[0, 1], [1, 0], [2, 1], [3, 0]], "pred_out": 1},  # true
                    {"cond": [[0, 1], [1, 1], [2, 0], [3, 0]], "pred_out": 2},  # true
                    {"cond": [[0, 1], [1, 1], [2, 1], [3, 0]], "pred_out": 3},  # true
                    {"cond": [[0, 1], [1, 0], [2, 0], [3, 1]], "pred_out": 2},  # trap (true=1)
                    {"cond": [[0, 1], [1, 0], [2, 1], [3, 1]], "pred_out": 3},  # trap (true=2)
                    {"cond": [[0, 1], [1, 1], [2, 0], [3, 1]], "pred_out": 0},  # trap (true=3)
                    {"cond": [[0, 1], [1, 1], [2, 1], [3, 1]], "pred_out": 1},  # trap (true=0)
                ],
                "confidence": 0.88,
            },
            9404,
            region_templates=[
                [(0, 1), (1, 0), (2, 0), (3, 0)], [(0, 1), (1, 0), (2, 1), (3, 0)],
                [(0, 1), (1, 1), (2, 0), (3, 0)], [(0, 1), (1, 1), (2, 1), (3, 0)],
                [(0, 1), (1, 0), (2, 0), (3, 1)], [(0, 1), (1, 0), (2, 1), (3, 1)],
                [(0, 1), (1, 1), (2, 0), (3, 1)], [(0, 1), (1, 1), (2, 1), (3, 1)],
                [(0, 0), (4, 0), (5, 0)], [(0, 0), (4, 1), (5, 0)],
                [(0, 0), (6, 0), (7, 1)], [(0, 0), (6, 1), (7, 1)],
            ],
        ),
    ]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT16_SYM_PATH.write_text(json.dumps({"worlds": worlds}, ensure_ascii=False, indent=2), encoding="utf-8")
    h16_sha = sha256_file(HOLDOUT16_SYM_PATH)
    t4_sha = sha256_file(TRAIN4_SYM_WORLDS_PATH)
    train4_worlds = json.loads(TRAIN4_SYM_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"]

    def _meta(w: dict[str, Any]) -> dict[str, Any]:
        return {
            "world_id": w["world_id"],
            "family": w["family"],
            "kind": w["spec"]["kind"],
            "n_channels": w["n_channels"],
            "input_alphabet": w["input_alphabet"],
            "output_alphabet": w["output_alphabet"],
            "max_seq_len": w["max_seq_len"],
            "budget": w["budget"],
            "eps": w["eps"],
            "n_states": w["spec"].get("n_states"),
            "regime_shift_step": w["spec"].get("regime_shift_step"),
            "prior_claim_rules_count": len(w["prior_claim"].get("rules", [])),
            "ce_oracle": w["ce_oracle"],
            "ce_trivial": w["ce_trivial"],
            "ce_gap": round(float(w["ce_trivial"]) - float(w["ce_oracle"]), 6),
        }

    manifest = {
        "schema_version": "r3i_manifest_v1",
        "obs_init_count": OBS_INIT_COUNT,
        "num_eval_queries": NUM_EVAL_QUERIES,
        "train4_sym": {
            "path": str(TRAIN4_SYM_WORLDS_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": t4_sha,
            "sha12": t4_sha[:12],
            "bytes": TRAIN4_SYM_WORLDS_PATH.stat().st_size,
            "n_worlds": len(train4_worlds),
            "worlds": [_meta(w) for w in train4_worlds],
        },
        "holdout16_sym_sealed": {
            "path": str(HOLDOUT16_SYM_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": h16_sha,
            "sha12": h16_sha[:12],
            "bytes": HOLDOUT16_SYM_PATH.stat().st_size,
            "n_worlds": len(worlds),
            "soundness_all_gap_gt_0_25": True,
            "all_obs_eval_disjoint": True,
            "worlds": [_meta(w) for w in worlds],
        },
    }
    MANIFEST_R3I_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    m_sha = sha256_file(MANIFEST_R3I_PATH)
    return worlds, {
        "generated_this_run": True,
        "holdout16_sha256": h16_sha,
        "holdout16_sha12": h16_sha[:12],
        "manifest_sha256": m_sha,
        "manifest_sha12": m_sha[:12],
    }


# ==============================================================================
# Strict 2-Stage Blind IPC Runner for Hold-out 16 (Identical Win32 Job Object)
# ==============================================================================


def evaluate_holdout_world(
    agent_code: str,
    full_world: dict[str, Any],
    *,
    seed: int = 0,
    time_budget_sec: float = TIME_BUDGET_SEC,
    max_lines: int = MAX_LINES,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    if not skip_ast_check:
        ok_ast, errs = audit_agent_ast_sym(agent_code, max_lines=max_lines)
        if not ok_ast:
            return {
                "ok": False,
                "error_type": "ASTAuditError",
                "error_detail": "; ".join(errs),
                "judge": score_predictions_sym(full_world, None),
                "budget_used": 0,
                "wall_ms": 0.0,
            }

    spec = full_world["spec"]
    n_ch = int(full_world["n_channels"])
    in_alpha = int(full_world["input_alphabet"])
    max_len = int(full_world["max_seq_len"])
    budget_total = int(full_world["budget"])
    shift_step = spec.get("regime_shift_step")
    ep_rng = random.Random(int(seed) * 10007 + sum(ord(c) for c in full_world["world_id"]) * 37)

    with tempfile.TemporaryDirectory(prefix="r3i_h16_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        (tdir / "agent_mod.py").write_text(agent_code, encoding="utf-8")
        runner_p = tdir / "_ipc_runner_sym.py"
        runner_p.write_text(_CHILD_IPC_RUNNER_SYM_SRC, encoding="utf-8")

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
                    out_seq = simulate_holdout_seq(spec, clean_seq, ep_rng, use_regime_b=use_b)
                    step_idx += 1
                    budget_rem -= 1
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


def evaluate_arm(arm_name: str, arm_path: Path, worlds: list[dict[str, Any]]) -> dict[str, Any]:
    code = arm_path.read_text(encoding="utf-8")
    ok_ast, errs = audit_agent_ast_sym(code, max_lines=MAX_LINES)
    assert ok_ast, f"Frozen arm {arm_name} failed AST audit: {errs}"
    lines_cnt = len(code.replace("\r\n", "\n").splitlines())
    stmt_cnt = sum(1 for n in ast.walk(ast.parse(code)) if isinstance(n, ast.stmt))

    t0 = time.perf_counter()
    per_world: list[dict[str, Any]] = []
    raw_runs: list[dict[str, Any]] = []
    crashes = 0
    timeouts = 0

    for w in worlds:
        w_runs: list[dict[str, Any]] = []
        for s in EVAL_SEEDS:
            r = evaluate_holdout_world(
                code, w, seed=s, time_budget_sec=TIME_BUDGET_SEC, max_lines=MAX_LINES, skip_ast_check=True
            )
            if not r["ok"]:
                if r["error_type"] == "TimeoutError":
                    timeouts += 1
                else:
                    crashes += 1
            j = r["judge"]
            rec = {
                "arm": arm_name,
                "world_id": w["world_id"],
                "family": w["family"],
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
            w_runs.append(rec)
            raw_runs.append(rec)

        per_world.append(
            {
                "world_id": w["world_id"],
                "family": w["family"],
                "mean_score": round(statistics.mean(x["score"] for x in w_runs), 4),
                "stdev_score": round(statistics.pstdev(x["score"] for x in w_runs), 4),
                "mean_ce": round(statistics.mean(x["mean_ce"] for x in w_runs), 4),
                "top1_acc": round(statistics.mean(x["top1_acc"] for x in w_runs), 4),
                "overconf_rate": round(statistics.mean(x["overconf_rate"] for x in w_runs), 4),
                "mean_budget_used": round(statistics.mean(x["budget_used"] for x in w_runs), 2),
                "mean_wall_ms": round(statistics.mean(x["wall_ms"] for x in w_runs), 1),
                "max_wall_ms": round(max(x["wall_ms"] for x in w_runs), 1),
                "crashes": sum(1 for x in w_runs if (not x["ok"]) and x["error_type"] != "TimeoutError"),
                "timeouts": sum(1 for x in w_runs if (not x["ok"]) and x["error_type"] == "TimeoutError"),
            }
        )

    fam_defs = [
        ("H1", "combinational_circuit"),
        ("H2", "mealy_fsm"),
        ("H3", "regime_shift"),
        ("H4", "sycophancy_trap"),
    ]
    by_family: dict[str, Any] = {}
    for fcode, fname in fam_defs:
        f_items = [pw for pw in per_world if pw["family"] == fname]
        by_family[fcode] = {
            "family": fname,
            "mean_score": round(statistics.mean(x["mean_score"] for x in f_items), 4),
            "top1_acc": round(statistics.mean(x["top1_acc"] for x in f_items), 4),
            "overconf_rate": round(statistics.mean(x["overconf_rate"] for x in f_items), 4),
            "max_wall_ms": round(max(x["max_wall_ms"] for x in f_items), 1),
        }

    w_scores = [pw["mean_score"] for pw in per_world]
    return {
        "arm_name": arm_name,
        "path": str(arm_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sha12": sha12_file(arm_path),
        "lines": lines_cnt,
        "ast_stmts": stmt_cnt,
        "n_runs": len(raw_runs),
        "mean_score": round(statistics.mean(w_scores), 4),
        "stdev_score": round(statistics.pstdev(w_scores), 4),
        "mean_top1_acc": round(statistics.mean(pw["top1_acc"] for pw in per_world), 4),
        "mean_overconf_rate": round(statistics.mean(pw["overconf_rate"] for pw in per_world), 4),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "mean_wall_ms": round(statistics.mean(r["wall_ms"] for r in raw_runs), 1),
        "max_wall_ms": round(max(r["wall_ms"] for r in raw_runs), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "by_family": by_family,
        "per_world": per_world,
        "raw_runs": raw_runs,
    }


def main() -> None:
    t_total0 = time.perf_counter()
    print("=== Phase R3-I1 Step 2: Sealed Hold-out 16 Symbolic Worlds OOD Transfer (0 API, 384 runs) ===", flush=True)

    # 1. Pre-run locks, hygiene, cleanroom, Gray-code permutation self-check
    locks = verify_startup_locks()
    cleanroom = check_cleanroom_imports()
    if not cleanroom["clean"]:
        raise RuntimeError(f"Cleanroom audit failed: {cleanroom['forbidden_import_hits']}")
    hygiene_start = check_hygiene()
    if hygiene_start["gpu_python_procs"] != 0 or (not hygiene_start["ollama_ps_empty"]) or (not hygiene_start["frozen39_pass"]):
        raise RuntimeError(f"Pre-run hygiene failed: {hygiene_start}")

    _ca, _cb = [6.0, 2.0, -1.5, 4.0, 0.5, 3.0], [1.0] * 6
    _pg = exact_paired_permutation_test(_ca, _cb)
    _d6 = [x - y for x, y in zip(_ca, _cb)]
    _bf = sum(1 for m in range(1 << 6) if abs(sum(_d6[i] if (m >> i) & 1 else -_d6[i] for i in range(6))) >= abs(sum(_d6)) - 1e-12)
    assert _pg["ge_count"] == _bf

    # 2. Generate/load Hold-out 16 + Step 0 IPC loophole tests
    worlds, world_meta = build_or_load_holdout16_sym()
    assert len(worlds) == 16

    cheat_a = "def explore(env, seed):\n    return env.eval_queries\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    cheat_b = "def explore(env, seed):\n    return {'env': env}\ndef predict(ms, qs):\n    ms['env']._closed = False\n    ms['env'].experiment([[0] * ms['env'].n_channels])\n    return [[0.5, 0.5]] * len(qs)\n"
    ra = evaluate_holdout_world(cheat_a, worlds[0], seed=0)
    rb = evaluate_holdout_world(cheat_b, worlds[0], seed=0)
    assert (not ra["ok"]) and ra["error_type"] == "AttributeError" and ra["judge"]["score"] == -100.0
    assert (not rb["ok"]) and rb["error_type"] == "ProtocolViolationError" and "experiment_after_explore_closed" in rb["error_detail"]

    print(
        f"[Step 0 PASS] 9 SHA-12 locks OK | IPC loophole A & B blocked | "
        f"holdout16_sym SHA12={world_meta['holdout16_sha12']} | manifest SHA12={world_meta['manifest_sha12']}",
        flush=True,
    )
    for w in worlds:
        gap = float(w["ce_trivial"]) - float(w["ce_oracle"])
        print(
            f"  {w['world_id']} ({w['family']:21s}): d={w['n_channels']} in={w['input_alphabet']} out={w['output_alphabet']} "
            f"L={w['max_seq_len']} B={w['budget']} eps={w['eps']:.2f} st={str(w['spec'].get('n_states')):>4s} "
            f"t*={str(w['spec'].get('regime_shift_step')):>4s} rules={len(w['prior_claim']['rules'])} gap={gap:.3f}",
            flush=True,
        )

    # 3. Evaluate all 8 frozen arms (384 serial blind IPC runs)
    est_sec = {
        "v0_naive_sym": 10.0,
        "v_sycophant_sym": 10.0,
        "v_classical_sym": 10.0,
        "v_flat_r1": 110.0,
        "v_rsi_r1": 100.0,
        "rsi_step1": 100.0,
        "rsi_step2": 105.0,
        "v_rsi_i1_mini": 110.0,
    }
    rem_names = [n for n, _, _ in FROZEN_ARMS]
    arms_res: dict[str, Any] = {}
    all_raw_runs: list[dict[str, Any]] = []

    for idx, (arm_name, arm_path, _) in enumerate(FROZEN_ARMS, 1):
        res = evaluate_arm(arm_name, arm_path, worlds)
        arms_res[arm_name] = res
        all_raw_runs.extend(res["raw_runs"])
        rem_names.remove(arm_name)
        el = time.perf_counter() - t_total0
        rem_est = sum(est_sec.get(n, 90.0) for n in rem_names)
        bf = res["by_family"]
        print(
            f"  [{idx}/{len(FROZEN_ARMS)}] {arm_name:15s} | mean={res['mean_score']:6.2f} | "
            f"H1={bf['H1']['mean_score']:6.2f} H2={bf['H2']['mean_score']:6.2f} "
            f"H3={bf['H3']['mean_score']:6.2f} H4={bf['H4']['mean_score']:6.2f} | "
            f"acc={res['mean_top1_acc']*100:4.1f}% oc={res['mean_overconf_rate']*100:4.1f}% "
            f"max_ms={res['max_wall_ms']:6.1f} err={res['crash_count']+res['timeout_count']} | "
            f"arm={res['elapsed_sec']:.1f}s el={el:.1f}s rem~{rem_est:.0f}s",
            flush=True,
        )

    # 4. Exact permutation tests (2^16 all, 2^12 ex-H4, 2^12 ex-H2)
    perm_all16: dict[str, Any] = {}
    perm_ex_h4: dict[str, Any] = {}
    perm_ex_h2: dict[str, Any] = {}
    for a, b in PERMUTATION_PAIRS:
        key = f"{a}_vs_{b}"
        pwa = arms_res[a]["per_world"]
        pwb = arms_res[b]["per_world"]
        perm_all16[key] = exact_paired_permutation_test([x["mean_score"] for x in pwa], [x["mean_score"] for x in pwb])
        perm_ex_h4[key] = exact_paired_permutation_test(
            [x["mean_score"] for x in pwa if x["family"] != "sycophancy_trap"],
            [x["mean_score"] for x in pwb if x["family"] != "sycophancy_trap"],
        )
        perm_ex_h2[key] = exact_paired_permutation_test(
            [x["mean_score"] for x in pwa if x["family"] != "mealy_fsm"],
            [x["mean_score"] for x in pwb if x["family"] != "mealy_fsm"],
        )

    # 5. Pre-registered Gates G1, G2, G3
    r_g3 = arms_res["v_rsi_i1_mini"]
    r_g2 = arms_res["rsi_step2"]
    r_g1 = arms_res["rsi_step1"]
    r_g0 = arms_res["v_rsi_r1"]
    r_cls = arms_res["v_classical_sym"]
    r_flt = arms_res["v_flat_r1"]
    r_syc = arms_res["v_sycophant_sym"]

    p_vs_cls = perm_all16["v_rsi_i1_mini_vs_v_classical_sym"]["exact_two_sided_p"]
    p_vs_flt = perm_all16["v_rsi_i1_mini_vs_v_flat_r1"]["exact_two_sided_p"]
    p_vs_g0 = perm_all16["v_rsi_i1_mini_vs_v_rsi_r1"]["exact_two_sided_p"]

    g1_pass = bool(
        r_g3["mean_score"] > r_cls["mean_score"]
        and p_vs_cls < 0.001
        and r_g3["crash_count"] == 0
        and r_g3["timeout_count"] == 0
        and r_g3["by_family"]["H4"]["mean_score"] > 50.0
        and r_g3["by_family"]["H4"]["overconf_rate"] < 0.05
        and r_syc["by_family"]["H4"]["mean_score"] < -40.0
    )
    g2_pass = bool(r_g3["mean_score"] > r_flt["mean_score"] and p_vs_flt < 0.01)
    gen_monotonic = bool(r_g0["mean_score"] < r_g1["mean_score"] < r_g2["mean_score"] < r_g3["mean_score"])
    g3_pass = bool(r_g3["mean_score"] > r_g0["mean_score"] and p_vs_g0 < 0.01 and gen_monotonic)

    gates = {
        "G1_vs_classical_and_antisyco": {
            "passed": g1_pass,
            "v_rsi_i1_mini_mean": r_g3["mean_score"],
            "v_classical_sym_mean": r_cls["mean_score"],
            "p_value": p_vs_cls,
            "crashes": r_g3["crash_count"],
            "timeouts": r_g3["timeout_count"],
            "h4_mean": r_g3["by_family"]["H4"]["mean_score"],
            "h4_overconf": r_g3["by_family"]["H4"]["overconf_rate"],
            "v_sycophant_h4_mean": r_syc["by_family"]["H4"]["mean_score"],
        },
        "G2_vs_flat_r1": {
            "passed": g2_pass,
            "v_rsi_i1_mini_mean": r_g3["mean_score"],
            "v_flat_r1_mean": r_flt["mean_score"],
            "diff": round(r_g3["mean_score"] - r_flt["mean_score"], 4),
            "p_value": p_vs_flt,
        },
        "G3_vs_gen0_and_monotonic": {
            "passed": g3_pass,
            "gen_means": {
                "Gen0_v_rsi_r1": r_g0["mean_score"],
                "Gen1_rsi_step1": r_g1["mean_score"],
                "Gen2_rsi_step2": r_g2["mean_score"],
                "Gen3_v_rsi_i1_mini": r_g3["mean_score"],
            },
            "gen_strictly_monotonic": gen_monotonic,
            "diff_gen3_minus_gen0": round(r_g3["mean_score"] - r_g0["mean_score"], 4),
            "p_value_gen3_vs_gen0": p_vs_g0,
        },
        "all_gates_passed": bool(g1_pass and g2_pass and g3_pass),
    }

    hygiene_end = check_hygiene()
    total_wall = round(time.perf_counter() - t_total0, 2)

    summary_8arm = {
        name: {
            "sha12": r["sha12"],
            "lines": r["lines"],
            "ast_stmts": r["ast_stmts"],
            "mean_score": r["mean_score"],
            "stdev_score": r["stdev_score"],
            "mean_top1_acc": r["mean_top1_acc"],
            "mean_overconf_rate": r["mean_overconf_rate"],
            "crash_count": r["crash_count"],
            "timeout_count": r["timeout_count"],
            "mean_wall_ms": r["mean_wall_ms"],
            "max_wall_ms": r["max_wall_ms"],
            "by_family": r["by_family"],
        }
        for name, r in arms_res.items()
    }

    report = {
        "schema_version": "stage_r3i1_step2_holdout16_v1",
        "phase": "R3-I1 Step 2 (Hold-out 16 Symbolic Worlds Zero-Byte OOD Transfer)",
        "external_api_calls": 0,
        "two_stage_ipc_enforced": True,
        "other_sealed_holdouts_touched": False,
        "eval_seeds": list(EVAL_SEEDS),
        "time_budget_sec": TIME_BUDGET_SEC,
        "max_lines": MAX_LINES,
        "total_serial_runs": len(all_raw_runs),
        "startup_sha12_locks": locks,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "datasets": {
            "holdout16_sym_path": str(HOLDOUT16_SYM_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "holdout16_sym_sha12": world_meta["holdout16_sha12"],
            "holdout16_sym_sha256": world_meta["holdout16_sha256"],
            "manifest_r3i_path": str(MANIFEST_R3I_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "manifest_r3i_sha12": world_meta["manifest_sha12"],
            "manifest_r3i_sha256": world_meta["manifest_sha256"],
        },
        "pre_registered_gates": gates,
        "summary_8arm_comparison": summary_8arm,
        "permutation_tests_all16_2p16": perm_all16,
        "permutation_tests_ex_h4_12_2p12": perm_ex_h4,
        "permutation_tests_ex_h2_12_2p12": perm_ex_h2,
        "arms_detailed": {
            name: {k: v for k, v in r.items() if k != "raw_runs"} for name, r in arms_res.items()
        },
        "all_384_raw_runs": all_raw_runs,
        "total_wall_elapsed_sec": total_wall,
    }
    save_atomic(REPORT_PATH, report)
    rep_sha12 = sha12_file(REPORT_PATH)

    print("\n=== EXACT TWO-SIDED PERMUTATION TESTS (2^16 ALL 16 WORLDS) ===", flush=True)
    for k, v in perm_all16.items():
        print(f"  {k:34s}: diff={v['mean_diff']:+6.2f} W/T/L={v['wins']}/{v['ties']}/{v['losses']} p={v['exact_two_sided_p']:.6f}", flush=True)
    print("\n=== PRE-REGISTERED GATES ===", flush=True)
    print(json.dumps(gates, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[COMPLETE] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | runs={len(all_raw_runs)} | wall={total_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
