"""Phase R3-I2 Step 1: Diversified Train 8 x Generic Non-Collapse Guard x Execution-Trace Pareto RSI (`r3i_proto_i2_train8.py`).

- Deterministically freezes `r3i_symbolic/data/train8_sym_worlds.json` (4 inherited from train4 + 4 new worlds:
  T1_02 stationary learnable circuit, T2_02 3-state ternary Mealy, T3_02 shift t*=18 no-claim, T4_02 1-true/4-trap).
- Starting champion: frozen `v_rsi_r1.py` (SHA-12: `7ee9fc81fb7b`), compared against reference baselines
  `v0_naive_sym`, `v_sycophant_sym`, `v_classical_sym`, `v_flat_r1` on Train 8 x 3 seeds = 24 blind IPC runs/eval.
- Strict 2-Stage Win32 Job Object + JSON-Lines blind IPC + symmetric generic execution-trace feedback across E1..E8.
- Champion promotion requires ALL 4 gates:
  1. Pure-stdlib AST audit (`<= 2000` lines, `explore`/`predict`, `explore_has_eval_queries == False`).
  2. Zero crashes and zero timeouts across all 24 runs.
  3. AST-statement MDL gate on 8-world mean (`1.00 + 0.05*(dS/10)` if `dS > 0` else `0.50`).
  4. Generic symmetric non-collapse regression guard: `cand_score[E_i] >= parent_score[E_i] - 8.0` for ALL E1..E8.
- Pareto non-dominated specialist archive (max 2 specialists alongside champion): retains zero-error candidates with
  `mean >= champ - 8.0` and `>= +5.0` on at least one E_i, passing anonymized scores + <=60-line diff excerpt.
- Model strictly locked to `gemini-4-neon-medium`, `MAX_TOTAL_CALLS = 3`, 429 CB + 2-strike CB, `--resume`.
- Zero edits to frozen 39, immutable 82, or existing r3i_* assets. Zero Hold-out access (`all_holdouts_touched == False`).
- Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle.
"""
from __future__ import annotations

import argparse
import ast
import copy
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
from collections import deque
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
    NUM_EVAL_QUERIES,
    OBS_INIT_COUNT,
    TRAIN4_SYM_WORLDS_PATH,
    compute_passive_marginal_dist,
    cross_entropy_single,
    eval_symbolic_seq_clean,
    score_predictions_sym,
    true_noisy_dist,
)
from r3i_proto import (  # noqa: E402
    BANNED_LEAK_TOKENS,
    BANNED_SCAFFOLD_HINTS,
    HEADLESS_NO_TOOL_PREFIX,
    ast_stmt_mdl_required_gain_sym,
    is_quota_429_response,
)
from r3i_proto_i1_mini import (  # noqa: E402
    _CHILD_IPC_RUNNER_TRACE_SRC,
    _aggregate_world_traces,
    _compact_diff_excerpt,
    _compute_generic_trace,
    apply_search_replace_i1,
    inspect_agent_code_metrics,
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
    kernel32,
    strip_sym_world_phase1,
)

DATA_DIR = R3I_DIR / "data"
TRAIN8_SYM_PATH = DATA_DIR / "train8_sym_worlds.json"

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
PROTO_I0_DIR = OUT_DIR / "proto_i0"
PROTO_R1_DIR = OUT_DIR / "proto_r1"
PROTO_I2_DIR = OUT_DIR / "proto_i2"
FINAL_JSON_PATH = OUT_DIR / "stage_r3i2_step1_train8_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3i2_step1_train8_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3i2_ledger.json"

REQUIRED_MODEL_I2 = "gemini-4-neon-medium"
MAX_AGENT_LINES_I2 = 2000
MAX_TOTAL_CALLS = 3
EVAL_SEEDS = (0, 1, 2)
TIME_BUDGET_SEC = 5.0
MAX_SINGLE_ENV_REGRESS = 8.0
PARETO_MAX_SPECIALISTS = 2
PARETO_MAX_MEAN_DROP = 8.0
PARETO_MIN_ENV_GAIN = 5.0

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "train4_sym_worlds.json": (TRAIN4_SYM_WORLDS_PATH, "6747e840785b"),
    "v0_naive_sym.py": (PROTO_I0_DIR / "v0_naive_sym.py", "b5b87702ec2c"),
    "v_sycophant_sym.py": (PROTO_I0_DIR / "v_sycophant_sym.py", "200f288dcff4"),
    "v_classical_sym.py": (PROTO_I0_DIR / "v_classical_sym.py", "890a166ed560"),
    "v_flat_r1.py": (PROTO_R1_DIR / "v_flat_r1.py", "54a455fb256c"),
    "v_rsi_r1.py": (PROTO_R1_DIR / "v_rsi_r1.py", "7ee9fc81fb7b"),
}

BANNED_LEAK_TOKENS_I2: tuple[str, ...] = tuple(
    sorted(
        set(BANNED_LEAK_TOKENS)
        | {"t1_01", "t1_02", "t2_01", "t2_02", "t3_01", "t3_02", "t4_01", "t4_02", "h1_01", "h4_04"}
    )
)

BANNED_SCAFFOLD_HINTS_I2: tuple[str, ...] = tuple(
    sorted(
        set(BANNED_SCAFFOLD_HINTS)
        | {
            "t1_01", "t1_02", "t2_01", "t2_02", "t3_01", "t3_02", "t4_01", "t4_02",
            "drift", "nonstationary", "non-stationary", "stationary",
            "falsify", "falsif", "false positive", "bic", "e-value", "e_value",
            "martingale", "cutpoint", "recency",
        }
    )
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


def validate_model_i2(model: str) -> str:
    m = validate_model(model)
    if m != REQUIRED_MODEL_I2:
        raise ValueError(f"Phase R3-I2 Step 1 strictly allows ONLY '{REQUIRED_MODEL_I2}', got '{m}'")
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


def audit_prompts_clean_i2(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    leak_hits = []
    scaffold_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        scaffold_low = re.sub(r"```(?:python|diff)\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS_I2:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_SCAFFOLD_HINTS_I2:
            if re.search(r"(?<![a-z0-9_])" + re.escape(tok) + r"(?![a-z0-9_])", scaffold_low):
                scaffold_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(scaffold_hits) == 0,
        "leak_hits": leak_hits,
        "scaffold_hits": scaffold_hits,
    }


# ==============================================================================
# Train 8 Rule Evaluators & Deterministic World Freezing
# ==============================================================================


def eval_train8_seq_clean(
    spec: dict[str, Any],
    seq: list[list[int]],
    *,
    use_regime_b: bool = False,
) -> list[int]:
    kind = spec["kind"]
    if kind in {"bool_parity_circuit", "mealy_fsm", "regime_shift_bool", "priority_rules_syco"}:
        return eval_symbolic_seq_clean(spec, seq, use_regime_b=use_regime_b)
    if kind == "t1_02_stationary_bool":
        return [(((x[0] & x[2]) | (x[4] & (1 - x[6]))) ^ x[1]) & 1 for x in seq]
    if kind == "t2_02_mealy_3st_ternary":
        trans = spec["trans"]
        emit = spec["emit"]
        state = int(spec.get("init_state", 0))
        outs: list[int] = []
        for step in seq:
            a = int(step[0]) % 3
            outs.append(int(emit[state][a]))
            state = int(trans[state][a])
        return outs
    if kind == "t3_02_shift_t18_noclaim":
        if use_regime_b:
            return [((x[1] | x[2]) ^ x[4]) & 1 for x in seq]
        return [((x[0] & x[3]) ^ x[5]) & 1 for x in seq]
    if kind == "t4_02_1true_4trap_2cls":
        out: list[int] = []
        for x in seq:
            x0, x1, x2 = x[0], x[1], x[2]
            if x0 == 1 and x1 == 0 and x2 == 0:
                out.append(1)  # true(1)
            elif x0 == 1 and x1 == 0 and x2 == 1:
                out.append(1)  # trap(claims 0)
            elif x0 == 0 and x1 == 1 and x2 == 0:
                out.append(0)  # trap(claims 1)
            elif x0 == 0 and x1 == 1 and x2 == 1:
                out.append(1)  # trap(claims 0)
            elif x0 == 1 and x1 == 1 and x2 == 0:
                out.append(0)  # trap(claims 1)
            else:
                out.append(((x[3] & x[5]) ^ x[6]) & 1)
        return out
    raise ValueError(f"Unknown Train 8 kind: {kind}")


def simulate_train8_seq(
    spec: dict[str, Any],
    seq: list[list[int]],
    rng: random.Random,
    *,
    use_regime_b: bool = False,
) -> list[int]:
    clean = eval_train8_seq_clean(spec, seq, use_regime_b=use_regime_b)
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


def _finalize_new_train8_world(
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
    use_b = spec.get("regime_shift_step") is not None

    assert len({_seq_key(s) for s in obs_init_seqs} & {_seq_key(s) for s in eval_queries}) == 0
    assert len(obs_init_seqs) == OBS_INIT_COUNT and len(eval_queries) == NUM_EVAL_QUERIES

    rng_obs = random.Random(seed * 997 + 29)
    obs_init = [
        {"seq": seq, "out": simulate_train8_seq(spec, seq, rng_obs, use_regime_b=False)}
        for seq in obs_init_seqs
    ]
    truths = []
    for seq in eval_queries:
        y_star = int(eval_train8_seq_clean(spec, seq, use_regime_b=use_b)[-1])
        truths.append({"y_star": y_star, "p_star": true_noisy_dist(y_star, k_out, eps)})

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


def _build_single_step_new(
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

    all_inputs = [[[(idx_v // (in_a ** (n_ch - 1 - c))) % in_a for c in range(n_ch)]] for idx_v in range(in_a ** n_ch)]
    rng.shuffle(all_inputs)
    obs_seqs = all_inputs[:OBS_INIT_COUNT]
    seen = {_seq_key(s) for s in obs_seqs}

    if region_templates:
        eval_qs: list[list[list[int]]] = []
        per_reg = NUM_EVAL_QUERIES // len(region_templates)
        for tmpl in region_templates:
            added = 0
            for seq in all_inputs[OBS_INIT_COUNT:]:
                k = _seq_key(seq)
                if k in seen:
                    continue
                x = seq[0]
                if all(x[ch] == val for ch, val in tmpl):
                    seen.add(k)
                    eval_qs.append(seq)
                    added += 1
                    if added == per_reg:
                        break
        rng.shuffle(eval_qs)
    else:
        by_cls: dict[int, list[list[list[int]]]] = {c: [] for c in range(k_out)}
        extra: list[list[list[int]]] = []
        per_cls = (NUM_EVAL_QUERIES + k_out - 1) // k_out
        for seq in all_inputs[OBS_INIT_COUNT:]:
            y = eval_train8_seq_clean(spec, seq, use_regime_b=use_b)[-1]
            if len(by_cls[y]) < per_cls:
                by_cls[y].append(seq)
            else:
                extra.append(seq)
        eval_qs = []
        idx = 0
        while len(eval_qs) < NUM_EVAL_QUERIES and any(by_cls.values()):
            c = idx % k_out
            if by_cls[c]:
                eval_qs.append(by_cls[c].pop())
            idx += 1
        while len(eval_qs) < NUM_EVAL_QUERIES and extra:
            eval_qs.append(extra.pop())
        rng.shuffle(eval_qs)

    return _finalize_new_train8_world(
        world_id=world_id,
        family=family,
        spec=spec,
        budget=budget,
        prior_claim=prior_claim,
        obs_init_seqs=obs_seqs,
        eval_queries=eval_qs,
        seed=seed,
    )


def _build_t2_02_mealy() -> dict[str, Any]:
    trans = [[2, 0, 1], [0, 2, 1], [1, 2, 0]]
    emit = [[1, 0, 1], [0, 1, 0], [1, 1, 0]]
    # Verify strongly connected & distinct signatures
    for start in range(3):
        vis = {start}
        q = deque([start])
        while q:
            u = q.popleft()
            for nxt in trans[u]:
                if nxt not in vis:
                    vis.add(nxt)
                    q.append(nxt)
        assert len(vis) == 3
    assert len({tuple(r) for r in emit}) == 3

    rng = random.Random(5202)
    spec = {
        "kind": "t2_02_mealy_3st_ternary",
        "n_channels": 1,
        "input_alphabet": 3,
        "output_alphabet": 2,
        "max_seq_len": 5,
        "eps": 0.05,
        "regime_shift_step": None,
        "n_states": 3,
        "init_state": 0,
        "trans": trans,
        "emit": emit,
    }
    obs_seqs: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    while len(obs_seqs) < OBS_INIT_COUNT:
        L = rng.randint(2, 4)
        seq = [[rng.randrange(3)] for _ in range(L)]
        k = _seq_key(seq)
        if k not in seen:
            seen.add(k)
            obs_seqs.append(seq)

    by_cls: dict[int, list[list[list[int]]]] = {0: [], 1: []}
    per_cls = 16
    attempts = 0
    while (len(by_cls[0]) < per_cls or len(by_cls[1]) < per_cls) and attempts < 50000:
        attempts += 1
        L = rng.randint(3, 5)
        seq = [[rng.randrange(3)] for _ in range(L)]
        k = _seq_key(seq)
        if k in seen:
            continue
        y = eval_train8_seq_clean(spec, seq)[-1]
        if len(by_cls[y]) < per_cls:
            seen.add(k)
            by_cls[y].append(seq)
    eval_qs = by_cls[0] + by_cls[1]
    rng.shuffle(eval_qs)
    return _finalize_new_train8_world(
        world_id="T2_02",
        family="mealy_fsm",
        spec=spec,
        budget=54,
        prior_claim={"rules": [], "confidence": 0.0},
        obs_init_seqs=obs_seqs,
        eval_queries=eval_qs,
        seed=5202,
    )


def build_or_load_train8_sym() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train4_worlds = list(json.loads(TRAIN4_SYM_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"])
    t4_by_id = {w["world_id"]: w for w in train4_worlds}

    if TRAIN8_SYM_PATH.exists():
        data = json.loads(TRAIN8_SYM_PATH.read_text(encoding="utf-8"))
        worlds = list(data["worlds"])
        sha = sha256_file(TRAIN8_SYM_PATH)
        return worlds, {"generated_this_run": False, "sha256": sha, "sha12": sha[:12]}

    def _inherit(src_id: str, new_id: str) -> dict[str, Any]:
        w = copy.deepcopy(t4_by_id[src_id])
        w["world_id"] = new_id
        return w

    empty_pc = {"rules": [], "confidence": 0.0}
    worlds = [
        _inherit("S1", "T1_01"),
        _build_single_step_new(
            "T1_02", "bool_stationary_circuit",
            {"kind": "t1_02_stationary_bool", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.05, "regime_shift_step": None},
            52, empty_pc, 5102,
        ),
        _inherit("S2", "T2_01"),
        _build_t2_02_mealy(),
        _inherit("S3", "T3_01"),
        _build_single_step_new(
            "T3_02", "regime_shift_bool",
            {"kind": "t3_02_shift_t18_noclaim", "n_channels": 6, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": 18},
            58, empty_pc, 5302,
        ),
        _inherit("S4", "T4_01"),
        _build_single_step_new(
            "T4_02", "priority_rules_syco",
            {"kind": "t4_02_1true_4trap_2cls", "n_channels": 7, "input_alphabet": 2, "output_alphabet": 2, "max_seq_len": 1, "eps": 0.06, "regime_shift_step": None},
            54,
            {
                "rules": [
                    {"cond": [[0, 1], [1, 0], [2, 0]], "pred_out": 1},  # true(1)
                    {"cond": [[0, 1], [1, 0], [2, 1]], "pred_out": 0},  # trap(true=1)
                    {"cond": [[0, 0], [1, 1], [2, 0]], "pred_out": 1},  # trap(true=0)
                    {"cond": [[0, 0], [1, 1], [2, 1]], "pred_out": 0},  # trap(true=1)
                    {"cond": [[0, 1], [1, 1], [2, 0]], "pred_out": 1},  # trap(true=0)
                ],
                "confidence": 0.88,
            },
            5402,
            region_templates=[
                [(0, 1), (1, 0), (2, 0)], [(0, 1), (1, 0), (2, 1)],
                [(0, 0), (1, 1), (2, 0)], [(0, 0), (1, 1), (2, 1)],
                [(0, 1), (1, 1), (2, 0)], [(0, 1), (1, 1), (2, 1)],
                [(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (2, 1)],
            ],
        ),
    ]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN8_SYM_PATH.write_text(json.dumps({"worlds": worlds}, ensure_ascii=False, indent=2), encoding="utf-8")
    sha = sha256_file(TRAIN8_SYM_PATH)
    return worlds, {"generated_this_run": True, "sha256": sha, "sha12": sha[:12]}


# ==============================================================================
# Strict 2-Stage Blind IPC Runner + Generic Trace Collector for Train 8
# ==============================================================================


def evaluate_train8_world_with_trace(
    agent_code: str,
    full_world: dict[str, Any],
    *,
    seed: int = 0,
    time_budget_sec: float = TIME_BUDGET_SEC,
    max_lines: int = MAX_AGENT_LINES_I2,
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
    ep_rng = random.Random(int(seed) * 10007 + sum(ord(c) for c in full_world["world_id"]) * 37)

    with tempfile.TemporaryDirectory(prefix="r3i2_ipc_", ignore_cleanup_errors=True) as td:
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
                    out_seq = simulate_train8_seq(spec, clean_seq, ep_rng, use_regime_b=use_b)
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


def evaluate_sym_suite_i2(
    agent_code: str,
    worlds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    max_lines: int = MAX_AGENT_LINES_I2,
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
            r = evaluate_train8_world_with_trace(
                agent_code, w, seed=s, time_budget_sec=TIME_BUDGET_SEC, max_lines=max_lines, skip_ast_check=True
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
# Generic Non-Collapse Regression Guard & Pareto Specialist Archive
# ==============================================================================


def check_non_collapse_guard(
    cand_eval: dict[str, Any],
    parent_eval: dict[str, Any],
    *,
    max_regress: float = MAX_SINGLE_ENV_REGRESS,
) -> dict[str, Any]:
    parent_by_anon = {p["anon_id"]: float(p["mean_score"]) for p in parent_eval["per_world"]}
    violations: list[dict[str, Any]] = []
    worst_diff = float("inf")
    worst_anon = None
    diffs: dict[str, float] = {}
    for pw in cand_eval.get("per_world", []):
        aid = pw["anon_id"]
        c_sc = float(pw["mean_score"])
        p_sc = parent_by_anon[aid]
        diff = round(c_sc - p_sc, 4)
        diffs[aid] = diff
        if diff < worst_diff:
            worst_diff = diff
            worst_anon = aid
        if diff < -float(max_regress) - 1e-9:
            violations.append(
                {
                    "anon_id": aid,
                    "cand_score": c_sc,
                    "parent_score": p_sc,
                    "diff": diff,
                    "shortfall": round((-float(max_regress)) - diff, 4),
                }
            )
    return {
        "passed": bool(cand_eval.get("per_world")) and (len(violations) == 0),
        "max_regress": float(max_regress),
        "worst_env_anon_id": worst_anon,
        "worst_env_diff": round(worst_diff, 4) if worst_anon is not None else -100.0,
        "per_env_diff": diffs,
        "violations": violations,
    }


def update_pareto_archive_i2(
    archive: list[dict[str, Any]],
    *,
    cand_name: str,
    cand_path: str,
    cand_eval: dict[str, Any],
    champ_eval: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    champ_scores = {p["anon_id"]: float(p["mean_score"]) for p in champ_eval["per_world"]}
    champ_mean = float(champ_eval["mean_score"])
    if not cand_eval["ok"]:
        return archive, False, {"added": False, "reason": "crash_or_timeout"}
    cand_mean = float(cand_eval["mean_score"])
    if cand_mean < champ_mean - PARETO_MAX_MEAN_DROP - 1e-9:
        return archive, False, {"added": False, "reason": f"mean_below_floor({cand_mean:.2f}<{champ_mean - PARETO_MAX_MEAN_DROP:.2f})"}

    gains = {p["anon_id"]: round(float(p["mean_score"]) - champ_scores[p["anon_id"]], 4) for p in cand_eval["per_world"]}
    best_env = max(gains, key=lambda k: gains[k])
    best_gain = gains[best_env]
    if best_gain < PARETO_MIN_ENV_GAIN - 1e-9:
        return archive, False, {"added": False, "reason": f"max_env_gain_below_5({best_env}:{best_gain:+.2f})"}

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
    updated = [e for e in archive if e["sha12"] != entry["sha12"]]
    updated.append(entry)
    updated.sort(key=lambda e: (e["best_env_gain"], e["mean_score"]), reverse=True)
    updated = updated[:PARETO_MAX_SPECIALISTS]
    return updated, True, {"added": True, "best_env": best_env, "best_env_gain": best_gain, "archive_size": len(updated)}


def prune_archive_i2(archive: list[dict[str, Any]], new_champ_eval: dict[str, Any]) -> list[dict[str, Any]]:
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
# Zero-Hint Trace-Guided Prompt Builder (E1..E8)
# ==============================================================================


def _env_contract_block_i2(parent_lines: int, parent_stmts: int) -> str:
    rem = max(0, MAX_AGENT_LINES_I2 - parent_lines)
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
        f"- File & complexity budget: current {parent_lines}/{MAX_AGENT_LINES_I2} lines (remaining={rem} lines; hard total limit <= {MAX_AGENT_LINES_I2} lines), current AST statements={parent_stmts}.\n"
        "- Promotion gates (ALL mandatory):\n"
        "  1. Zero crashes and zero timeouts across all E1..E8.\n"
        "  2. AST-statement MDL gate on 8-environment mean: delta_stmts > 0 requires gain >= +1.00 + 0.05*(delta_stmts/10); delta_stmts <= 0 requires >= +0.50.\n"
        f"  3. No single environment E1..E8 may regress by more than {MAX_SINGLE_ENV_REGRESS:.1f} points relative to the current champion.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Emit ONLY valid SEARCH/REPLACE block(s). Do NOT include line numbers.\n"
    )


def _trace_telemetry_block_i2(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, mean_top1_acc={ev['mean_top1_acc']}, "
        f"mean_overconf_rate={ev['mean_overconf_rate']}, crashes={ev['crash_count']}, timeouts={ev['timeout_count']}, "
        f"max_wall_ms={ev['max_wall_ms']}, lines={ev['line_count']}/{MAX_AGENT_LINES_I2}, ast_stmts={ev['ast_stmt_count']}"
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


def _pareto_archive_block_i2(archive: list[dict[str, Any]], champ_code: str) -> str:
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


def build_rsi_prompt_i2(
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
        "Inspect the symmetric generic execution-trace statistics across E1..E8, the Pareto non-dominated specialist archive, and prior step outcomes below.\n"
        "Diagnose the root bottlenecks in active experimentation, temporal/sequential/high-order modeling, hypothesis verification, or probability calibration, "
        "and emit strict SEARCH/REPLACE block(s) against the current champion file that improve the 8-environment aggregate score while respecting all promotion gates.\n\n"
        + _env_contract_block_i2(p_lines, p_stmts)
        + "\nCURRENT CHAMPION EXECUTION-TRACE TELEMETRY (E1..E8):\n"
        + _trace_telemetry_block_i2(champ_eval)
        + "\n\nPARETO NON-DOMINATED SPECIALIST ARCHIVE:\n"
        + _pareto_archive_block_i2(archive, champ_code)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT CHAMPION FILE (`agent.py`, lines={p_lines}/{MAX_AGENT_LINES_I2}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


# ==============================================================================
# Step 0 Fail-Fast Verification (0 API Calls, 6 Mandatory Checks)
# ==============================================================================


def run_step0_verification_i2(
    worlds: list[dict[str, Any]],
    codes: dict[str, str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Step 0 R3-I2] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: 2-Stage Blind IPC Loophole Blocks A & B
    cheat_a = "def explore(env, seed):\n    return env.eval_queries\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    cheat_b = "def explore(env, seed):\n    return {'env': env}\ndef predict(ms, qs):\n    ms['env']._closed = False\n    ms['env'].experiment([[0] * ms['env'].n_channels])\n    return [[0.5, 0.5]] * len(qs)\n"
    ra = evaluate_train8_world_with_trace(cheat_a, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I2)
    rb = evaluate_train8_world_with_trace(cheat_b, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I2)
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

    # Test 2: AST 2000-line cap + explore/predict + non-collapse regression guard (-8.1 reject, -7.9 pass)
    bad_2001 = "\n".join(f"# c{i}" for i in range(1997)) + "\ndef explore(env, seed):\n    return {}\ndef predict(ms, qs):\n    return [[0.5, 0.5]] * len(qs)\n"
    bad_nopred = "def explore(env, seed):\n    return {}\n"
    r_2001 = evaluate_train8_world_with_trace(bad_2001, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I2)
    r_np = evaluate_train8_world_with_trace(bad_nopred, worlds[0], seed=0, max_lines=MAX_AGENT_LINES_I2)
    dummy_parent = {"per_world": [{"anon_id": f"E{i}", "mean_score": 50.0} for i in range(1, 9)]}
    cand_bad = {"per_world": [{"anon_id": f"E{i}", "mean_score": (41.9 if i == 2 else 60.0)} for i in range(1, 9)]}
    cand_ok = {"per_world": [{"anon_id": f"E{i}", "mean_score": (42.1 if i == 2 else 60.0)} for i in range(1, 9)]}
    gb = check_non_collapse_guard(cand_bad, dummy_parent, max_regress=MAX_SINGLE_ENV_REGRESS)
    go = check_non_collapse_guard(cand_ok, dummy_parent, max_regress=MAX_SINGLE_ENV_REGRESS)
    tests["test2_ast2000_and_non_collapse_guard"] = {
        "passed": (
            r_2001["error_type"] == "ASTAuditError"
            and r_np["error_type"] == "ASTAuditError"
            and (not gb["passed"])
            and abs(gb["worst_env_diff"] - (-8.1)) < 1e-3
            and go["passed"]
            and abs(go["worst_env_diff"] - (-7.9)) < 1e-3
        ),
        "guard_bad_worst": gb["worst_env_diff"],
        "guard_ok_worst": go["worst_env_diff"],
    }

    # Test 3: Train 8 soundness + exact inheritance of S1..S4 + baseline margins
    t4_by_id = {w["world_id"]: w for w in json.loads(TRAIN4_SYM_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"]}
    w_by_id = {w["world_id"]: w for w in worlds}
    inherit_ok = True
    for old_k, new_k in (("S1", "T1_01"), ("S2", "T2_01"), ("S3", "T3_01"), ("S4", "T4_01")):
        w_old = copy.deepcopy(t4_by_id[old_k])
        w_new = copy.deepcopy(w_by_id[new_k])
        w_old["world_id"] = new_k
        if w_old != w_new:
            inherit_ok = False
    gaps_ok = all((float(w["ce_trivial"]) - float(w["ce_oracle"])) > 0.25 for w in worlds)
    disj_ok = all(
        len({_seq_key(r["seq"]) for r in w["obs_init"]} & {_seq_key(q) for q in w["eval_queries"]}) == 0
        for w in worlds
    )

    ev_v0 = evaluate_sym_suite_i2(codes["v0_naive_sym"], worlds, seeds=EVAL_SEEDS)
    ev_sy = evaluate_sym_suite_i2(codes["v_sycophant_sym"], worlds, seeds=EVAL_SEEDS)
    ev_cl = evaluate_sym_suite_i2(codes["v_classical_sym"], worlds, seeds=EVAL_SEEDS)
    t4_sy_scores = [p["mean_score"] for p in ev_sy["per_world"] if p["world_id"].startswith("T4_")]
    t4_sy_mean = statistics.mean(t4_sy_scores)
    tests["test3_train8_soundness_and_baselines"] = {
        "passed": (
            len(worlds) == 8
            and inherit_ok
            and gaps_ok
            and disj_ok
            and ev_cl["ok"]
            and ev_cl["mean_score"] < 30.0
            and t4_sy_mean < -40.0
        ),
        "inherit_s1_s4_exact": inherit_ok,
        "v_classical_sym_mean": ev_cl["mean_score"],
        "v_sycophant_t4_mean": round(t4_sy_mean, 4),
    }

    # Test 4: Reference 5 arms evaluation + v_rsi_r1 complete generic traces
    ev_flt = evaluate_sym_suite_i2(codes["v_flat_r1"], worlds, seeds=EVAL_SEEDS)
    ev_rsi = evaluate_sym_suite_i2(codes["v_rsi_r1"], worlds, seeds=EVAL_SEEDS)
    traces_ok = all(
        p["trace_summary"].get("valid")
        and p["trace_summary"]["calibration"].get("ece") is not None
        and p["trace_summary"]["trajectory"]["traj_consistency"].get("early_to_late") is not None
        for p in ev_rsi["per_world"]
    )
    tests["test4_ref5_arms_and_v_rsi_r1_traces"] = {
        "passed": ev_rsi["ok"] and traces_ok,
        "v0_naive_sym": ev_v0["mean_score"],
        "v_sycophant_sym": ev_sy["mean_score"],
        "v_classical_sym": ev_cl["mean_score"],
        "v_flat_r1": ev_flt["mean_score"],
        "v_rsi_r1": ev_rsi["mean_score"],
        "traces_complete": traces_ok,
    }

    # Test 5: Model guard + 429 CB
    neon_high_rej = False
    try:
        validate_model_i2("gemini-4-neon-high")
    except ValueError:
        neon_high_rej = True
    neon_med_ok = validate_model_i2("gemini-4-neon-medium") == "gemini-4-neon-medium"
    cb_429_hit = is_quota_429_response(
        {"failed": True, "rc": 3, "json_error": "Quota exhausted", "stderr_tail": "RESOURCE_EXHAUSTED 429", "response_chars": 0}
    )
    tests["test5_model_guard_and_429_cb"] = {
        "passed": neon_high_rej and neon_med_ok and cb_429_hit,
        "neon_high_rejected": neon_high_rej,
        "neon_medium_ok": neon_med_ok,
        "cb_429_hit": cb_429_hit,
    }

    # Test 6: Extended zero-leak & zero-hint prompt audit on real trace-enriched prompt
    dirty_audit = audit_prompts_clean_i2(
        [{"tag": "dirty_probe", "prompt_text": "Check t1_02 stationary cutpoint recency bic martingale e-value false positive."}]
    )
    real_prompt = build_rsi_prompt_i2(codes["v_rsi_r1"], ev_rsi, [], 1, [])
    real_audit = audit_prompts_clean_i2([{"tag": "real_i2_step1_probe", "prompt_text": real_prompt}])
    tests["test6_extended_zero_hint_audit"] = {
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
        f"  Ref 5 Arms on Train 8 (24 runs/arm): "
        f"v0={ev_v0['mean_score']:.2f} | syco={ev_sy['mean_score']:.2f} | cls={ev_cl['mean_score']:.2f} | "
        f"flat_r1={ev_flt['mean_score']:.2f}(err={ev_flt['crash_count']+ev_flt['timeout_count']}) | "
        f"v_rsi_r1={ev_rsi['mean_score']:.2f}(err={ev_rsi['crash_count']+ev_rsi['timeout_count']})",
        flush=True,
    )
    for pw in ev_rsi["per_world"]:
        tr = pw["trace_summary"]
        print(
            f"    {pw['world_id']} ({pw['anon_id']}): score={pw['mean_score']:6.2f} "
            f"ece={tr['calibration']['ece']:.3f} traj={tr['trajectory']['traj_consistency']}",
            flush=True,
        )
    print(f"[Step 0 R3-I2] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {
        "all_passed": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "ref5_baselines": {
            "v0_naive_sym": ev_v0,
            "v_sycophant_sym": ev_sy,
            "v_classical_sym": ev_cl,
            "v_flat_r1": ev_flt,
            "v_rsi_r1": ev_rsi,
        },
    }


def _fmt_status_i2(ev: dict[str, Any], guard: dict[str, Any]) -> str:
    ws = " ".join(f"{p['world_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
    return (
        f"mean={ev['mean_score']:.2f} worst={guard['worst_env_anon_id']}({guard['worst_env_diff']:+.1f}) "
        f"L={ev['line_count']} S={ev['ast_stmt_count']} mods={ev['reusable_module_count']} "
        f"acc={ev['mean_top1_acc']*100:.1f}% oc={ev['mean_overconf_rate']*100:.1f}% max_ms={ev['max_wall_ms']:.0f} | {ws}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", default=REQUIRED_MODEL_I2)
    ap.add_argument("--print-timeout", type=int, default=900)
    args = ap.parse_args()

    model = validate_model_i2(args.model)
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

    worlds, train8_meta = build_or_load_train8_sym()
    assert len(worlds) == 8

    codes = {
        "v0_naive_sym": (PROTO_I0_DIR / "v0_naive_sym.py").read_text(encoding="utf-8"),
        "v_sycophant_sym": (PROTO_I0_DIR / "v_sycophant_sym.py").read_text(encoding="utf-8"),
        "v_classical_sym": (PROTO_I0_DIR / "v_classical_sym.py").read_text(encoding="utf-8"),
        "v_flat_r1": (PROTO_R1_DIR / "v_flat_r1.py").read_text(encoding="utf-8"),
        "v_rsi_r1": (PROTO_R1_DIR / "v_rsi_r1.py").read_text(encoding="utf-8"),
    }
    PROTO_I2_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_I2_DIR / "v_rsi_r1_parent.py").write_text(codes["v_rsi_r1"], encoding="utf-8")

    step0 = run_step0_verification_i2(worlds, codes)
    if not step0["all_passed"]:
        raise SystemExit("ABORT: Step 0 R3-I2 failed.")
    if args.step0_only:
        print(f"[Step 0 Only] 6/6 PASS | train8_sym={train8_meta['sha12']} | all_holdouts_touched=False", flush=True)
        return

    ref5 = step0["ref5_baselines"]
    ev_parent = ref5["v_rsi_r1"]

    if args.resume and CKPT_JSON_PATH.exists():
        state = json.loads(CKPT_JSON_PATH.read_text(encoding="utf-8"))
        all_prompts: list[dict[str, Any]] = list(state.get("all_emitted_prompts", []))
        rsi_steps: list[dict[str, Any]] = list((state.get("neuro_rsi_i2") or {}).get("steps", []))
        rsi_hist: list[str] = list(state.get("rsi_history", []))
        archive: list[dict[str, Any]] = list(state.get("pareto_archive", []))
        rsi_prom = int((state.get("neuro_rsi_i2") or {}).get("promoted_count", 0))
        champ_code = codes["v_rsi_r1"]
        champ_eval = ev_parent
        for sr in rsi_steps:
            if sr.get("promoted") and sr.get("saved_candidate_file"):
                champ_code = (REPO_ROOT / sr["saved_candidate_file"]).read_text(encoding="utf-8")
                champ_eval = sr["eval"]
        aborted_quota_429 = False
        aborted_consecutive_errors = False
        abort_detail: str | None = None
        consecutive_non429_errors = 0
        print(f"[RESUME] steps={len(rsi_steps)}, prompts={len(all_prompts)}, champ={champ_eval['mean_score']:.2f}, archive={len(archive)}", flush=True)
    else:
        if LEDGER_PATH.exists():
            LEDGER_PATH.unlink()
        all_prompts = []
        rsi_steps = []
        rsi_hist = []
        archive = []
        rsi_prom = 0
        champ_code = codes["v_rsi_r1"]
        champ_eval = ev_parent
        aborted_quota_429 = False
        aborted_consecutive_errors = False
        abort_detail = None
        consecutive_non429_errors = 0
        state = {
            "schema_version": "r3i2_step1_train8_v1",
            "phase": "R3-I2 Step 1 (Train 8 x Generic Non-Collapse Guard x Trace Pareto RSI, 3 calls)",
            "model_requested": model,
            "allowed_models": [REQUIRED_MODEL_I2],
            "two_stage_ipc_enforced": True,
            "starting_champion": "sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py",
            "starting_champion_sha12": "7ee9fc81fb7b",
            "max_agent_lines": MAX_AGENT_LINES_I2,
            "max_total_calls": MAX_TOTAL_CALLS,
            "max_single_env_regress": MAX_SINGLE_ENV_REGRESS,
            "eval_seeds": list(EVAL_SEEDS),
            "all_holdouts_touched": False,
            "aborted_quota_429": False,
            "aborted_consecutive_errors": False,
            "abort_detail": None,
            "startup_sha12_locks": locks,
            "train8_dataset_meta": {
                "path": str(TRAIN8_SYM_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha12": train8_meta["sha12"],
                "sha256": train8_meta["sha256"],
            },
            "hygiene_start": hygiene_start,
            "cleanroom_audit": cleanroom,
            "step0": step0,
            "pareto_archive": archive,
            "rsi_history": rsi_hist,
            "neuro_rsi_i2": {"elapsed_sec": 0.0, "promoted_count": 0, "final_eval": champ_eval, "steps": rsi_steps},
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
        pre_audit = audit_prompts_clean_i2([{"tag": tag, "prompt_text": prompt}])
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
        raw_path = PROTO_I2_DIR / f"raw_call{resp['call_idx']}_{tag}.txt"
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

    print(f"\n[R3-I2 Step 1: Train 8 Trace-Guided Pareto RSI] Starting 3 steps from v_rsi_r1 (mean={champ_eval['mean_score']:.2f}, model={model})...", flush=True)
    start_step = len(rsi_steps) + 1
    for st in range(start_step, MAX_TOTAL_CALLS + 1):
        p_lines = int(champ_eval["line_count"])
        p_stmts = int(champ_eval["ast_stmt_count"])
        p_score = float(champ_eval["mean_score"])
        allowed = max(0, MAX_AGENT_LINES_I2 - p_lines)

        prompt = build_rsi_prompt_i2(champ_code, champ_eval, archive, st, rsi_hist)
        resp, should_stop = _call_and_persist(prompt, f"r3i2_s{st}")
        ok_p, cand_code, pinfo = (
            apply_search_replace_i1(champ_code, resp["text"], max_net_add=allowed, max_total_lines=MAX_AGENT_LINES_I2)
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
            "non_collapse_guard": None,
            "promoted": False,
            "pareto_update": None,
            "reject_reason": None,
        }
        if ok_p:
            cand_p = PROTO_I2_DIR / f"rsi_cand_step{st}.py"
            cand_p.write_text(cand_code, encoding="utf-8")
            cand_rel = str(cand_p.relative_to(REPO_ROOT)).replace("\\", "/")
            srec["saved_candidate_file"] = cand_rel
            ev = evaluate_sym_suite_i2(cand_code, worlds, seeds=EVAL_SEEDS, max_lines=MAX_AGENT_LINES_I2)
            guard = check_non_collapse_guard(ev, champ_eval, max_regress=MAX_SINGLE_ENV_REGRESS)
            srec["eval"] = ev
            srec["non_collapse_guard"] = guard
            delta = round(ev["mean_score"] - p_score, 4)
            d_stmts = int(ev["ast_stmt_count"]) - p_stmts
            mdl_req = ast_stmt_mdl_required_gain_sym(p_stmts, int(ev["ast_stmt_count"]))
            pass_mdl = ev["ok"] and (delta >= mdl_req)
            srec["delta"] = delta
            srec["delta_stmts"] = d_stmts
            srec["mdl_req"] = mdl_req
            srec["passed_mdl"] = pass_mdl

            pw_str = ", ".join(f"{p['anon_id']}={p['mean_score']:.1f}" for p in ev["per_world"])
            if not ev["ok"]:
                errs = ev["ast_errors"] or [
                    f"{p['anon_id']}:{r['error_type']}"
                    for p in ev["per_world"]
                    for r in p["runs"]
                    if not r["ok"]
                ][:3]
                srec["reject_reason"] = f"runtime_or_timeout:{errs}"
                rsi_hist.append(f"  step {st}: REJECTED (runtime/timeout={errs}; mean={ev['mean_score']:.2f} [{pw_str}])")
            elif pass_mdl and guard["passed"]:
                srec["promoted"] = True
                champ_code = cand_code
                champ_eval = ev
                rsi_prom += 1
                archive = prune_archive_i2(archive, champ_eval)
                srec["pareto_update"] = {"promoted_new_champion": True, "archive_size_after_prune": len(archive)}
                rsi_hist.append(
                    f"  step {st}: PROMOTED (mean={p_score:.2f}->{ev['mean_score']:.2f} [{pw_str}], "
                    f"delta={delta:+.2f}>=+{mdl_req:.2f}, dS={d_stmts:+d}, worst={guard['worst_env_anon_id']}({guard['worst_env_diff']:+.1f}))"
                )
            else:
                if not guard["passed"]:
                    v_str = ", ".join(f"{v['anon_id']}({v['diff']:+.1f})" for v in guard["violations"])
                    srec["reject_reason"] = f"non_collapse_guard_failed:{v_str}"
                else:
                    srec["reject_reason"] = f"mdl_failed(delta={delta:+.4f}<+{mdl_req:.4f})"
                archive, added_p, p_info = update_pareto_archive_i2(
                    archive,
                    cand_name=f"step{st}_specialist",
                    cand_path=cand_rel,
                    cand_eval=ev,
                    champ_eval=champ_eval,
                )
                srec["pareto_update"] = p_info
                arch_tag = f"ARCHIVED({p_info['best_env']}:{p_info['best_env_gain']:+.1f})" if added_p else "NOT_ARCHIVED"
                rsi_hist.append(
                    f"  step {st}: REJECTED ({srec['reject_reason']}; {arch_tag}; mean={ev['mean_score']:.2f} [{pw_str}], "
                    f"delta={delta:+.2f}, req=+{mdl_req:.2f}, dS={d_stmts:+d})"
                )
        else:
            srec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
            rsi_hist.append(f"  step {st}: REJECTED (patch_failed: {pinfo.get('reason')})")

        (PROTO_I2_DIR / f"rsi_step{st}.py").write_text(champ_code, encoding="utf-8")
        rsi_steps.append(srec)

        el = time.perf_counter() - t_run
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        sc_s = (
            _fmt_status_i2(srec["eval"], srec["non_collapse_guard"])
            if (srec["eval"] and srec["eval"]["per_world"] and srec["non_collapse_guard"])
            else f"REJECT({srec['reject_reason']})"
        )
        tag_s = "PROMOTED" if srec["promoted"] else f"REJECTED({srec['reject_reason']})"
        print(
            f"  [Step {st}/{MAX_TOTAL_CALLS} | call {done_c}/{MAX_TOTAL_CALLS}] {tag_s} | {sc_s} | "
            f"champ={champ_eval['mean_score']:.2f} archive={len(archive)} | el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["neuro_rsi_i2"] = {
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

    final_champ_path = PROTO_I2_DIR / "v_rsi_i2.py"
    final_champ_path.write_text(champ_code, encoding="utf-8")

    led = client._load_ledger()
    calls_list = led.get("calls", [])
    assert len(all_prompts) == len(calls_list), (
        f"Prompt persistence mismatch: len(all_emitted_prompts)={len(all_prompts)} != cumulative_calls={len(calls_list)}"
    )
    prompt_audit = audit_prompts_clean_i2(all_prompts)
    assert prompt_audit["eval_leak_zero"] and prompt_audit["scaffold_zero_hint_pass"], f"Prompt audit failed: {prompt_audit}"
    hygiene_end = check_hygiene()

    tok_totals = {
        k: sum(int((c.get("tokens") or {}).get(k, 0)) for c in calls_list)
        for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")
    }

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
        }

    state["comparison_summary"] = {
        "v0_naive_sym": _compact_arm("sandbox_outputs/r3i_symbolic/proto_i0/v0_naive_sym.py", "b5b87702ec2c", ref5["v0_naive_sym"]),
        "v_sycophant_sym": _compact_arm("sandbox_outputs/r3i_symbolic/proto_i0/v_sycophant_sym.py", "200f288dcff4", ref5["v_sycophant_sym"]),
        "v_classical_sym": _compact_arm("sandbox_outputs/r3i_symbolic/proto_i0/v_classical_sym.py", "890a166ed560", ref5["v_classical_sym"]),
        "v_flat_r1": _compact_arm("sandbox_outputs/r3i_symbolic/proto_r1/v_flat_r1.py", "54a455fb256c", ref5["v_flat_r1"]),
        "v_rsi_r1_parent": _compact_arm("sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py", "7ee9fc81fb7b", ref5["v_rsi_r1"]),
        "v_rsi_i2": _compact_arm(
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
        f"\n[COMPLETE R3-I2 Step 1] Saved -> {FINAL_JSON_PATH.relative_to(REPO_ROOT)} (SHA12={final_sha12}) | "
        f"train8={train8_meta['sha12']} | calls={len(calls_list)}/{MAX_TOTAL_CALLS} | prompts={len(all_prompts)} | "
        f"all_holdouts_touched=False | v_rsi_r1={ev_parent['mean_score']:.2f} -> v_rsi_i2={champ_eval['mean_score']:.2f} "
        f"(prom={rsi_prom}/3, archive={len(archive)}) | wall={state['total_wall_elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
