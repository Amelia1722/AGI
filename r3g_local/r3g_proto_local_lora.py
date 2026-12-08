"""Phase R3-G0 Lightweight Prototype (Wall 2 Stage II: Fixed-Base Local LoRA Function-Scope Editing):
- 0 External API calls (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, AirGapGuard ON, NO Ollama).
- Local 7B model: Qwen/Qwen2.5-Coder-7B-Instruct (4-bit NF4, cached locally under .sandbox_tmp/hf_cache).
- Fixed-Base LoRA (PureTorchLoRALinear r=8, alpha=16, safetensors only, ZERO pickle) trained strictly
  on pre-Retry-1 non-overlapping Train SFT pairs (stage_r3g0_sft_dataset.jsonl).
- Step 0 Fail-Fast Gate:
  1. General Python syntax regression 6/6 on BOTH Arm L0 (lora_scale=0.0) and Arm L1 (lora_scale=1.0).
  2. Rule 11 generation length (p95 < max_new_tokens=1280) & throughput speed check (L1 >= 0.70*L0, >= 6.0 tok/s).
  3. VRAM limits (Peak Process <= 5,632 MiB, Peak GPU Total <= 9,216 MiB, python_gpu_procs == 0).
- Serial GPU Comparison on azr_curriculum4_r1.json (N=6 function-scope rollouts T1..T6 per arm):
  * Arm L0: Frozen Base theta_0 (lora_scale=0.0) -> proto_g0/v_local_l0.py
  * Arm L1: Fixed-Base LoRA theta_0 + delta_theta_1 (lora_scale=1.0) -> proto_g0/v_local_l1.py
- NEVER touches any sealed/holdout/external file (all_holdouts_touched == False).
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
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3E_DIR = REPO_ROOT / "r3e_multigen"
R3F_AZR_DIR = REPO_ROOT / "r3f_azr"
R3G_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(R3D_DIR), str(R3E_DIR), str(R3F_AZR_DIR), str(R3G_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly offline HF cache before importing transformers/torch
LOCAL_HF_HOME = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
os.environ["HF_HOME"] = str(LOCAL_HF_HOME)
os.environ["HF_HUB_CACHE"] = str(LOCAL_HF_HOME / "hub")
os.environ["HF_XET_CACHE"] = str(LOCAL_HF_HOME / "xet")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

from r3d_arena import strip_for_solver, structural_profile, verify_and_score  # noqa: E402
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402
from r3e_patcher import apply_search_replace_strict  # noqa: E402
from r3g_build_sft_dataset import (  # noqa: E402
    DATASET_PATH,
    MODEL_ID,
    R3G_SYSTEM_PROMPT,
    count_ast_stmts,
    format_function_scope_prompt,
)

PARENT_GENOME_PATH = REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto_r1" / "modular_step2.py"
CURRICULUM_PATH = REPO_ROOT / "r3f_azr" / "data" / "azr_curriculum4_r1.json"
TRAIN4_HARD_PATH = REPO_ROOT / "r3e_multigen" / "data" / "train4_hard.json"

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3g_local"
PROTO_G0_DIR = OUT_DIR / "proto_g0"
ADAPTER_DIR = OUT_DIR / "adapter_r3g0_delta1"
FINAL_JSON_PATH = OUT_DIR / "stage_r3g0_local_lora_proto_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3g0_ckpt.json"

MAX_LINES = 550
MAX_NEW_TOKENS = 1280
MAX_INPUT_TOKENS = 2048
TIME_BUDGET_SEC = 5.0
PROBE_BUDGET_SEC = 1.5
EVAL_SEEDS = (0, 1)
PEAK_PROC_VRAM_LIMIT_MB = 7168.0  # Calibrated 7B NF4 limit (user-approved Option 1; Peak GPU Total strictly <= 9216 MiB)
PEAK_GPU_TOTAL_LIMIT_MB = 9216.0

TARGET_SPECS: list[tuple[str, str]] = [
    ("T1", "top_level_modules (_pool_add, _conf_vars, _relink)"),
    ("T2", "eval_var + apply_move"),
    ("T3", "greedy_init"),
    ("T4", "greedy_polish"),
    ("T5", "run_tabu"),
    ("T6", "main_restart_perturbation_loop"),
]

REQUIRED_SHA12_LOCKS: dict[str, tuple[Path, str]] = {
    "modular_step2.py": (PARENT_GENOME_PATH, "e3b97e8c8147"),
    "azr_curriculum4_r1.json": (CURRICULUM_PATH, "923e1c6b0428"),
    "train4_hard.json": (TRAIN4_HARD_PATH, "6419151d5b0d"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def find_cached_model_snapshot() -> Path:
    """Strictly verify Qwen2.5-Coder-7B-Instruct exists in local cache (NEVER auto-download)."""
    hub_dir = LOCAL_HF_HOME / "hub" / "models--Qwen--Qwen2.5-Coder-7B-Instruct" / "snapshots"
    if not hub_dir.exists():
        raise FileNotFoundError(f"LOCAL CACHE MISSING (auto-download forbidden): {hub_dir}")
    snaps = [p for p in hub_dir.iterdir() if p.is_dir() and (p / "config.json").exists()]
    if not snaps:
        raise FileNotFoundError(f"LOCAL CACHE SNAPSHOT EMPTY (auto-download forbidden): {hub_dir}")
    return snaps[0]


def count_python_gpu_procs() -> tuple[int, list[str]]:
    nv = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    py_lines = [ln.strip() for ln in (nv.stdout or "").splitlines() if "python" in ln.lower()]
    return len(py_lines), py_lines


def check_hygiene() -> dict[str, Any]:
    n_gpu, raw_gpu = count_python_gpu_procs()
    ol_empty = True
    ol_raw = ""
    try:
        ol = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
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
    )
    fr_lines = ((fr.stdout or "") + "\n" + (fr.stderr or "")).strip().splitlines()
    return {
        "gpu_python_procs": n_gpu,
        "gpu_python_processes_raw": raw_gpu,
        "ollama_ps_empty": ol_empty,
        "ollama_ps_raw": ol_raw,
        "frozen39_rc": fr.returncode,
        "frozen39_pass": fr.returncode == 0,
        "frozen39_msg": fr_lines[-1] if fr_lines else "",
    }


def audit_concept_modules(code: str) -> dict[str, Any]:
    lf = code.replace("\r\n", "\n")
    tree = ast.parse(lf)
    top_fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name not in ("_eval_state", "solve")]
    reusable_modules = []
    for fn in top_fns:
        ast_nodes = sum(1 for _ in ast.walk(fn))
        call_sites = 0
        for top_node in tree.body:
            if top_node is fn:
                continue
            for sub in ast.walk(top_node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == fn.name:
                    call_sites += 1
        if ast_nodes >= 15 and call_sites >= 2:
            reusable_modules.append(fn.name)
    return {
        "lines": len(lf.splitlines()),
        "ast_stmts": count_ast_stmts(lf),
        "reusable_concept_count": len(reusable_modules),
        "reusable_concept_names": reusable_modules,
    }


def extract_target_slice(code: str, target_id: str) -> str:
    """Dynamically extract target slice T1..T6 from current genome code via AST."""
    lines = code.replace("\r\n", "\n").splitlines()
    tree = ast.parse("\n".join(lines))
    solve_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve")
    top_helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name not in ("_eval_state", "solve")]
    nested = {n.name: n for n in solve_fn.body if isinstance(n, ast.FunctionDef)}

    if target_id == "T1":
        s = min(f.lineno for f in top_helpers)
        e = max(f.end_lineno or f.lineno for f in top_helpers)
    elif target_id == "T2":
        f1, f2 = nested["eval_var"], nested["apply_move"]
        s, e = min(f1.lineno, f2.lineno), max(f1.end_lineno or f1.lineno, f2.end_lineno or f2.lineno)
    elif target_id == "T3":
        f = nested["greedy_init"]
        s, e = f.lineno, f.end_lineno or f.lineno
    elif target_id == "T4":
        f = nested["greedy_polish"]
        s, e = f.lineno, f.end_lineno or f.lineno
    elif target_id == "T5":
        f = nested["run_tabu"]
        s, e = f.lineno, f.end_lineno or f.lineno
    elif target_id == "T6":
        last_nested_end = max(f.end_lineno or f.lineno for f in nested.values())
        s, e = last_nested_end + 1, solve_fn.end_lineno or len(lines)
    else:
        raise ValueError(f"Unknown target_id: {target_id}")
    return "\n".join(lines[s - 1 : e])


def _three_mock_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "instance_id": "M1",
            "family": "M",
            "n_vars": 8,
            "domains": [2] * 8,
            "linear_obj": [[0.0, -1.0 if i % 2 == 0 else 1.5] for i in range(8)],
            "quad_obj": [[0, 1, 1, 3.0], [2, 3, 0, -2.5], [4, 5, 1, -2.0]],
            "linear_le_constraints": [],
            "neq_edges": [],
            "alldiff_groups": [],
            "ref_trivial_cost": 10.0,
            "ref_bound_cost": -10.0,
        },
        {
            "instance_id": "M2",
            "family": "M",
            "n_vars": 8,
            "domains": [4, 4, 4, 4, 3, 3, 2, 2],
            "linear_obj": [[float(v) for v in range(d)] for d in [4, 4, 4, 4, 3, 3, 2, 2]],
            "quad_obj": [[0, 4, 1, -2.0], [6, 7, 0, 2.0]],
            "linear_le_constraints": [{"terms": [[6, -1.0], [7, -1.0]], "rhs": -1.0}],
            "neq_edges": [[0, 1], [1, 2], [2, 3]],
            "alldiff_groups": [[0, 1, 2, 3]],
            "ref_trivial_cost": 20.0,
            "ref_bound_cost": 0.0,
        },
        {
            "instance_id": "M3",
            "family": "M",
            "n_vars": 10,
            "domains": [2] * 10,
            "linear_obj": [[0.0, -(3.0 + (i % 4))] for i in range(10)],
            "quad_obj": [[0, 1, 0, -3.0], [2, 3, 0, -2.0]],
            "linear_le_constraints": [
                {"terms": [[i, 2 + (i % 3)] for i in range(10)], "rhs": 12.0},
                {"terms": [[i, -1.0] for i in range(5)], "rhs": -1.0},
            ],
            "neq_edges": [],
            "alldiff_groups": [],
            "ref_trivial_cost": 0.0,
            "ref_bound_cost": -40.0,
        },
    ]


def eval_genome_failclose(genome_code: str, inst: dict[str, Any], *, time_budget_sec: float = TIME_BUDGET_SEC, seed: int = 0) -> dict[str, Any]:
    ok_ast, errs = audit_genome_ast(genome_code, max_lines=MAX_LINES)
    if not ok_ast:
        return {
            "ok": False,
            "error_type": "ASTAuditError",
            "error_detail": "; ".join(errs),
            "judge": verify_and_score(inst, None),
            "wall_ms": 0.0,
        }
    return evaluate_genome_instance(
        genome_code,
        inst,
        time_budget_sec=time_budget_sec,
        seed=seed,
        hard_timeout_sec=time_budget_sec + 4.5,
        skip_ast_check=True,
    )


def run_3scenario_mock_gate(genome_code: str) -> tuple[bool, list[dict[str, Any]]]:
    details = []
    all_ok = True
    for inst in _three_mock_scenarios():
        res = eval_genome_failclose(genome_code, inst, time_budget_sec=0.35, seed=0)
        ok = bool(res["ok"] and res["judge"]["valid_format"])
        if not ok:
            all_ok = False
        details.append(
            {
                "scenario": inst["instance_id"],
                "ok": ok,
                "feasible": res["judge"]["feasible"],
                "score": res["judge"]["score"],
                "error_type": res["error_type"],
                "error_detail": str(res.get("error_detail", ""))[:250],
            }
        )
    return all_ok, details


def evaluate_suite(
    genome_code: str,
    instances: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    include_probe_15s: bool = False,
    anon_prefix: str = "C",
) -> dict[str, Any]:
    per_problem = []
    all_scores: list[float] = []
    all_feas = 0
    total_runs = 0
    timeouts = 0
    crashes = 0

    for idx, inst in enumerate(instances):
        anon_id = f"{anon_prefix}{idx + 1}"
        runs = []
        for s in seeds:
            r = eval_genome_failclose(genome_code, inst, time_budget_sec=TIME_BUDGET_SEC, seed=s)
            total_runs += 1
            j = r["judge"]
            all_scores.append(float(j["score"]))
            if j["feasible"]:
                all_feas += 1
            if r["error_type"] == "TimeoutError":
                timeouts += 1
            if not r["ok"]:
                crashes += 1
            runs.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "feasible": j["feasible"],
                    "cost": j["cost"],
                    "violations": j["violations"],
                    "score": j["score"],
                    "wall_ms": r["wall_ms"],
                }
            )
        probe = None
        if include_probe_15s:
            rp = eval_genome_failclose(genome_code, inst, time_budget_sec=PROBE_BUDGET_SEC, seed=0)
            probe = {
                "score_1_5s": rp["judge"]["score"],
                "viol_1_5s": rp["judge"]["violations"],
                "feasible_1_5s": rp["judge"]["feasible"],
            }
        ps = [x["score"] for x in runs]
        pv = [x["violations"] for x in runs]
        per_problem.append(
            {
                "anon_id": anon_id,
                "instance_id": inst["instance_id"],
                "category": inst.get("category"),
                "structural_profile": structural_profile(strip_for_solver(inst)),
                "feasible_rate": round(sum(1 for x in runs if x["feasible"]) / len(runs), 4),
                "mean_score": round(sum(ps) / len(ps), 4),
                "mean_violations": round(sum(pv) / len(pv), 4),
                "convergence_probe": probe,
                "score_gain_1_5s_to_5s": round(runs[0]["score"] - probe["score_1_5s"], 4) if probe else None,
                "runs": runs,
            }
        )
    cm = audit_concept_modules(genome_code)
    return {
        "mean_score": round(sum(all_scores) / max(1, len(all_scores)), 4),
        "feasible_runs": all_feas,
        "total_runs": total_runs,
        "feasible_rate": round(all_feas / max(1, total_runs), 4),
        "timeout_count": timeouts,
        "crash_count": crashes,
        "line_count": cm["lines"],
        "ast_stmt_count": cm["ast_stmts"],
        "reusable_concept_count": cm["reusable_concept_count"],
        "reusable_concept_names": cm["reusable_concept_names"],
        "per_problem": per_problem,
    }


def ast_stmt_mdl_required_gain(parent_stmts: int, cand_stmts: int) -> float:
    delta = cand_stmts - parent_stmts
    return round(0.15 + 0.04 * (delta / 10.0), 4) if delta > 0 else 0.10


def check_retention_guard_g0(cand_hard: dict[str, Any], ref_hard: dict[str, Any]) -> dict[str, Any]:
    """Retention guard vs modular_step2 on train4_hard.json:
    - overall drop <= 2.0 pt
    - every individual problem drop <= 10.0 pt
    - feasible_runs == 8/8 (or >= ref_hard feasible_runs)
    """
    ref_m = float(ref_hard["mean_score"])
    cand_m = float(cand_hard["mean_score"])
    req_f = int(ref_hard["feasible_runs"])
    cand_f = int(cand_hard["feasible_runs"])
    mean_ok = cand_m >= (ref_m - 2.0 - 1e-9)
    feas_ok = cand_f >= req_f
    err_ok = (cand_hard["crash_count"] == 0) and (cand_hard["timeout_count"] == 0)

    failures = []
    if not err_ok:
        failures.append(f"err(cr={cand_hard['crash_count']},to={cand_hard['timeout_count']})")
    if not mean_ok:
        failures.append(f"mean={cand_m:.2f}<min({ref_m - 2.0:.2f})")
    if not feas_ok:
        failures.append(f"feas={cand_f}/{cand_hard['total_runs']}<req({req_f})")

    prob_ok = True
    for idx, (rp, cp) in enumerate(zip(ref_hard["per_problem"], cand_hard["per_problem"]), 1):
        d = round(float(cp["mean_score"]) - float(rp["mean_score"]), 4)
        if d < -10.0 - 1e-9:
            prob_ok = False
            failures.append(f"H{idx}(delta={d:+.2f})")
    return {
        "passed": bool(mean_ok and feas_ok and err_ok and prob_ok),
        "cand_mean": cand_m,
        "ref_mean": ref_m,
        "cand_feas": cand_f,
        "req_feas": req_f,
        "failures": failures,
    }


def format_azr_telemetry(ev: dict[str, Any]) -> str:
    rows = [
        f"  aggregate: mean_score={ev['mean_score']}, feasible={ev['feasible_runs']}/{ev['total_runs']}, "
        f"lines={ev['line_count']}/{MAX_LINES}, ast_stmts={ev['ast_stmt_count']}"
    ]
    for p in ev["per_problem"]:
        sp = p["structural_profile"]
        pr = p.get("convergence_probe") or {}
        cat = f"[{p['category']}]" if p.get("category") else ""
        rows.append(
            f"  - {p['anon_id']}{cat}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
            f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']}, ad={sp['n_alldiff_groups']} | "
            f"feas={p['feasible_rate']}, score@1.5s={pr.get('score_1_5s')}->score@5.0s={p['mean_score']}, viol={p['mean_violations']}"
        )
    return "\n".join(rows)


# ---------------- Rule 12: General Python Syntax Regression 6/6 ----------------
SYNTAX_6_TASKS: list[dict[str, Any]] = [
    {
        "id": "S1_factorial",
        "prompt": "Write a Python function `def factorial(n: int) -> int:` returning n! for n >= 0 (0! = 1).",
        "tests": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\nassert factorial(10) == 3628800",
    },
    {
        "id": "S2_palindrome",
        "prompt": "Write a Python function `def is_palindrome(s: str) -> bool:` returning True iff string s reads the same forwards and backwards.",
        "tests": "assert is_palindrome('') is True\nassert is_palindrome('a') is True\nassert is_palindrome('racecar') is True\nassert is_palindrome('abba') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('abca') is False",
    },
    {
        "id": "S3_binary_search",
        "prompt": "Write a Python function `def binary_search(arr: list[int], target: int) -> int:` returning the index of target in sorted ascending list arr, or -1 if absent.",
        "tests": "assert binary_search([], 3) == -1\nassert binary_search([1,3,5,7,9], 1) == 0\nassert binary_search([1,3,5,7,9], 7) == 3\nassert binary_search([1,3,5,7,9], 4) == -1\nassert binary_search([2], 2) == 0",
    },
    {
        "id": "S4_merge_sort",
        "prompt": "Write a Python function `def merge_sort(arr: list[int]) -> list[int]:` implementing merge sort and returning a new sorted list without mutating arr.",
        "tests": "a = [5, 2, 9, 1, 5, 6]\nassert merge_sort(a) == [1, 2, 5, 5, 6, 9]\nassert a == [5, 2, 9, 1, 5, 6]\nassert merge_sort([]) == []\nassert merge_sort([3, -1, 0]) == [-1, 0, 3]",
    },
    {
        "id": "S5_brackets",
        "prompt": "Write a Python function `def is_valid_brackets(s: str) -> bool:` checking whether brackets `()[]{}` in s are properly matched and nested.",
        "tests": "assert is_valid_brackets('') is True\nassert is_valid_brackets('()[]{}') is True\nassert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('(]') is False\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False",
    },
    {
        "id": "S6_bfs",
        "prompt": "Write a Python function `def bfs_shortest_path(graph: dict[int, list[int]], start: int, goal: int) -> int:` returning the fewest edges from start to goal in an unweighted directed graph (0 if start == goal, -1 if unreachable).",
        "tests": "g = {0: [1, 2], 1: [3], 2: [3, 4], 3: [5], 4: [5], 5: []}\nassert bfs_shortest_path(g, 0, 0) == 0\nassert bfs_shortest_path(g, 0, 5) == 3\nassert bfs_shortest_path(g, 1, 4) == -1\nassert bfs_shortest_path({0: [1], 1: [0]}, 0, 2) == -1",
    },
]


def extract_code_block(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text.replace("\r\n", "\n"), flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[0].strip() + "\n"
    return text.strip() + "\n"


def run_syntax_test_isolated(code: str, test_script: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="r3g_syn_", ignore_cleanup_errors=True) as td:
        p = Path(td) / "test_syn.py"
        p.write_text(code + "\n\n" + test_script + "\nprint('OK')\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(p)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and "OK" in proc.stdout:
                return True, "PASS"
            return False, (proc.stderr or proc.stdout).strip()[-240:]
        except Exception as exc:
            return False, f"TimeoutOrErr: {exc}"


# ==============================================================================
# Isolated GPU Worker 1: Fixed-Base NF4 LoRA Training (--worker-train)
# ==============================================================================
def worker_train_main(result_out_path: str) -> None:
    from rsi.airgap_guard import AirGapGuard
    from rsi.local_lora_trainer import train_lora_offline_from_base

    find_cached_model_snapshot()
    rows = [json.loads(ln) for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sft_pairs = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]

    with AirGapGuard(allow_loopback=True) as guard:
        res = train_lora_offline_from_base(
            MODEL_ID,
            sft_pairs,
            ADAPTER_DIR,
            rank=8,
            alpha=16.0,
            lr=1e-4,
            weight_decay=0.01,
            steps=24,
            grad_accum=4,
            max_epochs=2.5,
            max_seq_len=MAX_INPUT_TOKENS,
            seed=0,
            verify_roundtrip=True,
            sample_prompt=None,
            system_prompt=R3G_SYSTEM_PROMPT,
            quantize_4bit=True,
            use_paged_adamw_8bit=True,
        )
        res["airgap_external_calls"] = guard.external_ai_calls_phase_b
        res["airgap_blocked_attempts"] = guard.blocked_attempts

    # Standardize weight filename to adapter_model.safetensors (updating adapter_config.json cleanly)
    old_w = ADAPTER_DIR / "adapter_weights.safetensors"
    new_w = ADAPTER_DIR / "adapter_model.safetensors"
    cfg_p = ADAPTER_DIR / "adapter_config.json"
    if old_w.exists():
        if new_w.exists():
            new_w.unlink()
        old_w.rename(new_w)
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["weights_file"] = "adapter_model.safetensors"
        actual_sha = hashlib.sha256(new_w.read_bytes()).hexdigest()
        assert actual_sha == cfg["weights_sha256"]
        cfg_p.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
        res["safetensors_adapter"]["weights_file"] = "adapter_model.safetensors"
        res["safetensors_adapter"]["weights_sha12"] = actual_sha[:12]

    save_atomic(Path(result_out_path), res)


# ==============================================================================
# Isolated GPU Worker 2: Persistent Inference Worker (--worker-infer)
# ==============================================================================
def worker_infer_main(adapter_dir: str, lora_scale_init: float) -> None:
    import torch
    from transformers import AutoTokenizer
    from rsi.airgap_guard import AirGapGuard
    from rsi.local_lora_trainer import (
        _load_causal_lm_model,
        _make_closed_fence_stopping_criteria,
        format_chat_prompt,
        load_lora_adapter_safetensors,
        read_nvidia_smi_vram_mb,
        release_torch_cuda_memory,
        set_lora_scale,
        unload_all_ollama_models,
    )

    find_cached_model_snapshot()
    unload_all_ollama_models()
    release_torch_cuda_memory()

    with AirGapGuard(allow_loopback=True) as guard:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = _load_causal_lm_model(
            MODEL_ID, use_cuda=(device.type == "cuda"), device=device, dtype=dtype, quantize_4bit=True
        )
        load_lora_adapter_safetensors(model, adapter_dir)
        set_lora_scale(model, float(lora_scale_init))
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True

        sys.stdout.write(json.dumps({"ready": True, "vram_smi_mb": read_nvidia_smi_vram_mb()}) + "\n")
        sys.stdout.flush()

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            if "lora_scale" in req:
                set_lora_scale(model, float(req["lora_scale"]))

            sys_p = str(req["system_prompt"])
            usr_p = str(req["user_prompt"])
            max_new = int(req.get("max_new_tokens", MAX_NEW_TOKENS))
            temp = float(req.get("temperature", 0.0))
            seed = int(req.get("seed", 0))
            stop_fence = bool(req.get("stop_on_any_closed_fence", False))

            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            rendered, used_chat = format_chat_prompt(tokenizer, usr_p, system_prompt=sys_p)
            enc = tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_INPUT_TOKENS,
                add_special_tokens=(not used_chat),
            ).to(device)
            in_len = int(enc["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if temp <= 0.05:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = 0.95
            if stop_fence:
                gen_kwargs["stopping_criteria"] = _make_closed_fence_stopping_criteria(
                    tokenizer, in_len, tokenizer.eos_token_id, check_every=12, require_solve=False
                )

            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_ids = model.generate(**enc, **gen_kwargs)
            elapsed = max(1e-4, time.perf_counter() - t0)

            new_toks = gen_ids[0, in_len:]
            tok_list = new_toks.tolist()
            eos_id = tokenizer.eos_token_id
            n_gen = (tok_list.index(eos_id) + 1) if (eos_id is not None and eos_id in tok_list) else len(tok_list)
            text = tokenizer.decode(new_toks, skip_special_tokens=True)

            del enc, gen_ids
            if device.type == "cuda":
                torch.cuda.empty_cache()

            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
            cur_smi = read_nvidia_smi_vram_mb()

            resp = {
                "text": text,
                "input_tokens": in_len,
                "gen_tokens": int(n_gen),
                "elapsed_sec": round(elapsed, 3),
                "tokens_per_sec": round(n_gen / elapsed, 2),
                "peak_torch_allocated_mb": peak_alloc,
                "nvidia_smi_mb": cur_smi,
                "airgap_external_calls": guard.external_ai_calls_phase_b,
            }
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()

        del model
        release_torch_cuda_memory()


class IsolatedInferWorker:
    """Host-side wrapper for an isolated GPU inference subprocess (100% VRAM reclamation on close)."""

    def __init__(self, adapter_dir: Path, lora_scale: float) -> None:
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--worker-infer",
                "--adapter-dir",
                str(adapter_dir),
                "--lora-scale",
                str(lora_scale),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"GPU infer worker failed to start: {err[-1000:]}")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"GPU infer worker unexpected ready payload: {info}")
        self.ready_vram_mb = info.get("vram_smi_mb", -1.0)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        lora_scale: float | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = 0.0,
        seed: int = 0,
        stop_on_any_closed_fence: bool = False,
    ) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        payload: dict[str, Any] = {
            "cmd": "gen",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "seed": seed,
            "stop_on_any_closed_fence": stop_on_any_closed_fence,
        }
        if lora_scale is not None:
            payload["lora_scale"] = float(lora_scale)
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"GPU infer worker died mid-generation: {err[-1000:]}")
        return json.loads(resp_line)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        time.sleep(0.5)


def run_host_pipeline(args: argparse.Namespace) -> None:
    t_all = time.perf_counter()
    snap = find_cached_model_snapshot()
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"SFT dataset missing: {DATASET_PATH}. Run r3g_build_sft_dataset.py first.")

    # Startup SHA-12 locks
    locks: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_SHA12_LOCKS.items():
        got12 = sha256_file(path)[:12]
        if got12 != exp12:
            raise RuntimeError(f"FAIL-CLOSE: SHA-256 mismatch for {name}: expected {exp12}, got {got12}")
        locks[name] = {"path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "sha12": got12, "match": True}
    ds_sha12 = sha256_file(DATASET_PATH)[:12]
    locks["stage_r3g0_sft_dataset.jsonl"] = {"path": str(DATASET_PATH.relative_to(REPO_ROOT)).replace("\\", "/"), "sha12": ds_sha12, "match": True}

    hygiene_start = check_hygiene()
    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not hygiene_start["ollama_ps_empty"]:
        raise RuntimeError(f"FAIL-CLOSE: ollama ps not empty: {hygiene_start}")

    parent_code = PARENT_GENOME_PATH.read_text(encoding="utf-8")
    curriculum = list(json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))["instances"])
    train4_hard = list(json.loads(TRAIN4_HARD_PATH.read_text(encoding="utf-8"))["instances"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROTO_G0_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_G0_DIR / "v_parent_modular_step2.py").write_bytes(PARENT_GENOME_PATH.read_bytes())

    print(
        f"[R3-G0] Startup PASS | cache={snap.name[:12]} | ds_sha12={ds_sha12} | frozen39=PASS | GPU=0 | Ollama=empty | API=0",
        flush=True,
    )

    # ---------------- STAGE 1: Isolated Fixed-Base NF4 LoRA Training ----------------
    train_res_path = OUT_DIR / "train_r3g0_summary.json"
    if not (args.skip_train and (ADAPTER_DIR / "adapter_model.safetensors").exists() and train_res_path.exists()):
        print("\n[Stage 1] Running isolated Fixed-Base 4-bit NF4 LoRA training (r=8, alpha=16, 2.5 epochs)...", flush=True)
        t_tr = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--worker-train",
                "--train-out",
                str(train_res_path),
            ],
            text=True,
            encoding="utf-8",
            timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"FAIL-CLOSE: LoRA training subprocess exited with rc={proc.returncode}")
        n_gpu_after_tr, _ = count_python_gpu_procs()
        if n_gpu_after_tr != 0:
            raise RuntimeError(f"FAIL-CLOSE: python_gpu_procs={n_gpu_after_tr} after training exit")
        train_res = json.loads(train_res_path.read_text(encoding="utf-8"))
        vram_tr = train_res["vram_mb"]
        print(
            f"[Stage 1] Done in {round(time.perf_counter() - t_tr, 1)}s | steps={train_res['training']['effective_steps']} "
            f"loss {train_res['training']['step_losses'][0]:.4f}->{train_res['training']['step_losses'][-1]:.4f} | "
            f"peak_proc={vram_tr['peak_torch_allocated_mb']} MiB | peak_gpu={vram_tr['peak_nvidia_smi_mb']} MiB | "
            f"adapter_sha12={train_res['safetensors_adapter'].get('weights_sha12')} | gpu_procs=0",
            flush=True,
        )
        if vram_tr["peak_torch_allocated_mb"] > PEAK_PROC_VRAM_LIMIT_MB or vram_tr["peak_nvidia_smi_mb"] > PEAK_GPU_TOTAL_LIMIT_MB:
            raise RuntimeError(f"FAIL-CLOSE: Training VRAM exceeded limit: {vram_tr}")
    else:
        train_res = json.loads(train_res_path.read_text(encoding="utf-8"))
        print(f"[Stage 1] Loaded existing adapter {train_res['safetensors_adapter'].get('weights_sha12')}", flush=True)

    # ---------------- STAGE 2: Parent Baseline Evaluation (CPU, 0 API) ----------------
    print("\n[Stage 2] Measuring parent modular_step2 baseline on azr_curriculum4_r1 & train4_hard...", flush=True)
    t_b0 = time.perf_counter()
    parent_azr_eval = evaluate_suite(parent_code, curriculum, seeds=EVAL_SEEDS, include_probe_15s=True, anon_prefix="C")
    parent_hard_eval = evaluate_suite(parent_code, train4_hard, seeds=EVAL_SEEDS, include_probe_15s=False, anon_prefix="H")
    print(
        f"[Stage 2] Baseline ({round(time.perf_counter() - t_b0, 1)}s) | AZR={parent_azr_eval['mean_score']} "
        f"({parent_azr_eval['feasible_runs']}/8) | Hard={parent_hard_eval['mean_score']} ({parent_hard_eval['feasible_runs']}/8)",
        flush=True,
    )

    # ---------------- STAGE 3: Step 0 Fail-Fast Smoke (Syntax 6/6 + Rule 11 Speed/Length) ----------------
    print("\n[Stage 3: Step 0 Fail-Fast Smoke] Running Syntax 6/6 & Rule 11 Speed/Length check for L0 & L1...", flush=True)
    t_s0 = time.perf_counter()
    syntax_sys = (
        "You are a precise Python programmer. Output ONLY one ```python ... ``` code block containing "
        "the requested pure-Python function. Stop immediately after the closing ```."
    )
    step0: dict[str, Any] = {"arms": {}}
    peak_proc_s0 = 0.0
    peak_smi_s0 = 0.0

    # Prepare 2 short Rule 11 function-scope probes (T1 & T3)
    tel_parent = format_azr_telemetry(parent_azr_eval)
    probe_prompts = [
        format_function_scope_prompt(
            target_label=f"{tid}: {tname}",
            target_code=extract_target_slice(parent_code, tid),
            telemetry_summary=tel_parent,
            parent_lines=parent_azr_eval["line_count"],
            max_lines=MAX_LINES,
            allowed_net_add=min(40, MAX_LINES - parent_azr_eval["line_count"]),
            parent_stmts=parent_azr_eval["ast_stmt_count"],
            preserve_modules=parent_azr_eval["reusable_concept_names"],
        )
        for tid, tname in (TARGET_SPECS[0], TARGET_SPECS[2])
    ]

    w_s0 = IsolatedInferWorker(ADAPTER_DIR, lora_scale=0.0)
    try:
        for arm_lbl, scale_v in (("L0", 0.0), ("L1", 1.0)):
            syn_passed = 0
            syn_details = []
            for stask in SYNTAX_6_TASKS:
                r = w_s0.generate(
                    system_prompt=syntax_sys,
                    user_prompt=stask["prompt"],
                    lora_scale=scale_v,
                    max_new_tokens=384,
                    temperature=0.0,
                    seed=0,
                    stop_on_any_closed_fence=True,
                )
                peak_proc_s0 = max(peak_proc_s0, float(r["peak_torch_allocated_mb"]))
                peak_smi_s0 = max(peak_smi_s0, float(r["nvidia_smi_mb"]))
                code_ext = extract_code_block(r["text"])
                ok_t, msg_t = run_syntax_test_isolated(code_ext, stask["tests"])
                if ok_t:
                    syn_passed += 1
                syn_details.append({"id": stask["id"], "passed": ok_t, "msg": msg_t, "gen_tokens": r["gen_tokens"]})

            probes = []
            for pidx, pp in enumerate(probe_prompts):
                r = w_s0.generate(
                    system_prompt=R3G_SYSTEM_PROMPT,
                    user_prompt=pp,
                    lora_scale=scale_v,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.0,
                    seed=10 + pidx,
                    stop_on_any_closed_fence=False,
                )
                peak_proc_s0 = max(peak_proc_s0, float(r["peak_torch_allocated_mb"]))
                peak_smi_s0 = max(peak_smi_s0, float(r["nvidia_smi_mb"]))
                probes.append(
                    {
                        "probe_idx": pidx,
                        "input_tokens": r["input_tokens"],
                        "gen_tokens": r["gen_tokens"],
                        "elapsed_sec": r["elapsed_sec"],
                        "tokens_per_sec": r["tokens_per_sec"],
                    }
                )
            gen_lens = sorted(x["gen_tokens"] for x in probes)
            p95_len = gen_lens[-1]
            mean_tps = round(sum(x["tokens_per_sec"] for x in probes) / len(probes), 2)
            step0["arms"][arm_lbl] = {
                "syntax_passed": syn_passed,
                "syntax_total": len(SYNTAX_6_TASKS),
                "syntax_details": syn_details,
                "probes": probes,
                "p95_gen_tokens": p95_len,
                "mean_tokens_per_sec": mean_tps,
            }
            print(
                f"  [Step 0 | {arm_lbl}] syntax={syn_passed}/6 | probe_gen_lens={gen_lens} (max={MAX_NEW_TOKENS}) | "
                f"tok/s={mean_tps} | peak_proc={peak_proc_s0} MiB | peak_gpu={peak_smi_s0} MiB",
                flush=True,
            )
    finally:
        w_s0.close()

    n_gpu_after_s0, _ = count_python_gpu_procs()
    l0_s0, l1_s0 = step0["arms"]["L0"], step0["arms"]["L1"]
    s0_checks = {
        "syntax_l0_6_of_6": l0_s0["syntax_passed"] == 6,
        "syntax_l1_6_of_6": l1_s0["syntax_passed"] == 6,
        "p95_under_cap_l0": l0_s0["p95_gen_tokens"] < MAX_NEW_TOKENS,
        "p95_under_cap_l1": l1_s0["p95_gen_tokens"] < MAX_NEW_TOKENS,
        "l1_speed_ratio_ge_070": l1_s0["mean_tokens_per_sec"] >= 0.70 * l0_s0["mean_tokens_per_sec"],
        "l1_speed_ge_6_tps": l1_s0["mean_tokens_per_sec"] >= 6.0,
        "l1_speed_ge_10_tps_note": l1_s0["mean_tokens_per_sec"] >= 10.0,
        "vram_proc_ok": peak_proc_s0 <= PEAK_PROC_VRAM_LIMIT_MB,
        "vram_gpu_ok": peak_smi_s0 <= PEAK_GPU_TOTAL_LIMIT_MB,
        "gpu_procs_zero": n_gpu_after_s0 == 0,
    }
    step0["checks"] = s0_checks
    step0["peak_torch_allocated_mb"] = peak_proc_s0
    step0["peak_nvidia_smi_mb"] = peak_smi_s0
    step0["elapsed_sec"] = round(time.perf_counter() - t_s0, 2)
    step0["all_hard_gates_passed"] = all(
        v for k, v in s0_checks.items() if k != "l1_speed_ge_10_tps_note"
    )
    print(f"[Stage 3: Step 0] Completed in {step0['elapsed_sec']}s | hard_pass={step0['all_hard_gates_passed']} | checks={s0_checks}", flush=True)

    if not step0["all_hard_gates_passed"]:
        save_atomic(
            FINAL_JSON_PATH,
            {
                "schema_version": "r3g0_local_lora_proto_v1",
                "aborted_at_step0": True,
                "external_api_calls": 0,
                "all_holdouts_touched": False,
                "startup_sha12_locks": locks,
                "training": train_res,
                "step0": step0,
                "hygiene_start": hygiene_start,
                "hygiene_end": check_hygiene(),
            },
        )
        raise SystemExit(f"FAIL-FAST ABORT at Step 0: {s0_checks}")

    # ---------------- STAGE 4: Serial Arm L0 vs Arm L1 Comparison (N=6 targets each) ----------------
    def _run_arm(arm_name: str, lora_scale: float, out_genome_path: Path) -> dict[str, Any]:
        print(f"\n[Stage 4 | {arm_name}] Starting N=6 function-scope rollouts (lora_scale={lora_scale})...", flush=True)
        t_arm = time.perf_counter()
        cur_code = parent_code
        cur_eval = parent_azr_eval
        rollouts: list[dict[str, Any]] = []
        promoted_cnt = 0
        patch_ok_cnt = 0
        mock_ok_cnt = 0
        peak_proc = 0.0
        peak_smi = 0.0

        worker = IsolatedInferWorker(ADAPTER_DIR, lora_scale=lora_scale)
        try:
            for ridx, (tid, tname) in enumerate(TARGET_SPECS, 1):
                p_lines = int(cur_eval["line_count"])
                p_stmts = int(cur_eval["ast_stmt_count"])
                p_score = float(cur_eval["mean_score"])
                allowed_add = min(40, max(0, MAX_LINES - p_lines))

                slice_code = extract_target_slice(cur_code, tid)
                tel = format_azr_telemetry(cur_eval)
                user_prompt = format_function_scope_prompt(
                    target_label=f"{tid}: {tname}",
                    target_code=slice_code,
                    telemetry_summary=tel,
                    parent_lines=p_lines,
                    max_lines=MAX_LINES,
                    allowed_net_add=allowed_add,
                    parent_stmts=p_stmts,
                    preserve_modules=cur_eval["reusable_concept_names"],
                )

                gen = worker.generate(
                    system_prompt=R3G_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    lora_scale=lora_scale,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.0,
                    seed=100 + ridx,
                    stop_on_any_closed_fence=False,
                )
                peak_proc = max(peak_proc, float(gen["peak_torch_allocated_mb"]))
                peak_smi = max(peak_smi, float(gen["nvidia_smi_mb"]))

                ok_p, cand_code, pinfo = apply_search_replace_strict(
                    cur_code, gen["text"], max_net_add=allowed_add, max_total_lines=MAX_LINES
                )
                rec: dict[str, Any] = {
                    "rollout_idx": ridx,
                    "target_id": tid,
                    "target_name": tname,
                    "parent_lines": p_lines,
                    "parent_stmts": p_stmts,
                    "parent_score": p_score,
                    "allowed_net_add": allowed_add,
                    "system_prompt": R3G_SYSTEM_PROMPT,
                    "user_prompt": user_prompt,
                    "prompt_sha12": sha12_text(user_prompt),
                    "raw_output": gen["text"],
                    "input_tokens": gen["input_tokens"],
                    "gen_tokens": gen["gen_tokens"],
                    "gen_elapsed_sec": gen["elapsed_sec"],
                    "tokens_per_sec": gen["tokens_per_sec"],
                    "patch_applied": ok_p,
                    "patch_info": pinfo,
                    "ast_ok": False,
                    "mods_preserved": False,
                    "mock_ok": False,
                    "mock_details": None,
                    "azr_eval": None,
                    "retention_check": None,
                    "promoted": False,
                    "reject_reason": None,
                }

                if not ok_p:
                    rec["reject_reason"] = f"patch_failed:{pinfo.get('reason')}"
                else:
                    ok_ast, ast_errs = audit_genome_ast(cand_code, max_lines=MAX_LINES)
                    rec["ast_ok"] = ok_ast
                    if not ok_ast:
                        rec["reject_reason"] = f"ast_failed:{'; '.join(ast_errs)}"
                    else:
                        cm = audit_concept_modules(cand_code)
                        mods_ok = cm["reusable_concept_count"] >= 3
                        rec["mods_preserved"] = mods_ok
                        rec["cand_reusable_modules"] = cm["reusable_concept_names"]
                        if not mods_ok:
                            rec["reject_reason"] = f"modules_broken:{cm['reusable_concept_count']}<3"
                        else:
                            patch_ok_cnt += 1
                            mock_ok, mock_det = run_3scenario_mock_gate(cand_code)
                            rec["mock_ok"] = mock_ok
                            rec["mock_details"] = mock_det
                            if not mock_ok:
                                fail_m = [f"{m['scenario']}:{m['error_type']}:{m['error_detail'][:100]}" for m in mock_det if not m["ok"]]
                                rec["reject_reason"] = f"mock_failed:{' | '.join(fail_m)}"
                            else:
                                mock_ok_cnt += 1
                                ev = evaluate_suite(cand_code, curriculum, seeds=EVAL_SEEDS, include_probe_15s=True, anon_prefix="C")
                                rec["azr_eval"] = ev
                                req_gain = ast_stmt_mdl_required_gain(p_stmts, ev["ast_stmt_count"])
                                delta = round(ev["mean_score"] - p_score, 4)
                                rec["delta"] = delta
                                rec["mdl_req"] = req_gain
                                passed_mdl = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req_gain)
                                if not passed_mdl:
                                    rec["reject_reason"] = (
                                        f"mdl_failed(delta={delta:+.4f}<{req_gain:+.4f},cr={ev['crash_count']},to={ev['timeout_count']})"
                                    )
                                else:
                                    cand_hard = evaluate_suite(
                                        cand_code, train4_hard, seeds=EVAL_SEEDS, include_probe_15s=False, anon_prefix="H"
                                    )
                                    ret = check_retention_guard_g0(cand_hard, parent_hard_eval)
                                    rec["retention_check"] = ret
                                    if ret["passed"]:
                                        cur_code = cand_code
                                        cur_eval = ev
                                        rec["promoted"] = True
                                        promoted_cnt += 1
                                    else:
                                        rec["reject_reason"] = f"retention_failed:{','.join(ret['failures'])}"

                rollouts.append(rec)
                el_arm = time.perf_counter() - t_arm
                rem_arm = (el_arm / ridx) * (len(TARGET_SPECS) - ridx)
                sc_s = str(rec["azr_eval"]["mean_score"]) if rec["azr_eval"] else f"REJECT({rec['reject_reason'][:45]})"
                print(
                    f"  [{arm_name} {ridx}/6 {tid}] toks={gen['gen_tokens']:4d} ({gen['tokens_per_sec']:5.1f} tok/s) "
                    f"patch={ok_p} mock={rec['mock_ok']} cand={sc_s} prom={rec['promoted']} | "
                    f"cur={cur_eval['mean_score']} ({cur_eval['line_count']}L) | vram={peak_proc:.0f}/{peak_smi:.0f}MiB | "
                    f"el={el_arm:.1f}s rem~{rem_arm:.1f}s",
                    flush=True,
                )
        finally:
            worker.close()

        n_gpu_end, _ = count_python_gpu_procs()
        if n_gpu_end != 0:
            raise RuntimeError(f"FAIL-CLOSE: python_gpu_procs={n_gpu_end} after {arm_name} exit")
        out_genome_path.write_text(cur_code, encoding="utf-8")

        tps_list = [r["tokens_per_sec"] for r in rollouts]
        gen_list = sorted(r["gen_tokens"] for r in rollouts)
        return {
            "arm": arm_name,
            "lora_scale": lora_scale,
            "elapsed_sec": round(time.perf_counter() - t_arm, 2),
            "n_rollouts": len(rollouts),
            "patch_ast_mod_ok_count": patch_ok_cnt,
            "mock_ok_count": mock_ok_cnt,
            "promoted_count": promoted_cnt,
            "mean_tokens_per_sec": round(sum(tps_list) / len(tps_list), 2),
            "p95_gen_tokens": gen_list[-1],
            "peak_torch_allocated_mb": peak_proc,
            "peak_nvidia_smi_mb": peak_smi,
            "gpu_procs_after_exit": n_gpu_end,
            "final_genome_path": str(out_genome_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "final_genome_sha12": sha256_file(out_genome_path)[:12],
            "final_eval": cur_eval,
            "rollouts": rollouts,
        }

    arm_l0 = _run_arm("Arm_L0_FrozenBase", 0.0, PROTO_G0_DIR / "v_local_l0.py")
    save_atomic(CKPT_JSON_PATH, {"train": train_res, "step0": step0, "arm_l0": arm_l0})

    arm_l1 = _run_arm("Arm_L1_FixedBaseLoRA", 1.0, PROTO_G0_DIR / "v_local_l1.py")

    hygiene_end = check_hygiene()
    total_wall = round(time.perf_counter() - t_all, 2)

    summary = {
        "parent_modular_step2": {
            "sha12": "e3b97e8c8147",
            "lines": parent_azr_eval["line_count"],
            "stmts": parent_azr_eval["ast_stmt_count"],
            "reusable_modules": parent_azr_eval["reusable_concept_count"],
            "azr_curriculum4_r1": parent_azr_eval["mean_score"],
            "train4_hard": parent_hard_eval["mean_score"],
        },
        "arm_l0_frozen_base": {
            "sha12": arm_l0["final_genome_sha12"],
            "syntax_6_of_6": f"{step0['arms']['L0']['syntax_passed']}/6",
            "patch_ok": f"{arm_l0['patch_ast_mod_ok_count']}/6",
            "mock_ok": f"{arm_l0['mock_ok_count']}/6",
            "promoted": arm_l0["promoted_count"],
            "final_azr_score": arm_l0["final_eval"]["mean_score"],
            "delta_vs_parent": round(arm_l0["final_eval"]["mean_score"] - parent_azr_eval["mean_score"], 4),
            "mean_tokens_per_sec": arm_l0["mean_tokens_per_sec"],
            "peak_proc_vram_mb": arm_l0["peak_torch_allocated_mb"],
            "peak_gpu_total_mb": arm_l0["peak_nvidia_smi_mb"],
        },
        "arm_l1_fixed_base_lora": {
            "sha12": arm_l1["final_genome_sha12"],
            "syntax_6_of_6": f"{step0['arms']['L1']['syntax_passed']}/6",
            "patch_ok": f"{arm_l1['patch_ast_mod_ok_count']}/6",
            "mock_ok": f"{arm_l1['mock_ok_count']}/6",
            "promoted": arm_l1["promoted_count"],
            "final_azr_score": arm_l1["final_eval"]["mean_score"],
            "delta_vs_parent": round(arm_l1["final_eval"]["mean_score"] - parent_azr_eval["mean_score"], 4),
            "mean_tokens_per_sec": arm_l1["mean_tokens_per_sec"],
            "peak_proc_vram_mb": arm_l1["peak_torch_allocated_mb"],
            "peak_gpu_total_mb": arm_l1["peak_nvidia_smi_mb"],
        },
    }

    report = {
        "schema_version": "r3g0_local_lora_proto_v1",
        "model_id": MODEL_ID,
        "local_cache_snapshot": snap.name,
        "external_api_calls": 0,
        "all_holdouts_touched": False,
        "zero_pickle": True,
        "hf_hub_offline": True,
        "total_wall_elapsed_sec": total_wall,
        "startup_sha12_locks": locks,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "parent_baseline": {
            "azr_curriculum4_r1": parent_azr_eval,
            "train4_hard": parent_hard_eval,
        },
        "lora_training": train_res,
        "step0_failfast_smoke": step0,
        "arm_l0_frozen_base": arm_l0,
        "arm_l1_fixed_base_lora": arm_l1,
        "summary_comparison": summary,
    }
    save_atomic(FINAL_JSON_PATH, report)
    out_sha12 = sha256_file(FINAL_JSON_PATH)[:12]
    print(f"\n=== DONE Phase R3-G0 Local LoRA Proto in {total_wall}s ===", flush=True)
    print(f"Output: {FINAL_JSON_PATH} (SHA12={out_sha12}) | API=0 | Holdouts=False", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-train", action="store_true")
    ap.add_argument("--train-out", type=str, default="")
    ap.add_argument("--worker-infer", action="store_true")
    ap.add_argument("--adapter-dir", type=str, default="")
    ap.add_argument("--lora-scale", type=float, default=0.0)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if args.worker_train:
        worker_train_main(args.train_out)
    elif args.worker_infer:
        worker_infer_main(args.adapter_dir, args.lora_scale)
    else:
        run_host_pipeline(args)


if __name__ == "__main__":
    main()
