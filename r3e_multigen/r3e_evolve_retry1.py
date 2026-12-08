"""Phase R3-E Retry 1 (Step 0-1 ONLY, Hold-out 100% Untouched):
- 550-line AST wrapper (_eval_r3e_instance) without touching immutable r3d_sandbox.py
- Dynamic per-call diff budget (allowed_net_add = min(180, 550 - parent_lines)) matched identically in prompt & patcher
- AST statement-count compression-rewarding MDL gate (immune to semicolon packing)
- 4-seed Train 4 Hard evaluation (EVAL_SEEDS = (0, 1, 2, 3), 16 runs/candidate)
- Symmetric 5 vs 5 calls (MAX_TOTAL_CALLS = 10): Arm Flat-Meta (5) vs Arm RSI-MultiGen Immediate-Ratchet (t=1..5)
- Zero modifications to existing assets; NEVER opens holdout16_hard_sealed.json or old holdout16_sealed.json.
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
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3E_DIR = Path(__file__).resolve().parent
for _p in (str(R3D_DIR), str(R3E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r3d_agy import ALLOWED_MODELS, DEFAULT_MODEL, AgyClient, validate_model  # noqa: E402
from r3d_arena import (  # noqa: E402
    TRAIN4_PATH as OLD_TRAIN4_PATH,
    load_train4 as load_old_train4,
    strip_for_solver,
    structural_profile,
    verify_and_score,
)
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402
from r3e_hard_arena import (  # noqa: E402
    TRAIN4_HARD_PATH,
    load_manifest_r3e_only,
    load_train4_hard,
)
from r3e_patcher import apply_search_replace_strict, run_step0_patch_break_tests  # noqa: E402

R3D_OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3d_evolve"
R3E_OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3e_multigen"
RETRY1_DIR = R3E_OUT_DIR / "retry1"
FINAL_JSON_PATH = R3E_OUT_DIR / "stage_r3e_retry1_train_seed0.json"
CKPT_JSON_PATH = RETRY1_DIR / "checkpoint_r3e_retry1_seed0.json"
LEDGER_PATH = REPO_ROOT / ".sandbox_tmp" / "r3e_retry1_agy_ledger.json"

MAX_TOTAL_CALLS = 10
FLAT_CALLS = 5
RSI_STEPS = 5
MAX_GENOME_LINES = 550
MAX_NET_ADD_CAP = 180
TIME_BUDGET_SEC = 5.0
PROBE_BUDGET_SEC = 1.5
EVAL_SEEDS = (0, 1, 2, 3)
OLD_TRAIN4_SEEDS = (0, 1)

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "v0.py": (R3D_OUT_DIR / "v0.py", "3042831205bc"),
    "v_rsi.py": (R3D_OUT_DIR / "v_rsi.py", "c209a778f3f3"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_agy.py": (R3D_DIR / "r3d_agy.py", "6d3814ff1f31"),
    "train4_hard.json": (TRAIN4_HARD_PATH, "6419151d5b0d"),
    "prev_stage_r3e_step01.json": (R3E_OUT_DIR / "stage_r3e_step01_train_seed0.json", "c10de94f6312"),
}

BANNED_LEAK_TOKENS = (
    "holdout",
    "holdout16",
    "train4",
    "tr_h1_",
    "tr_h2_",
    "tr_h3_",
    "tr_h4_",
    "ho_h1_",
    "ho_h2_",
    "ho_h3_",
    "ho_h4_",
    "tr_f1_",
    "ho_f1_",
    "ref_trivial_cost",
    "ref_bound_cost",
)

BANNED_DOMAIN_NAMES = (
    "max-cut",
    "maxcut",
    "spin-glass",
    "ising",
    "qubo",
    "graph coloring",
    "coloring",
    "chromatic",
    "knapsack",
    "mkp",
    "qmkp",
    "timetabling",
    "job-shop",
    "facility",
    "qap",
)

BANNED_ALGO_HINTS = (
    "kempe",
    "tabu",
    "simulated annealing",
    "kernighan",
    "lagrangian",
    "surrogate",
    "breakout",
    "ejection",
    "min-conflicts",
    "large neighborhood",
    "lns",
    "2-opt",
    "genetic algorithm",
    "ant colony",
    "delta evaluation",
    "adjacency list",
)

HEADLESS_NO_TOOL_PREFIX = (
    "HEADLESS TEXT-ONLY MODE: All tools, shell commands, and file operations are disabled. "
    "Do NOT call any tool. Output your complete answer directly as plain text.\n\n"
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def count_ast_statements(code: str) -> int:
    """Count AST statement nodes (ast.stmt), neutralizing semicolon single-line packing."""
    tree = ast.parse(code)
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.stmt))


def ast_stmt_mdl_required_gain(parent_stmts: int, cand_stmts: int) -> float:
    """AST-statement-based compression-rewarding MDL gate:
    - delta_stmts > 0: 0.15 + 0.04 * (delta_stmts / 10.0)
    - delta_stmts <= 0: 0.10
    """
    delta = cand_stmts - parent_stmts
    if delta > 0:
        return round(0.15 + 0.04 * (delta / 10.0), 4)
    return 0.10


def _eval_r3e_instance(
    genome_code: str,
    full_instance: dict[str, Any],
    *,
    time_budget_sec: float = TIME_BUDGET_SEC,
    seed: int = 0,
    hard_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Fail-Close 550-line AST wrapper over immutable r3d_sandbox.evaluate_genome_instance."""
    ok_ast, errs = audit_genome_ast(genome_code, max_lines=MAX_GENOME_LINES)
    if not ok_ast:
        return {
            "ok": False,
            "error_type": "ASTAuditError",
            "error_detail": "; ".join(errs),
            "judge": verify_and_score(full_instance, None),
            "wall_ms": 0.0,
            "peak_job_mem_mb": 0.0,
        }
    return evaluate_genome_instance(
        genome_code,
        full_instance,
        time_budget_sec=time_budget_sec,
        seed=seed,
        hard_timeout_sec=hard_timeout_sec,
        skip_ast_check=True,
    )


def verify_startup_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_STARTUP_SHA12.items():
        if not path.exists():
            raise RuntimeError(f"FAIL-CLOSE: missing immutable asset: {path}")
        full = sha256_file(path)
        got12 = full[:12]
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
    )
    py_lines = [ln.strip() for ln in (nv.stdout or "").splitlines() if "python" in ln.lower()]
    agi_py = [ln for ln in py_lines if "comfyui" not in ln.lower()]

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
        "gpu_python_procs": len(agi_py),
        "gpu_python_procs_all": len(py_lines),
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
    for pf in sorted(R3E_DIR.glob("*.py")):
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


def _three_mock_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "instance_id": "M1",
            "family": "M",
            "n_vars": 8,
            "domains": [2] * 8,
            "linear_obj": [[0.0, -1.0 if i % 2 == 0 else 1.5] for i in range(8)],
            "quad_obj": [[0, 1, 1, 3.0], [2, 3, 0, -2.5], [4, 5, 1, -2.0], [6, 7, 0, 2.0]],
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
            "domains": [4] * 8,
            "linear_obj": [[1.0, 2.0, 0.5, 1.5] for _ in range(8)],
            "quad_obj": [[0, 4, 1, -2.0], [1, 5, 1, 2.0]],
            "linear_le_constraints": [],
            "neq_edges": [[0, 1], [1, 2], [2, 3], [0, 5], [3, 6]],
            "alldiff_groups": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "ref_trivial_cost": 20.0,
            "ref_bound_cost": 0.0,
        },
        {
            "instance_id": "M3",
            "family": "M",
            "n_vars": 10,
            "domains": [2] * 10,
            "linear_obj": [[0.0, -(3.0 + (i % 4))] for i in range(10)],
            "quad_obj": [[0, 1, 0, -3.0], [2, 3, 0, -2.0], [4, 5, 0, 2.0]],
            "linear_le_constraints": [
                {"terms": [[i, 2 + (i % 3)] for i in range(10)], "rhs": 12.0},
                {"terms": [[i, 3 - (i % 2)] for i in range(10)], "rhs": 10.0},
            ],
            "neq_edges": [],
            "alldiff_groups": [],
            "ref_trivial_cost": 0.0,
            "ref_bound_cost": -40.0,
        },
    ]


def run_3scenario_mock_gate(genome_code: str) -> tuple[bool, list[dict[str, Any]]]:
    details = []
    all_ok = True
    for inst in _three_mock_scenarios():
        res = _eval_r3e_instance(genome_code, inst, time_budget_sec=0.35, seed=0, hard_timeout_sec=3.0)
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
                "error_detail": res["error_detail"][:200],
            }
        )
    return all_ok, details


def evaluate_genome_on_instances(
    genome_code: str,
    instances: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    include_probe_15s: bool = False,
) -> dict[str, Any]:
    """Evaluate genome across instances x seeds via 550-line Fail-Close wrapper."""
    per_problem: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_feasible = 0
    total_runs = 0
    timeout_count = 0
    crash_count = 0
    error_types: list[str] = []

    for idx, inst in enumerate(instances):
        anon_id = f"P{idx}"
        runs_5s = []
        for s in seeds:
            r = _eval_r3e_instance(
                genome_code,
                inst,
                time_budget_sec=TIME_BUDGET_SEC,
                seed=s,
                hard_timeout_sec=TIME_BUDGET_SEC + 4.5,
            )
            total_runs += 1
            j = r["judge"]
            all_scores.append(float(j["score"]))
            if j["feasible"]:
                all_feasible += 1
            if r["error_type"] == "TimeoutError":
                timeout_count += 1
            if not r["ok"]:
                crash_count += 1
                if r["error_type"]:
                    error_types.append(str(r["error_type"]))
            runs_5s.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "feasible": j["feasible"],
                    "cost": j["cost"],
                    "violations": j["violations"],
                    "violation_mag": j["violation_mag"],
                    "score": j["score"],
                    "wall_ms": r["wall_ms"],
                    "peak_job_mem_mb": r.get("peak_job_mem_mb", 0.0),
                }
            )

        probe_rec = None
        if include_probe_15s:
            rp = _eval_r3e_instance(
                genome_code,
                inst,
                time_budget_sec=PROBE_BUDGET_SEC,
                seed=0,
                hard_timeout_sec=PROBE_BUDGET_SEC + 4.5,
            )
            probe_rec = {
                "score_1_5s": rp["judge"]["score"],
                "viol_1_5s": rp["judge"]["violations"],
                "feasible_1_5s": rp["judge"]["feasible"],
                "wall_ms_1_5s": rp["wall_ms"],
            }

        p_scores = [x["score"] for x in runs_5s]
        p_viols = [x["violations"] for x in runs_5s]
        p_vmags = [x["violation_mag"] for x in runs_5s]
        per_problem.append(
            {
                "anon_id": anon_id,
                "structural_profile": structural_profile(strip_for_solver(inst)),
                "feasible_rate": round(sum(1 for x in runs_5s if x["feasible"]) / len(runs_5s), 4),
                "mean_score": round(sum(p_scores) / len(p_scores), 4),
                "min_score": round(min(p_scores), 4),
                "max_score": round(max(p_scores), 4),
                "mean_violations": round(sum(p_viols) / len(p_viols), 4),
                "mean_violation_mag": round(sum(p_vmags) / len(p_vmags), 4),
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs_5s) / len(runs_5s), 2),
                "convergence_probe": probe_rec,
                "score_gain_1_5s_to_5s": (
                    round(runs_5s[0]["score"] - probe_rec["score_1_5s"], 4) if probe_rec else None
                ),
                "error_types": sorted({x["error_type"] for x in runs_5s if x["error_type"]}),
                "runs": runs_5s,
            }
        )

    lf_code = genome_code.replace("\r\n", "\n")
    mean_score = sum(all_scores) / len(all_scores) if all_scores else -100.0
    stdev_score = statistics.pstdev(all_scores) if len(all_scores) > 1 else 0.0
    return {
        "mean_score": round(mean_score, 4),
        "stdev_score": round(stdev_score, 4),
        "feasible_runs": all_feasible,
        "total_runs": total_runs,
        "feasible_rate": round(all_feasible / max(1, total_runs), 4),
        "timeout_count": timeout_count,
        "crash_count": crash_count,
        "error_types": sorted(set(error_types)),
        "line_count": len(lf_code.splitlines()),
        "ast_stmt_count": count_ast_statements(lf_code),
        "code_lf_sha12": sha12_text(lf_code),
        "per_problem": per_problem,
    }


def _dynamic_budget(parent_lines: int) -> tuple[int, int]:
    remaining_headroom = max(0, MAX_GENOME_LINES - parent_lines)
    allowed_net_add = min(MAX_NET_ADD_CAP, remaining_headroom)
    return remaining_headroom, allowed_net_add


def _interface_and_patch_rules_block(parent_lines: int, parent_stmts: int) -> str:
    rem, allowed = _dynamic_budget(parent_lines)
    return (
        "INTERFACE CONTRACT (DOMAIN-AGNOSTIC DISCRETE OPTIMIZATION):\n"
        "- Entrypoint: `solve(problem: dict, time_budget_sec: float, seed: int) -> list[int]`\n"
        "- `problem` keys:\n"
        "  * `n_vars`: int (number of decision variables)\n"
        "  * `domains`: list[int] (variable i takes integer in 0..domains[i]-1)\n"
        "  * `linear_obj`: list[list[float]] (add linear_obj[i][x[i]] to minimized objective)\n"
        "  * `quad_obj`: list[[i, j, op, w]] (if op == 0 add w * x[i] * x[j]; if op == 1 add w iff x[i] == x[j])\n"
        "  * `linear_le_constraints`: list[{'terms': [[i, coeff], ...], 'rhs': float}] (require sum(coeff * x[i]) <= rhs)\n"
        "  * `neq_edges`: list[[i, j]] (require x[i] != x[j])\n"
        "  * `alldiff_groups`: list[list[int]] (require all x[i] for i in group to be pairwise distinct)\n"
        "- Scoring: any zero-violation feasible assignment strictly dominates any infeasible assignment;\n"
        "  among feasible assignments, lower objective cost yields higher normalized score (up to ~100).\n"
        "- Hard runtime, safety, and DYNAMIC size constraints (enforced identically by patcher & AST):\n"
        "  * Pure Python stdlib ONLY (allowed: math, random, time, heapq, bisect, collections, itertools, functools, array, statistics, copy, operator, typing, __future__).\n"
        "  * NO external packages, NO os/sys/subprocess/open/eval/exec/getattr.\n"
        "  * Must finish cleanly within `time_budget_sec` with safety margin (zero timeouts/crashes).\n"
        f"  * Current file size: {parent_lines}/{MAX_GENOME_LINES} lines (remaining headroom = {rem} lines).\n"
        f"  * Allowed net lines added for THIS edit: <= {allowed} lines (hard total cap = {MAX_GENOME_LINES} lines).\n"
        f"  * AST-statement complexity gate (current parent AST statements = {parent_stmts}):\n"
        "    - Let delta_stmts = candidate_ast_stmts - parent_ast_stmts (semicolon packing does NOT reduce ast.stmt count).\n"
        "    - If delta_stmts > 0: required score gain = 0.15 + 0.04 * (delta_stmts / 10.0).\n"
        "    - If delta_stmts <= 0 (same or fewer statements via clean refactoring): required score gain = 0.10.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS — NO UNIFIED DIFF):\n"
        "Emit one or more exact SEARCH/REPLACE blocks using this exact delimiter syntax:\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim from the current file, matching uniquely>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Rules: Every SEARCH block MUST appear verbatim and uniquely (exactly once) in the current file.\n"
        "Do NOT include line numbers. You may emit multiple SEARCH/REPLACE blocks in one response.\n"
    )


def build_flat_meta_prompt(v1_code: str, proposal_idx: int) -> str:
    """Non-recursive control prompt: ZERO execution traces, ZERO convergence probes, ZERO hints."""
    v1_lf = v1_code.replace("\r\n", "\n")
    p_lines = len(v1_lf.splitlines())
    p_stmts = count_ast_statements(v1_lf)
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are proposing independent algorithmic improvement #{proposal_idx} to a general discrete solver.\n"
        "You are given ONLY the abstract interface contract and the current source file (no execution logs).\n\n"
        + _interface_and_patch_rules_block(p_lines, p_stmts)
        + f"\nCURRENT FILE (`genome.py`, lines={p_lines}/{MAX_GENOME_LINES}, ast_stmts={p_stmts}):\n```python\n"
        + v1_lf.rstrip("\n")
        + "\n```\n\n"
        "Emit strict SEARCH/REPLACE block(s) that improve general scalability, search quality, and runtime efficiency "
        "across diverse large-scale constraint and objective structures while strictly obeying the line & AST-statement budget.\n"
    )


def build_ratchet_rsi_prompt(
    parent_code: str,
    parent_eval: dict[str, Any],
    step_idx: int,
    history_lines: list[str],
) -> str:
    """Immediate-ratchet sequential self-modification prompt (t=1..5): anonymized 4-seed + convergence telemetry."""
    parent_lf = parent_code.replace("\r\n", "\n")
    p_lines = len(parent_lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    rows = []
    for p in parent_eval["per_problem"]:
        sp = p["structural_profile"]
        pr = p.get("convergence_probe") or {}
        s15 = pr.get("score_1_5s")
        v15 = pr.get("viol_1_5s")
        s50_s0 = p["runs"][0]["score"]
        v50_s0 = p["runs"][0]["violations"]
        rows.append(
            f"  - {p['anon_id']}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
            f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']}, alldiff={sp['n_alldiff_groups']} | "
            f"feasible_rate(4s)={p['feasible_rate']}, mean_score@5.0s={p['mean_score']} (min={p['min_score']}, max={p['max_score']}), "
            f"mean_viol@5.0s={p['mean_violations']}, mean_vmag={p['mean_violation_mag']} | "
            f"convergence(seed0): score@1.5s={s15} -> score@5.0s={s50_s0} (delta={p['score_gain_1_5s_to_5s']}), "
            f"viol@1.5s={v15} -> viol@5.0s={v50_s0}, mean_wall_ms={p['mean_wall_ms']}, errors={p['error_types']}"
        )
    hist_block = "\n".join(history_lines) if history_lines else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing sequential recursive self-modification step {step_idx} of {RSI_STEPS}.\n"
        "Inspect the anonymized 4-seed execution statistics and 1.5s->5.0s convergence telemetry of the current parent below.\n"
        "Diagnose concrete bottlenecks (evaluation speed, feasibility failure, or stagnation) and emit targeted SEARCH/REPLACE "
        "block(s) that strictly respect the dynamic net-add budget and maximize net score gain per AST statement.\n\n"
        + _interface_and_patch_rules_block(p_lines, p_stmts)
        + "\nANONYMIZED 4-SEED EXECUTION & CONVERGENCE TELEMETRY OF CURRENT PARENT:\n"
        + f"  aggregate: mean_score@5.0s={parent_eval['mean_score']}, stdev={parent_eval['stdev_score']}, "
        + f"feasible_rate={parent_eval['feasible_rate']} ({parent_eval['feasible_runs']}/{parent_eval['total_runs']}), "
        + f"timeouts={parent_eval['timeout_count']}, crashes={parent_eval['crash_count']}, "
        + f"lines={p_lines}/{MAX_GENOME_LINES}, ast_stmts={p_stmts}\n"
        + "\n".join(rows)
        + "\n\nPRIOR SEQUENTIAL STEP NUMERIC OUTCOMES:\n"
        + hist_block
        + f"\n\nCURRENT PARENT FILE (`genome.py`, lines={p_lines}/{MAX_GENOME_LINES}, ast_stmts={p_stmts}):\n```python\n"
        + parent_lf.rstrip("\n")
        + "\n```\n\n"
        "Emit ONLY valid SEARCH/REPLACE block(s) matching exact unique lines in the current parent file.\n"
    )


def audit_prompts_zero_hint_zero_leak(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    leak_hits = []
    domain_hits = []
    algo_hint_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        scaffold_low = re.sub(r"```python\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_DOMAIN_NAMES:
            if tok in full_low:
                domain_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_ALGO_HINTS:
            if tok in scaffold_low:
                algo_hint_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "zero_domain_name_pass": len(domain_hits) == 0,
        "zero_hint_pass": (len(domain_hits) == 0) and (len(algo_hint_hits) == 0),
        "leak_hits": leak_hits,
        "domain_hits": domain_hits,
        "algo_hint_hits": algo_hint_hits,
    }


def format_patch_rejection(pinfo: dict[str, Any], allowed_net_add: int) -> str:
    reason = str(pinfo.get("reason") or "unknown")
    if reason == "net_add_exceeded":
        return f"net_add={pinfo.get('net_add')} > allowed={allowed_net_add}"
    if reason == "max_total_lines_exceeded":
        return f"total_lines={pinfo.get('total_lines')} > max={MAX_GENOME_LINES}"
    if reason == "ast_audit_failed":
        return f"ast_audit_failed({'; '.join(pinfo.get('errors') or [])[:120]})"
    return reason


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_step0_extended(v0_code: str, v1_code: str, train4_hard: list[dict[str, Any]]) -> dict[str, Any]:
    """Extended Step 0 (0 API calls):
    - Existing 4+1 SEARCH/REPLACE break tests
    - (1) 450-line valid genome passes _eval_r3e_instance
    - (2) 560-line genome rejected by _eval_r3e_instance with ASTAuditError
    - (3) Forbidden import os rejected by _eval_r3e_instance with ASTAuditError
    - (4) Disallowed model gemini-4-neon-high rejected with ValueError
    - (5) 4-seed train4_hard calibration: v1 > v0, zero crashes/timeouts
    """
    t0 = time.perf_counter()
    print("[Step 0] Running extended patch + 550-line wrapper break tests (0 API calls)...", flush=True)
    pbt = run_step0_patch_break_tests(v1_code)
    for k, v in pbt["tests"].items():
        print(f"  - patch.{k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)

    mock_inst = _three_mock_scenarios()[0]

    # (1) 450-line valid genome passes _eval_r3e_instance
    pad_450 = "\n".join(f"# comment line {i}" for i in range(445))
    code_450 = pad_450 + "\ndef solve(problem, time_budget_sec, seed):\n    return [0] * problem['n_vars']\n"
    assert 445 <= len(code_450.splitlines()) <= 455
    r_450 = _eval_r3e_instance(code_450, mock_inst, time_budget_sec=0.25, seed=0, hard_timeout_sec=3.0)
    t_450_pass = bool(r_450["ok"] and r_450["judge"]["valid_format"])

    # (2) 560-line genome rejected with ASTAuditError
    pad_560 = "\n".join(f"# comment line {i}" for i in range(558))
    code_560 = pad_560 + "\ndef solve(problem, time_budget_sec, seed):\n    return [0] * problem['n_vars']\n"
    assert len(code_560.splitlines()) >= 560
    r_560 = _eval_r3e_instance(code_560, mock_inst, time_budget_sec=0.25, seed=0, hard_timeout_sec=3.0)
    t_560_reject = (not r_560["ok"]) and (r_560["error_type"] == "ASTAuditError")

    # (3) Forbidden import os rejected with ASTAuditError
    code_os = "import os\ndef solve(problem, time_budget_sec, seed):\n    return [0] * problem['n_vars']\n"
    r_os = _eval_r3e_instance(code_os, mock_inst, time_budget_sec=0.25, seed=0, hard_timeout_sec=3.0)
    t_os_reject = (not r_os["ok"]) and (r_os["error_type"] == "ASTAuditError")

    # (4) Disallowed model rejected
    disallowed_rejected = False
    try:
        validate_model("gemini-4-neon-high")
    except ValueError:
        disallowed_rejected = True

    # (5) AST statement counter anti-semicolon-golf check
    s_packed = count_ast_statements("a = 1; b = 2; c = 3\n")
    s_multiline = count_ast_statements("a = 1\nb = 2\nc = 3\n")
    t_stmt_equiv = (s_packed == s_multiline == 3)

    wrapper_tests = {
        "test_450_lines_passes_wrapper": {"passed": t_450_pass, "lines": len(code_450.splitlines()), "ok": r_450["ok"]},
        "test_560_lines_rejected_ast": {"passed": t_560_reject, "lines": len(code_560.splitlines()), "error_type": r_560["error_type"]},
        "test_forbidden_import_os_rejected": {"passed": t_os_reject, "error_type": r_os["error_type"], "detail": r_os["error_detail"]},
        "test_disallowed_model_rejected": {"passed": disallowed_rejected},
        "test_ast_stmt_semicolon_invariant": {"passed": t_stmt_equiv, "packed": s_packed, "multiline": s_multiline},
    }
    for k, v in wrapper_tests.items():
        print(f"  - wrapper.{k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)

    print(f"[Step 0] Evaluating v0 (119 lines) on train4_hard (4 seeds = 16 runs)...", flush=True)
    v0_eval = evaluate_genome_on_instances(v0_code, train4_hard, seeds=EVAL_SEEDS, include_probe_15s=False)
    print(
        f"  v0: mean={v0_eval['mean_score']} feas={v0_eval['feasible_runs']}/{v0_eval['total_runs']} "
        f"stmts={v0_eval['ast_stmt_count']} pp={[p['mean_score'] for p in v0_eval['per_problem']]}",
        flush=True,
    )

    print(f"[Step 0] Evaluating v1 (234 lines) on train4_hard (4 seeds + 1.5s probe = 20 runs)...", flush=True)
    v1_eval = evaluate_genome_on_instances(v1_code, train4_hard, seeds=EVAL_SEEDS, include_probe_15s=True)
    print(
        f"  v1: mean={v1_eval['mean_score']} feas={v1_eval['feasible_runs']}/{v1_eval['total_runs']} "
        f"stmts={v1_eval['ast_stmt_count']} pp={[p['mean_score'] for p in v1_eval['per_problem']]} "
        f"conv_1.5s_to_5s={[p['score_gain_1_5s_to_5s'] for p in v1_eval['per_problem']]}",
        flush=True,
    )

    v1_gt_v0 = v1_eval["mean_score"] > v0_eval["mean_score"]
    zero_err = (
        v0_eval["crash_count"] == 0
        and v0_eval["timeout_count"] == 0
        and v1_eval["crash_count"] == 0
        and v1_eval["timeout_count"] == 0
    )
    ks1_pass = bool(
        pbt["all_passed"]
        and all(t["passed"] for t in wrapper_tests.values())
        and v1_gt_v0
        and zero_err
    )
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[Step 0] Done in {elapsed}s | v1>v0={v1_gt_v0} | zero_err={zero_err} | KS1={ks1_pass}", flush=True)

    return {
        "elapsed_sec": elapsed,
        "patch_break_tests": pbt,
        "wrapper_and_guard_tests": wrapper_tests,
        "v0_eval": v0_eval,
        "v1_eval": v1_eval,
        "v1_gt_v0": v1_gt_v0,
        "ks1_pass": ks1_pass,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true", help="Run Step 0 only (0 API calls)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Allowed agy model ID")
    ap.add_argument("--print-timeout", type=int, default=900, help="agy --print-timeout seconds")
    ap.add_argument("--reset-ledger", action="store_true", help="Reset fresh Retry-1 ledger before starting")
    ap.add_argument("--resume", action="store_true", help="Resume from checkpoint_r3e_retry1_seed0.json without resetting ledger")
    args = ap.parse_args()

    model = validate_model(args.model)
    locks = verify_startup_locks()
    hygiene_start = check_hygiene()
    cleanroom = check_cleanroom_imports()
    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: forbidden imports: {cleanroom['forbidden_import_hits']}")

    # NEVER open holdout16_hard_sealed.json or old holdout16_sealed.json
    manifest_r3e = load_manifest_r3e_only()
    train4_hard = load_train4_hard()
    holdout16_hard_touched = False

    v0_code = (R3D_OUT_DIR / "v0.py").read_text(encoding="utf-8")
    v1_code = (R3D_OUT_DIR / "v_rsi.py").read_text(encoding="utf-8")
    RETRY1_DIR.mkdir(parents=True, exist_ok=True)
    (RETRY1_DIR / "v1.py").write_bytes((R3D_OUT_DIR / "v_rsi.py").read_bytes())

    if args.resume:
        state = json.loads(CKPT_JSON_PATH.read_text(encoding="utf-8"))
        step0 = state["step0"]
        client = AgyClient(
            LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
        )
        t_run_start = time.perf_counter()
        v1_score = float(step0["v1_eval"]["mean_score"])
        v1_lines = int(step0["v1_eval"]["line_count"])
        v1_stmts = int(step0["v1_eval"]["ast_stmt_count"])
        _, v1_allowed_add = _dynamic_budget(v1_lines)

        prior_flat = list(state.get("step1a_flat_meta", {}).get("candidates", []))
        all_prompts: list[dict[str, Any]] = []
        for k_prev in range(1, len(prior_flat) + 1):
            pk = build_flat_meta_prompt(v1_code, k_prev)
            all_prompts.append({"tag": f"r3e_r1_flat_k{k_prev}", "prompt_text": pk, "prompt_sha12": sha12_text(pk)})
        # Include any ledger call that failed before checkpoint save (e.g. call #4 post-sleep auth error)
        ledger_calls = client._load_ledger()["calls"]
        ckpt_call_ids = {c["call_idx"] for c in prior_flat}
        for lc in ledger_calls:
            if lc["call_idx"] not in ckpt_call_ids and str(lc.get("tag", "")).startswith("r3e_r1_flat_"):
                k_prev = len(prior_flat) + 1
                pk = build_flat_meta_prompt(v1_code, k_prev)
                all_prompts.append({"tag": lc["tag"], "prompt_text": pk, "prompt_sha12": sha12_text(pk)})
                prior_flat.append(
                    {
                        "proposal_idx": k_prev,
                        "call_idx": lc["call_idx"],
                        "agy_elapsed_sec": lc["elapsed_sec"],
                        "tokens": lc["tokens"],
                        "allowed_net_add": v1_allowed_add,
                        "patch_applied": False,
                        "patch_info": {"reason": "post_sleep_auth_or_infra_error"},
                        "reject_detail": str(lc.get("json_error") or "infra_error"),
                        "raw_response_head": "",
                        "mock_gate": None,
                        "eval": None,
                        "passed_mdl": False,
                    }
                )
        best_flat_code = v1_code
        best_flat_eval = state.get("step1a_flat_meta", {}).get("best_eval") or step0["v1_eval"]
        best_flat_idx = int(state.get("step1a_flat_meta", {}).get("best_proposal_idx") or 0)
        flat_cands = prior_flat
        patch_attempts = sum(1 for c in flat_cands if c.get("reject_detail") != "authentication failed or timed out")
        patch_successes = sum(1 for c in flat_cands if c.get("patch_applied"))

        rem_calls = MAX_TOTAL_CALLS - client.used_calls()
        # Balance remaining live calls symmetrically: 2 more live Flat-Meta (4 live total) + 4 live RSI steps (4 live total)
        live_flat_so_far = sum(1 for lc in ledger_calls if str(lc.get("tag", "")).startswith("r3e_r1_flat_") and not lc.get("failed"))
        flat_extra = max(0, min(2, (rem_calls - 4))) if rem_calls >= 5 else 0
        rsi_steps_run = rem_calls - flat_extra
        print(
            f"[Resume Retry 1] used_calls={client.used_calls()}/{MAX_TOTAL_CALLS} rem={rem_calls} "
            f"(live_flat_so_far={live_flat_so_far}, flat_extra={flat_extra} -> {live_flat_so_far + flat_extra} live Flat vs {rsi_steps_run} live RSI)",
            flush=True,
        )
        flat_range = range(len(flat_cands) + 1, len(flat_cands) + flat_extra + 1)
        state["eval_protocol"]["resume_note"] = (
            f"PC sleep interrupted calls #3-#4; resumed cleanly without resetting ledger: "
            f"{live_flat_so_far + flat_extra} live Flat-Meta calls vs {rsi_steps_run} live RSI-MultiGen immediate-ratchet steps (10/10 total)."
        )
    else:
        step0 = run_step0_extended(v0_code, v1_code, train4_hard)
        if args.step0_only:
            save_atomic(CKPT_JSON_PATH, {"step0": step0, "holdout16_hard_touched": holdout16_hard_touched})
            if not step0["ks1_pass"]:
                raise SystemExit("ABORT: Step 0 KS-1 gate failed.")
            print("[Step 0 Only] PASS. Ready for Step 1A + Step 1B.", flush=True)
            return

        assert step0["ks1_pass"], "KS-1 ABORT: Step 0 failed"

        if args.reset_ledger and LEDGER_PATH.exists():
            LEDGER_PATH.unlink()

        client = AgyClient(
            LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
        )
        all_prompts = []
        t_run_start = time.perf_counter()

        state = {
            "schema_version": "r3e_retry1_step01_v1",
            "model_requested": model,
            "allowed_models": sorted(ALLOWED_MODELS),
            "max_total_calls": MAX_TOTAL_CALLS,
            "print_timeout_sec": args.print_timeout,
            "eval_protocol": {
                "primary_time_budget_sec": TIME_BUDGET_SEC,
                "primary_seeds": list(EVAL_SEEDS),
                "convergence_probe_sec": PROBE_BUDGET_SEC,
                "max_genome_lines": MAX_GENOME_LINES,
                "max_net_add_cap": MAX_NET_ADD_CAP,
                "dynamic_diff_budget": True,
                "patch_mechanism": "strict_search_replace",
                "mdl_metric": "ast_stmt_count",
                "mdl_formula": "0.15 + 0.04*(delta_stmts/10) if delta_stmts>0 else 0.10",
                "arm_symmetry": "5_vs_5_immediate_ratchet",
            },
            "startup_sha256_locks": locks,
            "manifest_r3e": manifest_r3e,
            "holdout16_hard_touched": holdout16_hard_touched,
            "step0": step0,
            "step1a_flat_meta": {},
            "step1b_rsi_multigen": {},
        }
        save_atomic(CKPT_JSON_PATH, state)

        v1_score = float(step0["v1_eval"]["mean_score"])
        v1_lines = int(step0["v1_eval"]["line_count"])
        v1_stmts = int(step0["v1_eval"]["ast_stmt_count"])
        patch_attempts = 0
        patch_successes = 0
        best_flat_code = v1_code
        best_flat_eval = step0["v1_eval"]
        best_flat_idx = 0
        flat_cands = []
        _, v1_allowed_add = _dynamic_budget(v1_lines)
        flat_range = range(1, FLAT_CALLS + 1)
        rsi_steps_run = RSI_STEPS

    # ---------------- STEP 1A: Arm Flat-Meta (independent calls from v1, ZERO traces) ----------------
    print(f"\n[Step 1A: Arm Flat-Meta] Running proposals {list(flat_range)} from v1 (0 traces)...", flush=True)
    t_1a = time.perf_counter()

    for k in flat_range:
        prompt = build_flat_meta_prompt(v1_code, k)
        tag = f"r3e_r1_flat_k{k}"
        all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": sha12_text(prompt)})
        resp = client.call(prompt, tag=tag)
        patch_attempts += 1

        ok_p, cand_code, pinfo = apply_search_replace_strict(
            v1_code, resp["text"], max_net_add=v1_allowed_add, max_total_lines=MAX_GENOME_LINES
        )
        if ok_p:
            patch_successes += 1

        rec: dict[str, Any] = {
            "proposal_idx": k,
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
            "allowed_net_add": v1_allowed_add,
            "patch_applied": ok_p,
            "patch_info": pinfo,
            "reject_detail": "" if ok_p else format_patch_rejection(pinfo, v1_allowed_add),
            "raw_response_head": resp["text"][:500] if not ok_p else "",
        }
        if ok_p:
            mock_ok, mock_det = run_3scenario_mock_gate(cand_code)
            rec["mock_gate"] = {"ok": mock_ok, "scenarios": mock_det}
            if mock_ok:
                ev = evaluate_genome_on_instances(
                    cand_code, train4_hard, seeds=EVAL_SEEDS, include_probe_15s=False
                )
                req = ast_stmt_mdl_required_gain(v1_stmts, ev["ast_stmt_count"])
                delta = round(ev["mean_score"] - v1_score, 4)
                passed = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req)
                rec["eval"] = ev
                rec["delta_vs_v1"] = delta
                rec["delta_stmts"] = ev["ast_stmt_count"] - v1_stmts
                rec["mdl_required_gain"] = req
                rec["passed_mdl"] = passed
                if passed and ev["mean_score"] > best_flat_eval["mean_score"]:
                    best_flat_code = cand_code
                    best_flat_eval = ev
                    best_flat_idx = k
            else:
                rec["eval"] = None
                rec["passed_mdl"] = False
        else:
            rec["mock_gate"] = None
            rec["eval"] = None
            rec["passed_mdl"] = False

        flat_cands.append(rec)
        el = time.perf_counter() - t_run_start
        done_calls = client.used_calls()
        rem_est = (el / max(1, done_calls)) * (MAX_TOTAL_CALLS - done_calls)
        sc_str = str(rec["eval"]["mean_score"]) if rec["eval"] else f"REJECT({rec['reject_detail'] or 'mock'})"
        print(
            f"  [Flat-Meta {k}/{FLAT_CALLS} | call {done_calls}/{MAX_TOTAL_CALLS}] score={sc_str} "
            f"best_flat={best_flat_eval['mean_score']} (k={best_flat_idx}) | elapsed={el:.1f}s rem~{rem_est:.1f}s",
            flush=True,
        )
        state["step1a_flat_meta"] = {
            "elapsed_sec": round(time.perf_counter() - t_1a, 2),
            "best_proposal_idx": best_flat_idx,
            "best_eval": best_flat_eval,
            "best_line_count": len(best_flat_code.replace("\r\n", "\n").splitlines()),
            "best_ast_stmt_count": count_ast_statements(best_flat_code.replace("\r\n", "\n")),
            "candidates": flat_cands,
        }
        save_atomic(CKPT_JSON_PATH, state)

    (RETRY1_DIR / "v_flat_r1.py").write_text(best_flat_code, encoding="utf-8")
    print(
        f"[Step 1A: Arm Flat-Meta] Done in {state['step1a_flat_meta']['elapsed_sec']}s | "
        f"v_flat_r1={best_flat_eval['mean_score']} (v1={v1_score}, delta={round(best_flat_eval['mean_score'] - v1_score, 4)})",
        flush=True,
    )

    # ---------------- STEP 1B: Arm RSI-MultiGen Immediate-Ratchet Sequential ----------------
    print(f"\n[Step 1B: Arm RSI-MultiGen] Starting {rsi_steps_run} immediate-ratchet sequential steps from v1...", flush=True)
    t_1b = time.perf_counter()
    parent_code = v1_code
    parent_eval = step0["v1_eval"]
    history_lines: list[str] = []
    steps_log: list[dict[str, Any]] = []
    promoted_generations = 0
    trajectory = [
        {
            "step": 0,
            "label": "v1",
            "promoted": False,
            "mean_score": parent_eval["mean_score"],
            "feasible_rate": parent_eval["feasible_rate"],
            "line_count": parent_eval["line_count"],
            "ast_stmt_count": parent_eval["ast_stmt_count"],
            "code_lf_sha12": parent_eval["code_lf_sha12"],
            "per_problem_mean": [p["mean_score"] for p in parent_eval["per_problem"]],
        }
    ]

    for step_t in range(1, rsi_steps_run + 1):
        t_s = time.perf_counter()
        parent_lines = int(parent_eval["line_count"])
        parent_stmts = int(parent_eval["ast_stmt_count"])
        parent_score = float(parent_eval["mean_score"])
        rem_hd, allowed_add = _dynamic_budget(parent_lines)

        prompt = build_ratchet_rsi_prompt(parent_code, parent_eval, step_t, history_lines)
        tag = f"r3e_r1_rsi_t{step_t}"
        all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": sha12_text(prompt)})
        resp = client.call(prompt, tag=tag)
        patch_attempts += 1

        ok_p, cand_code, pinfo = apply_search_replace_strict(
            parent_code, resp["text"], max_net_add=allowed_add, max_total_lines=MAX_GENOME_LINES
        )
        if ok_p:
            patch_successes += 1

        srec: dict[str, Any] = {
            "step": step_t,
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
            "parent_lines": parent_lines,
            "parent_stmts": parent_stmts,
            "parent_score": parent_score,
            "remaining_headroom": rem_hd,
            "allowed_net_add": allowed_add,
            "patch_applied": ok_p,
            "patch_info": pinfo,
            "reject_detail": "" if ok_p else format_patch_rejection(pinfo, allowed_add),
            "raw_response_head": resp["text"][:500] if not ok_p else "",
        }
        promoted = False
        if ok_p:
            mock_ok, mock_det = run_3scenario_mock_gate(cand_code)
            srec["mock_gate"] = {"ok": mock_ok, "scenarios": mock_det}
            if mock_ok:
                ev = evaluate_genome_on_instances(
                    cand_code, train4_hard, seeds=EVAL_SEEDS, include_probe_15s=True
                )
                req = ast_stmt_mdl_required_gain(parent_stmts, ev["ast_stmt_count"])
                delta = round(ev["mean_score"] - parent_score, 4)
                d_stmts = ev["ast_stmt_count"] - parent_stmts
                passed_mdl = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req)
                srec["eval"] = ev
                srec["delta_vs_parent"] = delta
                srec["delta_stmts"] = d_stmts
                srec["mdl_required_gain"] = req
                srec["passed_mdl"] = passed_mdl
                if passed_mdl:
                    parent_code = cand_code
                    parent_eval = ev
                    promoted = True
                    promoted_generations += 1
                    history_lines.append(
                        f"  - step {step_t}: PROMOTED (gen #{promoted_generations}) | "
                        f"lines {parent_lines}->{ev['line_count']}, stmts {parent_stmts}->{ev['ast_stmt_count']} (d={d_stmts:+d}) | "
                        f"score {parent_score}->{ev['mean_score']} (delta={delta:+.4f} >= req={req:+.4f}) | "
                        f"pp={[p['mean_score'] for p in ev['per_problem']]}"
                    )
                else:
                    history_lines.append(
                        f"  - step {step_t}: REJECTED_MDL | "
                        f"lines {parent_lines}->{ev['line_count']}, stmts {parent_stmts}->{ev['ast_stmt_count']} (d={d_stmts:+d}) | "
                        f"score {parent_score}->{ev['mean_score']} (delta={delta:+.4f} < req={req:+.4f}, cr={ev['crash_count']}, to={ev['timeout_count']}) | "
                        f"pp={[p['mean_score'] for p in ev['per_problem']]}"
                    )
            else:
                srec["eval"] = None
                srec["passed_mdl"] = False
                fail_sc = [f"{m['scenario']}:{m['error_type']}" for m in mock_det if not m["ok"]]
                history_lines.append(f"  - step {step_t}: REJECTED_MOCK ({', '.join(fail_sc)})")
        else:
            srec["mock_gate"] = None
            srec["eval"] = None
            srec["passed_mdl"] = False
            history_lines.append(f"  - step {step_t}: REJECTED_PATCH ({srec['reject_detail']})")

        srec["promoted"] = promoted
        srec["step_elapsed_sec"] = round(time.perf_counter() - t_s, 2)
        steps_log.append(srec)

        # Save end-of-step snapshot step1.py..step5.py
        (RETRY1_DIR / f"step{step_t}.py").write_text(parent_code, encoding="utf-8")

        trajectory.append(
            {
                "step": step_t,
                "label": f"step{step_t}",
                "promoted": promoted,
                "promoted_count_so_far": promoted_generations,
                "mean_score": parent_eval["mean_score"],
                "feasible_rate": parent_eval["feasible_rate"],
                "line_count": parent_eval["line_count"],
                "ast_stmt_count": parent_eval["ast_stmt_count"],
                "code_lf_sha12": parent_eval["code_lf_sha12"],
                "per_problem_mean": [p["mean_score"] for p in parent_eval["per_problem"]],
            }
        )

        el = time.perf_counter() - t_run_start
        done_calls = client.used_calls()
        rem_est = (el / max(1, done_calls)) * (MAX_TOTAL_CALLS - done_calls)
        sc_str = str(srec["eval"]["mean_score"]) if srec["eval"] else f"REJECT({srec['reject_detail'] or 'mock'})"
        print(
            f"  [RSI Step {step_t}/{RSI_STEPS} | call {done_calls}/{MAX_TOTAL_CALLS}] "
            f"cand={sc_str} -> parent={parent_eval['mean_score']} (lines={parent_eval['line_count']}, stmts={parent_eval['ast_stmt_count']}) | "
            f"promoted={promoted} (total_prom={promoted_generations}) | elapsed={el:.1f}s rem~{rem_est:.1f}s",
            flush=True,
        )

        state["step1b_rsi_multigen"] = {
            "elapsed_sec": round(time.perf_counter() - t_1b, 2),
            "promoted_generations_count": promoted_generations,
            "trajectory": trajectory,
            "steps": steps_log,
            "final_eval": parent_eval,
            "final_line_count": parent_eval["line_count"],
            "final_ast_stmt_count": parent_eval["ast_stmt_count"],
        }
        save_atomic(CKPT_JSON_PATH, state)

    for step_fill in range(rsi_steps_run + 1, RSI_STEPS + 1):
        (RETRY1_DIR / f"step{step_fill}.py").write_text(parent_code, encoding="utf-8")
    (RETRY1_DIR / "v_rsi_r1.py").write_text(parent_code, encoding="utf-8")

    # ---------------- Old Train 4 Regression Monitor (2 seeds, 0 API calls) ----------------
    print("\n[Regression Monitor] Evaluating v1, v_flat_r1, v_rsi_r1 on old r3d_minimal/data/train4.json (2 seeds, 0 API)...", flush=True)
    old_train4 = load_old_train4()
    reg_v1 = evaluate_genome_on_instances(v1_code, old_train4, seeds=OLD_TRAIN4_SEEDS, include_probe_15s=False)
    reg_flat = evaluate_genome_on_instances(best_flat_code, old_train4, seeds=OLD_TRAIN4_SEEDS, include_probe_15s=False)
    reg_rsi = evaluate_genome_on_instances(parent_code, old_train4, seeds=OLD_TRAIN4_SEEDS, include_probe_15s=False)
    old_train4_regression = {
        "old_train4_path": str(OLD_TRAIN4_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "seeds": list(OLD_TRAIN4_SEEDS),
        "v1": {"mean_score": reg_v1["mean_score"], "feasible_rate": reg_v1["feasible_rate"], "pp": [p["mean_score"] for p in reg_v1["per_problem"]]},
        "v_flat_r1": {"mean_score": reg_flat["mean_score"], "feasible_rate": reg_flat["feasible_rate"], "pp": [p["mean_score"] for p in reg_flat["per_problem"]]},
        "v_rsi_r1": {"mean_score": reg_rsi["mean_score"], "feasible_rate": reg_rsi["feasible_rate"], "pp": [p["mean_score"] for p in reg_rsi["per_problem"]]},
        "delta_v_rsi_r1_vs_v1": round(reg_rsi["mean_score"] - reg_v1["mean_score"], 4),
    }
    print(
        f"  [Old Train 4] v1={reg_v1['mean_score']} | v_flat_r1={reg_flat['mean_score']} | "
        f"v_rsi_r1={reg_rsi['mean_score']} (delta vs v1={old_train4_regression['delta_v_rsi_r1_vs_v1']:+.4f})",
        flush=True,
    )

    # ---------------- Final Audits & Kill Switches ----------------
    prompt_audit = audit_prompts_zero_hint_zero_leak(all_prompts)
    hygiene_end = check_hygiene()
    tokens_total = client.token_totals()
    cum_calls = client.used_calls()

    frozen_genomes: dict[str, Any] = {}
    for gname in ("v1.py", "v_flat_r1.py", "step1.py", "step2.py", "step3.py", "step4.py", "step5.py", "v_rsi_r1.py"):
        gp = RETRY1_DIR / gname
        txt = gp.read_text(encoding="utf-8")
        ok_a, errs_a = audit_genome_ast(txt, max_lines=MAX_GENOME_LINES)
        lf = txt.replace("\r\n", "\n")
        frozen_genomes[gname] = {
            "path": str(gp.relative_to(REPO_ROOT)).replace("\\", "/"),
            "lines": len(lf.splitlines()),
            "ast_stmts": count_ast_statements(lf),
            "sha12": sha256_file(gp)[:12],
            "ast_le_550_pass": ok_a,
            "ast_errors": errs_a,
        }

    v_flat_score = float(best_flat_eval["mean_score"])
    v_rsi_score = float(parent_eval["mean_score"])
    ks_verdicts = {
        "KS1_step0_pass": bool(step0["ks1_pass"]),
        "KS2_multi_gen_ge_2": promoted_generations >= 2,
        "promoted_generations_count": promoted_generations,
        "KS3_beats_flat_meta": bool(v_rsi_score > v_flat_score and v_rsi_score > v1_score),
        "delta_v_rsi_r1_vs_v1": round(v_rsi_score - v1_score, 4),
        "delta_v_rsi_r1_vs_v_flat_r1": round(v_rsi_score - v_flat_score, 4),
        "KS4_hygiene_zero_leak": bool(
            (not holdout16_hard_touched)
            and (cum_calls <= MAX_TOTAL_CALLS)
            and prompt_audit["eval_leak_zero"]
            and prompt_audit["zero_hint_pass"]
            and hygiene_end["frozen39_pass"]
            and (hygiene_end["gpu_python_procs"] == 0)
            and hygiene_end["ollama_ps_empty"]
            and cleanroom["clean"]
            and all(g["ast_le_550_pass"] for g in frozen_genomes.values())
        ),
    }

    state["summary_train4_hard_4seeds"] = {
        "v0": {"mean_score": step0["v0_eval"]["mean_score"], "feasible_rate": step0["v0_eval"]["feasible_rate"], "lines": step0["v0_eval"]["line_count"], "stmts": step0["v0_eval"]["ast_stmt_count"], "pp": [p["mean_score"] for p in step0["v0_eval"]["per_problem"]]},
        "v1": {"mean_score": v1_score, "feasible_rate": step0["v1_eval"]["feasible_rate"], "lines": v1_lines, "stmts": v1_stmts, "pp": [p["mean_score"] for p in step0["v1_eval"]["per_problem"]]},
        "v_flat_r1": {"mean_score": v_flat_score, "feasible_rate": best_flat_eval["feasible_rate"], "lines": frozen_genomes["v_flat_r1.py"]["lines"], "stmts": frozen_genomes["v_flat_r1.py"]["ast_stmts"], "pp": [p["mean_score"] for p in best_flat_eval["per_problem"]]},
        "v_rsi_r1": {"mean_score": v_rsi_score, "feasible_rate": parent_eval["feasible_rate"], "lines": frozen_genomes["v_rsi_r1.py"]["lines"], "stmts": frozen_genomes["v_rsi_r1.py"]["ast_stmts"], "pp": [p["mean_score"] for p in parent_eval["per_problem"]]},
    }
    state["search_replace_stats"] = {
        "attempts": patch_attempts,
        "successes": patch_successes,
        "success_rate_pct": round(100.0 * patch_successes / max(1, patch_attempts), 2),
    }
    state["old_train4_regression"] = old_train4_regression
    state["agy_usage"] = {
        "cumulative_calls": cum_calls,
        "max_total_calls": MAX_TOTAL_CALLS,
        "token_totals": tokens_total,
        "ledger_path": str(LEDGER_PATH),
        "all_ledger_calls": client._load_ledger()["calls"],
    }
    state["cleanroom_audit"] = cleanroom
    state["frozen_genomes"] = frozen_genomes
    state["prompt_zero_hint_leak_audit"] = prompt_audit
    state["all_emitted_prompts"] = all_prompts
    state["hygiene_start"] = hygiene_start
    state["hygiene_end"] = hygiene_end
    state["kill_switch_verdicts"] = ks_verdicts
    state["total_wall_elapsed_sec"] = round(time.perf_counter() - t_run_start, 2)

    save_atomic(FINAL_JSON_PATH, state)
    save_atomic(CKPT_JSON_PATH, state)
    print(
        f"\nDONE R3-E Retry 1 in {state['total_wall_elapsed_sec']}s | Output={FINAL_JSON_PATH} "
        f"(SHA12={sha256_file(FINAL_JSON_PATH)[:12]}) | cum_calls={cum_calls}/{MAX_TOTAL_CALLS} | "
        f"SR_patch={patch_successes}/{patch_attempts} | v1={v1_score} v_flat_r1={v_flat_score} v_rsi_r1={v_rsi_score} | "
        f"prom_gens={promoted_generations} | KS={ks_verdicts}",
        flush=True,
    )


if __name__ == "__main__":
    main()
