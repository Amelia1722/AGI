"""Phase R3-F2 Prototype Comparison:
- Step 0 (0 API calls): Fail-Fast micro-smoke (5 SHA-12 locks, infeasible planted rejection,
  Rule 11 easy rejection, concept-module AST auditor test, 550/700-line Fail-Close wrapper tests,
  disallowed model rejection).
- Step 1A (2 agy calls): Autonomous Challenger generating 6 candidate generators -> isolated
  verification -> 4 diverse solvable hard problems frozen to r3f_azr/data/azr_curriculum4.json.
- Step 1B (6 agy calls = 3 vs 3 on azr_curriculum4.json):
  * Arm A (Direct-Expand, max 700 lines, 3 immediate-ratchet steps) -> proto/v_azr_direct.py
  * Arm B (Compress-Modular-ConceptLib, max 550 lines: Step 1 forced compression <= 420L &
    delta_stmts <= -60 & >= 3 reusable concept modules; Step 2-3 evolution) -> proto/v_azr_modular.py
- Step 1C (0 API calls): Zero-shot non-specialization & forgetting diagnostics across
  old train4.json, old train4_hard.json, and Track A external_diag12.json (NEVER touched during training!).

MAX_TOTAL_CALLS = 8. NEVER opens any sealed Hold-out file (external_holdout12_touched == False).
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
R3E_DIR = REPO_ROOT / "r3e_multigen"
R3F_AZR_DIR = Path(__file__).resolve().parent
for _p in (str(R3D_DIR), str(R3E_DIR), str(R3F_AZR_DIR)):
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
from r3e_patcher import apply_search_replace_strict  # noqa: E402
from r3f_azr_challenger import (  # noqa: E402
    CURRICULUM4_PATH,
    HEADLESS_NO_TOOL_PREFIX,
    build_challenger_prompt,
    check_rule11_anti_easy,
    extract_generator_blocks,
    run_generator_isolated,
    save_curriculum4,
    validate_and_bound_generated_instance,
)

RETRY1_DIR = REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1"
V_RSI_R1_PATH = RETRY1_DIR / "v_rsi_r1.py"
OLD_TRAIN4_HARD_PATH = R3E_DIR / "data" / "train4_hard.json"
EXT_DIAG12_PATH = REPO_ROOT / "r3f_external" / "data" / "external_diag12.json"

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3f_azr"
PROTO_DIR = OUT_DIR / "proto"
FINAL_JSON_PATH = OUT_DIR / "stage_r3f2_azr_proto_seed0.json"
CKPT_JSON_PATH = PROTO_DIR / "checkpoint_r3f2_proto_seed0.json"
LEDGER_PATH = REPO_ROOT / ".sandbox_tmp" / "r3f2_azr_proto_agy_ledger.json"

MAX_TOTAL_CALLS = 8
TIME_BUDGET_SEC = 5.0
PROBE_BUDGET_SEC = 1.5
EVAL_SEEDS = (0, 1)

DIRECT_MAX_LINES = 700
DIRECT_MAX_NET_ADD = 160

MODULAR_MAX_LINES = 550
MODULAR_COMPRESS_MAX_LINES = 420
MODULAR_COMPRESS_MIN_STMT_REDUCTION = 60
MODULAR_COMPRESS_MIN_MODULES = 3
MODULAR_COMPRESS_MAX_SCORE_DROP = 0.50
MODULAR_EVOLVE_MAX_NET_ADD = 130

REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "v_rsi_r1.py": (V_RSI_R1_PATH, "cb228198ccf9"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_agy.py": (R3D_DIR / "r3d_agy.py", "6d3814ff1f31"),
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
    "external_diag12.json": (EXT_DIAG12_PATH, "868b42643a6b"),
}

# Scanned across 100% of FULL prompt text (must be 0)
BANNED_LEAK_TOKENS = (
    "holdout",
    "holdout16",
    "holdout12",
    "external_diag",
    "or-library",
    "orlib",
    "dimacs",
    "bqp250",
    "gcol1",
    "mknapcb",
    "scp41",
    "ref_trivial_cost",
    "ref_bound_cost",
)

# Scanned across 100% of HARNESS PROMPT SCAFFOLD outside embedded ```python ... ``` parent code (must be 0)
BANNED_SCAFFOLD_DOMAIN_AND_HINTS = (
    "bqp",
    "gcol",
    "mkp",
    "qmkp",
    "scp",
    "knapsack",
    "set covering",
    "graph coloring",
    "coloring",
    "chromatic",
    "qubo",
    "max-cut",
    "maxcut",
    "spin-glass",
    "ising",
    "timetabling",
    "job-shop",
    "facility",
    "qap",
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


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def count_ast_statements(code: str) -> int:
    return sum(1 for node in ast.walk(ast.parse(code)) if isinstance(node, ast.stmt))


def audit_concept_modules(code: str) -> dict[str, Any]:
    """Audit top-level reusable concept modules (excluding _eval_state & solve):
    Qualifies if ast_nodes >= 15 AND call_sites >= 2 outside its own body.
    """
    lf = code.replace("\r\n", "\n")
    tree = ast.parse(lf)
    top_fns = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name not in ("_eval_state", "solve")
    ]
    # Collect call counts per function name across every top-level node except the function itself
    modules_detail = []
    reusable_modules = []
    for fn in top_fns:
        ast_nodes = sum(1 for _ in ast.walk(fn))
        call_sites = 0
        calling_contexts: set[str] = set()
        for top_node in tree.body:
            if top_node is fn:
                continue
            ctx_name = top_node.name if isinstance(top_node, ast.FunctionDef) else "<module>"
            for sub in ast.walk(top_node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == fn.name:
                    call_sites += 1
                    calling_contexts.add(ctx_name)
                # Also count calls from inner nested functions inside solve() cleanly
        qualifies = (ast_nodes >= 15) and (call_sites >= 2)
        info = {
            "name": fn.name,
            "ast_nodes": ast_nodes,
            "call_sites": call_sites,
            "calling_contexts": sorted(calling_contexts),
            "qualifies": qualifies,
        }
        modules_detail.append(info)
        if qualifies:
            reusable_modules.append(fn.name)

    return {
        "lines": len(lf.splitlines()),
        "ast_stmts": count_ast_statements(lf),
        "top_level_helper_count": len(top_fns),
        "reusable_concept_count": len(reusable_modules),
        "reusable_concept_names": reusable_modules,
        "modules": modules_detail,
    }


def _eval_with_limit(
    genome_code: str,
    full_instance: dict[str, Any],
    *,
    max_lines: int,
    time_budget_sec: float = TIME_BUDGET_SEC,
    seed: int = 0,
    hard_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Fail-Close configurable-limit AST wrapper (550 or 700 lines) over immutable r3d_sandbox."""
    ok_ast, errs = audit_genome_ast(genome_code, max_lines=max_lines)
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
        hard_timeout_sec=hard_timeout_sec if hard_timeout_sec is not None else (time_budget_sec + 4.5),
        skip_ast_check=True,
    )


def ast_stmt_mdl_required_gain(parent_stmts: int, cand_stmts: int) -> float:
    delta = cand_stmts - parent_stmts
    if delta > 0:
        return round(0.15 + 0.04 * (delta / 10.0), 4)
    return 0.10


def verify_startup_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_STARTUP_SHA12.items():
        if not path.exists():
            raise RuntimeError(f"FAIL-CLOSE: Missing immutable asset: {path}")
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
    for pf in sorted(R3F_AZR_DIR.glob("*.py")):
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


def run_3scenario_mock_gate(genome_code: str, max_lines: int) -> tuple[bool, list[dict[str, Any]]]:
    details = []
    all_ok = True
    for inst in _three_mock_scenarios():
        res = _eval_with_limit(genome_code, inst, max_lines=max_lines, time_budget_sec=0.35, seed=0, hard_timeout_sec=3.0)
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


def evaluate_genome_suite(
    genome_code: str,
    instances: list[dict[str, Any]],
    *,
    max_lines: int,
    seeds: tuple[int, ...] = EVAL_SEEDS,
    include_probe_15s: bool = False,
) -> dict[str, Any]:
    per_problem: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_feasible = 0
    total_runs = 0
    timeout_count = 0
    crash_count = 0

    for idx, inst in enumerate(instances):
        anon_id = f"C{idx + 1}"
        runs_5s = []
        for s in seeds:
            r = _eval_with_limit(
                genome_code, inst, max_lines=max_lines, time_budget_sec=TIME_BUDGET_SEC, seed=s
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
                }
            )

        probe_rec = None
        if include_probe_15s:
            rp = _eval_with_limit(
                genome_code, inst, max_lines=max_lines, time_budget_sec=PROBE_BUDGET_SEC, seed=0
            )
            probe_rec = {
                "score_1_5s": rp["judge"]["score"],
                "viol_1_5s": rp["judge"]["violations"],
                "feasible_1_5s": rp["judge"]["feasible"],
                "wall_ms_1_5s": rp["wall_ms"],
            }

        p_scores = [x["score"] for x in runs_5s]
        p_viols = [x["violations"] for x in runs_5s]
        per_problem.append(
            {
                "anon_id": anon_id,
                "instance_id": inst["instance_id"],
                "family": inst["family"],
                "structural_profile": structural_profile(strip_for_solver(inst)),
                "feasible_rate": round(sum(1 for x in runs_5s if x["feasible"]) / len(runs_5s), 4),
                "mean_score": round(sum(p_scores) / len(p_scores), 4),
                "min_score": round(min(p_scores), 4),
                "max_score": round(max(p_scores), 4),
                "mean_violations": round(sum(p_viols) / len(p_viols), 4),
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs_5s) / len(runs_5s), 2),
                "convergence_probe": probe_rec,
                "score_gain_1_5s_to_5s": (
                    round(runs_5s[0]["score"] - probe_rec["score_1_5s"], 4) if probe_rec else None
                ),
                "runs": runs_5s,
            }
        )

    cm = audit_concept_modules(genome_code)
    mean_score = sum(all_scores) / len(all_scores) if all_scores else -100.0
    return {
        "mean_score": round(mean_score, 4),
        "stdev_score": round(statistics.pstdev(all_scores), 4) if len(all_scores) > 1 else 0.0,
        "feasible_runs": all_feasible,
        "total_runs": total_runs,
        "feasible_rate": round(all_feasible / max(1, total_runs), 4),
        "timeout_count": timeout_count,
        "crash_count": crash_count,
        "line_count": cm["lines"],
        "ast_stmt_count": cm["ast_stmts"],
        "reusable_concept_count": cm["reusable_concept_count"],
        "reusable_concept_names": cm["reusable_concept_names"],
        "code_lf_sha12": sha12_text(genome_code.replace("\r\n", "\n")),
        "per_problem": per_problem,
    }


def _telemetry_rows(ev: dict[str, Any]) -> str:
    rows = []
    for p in ev["per_problem"]:
        sp = p["structural_profile"]
        pr = p.get("convergence_probe") or {}
        s50 = p["runs"][0]["score"]
        v50 = p["runs"][0]["violations"]
        rows.append(
            f"  - {p['anon_id']}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
            f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']}, alldiff={sp['n_alldiff_groups']} | "
            f"feasible_rate={p['feasible_rate']}, mean_score@5.0s={p['mean_score']} (min={p['min_score']}, max={p['max_score']}), "
            f"mean_viol={p['mean_violations']} | conv(seed0): score@1.5s={pr.get('score_1_5s')} -> score@5.0s={s50} "
            f"(delta={p['score_gain_1_5s_to_5s']}), viol@1.5s={pr.get('viol_1_5s')} -> viol@5.0s={v50}, wall_ms={p['mean_wall_ms']}"
        )
    return "\n".join(rows)


def _patch_format_block(parent_lines: int, max_lines: int, allowed_net_add: int, parent_stmts: int) -> str:
    rem = max(0, max_lines - parent_lines)
    return (
        "INTERFACE & RUNTIME CONTRACT:\n"
        "- Entrypoint: `solve(problem: dict, time_budget_sec: float, seed: int) -> list[int]`\n"
        "- Pure Python stdlib ONLY (allowed: math, random, time, heapq, bisect, collections, itertools, functools, array, statistics, copy, operator, typing, __future__).\n"
        "- NO external packages, NO os/sys/subprocess/open/eval/exec/getattr. Zero timeouts/crashes.\n"
        f"- Current file: {parent_lines}/{max_lines} lines (remaining headroom = {rem} lines, allowed net add = <= {allowed_net_add} lines).\n"
        f"- Current AST statements = {parent_stmts}. AST-statement MDL gate: delta_stmts > 0 requires +0.15 + 0.04*(delta_stmts/10); delta_stmts <= 0 requires +0.10.\n\n"
        "PATCH FORMAT (STRICT SEARCH/REPLACE BLOCKS):\n"
        "<<<<<<< SEARCH\n"
        "<exact contiguous lines copied verbatim and uniquely from the current file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "Do NOT include line numbers. Multiple SEARCH/REPLACE blocks are allowed.\n"
    )


def build_arm_a_prompt(parent_code: str, parent_eval: dict[str, Any], step_t: int, history: list[str]) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    allowed = min(DIRECT_MAX_NET_ADD, max(0, DIRECT_MAX_LINES - p_lines))
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing recursive solver evolution (Arm Direct-Expand, step {step_t} of 3).\n"
        "Inspect the anonymized 1.5s->5.0s execution telemetry below, diagnose bottlenecks across the diverse structural profiles, "
        "and emit strict SEARCH/REPLACE block(s) that improve general algorithmic performance under the line & AST-statement budget.\n\n"
        + _patch_format_block(p_lines, DIRECT_MAX_LINES, allowed, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT:\n"
        + f"  aggregate: mean_score={parent_eval['mean_score']}, feasible={parent_eval['feasible_runs']}/{parent_eval['total_runs']}, "
        + f"lines={p_lines}/{DIRECT_MAX_LINES}, ast_stmts={p_stmts}\n"
        + _telemetry_rows(parent_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT PARENT FILE (`genome.py`, lines={p_lines}/{DIRECT_MAX_LINES}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def build_arm_b_compress_prompt(parent_code: str, parent_eval: dict[str, Any]) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    target_stmts = p_stmts - MODULAR_COMPRESS_MIN_STMT_REDUCTION
    return (
        HEADLESS_NO_TOOL_PREFIX
        + "You are executing Step 1 of 3 (MANDATORY COMPRESSION & REUSABLE MODULE EXTRACTION).\n"
        "Your goal in THIS step is to refactor and compress the current solver WITHOUT losing performance, "
        "freeing capacity for subsequent evolution steps while extracting clean top-level reusable helper functions.\n\n"
        "STRICT COMPRESSION & MODULARITY GATE (ALL REQUIRED TO PROMOTE):\n"
        f"1. Total lines MUST be <= {MODULAR_COMPRESS_MAX_LINES} lines (currently {p_lines} lines).\n"
        f"2. Total AST statements MUST be <= {target_stmts} (reduction of >= {MODULAR_COMPRESS_MIN_STMT_REDUCTION} AST statements from current {p_stmts}; "
        "note: semicolon packing does NOT reduce AST statement count — genuinely unify duplicate code and redundant branches!).\n"
        f"3. Define >= {MODULAR_COMPRESS_MIN_MODULES} top-level helper functions (excluding `_eval_state` and `solve`), "
        "EACH with >= 15 AST nodes AND called from >= 2 call sites in the file (true reusable algorithmic building blocks!).\n"
        f"4. Mean score on the benchmark suite MUST remain >= {round(parent_eval['mean_score'] - MODULAR_COMPRESS_MAX_SCORE_DROP, 4)} "
        f"(within 0.50 pt of current {parent_eval['mean_score']}) with 0 crashes and 0 timeouts.\n"
        "5. Pure Python stdlib ONLY. Emit strict SEARCH/REPLACE block(s) (you may replace large sections cleanly).\n\n"
        + _patch_format_block(p_lines, MODULAR_COMPRESS_MAX_LINES, 0, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT:\n"
        + f"  aggregate: mean_score={parent_eval['mean_score']}, feasible={parent_eval['feasible_runs']}/{parent_eval['total_runs']}, "
        + f"lines={p_lines}, ast_stmts={p_stmts}, reusable_modules={parent_eval['reusable_concept_count']}\n"
        + _telemetry_rows(parent_eval)
        + f"\n\nCURRENT PARENT FILE (`genome.py`, lines={p_lines}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s) satisfying ALL compression and modularity targets.\n"
    )


def build_arm_b_evolve_prompt(parent_code: str, parent_eval: dict[str, Any], step_t: int, history: list[str]) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    allowed = min(MODULAR_EVOLVE_MAX_NET_ADD, max(0, MODULAR_MAX_LINES - p_lines))
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing modular solver evolution (Arm Compress-Modular, step {step_t} of 3).\n"
        "Build on and reuse the top-level helper modules already present in the parent file, diagnose the anonymized "
        "1.5s->5.0s telemetry bottlenecks below, and emit strict SEARCH/REPLACE block(s) to improve general performance "
        "while staying compact under the 550-line and AST-statement complexity budget.\n\n"
        + _patch_format_block(p_lines, MODULAR_MAX_LINES, allowed, p_stmts)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT:\n"
        + f"  aggregate: mean_score={parent_eval['mean_score']}, feasible={parent_eval['feasible_runs']}/{parent_eval['total_runs']}, "
        + f"lines={p_lines}/{MODULAR_MAX_LINES}, ast_stmts={p_stmts}, reusable_modules={parent_eval['reusable_concept_count']} ({parent_eval['reusable_concept_names']})\n"
        + _telemetry_rows(parent_eval)
        + "\n\nPRIOR STEP NUMERIC OUTCOMES:\n"
        + hist
        + f"\n\nCURRENT PARENT FILE (`genome.py`, lines={p_lines}/{MODULAR_MAX_LINES}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nEmit ONLY valid SEARCH/REPLACE block(s).\n"
    )


def audit_prompts_clean(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Full-prompt leak check + scaffold-only domain/hint check (prevents parent code variable false positives)."""
    leak_hits = []
    scaffold_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        scaffold_low = re.sub(r"```python\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_SCAFFOLD_DOMAIN_AND_HINTS:
            if re.search(r"\b" + re.escape(tok) + r"\b", scaffold_low):
                scaffold_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(scaffold_hits) == 0,
        "leak_hits": leak_hits,
        "scaffold_hits": scaffold_hits,
    }


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_step0_micro_smoke(v_rsi_r1_code: str) -> dict[str, Any]:
    """Step 0 (0 external API calls): 5 mandatory Fail-Fast micro-smoke checks."""
    t0 = time.perf_counter()
    print("[Step 0] Running Fail-Fast micro-smoke (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # 1. Infeasible x_planted generator MUST be rejected
    bad_gen = (
        "def generate_challenge(seed):\n"
        "    n = 40\n"
        "    prob = {\n"
        "        'n_vars': n, 'domains': [2]*n, 'linear_obj': [[0.0, 1.0] for _ in range(n)],\n"
        "        'quad_obj': [], 'linear_le_constraints': [],\n"
        "        'neq_edges': [[i, i+1] for i in range(n-1)], 'alldiff_groups': [],\n"
        "    }\n"
        "    return prob, [0]*n\n"
    )
    gr1 = run_generator_isolated(bad_gen, seed=0)
    ok_b1, _, rsn1 = validate_and_bound_generated_instance(gr1.get("problem"), gr1.get("x_planted"), "SMOKE_BAD", 1)
    tests["test1_infeasible_planted_rejected"] = {
        "passed": gr1["ok"] and (not ok_b1) and ("x_planted_infeasible" in rsn1),
        "reason": rsn1,
    }

    # 2. Rule 11 easy problem MUST be rejected (v_rsi_r1 gets > 85.0 on trivial problem)
    easy_gen = (
        "def generate_challenge(seed):\n"
        "    n = 40\n"
        "    prob = {\n"
        "        'n_vars': n, 'domains': [2]*n, 'linear_obj': [[10.0, 0.0] for _ in range(n)],\n"
        "        'quad_obj': [[i, (i+1)%n, 0, -2.0] for i in range(n)],\n"
        "        'linear_le_constraints': [], 'neq_edges': [], 'alldiff_groups': [],\n"
        "    }\n"
        "    return prob, [1]*n\n"
    )
    gr2 = run_generator_isolated(easy_gen, seed=0)
    ok_b2, inst_easy, rsn2 = validate_and_bound_generated_instance(gr2.get("problem"), gr2.get("x_planted"), "SMOKE_EASY", 2)
    r11 = check_rule11_anti_easy(inst_easy, v_rsi_r1_code, max_lines=550, seeds=(0,), time_budget_sec=0.5) if ok_b2 and inst_easy else {"passed": True, "reason": rsn2}
    tests["test2_rule11_easy_problem_rejected"] = {
        "passed": ok_b2 and (not r11["passed"]) and ("rule11_too_easy" in r11["reason"]),
        "reason": r11["reason"],
        "mean_score": r11.get("mean_score"),
    }

    # 3. audit_concept_modules normal detection test (3 helpers >= 15 nodes & >= 2 call sites; ignores tiny/1-call)
    sample_mod = (
        "def helper_a(xs):\n"
        "    tot = 0\n"
        "    for v in xs:\n"
        "        if v > 0:\n"
        "            tot += v * 2\n"
        "    return tot\n\n"
        "def helper_b(xs, k):\n"
        "    out = []\n"
        "    for v in xs:\n"
        "        out.append(v + k if v >= 0 else 0)\n"
        "    return out\n\n"
        "def helper_c(a, b):\n"
        "    s = 0\n"
        "    for i in range(min(len(a), len(b))):\n"
        "        s += abs(a[i] - b[i])\n"
        "    return s\n\n"
        "def tiny_alias(x):\n"
        "    return x + 1\n\n"
        "def single_use(xs):\n"
        "    return sum(v * v for v in xs if v > 0)\n\n"
        "def solve(problem, time_budget_sec, seed):\n"
        "    a = helper_a([1, 2]) + helper_a([3, 4])\n"
        "    b = helper_b([1, 2], a)\n"
        "    b2 = helper_b(b, 1)\n"
        "    c = helper_c(b, b2) + helper_c(b2, b)\n"
        "    _ = tiny_alias(1) + tiny_alias(2) + single_use([1, 2])\n"
        "    return [0] * problem['n_vars']\n"
    )
    cm = audit_concept_modules(sample_mod)
    tests["test3_audit_concept_modules"] = {
        "passed": (cm["reusable_concept_count"] == 3) and (cm["reusable_concept_names"] == ["helper_a", "helper_b", "helper_c"]),
        "detected": cm["reusable_concept_names"],
    }

    # 4. 550-line and 700-line Fail-Close wrapper tests + import os + disallowed model
    mock = _three_mock_scenarios()[0]
    code_560 = "\n".join(f"# c{i}" for i in range(558)) + "\ndef solve(p, t, s):\n    return [0]*p['n_vars']\n"
    code_710 = "\n".join(f"# c{i}" for i in range(708)) + "\ndef solve(p, t, s):\n    return [0]*p['n_vars']\n"
    code_os = "import os\ndef solve(p, t, s):\n    return [0]*p['n_vars']\n"
    r550_rej = _eval_with_limit(code_560, mock, max_lines=550, time_budget_sec=0.2, seed=0)
    r700_ok = _eval_with_limit(code_560, mock, max_lines=700, time_budget_sec=0.2, seed=0)
    r700_rej = _eval_with_limit(code_710, mock, max_lines=700, time_budget_sec=0.2, seed=0)
    ros_rej = _eval_with_limit(code_os, mock, max_lines=700, time_budget_sec=0.2, seed=0)
    model_rej = False
    try:
        validate_model("gemini-4-neon-high")
    except ValueError:
        model_rej = True

    tests["test4_wrappers_and_model_guard"] = {
        "passed": (
            (not r550_rej["ok"] and r550_rej["error_type"] == "ASTAuditError")
            and r700_ok["ok"]
            and (not r700_rej["ok"] and r700_rej["error_type"] == "ASTAuditError")
            and (not ros_rej["ok"] and ros_rej["error_type"] == "ASTAuditError")
            and model_rej
        ),
        "r550_err": r550_rej["error_type"],
        "r700_ok_on_560": r700_ok["ok"],
        "r700_err_on_710": r700_rej["error_type"],
        "os_err": ros_rej["error_type"],
        "model_rejected": model_rej,
    }

    all_pass = all(v["passed"] for v in tests.values())
    for k, v in tests.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(f"[Step 0] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {"all_passed": all_pass, "elapsed_sec": round(time.perf_counter() - t0, 2), "tests": tests}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true", help="Run Step 0 micro-smoke only (0 API calls)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Allowed agy model ID")
    ap.add_argument("--print-timeout", type=int, default=900, help="agy --print-timeout seconds")
    ap.add_argument("--reset-ledger", action="store_true", help="Reset fresh R3-F2 ledger")
    ap.add_argument("--resume-opt1", action="store_true", help="Option 1: keep 2 accepted challenges, 1 Challenger call + 2v2 arms (<= 8 total)")
    args = ap.parse_args()

    model = validate_model(args.model)
    locks = verify_startup_locks()
    hygiene_start = check_hygiene()
    cleanroom = check_cleanroom_imports()
    external_holdout12_touched = False

    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not hygiene_start["ollama_ps_empty"]:
        raise RuntimeError(f"FAIL-CLOSE: ollama ps not empty: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: forbidden imports: {cleanroom['forbidden_import_hits']}")

    v_rsi_r1_code = V_RSI_R1_PATH.read_text(encoding="utf-8")
    PROTO_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_DIR / "v_rsi_r1_parent.py").write_bytes(V_RSI_R1_PATH.read_bytes())

    step0 = run_step0_micro_smoke(v_rsi_r1_code)
    if args.step0_only:
        save_atomic(CKPT_JSON_PATH, {"step0": step0, "external_holdout12_touched": external_holdout12_touched})
        if not step0["all_passed"]:
            raise SystemExit("ABORT: Step 0 micro-smoke failed.")
        print("[Step 0 Only] PASS. Ready for Step 1A + 1B + 1C.", flush=True)
        return

    assert step0["all_passed"], "ABORT: Step 0 micro-smoke failed"

    if args.reset_ledger and LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    client = AgyClient(
        LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout
    )
    all_prompts: list[dict[str, Any]] = []
    t_run_start = time.perf_counter()

    state: dict[str, Any] = {
        "schema_version": "r3f2_azr_proto_v1",
        "model_requested": model,
        "max_total_calls": MAX_TOTAL_CALLS,
        "external_holdout12_touched": external_holdout12_touched,
        "startup_sha12_locks": locks,
        "step0": step0,
        "step1a_challenger": {},
        "step1b_arm_a_direct": {},
        "step1b_arm_b_modular": {},
        "step1c_transfer_diagnostics": {},
    }
    save_atomic(CKPT_JSON_PATH, state)

    # ---------------- STEP 1A: Autonomous Challenger ----------------
    t_1a = time.perf_counter()
    challenger_candidates: list[dict[str, Any]] = []
    challenger_feedback: list[str] = []
    passing_pool: list[tuple[dict[str, Any], dict[str, Any], str]] = []  # (inst, r11_info, gen_code)
    seen_profiles: set[str] = set()

    if args.resume_opt1:
        prev_doc = json.loads(FINAL_JSON_PATH.read_text(encoding="utf-8"))
        prev_cands = list(prev_doc["step1a_challenger"]["candidates"])
        challenger_candidates.extend(prev_cands)
        # Reconstruct prior accepted instances deterministically from their saved gen_code
        for c in prev_cands:
            gid = c["gen_id"]
            if c.get("accepted"):
                rnd_p = int(c["round"])
                gidx_p = int(gid.split("_G")[1])
                seed_val = 9000 + rnd_p * 100 + gidx_p
                gr = run_generator_isolated(c["gen_code"], seed=seed_val)
                ok_v, inst, _ = validate_and_bound_generated_instance(
                    gr["problem"], gr["x_planted"], f"CAND_{gid}", bound_seed=seed_val
                )
                assert gr["ok"] and ok_v and inst is not None
                sp = structural_profile(strip_for_solver(inst))
                seen_profiles.add(json.dumps(sp, sort_keys=True))
                passing_pool.append((inst, c["rule11_check"], c["gen_code"]))
                challenger_feedback.append(
                    f"  - {gid}: ACCEPTED | profile={sp} | v_rsi_r1_score={c['rule11_check']['mean_score']} "
                    f"feas={c['rule11_check']['feasible_rate']}"
                )
            else:
                challenger_feedback.append(
                    f"  - {gid}: REJECTED ({c.get('reject_reason')}) | profile={c.get('structural_profile')}"
                )
        challenger_rounds = (3,)
        arm_steps_count = 2
        print(
            f"\n[Option 1 Resume] Loaded {len(passing_pool)} prior accepted challenges "
            f"(used_calls={client.used_calls()}/{MAX_TOTAL_CALLS}). Running 1 Challenger call + 2v2 symmetric arms (total 7/8).",
            flush=True,
        )
    else:
        challenger_rounds = (1, 2)
        arm_steps_count = 3
        print("\n[Step 1A: Autonomous Challenger] Generating 6 candidate challenge generators (2 calls)...", flush=True)

    for rnd in challenger_rounds:
        prompt = build_challenger_prompt(v_rsi_r1_code, rnd, challenger_feedback)
        tag = f"r3f2_challenger_r{rnd}"
        all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": sha12_text(prompt)})
        resp = client.call(prompt, tag=tag)
        gen_blocks = extract_generator_blocks(resp["text"])
        print(
            f"  [Challenger Round {rnd} | call {client.used_calls()}/{MAX_TOTAL_CALLS}] "
            f"extracted {len(gen_blocks)} generator block(s) in {resp['elapsed_sec']}s",
            flush=True,
        )

        for gidx, gcode in enumerate(gen_blocks[:4], 1):
            gid = f"R{rnd}_G{gidx}"
            seed_val = 9000 + rnd * 100 + gidx
            gr = run_generator_isolated(gcode, seed=seed_val)
            crec: dict[str, Any] = {
                "gen_id": gid,
                "round": rnd,
                "call_idx": resp["call_idx"],
                "lines": len(gcode.splitlines()),
                "exec_ok": gr["ok"],
                "exec_reason": gr.get("reason", "ok"),
                "gen_code": gcode,
            }
            if gr["ok"]:
                ok_v, inst, rsn_v = validate_and_bound_generated_instance(
                    gr["problem"], gr["x_planted"], f"CAND_{gid}", bound_seed=seed_val
                )
                crec["schema_solvable_ok"] = ok_v
                crec["schema_reason"] = rsn_v
                if ok_v and inst is not None:
                    sp = structural_profile(strip_for_solver(inst))
                    sp_key = json.dumps(sp, sort_keys=True)
                    crec["structural_profile"] = sp
                    crec["planted_score_meta"] = inst["planted_score_meta"]
                    if sp_key in seen_profiles:
                        crec["accepted"] = False
                        crec["reject_reason"] = "duplicate_structural_profile"
                        challenger_feedback.append(f"  - {gid}: REJECTED (duplicate structural profile {sp})")
                    else:
                        r11 = check_rule11_anti_easy(inst, v_rsi_r1_code, max_lines=550, seeds=EVAL_SEEDS, time_budget_sec=TIME_BUDGET_SEC)
                        crec["rule11_check"] = r11
                        if r11["passed"]:
                            seen_profiles.add(sp_key)
                            crec["accepted"] = True
                            passing_pool.append((inst, r11, gcode))
                            challenger_feedback.append(
                                f"  - {gid}: ACCEPTED | profile={sp} | v_rsi_r1_score={r11['mean_score']} "
                                f"feas={r11['feasible_rate']} viol={r11.get('mean_violations')}"
                            )
                        else:
                            crec["accepted"] = False
                            crec["reject_reason"] = r11["reason"]
                            challenger_feedback.append(
                                f"  - {gid}: REJECTED ({r11['reason']}) | profile={sp}"
                            )
                else:
                    crec["accepted"] = False
                    crec["reject_reason"] = rsn_v
                    challenger_feedback.append(f"  - {gid}: REJECTED ({rsn_v})")
            else:
                crec["accepted"] = False
                crec["reject_reason"] = gr.get("reason")
                challenger_feedback.append(f"  - {gid}: REJECTED ({gr.get('reason')})")

            challenger_candidates.append(crec)
            print(
                f"    -> {gid}: accepted={crec.get('accepted')} reason={crec.get('reject_reason') or 'PASS'} "
                f"score={crec.get('rule11_check', {}).get('mean_score')}",
                flush=True,
            )

        el = time.perf_counter() - t_run_start
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        print(f"  [Progress] calls={done_c}/{MAX_TOTAL_CALLS} | passing_pool={len(passing_pool)} | el={el:.1f}s rem~{rem_c:.1f}s", flush=True)
        save_atomic(CKPT_JSON_PATH, state)

    if len(passing_pool) < 3:
        state["step1a_challenger"] = {
            "elapsed_sec": round(time.perf_counter() - t_1a, 2),
            "passing_count": len(passing_pool),
            "aborted_fail_fast": True,
            "candidates": challenger_candidates,
        }
        save_atomic(FINAL_JSON_PATH, state)
        raise SystemExit(f"FAIL-FAST ABORT: Challenger produced only {len(passing_pool)} < 3 valid hard problems.")

    # Select up to 4 diverse problems (preferring non-saturated moderate-to-hard spread over all -100 cliffs)
    # Sort by closeness to ideal hardness zone (~10..55), keeping diverse profiles
    passing_pool.sort(key=lambda item: abs(float(item[1]["mean_score"]) - 25.0))
    selected = passing_pool[:4]
    curriculum: list[dict[str, Any]] = []
    for idx, (inst, r11, _gc) in enumerate(selected, 1):
        inst_copy = dict(inst)
        inst_copy["instance_id"] = f"AZR_{idx:02d}"
        curriculum.append(inst_copy)

    curr_meta = save_curriculum4(curriculum)
    print(f"[Step 1A] Frozen {len(curriculum)} AZR curriculum problems -> {curr_meta['path']} (SHA12={curr_meta['sha12']})", flush=True)

    # Evaluate parent v_rsi_r1 on frozen azr_curriculum4 (5.0s x 2 seeds + 1.5s probe)
    parent_azr_eval = evaluate_genome_suite(
        v_rsi_r1_code, curriculum, max_lines=550, seeds=EVAL_SEEDS, include_probe_15s=True
    )
    print(
        f"  Parent v_rsi_r1 on azr_curriculum4: mean={parent_azr_eval['mean_score']} "
        f"feas={parent_azr_eval['feasible_runs']}/{parent_azr_eval['total_runs']} "
        f"pp={[p['mean_score'] for p in parent_azr_eval['per_problem']]}",
        flush=True,
    )
    state["step1a_challenger"] = {
        "elapsed_sec": round(time.perf_counter() - t_1a, 2),
        "curriculum_manifest": curr_meta,
        "passing_pool_count": len(passing_pool),
        "selected_count": len(curriculum),
        "parent_v_rsi_r1_eval": parent_azr_eval,
        "candidates": challenger_candidates,
    }
    save_atomic(CKPT_JSON_PATH, state)

    # ---------------- STEP 1B-A: Arm A (Direct-Expand, max 700 lines) ----------------
    print(f"\n[Step 1B-A: Arm Direct-Expand] Starting {arm_steps_count} immediate-ratchet steps (max 700 lines)...", flush=True)
    t_a = time.perf_counter()
    arm_a_code = v_rsi_r1_code
    arm_a_eval = parent_azr_eval
    arm_a_hist: list[str] = []
    arm_a_steps: list[dict[str, Any]] = []
    arm_a_prom = 0

    for st in range(1, arm_steps_count + 1):
        p_lines = int(arm_a_eval["line_count"])
        p_stmts = int(arm_a_eval["ast_stmt_count"])
        p_score = float(arm_a_eval["mean_score"])
        allowed = min(DIRECT_MAX_NET_ADD, max(0, DIRECT_MAX_LINES - p_lines))

        prompt = build_arm_a_prompt(arm_a_code, arm_a_eval, st, arm_a_hist)
        tag = f"r3f2_arm_a_s{st}"
        all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": sha12_text(prompt)})
        resp = client.call(prompt, tag=tag)

        ok_p, cand_code, pinfo = apply_search_replace_strict(
            arm_a_code, resp["text"], max_net_add=allowed, max_total_lines=DIRECT_MAX_LINES
        )
        srec: dict[str, Any] = {
            "step": st,
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
            "parent_lines": p_lines,
            "parent_stmts": p_stmts,
            "parent_score": p_score,
            "allowed_net_add": allowed,
            "patch_applied": ok_p,
            "patch_info": pinfo,
            "promoted": False,
        }
        if ok_p:
            mock_ok, mock_det = run_3scenario_mock_gate(cand_code, max_lines=DIRECT_MAX_LINES)
            srec["mock_gate"] = {"ok": mock_ok, "scenarios": mock_det}
            if mock_ok:
                ev = evaluate_genome_suite(cand_code, curriculum, max_lines=DIRECT_MAX_LINES, seeds=EVAL_SEEDS, include_probe_15s=True)
                req = ast_stmt_mdl_required_gain(p_stmts, ev["ast_stmt_count"])
                delta = round(ev["mean_score"] - p_score, 4)
                d_stmts = ev["ast_stmt_count"] - p_stmts
                passed = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req)
                srec["eval"] = ev
                srec["delta"] = delta
                srec["delta_stmts"] = d_stmts
                srec["mdl_req"] = req
                srec["passed_mdl"] = passed
                if passed:
                    arm_a_code = cand_code
                    arm_a_eval = ev
                    srec["promoted"] = True
                    arm_a_prom += 1
                    arm_a_hist.append(
                        f"  - step {st}: PROMOTED | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']} "
                        f"| score {p_score}->{ev['mean_score']} (delta={delta:+.4f} >= {req:+.4f})"
                    )
                else:
                    arm_a_hist.append(
                        f"  - step {st}: REJECTED_MDL | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']} "
                        f"| score {p_score}->{ev['mean_score']} (delta={delta:+.4f} < {req:+.4f})"
                    )
            else:
                srec["eval"] = None
                arm_a_hist.append(f"  - step {st}: REJECTED_MOCK")
        else:
            srec["mock_gate"] = None
            srec["eval"] = None
            arm_a_hist.append(f"  - step {st}: REJECTED_PATCH ({pinfo.get('reason')}, net_add={pinfo.get('net_add')}, tot={pinfo.get('total_lines')})")

        arm_a_steps.append(srec)
        (PROTO_DIR / f"direct_step{st}.py").write_text(arm_a_code, encoding="utf-8")
        el = time.perf_counter() - t_run_start
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        sc_s = str(srec["eval"]["mean_score"]) if srec.get("eval") else f"REJECT({pinfo.get('reason') or 'mock'})"
        print(
            f"  [Arm A Step {st}/3 | call {done_c}/{MAX_TOTAL_CALLS}] cand={sc_s} -> parent={arm_a_eval['mean_score']} "
            f"({arm_a_eval['line_count']}L/{arm_a_eval['ast_stmt_count']}S) prom={srec['promoted']} | el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["step1b_arm_a_direct"] = {
            "elapsed_sec": round(time.perf_counter() - t_a, 2),
            "promoted_count": arm_a_prom,
            "final_eval": arm_a_eval,
            "steps": arm_a_steps,
        }
        save_atomic(CKPT_JSON_PATH, state)

    (PROTO_DIR / "v_azr_direct.py").write_text(arm_a_code, encoding="utf-8")

    # ---------------- STEP 1B-B: Arm B (Compress-Modular-ConceptLib, max 550 lines) ----------------
    print(f"\n[Step 1B-B: Arm Compress-Modular-ConceptLib] Starting Step 1 Compression + {arm_steps_count - 1} Evolution step(s) (max 550 lines)...", flush=True)
    t_b = time.perf_counter()
    arm_b_code = v_rsi_r1_code
    arm_b_eval = parent_azr_eval
    arm_b_hist: list[str] = []
    arm_b_steps: list[dict[str, Any]] = []
    arm_b_prom = 0
    arm_b_compress_succeeded = False

    for st in range(1, arm_steps_count + 1):
        p_lines = int(arm_b_eval["line_count"])
        p_stmts = int(arm_b_eval["ast_stmt_count"])
        p_score = float(arm_b_eval["mean_score"])

        if st == 1:
            prompt = build_arm_b_compress_prompt(arm_b_code, arm_b_eval)
            allowed = 0  # compression step must NOT increase lines
            max_l = MODULAR_COMPRESS_MAX_LINES
        else:
            prompt = build_arm_b_evolve_prompt(arm_b_code, arm_b_eval, st, arm_b_hist)
            allowed = min(MODULAR_EVOLVE_MAX_NET_ADD, max(0, MODULAR_MAX_LINES - p_lines))
            max_l = MODULAR_MAX_LINES

        tag = f"r3f2_arm_b_s{st}"
        all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": sha12_text(prompt)})
        resp = client.call(prompt, tag=tag)

        ok_p, cand_code, pinfo = apply_search_replace_strict(
            arm_b_code, resp["text"], max_net_add=allowed, max_total_lines=max_l
        )
        srec = {
            "step": st,
            "mode": "compress_modular" if st == 1 else "evolve_modular",
            "call_idx": resp["call_idx"],
            "agy_elapsed_sec": resp["elapsed_sec"],
            "tokens": resp["tokens"],
            "parent_lines": p_lines,
            "parent_stmts": p_stmts,
            "parent_score": p_score,
            "allowed_net_add": allowed,
            "max_lines_step": max_l,
            "patch_applied": ok_p,
            "patch_info": pinfo,
            "promoted": False,
        }
        if ok_p:
            mock_ok, mock_det = run_3scenario_mock_gate(cand_code, max_lines=max_l)
            srec["mock_gate"] = {"ok": mock_ok, "scenarios": mock_det}
            if mock_ok:
                ev = evaluate_genome_suite(cand_code, curriculum, max_lines=max_l, seeds=EVAL_SEEDS, include_probe_15s=True)
                srec["eval"] = ev
                d_stmts = ev["ast_stmt_count"] - p_stmts
                delta = round(ev["mean_score"] - p_score, 4)
                srec["delta"] = delta
                srec["delta_stmts"] = d_stmts
                if st == 1:
                    c_lines_ok = ev["line_count"] <= MODULAR_COMPRESS_MAX_LINES
                    c_stmts_ok = d_stmts <= -MODULAR_COMPRESS_MIN_STMT_REDUCTION
                    c_mods_ok = ev["reusable_concept_count"] >= MODULAR_COMPRESS_MIN_MODULES
                    c_score_ok = ev["mean_score"] >= (p_score - MODULAR_COMPRESS_MAX_SCORE_DROP)
                    c_err_ok = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0)
                    passed = bool(c_lines_ok and c_stmts_ok and c_mods_ok and c_score_ok and c_err_ok)
                    srec["compress_gate_detail"] = {
                        "lines_le_420": c_lines_ok,
                        "delta_stmts_le_m60": c_stmts_ok,
                        "reusable_modules_ge_3": c_mods_ok,
                        "score_within_050": c_score_ok,
                        "zero_err": c_err_ok,
                    }
                    if passed:
                        arm_b_code = cand_code
                        arm_b_eval = ev
                        srec["promoted"] = True
                        arm_b_prom += 1
                        arm_b_compress_succeeded = True
                        arm_b_hist.append(
                            f"  - step 1 (COMPRESS): PROMOTED | lines {p_lines}->{ev['line_count']}, "
                            f"stmts {p_stmts}->{ev['ast_stmt_count']} (d={d_stmts:+d}), modules={ev['reusable_concept_count']} "
                            f"| score {p_score}->{ev['mean_score']} (delta={delta:+.4f})"
                        )
                    else:
                        arm_b_hist.append(
                            f"  - step 1 (COMPRESS): REJECTED | lines={ev['line_count']}/420, d_stmts={d_stmts}/-60, "
                            f"modules={ev['reusable_concept_count']}/3, score={ev['mean_score']} vs min={round(p_score - 0.5, 4)}"
                        )
                else:
                    req = ast_stmt_mdl_required_gain(p_stmts, ev["ast_stmt_count"])
                    passed = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req)
                    srec["mdl_req"] = req
                    srec["passed_mdl"] = passed
                    if passed:
                        arm_b_code = cand_code
                        arm_b_eval = ev
                        srec["promoted"] = True
                        arm_b_prom += 1
                        arm_b_hist.append(
                            f"  - step {st}: PROMOTED | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']}, "
                            f"modules={ev['reusable_concept_count']} | score {p_score}->{ev['mean_score']} (delta={delta:+.4f} >= {req:+.4f})"
                        )
                    else:
                        arm_b_hist.append(
                            f"  - step {st}: REJECTED_MDL | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']} "
                            f"| score {p_score}->{ev['mean_score']} (delta={delta:+.4f} < {req:+.4f})"
                        )
            else:
                srec["eval"] = None
                arm_b_hist.append(f"  - step {st}: REJECTED_MOCK")
        else:
            srec["mock_gate"] = None
            srec["eval"] = None
            arm_b_hist.append(f"  - step {st}: REJECTED_PATCH ({pinfo.get('reason')}, net_add={pinfo.get('net_add')}, tot={pinfo.get('total_lines')})")

        arm_b_steps.append(srec)
        (PROTO_DIR / f"modular_step{st}.py").write_text(arm_b_code, encoding="utf-8")
        el = time.perf_counter() - t_run_start
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        sc_s = str(srec["eval"]["mean_score"]) if srec.get("eval") else f"REJECT({pinfo.get('reason') or 'mock'})"
        print(
            f"  [Arm B Step {st}/3 | call {done_c}/{MAX_TOTAL_CALLS}] cand={sc_s} -> parent={arm_b_eval['mean_score']} "
            f"({arm_b_eval['line_count']}L/{arm_b_eval['ast_stmt_count']}S/mod={arm_b_eval['reusable_concept_count']}) "
            f"prom={srec['promoted']} | el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["step1b_arm_b_modular"] = {
            "elapsed_sec": round(time.perf_counter() - t_b, 2),
            "compress_step1_succeeded": arm_b_compress_succeeded,
            "promoted_count": arm_b_prom,
            "final_eval": arm_b_eval,
            "steps": arm_b_steps,
        }
        save_atomic(CKPT_JSON_PATH, state)

    (PROTO_DIR / "v_azr_modular.py").write_text(arm_b_code, encoding="utf-8")

    # ---------------- STEP 1C: Non-Specialization Zero-Shot Transfer Diagnostics (0 API calls) ----------------
    print("\n[Step 1C] Running zero-shot transfer & forgetting diagnostics (0 API calls)...", flush=True)
    t_1c = time.perf_counter()
    old_t4 = load_old_train4()
    old_t4_hard = list(json.loads(OLD_TRAIN4_HARD_PATH.read_text("utf-8"))["instances"])
    ext_diag12 = list(json.loads(EXT_DIAG12_PATH.read_text("utf-8"))["instances"])

    eval_arms = [
        ("v_rsi_r1", v_rsi_r1_code, 550),
        ("v_azr_direct", arm_a_code, DIRECT_MAX_LINES),
        ("v_azr_modular", arm_b_code, MODULAR_MAX_LINES),
    ]

    def _run_diag_suite(name: str, insts: list[dict[str, Any]]) -> dict[str, Any]:
        res_by_arm: dict[str, Any] = {}
        for aname, acode, amaxl in eval_arms:
            ev = evaluate_genome_suite(acode, insts, max_lines=amaxl, seeds=EVAL_SEEDS, include_probe_15s=False)
            fam_agg: dict[str, Any] = {}
            for fam in sorted({p["family"] for p in ev["per_problem"]}):
                fps = [p for p in ev["per_problem"] if p["family"] == fam]
                fam_runs = [r for p in fps for r in p["runs"]]
                feas_costs = [r["cost"] for r in fam_runs if r["feasible"]]
                fam_agg[fam] = {
                    "mean_score": round(sum(p["mean_score"] for p in fps) / len(fps), 4),
                    "feasible_rate": round(sum(1 for r in fam_runs if r["feasible"]) / len(fam_runs), 4),
                    "mean_raw_cost_feasible": round(sum(feas_costs) / len(feas_costs), 2) if feas_costs else None,
                }
            res_by_arm[aname] = {
                "mean_score": ev["mean_score"],
                "feasible_rate": ev["feasible_rate"],
                "crash_count": ev["crash_count"],
                "timeout_count": ev["timeout_count"],
                "by_family": fam_agg,
                "per_problem_means": {p["instance_id"]: p["mean_score"] for p in ev["per_problem"]},
            }
            print(f"  [Diag {name:16s}] {aname:14s}: mean={ev['mean_score']:8.4f} feas={ev['feasible_runs']}/{ev['total_runs']}", flush=True)
        return res_by_arm

    diag_old_t4 = _run_diag_suite("old_train4", old_t4)
    diag_old_hard = _run_diag_suite("old_train4_hard", old_t4_hard)
    diag_ext12 = _run_diag_suite("external_diag12", ext_diag12)

    state["step1c_transfer_diagnostics"] = {
        "elapsed_sec": round(time.perf_counter() - t_1c, 2),
        "old_train4": diag_old_t4,
        "old_train4_hard": diag_old_hard,
        "external_diag12_zero_shot": diag_ext12,
    }

    # ---------------- Final Audits & Summary ----------------
    prompt_audit = audit_prompts_clean(all_prompts)
    hygiene_end = check_hygiene()
    tokens_total = client.token_totals()
    cum_calls = client.used_calls()

    frozen_genomes: dict[str, Any] = {}
    for gname, lim in (
        ("v_rsi_r1_parent.py", 550),
        ("v_azr_direct.py", DIRECT_MAX_LINES),
        ("v_azr_modular.py", MODULAR_MAX_LINES),
    ):
        gp = PROTO_DIR / gname
        txt = gp.read_text("utf-8")
        ok_a, errs_a = audit_genome_ast(txt, max_lines=lim)
        cm = audit_concept_modules(txt)
        frozen_genomes[gname] = {
            "path": str(gp.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha256_file(gp)[:12],
            "lines": cm["lines"],
            "ast_stmts": cm["ast_stmts"],
            "reusable_concept_count": cm["reusable_concept_count"],
            "reusable_concept_names": cm["reusable_concept_names"],
            "ast_limit_pass": ok_a,
            "ast_limit": lim,
            "ast_errors": errs_a,
        }

    state["summary_3axis_comparison"] = {
        "v_rsi_r1": {
            "lines": frozen_genomes["v_rsi_r1_parent.py"]["lines"],
            "stmts": frozen_genomes["v_rsi_r1_parent.py"]["ast_stmts"],
            "reusable_modules": frozen_genomes["v_rsi_r1_parent.py"]["reusable_concept_count"],
            "azr_curriculum4": parent_azr_eval["mean_score"],
            "old_train4": diag_old_t4["v_rsi_r1"]["mean_score"],
            "old_train4_hard": diag_old_hard["v_rsi_r1"]["mean_score"],
            "external_diag12_zero_shot": diag_ext12["v_rsi_r1"]["mean_score"],
        },
        "v_azr_direct": {
            "lines": frozen_genomes["v_azr_direct.py"]["lines"],
            "stmts": frozen_genomes["v_azr_direct.py"]["ast_stmts"],
            "reusable_modules": frozen_genomes["v_azr_direct.py"]["reusable_concept_count"],
            "promoted_steps": arm_a_prom,
            "azr_curriculum4": arm_a_eval["mean_score"],
            "old_train4": diag_old_t4["v_azr_direct"]["mean_score"],
            "old_train4_hard": diag_old_hard["v_azr_direct"]["mean_score"],
            "external_diag12_zero_shot": diag_ext12["v_azr_direct"]["mean_score"],
        },
        "v_azr_modular": {
            "lines": frozen_genomes["v_azr_modular.py"]["lines"],
            "stmts": frozen_genomes["v_azr_modular.py"]["ast_stmts"],
            "reusable_modules": frozen_genomes["v_azr_modular.py"]["reusable_concept_count"],
            "compress_step1_ok": arm_b_compress_succeeded,
            "promoted_steps": arm_b_prom,
            "azr_curriculum4": arm_b_eval["mean_score"],
            "old_train4": diag_old_t4["v_azr_modular"]["mean_score"],
            "old_train4_hard": diag_old_hard["v_azr_modular"]["mean_score"],
            "external_diag12_zero_shot": diag_ext12["v_azr_modular"]["mean_score"],
        },
    }
    state["agy_usage"] = {
        "cumulative_calls": cum_calls,
        "max_total_calls": MAX_TOTAL_CALLS,
        "token_totals": tokens_total,
        "ledger_path": str(LEDGER_PATH),
        "all_ledger_calls": client._load_ledger()["calls"],
    }
    state["cleanroom_audit"] = cleanroom
    state["frozen_genomes"] = frozen_genomes
    state["prompt_audit"] = prompt_audit
    state["all_emitted_prompts"] = all_prompts
    state["hygiene_start"] = hygiene_start
    state["hygiene_end"] = hygiene_end
    state["total_wall_elapsed_sec"] = round(time.perf_counter() - t_run_start, 2)

    save_atomic(FINAL_JSON_PATH, state)
    save_atomic(CKPT_JSON_PATH, state)
    out_sha12 = sha256_file(FINAL_JSON_PATH)[:12]
    print(f"\n=== DONE Phase R3-F2 Proto in {state['total_wall_elapsed_sec']}s ===", flush=True)
    print(f"Output: {FINAL_JSON_PATH} (SHA12={out_sha12}) | cum_calls={cum_calls}/{MAX_TOTAL_CALLS}", flush=True)
    print(json.dumps(state["summary_3axis_comparison"], ensure_ascii=False, indent=2), flush=True)
    print("Prompt Audit:", json.dumps(prompt_audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
