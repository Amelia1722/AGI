"""Phase R3-F2 Prototype Retry 1 (4-Defect Fixed Version):
- Fix 1: Zero-hint balanced Autonomous Challenger (4 generators/call: 2 Category F + 2 Category C;
  balanced 2C + 2F selection -> r3f_azr/data/azr_curriculum4_r1.json; auto 3v3 or 2v2 within <= 8 calls).
- Fix 2: Calibrated Arm B Compress-Modular-ConceptLib:
  * Step 1 allows single Python code block full-replacement refactoring:
    lines <= 480, delta_ast_stmts <= -35, reusable_concept_count >= 2, AZR drop <= 1.50, Retention PASS.
  * Steps 2-3 use strict SEARCH/REPLACE (max 550L, allowed_net_add <= 100), AST-stmt MDL,
    reusable_concept_count >= 2 preservation, and Retention PASS.
  * Arm A Direct-Expand (max 700L, allowed_net_add <= 140) uses identical curriculum, calls, and Retention Guard.
- Fix 3: Lightweight Non-Forgetting Retention Guard on existing train4_hard.json (H1..H4 anonymized feedback).
- Fix 4: 100% cumulative prompt persistence after every agy call + assert len(all_emitted_prompts) == cumulative_calls.

MAX_TOTAL_CALLS = 8. NEVER opens external_holdout12_sealed.json (external_holdout12_touched == False).
Zero edits to any frozen/immutable asset. Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/.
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

from r3d_agy import DEFAULT_MODEL, AgyClient, validate_model  # noqa: E402
from r3d_arena import (  # noqa: E402
    load_train4 as load_old_train4,
    strip_for_solver,
    structural_profile,
    verify_and_score,
)
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402
from r3e_patcher import apply_search_replace_strict  # noqa: E402
from r3f_azr_challenger_r1 import (  # noqa: E402
    CURRICULUM4_R1_PATH,
    HEADLESS_NO_TOOL_PREFIX,
    build_challenger_prompt_r1,
    check_rule11_and_classify,
    extract_generator_blocks,
    run_generator_isolated,
    save_curriculum4_r1,
    select_balanced_curriculum4,
    validate_and_bound_generated_instance,
)

RETRY1_DIR = REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1"
V_RSI_R1_PATH = RETRY1_DIR / "v_rsi_r1.py"
OLD_TRAIN4_HARD_PATH = R3E_DIR / "data" / "train4_hard.json"
EXT_DIAG12_PATH = REPO_ROOT / "r3f_external" / "data" / "external_diag12.json"

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3f_azr"
PROTO_R1_DIR = OUT_DIR / "proto_r1"
FINAL_JSON_PATH = OUT_DIR / "stage_r3f2_azr_proto_r1_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "stage_r3f2_azr_proto_r1_ckpt.json"
LEDGER_PATH = OUT_DIR / "agy_usage_r3f2_r1_ledger.json"

MAX_TOTAL_CALLS = 8
TIME_BUDGET_SEC = 5.0
PROBE_BUDGET_SEC = 1.5
EVAL_SEEDS = (0, 1)

DIRECT_MAX_LINES = 700
DIRECT_MAX_NET_ADD = 140

MODULAR_MAX_LINES = 550
MODULAR_COMPRESS_MAX_LINES = 480
MODULAR_COMPRESS_MIN_STMT_REDUCTION = 35
MODULAR_COMPRESS_MIN_MODULES = 2
MODULAR_COMPRESS_MAX_SCORE_DROP = 1.50
MODULAR_EVOLVE_MAX_NET_ADD = 100

RETENTION_MAX_MEAN_DROP = 3.0
RETENTION_MAX_PROB_DROP = 15.0

# Verify immutable assets (NEVER touching sealed external_holdout12_sealed.json)
REQUIRED_STARTUP_SHA12: dict[str, tuple[Path, str]] = {
    "v_rsi_r1.py": (V_RSI_R1_PATH, "cb228198ccf9"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_agy.py": (R3D_DIR / "r3d_agy.py", "6d3814ff1f31"),
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
    "train4_hard.json": (OLD_TRAIN4_HARD_PATH, "6419151d5b0d"),
    "external_diag12.json": (EXT_DIAG12_PATH, "868b42643a6b"),
    "azr_curriculum4.json": (R3F_AZR_DIR / "data" / "azr_curriculum4.json", "0dd7294ea9c5"),
    "stage_r3f2_azr_proto_seed0.json": (OUT_DIR / "stage_r3f2_azr_proto_seed0.json", "aa128a23a0bf"),
    "v_azr_direct.py": (OUT_DIR / "proto" / "v_azr_direct.py", "14b5e32ac77d"),
    "v_azr_modular.py": (OUT_DIR / "proto" / "v_azr_modular.py", "c6b28f3a1f78"),
}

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
    "train4_hard",
    "tr_h1",
    "tr_h2",
    "tr_h3",
    "tr_h4",
)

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
    "dot_product",
    "dot-product",
    "residual balance",
    "critical path",
    "overfit",
    "cross-valid",
    "k-fold",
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


def extract_full_python_genome(raw_text: str, *, max_total_lines: int) -> tuple[bool, str, dict[str, Any]]:
    """Extract a single complete Python code block defining solve() for Arm B Step 1 full-replacement."""
    norm = raw_text.replace("\r\n", "\n")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", norm, flags=re.DOTALL | re.IGNORECASE)
    solve_blocks = [b.strip("\n") + "\n" for b in blocks if re.search(r"^\s*def\s+solve\s*\(", b, flags=re.MULTILINE)]
    if len(solve_blocks) == 0:
        return False, "", {"reason": "no_full_python_block_with_solve", "blocks_found": len(blocks)}
    if len(solve_blocks) > 1:
        return False, "", {"reason": "multiple_solve_blocks_found", "solve_blocks_found": len(solve_blocks)}

    code = solve_blocks[0]
    n_lines = len(code.splitlines())
    if n_lines > max_total_lines:
        return False, "", {
            "reason": "max_total_lines_exceeded",
            "total_lines": n_lines,
            "max_total_lines": max_total_lines,
            "blocks_found": 1,
        }
    ok_ast, errs = audit_genome_ast(code, max_lines=max_total_lines)
    if not ok_ast:
        return False, "", {
            "reason": "ast_audit_failed",
            "total_lines": n_lines,
            "errors": errs,
            "blocks_found": 1,
        }
    return True, code, {"reason": "ok", "total_lines": n_lines, "blocks_found": 1, "mode": "full_replace"}


def _eval_with_limit(
    genome_code: str,
    full_instance: dict[str, Any],
    *,
    max_lines: int,
    time_budget_sec: float = TIME_BUDGET_SEC,
    seed: int = 0,
    hard_timeout_sec: float | None = None,
) -> dict[str, Any]:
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


def check_retention_guard(cand_hard_eval: dict[str, Any], ref_hard_eval: dict[str, Any]) -> dict[str, Any]:
    """Fix 3: Lightweight Non-Forgetting Retention Guard against parent v_rsi_r1 on train4_hard.json.
    All 3 conditions required:
      1. cand_hard_mean >= ref_hard_mean - 3.0
      2. cand_hard_feasible_runs >= max(6, ref_hard_feasible_runs - 1)
      3. No individual problem (H1..H4) drops > 15.0 pt vs parent AND no parent-feasible (>= 0.5) problem collapses to 0.0.
    """
    ref_mean = float(ref_hard_eval["mean_score"])
    cand_mean = float(cand_hard_eval["mean_score"])
    ref_feas = int(ref_hard_eval["feasible_runs"])
    cand_feas = int(cand_hard_eval["feasible_runs"])
    feas_req = max(6, ref_feas - 1)

    mean_ok = cand_mean >= (ref_mean - RETENTION_MAX_MEAN_DROP - 1e-9)
    feas_ok = cand_feas >= feas_req
    err_ok = (int(cand_hard_eval.get("crash_count", 0)) == 0) and (int(cand_hard_eval.get("timeout_count", 0)) == 0)

    failures: list[str] = []
    if not err_ok:
        failures.append(f"err(cr={cand_hard_eval.get('crash_count')},to={cand_hard_eval.get('timeout_count')})")
    if not mean_ok:
        failures.append(f"mean={cand_mean:.2f}<min({ref_mean - RETENTION_MAX_MEAN_DROP:.2f})")
    if not feas_ok:
        failures.append(f"feas={cand_feas}/{cand_hard_eval.get('total_runs', 8)}<min({feas_req})")

    per_prob_deltas: dict[str, dict[str, Any]] = {}
    prob_ok = True
    ref_pp = ref_hard_eval["per_problem"]
    cand_pp = cand_hard_eval["per_problem"]
    for idx, (rp, cp) in enumerate(zip(ref_pp, cand_pp), 1):
        hid = f"H{idx}"
        delta = round(float(cp["mean_score"]) - float(rp["mean_score"]), 4)
        drop_fail = delta < (-RETENTION_MAX_PROB_DROP - 1e-9)
        feas_collapse = (float(rp["feasible_rate"]) >= 0.5) and (float(cp["feasible_rate"]) <= 0.0)
        per_prob_deltas[hid] = {
            "ref_score": float(rp["mean_score"]),
            "cand_score": float(cp["mean_score"]),
            "delta": delta,
            "ref_feas": float(rp["feasible_rate"]),
            "cand_feas": float(cp["feasible_rate"]),
            "drop_fail": drop_fail,
            "feas_collapse": feas_collapse,
        }
        if drop_fail or feas_collapse:
            prob_ok = False
            failures.append(
                f"{hid}(delta={delta:+.2f},feas={rp['feasible_rate']}->{cp['feasible_rate']})"
            )

    passed = bool(mean_ok and feas_ok and err_ok and prob_ok)
    return {
        "passed": passed,
        "mean_ok": mean_ok,
        "feas_ok": feas_ok,
        "err_ok": err_ok,
        "prob_ok": prob_ok,
        "ref_mean": ref_mean,
        "cand_mean": cand_mean,
        "ref_feas": ref_feas,
        "cand_feas": cand_feas,
        "feas_req": feas_req,
        "per_problem": per_prob_deltas,
        "failures": failures,
    }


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
    anon_prefix: str = "C",
) -> dict[str, Any]:
    per_problem: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_feasible = 0
    total_runs = 0
    timeout_count = 0
    crash_count = 0

    for idx, inst in enumerate(instances):
        anon_id = f"{anon_prefix}{idx + 1}"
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
                "category": inst.get("category"),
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
        cat_tag = f" [{p['category']}]" if p.get("category") else ""
        rows.append(
            f"  - {p['anon_id']}{cat_tag}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
            f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']}, alldiff={sp['n_alldiff_groups']} | "
            f"feasible_rate={p['feasible_rate']}, mean_score@5.0s={p['mean_score']} (min={p['min_score']}, max={p['max_score']}), "
            f"mean_viol={p['mean_violations']} | conv(seed0): score@1.5s={pr.get('score_1_5s')} -> score@5.0s={s50} "
            f"(delta={p['score_gain_1_5s_to_5s']}), viol@1.5s={pr.get('viol_1_5s')} -> viol@5.0s={v50}, wall_ms={p['mean_wall_ms']}"
        )
    return "\n".join(rows)


def _retention_baseline_block(ref_hard_eval: dict[str, Any]) -> str:
    parts = [
        f"H{idx}={p['mean_score']:.2f}(feas={p['feasible_rate']})"
        for idx, p in enumerate(ref_hard_eval["per_problem"], 1)
    ]
    return (
        "RETENTION GUARD CONTRACT (MUST ALSO PASS ON PRIOR SUITE H1..H4):\n"
        f"- Prior baseline aggregate: mean={ref_hard_eval['mean_score']:.2f}, feasible={ref_hard_eval['feasible_runs']}/{ref_hard_eval['total_runs']} "
        f"| {', '.join(parts)}\n"
        f"- Promotion requires: hard_mean >= {ref_hard_eval['mean_score'] - RETENTION_MAX_MEAN_DROP:.2f}, "
        f"feasible >= {max(6, int(ref_hard_eval['feasible_runs']) - 1)}/8, no H1..H4 drops > {RETENTION_MAX_PROB_DROP:.1f} pt, "
        "and no previously feasible (feas >= 0.5) problem collapses to 0.0.\n"
    )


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


def build_arm_a_prompt_r1(
    parent_code: str,
    parent_eval: dict[str, Any],
    ref_hard_eval: dict[str, Any],
    step_t: int,
    total_steps: int,
    history: list[str],
) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    allowed = min(DIRECT_MAX_NET_ADD, max(0, DIRECT_MAX_LINES - p_lines))
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing recursive solver evolution (Arm Direct-Expand, step {step_t} of {total_steps}).\n"
        "Inspect the anonymized 1.5s->5.0s execution telemetry below, diagnose bottlenecks across both feasibility-hard [F] "
        "and cost-hard [C] profiles, and emit strict SEARCH/REPLACE block(s) that improve general algorithmic performance "
        "without causing regressions on prior diverse structures.\n\n"
        + _patch_format_block(p_lines, DIRECT_MAX_LINES, allowed, p_stmts)
        + "\n"
        + _retention_baseline_block(ref_hard_eval)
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


def build_arm_b_compress_prompt_r1(
    parent_code: str,
    parent_eval: dict[str, Any],
    ref_hard_eval: dict[str, Any],
    total_steps: int,
) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    target_stmts = p_stmts - MODULAR_COMPRESS_MIN_STMT_REDUCTION
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing Step 1 of {total_steps} (MANDATORY FULL-FILE COMPRESSION & REUSABLE MODULE EXTRACTION).\n"
        "Refactor the current monolithic solver into a cleaner, shorter, modular version WITHOUT losing performance, "
        "freeing capacity for subsequent evolution steps while extracting reusable top-level algorithmic building blocks.\n\n"
        "STRICT COMPRESSION & MODULARITY GATE (ALL REQUIRED TO PROMOTE):\n"
        f"1. Total lines MUST be <= {MODULAR_COMPRESS_MAX_LINES} lines (currently {p_lines} lines; aim for 400-460 lines for safety margin).\n"
        f"2. Total AST statements MUST be <= {target_stmts} (reduction of >= {MODULAR_COMPRESS_MIN_STMT_REDUCTION} AST statements from current {p_stmts}; "
        "semicolon packing does NOT reduce AST statement count — genuinely unify repeated loops, state updates, and helper logic!).\n"
        f"3. Define >= {MODULAR_COMPRESS_MIN_MODULES} (aim for 3-4) top-level helper functions OUTSIDE `solve()` (excluding `_eval_state` and `solve`), "
        "EACH having >= 15 AST nodes AND called from >= 2 distinct call sites in the file (true reusable modules!).\n"
        f"4. Mean score on C1..C4 MUST remain >= {round(parent_eval['mean_score'] - MODULAR_COMPRESS_MAX_SCORE_DROP, 4)} "
        f"(within {MODULAR_COMPRESS_MAX_SCORE_DROP:.2f} pt of current {parent_eval['mean_score']}) with 0 crashes and 0 timeouts, AND pass the Retention Guard below.\n"
        "5. Pure Python stdlib ONLY (allowed: math, random, time, heapq, bisect, collections, itertools, functools, array, statistics, copy, operator, typing, __future__). NO os/sys/subprocess/open/eval/exec/getattr.\n"
        "6. OUTPUT FORMAT: Emit EXACTLY ONE complete standalone ```python ... ``` code block containing the entire refactored file (do NOT use SEARCH/REPLACE in Step 1).\n\n"
        + _retention_baseline_block(ref_hard_eval)
        + "\nANONYMIZED TELEMETRY OF CURRENT PARENT:\n"
        + f"  aggregate: mean_score={parent_eval['mean_score']}, feasible={parent_eval['feasible_runs']}/{parent_eval['total_runs']}, "
        + f"lines={p_lines}, ast_stmts={p_stmts}, reusable_modules={parent_eval['reusable_concept_count']}\n"
        + _telemetry_rows(parent_eval)
        + f"\n\nCURRENT PARENT FILE (`genome.py`, lines={p_lines}, ast_stmts={p_stmts}):\n```python\n"
        + lf.rstrip("\n")
        + "\n```\n\nOutput EXACTLY ONE complete ```python ... ``` block (<= 465 lines, <= "
        + str(target_stmts)
        + " AST statements, >= 2 reusable top-level helper functions).\n"
    )


def build_arm_b_evolve_prompt_r1(
    parent_code: str,
    parent_eval: dict[str, Any],
    ref_hard_eval: dict[str, Any],
    step_t: int,
    total_steps: int,
    history: list[str],
) -> str:
    lf = parent_code.replace("\r\n", "\n")
    p_lines = len(lf.splitlines())
    p_stmts = int(parent_eval["ast_stmt_count"])
    allowed = min(MODULAR_EVOLVE_MAX_NET_ADD, max(0, MODULAR_MAX_LINES - p_lines))
    hist = "\n".join(history) if history else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing modular solver evolution (Arm Compress-Modular, step {step_t} of {total_steps}).\n"
        "Build on and reuse the top-level helper modules already present in the parent file (MUST preserve >= "
        f"{MODULAR_COMPRESS_MIN_MODULES} qualifying top-level reusable modules, each >= 15 AST nodes and called at >= 2 sites). "
        "Diagnose the anonymized 1.5s->5.0s telemetry bottlenecks below and emit strict SEARCH/REPLACE block(s) "
        "to improve general performance under the 550-line and AST-statement budget.\n\n"
        + _patch_format_block(p_lines, MODULAR_MAX_LINES, allowed, p_stmts)
        + "\n"
        + _retention_baseline_block(ref_hard_eval)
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
    """Full-prompt leak check + scaffold-only domain/hint check across 100% of emitted prompts."""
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


def call_and_persist_prompt(
    client: AgyClient,
    all_prompts: list[dict[str, Any]],
    state: dict[str, Any],
    prompt: str,
    tag: str,
) -> dict[str, Any]:
    """Fix 4: Persist every emitted prompt to checkpoint immediately after each agy call."""
    resp = client.call(prompt, tag=tag)
    all_prompts.append(
        {
            "call_idx": resp["call_idx"],
            "tag": tag,
            "prompt_text": prompt,
            "prompt_sha12": sha12_text(prompt),
        }
    )
    state["all_emitted_prompts"] = all_prompts
    save_atomic(CKPT_JSON_PATH, state)
    return resp


def run_step0_micro_smoke(v_rsi_r1_code: str) -> dict[str, Any]:
    """Step 0 (0 external API calls): 5 mandatory Fail-Fast micro-smoke checks."""
    t0 = time.perf_counter()
    print("[Step 0] Running 5-test Fail-Fast micro-smoke (0 API calls)...", flush=True)
    tests: dict[str, Any] = {}

    # Test 1: Infeasible x_planted generator MUST be rejected + strip_for_solver hides x_planted meta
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

    # Test 2: Rule 11 easy problem MUST be rejected + strip_for_solver strips metadata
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
    stripped_clean = False
    if ok_b2 and inst_easy is not None:
        st_pub = strip_for_solver(inst_easy)
        stripped_clean = all(
            k not in st_pub for k in ("x_planted_cost", "x_planted_violations", "planted_score_meta", "ref_trivial_cost", "ref_bound_cost")
        )
    r11 = (
        check_rule11_and_classify(inst_easy, v_rsi_r1_code, max_lines=550, seeds=(0,), time_budget_sec=0.5)
        if ok_b2 and inst_easy
        else {"passed": True, "reason": rsn2}
    )
    tests["test2_rule11_easy_problem_rejected"] = {
        "passed": ok_b2 and stripped_clean and (not r11["passed"]) and ("rule11_too_easy" in r11["reason"]),
        "reason": r11["reason"],
        "stripped_clean": stripped_clean,
        "mean_score": r11.get("mean_score"),
    }

    # Test 3: audit_concept_modules (>= 2 reusable modules; excludes tiny & 1-call helpers)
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
        "def tiny_alias(x):\n"
        "    return x + 1\n\n"
        "def single_use(xs):\n"
        "    tot = 0\n"
        "    for v in xs:\n"
        "        if v > 0:\n"
        "            tot += v * v\n"
        "    return tot\n\n"
        "def solve(problem, time_budget_sec, seed):\n"
        "    a = helper_a([1, 2]) + helper_a([3, 4])\n"
        "    b = helper_b([1, 2], a)\n"
        "    b2 = helper_b(b, 1)\n"
        "    _ = tiny_alias(1) + tiny_alias(2) + single_use(b2)\n"
        "    return [0] * problem['n_vars']\n"
    )
    cm = audit_concept_modules(sample_mod)
    tests["test3_audit_concept_modules"] = {
        "passed": (cm["reusable_concept_count"] == 2) and (cm["reusable_concept_names"] == ["helper_a", "helper_b"]),
        "detected": cm["reusable_concept_names"],
    }

    # Test 4: Full-replacement extractor + strict SEARCH/REPLACE + 550L/700L wrappers + import os + model guard
    ok_full, ext_code, _ = extract_full_python_genome(f"Here is refactored code:\n```python\n{sample_mod}```\n", max_total_lines=480)
    ok_full_dup, _, inf_dup = extract_full_python_genome(
        f"```python\n{sample_mod}```\n```python\n{sample_mod}```\n", max_total_lines=480
    )
    sr_text = "<<<<<<< SEARCH\n    return [0] * problem['n_vars']\n=======\n    res = [0] * problem['n_vars']\n    return res\n>>>>>>> REPLACE\n"
    ok_sr, sr_code, _ = apply_search_replace_strict(sample_mod, sr_text, max_net_add=5, max_total_lines=550)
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

    tests["test4_extract_patch_wrappers_and_guards"] = {
        "passed": (
            ok_full
            and (not ok_full_dup and inf_dup["reason"] == "multiple_solve_blocks_found")
            and ok_sr
            and ("res = [0]" in sr_code)
            and (not r550_rej["ok"] and r550_rej["error_type"] == "ASTAuditError")
            and r700_ok["ok"]
            and (not r700_rej["ok"] and r700_rej["error_type"] == "ASTAuditError")
            and (not ros_rej["ok"] and ros_rej["error_type"] == "ASTAuditError")
            and model_rej
        ),
        "full_extract_ok": ok_full,
        "full_dup_rejected": not ok_full_dup,
        "sr_ok": ok_sr,
        "r550_err": r550_rej["error_type"],
        "r700_ok_on_560": r700_ok["ok"],
        "r700_err_on_710": r700_rej["error_type"],
        "os_err": ros_rej["error_type"],
        "model_rejected": model_rej,
    }

    # Test 5: Retention guard rejects TR_H2_00-style collapse & passes healthy candidate + prompt audit on all 4 templates
    ref_hard_synth = {
        "mean_score": 44.83,
        "feasible_runs": 7,
        "total_runs": 8,
        "crash_count": 0,
        "timeout_count": 0,
        "per_problem": [
            {"instance_id": "TR_H1_00", "mean_score": 50.00, "feasible_rate": 1.0},
            {"instance_id": "TR_H2_00", "mean_score": 0.65, "feasible_rate": 0.5},
            {"instance_id": "TR_H3_00", "mean_score": 66.65, "feasible_rate": 1.0},
            {"instance_id": "TR_H4_00", "mean_score": 62.00, "feasible_rate": 1.0},
        ],
    }
    bad_hard_synth = {
        "mean_score": 24.36,
        "feasible_runs": 6,
        "total_runs": 8,
        "crash_count": 0,
        "timeout_count": 0,
        "per_problem": [
            {"instance_id": "TR_H1_00", "mean_score": 50.00, "feasible_rate": 1.0},
            {"instance_id": "TR_H2_00", "mean_score": -81.23, "feasible_rate": 0.0},
            {"instance_id": "TR_H3_00", "mean_score": 66.52, "feasible_rate": 1.0},
            {"instance_id": "TR_H4_00", "mean_score": 62.15, "feasible_rate": 1.0},
        ],
    }
    good_hard_synth = {
        "mean_score": 64.89,
        "feasible_runs": 8,
        "total_runs": 8,
        "crash_count": 0,
        "timeout_count": 0,
        "per_problem": [
            {"instance_id": "TR_H1_00", "mean_score": 50.00, "feasible_rate": 1.0},
            {"instance_id": "TR_H2_00", "mean_score": 80.29, "feasible_rate": 1.0},
            {"instance_id": "TR_H3_00", "mean_score": 66.62, "feasible_rate": 1.0},
            {"instance_id": "TR_H4_00", "mean_score": 62.63, "feasible_rate": 1.0},
        ],
    }
    ret_bad = check_retention_guard(bad_hard_synth, ref_hard_synth)
    ret_good = check_retention_guard(good_hard_synth, ref_hard_synth)

    dummy_azr_eval = {
        "mean_score": 15.0,
        "feasible_runs": 4,
        "total_runs": 8,
        "line_count": len(v_rsi_r1_code.splitlines()),
        "ast_stmt_count": count_ast_statements(v_rsi_r1_code),
        "reusable_concept_count": 0,
        "reusable_concept_names": [],
        "per_problem": [
            {
                "anon_id": "C1",
                "category": "C",
                "structural_profile": {"n_vars": 100, "min_domain": 2, "max_domain": 4, "n_quad_terms": 200, "n_linear_le": 20, "n_neq_edges": 0, "n_alldiff_groups": 0},
                "feasible_rate": 1.0,
                "mean_score": 35.0,
                "min_score": 33.0,
                "max_score": 37.0,
                "mean_violations": 0.0,
                "mean_wall_ms": 4500.0,
                "convergence_probe": {"score_1_5s": 30.0, "viol_1_5s": 0},
                "score_gain_1_5s_to_5s": 5.0,
                "runs": [{"score": 35.0, "violations": 0}],
            }
        ],
    }
    sample_prompts = [
        {"tag": "smoke_ch", "prompt_text": build_challenger_prompt_r1(v_rsi_r1_code, 1, [])},
        {"tag": "smoke_ch_r3c", "prompt_text": build_challenger_prompt_r1(v_rsi_r1_code, 3, [], deficit_category="C")},
        {"tag": "smoke_arma", "prompt_text": build_arm_a_prompt_r1(v_rsi_r1_code, dummy_azr_eval, ref_hard_synth, 1, 3, [])},
        {"tag": "smoke_armb_c", "prompt_text": build_arm_b_compress_prompt_r1(v_rsi_r1_code, dummy_azr_eval, ref_hard_synth, 3)},
        {"tag": "smoke_armb_e", "prompt_text": build_arm_b_evolve_prompt_r1(v_rsi_r1_code, dummy_azr_eval, ref_hard_synth, 2, 3, [])},
    ]
    pa = audit_prompts_clean(sample_prompts)
    prompt_cnt_ok = pa["total_prompts_audited"] == len(sample_prompts)

    tests["test5_retention_guard_and_prompt_audit"] = {
        "passed": (
            (not ret_bad["passed"])
            and (not ret_bad["prob_ok"])
            and ret_good["passed"]
            and pa["eval_leak_zero"]
            and pa["scaffold_zero_hint_pass"]
            and prompt_cnt_ok
        ),
        "ret_bad_failures": ret_bad["failures"],
        "ret_good_passed": ret_good["passed"],
        "prompt_audit": pa,
    }

    all_pass = all(v["passed"] for v in tests.values())
    for k, v in tests.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        if not v["passed"]:
            print(f"      detail={v}", flush=True)
    print(f"[Step 0] Completed in {round(time.perf_counter() - t0, 2)}s | all_pass={all_pass}", flush=True)
    return {"all_passed": all_pass, "elapsed_sec": round(time.perf_counter() - t0, 2), "tests": tests}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true", help="Run Step 0 5-test micro-smoke only (0 API calls)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Allowed agy model ID")
    ap.add_argument("--print-timeout", type=int, default=900, help="agy --print-timeout seconds")
    ap.add_argument("--reset-ledger", action="store_true", help="Reset fresh R3-F2 Retry 1 ledger")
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
    PROTO_R1_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_R1_DIR / "v_rsi_r1_parent.py").write_bytes(V_RSI_R1_PATH.read_bytes())

    step0 = run_step0_micro_smoke(v_rsi_r1_code)
    if args.step0_only:
        save_atomic(
            CKPT_JSON_PATH,
            {
                "schema_version": "r3f2_azr_proto_r1_v1",
                "step0": step0,
                "startup_sha12_locks": locks,
                "hygiene_start": hygiene_start,
                "cleanroom_audit": cleanroom,
                "external_holdout12_touched": external_holdout12_touched,
            },
        )
        if not step0["all_passed"]:
            raise SystemExit("ABORT: Step 0 micro-smoke failed.")
        print("[Step 0 Only] 5/5 PASS. Ready for Retry 1 full run.", flush=True)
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
        "schema_version": "r3f2_azr_proto_r1_v1",
        "model_requested": model,
        "max_total_calls": MAX_TOTAL_CALLS,
        "external_holdout12_touched": external_holdout12_touched,
        "startup_sha12_locks": locks,
        "step0": step0,
        "step1a_challenger": {},
        "parent_hard_retention_baseline": {},
        "step1b_arm_a_direct": {},
        "step1b_arm_b_modular": {},
        "step1c_transfer_diagnostics": {},
        "all_emitted_prompts": all_prompts,
    }
    save_atomic(CKPT_JSON_PATH, state)

    # ---------------- STEP 1A: Zero-Hint Balanced Autonomous Challenger ----------------
    t_1a = time.perf_counter()
    challenger_candidates: list[dict[str, Any]] = []
    challenger_feedback: list[str] = []
    passing_pool: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    seen_profiles: set[str] = set()

    def _run_challenger_round(rnd: int, deficit_cat: str | None = None) -> None:
        prompt = build_challenger_prompt_r1(v_rsi_r1_code, rnd, challenger_feedback, deficit_category=deficit_cat)
        tag = f"r3f2_r1_challenger_r{rnd}"
        resp = call_and_persist_prompt(client, all_prompts, state, prompt, tag)
        gen_blocks = extract_generator_blocks(resp["text"])
        print(
            f"  [Challenger Round {rnd} (deficit={deficit_cat}) | call {client.used_calls()}/{MAX_TOTAL_CALLS}] "
            f"extracted {len(gen_blocks)} generator block(s) in {resp['elapsed_sec']}s",
            flush=True,
        )
        for gidx, gcode in enumerate(gen_blocks[:4], 1):
            gid = f"R{rnd}_G{gidx}"
            seed_val = 9500 + rnd * 100 + gidx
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
                    crec["x_planted_cost"] = inst["x_planted_cost"]
                    crec["x_planted_violations"] = inst["x_planted_violations"]
                    crec["planted_score_meta"] = inst["planted_score_meta"]
                    if sp_key in seen_profiles:
                        crec["accepted"] = False
                        crec["category"] = None
                        crec["reject_reason"] = "duplicate_structural_profile"
                        challenger_feedback.append(f"  - {gid}: REJECTED (duplicate structural profile {sp})")
                    else:
                        r11 = check_rule11_and_classify(
                            inst, v_rsi_r1_code, max_lines=550, seeds=EVAL_SEEDS, time_budget_sec=TIME_BUDGET_SEC
                        )
                        crec["rule11_check"] = r11
                        if r11["passed"]:
                            seen_profiles.add(sp_key)
                            crec["accepted"] = True
                            crec["category"] = r11["category"]
                            passing_pool.append((inst, r11, gcode))
                            challenger_feedback.append(
                                f"  - {gid}: ACCEPTED [Cat {r11['category']}] | profile={sp} | "
                                f"v_rsi_r1_score={r11['mean_score']} feas={r11['feasible_rate']} viol={r11['mean_violations']}"
                            )
                        else:
                            crec["accepted"] = False
                            crec["category"] = None
                            crec["reject_reason"] = r11["reason"]
                            challenger_feedback.append(
                                f"  - {gid}: REJECTED ({r11['reason']}) | profile={sp} | "
                                f"v_rsi_r1_score={r11.get('mean_score')} feas={r11.get('feasible_rate')}"
                            )
                else:
                    crec["accepted"] = False
                    crec["category"] = None
                    crec["reject_reason"] = rsn_v
                    challenger_feedback.append(f"  - {gid}: REJECTED ({rsn_v})")
            else:
                crec["accepted"] = False
                crec["category"] = None
                crec["reject_reason"] = gr.get("reason")
                challenger_feedback.append(f"  - {gid}: REJECTED ({gr.get('reason')})")

            challenger_candidates.append(crec)
            print(
                f"    -> {gid}: accepted={crec.get('accepted')} cat={crec.get('category')} "
                f"reason={crec.get('reject_reason') or 'PASS'} score={crec.get('rule11_check', {}).get('mean_score')} "
                f"feas={crec.get('rule11_check', {}).get('feasible_rate')}",
                flush=True,
            )

        c_cnt = sum(1 for x in passing_pool if x[1].get("category") == "C")
        f_cnt = sum(1 for x in passing_pool if x[1].get("category") == "F")
        el = time.perf_counter() - t_run_start
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * (MAX_TOTAL_CALLS - done_c)
        print(
            f"  [Progress] calls={done_c}/{MAX_TOTAL_CALLS} | pool={len(passing_pool)} (C={c_cnt}, F={f_cnt}) "
            f"| el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["step1a_challenger"]["candidates"] = challenger_candidates
        save_atomic(CKPT_JSON_PATH, state)

    print("\n[Step 1A: Balanced Zero-Hint Challenger] Running Rounds 1-2 (4 generators/round: 2F + 2C)...", flush=True)
    _run_challenger_round(1, deficit_cat=None)
    _run_challenger_round(2, deficit_cat=None)

    c_cnt = sum(1 for x in passing_pool if x[1].get("category") == "C")
    f_cnt = sum(1 for x in passing_pool if x[1].get("category") == "F")
    if c_cnt >= 2 and f_cnt >= 2:
        arm_steps_count = 3
        print(
            f"[Step 1A] Balanced 2C+2F achieved in 2 calls (C={c_cnt}, F={f_cnt}) -> Step 1B uses 3v3 (8/8 total calls).",
            flush=True,
        )
    else:
        deficit = "C" if (c_cnt < 2 and f_cnt >= 2) else ("F" if (f_cnt < 2 and c_cnt >= 2) else None)
        print(
            f"[Step 1A] Deficit after Round 2 (C={c_cnt}, F={f_cnt}) -> Running Round 3 (deficit={deficit}) "
            "and adjusting Step 1B to symmetric 2v2 (7/8 total calls).",
            flush=True,
        )
        _run_challenger_round(3, deficit_cat=deficit)
        arm_steps_count = 2

    if len(passing_pool) < 3:
        prompt_audit = audit_prompts_clean(all_prompts)
        assert len(all_prompts) == client.used_calls()
        state["step1a_challenger"] = {
            "elapsed_sec": round(time.perf_counter() - t_1a, 2),
            "passing_count": len(passing_pool),
            "aborted_fail_fast": True,
            "candidates": challenger_candidates,
        }
        state["agy_usage"] = {
            "cumulative_calls": client.used_calls(),
            "max_total_calls": MAX_TOTAL_CALLS,
            "token_totals": client.token_totals(),
            "ledger_path": str(LEDGER_PATH),
            "all_ledger_calls": client._load_ledger()["calls"],
        }
        state["prompt_audit"] = prompt_audit
        state["all_emitted_prompts"] = all_prompts
        state["hygiene_start"] = hygiene_start
        state["hygiene_end"] = check_hygiene()
        save_atomic(FINAL_JSON_PATH, state)
        raise SystemExit(f"FAIL-FAST ABORT: Challenger produced only {len(passing_pool)} < 3 valid hard problems.")

    curriculum, cat_counts = select_balanced_curriculum4(passing_pool)
    curr_meta = save_curriculum4_r1(curriculum)
    print(
        f"[Step 1A] Frozen {len(curriculum)} AZR curriculum problems (C={cat_counts['C']}, F={cat_counts['F']}) "
        f"-> {curr_meta['path']} (SHA12={curr_meta['sha12']})",
        flush=True,
    )

    parent_azr_eval = evaluate_genome_suite(
        v_rsi_r1_code, curriculum, max_lines=550, seeds=EVAL_SEEDS, include_probe_15s=True, anon_prefix="C"
    )
    print(
        f"  Parent v_rsi_r1 on azr_curriculum4_r1: mean={parent_azr_eval['mean_score']} "
        f"feas={parent_azr_eval['feasible_runs']}/{parent_azr_eval['total_runs']} "
        f"pp={[(p['instance_id'], p['category'], p['mean_score']) for p in parent_azr_eval['per_problem']]}",
        flush=True,
    )
    state["step1a_challenger"] = {
        "elapsed_sec": round(time.perf_counter() - t_1a, 2),
        "curriculum_manifest": curr_meta,
        "category_counts": cat_counts,
        "passing_pool_count": len(passing_pool),
        "selected_count": len(curriculum),
        "arm_steps_count": arm_steps_count,
        "parent_v_rsi_r1_eval": parent_azr_eval,
        "candidates": challenger_candidates,
    }
    save_atomic(CKPT_JSON_PATH, state)

    # ---------------- Fix 3: Baseline Retention Guard Measurement on train4_hard.json ----------------
    old_t4_hard = list(json.loads(OLD_TRAIN4_HARD_PATH.read_text("utf-8"))["instances"])
    print("\n[Retention Guard] Measuring parent v_rsi_r1 baseline on old train4_hard.json (8 runs)...", flush=True)
    t_ret0 = time.perf_counter()
    parent_hard_eval = evaluate_genome_suite(
        v_rsi_r1_code, old_t4_hard, max_lines=550, seeds=EVAL_SEEDS, include_probe_15s=False, anon_prefix="H"
    )
    print(
        f"  Parent v_rsi_r1 Retention baseline ({round(time.perf_counter() - t_ret0, 1)}s): "
        f"mean={parent_hard_eval['mean_score']} feas={parent_hard_eval['feasible_runs']}/{parent_hard_eval['total_runs']} "
        f"pp={[(p['anon_id'], p['mean_score'], p['feasible_rate']) for p in parent_hard_eval['per_problem']]}",
        flush=True,
    )
    state["parent_hard_retention_baseline"] = parent_hard_eval
    save_atomic(CKPT_JSON_PATH, state)

    total_planned_calls = client.used_calls() + 2 * arm_steps_count

    # ---------------- STEP 1B-A: Arm A (Direct-Expand, max 700L + Retention Guard) ----------------
    print(
        f"\n[Step 1B-A: Arm Direct-Expand] Starting {arm_steps_count} step(s) (max {DIRECT_MAX_LINES}L, net_add<={DIRECT_MAX_NET_ADD}, Retention Guard ON)...",
        flush=True,
    )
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

        prompt = build_arm_a_prompt_r1(arm_a_code, arm_a_eval, parent_hard_eval, st, arm_steps_count, arm_a_hist)
        tag = f"r3f2_r1_arm_a_s{st}"
        resp = call_and_persist_prompt(client, all_prompts, state, prompt, tag)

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
            "retention_check": None,
        }
        if ok_p:
            mock_ok, mock_det = run_3scenario_mock_gate(cand_code, max_lines=DIRECT_MAX_LINES)
            srec["mock_gate"] = {"ok": mock_ok, "scenarios": mock_det}
            if mock_ok:
                ev = evaluate_genome_suite(
                    cand_code, curriculum, max_lines=DIRECT_MAX_LINES, seeds=EVAL_SEEDS, include_probe_15s=True, anon_prefix="C"
                )
                req = ast_stmt_mdl_required_gain(p_stmts, ev["ast_stmt_count"])
                delta = round(ev["mean_score"] - p_score, 4)
                d_stmts = ev["ast_stmt_count"] - p_stmts
                passed_mdl = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req)
                srec["eval"] = ev
                srec["delta"] = delta
                srec["delta_stmts"] = d_stmts
                srec["mdl_req"] = req
                srec["passed_mdl"] = passed_mdl
                if passed_mdl:
                    cand_hard = evaluate_genome_suite(
                        cand_code, old_t4_hard, max_lines=DIRECT_MAX_LINES, seeds=EVAL_SEEDS, include_probe_15s=False, anon_prefix="H"
                    )
                    ret = check_retention_guard(cand_hard, parent_hard_eval)
                    srec["retention_check"] = ret
                    if ret["passed"]:
                        arm_a_code = cand_code
                        arm_a_eval = ev
                        srec["promoted"] = True
                        arm_a_prom += 1
                        arm_a_hist.append(
                            f"  - step {st}: PROMOTED | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']} "
                            f"| score {p_score}->{ev['mean_score']} (delta={delta:+.4f} >= {req:+.4f}) | retention=PASS(H_mean={ret['cand_mean']:.2f})"
                        )
                    else:
                        arm_a_hist.append(
                            f"  - step {st}: REJECTED_RETENTION | AZR score {p_score}->{ev['mean_score']} (delta={delta:+.4f}), "
                            f"BUT failed retention: {', '.join(ret['failures'])}"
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
            arm_a_hist.append(
                f"  - step {st}: REJECTED_PATCH ({pinfo.get('reason')}, net_add={pinfo.get('net_add')}, tot={pinfo.get('total_lines')})"
            )

        arm_a_steps.append(srec)
        (PROTO_R1_DIR / f"direct_step{st}.py").write_text(arm_a_code, encoding="utf-8")
        el = time.perf_counter() - t_run_start
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * max(0, total_planned_calls - done_c)
        sc_s = str(srec["eval"]["mean_score"]) if srec.get("eval") else f"REJECT({pinfo.get('reason') or 'mock'})"
        ret_s = (
            ("PASS" if srec["retention_check"]["passed"] else f"FAIL({','.join(srec['retention_check']['failures'])})")
            if srec.get("retention_check")
            else "SKIP"
        )
        print(
            f"  [Arm A Step {st}/{arm_steps_count} | call {done_c}/{MAX_TOTAL_CALLS}] cand={sc_s} ret={ret_s} "
            f"-> parent={arm_a_eval['mean_score']} ({arm_a_eval['line_count']}L/{arm_a_eval['ast_stmt_count']}S) "
            f"prom={srec['promoted']} | el={el:.1f}s rem~{rem_c:.1f}s",
            flush=True,
        )
        state["step1b_arm_a_direct"] = {
            "elapsed_sec": round(time.perf_counter() - t_a, 2),
            "promoted_count": arm_a_prom,
            "final_eval": arm_a_eval,
            "steps": arm_a_steps,
        }
        save_atomic(CKPT_JSON_PATH, state)

    (PROTO_R1_DIR / "v_azr_direct_r1.py").write_text(arm_a_code, encoding="utf-8")

    # ---------------- STEP 1B-B: Arm B (Compress-Modular-ConceptLib + Retention Guard) ----------------
    print(
        f"\n[Step 1B-B: Arm Compress-Modular-ConceptLib] Starting Step 1 Full-Replace Compression (<={MODULAR_COMPRESS_MAX_LINES}L, "
        f"d_stmts<=-{MODULAR_COMPRESS_MIN_STMT_REDUCTION}, mod>={MODULAR_COMPRESS_MIN_MODULES}) + {arm_steps_count - 1} Modular Evolution step(s) (max {MODULAR_MAX_LINES}L)...",
        flush=True,
    )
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
            prompt = build_arm_b_compress_prompt_r1(arm_b_code, arm_b_eval, parent_hard_eval, arm_steps_count)
            allowed = 0
            max_l = MODULAR_COMPRESS_MAX_LINES
        else:
            prompt = build_arm_b_evolve_prompt_r1(
                arm_b_code, arm_b_eval, parent_hard_eval, st, arm_steps_count, arm_b_hist
            )
            allowed = min(MODULAR_EVOLVE_MAX_NET_ADD, max(0, MODULAR_MAX_LINES - p_lines))
            max_l = MODULAR_MAX_LINES

        tag = f"r3f2_r1_arm_b_s{st}"
        resp = call_and_persist_prompt(client, all_prompts, state, prompt, tag)

        if st == 1:
            ok_p, cand_code, pinfo = extract_full_python_genome(resp["text"], max_total_lines=max_l)
        else:
            ok_p, cand_code, pinfo = apply_search_replace_strict(
                arm_b_code, resp["text"], max_net_add=allowed, max_total_lines=max_l
            )

        srec = {
            "step": st,
            "mode": "compress_modular_full_replace" if st == 1 else "evolve_modular_sr",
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
            "retention_check": None,
        }
        if ok_p:
            mock_ok, mock_det = run_3scenario_mock_gate(cand_code, max_lines=max_l)
            srec["mock_gate"] = {"ok": mock_ok, "scenarios": mock_det}
            if mock_ok:
                ev = evaluate_genome_suite(
                    cand_code, curriculum, max_lines=max_l, seeds=EVAL_SEEDS, include_probe_15s=True, anon_prefix="C"
                )
                srec["eval"] = ev
                d_stmts = ev["ast_stmt_count"] - p_stmts
                delta = round(ev["mean_score"] - p_score, 4)
                srec["delta"] = delta
                srec["delta_stmts"] = d_stmts
                if st == 1:
                    c_lines_ok = ev["line_count"] <= MODULAR_COMPRESS_MAX_LINES
                    c_stmts_ok = d_stmts <= -MODULAR_COMPRESS_MIN_STMT_REDUCTION
                    c_mods_ok = ev["reusable_concept_count"] >= MODULAR_COMPRESS_MIN_MODULES
                    c_score_ok = ev["mean_score"] >= (p_score - MODULAR_COMPRESS_MAX_SCORE_DROP - 1e-9)
                    c_err_ok = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0)
                    passed_comp = bool(c_lines_ok and c_stmts_ok and c_mods_ok and c_score_ok and c_err_ok)
                    srec["compress_gate_detail"] = {
                        "lines_le_480": c_lines_ok,
                        "delta_stmts_le_m35": c_stmts_ok,
                        "reusable_modules_ge_2": c_mods_ok,
                        "score_within_1_50": c_score_ok,
                        "zero_err": c_err_ok,
                        "passed_compress_before_retention": passed_comp,
                    }
                    if passed_comp:
                        cand_hard = evaluate_genome_suite(
                            cand_code, old_t4_hard, max_lines=max_l, seeds=EVAL_SEEDS, include_probe_15s=False, anon_prefix="H"
                        )
                        ret = check_retention_guard(cand_hard, parent_hard_eval)
                        srec["retention_check"] = ret
                        if ret["passed"]:
                            arm_b_code = cand_code
                            arm_b_eval = ev
                            srec["promoted"] = True
                            arm_b_prom += 1
                            arm_b_compress_succeeded = True
                            arm_b_hist.append(
                                f"  - step 1 (COMPRESS): PROMOTED | lines {p_lines}->{ev['line_count']}, "
                                f"stmts {p_stmts}->{ev['ast_stmt_count']} (d={d_stmts:+d}), modules={ev['reusable_concept_count']} ({ev['reusable_concept_names']}) "
                                f"| score {p_score}->{ev['mean_score']} (delta={delta:+.4f}) | retention=PASS(H_mean={ret['cand_mean']:.2f})"
                            )
                        else:
                            arm_b_hist.append(
                                f"  - step 1 (COMPRESS): REJECTED_RETENTION | lines={ev['line_count']}, d_stmts={d_stmts}, "
                                f"modules={ev['reusable_concept_count']}, AZR={ev['mean_score']}, failed retention: {', '.join(ret['failures'])}"
                            )
                    else:
                        arm_b_hist.append(
                            f"  - step 1 (COMPRESS): REJECTED_GATE | lines={ev['line_count']}/{MODULAR_COMPRESS_MAX_LINES}, "
                            f"d_stmts={d_stmts}/-{MODULAR_COMPRESS_MIN_STMT_REDUCTION}, modules={ev['reusable_concept_count']}/{MODULAR_COMPRESS_MIN_MODULES}, "
                            f"score={ev['mean_score']} vs min={round(p_score - MODULAR_COMPRESS_MAX_SCORE_DROP, 4)}"
                        )
                else:
                    req = ast_stmt_mdl_required_gain(p_stmts, ev["ast_stmt_count"])
                    mods_ok = ev["reusable_concept_count"] >= MODULAR_COMPRESS_MIN_MODULES
                    passed_mdl = (ev["crash_count"] == 0) and (ev["timeout_count"] == 0) and (delta >= req) and mods_ok
                    srec["mdl_req"] = req
                    srec["mods_preserved"] = mods_ok
                    srec["passed_mdl_and_mods"] = passed_mdl
                    if passed_mdl:
                        cand_hard = evaluate_genome_suite(
                            cand_code, old_t4_hard, max_lines=max_l, seeds=EVAL_SEEDS, include_probe_15s=False, anon_prefix="H"
                        )
                        ret = check_retention_guard(cand_hard, parent_hard_eval)
                        srec["retention_check"] = ret
                        if ret["passed"]:
                            arm_b_code = cand_code
                            arm_b_eval = ev
                            srec["promoted"] = True
                            arm_b_prom += 1
                            arm_b_hist.append(
                                f"  - step {st}: PROMOTED | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']}, "
                                f"modules={ev['reusable_concept_count']} | score {p_score}->{ev['mean_score']} (delta={delta:+.4f} >= {req:+.4f}) "
                                f"| retention=PASS(H_mean={ret['cand_mean']:.2f})"
                            )
                        else:
                            arm_b_hist.append(
                                f"  - step {st}: REJECTED_RETENTION | AZR score {p_score}->{ev['mean_score']} (delta={delta:+.4f}), "
                                f"BUT failed retention: {', '.join(ret['failures'])}"
                            )
                    else:
                        arm_b_hist.append(
                            f"  - step {st}: REJECTED_MDL_OR_MODS | lines {p_lines}->{ev['line_count']}, stmts {p_stmts}->{ev['ast_stmt_count']}, "
                            f"modules={ev['reusable_concept_count']}/{MODULAR_COMPRESS_MIN_MODULES} | score {p_score}->{ev['mean_score']} (delta={delta:+.4f} vs {req:+.4f})"
                        )
            else:
                srec["eval"] = None
                arm_b_hist.append(f"  - step {st}: REJECTED_MOCK")
        else:
            srec["mock_gate"] = None
            srec["eval"] = None
            arm_b_hist.append(
                f"  - step {st}: REJECTED_PATCH ({pinfo.get('reason')}, tot={pinfo.get('total_lines')})"
            )

        arm_b_steps.append(srec)
        (PROTO_R1_DIR / f"modular_step{st}.py").write_text(arm_b_code, encoding="utf-8")
        el = time.perf_counter() - t_run_start
        done_c = client.used_calls()
        rem_c = (el / max(1, done_c)) * max(0, total_planned_calls - done_c)
        sc_s = str(srec["eval"]["mean_score"]) if srec.get("eval") else f"REJECT({pinfo.get('reason') or 'mock'})"
        ret_s = (
            ("PASS" if srec["retention_check"]["passed"] else f"FAIL({','.join(srec['retention_check']['failures'])})")
            if srec.get("retention_check")
            else "SKIP"
        )
        print(
            f"  [Arm B Step {st}/{arm_steps_count} | call {done_c}/{MAX_TOTAL_CALLS}] cand={sc_s} ret={ret_s} "
            f"-> parent={arm_b_eval['mean_score']} ({arm_b_eval['line_count']}L/{arm_b_eval['ast_stmt_count']}S/mod={arm_b_eval['reusable_concept_count']}) "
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

    (PROTO_R1_DIR / "v_azr_modular_r1.py").write_text(arm_b_code, encoding="utf-8")

    # ---------------- STEP 1C: Zero-Shot Transfer & Forgetting Diagnostics (0 API calls) ----------------
    print("\n[Step 1C] Running zero-shot transfer & forgetting diagnostics (0 API calls)...", flush=True)
    t_1c = time.perf_counter()
    old_t4 = load_old_train4()
    ext_diag12 = list(json.loads(EXT_DIAG12_PATH.read_text("utf-8"))["instances"])

    eval_arms = [
        ("v_rsi_r1", v_rsi_r1_code, 550),
        ("v_azr_direct_r1", arm_a_code, DIRECT_MAX_LINES),
        ("v_azr_modular_r1", arm_b_code, MODULAR_MAX_LINES),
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
                "feasible_runs": ev["feasible_runs"],
                "total_runs": ev["total_runs"],
                "feasible_rate": ev["feasible_rate"],
                "crash_count": ev["crash_count"],
                "timeout_count": ev["timeout_count"],
                "by_family": fam_agg,
                "per_problem_means": {p["instance_id"]: p["mean_score"] for p in ev["per_problem"]},
                "per_problem_feasible": {p["instance_id"]: p["feasible_rate"] for p in ev["per_problem"]},
            }
            print(
                f"  [Diag {name:16s}] {aname:16s}: mean={ev['mean_score']:8.4f} feas={ev['feasible_runs']}/{ev['total_runs']}",
                flush=True,
            )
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

    # ---------------- Final Audits & Fix 4 Prompt Count Assertion ----------------
    cum_calls = client.used_calls()
    assert len(all_prompts) == cum_calls, f"Prompt persistence mismatch: {len(all_prompts)} != {cum_calls}"
    prompt_audit = audit_prompts_clean(all_prompts)
    hygiene_end = check_hygiene()
    tokens_total = client.token_totals()

    frozen_genomes: dict[str, Any] = {}
    for gname, lim in (
        ("v_rsi_r1_parent.py", 550),
        ("v_azr_direct_r1.py", DIRECT_MAX_LINES),
        ("v_azr_modular_r1.py", MODULAR_MAX_LINES),
    ):
        gp = PROTO_R1_DIR / gname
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
            "azr_curriculum4_r1": parent_azr_eval["mean_score"],
            "old_train4": diag_old_t4["v_rsi_r1"]["mean_score"],
            "old_train4_hard": diag_old_hard["v_rsi_r1"]["mean_score"],
            "external_diag12_zero_shot": diag_ext12["v_rsi_r1"]["mean_score"],
        },
        "v_azr_direct_r1": {
            "lines": frozen_genomes["v_azr_direct_r1.py"]["lines"],
            "stmts": frozen_genomes["v_azr_direct_r1.py"]["ast_stmts"],
            "reusable_modules": frozen_genomes["v_azr_direct_r1.py"]["reusable_concept_count"],
            "promoted_steps": arm_a_prom,
            "azr_curriculum4_r1": arm_a_eval["mean_score"],
            "old_train4": diag_old_t4["v_azr_direct_r1"]["mean_score"],
            "old_train4_hard": diag_old_hard["v_azr_direct_r1"]["mean_score"],
            "external_diag12_zero_shot": diag_ext12["v_azr_direct_r1"]["mean_score"],
        },
        "v_azr_modular_r1": {
            "lines": frozen_genomes["v_azr_modular_r1.py"]["lines"],
            "stmts": frozen_genomes["v_azr_modular_r1.py"]["ast_stmts"],
            "reusable_modules": frozen_genomes["v_azr_modular_r1.py"]["reusable_concept_count"],
            "compress_step1_ok": arm_b_compress_succeeded,
            "promoted_steps": arm_b_prom,
            "azr_curriculum4_r1": arm_b_eval["mean_score"],
            "old_train4": diag_old_t4["v_azr_modular_r1"]["mean_score"],
            "old_train4_hard": diag_old_hard["v_azr_modular_r1"]["mean_score"],
            "external_diag12_zero_shot": diag_ext12["v_azr_modular_r1"]["mean_score"],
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
    print(f"\n=== DONE Phase R3-F2 Proto Retry 1 in {state['total_wall_elapsed_sec']}s ===", flush=True)
    print(f"Output: {FINAL_JSON_PATH} (SHA12={out_sha12}) | cum_calls={cum_calls}/{MAX_TOTAL_CALLS}", flush=True)
    print(json.dumps(state["summary_3axis_comparison"], ensure_ascii=False, indent=2), flush=True)
    print("Prompt Audit:", json.dumps(prompt_audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
