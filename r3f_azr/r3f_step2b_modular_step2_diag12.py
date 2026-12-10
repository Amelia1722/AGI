"""Phase R3-F2 Certified Asset modular_step2 Official 3-Seed Track A Evaluation (0 External API Calls, 72 Serial Runs):
- 0-byte frozen evaluation of 2 arms on third-party public external_diag12.json (12 problems x seeds (0,1,2) = 36 runs/arm):
  1. v_rsi_r1      : sandbox_outputs/r3f_azr/proto_r1/v_rsi_r1_parent.py (SHA-12: cb228198ccf9)
  2. modular_step2 : sandbox_outputs/r3f_azr/proto_r1/modular_step2.py   (SHA-12: e3b97e8c8147)
- Fail-Close 550-line AST wrapper (audit_genome_ast(max_lines=550) -> evaluate_genome_instance(..., skip_ast_check=True)).
- Exact two-sided sign-flip permutation tests:
  * All 12 problems (2^12 = 4,096 permutations)
  * Non-saturated 9 problems excluding BQP optimum ties (2^9 = 512 permutations)
- Read-only reference comparison vs OR-Tools CP-SAT family costs from stage_r3f1_external_diag12_seed012.json (3fb71df8cc67).
- Output: sandbox_outputs/r3f_azr/stage_r3f2_modular_step2_external_diag12_seed012.json

HARD ISOLATION:
- external_api_calls == 0 (NEVER imports r3d_agy or any external API client).
- external_holdout12_touched == False (NEVER opens external_holdout12_sealed.json).
- Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_arena import verify_and_score  # noqa: E402
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402

PROTO_R1_DIR = REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto_r1"
EXT_DIAG12_PATH = REPO_ROOT / "r3f_external" / "data" / "external_diag12.json"
R3F1_REF_JSON_PATH = REPO_ROOT / "sandbox_outputs" / "r3f_external" / "stage_r3f1_external_diag12_seed012.json"
OUT_JSON_PATH = REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "stage_r3f2_modular_step2_external_diag12_seed012.json"

MAX_LINES = 550
TIME_BUDGET_SEC = 5.0
EVAL_SEEDS = (0, 1, 2)

ARMS_SPEC: list[tuple[str, Path, str, int]] = [
    ("v_rsi_r1", PROTO_R1_DIR / "v_rsi_r1_parent.py", "cb228198ccf9", 544),
    ("modular_step2", PROTO_R1_DIR / "modular_step2.py", "e3b97e8c8147", 537),
]

REQUIRED_SHA12_LOCKS: dict[str, tuple[Path, str]] = {
    "v_rsi_r1_parent.py": (PROTO_R1_DIR / "v_rsi_r1_parent.py", "cb228198ccf9"),
    "modular_step2.py": (PROTO_R1_DIR / "modular_step2.py", "e3b97e8c8147"),
    "external_diag12.json": (EXT_DIAG12_PATH, "868b42643a6b"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
    "stage_r3f1_external_diag12_seed012.json": (R3F1_REF_JSON_PATH, "3fb71df8cc67"),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_startup_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_SHA12_LOCKS.items():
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


def check_self_cleanroom() -> dict[str, Any]:
    banned = {"rsi", "core", "envs", "audit", "r3c_minimal", "r3d_agy"}
    this_file = Path(__file__).resolve()
    txt = this_file.read_text(encoding="utf-8")
    tree = ast.parse(txt)
    imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
        (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
    }
    hits = sorted(imps & banned)
    return {
        "script": str(this_file.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sha12": sha256_file(this_file)[:12],
        "lines": len(txt.splitlines()),
        "forbidden_imports": hits,
        "clean": len(hits) == 0,
    }


def eval_genome_failclose(genome_code: str, inst: dict[str, Any], seed: int) -> dict[str, Any]:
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
        time_budget_sec=TIME_BUDGET_SEC,
        seed=seed,
        hard_timeout_sec=TIME_BUDGET_SEC + 4.5,
        skip_ast_check=True,
    )


def evaluate_arm(
    arm_name: str,
    genome_code: str,
    instances: list[dict[str, Any]],
    ortools_by_fam: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_problem: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_feas = 0
    total_runs = 0
    crashes = 0
    timeouts = 0

    for inst in instances:
        runs = []
        for s in EVAL_SEEDS:
            r = eval_genome_failclose(genome_code, inst, seed=s)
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
                    "violation_mag": j["violation_mag"],
                    "score": j["score"],
                    "wall_ms": r["wall_ms"],
                }
            )
        p_scores = [x["score"] for x in runs]
        p_feas = sum(1 for x in runs if x["feasible"])
        feas_costs = [x["cost"] for x in runs if x["feasible"]]
        per_problem.append(
            {
                "instance_id": inst["instance_id"],
                "family": inst["family"],
                "mean_score": round(sum(p_scores) / len(p_scores), 6),
                "min_score": round(min(p_scores), 6),
                "max_score": round(max(p_scores), 6),
                "feasible_runs": p_feas,
                "total_runs": len(runs),
                "feasible_rate": round(p_feas / len(runs), 6),
                "mean_raw_cost_feasible": round(sum(feas_costs) / len(feas_costs), 4) if feas_costs else None,
                "mean_wall_ms": round(sum(x["wall_ms"] for x in runs) / len(runs), 2),
                "runs": runs,
            }
        )

    by_family: dict[str, Any] = {}
    for fam in sorted({p["family"] for p in per_problem}):
        fps = [p for p in per_problem if p["family"] == fam]
        fruns = [r for p in fps for r in p["runs"]]
        fcosts = [r["cost"] for r in fruns if r["feasible"]]
        ff = sum(1 for r in fruns if r["feasible"])
        mean_cost_f = round(sum(fcosts) / len(fcosts), 4) if fcosts else None

        ort = ortools_by_fam.get(fam) or {}
        ort_cost = ort.get("mean_raw_cost_feasible")
        gap_abs = None
        gap_pct = None
        if mean_cost_f is not None and ort_cost is not None and abs(float(ort_cost)) > 1e-9:
            gap_abs = round(mean_cost_f - float(ort_cost), 4)
            gap_pct = round(100.0 * (mean_cost_f - float(ort_cost)) / abs(float(ort_cost)), 4)

        by_family[fam] = {
            "mean_score": round(sum(p["mean_score"] for p in fps) / len(fps), 6),
            "feasible_runs": ff,
            "total_runs": len(fruns),
            "feasible_rate": round(ff / len(fruns), 6),
            "mean_raw_cost_feasible": mean_cost_f,
            "ortools_cpsat_ref_cost": ort_cost,
            "cost_gap_vs_ortools_abs": gap_abs,
            "cost_gap_vs_ortools_pct": gap_pct,
        }

    return {
        "arm": arm_name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_score": round(sum(all_scores) / len(all_scores), 6),
        "stdev_score": round(statistics.pstdev(all_scores), 6) if len(all_scores) > 1 else 0.0,
        "feasible_runs": all_feas,
        "total_runs": total_runs,
        "feasible_rate": round(all_feas / max(1, total_runs), 6),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "by_family": by_family,
        "per_problem_means": {p["instance_id"]: p["mean_score"] for p in per_problem},
        "per_problem": per_problem,
    }


def exact_signflip_permutation_test(xs: list[float], ys: list[float]) -> dict[str, Any]:
    assert len(xs) == len(ys) and len(xs) <= 16
    diffs = [a - b for a, b in zip(xs, ys)]
    n = len(diffs)
    obs = sum(diffs) / n
    abs_obs = abs(obs)
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses

    total_perms = 1 << n
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        val = abs(sum(s * d for s, d in zip(signs, diffs)) / n)
        if val >= abs_obs - 1e-12:
            extreme += 1
    return {
        "n_pairs": n,
        "n_permutations": total_perms,
        "mean_diff": round(obs, 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_value_two_sided": round(extreme / total_perms, 6),
    }


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    t_start = time.perf_counter()
    locks = verify_startup_locks()
    hygiene_start = check_hygiene()
    cleanroom = check_self_cleanroom()

    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not hygiene_start["ollama_ps_empty"]:
        raise RuntimeError(f"FAIL-CLOSE: ollama ps not empty: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: forbidden imports: {cleanroom['forbidden_imports']}")

    arms_loaded: list[tuple[str, str, dict[str, Any]]] = []
    for arm_name, path, exp12, exp_lines in ARMS_SPEC:
        code = path.read_text(encoding="utf-8")
        n_lines = len(code.replace("\r\n", "\n").splitlines())
        ok_ast, errs = audit_genome_ast(code, max_lines=MAX_LINES)
        if not ok_ast:
            raise RuntimeError(f"FAIL-CLOSE: AST audit failed for {arm_name}: {errs}")
        arms_loaded.append(
            (
                arm_name,
                code,
                {
                    "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "sha12": sha256_file(path)[:12],
                    "expected_sha12": exp12,
                    "lines": n_lines,
                    "expected_lines": exp_lines,
                    "ast_550_pass": ok_ast,
                },
            )
        )

    ext_diag12 = list(json.loads(EXT_DIAG12_PATH.read_text(encoding="utf-8"))["instances"])
    assert len(ext_diag12) == 12

    r3f1_ref = json.loads(R3F1_REF_JSON_PATH.read_text(encoding="utf-8"))
    ortools_by_fam = {
        fam: fam_dict["ortools_cpsat"]
        for fam, fam_dict in r3f1_ref["per_family_breakdown"].items()
        if "ortools_cpsat" in fam_dict
    }

    total_runs_planned = len(arms_loaded) * len(ext_diag12) * len(EVAL_SEEDS)
    runs_done = 0
    print(
        f"[R3-F2 Step 2B: modular_step2 on external_diag12] Startup PASS (locks=6/6, frozen39=PASS, GPU=0, Ollama=empty, API=0). "
        f"Planned total: {total_runs_planned} serial runs (2 arms x 12 problems x 3 seeds).",
        flush=True,
    )

    arm_results: dict[str, dict[str, Any]] = {}
    for arm_name, code, _meta in arms_loaded:
        res = evaluate_arm(arm_name, code, ext_diag12, ortools_by_fam)
        arm_results[arm_name] = res
        runs_done += res["total_runs"]
        el = time.perf_counter() - t_start
        rem = (el / max(1, runs_done)) * (total_runs_planned - runs_done)
        fams_s = " ".join(f"{k}={v['mean_score']:.2f}" for k, v in res["by_family"].items())
        print(
            f"  [Arm {arm_name:14s}] mean={res['mean_score']:8.4f} feas={res['feasible_runs']:2d}/{res['total_runs']} "
            f"({res['feasible_rate']*100:5.1f}%) | {fams_s} | el={el:.1f}s rem~{rem:.1f}s",
            flush=True,
        )

    # Exact two-sided permutation tests (all 12 & non-saturated 9 ex-BQP)
    all_ids = [inst["instance_id"] for inst in ext_diag12]
    non_bqp_ids = [inst["instance_id"] for inst in ext_diag12 if inst["family"] != "BQP"]
    m_mod = arm_results["modular_step2"]["per_problem_means"]
    m_par = arm_results["v_rsi_r1"]["per_problem_means"]

    perm_tests = {
        "modular_step2_vs_v_rsi_r1_all_12": exact_signflip_permutation_test(
            [m_mod[i] for i in all_ids], [m_par[i] for i in all_ids]
        ),
        "modular_step2_vs_v_rsi_r1_nonsat_9_ex_BQP": exact_signflip_permutation_test(
            [m_mod[i] for i in non_bqp_ids], [m_par[i] for i in non_bqp_ids]
        ),
    }

    cpsat_gap_summary = {
        fam: {
            "ortools_cpsat_cost": ortools_by_fam[fam]["mean_raw_cost_feasible"],
            "v_rsi_r1_cost": arm_results["v_rsi_r1"]["by_family"][fam]["mean_raw_cost_feasible"],
            "v_rsi_r1_gap_pct": arm_results["v_rsi_r1"]["by_family"][fam]["cost_gap_vs_ortools_pct"],
            "modular_step2_cost": arm_results["modular_step2"]["by_family"][fam]["mean_raw_cost_feasible"],
            "modular_step2_gap_pct": arm_results["modular_step2"]["by_family"][fam]["cost_gap_vs_ortools_pct"],
        }
        for fam in ("BQP", "GCOL", "MKP", "SCP")
    }

    hygiene_end = check_hygiene()
    total_wall = round(time.perf_counter() - t_start, 2)

    report = {
        "schema_version": "r3f2_modular_step2_external_diag12_v1",
        "external_api_calls": 0,
        "external_holdout12_touched": False,
        "dataset": "r3f_external/data/external_diag12.json",
        "seeds": list(EVAL_SEEDS),
        "max_lines_wrapper": MAX_LINES,
        "time_budget_sec": TIME_BUDGET_SEC,
        "total_serial_runs": runs_done,
        "total_wall_elapsed_sec": total_wall,
        "startup_sha12_locks": locks,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "arms_meta": {name: meta for name, _c, meta in arms_loaded},
        "arms": arm_results,
        "pairwise_exact_permutation_tests": perm_tests,
        "ortools_cpsat_reference_ref": {
            "source_report": "sandbox_outputs/r3f_external/stage_r3f1_external_diag12_seed012.json",
            "source_sha12": "3fb71df8cc67",
            "by_family": ortools_by_fam,
        },
        "cpsat_gap_summary": cpsat_gap_summary,
    }
    save_atomic(OUT_JSON_PATH, report)
    out_sha12 = sha256_file(OUT_JSON_PATH)[:12]
    print(f"\n=== DONE R3-F2 Step 2B in {total_wall}s ===", flush=True)
    print(f"Output: {OUT_JSON_PATH} (SHA12={out_sha12}) | total_runs={runs_done} | API=0", flush=True)
    print("Permutation Tests:", json.dumps(perm_tests, ensure_ascii=False, indent=2), flush=True)
    print("CP-SAT Gap Summary:", json.dumps(cpsat_gap_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
