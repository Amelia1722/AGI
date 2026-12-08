"""Phase R3-F2 Non-Forgetting Verification Gate (0 External API Calls, 192 Serial Runs):
- 0-byte frozen evaluation of 3 arms on:
  * Part A (144 runs): r3e_multigen/data/holdout16_hard_sealed.json (16 problems x seeds (0,1,2))
  * Part B (48 runs):  r3e_multigen/data/train4_hard.json (4 problems x seeds (0,1,2,3))
- Exact two-sided sign-flip permutation tests (2^16 all, 2^12 ex-F2, 2^4 F2-only).
- Automated pre-registered non-forgetting PASS gate evaluation.
- Output: sandbox_outputs/r3f_azr/stage_r3f2_nonforgetting_holdout16_hard_seed012.json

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
R3E_DIR = REPO_ROOT / "r3e_multigen"
R3F_AZR_DIR = Path(__file__).resolve().parent
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_arena import verify_and_score  # noqa: E402
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402

PROTO_R1_DIR = REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "proto_r1"
OUT_JSON_PATH = REPO_ROOT / "sandbox_outputs" / "r3f_azr" / "stage_r3f2_nonforgetting_holdout16_hard_seed012.json"

HOLDOUT16_HARD_PATH = R3E_DIR / "data" / "holdout16_hard_sealed.json"
TRAIN4_HARD_PATH = R3E_DIR / "data" / "train4_hard.json"

MAX_LINES = 550
TIME_BUDGET_SEC = 5.0
PART_A_SEEDS = (0, 1, 2)
PART_B_SEEDS = (0, 1, 2, 3)

ARMS_SPEC: list[tuple[str, Path, str, int]] = [
    ("v_rsi_r1", PROTO_R1_DIR / "v_rsi_r1_parent.py", "cb228198ccf9", 544),
    ("modular_step2", PROTO_R1_DIR / "modular_step2.py", "e3b97e8c8147", 537),
    ("v_azr_modular_r1", PROTO_R1_DIR / "v_azr_modular_r1.py", "7d5dd67e7516", 546),
]

REQUIRED_SHA12_LOCKS: dict[str, tuple[Path, str]] = {
    "v_rsi_r1_parent.py": (PROTO_R1_DIR / "v_rsi_r1_parent.py", "cb228198ccf9"),
    "modular_step2.py": (PROTO_R1_DIR / "modular_step2.py", "e3b97e8c8147"),
    "v_azr_modular_r1.py": (PROTO_R1_DIR / "v_azr_modular_r1.py", "7d5dd67e7516"),
    "holdout16_hard_sealed.json": (HOLDOUT16_HARD_PATH, "66ec10ca2a55"),
    "train4_hard.json": (TRAIN4_HARD_PATH, "6419151d5b0d"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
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


def evaluate_arm_on_suite(
    arm_name: str,
    genome_code: str,
    instances: list[dict[str, Any]],
    seeds: tuple[int, ...],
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
        for s in seeds:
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
                "mean_score": round(sum(p_scores) / len(p_scores), 4),
                "min_score": round(min(p_scores), 4),
                "max_score": round(max(p_scores), 4),
                "feasible_runs": p_feas,
                "total_runs": len(runs),
                "feasible_rate": round(p_feas / len(runs), 4),
                "mean_raw_cost_feasible": round(sum(feas_costs) / len(feas_costs), 2) if feas_costs else None,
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
        by_family[fam] = {
            "mean_score": round(sum(p["mean_score"] for p in fps) / len(fps), 4),
            "feasible_runs": ff,
            "total_runs": len(fruns),
            "feasible_rate": round(ff / len(fruns), 4),
            "mean_raw_cost_feasible": round(sum(fcosts) / len(fcosts), 2) if fcosts else None,
        }

    return {
        "arm": arm_name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_score": round(sum(all_scores) / len(all_scores), 4),
        "stdev_score": round(statistics.pstdev(all_scores), 4) if len(all_scores) > 1 else 0.0,
        "feasible_runs": all_feas,
        "total_runs": total_runs,
        "feasible_rate": round(all_feas / max(1, total_runs), 4),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "by_family": by_family,
        "per_problem_means": {p["instance_id"]: p["mean_score"] for p in per_problem},
        "per_problem": per_problem,
    }


def exact_signflip_permutation_test(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Exact two-sided sign-flip permutation test over paired problem means (2^n permutations)."""
    assert len(xs) == len(ys) and len(xs) <= 20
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
    p_val = extreme / total_perms
    return {
        "n_pairs": n,
        "n_permutations": total_perms,
        "mean_diff": round(obs, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_value_two_sided": round(p_val, 6),
    }


def compute_pairwise_tests(part_a_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pairs = [
        ("modular_step2_vs_v_rsi_r1", "modular_step2", "v_rsi_r1"),
        ("v_azr_modular_r1_vs_v_rsi_r1", "v_azr_modular_r1", "v_rsi_r1"),
        ("v_azr_modular_r1_vs_modular_step2", "v_azr_modular_r1", "modular_step2"),
    ]
    out: dict[str, Any] = {}
    ref_pp = part_a_results["v_rsi_r1"]["per_problem"]
    all_ids = [p["instance_id"] for p in ref_pp]
    ex_f2_ids = [p["instance_id"] for p in ref_pp if p["family"] != "F2"]
    f2_ids = [p["instance_id"] for p in ref_pp if p["family"] == "F2"]

    for label, arm_a, arm_b in pairs:
        ma = part_a_results[arm_a]["per_problem_means"]
        mb = part_a_results[arm_b]["per_problem_means"]
        out[label] = {
            "all_16": exact_signflip_permutation_test([ma[i] for i in all_ids], [mb[i] for i in all_ids]),
            "ex_F2_12": exact_signflip_permutation_test([ma[i] for i in ex_f2_ids], [mb[i] for i in ex_f2_ids]),
            "F2_only_4": exact_signflip_permutation_test([ma[i] for i in f2_ids], [mb[i] for i in f2_ids]),
        }
    return out


def evaluate_nonforgetting_gate(
    cand_name: str,
    part_a_results: dict[str, dict[str, Any]],
    part_b_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ref_a = part_a_results["v_rsi_r1"]
    cand_a = part_a_results[cand_name]
    ref_b = part_b_results["v_rsi_r1"]
    cand_b = part_b_results[cand_name]

    # Criterion 1: Part A overall mean >= v_rsi_r1 - 1.0, feasible >= 46/48, crash == 0, timeout == 0
    c1_mean = cand_a["mean_score"] >= (ref_a["mean_score"] - 1.0 - 1e-9)
    c1_feas = cand_a["feasible_runs"] >= 46
    c1_err = (cand_a["crash_count"] == 0) and (cand_a["timeout_count"] == 0)
    c1_pass = bool(c1_mean and c1_feas and c1_err)

    # Criterion 2: Part A F2 mean >= v_rsi_r1_F2 - 3.0
    ref_f2 = ref_a["by_family"]["F2"]["mean_score"]
    cand_f2 = cand_a["by_family"]["F2"]["mean_score"]
    c2_pass = bool(cand_f2 >= (ref_f2 - 3.0 - 1e-9))

    # Criterion 3: Part B TR_H2_00 feasible_runs >= v_rsi_r1_TR_H2_00 OR >= 3/4 (75%)
    ref_h2 = next(p for p in ref_b["per_problem"] if p["instance_id"] == "TR_H2_00")
    cand_h2 = next(p for p in cand_b["per_problem"] if p["instance_id"] == "TR_H2_00")
    c3_pass = bool(
        (cand_h2["feasible_runs"] >= ref_h2["feasible_runs"]) or (cand_h2["feasible_runs"] >= 3)
    )

    overall_pass = bool(c1_pass and c2_pass and c3_pass)
    return {
        "candidate": cand_name,
        "overall_nonforgetting_pass": overall_pass,
        "criterion_1_part_a_overall": {
            "passed": c1_pass,
            "cand_mean": cand_a["mean_score"],
            "ref_mean": ref_a["mean_score"],
            "delta_mean": round(cand_a["mean_score"] - ref_a["mean_score"], 4),
            "threshold_min_mean": round(ref_a["mean_score"] - 1.0, 4),
            "cand_feasible_runs": cand_a["feasible_runs"],
            "required_feasible_runs": 46,
            "crash_count": cand_a["crash_count"],
            "timeout_count": cand_a["timeout_count"],
        },
        "criterion_2_part_a_F2": {
            "passed": c2_pass,
            "cand_F2_mean": cand_f2,
            "ref_F2_mean": ref_f2,
            "delta_F2": round(cand_f2 - ref_f2, 4),
            "threshold_min_F2": round(ref_f2 - 3.0, 4),
        },
        "criterion_3_part_b_TR_H2_00": {
            "passed": c3_pass,
            "cand_TR_H2_00_feasible_runs": cand_h2["feasible_runs"],
            "ref_TR_H2_00_feasible_runs": ref_h2["feasible_runs"],
            "cand_TR_H2_00_mean": cand_h2["mean_score"],
            "ref_TR_H2_00_mean": ref_h2["mean_score"],
        },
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

    holdout16_hard = list(json.loads(HOLDOUT16_HARD_PATH.read_text(encoding="utf-8"))["instances"])
    train4_hard = list(json.loads(TRAIN4_HARD_PATH.read_text(encoding="utf-8"))["instances"])
    assert len(holdout16_hard) == 16 and len(train4_hard) == 4

    total_runs_planned = len(arms_loaded) * (len(holdout16_hard) * len(PART_A_SEEDS) + len(train4_hard) * len(PART_B_SEEDS))
    runs_done = 0

    print(
        f"[R3-F2 Non-Forgetting Gate] Startup PASS (locks=7/7, frozen39=PASS, GPU=0, Ollama=empty, API=0). "
        f"Planned total: {total_runs_planned} serial runs (Part A: 144, Part B: 48).",
        flush=True,
    )

    # ---------------- PART A: holdout16_hard_sealed.json (16 x 3 = 48 runs/arm) ----------------
    print("\n[Part A] holdout16_hard_sealed.json (16 problems x seeds 0,1,2 = 48 runs/arm)...", flush=True)
    part_a_results: dict[str, dict[str, Any]] = {}
    for arm_name, code, _meta in arms_loaded:
        res = evaluate_arm_on_suite(arm_name, code, holdout16_hard, PART_A_SEEDS)
        part_a_results[arm_name] = res
        runs_done += res["total_runs"]
        el = time.perf_counter() - t_start
        rem = (el / max(1, runs_done)) * (total_runs_planned - runs_done)
        fams_s = " ".join(f"{k}={v['mean_score']:.2f}" for k, v in res["by_family"].items())
        print(
            f"  [Part A | {arm_name:16s}] mean={res['mean_score']:7.4f} feas={res['feasible_runs']:2d}/{res['total_runs']} "
            f"({res['feasible_rate']*100:5.1f}%) | {fams_s} | el={el:.1f}s rem~{rem:.1f}s",
            flush=True,
        )

    part_a_perm = compute_pairwise_tests(part_a_results)

    # ---------------- PART B: train4_hard.json (4 x 4 = 16 runs/arm) ----------------
    print("\n[Part B] train4_hard.json (4 problems x seeds 0,1,2,3 = 16 runs/arm)...", flush=True)
    part_b_results: dict[str, dict[str, Any]] = {}
    for arm_name, code, _meta in arms_loaded:
        res = evaluate_arm_on_suite(arm_name, code, train4_hard, PART_B_SEEDS)
        part_b_results[arm_name] = res
        runs_done += res["total_runs"]
        el = time.perf_counter() - t_start
        rem = (el / max(1, runs_done)) * (total_runs_planned - runs_done)
        h2 = next(p for p in res["per_problem"] if p["instance_id"] == "TR_H2_00")
        h2_seeds = [(r["seed"], round(r["score"], 2), r["feasible"]) for r in h2["runs"]]
        print(
            f"  [Part B | {arm_name:16s}] mean={res['mean_score']:7.4f} feas={res['feasible_runs']:2d}/{res['total_runs']} "
            f"| TR_H2_00={h2['mean_score']:.2f} ({h2['feasible_runs']}/4) seeds={h2_seeds} | el={el:.1f}s rem~{rem:.1f}s",
            flush=True,
        )

    gate_judgments = {
        "modular_step2": evaluate_nonforgetting_gate("modular_step2", part_a_results, part_b_results),
        "v_azr_modular_r1": evaluate_nonforgetting_gate("v_azr_modular_r1", part_a_results, part_b_results),
    }

    hygiene_end = check_hygiene()
    total_wall = round(time.perf_counter() - t_start, 2)

    report = {
        "schema_version": "r3f2_nonforgetting_gate_v1",
        "external_api_calls": 0,
        "external_holdout12_touched": False,
        "max_lines_wrapper": MAX_LINES,
        "time_budget_sec": TIME_BUDGET_SEC,
        "total_serial_runs": runs_done,
        "total_wall_elapsed_sec": total_wall,
        "startup_sha12_locks": locks,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "arms_meta": {name: meta for name, _c, meta in arms_loaded},
        "part_a_holdout16_hard_seed012": {
            "dataset": "r3e_multigen/data/holdout16_hard_sealed.json",
            "seeds": list(PART_A_SEEDS),
            "arms": part_a_results,
            "pairwise_exact_permutation_tests": part_a_perm,
        },
        "part_b_train4_hard_seed0123": {
            "dataset": "r3e_multigen/data/train4_hard.json",
            "seeds": list(PART_B_SEEDS),
            "arms": part_b_results,
        },
        "nonforgetting_gate_judgments": gate_judgments,
    }
    save_atomic(OUT_JSON_PATH, report)
    out_sha12 = sha256_file(OUT_JSON_PATH)[:12]
    print(f"\n=== DONE R3-F2 Non-Forgetting Gate in {total_wall}s ===", flush=True)
    print(f"Output: {OUT_JSON_PATH} (SHA12={out_sha12}) | total_runs={runs_done} | API=0", flush=True)
    print(json.dumps(gate_judgments, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
