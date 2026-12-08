"""Phase R3-F1: Real Third-Party OR-Library / DIMACS 0-Byte Transfer Evaluation
(Track A external_diag12.json: 12 problems x 3 seeds x 7 arms = 252 strict serial runs).

- 6 frozen 0-byte genomes (v0, v1, v_flat_r1, step1, step2, v_rsi_r1) via 550-line Fail-Close AST wrapper
- 1 real C++ reference solver (OR-Tools CP-SAT 9.15.6755, single CPU core, 5.0s)
- ALL 7 arms scored by identical immutable host r3d_arena.verify_and_score
- External API calls == 0 (NO r3d_agy import).
- NEVER opens external_holdout12_sealed.json (external_holdout12_touched == False).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3F_DIR = Path(__file__).resolve().parent
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from r3d_arena import strip_for_solver, verify_and_score  # noqa: E402
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402

R3D_OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3d_evolve"
RETRY1_DIR = REPO_ROOT / "sandbox_outputs" / "r3e_multigen" / "retry1"
OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3f_external"

DIAG12_PATH = R3F_DIR / "data" / "external_diag12.json"
MANIFEST_R3F_PATH = R3F_DIR / "data" / "manifest_r3f.json"
ORTOOLS_PY = REPO_ROOT / ".venv_solvers" / "Scripts" / "python.exe"
ORTOOLS_WORKER = R3F_DIR / "r3f_ortools_ref.py"

CKPT_PATH = OUT_DIR / "checkpoint_r3f1.json"
FINAL_JSON_PATH = OUT_DIR / "stage_r3f1_external_diag12_seed012.json"

MAX_GENOME_LINES = 550
TIME_BUDGET_SEC = 5.0
HARD_TIMEOUT_SEC = 9.5
SEEDS = (0, 1, 2)
GENOME_ARMS = ("v0", "v1", "v_flat_r1", "step1", "step2", "v_rsi_r1")
ALL_7_ARMS = ("v0", "v1", "v_flat_r1", "step1", "step2", "v_rsi_r1", "ortools_cpsat")

ARM_PATHS: dict[str, Path] = {
    "v0": R3D_OUT_DIR / "v0.py",
    "v1": RETRY1_DIR / "v1.py",
    "v_flat_r1": RETRY1_DIR / "v_flat_r1.py",
    "step1": RETRY1_DIR / "step1.py",
    "step2": RETRY1_DIR / "step2.py",
    "v_rsi_r1": RETRY1_DIR / "v_rsi_r1.py",
}

REQUIRED_STATIC_SHA12: dict[str, tuple[Path, str]] = {
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "v0.py": (ARM_PATHS["v0"], "3042831205bc"),
    "v1.py": (ARM_PATHS["v1"], "c209a778f3f3"),
    "v_flat_r1.py": (ARM_PATHS["v_flat_r1"], "db9fe8e27183"),
    "step1.py": (ARM_PATHS["step1"], "6a6edeab53b0"),
    "step2.py": (ARM_PATHS["step2"], "2bc3d286e809"),
    "v_rsi_r1.py": (ARM_PATHS["v_rsi_r1"], "cb228198ccf9"),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count_ast_statements(code: str) -> int:
    return sum(1 for node in ast.walk(ast.parse(code)) if isinstance(node, ast.stmt))


def _eval_r3e_instance(
    genome_code: str,
    full_instance: dict[str, Any],
    *,
    time_budget_sec: float = TIME_BUDGET_SEC,
    seed: int = 0,
    hard_timeout_sec: float = HARD_TIMEOUT_SEC,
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


def evaluate_ortools_instance(
    full_instance: dict[str, Any],
    *,
    time_budget_sec: float = TIME_BUDGET_SEC,
    seed: int = 0,
    hard_timeout_sec: float = HARD_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run real OR-Tools CP-SAT (.venv_solvers, 1 CPU core, 5.0s) in an isolated subprocess and score via verify_and_score."""
    pub = strip_for_solver(full_instance)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="r3f_cpsat_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        (tdir / "problem.json").write_text(json.dumps(pub, separators=(",", ":")), encoding="utf-8")
        (tdir / "cfg.json").write_text(
            json.dumps({"time_budget_sec": time_budget_sec, "seed": seed}), encoding="utf-8"
        )
        proc = subprocess.Popen(
            [str(ORTOOLS_PY), "-B", "-X", "utf8", str(ORTOOLS_WORKER), str(tdir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=hard_timeout_sec)
            rc = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except Exception:
                stdout, stderr = "", "timeout"
            rc = -124

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if timed_out:
        return {
            "ok": False,
            "error_type": "TimeoutError",
            "error_detail": f"OR-Tools killed after {hard_timeout_sec}s",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": wall_ms,
            "peak_job_mem_mb": 0.0,
            "cpsat_status": "TIMEOUT",
        }
    if rc != 0:
        return {
            "ok": False,
            "error_type": "RuntimeError",
            "error_detail": stderr.strip()[-300:],
            "judge": verify_and_score(full_instance, None),
            "wall_ms": wall_ms,
            "peak_job_mem_mb": 0.0,
            "cpsat_status": "ERROR",
        }
    cpsat_status = ""
    for ln in stderr.splitlines():
        if ln.startswith("CPSAT_STATUS="):
            cpsat_status = ln.split("=", 1)[1].strip()
    try:
        arr = json.loads(stdout.strip())
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "InvalidOutputJSON",
            "error_detail": str(exc),
            "judge": verify_and_score(full_instance, None),
            "wall_ms": wall_ms,
            "peak_job_mem_mb": 0.0,
            "cpsat_status": cpsat_status,
        }
    judge = verify_and_score(full_instance, arr)
    return {
        "ok": bool(judge["valid_format"]),
        "error_type": None if judge["valid_format"] else "InvalidAssignmentFormat",
        "error_detail": "",
        "judge": judge,
        "wall_ms": wall_ms,
        "peak_job_mem_mb": 0.0,
        "cpsat_status": cpsat_status,
    }


def verify_startup_locks() -> tuple[dict[str, Any], dict[str, Any]]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_STATIC_SHA12.items():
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

    # Read ONLY manifest_r3f.json and external_diag12.json (NEVER open external_holdout12_sealed.json!)
    if not MANIFEST_R3F_PATH.exists() or not DIAG12_PATH.exists():
        raise RuntimeError("FAIL-CLOSE: Missing manifest_r3f.json or external_diag12.json")
    manifest = json.loads(MANIFEST_R3F_PATH.read_text(encoding="utf-8"))
    mf_sha = sha256_file(MANIFEST_R3F_PATH)
    diag_sha = sha256_file(DIAG12_PATH)
    if diag_sha != manifest["external_diag12"]["sha256"]:
        raise RuntimeError("FAIL-CLOSE: external_diag12.json SHA-256 mismatch vs manifest_r3f.json")
    checked["manifest_r3f.json"] = {
        "path": "r3f_external/data/manifest_r3f.json",
        "actual_sha12": mf_sha[:12],
        "match": True,
    }
    checked["external_diag12.json"] = {
        "path": "r3f_external/data/external_diag12.json",
        "expected_sha12": manifest["external_diag12"]["sha12"],
        "actual_sha12": diag_sha[:12],
        "match": True,
    }
    return checked, manifest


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
    banned = {"rsi", "core", "envs", "audit", "r3c_minimal", "r3d_agy"}
    files_info: dict[str, Any] = {}
    hits_all: list[dict[str, Any]] = []
    for pf in sorted(R3F_DIR.glob("*.py")):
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


def exact_sign_flip_permutation_test(diffs: list[float]) -> dict[str, Any]:
    n = len(diffs)
    total = 1 << n
    obs_sum = sum(diffs)
    abs_obs = abs(obs_sum)
    eps = 1e-12
    sums = [0.0]
    for d in diffs:
        sums = [s + d for s in sums] + [s - d for s in sums]
    ge_abs = sum(1 for s in sums if abs(s) >= abs_obs - eps)
    ge_pos = sum(1 for s in sums if s >= obs_sum - eps)
    return {
        "n_pairs": n,
        "n_permutations": total,
        "mean_diff": round(obs_sum / max(1, n), 6),
        "median_diff": round(statistics.median(diffs), 6) if diffs else 0.0,
        "p_two_sided_exact": round(ge_abs / total, 8),
        "p_one_sided_gt_exact": round(ge_pos / total, 8),
        "problem_win_tie_loss": {
            "win": sum(1 for d in diffs if d > 1e-6),
            "tie": sum(1 for d in diffs if abs(d) <= 1e-6),
            "loss": sum(1 for d in diffs if d < -1e-6),
        },
    }


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    t_start = time.perf_counter()
    locks, manifest = verify_startup_locks()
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
    if not ORTOOLS_PY.exists():
        raise RuntimeError(f"FAIL-CLOSE: Missing .venv_solvers python: {ORTOOLS_PY}")

    arm_codes: dict[str, str] = {}
    arm_meta: dict[str, Any] = {}
    for arm in GENOME_ARMS:
        code = ARM_PATHS[arm].read_text(encoding="utf-8")
        ok_ast, errs = audit_genome_ast(code, max_lines=MAX_GENOME_LINES)
        if not ok_ast:
            raise RuntimeError(f"FAIL-CLOSE: AST <= 550 failed for {arm}: {errs}")
        lf = code.replace("\r\n", "\n")
        arm_codes[arm] = code
        arm_meta[arm] = {
            "lines": len(lf.splitlines()),
            "ast_stmts": count_ast_statements(lf),
            "sha12": sha256_file(ARM_PATHS[arm])[:12],
        }
    or_ver = subprocess.run(
        [str(ORTOOLS_PY), "-B", "-X", "utf8", "-c", "import ortools; print(ortools.__version__)"],
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()
    arm_meta["ortools_cpsat"] = {
        "version": or_ver,
        "num_search_workers": 1,
        "worker_script": "r3f_external/r3f_ortools_ref.py",
    }

    instances: list[dict[str, Any]] = list(json.loads(DIAG12_PATH.read_text("utf-8"))["instances"])
    assert len(instances) == 12
    total_runs = len(instances) * len(SEEDS) * len(ALL_7_ARMS)

    print(
        f"[R3-F1] Startup locks PASS | frozen39 PASS | gpu_py=0 | external_api=0 | "
        f"external_holdout12_touched=False | OR-Tools={or_ver}\n"
        f"[R3-F1] Starting 12 external problems x 3 seeds x 7 arms = {total_runs} STRICT SERIAL runs (5.0s/run)...",
        flush=True,
    )

    all_runs: list[dict[str, Any]] = []
    runs_done = 0

    for inst_idx, inst in enumerate(instances):
        inst_id = inst["instance_id"]
        family = inst["family"]
        inst_scores: dict[str, list[float]] = {a: [] for a in ALL_7_ARMS}
        inst_costs: dict[str, list[float]] = {a: [] for a in ALL_7_ARMS}
        inst_feas: dict[str, int] = {a: 0 for a in ALL_7_ARMS}

        for seed in SEEDS:
            rot = (inst_idx + seed) % len(ALL_7_ARMS)
            run_order = ALL_7_ARMS[rot:] + ALL_7_ARMS[:rot]
            for pos, arm in enumerate(run_order):
                if arm == "ortools_cpsat":
                    res = evaluate_ortools_instance(
                        inst, time_budget_sec=TIME_BUDGET_SEC, seed=seed, hard_timeout_sec=HARD_TIMEOUT_SEC
                    )
                else:
                    res = _eval_r3e_instance(
                        arm_codes[arm],
                        inst,
                        time_budget_sec=TIME_BUDGET_SEC,
                        seed=seed,
                        hard_timeout_sec=HARD_TIMEOUT_SEC,
                    )
                j = res["judge"]
                rec = {
                    "instance_idx": inst_idx,
                    "instance_id": inst_id,
                    "family": family,
                    "seed": seed,
                    "arm": arm,
                    "run_order_pos": pos,
                    "ok": bool(res["ok"]),
                    "error_type": res["error_type"],
                    "cpsat_status": res.get("cpsat_status"),
                    "feasible": bool(j["feasible"]),
                    "cost": float(j["cost"]) if math.isfinite(float(j["cost"])) else None,
                    "violations": int(j["violations"]),
                    "violation_mag": float(j["violation_mag"]),
                    "score": float(j["score"]),
                    "wall_ms": float(res["wall_ms"]),
                    "peak_job_mem_mb": float(res.get("peak_job_mem_mb", 0.0)),
                }
                all_runs.append(rec)
                inst_scores[arm].append(rec["score"])
                if rec["feasible"] and rec["cost"] is not None:
                    inst_costs[arm].append(rec["cost"])
                    inst_feas[arm] += 1
                runs_done += 1

        el = time.perf_counter() - t_start
        rem = (el / max(1, runs_done)) * (total_runs - runs_done)
        s_str = " | ".join(
            f"{a}={sum(inst_scores[a])/len(SEEDS):.1f}({inst_feas[a]}/3)"
            for a in ("v1", "v_flat_r1", "step1", "step2", "v_rsi_r1", "ortools_cpsat")
        )
        print(
            f"  [Ext {inst_idx + 1:2d}/12 {inst_id:10s} ({family:4s})] {s_str} | el={el:.1f}s rem~{rem:.1f}s",
            flush=True,
        )
        save_atomic(
            CKPT_PATH,
            {
                "completed_instances": inst_idx + 1,
                "runs_done": runs_done,
                "elapsed_sec": round(el, 2),
                "all_252_runs": all_runs,
            },
        )

    # ---------------- Aggregations & Exact 2^12 Permutation Tests ----------------
    by_arm_inst: dict[str, dict[str, list[dict[str, Any]]]] = {
        a: {inst["instance_id"]: [] for inst in instances} for a in ALL_7_ARMS
    }
    for r in all_runs:
        by_arm_inst[r["arm"]][r["instance_id"]].append(r)

    arm_pmeans: dict[str, list[float]] = {
        a: [sum(x["score"] for x in by_arm_inst[a][inst["instance_id"]]) / len(SEEDS) for inst in instances]
        for a in ALL_7_ARMS
    }

    overall_by_arm: dict[str, Any] = {}
    for a in ALL_7_ARMS:
        ra = [r for r in all_runs if r["arm"] == a]
        pm = arm_pmeans[a]
        overall_by_arm[a] = {
            "mean_score": round(sum(pm) / len(pm), 6),
            "median_12_problems": round(statistics.median(pm), 6),
            "feasible_runs": sum(1 for r in ra if r["feasible"]),
            "total_runs": len(ra),
            "feasible_rate": round(sum(1 for r in ra if r["feasible"]) / len(ra), 6),
            "mean_violations": round(sum(r["violations"] for r in ra) / len(ra), 6),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in ra) / len(ra), 2),
            "max_peak_job_mem_mb": round(max(r["peak_job_mem_mb"] for r in ra), 3),
            "timeout_count": sum(1 for r in ra if r["error_type"] == "TimeoutError"),
            "crash_count": sum(1 for r in ra if not r["ok"]),
            "per_problem_means": {instances[i]["instance_id"]: round(pm[i], 6) for i in range(len(instances))},
        }

    # Per-family (BQP, GCOL, MKP, SCP) x 7 arms including RAW COST and OR-Tools gap
    per_family: dict[str, Any] = {}
    for fam in ("BQP", "GCOL", "MKP", "SCP"):
        fe: dict[str, Any] = {}
        # First compute OR-Tools feasible mean cost in this family
        or_runs_f = [r for r in all_runs if r["family"] == fam and r["arm"] == "ortools_cpsat"]
        or_feas_costs = [r["cost"] for r in or_runs_f if r["feasible"] and r["cost"] is not None]
        or_mean_cost = (sum(or_feas_costs) / len(or_feas_costs)) if or_feas_costs else None

        for a in ALL_7_ARMS:
            rfa = [r for r in all_runs if r["family"] == fam and r["arm"] == a]
            feas_costs = [r["cost"] for r in rfa if r["feasible"] and r["cost"] is not None]
            all_costs = [r["cost"] for r in rfa if r["cost"] is not None]
            mean_feas_cost = round(sum(feas_costs) / len(feas_costs), 4) if feas_costs else None
            mean_all_cost = round(sum(all_costs) / len(all_costs), 4) if all_costs else None
            gap_abs = (
                round(mean_feas_cost - or_mean_cost, 4)
                if (mean_feas_cost is not None and or_mean_cost is not None)
                else None
            )
            gap_pct = (
                round(100.0 * (mean_feas_cost - or_mean_cost) / max(1e-9, abs(or_mean_cost)), 4)
                if (mean_feas_cost is not None and or_mean_cost is not None)
                else None
            )
            fe[a] = {
                "mean_score": round(sum(r["score"] for r in rfa) / len(rfa), 6),
                "feasible_runs": sum(1 for r in rfa if r["feasible"]),
                "total_runs": len(rfa),
                "feasible_rate": round(sum(1 for r in rfa if r["feasible"]) / len(rfa), 6),
                "mean_violations": round(sum(r["violations"] for r in rfa) / len(rfa), 6),
                "mean_raw_cost_feasible": mean_feas_cost,
                "mean_raw_cost_all": mean_all_cost,
                "cost_gap_vs_ortools_abs": gap_abs,
                "cost_gap_vs_ortools_pct": gap_pct,
                "mean_wall_ms": round(sum(r["wall_ms"] for r in rfa) / len(rfa), 2),
                "timeout_count": sum(1 for r in rfa if r["error_type"] == "TimeoutError"),
                "crash_count": sum(1 for r in rfa if not r["ok"]),
            }
        per_family[fam] = fe

    # Exact 2^12 = 4,096 sign-flip permutation tests
    pairs = [
        ("v_rsi_r1", "v_flat_r1"),
        ("v_rsi_r1", "v1"),
        ("v_rsi_r1", "v0"),
        ("step1", "v1"),
        ("step2", "step1"),
        ("v_rsi_r1", "step2"),
        ("v_rsi_r1", "step1"),
        ("v_rsi_r1", "ortools_cpsat"),
    ]
    lookup = {(r["arm"], r["instance_id"], r["seed"]): r["score"] for r in all_runs}
    pairwise: dict[str, Any] = {}
    for a, b in pairs:
        diffs_12 = [arm_pmeans[a][i] - arm_pmeans[b][i] for i in range(len(instances))]
        w36 = t36 = l36 = 0
        for inst in instances:
            pid = inst["instance_id"]
            for s in SEEDS:
                d = lookup[(a, pid, s)] - lookup[(b, pid, s)]
                if d > 1e-6:
                    w36 += 1
                elif d < -1e-6:
                    l36 += 1
                else:
                    t36 += 1
        pairwise[f"{a}_vs_{b}"] = {
            "arm_a": a,
            "arm_b": b,
            "per_problem_diffs": {instances[i]["instance_id"]: round(diffs_12[i], 6) for i in range(len(instances))},
            "exact_permutation_12": exact_sign_flip_permutation_test(diffs_12),
            "run_level_36_win_tie_loss": {"win": w36, "tie": t36, "loss": l36},
        }

    # Explicit SCP (completely unseen structure, 3 problems x 3 seeds = 9 runs/arm) summary
    scp_summary = {
        a: {
            "feasible_runs": per_family["SCP"][a]["feasible_runs"],
            "total_runs": per_family["SCP"][a]["total_runs"],
            "feasible_rate": per_family["SCP"][a]["feasible_rate"],
            "mean_violations": per_family["SCP"][a]["mean_violations"],
            "mean_raw_cost_feasible": per_family["SCP"][a]["mean_raw_cost_feasible"],
            "mean_score": per_family["SCP"][a]["mean_score"],
            "cost_gap_vs_ortools_pct": per_family["SCP"][a]["cost_gap_vs_ortools_pct"],
            "timeout_count": per_family["SCP"][a]["timeout_count"],
            "crash_count": per_family["SCP"][a]["crash_count"],
        }
        for a in ALL_7_ARMS
    }

    hygiene_end = check_hygiene()
    total_timeouts = sum(overall_by_arm[a]["timeout_count"] for a in ALL_7_ARMS)
    total_crashes = sum(overall_by_arm[a]["crash_count"] for a in ALL_7_ARMS)

    final_doc = {
        "schema_version": "r3f1_external_diag12_v1",
        "external_api_calls": 0,
        "external_holdout12_touched": external_holdout12_touched,
        "eval_protocol": {
            "max_genome_lines": MAX_GENOME_LINES,
            "time_budget_sec": TIME_BUDGET_SEC,
            "hard_timeout_sec": HARD_TIMEOUT_SEC,
            "seeds": list(SEEDS),
            "arms": list(ALL_7_ARMS),
            "total_serial_runs": len(all_runs),
            "cyclic_arm_order_rotation": True,
        },
        "startup_sha12_locks": locks,
        "manifest_r3f": manifest,
        "arm_metadata": arm_meta,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "overall_by_arm": overall_by_arm,
        "per_family_breakdown": per_family,
        "unseen_scp_spotlight": scp_summary,
        "pairwise_statistics_exact_2_12": pairwise,
        "hygiene_summary": {
            "external_api_calls": 0,
            "external_holdout12_touched": external_holdout12_touched,
            "frozen39_pass": hygiene_start["frozen39_pass"] and hygiene_end["frozen39_pass"],
            "gpu_python_procs_start": hygiene_start["gpu_python_procs"],
            "gpu_python_procs_end": hygiene_end["gpu_python_procs"],
            "ollama_ps_empty_end": hygiene_end["ollama_ps_empty"],
            "total_timeouts": total_timeouts,
            "total_crashes": total_crashes,
        },
        "all_252_runs": all_runs,
        "total_wall_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    save_atomic(FINAL_JSON_PATH, final_doc)
    out_sha12 = sha256_file(FINAL_JSON_PATH)[:12]
    print(f"\n=== DONE Phase R3-F1 in {final_doc['total_wall_elapsed_sec']}s ===", flush=True)
    print(f"Output: {FINAL_JSON_PATH} (SHA12={out_sha12})", flush=True)
    print("\n[Overall 12 External Problems (7 arms)]", flush=True)
    for a in ALL_7_ARMS:
        o = overall_by_arm[a]
        print(
            f"  {a:14s}: mean={o['mean_score']:8.4f} feas={o['feasible_runs']:2d}/36 ({o['feasible_rate']:.2f}) "
            f"viol={o['mean_violations']:6.2f} wall={o['mean_wall_ms']:7.1f}ms to={o['timeout_count']} cr={o['crash_count']}",
            flush=True,
        )
    print("\n[Per-Family Raw Cost & Score vs OR-Tools CP-SAT]", flush=True)
    for fam in ("BQP", "GCOL", "MKP", "SCP"):
        print(f"  [{fam}]", flush=True)
        for a in ALL_7_ARMS:
            x = per_family[fam][a]
            print(
                f"    {a:14s}: score={x['mean_score']:8.4f} feas={x['feasible_runs']}/9 "
                f"raw_cost(feas)={str(x['mean_raw_cost_feasible']):>10s} gap_vs_or={str(x['cost_gap_vs_ortools_pct']):>8s}%",
                flush=True,
            )
    print("\n[Exact 2^12 Sign-Flip Permutation Tests]", flush=True)
    for k, st in pairwise.items():
        p = st["exact_permutation_12"]
        print(
            f"  {k:26s}: diff={p['mean_diff']:+9.4f} p_2s={p['p_two_sided_exact']:.8f} "
            f"W/T/L_12={p['problem_win_tie_loss']} W/T/L_36={st['run_level_36_win_tie_loss']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
