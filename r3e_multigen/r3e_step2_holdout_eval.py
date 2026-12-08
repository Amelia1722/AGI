"""Phase R3-E Step 2: 0-Byte Frozen Full-Generation Hold-out 16 Hard Evaluation (288 serial runs)
+ Old Hold-out 16 Zero-Forgetting & Backward Transfer Evaluation (96 serial runs).

- External API calls == 0 (NEVER imports r3d_agy or invokes agy CLI).
- Zero modifications to existing assets or frozen genomes (strict 12-file startup SHA-12 lock).
- Fail-Close 550-line AST wrapper (_eval_r3e_instance) over immutable r3d_sandbox.py.
- Exact two-sided 2^16 = 65,536 sign-flip permutation tests + 2^12 non-F2 sensitivity + H1..H5 verdicts.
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
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3D_DIR = REPO_ROOT / "r3d_minimal"
R3E_DIR = Path(__file__).resolve().parent
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

# Read-only reuse ONLY of immutable r3d_arena.py and r3d_sandbox.py (NO r3d_agy, NO rsi/core/envs/audit)
from r3d_arena import verify_and_score  # noqa: E402
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance  # noqa: E402

R3D_OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3d_evolve"
R3E_OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3e_multigen"
RETRY1_DIR = R3E_OUT_DIR / "retry1"

HOLDOUT16_HARD_PATH = R3E_DIR / "data" / "holdout16_hard_sealed.json"
MANIFEST_R3E_PATH = R3E_DIR / "data" / "manifest_r3e.json"
OLD_HOLDOUT16_PATH = R3D_DIR / "data" / "holdout16_sealed.json"
RETRY1_JSON_PATH = R3E_OUT_DIR / "stage_r3e_retry1_train_seed0.json"

CKPT_STEP2_PATH = RETRY1_DIR / "checkpoint_r3e_step2.json"
FINAL_STEP2_PATH = R3E_OUT_DIR / "stage_r3e_step2_holdout16_hard_seed012.json"

MAX_GENOME_LINES = 550
TIME_BUDGET_SEC = 5.0
HARD_TIMEOUT_SEC = 9.5
SEEDS = (0, 1, 2)
PART_A_ARMS = ("v0", "v1", "v_flat_r1", "step1", "step2", "v_rsi_r1")
PART_B_ARMS = ("v1", "v_rsi_r1")

ARM_PATHS: dict[str, Path] = {
    "v0": R3D_OUT_DIR / "v0.py",
    "v1": RETRY1_DIR / "v1.py",
    "v_flat_r1": RETRY1_DIR / "v_flat_r1.py",
    "step1": RETRY1_DIR / "step1.py",
    "step2": RETRY1_DIR / "step2.py",
    "v_rsi_r1": RETRY1_DIR / "v_rsi_r1.py",
}

# Strict 12-file startup SHA-12 locks — 1-byte mismatch immediately aborts
REQUIRED_12_SHA12: dict[str, tuple[Path, str]] = {
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "manifest_r3e.json": (MANIFEST_R3E_PATH, "62d38c38cfd5"),
    "holdout16_hard_sealed.json": (HOLDOUT16_HARD_PATH, "66ec10ca2a55"),
    "holdout16_sealed.json": (OLD_HOLDOUT16_PATH, "190eee237453"),
    "stage_r3e_retry1_train_seed0.json": (RETRY1_JSON_PATH, "d843d2a6e95d"),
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


def verify_12_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, exp12) in REQUIRED_12_SHA12.items():
        if not path.exists():
            raise RuntimeError(f"FAIL-CLOSE: Required immutable asset missing: {path}")
        full = sha256_file(path)
        got12 = full[:12]
        if got12 != exp12:
            raise RuntimeError(f"FAIL-CLOSE: SHA-256 mismatch for {name}: expected {exp12}, got {got12}")
        checked[name] = {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "expected_sha12": exp12,
            "actual_sha12": got12,
            "sha256": full,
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


def check_self_cleanroom_imports() -> dict[str, Any]:
    banned = {"rsi", "core", "envs", "audit", "r3c_minimal", "r3d_agy"}
    txt = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(txt)
    imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
        (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
    }
    hits = sorted(imps & banned)
    return {
        "script": str(Path(__file__).relative_to(REPO_ROOT)).replace("\\", "/"),
        "lines": len(txt.splitlines()),
        "sha12": sha256_file(Path(__file__))[:12],
        "forbidden_imports": hits,
        "clean": len(hits) == 0,
    }


def exact_sign_flip_permutation_test(diffs: list[float]) -> dict[str, Any]:
    """Exact 2^N two-sided and one-sided sign-flip permutation test (zero approximation)."""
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
    le_neg = sum(1 for s in sums if s <= obs_sum + eps)

    wins = sum(1 for d in diffs if d > 1e-6)
    ties = sum(1 for d in diffs if abs(d) <= 1e-6)
    losses = sum(1 for d in diffs if d < -1e-6)

    return {
        "n_pairs": n,
        "n_permutations": total,
        "mean_diff": round(obs_sum / max(1, n), 6),
        "median_diff": round(statistics.median(diffs), 6) if diffs else 0.0,
        "min_diff": round(min(diffs), 6) if diffs else 0.0,
        "max_diff": round(max(diffs), 6) if diffs else 0.0,
        "obs_sum": round(obs_sum, 6),
        "count_abs_ge": ge_abs,
        "p_two_sided_exact": round(ge_abs / total, 8),
        "p_one_sided_gt_exact": round(ge_pos / total, 8),
        "p_one_sided_lt_exact": round(le_neg / total, 8),
        "problem_win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
    }


def wilcoxon_signed_rank_test(diffs: list[float], eps: float = 1e-6) -> dict[str, Any]:
    nz = [d for d in diffs if abs(d) > eps]
    m = len(nz)
    if m == 0:
        return {
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_two_sided_exact": 1.0,
            "z_normal_approx": 0.0,
            "p_two_sided_normal_approx": 1.0,
        }
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * m
    tie_groups: list[int] = []
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs(abs(indexed[j][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nz, ranks) if d < 0)
    total = 1 << m
    sums = [0.0]
    for r in ranks:
        sums = [s + r for s in sums] + [s for s in sums]
    half = sum(ranks) / 2.0
    obs_dev = abs(w_plus - half)
    p_exact = sum(1 for s in sums if abs(s - half) >= obs_dev - 1e-12) / total

    mean_w = m * (m + 1) / 4.0
    tie_corr = sum(t * (t * t - 1) for t in tie_groups) / 48.0
    var_w = max(1e-12, m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr)
    z = (w_plus - mean_w) / math.sqrt(var_w)
    p_norm = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n_nonzero": m,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "p_two_sided_exact": round(p_exact, 8),
        "z_normal_approx": round(z, 6),
        "p_two_sided_normal_approx": round(p_norm, 8),
    }


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def summarize_runs(
    runs: list[dict[str, Any]],
    instances: list[dict[str, Any]],
    arms: tuple[str, ...],
    arm_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[float]]]:
    """Compute overall arm stats, per-family breakdown, and 16-problem mean score vectors."""
    by_arm_inst: dict[str, dict[str, list[dict[str, Any]]]] = {
        a: {inst["instance_id"]: [] for inst in instances} for a in arms
    }
    for r in runs:
        by_arm_inst[r["arm"]][r["instance_id"]].append(r)

    arm_problem_means: dict[str, list[float]] = {
        a: [
            sum(x["score"] for x in by_arm_inst[a][inst["instance_id"]]) / len(SEEDS)
            for inst in instances
        ]
        for a in arms
    }

    overall: dict[str, Any] = {}
    for a in arms:
        ra = [r for r in runs if r["arm"] == a]
        pm = arm_problem_means[a]
        sc_all = [r["score"] for r in ra]
        overall[a] = {
            "lines": arm_meta[a]["lines"],
            "ast_stmts": arm_meta[a]["ast_stmts"],
            "mean_score": round(sum(pm) / len(pm), 6),
            "stdev_16_problems": round(statistics.pstdev(pm), 6),
            "stdev_48_runs": round(statistics.pstdev(sc_all), 6),
            "median_16_problems": round(statistics.median(pm), 6),
            "feasible_runs": sum(1 for r in ra if r["feasible"]),
            "total_runs": len(ra),
            "feasible_rate": round(sum(1 for r in ra if r["feasible"]) / len(ra), 6),
            "mean_violations": round(sum(r["violations"] for r in ra) / len(ra), 6),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in ra) / len(ra), 2),
            "max_peak_job_mem_mb": round(max(r["peak_job_mem_mb"] for r in ra), 3),
            "timeout_count": sum(1 for r in ra if r["error_type"] == "TimeoutError"),
            "crash_count": sum(1 for r in ra if not r["ok"]),
            "per_problem_means": {
                instances[i]["instance_id"]: round(pm[i], 6) for i in range(len(instances))
            },
        }

    per_family: dict[str, Any] = {}
    for fam in ("F1", "F2", "F3", "F4"):
        fe: dict[str, Any] = {}
        for a in arms:
            rfa = [r for r in runs if r["family"] == fam and r["arm"] == a]
            fe[a] = {
                "mean_score": round(sum(r["score"] for r in rfa) / len(rfa), 6),
                "feasible_runs": sum(1 for r in rfa if r["feasible"]),
                "total_runs": len(rfa),
                "feasible_rate": round(sum(1 for r in rfa if r["feasible"]) / len(rfa), 6),
                "mean_violations": round(sum(r["violations"] for r in rfa) / len(rfa), 6),
                "mean_wall_ms": round(sum(r["wall_ms"] for r in rfa) / len(rfa), 2),
                "max_peak_job_mem_mb": round(max(r["peak_job_mem_mb"] for r in rfa), 3),
                "timeout_count": sum(1 for r in rfa if r["error_type"] == "TimeoutError"),
                "crash_count": sum(1 for r in rfa if not r["ok"]),
            }
        per_family[fam] = fe

    return overall, per_family, arm_problem_means


def compute_pairwise_block(
    pairs: list[tuple[str, str]],
    runs: list[dict[str, Any]],
    instances: list[dict[str, Any]],
    arm_problem_means: dict[str, list[float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a, b in pairs:
        diffs_16 = [arm_problem_means[a][i] - arm_problem_means[b][i] for i in range(len(instances))]
        perm = exact_sign_flip_permutation_test(diffs_16)
        wilc = wilcoxon_signed_rank_test(diffs_16)

        # 48 run-level Win/Tie/Loss
        lookup = {(r["arm"], r["instance_id"], r["seed"]): r["score"] for r in runs}
        w48 = t48 = l48 = 0
        for inst in instances:
            pid = inst["instance_id"]
            for s in SEEDS:
                d = lookup[(a, pid, s)] - lookup[(b, pid, s)]
                if d > 1e-6:
                    w48 += 1
                elif d < -1e-6:
                    l48 += 1
                else:
                    t48 += 1

        out[f"{a}_vs_{b}"] = {
            "arm_a": a,
            "arm_b": b,
            "per_problem_diffs": {
                instances[i]["instance_id"]: round(diffs_16[i], 6) for i in range(len(instances))
            },
            "exact_permutation_16": perm,
            "wilcoxon_signed_rank_16": wilc,
            "run_level_48_win_tie_loss": {"win": w48, "tie": t48, "loss": l48},
        }
    return out


def main() -> None:
    t_start = time.perf_counter()

    # 1. Startup Fail-Close 12-file SHA-12 locks + hygiene + cleanroom check
    locks = verify_12_locks()
    hygiene_start = check_hygiene()
    cleanroom = check_self_cleanroom_imports()

    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 audit failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not hygiene_start["ollama_ps_empty"]:
        raise RuntimeError(f"FAIL-CLOSE: ollama ps not empty: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: forbidden imports: {cleanroom['forbidden_imports']}")

    # 2. Load 6 frozen genomes (0-byte unmodified) and verify AST <= 550
    arm_codes: dict[str, str] = {}
    arm_meta: dict[str, Any] = {}
    for arm in PART_A_ARMS:
        code = ARM_PATHS[arm].read_text(encoding="utf-8")
        ok_ast, errs = audit_genome_ast(code, max_lines=MAX_GENOME_LINES)
        if not ok_ast:
            raise RuntimeError(f"FAIL-CLOSE: AST <= 550 failed for {arm}: {errs}")
        lf = code.replace("\r\n", "\n")
        arm_codes[arm] = code
        arm_meta[arm] = {
            "path": str(ARM_PATHS[arm].relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha256_file(ARM_PATHS[arm])[:12],
            "lines": len(lf.splitlines()),
            "ast_stmts": count_ast_statements(lf),
            "ast_le_550_pass": True,
        }

    hard_instances: list[dict[str, Any]] = list(json.loads(HOLDOUT16_HARD_PATH.read_text("utf-8"))["instances"])
    old_instances: list[dict[str, Any]] = list(json.loads(OLD_HOLDOUT16_PATH.read_text("utf-8"))["instances"])
    assert len(hard_instances) == 16 and len(old_instances) == 16

    total_planned_runs = 16 * len(SEEDS) * len(PART_A_ARMS) + 16 * len(SEEDS) * len(PART_B_ARMS)
    print(
        f"[Step 2] Startup 12 SHA-12 locks PASS | frozen39 PASS | gpu_py=0 | ollama_empty=True | external_api=0\n"
        f"[Step 2] Planned STRICT SERIAL runs: Part A = 288 (16 hard x 3 seeds x 6 arms) + "
        f"Part B = 96 (16 old x 3 seeds x 2 arms) = {total_planned_runs} total runs.",
        flush=True,
    )

    # ---------------- PART A: holdout16_hard_sealed.json (288 serial runs) ----------------
    print("\n[Part A] Starting Hold-out 16 Hard (6 arms x 16 problems x 3 seeds = 288 serial runs)...", flush=True)
    t_part_a = time.perf_counter()
    part_a_runs: list[dict[str, Any]] = []
    runs_done = 0

    for inst_idx, inst in enumerate(hard_instances):
        inst_id = inst["instance_id"]
        family = inst["family"]
        inst_arm_scores: dict[str, list[float]] = {a: [] for a in PART_A_ARMS}

        for seed in SEEDS:
            rot = (inst_idx + seed) % len(PART_A_ARMS)
            run_order = PART_A_ARMS[rot:] + PART_A_ARMS[:rot]
            for pos, arm in enumerate(run_order):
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
                    "feasible": bool(j["feasible"]),
                    "cost": j["cost"],
                    "violations": int(j["violations"]),
                    "violation_mag": j["violation_mag"],
                    "score": float(j["score"]),
                    "wall_ms": float(res["wall_ms"]),
                    "peak_job_mem_mb": float(res.get("peak_job_mem_mb", 0.0)),
                }
                part_a_runs.append(rec)
                inst_arm_scores[arm].append(rec["score"])
                runs_done += 1

        elapsed = time.perf_counter() - t_start
        rem_total = (elapsed / max(1, runs_done)) * (total_planned_runs - runs_done)
        # Running cumulative means across completed instances
        cum_means = " | ".join(
            f"{a}={sum(r['score'] for r in part_a_runs if r['arm'] == a) / ((inst_idx + 1) * len(SEEDS)):.2f}"
            for a in PART_A_ARMS
        )
        inst_means = " ".join(f"{a}={sum(inst_arm_scores[a])/len(SEEDS):.1f}" for a in ("v1", "v_flat_r1", "step1", "step2", "v_rsi_r1"))
        print(
            f"  [Part A {inst_idx + 1:2d}/16 {inst_id} ({family})] {inst_means} || cum: {cum_means} | "
            f"el={elapsed:.1f}s rem_all~{rem_total:.1f}s",
            flush=True,
        )
        save_atomic(
            CKPT_STEP2_PATH,
            {
                "phase": "part_a",
                "part_a_completed_instances": inst_idx + 1,
                "part_b_completed_instances": 0,
                "runs_done": runs_done,
                "elapsed_sec": round(elapsed, 2),
                "all_288_runs": part_a_runs,
                "old_holdout16_96_runs": [],
            },
        )

    part_a_elapsed = round(time.perf_counter() - t_part_a, 2)
    print(f"[Part A] Completed 288 runs in {part_a_elapsed}s.", flush=True)

    # ---------------- PART B: Old r3d_minimal/data/holdout16_sealed.json (96 serial runs) ----------------
    print("\n[Part B] Starting Old Hold-out 16 Zero-Forgetting Verification (v1 vs v_rsi_r1 = 96 serial runs)...", flush=True)
    t_part_b = time.perf_counter()
    part_b_runs: list[dict[str, Any]] = []

    for inst_idx, inst in enumerate(old_instances):
        inst_id = inst["instance_id"]
        family = inst["family"]
        inst_arm_scores = {a: [] for a in PART_B_ARMS}

        for seed in SEEDS:
            rot = (inst_idx + seed) % len(PART_B_ARMS)
            run_order = PART_B_ARMS[rot:] + PART_B_ARMS[:rot]
            for pos, arm in enumerate(run_order):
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
                    "feasible": bool(j["feasible"]),
                    "cost": j["cost"],
                    "violations": int(j["violations"]),
                    "violation_mag": j["violation_mag"],
                    "score": float(j["score"]),
                    "wall_ms": float(res["wall_ms"]),
                    "peak_job_mem_mb": float(res.get("peak_job_mem_mb", 0.0)),
                }
                part_b_runs.append(rec)
                inst_arm_scores[arm].append(rec["score"])
                runs_done += 1

        elapsed = time.perf_counter() - t_start
        rem_total = (elapsed / max(1, runs_done)) * (total_planned_runs - runs_done)
        c_v1 = sum(r["score"] for r in part_b_runs if r["arm"] == "v1") / ((inst_idx + 1) * len(SEEDS))
        c_rsi = sum(r["score"] for r in part_b_runs if r["arm"] == "v_rsi_r1") / ((inst_idx + 1) * len(SEEDS))
        print(
            f"  [Part B {inst_idx + 1:2d}/16 {inst_id} ({family})] "
            f"v1={sum(inst_arm_scores['v1'])/len(SEEDS):.2f} v_rsi_r1={sum(inst_arm_scores['v_rsi_r1'])/len(SEEDS):.2f} || "
            f"cum: v1={c_v1:.2f} v_rsi_r1={c_rsi:.2f} | el={elapsed:.1f}s rem~{rem_total:.1f}s",
            flush=True,
        )
        save_atomic(
            CKPT_STEP2_PATH,
            {
                "phase": "part_b",
                "part_a_completed_instances": 16,
                "part_b_completed_instances": inst_idx + 1,
                "runs_done": runs_done,
                "elapsed_sec": round(elapsed, 2),
                "all_288_runs": part_a_runs,
                "old_holdout16_96_runs": part_b_runs,
            },
        )

    part_b_elapsed = round(time.perf_counter() - t_part_b, 2)
    print(f"[Part B] Completed 96 runs in {part_b_elapsed}s.", flush=True)

    # ---------------- Statistics & Verdicts ----------------
    part_a_overall, part_a_per_family, part_a_pmeans = summarize_runs(
        part_a_runs, hard_instances, PART_A_ARMS, arm_meta
    )
    part_b_overall, part_b_per_family, part_b_pmeans = summarize_runs(
        part_b_runs, old_instances, PART_B_ARMS, arm_meta
    )

    part_a_pairs = [
        ("v_rsi_r1", "v_flat_r1"),
        ("v_rsi_r1", "v1"),
        ("v_rsi_r1", "v0"),
        ("step1", "v1"),
        ("step2", "step1"),
        ("v_rsi_r1", "step2"),
        ("v_rsi_r1", "step1"),
    ]
    part_a_pairwise = compute_pairwise_block(part_a_pairs, part_a_runs, hard_instances, part_a_pmeans)
    part_b_pairwise = compute_pairwise_block([("v_rsi_r1", "v1")], part_b_runs, old_instances, part_b_pmeans)

    # Non-F2 sensitivity (12 problems: F1+F3+F4, exact 2^12 = 4,096 sign-flip permutation test)
    non_f2_indices = [i for i, inst in enumerate(hard_instances) if inst["family"] != "F2"]
    assert len(non_f2_indices) == 12
    non_f2_sensitivity: dict[str, Any] = {}
    for a, b in (("v_rsi_r1", "v_flat_r1"), ("v_rsi_r1", "v1")):
        diffs_12 = [part_a_pmeans[a][i] - part_a_pmeans[b][i] for i in non_f2_indices]
        non_f2_sensitivity[f"{a}_vs_{b}_non_F2_12"] = {
            "arm_a": a,
            "arm_b": b,
            "instance_ids": [hard_instances[i]["instance_id"] for i in non_f2_indices],
            "per_problem_diffs": {
                hard_instances[i]["instance_id"]: round(part_a_pmeans[a][i] - part_a_pmeans[b][i], 6)
                for i in non_f2_indices
            },
            "exact_permutation_12": exact_sign_flip_permutation_test(diffs_12),
            "wilcoxon_signed_rank_12": wilcoxon_signed_rank_test(diffs_12),
        }

    # End hygiene
    hygiene_end = check_hygiene()
    total_timeouts = sum(part_a_overall[a]["timeout_count"] for a in PART_A_ARMS) + sum(
        part_b_overall[a]["timeout_count"] for a in PART_B_ARMS
    )
    total_crashes = sum(part_a_overall[a]["crash_count"] for a in PART_A_ARMS) + sum(
        part_b_overall[a]["crash_count"] for a in PART_B_ARMS
    )

    m_v1 = part_a_overall["v1"]["mean_score"]
    m_flat = part_a_overall["v_flat_r1"]["mean_score"]
    m_s1 = part_a_overall["step1"]["mean_score"]
    m_s2 = part_a_overall["step2"]["mean_score"]
    m_rsi = part_a_overall["v_rsi_r1"]["mean_score"]

    p_rsi_flat = part_a_pairwise["v_rsi_r1_vs_v_flat_r1"]["exact_permutation_16"]["p_two_sided_exact"]
    p_rsi_v1 = part_a_pairwise["v_rsi_r1_vs_v1"]["exact_permutation_16"]["p_two_sided_exact"]
    p_rsi_s1 = part_a_pairwise["v_rsi_r1_vs_step1"]["exact_permutation_16"]["p_two_sided_exact"]

    chain_steps = [
        ("v1->step1", round(m_s1 - m_v1, 6), m_s1 > m_v1),
        ("step1->step2", round(m_s2 - m_s1, 6), m_s2 > m_s1),
        ("step2->v_rsi_r1", round(m_rsi - m_s2, 6), m_rsi > m_s2),
    ]
    strict_inc_count = sum(1 for _, _, inc in chain_steps if inc)

    old_delta = round(part_b_overall["v_rsi_r1"]["mean_score"] - part_b_overall["v1"]["mean_score"], 6)
    old_p = part_b_pairwise["v_rsi_r1_vs_v1"]["exact_permutation_16"]["p_two_sided_exact"]

    h1 = bool(m_rsi > m_flat and p_rsi_flat < 0.01)
    h2 = bool(m_rsi > m_v1 and p_rsi_v1 < 0.01)
    h3 = bool(strict_inc_count >= 2 and m_rsi > m_s1 and p_rsi_s1 < 0.01)
    h4 = bool(old_delta >= -1.0)
    h5 = bool(
        total_timeouts == 0
        and total_crashes == 0
        and hygiene_start["frozen39_pass"]
        and hygiene_end["frozen39_pass"]
        and hygiene_start["gpu_python_procs"] == 0
        and hygiene_end["gpu_python_procs"] == 0
        and hygiene_start["ollama_ps_empty"]
        and hygiene_end["ollama_ps_empty"]
        and cleanroom["clean"]
    )

    step2_verdicts = {
        "H1_beats_v_flat_r1_p01": h1,
        "H1_detail": {"delta": round(m_rsi - m_flat, 6), "p_two_sided_exact": p_rsi_flat},
        "H2_beats_v1_p01": h2,
        "H2_detail": {"delta": round(m_rsi - m_v1, 6), "p_two_sided_exact": p_rsi_v1},
        "H3_multigen_compounding_on_holdout": h3,
        "H3_detail": {
            "strict_increasing_steps": strict_inc_count,
            "chain_steps": [{"step": k, "delta": d, "strict_inc": inc} for k, d, inc in chain_steps],
            "delta_v_rsi_r1_vs_step1": round(m_rsi - m_s1, 6),
            "p_two_sided_v_rsi_r1_vs_step1": p_rsi_s1,
        },
        "H4_zero_forgetting_old_holdout16": h4,
        "H4_detail": {
            "old_v1_mean": part_b_overall["v1"]["mean_score"],
            "old_v_rsi_r1_mean": part_b_overall["v_rsi_r1"]["mean_score"],
            "delta_v_rsi_r1_vs_v1": old_delta,
            "p_two_sided_exact": old_p,
        },
        "H5_hygiene_zero_api": h5,
        "H5_detail": {
            "external_api_calls": 0,
            "total_timeouts": total_timeouts,
            "total_crashes": total_crashes,
            "frozen39_pass": hygiene_end["frozen39_pass"],
            "gpu_python_procs_start": hygiene_start["gpu_python_procs"],
            "gpu_python_procs_end": hygiene_end["gpu_python_procs"],
            "ollama_ps_empty_end": hygiene_end["ollama_ps_empty"],
        },
        "ALL_H1_TO_H5_PASS": bool(h1 and h2 and h3 and h4 and h5),
    }

    final_doc = {
        "schema_version": "r3e_step2_holdout16_hard_v1",
        "external_api_calls": 0,
        "eval_protocol": {
            "max_genome_lines": MAX_GENOME_LINES,
            "time_budget_sec": TIME_BUDGET_SEC,
            "hard_timeout_sec": HARD_TIMEOUT_SEC,
            "seeds": list(SEEDS),
            "part_a_arms": list(PART_A_ARMS),
            "part_b_arms": list(PART_B_ARMS),
            "part_a_runs": len(part_a_runs),
            "part_b_runs": len(part_b_runs),
            "serial_execution_enforced": True,
            "cyclic_arm_order_rotation": True,
        },
        "startup_12_sha12_locks": locks,
        "arm_metadata": arm_meta,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "part_a_holdout16_hard": {
            "elapsed_sec": part_a_elapsed,
            "overall_by_arm": part_a_overall,
            "per_family_breakdown": part_a_per_family,
            "pairwise_statistics": part_a_pairwise,
            "non_f2_12_sensitivity": non_f2_sensitivity,
        },
        "part_b_old_holdout16": {
            "elapsed_sec": part_b_elapsed,
            "overall_by_arm": part_b_overall,
            "per_family_breakdown": part_b_per_family,
            "pairwise_statistics": part_b_pairwise,
        },
        "step2_verdicts": step2_verdicts,
        "all_288_runs": part_a_runs,
        "old_holdout16_96_runs": part_b_runs,
        "total_wall_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    save_atomic(FINAL_STEP2_PATH, final_doc)
    out_sha12 = sha256_file(FINAL_STEP2_PATH)[:12]

    print(f"\n=== DONE Phase R3-E Step 2 in {final_doc['total_wall_elapsed_sec']}s ===", flush=True)
    print(f"Output: {FINAL_STEP2_PATH} (SHA12={out_sha12})", flush=True)
    print("\n[Part A: Hold-out 16 Hard Overall (6 arms)]", flush=True)
    for a in PART_A_ARMS:
        o = part_a_overall[a]
        print(
            f"  {a:10s} ({o['lines']:3d}L/{o['ast_stmts']:3d}S): mean={o['mean_score']:8.4f} "
            f"feas={o['feasible_runs']:2d}/48 ({o['feasible_rate']:.2f}) wall={o['mean_wall_ms']:7.1f}ms "
            f"mem={o['max_peak_job_mem_mb']:5.2f}MB to={o['timeout_count']} cr={o['crash_count']}",
            flush=True,
        )
    print("\n[Part A: Exact 2^16 Pairwise Permutation Tests]", flush=True)
    for k, st in part_a_pairwise.items():
        p = st["exact_permutation_16"]
        print(
            f"  {k:22s}: diff={p['mean_diff']:+9.4f} p_2s={p['p_two_sided_exact']:.8f} "
            f"W/T/L_16={p['problem_win_tie_loss']} W/T/L_48={st['run_level_48_win_tie_loss']}",
            flush=True,
        )
    print("\n[Part A: Non-F2 (12 problems) Exact 2^12 Sensitivity]", flush=True)
    for k, st in non_f2_sensitivity.items():
        p = st["exact_permutation_12"]
        print(f"  {k:28s}: diff={p['mean_diff']:+8.4f} p_2s={p['p_two_sided_exact']:.8f} W/T/L_12={p['problem_win_tie_loss']}", flush=True)
    print("\n[Part B: Old Hold-out 16 Zero-Forgetting]", flush=True)
    print(
        f"  v1={part_b_overall['v1']['mean_score']:.4f} (feas {part_b_overall['v1']['feasible_runs']}/48) | "
        f"v_rsi_r1={part_b_overall['v_rsi_r1']['mean_score']:.4f} (feas {part_b_overall['v_rsi_r1']['feasible_runs']}/48) | "
        f"delta={old_delta:+.4f} p_2s={old_p:.8f}",
        flush=True,
    )
    print("\n[Pre-Registered Step 2 Verdicts]", flush=True)
    print(json.dumps(step2_verdicts, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
