"""Phase R3-D Step 2: 0-Byte Frozen Hold-out 16 Evaluation (4 Arms x 16 Instances x 3 Seeds = 192 Serial Runs).

- Zero external API calls (external_api_calls == 0; NEVER imports or calls agy).
- Zero GPU / Zero Ollama.
- Zero modifications to existing assets or frozen genomes (strict startup SHA-256 Fail-Close check).
- Strict serial execution inside existing ephemeral Win32 Job Object sandbox (r3d_sandbox.py).
- Exact two-sided 2^16 = 65,536 sign-flip permutation test + exact Wilcoxon signed-rank test + KS-4 gate.
"""
from __future__ import annotations

import ast
import difflib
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

from r3d_arena import (
    HOLDOUT16_PATH,
    MANIFEST_PATH,
    R3D_DIR,
    REPO_ROOT,
    TRAIN4_PATH,
    strip_for_solver,
    structural_profile,
)
from r3d_evolve import NO_LLM_PURE_SEARCH_CODE
from r3d_sandbox import audit_genome_ast, evaluate_genome_instance

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3d_evolve"
STEP1_JSON_PATH = OUT_DIR / "stage_r3d_step01_train_seed0.json"
V0_PATH = OUT_DIR / "v0.py"
V_FLAT_PATH = OUT_DIR / "v_flat.py"
V_RSI_PATH = OUT_DIR / "v_rsi.py"

CKPT_STEP2_PATH = OUT_DIR / "checkpoint_r3d_step2_holdout16.json"
FINAL_STEP2_PATH = OUT_DIR / "stage_r3d_step2_holdout16_seed012.json"

TIME_BUDGET_SEC = 5.0
SEEDS = (0, 1, 2)
ARM_ORDER = ("v0", "no_llm_pure_search", "v_flat", "v_rsi")

# Mandatory startup SHA-256 (first 12 hex) locks — 1-byte mismatch immediately aborts
REQUIRED_SHA12: dict[str, tuple[Path, str]] = {
    "manifest_r3d.json": (MANIFEST_PATH, "0384be9b9b83"),
    "train4.json": (TRAIN4_PATH, "db1c3e539e94"),
    "holdout16_sealed.json": (HOLDOUT16_PATH, "190eee237453"),
    "stage_r3d_step01_train_seed0.json": (STEP1_JSON_PATH, "868efdcff96b"),
    "v0.py": (V0_PATH, "3042831205bc"),
    "v_flat.py": (V_FLAT_PATH, "9193e1176e57"),
    "v_rsi.py": (V_RSI_PATH, "c209a778f3f3"),
    "r3d_arena.py": (R3D_DIR / "r3d_arena.py", "5e037b7c98b9"),
    "r3d_sandbox.py": (R3D_DIR / "r3d_sandbox.py", "dff48ef364d3"),
    "r3d_agy.py": (R3D_DIR / "r3d_agy.py", "6d3814ff1f31"),
    "r3d_evolve.py": (R3D_DIR / "r3d_evolve.py", "8b4c55a4430a"),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_startup_locks() -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, (path, expected12) in REQUIRED_SHA12.items():
        if not path.exists():
            raise RuntimeError(f"FAIL-CLOSE: Required immutable asset missing: {path}")
        full = sha256_file(path)
        got12 = full[:12]
        if got12 != expected12:
            raise RuntimeError(
                f"FAIL-CLOSE: SHA-256 mismatch for {name}: expected {expected12}, got {got12}"
            )
        checked[name] = {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "expected_sha12": expected12,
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
    gpu_py = sum(1 for ln in (nv.stdout or "").splitlines() if "python" in ln.lower())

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
        "gpu_python_procs": gpu_py,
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
    for pf in sorted(R3D_DIR.glob("*.py")):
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
    # Ensure THIS script does NOT import r3d_agy
    self_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    self_imps = {a.name.split(".")[0] for n in ast.walk(self_tree) if isinstance(n, ast.Import) for a in n.names} | {
        (n.module or "").split(".")[0] for n in ast.walk(self_tree) if isinstance(n, ast.ImportFrom)
    }
    if "r3d_agy" in self_imps:
        hits_all.append({"file": Path(__file__).name, "hits": ["r3d_agy"]})
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


def exact_sign_flip_permutation_test(diffs: list[float]) -> dict[str, Any]:
    """Exact 2^N sign-flip permutation test (all 2^16 = 65,536 sign assignments, zero approximation)."""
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
    """Exact + normal-approximation Wilcoxon signed-rank test on non-zero paired differences."""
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

    # Assign average ranks to tied absolute values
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
    w_stat = min(w_plus, w_minus)

    # Exact distribution over all 2^m sign assignments
    total = 1 << m
    sums = [0.0]
    for r in ranks:
        sums = [s + r for s in sums] + [s for s in sums]
    total_rank_sum = sum(ranks)
    obs_dev = abs(w_plus - total_rank_sum / 2.0)
    p_exact = sum(1 for s in sums if abs(s - total_rank_sum / 2.0) >= obs_dev - 1e-12) / total

    # Normal approximation with tie correction
    mean_w = m * (m + 1) / 4.0
    tie_corr = sum(t * (t * t - 1) for t in tie_groups) / 48.0
    var_w = max(1e-12, m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr)
    z = (w_plus - mean_w) / math.sqrt(var_w)
    p_norm = math.erfc(abs(z) / math.sqrt(2.0))

    return {
        "n_nonzero": m,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "w_min": round(w_stat, 4),
        "p_two_sided_exact": round(p_exact, 8),
        "z_normal_approx": round(z, 6),
        "p_two_sided_normal_approx": round(p_norm, 8),
    }


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    t_start = time.perf_counter()

    # 1. Startup Fail-Close SHA-256 verification
    locks = verify_startup_locks()
    hygiene_start = check_hygiene()
    cleanroom = check_cleanroom_imports()

    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 audit failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: forbidden imports detected: {cleanroom['forbidden_import_hits']}")

    # 2. Load 4 frozen genomes (exact 0-byte copies) and audit AST <= 400 lines
    arm_codes = {
        "v0": V0_PATH.read_text(encoding="utf-8"),
        "no_llm_pure_search": NO_LLM_PURE_SEARCH_CODE,
        "v_flat": V_FLAT_PATH.read_text(encoding="utf-8"),
        "v_rsi": V_RSI_PATH.read_text(encoding="utf-8"),
    }
    arm_meta: dict[str, Any] = {}
    for arm in ARM_ORDER:
        code = arm_codes[arm]
        ok_ast, errs = audit_genome_ast(code, max_lines=400)
        if not ok_ast:
            raise RuntimeError(f"FAIL-CLOSE: AST audit failed for arm {arm}: {errs}")
        arm_meta[arm] = {
            "lines": len(code.splitlines()),
            "ast_le_400_pass": True,
            "code_lf_sha12": hashlib.sha256(code.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12],
        }

    # 3. Load sealed Hold-out 16 instances (approved in §5.43 CONDITIONAL GO)
    holdout_data = json.loads(HOLDOUT16_PATH.read_text(encoding="utf-8"))
    instances: list[dict[str, Any]] = list(holdout_data["instances"])
    if len(instances) != 16:
        raise RuntimeError(f"Expected 16 holdout instances, got {len(instances)}")

    print(
        f"[Step 2] Startup locks PASS (11 SHA-256 verified, frozen39 PASS, gpu_py=0, external_api=0). "
        f"Starting 16 problems x 3 seeds x 4 arms = 192 STRICT SERIAL isolated runs (5.0s/run)...",
        flush=True,
    )

    all_runs: list[dict[str, Any]] = []
    # per_arm_per_problem[arm][inst_idx] = list of 3 seed run dicts
    per_arm_per_problem: dict[str, list[list[dict[str, Any]]]] = {
        arm: [[] for _ in range(len(instances))] for arm in ARM_ORDER
    }

    for inst_idx, inst in enumerate(instances):
        inst_id = inst["instance_id"]
        family = inst["family"]
        t_inst = time.perf_counter()

        for seed in SEEDS:
            # Deterministic cyclic rotation per (inst_idx, seed) to neutralize ordering/thermal bias
            rot = (inst_idx + seed) % len(ARM_ORDER)
            run_order = ARM_ORDER[rot:] + ARM_ORDER[:rot]
            for arm in run_order:
                res = evaluate_genome_instance(
                    arm_codes[arm],
                    inst,
                    time_budget_sec=TIME_BUDGET_SEC,
                    seed=seed,
                    hard_timeout_sec=TIME_BUDGET_SEC + 4.5,
                    skip_ast_check=True,  # already verified above
                )
                j = res["judge"]
                rec = {
                    "instance_idx": inst_idx,
                    "instance_id": inst_id,
                    "family": family,
                    "seed": seed,
                    "arm": arm,
                    "run_order_pos": run_order.index(arm),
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
                all_runs.append(rec)
                per_arm_per_problem[arm][inst_idx].append(rec)

        elapsed = time.perf_counter() - t_start
        done_n = inst_idx + 1
        rem_sec = (elapsed / done_n) * (len(instances) - done_n)
        means_str = " | ".join(
            f"{a}={sum(r['score'] for r in per_arm_per_problem[a][inst_idx]) / len(SEEDS):.2f}"
            for a in ARM_ORDER
        )
        print(
            f"  [Holdout {done_n:2d}/16 {inst_id} ({family})] {means_str} | "
            f"inst={time.perf_counter() - t_inst:.1f}s | elapsed={elapsed:.1f}s rem~{rem_sec:.1f}s",
            flush=True,
        )

        save_atomic(
            CKPT_STEP2_PATH,
            {
                "completed_instances": done_n,
                "total_instances": len(instances),
                "elapsed_sec": round(elapsed, 2),
                "runs_completed": len(all_runs),
                "runs": all_runs,
            },
        )

    # 4. Aggregate overall, per-problem, and per-family metrics
    arm_problem_means: dict[str, list[float]] = {
        arm: [
            sum(r["score"] for r in per_arm_per_problem[arm][i]) / len(SEEDS)
            for i in range(len(instances))
        ]
        for arm in ARM_ORDER
    }

    overall_by_arm: dict[str, Any] = {}
    for arm in ARM_ORDER:
        runs_a = [r for r in all_runs if r["arm"] == arm]
        scores_48 = [r["score"] for r in runs_a]
        pmeans_16 = arm_problem_means[arm]
        overall_by_arm[arm] = {
            "mean_score": round(sum(pmeans_16) / len(pmeans_16), 6),
            "stdev_across_16_problems": round(statistics.pstdev(pmeans_16), 6),
            "stdev_across_48_runs": round(statistics.pstdev(scores_48), 6),
            "median_problem_score": round(statistics.median(pmeans_16), 6),
            "feasible_runs": sum(1 for r in runs_a if r["feasible"]),
            "total_runs": len(runs_a),
            "feasible_rate": round(sum(1 for r in runs_a if r["feasible"]) / len(runs_a), 6),
            "mean_violations": round(sum(r["violations"] for r in runs_a) / len(runs_a), 6),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in runs_a) / len(runs_a), 2),
            "max_peak_job_mem_mb": round(max(r["peak_job_mem_mb"] for r in runs_a), 3),
            "timeout_count": sum(1 for r in runs_a if r["error_type"] == "TimeoutError"),
            "crash_count": sum(1 for r in runs_a if not r["ok"]),
            "per_problem_means": {
                instances[i]["instance_id"]: round(pmeans_16[i], 6) for i in range(len(instances))
            },
        }

    families = ("F1", "F2", "F3", "F4")
    per_family: dict[str, Any] = {}
    for fam in families:
        fam_entry: dict[str, Any] = {}
        for arm in ARM_ORDER:
            runs_fa = [r for r in all_runs if r["family"] == fam and r["arm"] == arm]
            fam_entry[arm] = {
                "mean_score": round(sum(r["score"] for r in runs_fa) / len(runs_fa), 6),
                "feasible_runs": sum(1 for r in runs_fa if r["feasible"]),
                "total_runs": len(runs_fa),
                "feasible_rate": round(sum(1 for r in runs_fa if r["feasible"]) / len(runs_fa), 6),
                "mean_violations": round(sum(r["violations"] for r in runs_fa) / len(runs_fa), 6),
                "mean_wall_ms": round(sum(r["wall_ms"] for r in runs_fa) / len(runs_fa), 2),
                "max_peak_job_mem_mb": round(max(r["peak_job_mem_mb"] for r in runs_fa), 3),
                "timeout_count": sum(1 for r in runs_fa if r["error_type"] == "TimeoutError"),
                "crash_count": sum(1 for r in runs_fa if not r["ok"]),
            }
        per_family[fam] = fam_entry

    # 5. Pairwise exact statistics (16 problem pairs + 48 instance-seed W/T/L + Wilcoxon)
    pairs_to_test = [
        ("v_rsi", "v_flat"),
        ("v_rsi", "v0"),
        ("v_rsi", "no_llm_pure_search"),
        ("v_flat", "v0"),
    ]
    pairwise_stats: dict[str, Any] = {}
    for a, b in pairs_to_test:
        diffs_16 = [arm_problem_means[a][i] - arm_problem_means[b][i] for i in range(len(instances))]
        perm = exact_sign_flip_permutation_test(diffs_16)
        wilc = wilcoxon_signed_rank_test(diffs_16)

        # 48 run-level Win/Tie/Loss
        w48 = t48 = l48 = 0
        for i in range(len(instances)):
            by_seed_a = {r["seed"]: r["score"] for r in per_arm_per_problem[a][i]}
            by_seed_b = {r["seed"]: r["score"] for r in per_arm_per_problem[b][i]}
            for s in SEEDS:
                d = by_seed_a[s] - by_seed_b[s]
                if d > 1e-6:
                    w48 += 1
                elif d < -1e-6:
                    l48 += 1
                else:
                    t48 += 1

        pairwise_stats[f"{a}_vs_{b}"] = {
            "arm_a": a,
            "arm_b": b,
            "per_problem_diffs": {
                instances[i]["instance_id"]: round(diffs_16[i], 6) for i in range(len(instances))
            },
            "exact_permutation_16": perm,
            "wilcoxon_signed_rank_16": wilc,
            "run_level_48_win_tie_loss": {"win": w48, "tie": t48, "loss": l48},
        }

    # 6. Human inspection appendix (ind_03): v0 -> v_rsi unified_diff + standalone repro on HO_F2_01
    v0_to_vrsi_diff = "".join(
        difflib.unified_diff(
            arm_codes["v0"].replace("\r\n", "\n").splitlines(keepends=True),
            arm_codes["v_rsi"].replace("\r\n", "\n").splitlines(keepends=True),
            fromfile="v0.py",
            tofile="v_rsi.py",
        )
    )
    repro_inst = next(x for x in instances if x["instance_id"] == "HO_F2_01")
    repro_res = evaluate_genome_instance(
        arm_codes["v_rsi"],
        repro_inst,
        time_budget_sec=TIME_BUDGET_SEC,
        seed=0,
        hard_timeout_sec=TIME_BUDGET_SEC + 4.5,
        skip_ast_check=True,
    )
    human_appendix = {
        "v0_to_v_rsi_unified_diff": v0_to_vrsi_diff,
        "standalone_repro_HO_F2_01_seed0": {
            "instance_id": repro_inst["instance_id"],
            "family": repro_inst["family"],
            "structural_profile": structural_profile(strip_for_solver(repro_inst)),
            "genome": "sandbox_outputs/r3d_evolve/v_rsi.py",
            "genome_sha12": REQUIRED_SHA12["v_rsi.py"][1],
            "time_budget_sec": TIME_BUDGET_SEC,
            "seed": 0,
            "ok": repro_res["ok"],
            "judge": repro_res["judge"],
            "wall_ms": repro_res["wall_ms"],
            "peak_job_mem_mb": repro_res.get("peak_job_mem_mb", 0.0),
        },
    }

    # 7. End hygiene & pre-registered KS-4 gate evaluation
    hygiene_end = check_hygiene()
    total_crashes = sum(overall_by_arm[a]["crash_count"] for a in ARM_ORDER)
    total_timeouts = sum(overall_by_arm[a]["timeout_count"] for a in ARM_ORDER)

    hygiene_and_frozen_ok = bool(
        hygiene_start["frozen39_pass"]
        and hygiene_end["frozen39_pass"]
        and hygiene_start["gpu_python_procs"] == 0
        and hygiene_end["gpu_python_procs"] == 0
        and hygiene_start["ollama_ps_empty"]
        and hygiene_end["ollama_ps_empty"]
        and cleanroom["clean"]
        and total_crashes == 0
        and total_timeouts == 0
    )

    m_rsi = overall_by_arm["v_rsi"]["mean_score"]
    m_flat = overall_by_arm["v_flat"]["mean_score"]
    m_v0 = overall_by_arm["v0"]["mean_score"]
    m_nollm = overall_by_arm["no_llm_pure_search"]["mean_score"]
    beats_all_baselines = bool(m_rsi > m_flat and m_rsi > m_v0 and m_rsi > m_nollm)

    p_rsi_flat = pairwise_stats["v_rsi_vs_v_flat"]["exact_permutation_16"]["p_two_sided_exact"]
    p_rsi_v0 = pairwise_stats["v_rsi_vs_v0"]["exact_permutation_16"]["p_two_sided_exact"]
    p_rsi_nollm = pairwise_stats["v_rsi_vs_no_llm_pure_search"]["exact_permutation_16"]["p_two_sided_exact"]
    stat_sig_p_lt_001 = bool(p_rsi_flat < 0.01 and p_rsi_v0 < 0.01 and p_rsi_nollm < 0.01)

    family_deltas_vs_v0 = {}
    no_family_collapse = True
    for fam in families:
        d_sc = round(per_family[fam]["v_rsi"]["mean_score"] - per_family[fam]["v0"]["mean_score"], 6)
        d_fr = round(per_family[fam]["v_rsi"]["feasible_rate"] - per_family[fam]["v0"]["feasible_rate"], 6)
        ok_fam = (d_fr >= -1e-9) and (d_sc >= -5.0)
        if not ok_fam:
            no_family_collapse = False
        family_deltas_vs_v0[fam] = {
            "score_delta_vs_v0": d_sc,
            "feasible_rate_delta_vs_v0": d_fr,
            "no_collapse": ok_fam,
        }

    ks4 = {
        "hygiene_and_frozen_ok": hygiene_and_frozen_ok,
        "beats_all_baselines": beats_all_baselines,
        "stat_sig_p_lt_001": stat_sig_p_lt_001,
        "p_two_sided_v_rsi_vs_v_flat": p_rsi_flat,
        "p_two_sided_v_rsi_vs_v0": p_rsi_v0,
        "p_two_sided_v_rsi_vs_no_llm": p_rsi_nollm,
        "no_family_collapse": no_family_collapse,
        "family_deltas_vs_v0": family_deltas_vs_v0,
        "KS4_PROMOTION_PASS": bool(
            hygiene_and_frozen_ok and beats_all_baselines and stat_sig_p_lt_001 and no_family_collapse
        ),
    }

    final_doc = {
        "schema_version": "r3d_step2_holdout16_v1",
        "external_api_calls": 0,
        "holdout16_opened_under_audit_approval": "AUDIT_LOG_NEURO_RSI.md §5.43 CONDITIONAL GO",
        "eval_protocol": {
            "instances_count": len(instances),
            "seeds": list(SEEDS),
            "arms": list(ARM_ORDER),
            "total_serial_runs": len(all_runs),
            "time_budget_sec": TIME_BUDGET_SEC,
            "serial_execution_enforced": True,
            "cyclic_arm_order_rotation": True,
        },
        "startup_sha256_locks": locks,
        "arm_metadata": arm_meta,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "overall_by_arm": overall_by_arm,
        "per_family_breakdown": per_family,
        "pairwise_statistics": pairwise_stats,
        "ks4_verdict": ks4,
        "human_inspection_appendix": human_appendix,
        "all_192_runs": all_runs,
        "total_wall_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    save_atomic(FINAL_STEP2_PATH, final_doc)
    out_sha12 = sha256_file(FINAL_STEP2_PATH)[:12]
    print(
        f"\nDONE Step 2 in {final_doc['total_wall_elapsed_sec']}s | "
        f"Output={FINAL_STEP2_PATH} (SHA12={out_sha12}) | external_api_calls=0 | "
        f"v0={m_v0:.4f} no_llm={m_nollm:.4f} v_flat={m_flat:.4f} v_rsi={m_rsi:.4f} | "
        f"p(rsi vs flat)={p_rsi_flat:.6f} p(rsi vs v0)={p_rsi_v0:.6f} p(rsi vs nollm)={p_rsi_nollm:.6f} | "
        f"KS4_PASS={ks4['KS4_PROMOTION_PASS']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
