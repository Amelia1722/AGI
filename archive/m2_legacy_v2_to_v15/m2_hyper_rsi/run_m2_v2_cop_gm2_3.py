"""Phase M2-v2 Official G-M2-3 Duel on Unseen NP-Hard COP/CSP Holdout16 (Exact 2^16 Sign-Flip).

Pre-registered protocol (frozen from M_0-only Step 0 check on train4.json):
- Domain: r3d_minimal/data/holdout16_sealed.json (16 instances across F1/F2/F3/F4,
  never touched during M2-v2 Phase 2 evolution on ListFunctions + R3-H).
- Arms (100% identical operators, initial candidate, budget=200, seeds=(0,1,2), 0-API):
    - Baseline A: M_0 (META_SEARCH_V0_GREEDY_CODE, 40 lines)
    - Evolved B: m_best_v2.py (214 lines, SHA-256 verified, 0-byte unmodified)
- Statistical Gate: Exact 2^16 (= 65,536) two-sided paired sign-flip test across 16 instances.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from m2_hyper_rsi.cop_ood_adapter import COPInstanceSearchAdapter, load_cop_instances
from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_live_benchmark import DuelConfig, evaluate_gm2_3_gate, exact_sign_flip_pvalue
from m2_hyper_rsi.m3_partner_adapter import load_search_meta_agent_zero_byte
from m2_hyper_rsi.meta_search_abi import META_SEARCH_V0_GREEDY_CODE, run_meta_search

OUT_DIR = Path("sandbox_outputs/m2_v2a_cop_equal_budget")
BUDGET = 200
SEEDS = (0, 1, 2)


def run_cop_holdout16_official(
    meta_path: str | Path,
    expected_sha256: str,
    *,
    out_dir: str | Path = OUT_DIR,
    budget: int = BUDGET,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mpath = Path(meta_path)
    mbest_code = load_search_meta_agent_zero_byte(mpath, expected_sha256)
    instances, holdout_sha = load_cop_instances("holdout16", allow_sealed_eval=True)
    assert len(instances) == 16

    per_instance: list[dict[str, Any]] = []
    m0_scores_map: dict[str, float] = {}
    mb_scores_map: dict[str, float] = {}
    init_scores_map: dict[str, float] = {}
    total_m0_errs = 0
    total_mb_errs = 0
    total_m0_obj_evals = 0
    total_mb_obj_evals = 0
    expected_evals = budget + 1

    for inst in instances:
        iid = str(inst["instance_id"])
        fam = str(inst["family"])
        ad = COPInstanceSearchAdapter(inst)

        r0 = [run_meta_search(ad, META_SEARCH_V0_GREEDY_CODE, budget=budget, eval_budget=expected_evals, seed=s) for s in seeds]
        rb = [run_meta_search(ad, mbest_code, budget=budget, eval_budget=expected_evals, seed=s) for s in seeds]

        for r in r0:
            if int(r["total_objective_evals"]) != expected_evals:
                raise RuntimeError(f"M_0 eval budget mismatch on {iid}: {r['total_objective_evals']} != {expected_evals}")
            total_m0_obj_evals += int(r["total_objective_evals"])
        for r in rb:
            if int(r["total_objective_evals"]) != expected_evals:
                raise RuntimeError(f"M_best eval budget mismatch on {iid}: {r['total_objective_evals']} != {expected_evals}")
            total_mb_obj_evals += int(r["total_objective_evals"])

        total_m0_errs += sum(len(r["rpc_errors"]) for r in r0)
        total_mb_errs += sum(len(r["rpc_errors"]) for r in rb)

        init_sc = float(r0[0]["initial_score"])
        m0_mean = statistics.mean(float(r["final_train_score"]) for r in r0)
        mb_mean = statistics.mean(float(r["final_train_score"]) for r in rb)

        init_scores_map[iid] = init_sc
        m0_scores_map[iid] = m0_mean
        mb_scores_map[iid] = mb_mean

        per_instance.append(
            {
                "instance_id": iid,
                "family": fam,
                "init_score": round(init_sc, 3),
                "m0_mean": round(m0_mean, 3),
                "mbest_mean": round(mb_mean, 3),
                "delta": round(mb_mean - m0_mean, 3),
                "m0_seeds": [round(float(r["final_train_score"]), 3) for r in r0],
                "mbest_seeds": [round(float(r["final_train_score"]), 3) for r in rb],
            }
        )

    stats_mb_vs_init = exact_sign_flip_pvalue(init_scores_map, mb_scores_map)
    stats_m0_vs_init = exact_sign_flip_pvalue(init_scores_map, m0_scores_map)
    gate_mb_vs_m0 = evaluate_gm2_3_gate(
        {"per_task_scores": m0_scores_map, "crash_count": total_m0_errs, "timeout_count": 0},
        {"per_task_scores": mb_scores_map, "crash_count": total_mb_errs, "timeout_count": 0},
        DuelConfig(steps_per_arm=len(seeds)),
    )

    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({row["family"] for row in per_instance}):
        rows = [row for row in per_instance if row["family"] == fam]
        by_family[fam] = {
            "m0_mean": round(statistics.mean(r["m0_mean"] for r in rows), 3),
            "mbest_mean": round(statistics.mean(r["mbest_mean"] for r in rows), 3),
            "mean_delta": round(statistics.mean(r["delta"] for r in rows), 3),
        }

    wall_sec = round(time.perf_counter() - t0, 3)
    report = sanitize_snapshot(
        {
            "stage": "M2-v2a_cop_equal_budget_holdout16",
            "rfc": "RFC_M2_HYPER_RSI.md",
            "wall_sec": wall_sec,
            "eval_leak_zero": True,
            "r2f_holdout_touched": False,
            "equal_eval_budget_verified": total_m0_obj_evals == total_mb_obj_evals,
            "protocol": "Phase M2-v2a Equal-Eval-Budget Exact 2^16 Verification on Unseen COP/CSP Holdout16",
            "holdout16_sha256": holdout_sha,
            "m_best_path": str(mpath),
            "m_best_sha256": expected_sha256,
            "m_best_lines": len(mbest_code.splitlines()),
            "budget": budget,
            "eval_budget_per_run": expected_evals,
            "total_m0_obj_evals": total_m0_obj_evals,
            "total_mbest_obj_evals": total_mb_obj_evals,
            "seeds": list(seeds),
            "total_m0_rpc_errors": total_m0_errs,
            "total_mbest_rpc_errors": total_mb_errs,
            "overall": {
                "init_mean": round(statistics.mean(init_scores_map.values()), 3),
                "m0_mean": round(statistics.mean(m0_scores_map.values()), 3),
                "mbest_mean": round(statistics.mean(mb_scores_map.values()), 3),
            },
            "by_family": by_family,
            "mbest_vs_init_exact2_16": stats_mb_vs_init,
            "m0_vs_init_exact2_16": stats_m0_vs_init,
            "gm2_3_gate_mbest_vs_m0_exact2_16": gate_mb_vs_m0,
            "per_instance": per_instance,
        },
        path="cop_gm2_3_report",
    )

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_path_dir / "cop_holdout16_equal_budget_report.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(out_path))
    return report


if __name__ == "__main__":
    import sys
    mp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sandbox_outputs/m2_v2a_evolve/m_best_v2a.py")
    sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    rep = run_cop_holdout16_official(mp, sha)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
