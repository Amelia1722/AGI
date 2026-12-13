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

import json
import os
from pathlib import Path
import statistics
from typing import Any

from m2_hyper_rsi.cop_ood_adapter import COPInstanceSearchAdapter, load_cop_instances
from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_live_benchmark import DuelConfig, evaluate_gm2_3_gate, exact_sign_flip_pvalue
from m2_hyper_rsi.meta_search_abi import META_SEARCH_V0_GREEDY_CODE, run_meta_search
from m2_hyper_rsi.run_m2_v2_phase3_ood import (
    M_BEST_V2_PATH,
    M_BEST_V2_SHA256,
    load_search_meta_zero_byte,
)

OUT_DIR = Path("sandbox_outputs/m2_v2_cop_gm2_3")
BUDGET = 200
SEEDS = (0, 1, 2)


def run_cop_holdout16_official() -> dict[str, Any]:
    mbest_code = load_search_meta_zero_byte(M_BEST_V2_PATH, M_BEST_V2_SHA256)
    instances, holdout_sha = load_cop_instances("holdout16", allow_sealed_eval=True)
    assert len(instances) == 16

    per_instance: list[dict[str, Any]] = []
    m0_scores_map: dict[str, float] = {}
    mb_scores_map: dict[str, float] = {}
    init_scores_map: dict[str, float] = {}
    total_m0_errs = 0
    total_mb_errs = 0

    for inst in instances:
        iid = str(inst["instance_id"])
        fam = str(inst["family"])
        ad = COPInstanceSearchAdapter(inst)

        r0 = [run_meta_search(ad, META_SEARCH_V0_GREEDY_CODE, budget=BUDGET, seed=s) for s in SEEDS]
        rb = [run_meta_search(ad, mbest_code, budget=BUDGET, seed=s) for s in SEEDS]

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
        DuelConfig(steps_per_arm=len(SEEDS)),
    )

    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({row["family"] for row in per_instance}):
        rows = [row for row in per_instance if row["family"] == fam]
        by_family[fam] = {
            "m0_mean": round(statistics.mean(r["m0_mean"] for r in rows), 3),
            "mbest_mean": round(statistics.mean(r["mbest_mean"] for r in rows), 3),
            "mean_delta": round(statistics.mean(r["delta"] for r in rows), 3),
        }

    report = sanitize_snapshot(
        {
            "protocol": "Phase M2-v2 Official G-M2-3 Exact 2^16 Verification on Unseen COP/CSP Holdout16",
            "holdout16_sha256": holdout_sha,
            "m_best_path": str(M_BEST_V2_PATH),
            "m_best_sha256": M_BEST_V2_SHA256,
            "m_best_lines": len(mbest_code.splitlines()),
            "budget": BUDGET,
            "seeds": list(SEEDS),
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

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "cop_holdout16_official_report.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(out_path))
    return report


if __name__ == "__main__":
    rep = run_cop_holdout16_official()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
