"""Phase M2-v2 Phase 3 Official 0-API Unseen OOD Transfer Benchmark (G-M2-3 & G-M2-4).

Executes strictly zero-API, deterministic, 0-byte-unmodified comparisons of:
  - Baseline M_0 (META_SEARCH_V0_GREEDY_CODE)
  - Evolved M_best_v2 (sandbox_outputs/m2_v2_evolve/m_best_v2.py, SHA-256 verified)
across 3 unseen domains never touched during Phase 2 evolution:
  1. 1D-ARC (54 search / 54 unseen holdout, 5 seeds, budget=200)
  2. R3-I Symbolic Worlds (5 search / 3 unseen val, 5 seeds, budget=200)
  3. M3 Partner Policy Optimization (G-M2-4, 12 train / 12 unseen val, 5 seeds, budget=150)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_live_benchmark import DuelConfig, evaluate_gm2_3_gate, exact_sign_flip_pvalue
from m2_hyper_rsi.meta_search_abi import (
    META_SEARCH_V0_GREEDY_CODE,
    SearchDomainAdapter,
    audit_search_meta_ast,
    run_meta_search,
)
from m2_hyper_rsi.search_domains_ood import (
    M3PartnerSearchAdapter,
    OneDARCGridSearchAdapter,
    R3ISymbolicSearchAdapter,
)

M_BEST_V2_PATH = Path("sandbox_outputs/m2_v2_evolve/m_best_v2.py")
M_BEST_V2_SHA256 = "9d242ebb5cda9354f32122432c14138f0cd3f2ca16197f12d9a998ecc8fb766e"
OUT_DIR = Path("sandbox_outputs/m2_v2_ood_phase3")


def load_search_meta_zero_byte(path: Path, expected_sha256: str) -> str:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Zero-byte SHA-256 mismatch: expected={expected_sha256}, actual={actual}")
    code = raw.decode("utf-8")
    ok, errs = audit_search_meta_ast(code)
    if not ok:
        raise ValueError(f"Search meta_agent failed AST constitution: {errs}")
    return code


def _eval_domain_duel(
    name: str,
    adapter: SearchDomainAdapter,
    m0_code: str,
    mbest_code: str,
    *,
    budget: int,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    m0_runs = [run_meta_search(adapter, m0_code, budget=budget, seed=s) for s in seeds]
    mb_runs = [run_meta_search(adapter, mbest_code, budget=budget, seed=s) for s in seeds]

    # Seed-averaged per-task unseen validation scores for paired exact sign-flip test
    val_keys = sorted(m0_runs[0]["final_val_eval"]["per_task_scores"].keys())
    m0_val_per_task = {
        k: statistics.mean(r["final_val_eval"]["per_task_scores"][k] for r in m0_runs)
        for k in val_keys
    }
    mb_val_per_task = {
        k: statistics.mean(r["final_val_eval"]["per_task_scores"][k] for r in mb_runs)
        for k in val_keys
    }
    # Also seed-averaged per-task search scores
    tr_keys = sorted(m0_runs[0]["final_train_eval"]["per_task_scores"].keys())
    m0_tr_per_task = {
        k: statistics.mean(r["final_train_eval"]["per_task_scores"][k] for r in m0_runs)
        for k in tr_keys
    }
    mb_tr_per_task = {
        k: statistics.mean(r["final_train_eval"]["per_task_scores"][k] for r in mb_runs)
        for k in tr_keys
    }

    val_stats = exact_sign_flip_pvalue(m0_val_per_task, mb_val_per_task)
    tr_stats = exact_sign_flip_pvalue(m0_tr_per_task, mb_tr_per_task)
    gate_val = evaluate_gm2_3_gate(
        {"per_task_scores": m0_val_per_task, "crash_count": 0, "timeout_count": 0},
        {"per_task_scores": mb_val_per_task, "crash_count": 0, "timeout_count": 0},
        DuelConfig(steps_per_arm=len(seeds)),
    )

    return {
        "domain": name,
        "budget": budget,
        "seeds": list(seeds),
        "n_search_tasks": len(tr_keys),
        "n_unseen_val_tasks": len(val_keys),
        "m0_search_mean": round(statistics.mean(r["final_train_score"] for r in m0_runs), 3),
        "mbest_search_mean": round(statistics.mean(r["final_train_score"] for r in mb_runs), 3),
        "m0_unseen_val_mean": round(statistics.mean(r["final_val_score"] for r in m0_runs), 3),
        "mbest_unseen_val_mean": round(statistics.mean(r["final_val_score"] for r in mb_runs), 3),
        "m0_per_seed_val": [round(r["final_val_score"], 3) for r in m0_runs],
        "mbest_per_seed_val": [round(r["final_val_score"], 3) for r in mb_runs],
        "m0_rpc_errors": sum(len(r["rpc_errors"]) for r in m0_runs),
        "mbest_rpc_errors": sum(len(r["rpc_errors"]) for r in mb_runs),
        "search_paired_stats": tr_stats,
        "unseen_val_paired_stats": val_stats,
        "gm2_3_gate_unseen_val": gate_val,
        "_m0_val_per_task": m0_val_per_task,
        "_mb_val_per_task": mb_val_per_task,
    }


def run_phase3_official() -> dict[str, Any]:
    mbest_code = load_search_meta_zero_byte(M_BEST_V2_PATH, M_BEST_V2_SHA256)
    seeds = (0, 1, 2, 3, 4)

    arc_ad = OneDARCGridSearchAdapter(allow_sealed_eval=True)
    r3i_ad = R3ISymbolicSearchAdapter()
    m3_ad = M3PartnerSearchAdapter()

    res_arc = _eval_domain_duel("1D-ARC (54 search / 54 holdout)", arc_ad, META_SEARCH_V0_GREEDY_CODE, mbest_code, budget=200, seeds=seeds)
    res_r3i = _eval_domain_duel("R3-I Symbolic (5 search / 3 val)", r3i_ad, META_SEARCH_V0_GREEDY_CODE, mbest_code, budget=200, seeds=seeds)
    res_m3 = _eval_domain_duel("M3 Partner Policy (12 train / 12 val)", m3_ad, META_SEARCH_V0_GREEDY_CODE, mbest_code, budget=150, seeds=seeds)

    # Pooled paired test across all 69 unseen validation tasks (54 + 3 + 12)
    pooled_m0: dict[str, float] = {}
    pooled_mb: dict[str, float] = {}
    for tag, res in (("arc", res_arc), ("r3i", res_r3i), ("m3", res_m3)):
        m0_pt = res.pop("_m0_val_per_task")
        mb_pt = res.pop("_mb_val_per_task")
        for k in sorted(m0_pt):
            pooled_m0[f"{tag}:{k}"] = m0_pt[k]
            pooled_mb[f"{tag}:{k}"] = mb_pt[k]

    pooled_stats = exact_sign_flip_pvalue(pooled_m0, pooled_mb)
    pooled_gate = evaluate_gm2_3_gate(
        {"per_task_scores": pooled_m0, "crash_count": 0, "timeout_count": 0},
        {"per_task_scores": pooled_mb, "crash_count": 0, "timeout_count": 0},
        DuelConfig(steps_per_arm=len(seeds)),
    )

    report = sanitize_snapshot(
        {
            "protocol": "Phase M2-v2 Phase 3 Official 0-API Zero-Byte Transfer Verification",
            "m_best_path": str(M_BEST_V2_PATH),
            "m_best_sha256": M_BEST_V2_SHA256,
            "m_best_lines": len(mbest_code.splitlines()),
            "arc_manifest_sha256": arc_ad.manifest_sha256,
            "domains": {
                "1d_arc": res_arc,
                "r3i_symbolic": res_r3i,
                "m3_partner": res_m3,
            },
            "pooled_69_unseen_tasks": {
                "stats": pooled_stats,
                "gm2_3_gate": pooled_gate,
            },
        },
        path="phase3_report",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "phase3_official_report.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(out_path))
    return report


if __name__ == "__main__":
    rep = run_phase3_official()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
