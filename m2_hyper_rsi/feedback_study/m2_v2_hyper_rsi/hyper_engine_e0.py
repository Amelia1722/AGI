"""Phase M2 v2: Fair Minimal 0-API Baseline Engine E_0 (`hyper_engine_e0.py`).

Pure stdlib, zero domain vocabulary, zero hardcoded absolute-threshold if-guards.
Uses only uniform random single-parent selection from top-K archive + mutate.
Deterministic tie-breaking via (-ast_stmts, candidate_id) without wall_ms jitter.
"""
from __future__ import annotations

import random
from typing import Any

from contracts import EngineOutput, FeedbackPacket


def run_engine(env_api: Any, budget: int, seed: int) -> EngineOutput:
    rng = random.Random(int(seed))
    top_k = 4
    init_ids = env_api.get_initial_pool()
    archive: dict[str, FeedbackPacket] = {}
    ops_used: list[str] = []

    for cid in init_ids:
        if env_api.budget_remaining <= 0:
            break
        pkt = env_api.evaluate(cid)
        archive[cid] = pkt

    step = 0
    while env_api.budget_remaining > 0 and archive:
        ranked = sorted(archive.values(), key=lambda p: (p.score_mean, -p.ast_stmts, p.candidate_id), reverse=True)
        pool = ranked[: min(top_k, len(ranked))]
        parent = rng.choice(pool)
        child_id = env_api.apply_operator(
            [parent.candidate_id],
            "mutate",
            {"seed": rng.randrange(10**9), "step": step},
        )
        ops_used.append("mutate")
        pkt = env_api.evaluate(child_id)
        archive[child_id] = pkt
        env_api.log_archive(
            {
                "step": step,
                "op": "mutate",
                "parent": parent.candidate_id,
                "child": child_id,
                "score_mean": pkt.score_mean,
            }
        )
        step += 1

    final_ranked = sorted(archive.values(), key=lambda p: (p.score_mean, -p.ast_stmts, p.candidate_id), reverse=True)
    best = final_ranked[0]
    snapshot_ids = tuple(p.candidate_id for p in final_ranked[:top_k])
    return EngineOutput(
        best_candidate_id=best.candidate_id,
        ensemble_weights={best.candidate_id: 1.0},
        archive_snapshot_ids=snapshot_ids,
        graph_trace={
            "engine": "E_0",
            "steps": step,
            "ops_used": sorted(set(ops_used)),
            "op_counts": {"mutate": len(ops_used)},
            "dynamic_branches_fired": ["static_mutate_only"],
            "qd_niches_active": False,
        },
    )
