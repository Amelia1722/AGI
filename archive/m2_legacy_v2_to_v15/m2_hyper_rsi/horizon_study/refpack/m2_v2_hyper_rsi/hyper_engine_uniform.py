"""Phase M2 v2: 0-API Strong Uniform All-Operator Baseline E_uniform (`hyper_engine_uniform.py`).

Pure stdlib, zero domain vocabulary, zero hardcoded absolute-threshold if-guards.
Unlocks all 4 operators (mutate / crossover / simplify / counterexample_patch) uniformly (25% each)
plus periodic verify_formal calls, without dynamic feedback branching, UCB, or MAP-Elites.
Deterministic tie-breaking via (-ast_stmts, candidate_id) without wall_ms jitter.
"""
from __future__ import annotations

import random
from typing import Any

from contracts import EngineOutput, FeedbackPacket


def run_engine(env_api: Any, budget: int, seed: int) -> EngineOutput:
    rng = random.Random(int(seed))
    top_k = 6
    op_choices = ("mutate", "crossover", "simplify", "counterexample_patch")
    init_ids = env_api.get_initial_pool()
    archive: dict[str, FeedbackPacket] = {}
    op_counts: dict[str, int] = {op: 0 for op in op_choices}
    formal_calls = 0

    for cid in init_ids:
        if env_api.budget_remaining <= 0:
            break
        pkt = env_api.evaluate(cid)
        archive[cid] = pkt

    step = 0
    while env_api.budget_remaining > 0 and archive:
        ranked = sorted(archive.values(), key=lambda p: (p.score_mean, -p.ast_stmts, p.candidate_id), reverse=True)
        pool = ranked[: min(top_k, len(ranked))]
        op_kind = rng.choice(op_choices)

        if op_kind == "crossover" and len(pool) >= 2:
            p1, p2 = rng.sample(pool, 2)
            parents = [p1.candidate_id, p2.candidate_id]
            weakest_task = min(p1.score_per_task, key=p1.score_per_task.get) if p1.score_per_task else ""
        else:
            if op_kind == "crossover":
                op_kind = "mutate"
            p1 = rng.choice(pool)
            parents = [p1.candidate_id]
            weakest_task = min(p1.score_per_task, key=p1.score_per_task.get) if p1.score_per_task else ""

        params = {
            "seed": rng.randrange(10**9),
            "step": step,
            "weakest_task_id": weakest_task,
        }
        child_id = env_api.apply_operator(parents, op_kind, params)
        op_counts[op_kind] += 1

        if step % 4 == 0:
            _ = env_api.verify_formal(child_id)
            formal_calls += 1

        pkt = env_api.evaluate(child_id)
        archive[child_id] = pkt
        env_api.log_archive(
            {
                "step": step,
                "op": op_kind,
                "parents": parents,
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
            "engine": "E_uniform",
            "steps": step,
            "ops_used": [k for k, v in op_counts.items() if v > 0],
            "op_counts": op_counts,
            "formal_calls": formal_calls,
            "dynamic_branches_fired": ["static_uniform_ops"],
            "qd_niches_active": False,
        },
    )
