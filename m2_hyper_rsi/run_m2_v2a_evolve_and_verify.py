"""Phase M2-v2a: Strictly Equal-Eval-Budget 2nd-Order Meta-Evolution & Official Verification.

1. Evolves executable 0-API meta_agent (M_0 -> M_best_v2a) on existing frozen Train domains
   (ListFunctions Train64 + R3-H Train8; zero synthetic puzzles, zero Hold-out contact).
2. Verifies exact equal objective-evaluation accounting (total_objective_evals == budget + 1)
   on COP train4 Step 0 and executes 1-shot equal-budget Holdout16 exact 2^16 duel.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
from typing import Any

from m2_hyper_rsi.cop_ood_adapter import COPInstanceSearchAdapter, load_cop_instances
from m2_hyper_rsi.meta_search_abi import META_SEARCH_V0_GREEDY_CODE, run_meta_search
from m2_hyper_rsi.meta_search_evolver import SearchMetaEvolverConfig, evolve_search_meta_agent
from m2_hyper_rsi.run_m2_v2_cop_gm2_3 import run_cop_holdout16_official
from m2_hyper_rsi.search_domains_train import (
    ListFunctionsDSLSearchAdapter,
    R3HCausalModelSearchAdapter,
)

EVOLVE_DIR = Path("sandbox_outputs/m2_v2a_evolve")
COP_OUT_DIR = Path("sandbox_outputs/m2_v2a_cop_equal_budget")

# Strictly scale-invariant, zero-domain-vocab meta-search candidate proposals
_CANDIDATE_1 = r'''"""M2-v2a Candidate 1: Scale-invariant Discounted-UCB + Pareto stepping stones + exact-tie parsimony."""
from __future__ import annotations

import math


def _task_scores(ev: dict) -> dict[str, float]:
    raw = (ev or {}).get("per_task_scores") or {}
    return {str(k): float(v) for k, v in raw.items()}


def _worst_q(tmap: dict[str, float]) -> float:
    if not tmap:
        return 0.0
    vals = sorted(tmap.values())
    k = max(1, len(vals) // 4)
    return sum(vals[:k]) / float(k)


def init_state(domain_meta: dict, budget: int) -> dict:
    ops = list(domain_meta.get("operator_ids") or ["op_0"])
    can_x = bool(domain_meta.get("supports_crossover", False))
    arms = ops + (["crossover"] if can_x else [])
    return {
        "ops": ops,
        "arms": arms,
        "can_x": can_x,
        "budget": int(budget),
        "step": 0,
        "stagnation": 0,
        "arm_n": {a: 0.0 for a in arms},
        "arm_r": {a: 0.0 for a in arms},
        "arm_raw_n": {a: 0 for a in arms},
        "gain_ema": 1.0,
        "task_best": {},
        "tried_pairs": [],
    }


def _pick_partner(parent: dict, archive: list[dict], tried_pairs: list[str]) -> str | None:
    p_tasks = _task_scores(parent.get("eval") or {})
    if not p_tasks:
        return None
    tried = set(tried_pairs[-40:])
    best_id = None
    best_gain = 1e-6
    for item in archive:
        if item["id"] == parent["id"]:
            continue
        key = f"{parent['id']}+{item['id']}"
        if key in tried:
            continue
        it_tasks = _task_scores(item.get("eval") or {})
        gain = sum(max(0.0, it_tasks.get(t, -1e9) - p_tasks[t]) for t in p_tasks)
        if gain > best_gain:
            best_gain = gain
            best_id = str(item["id"])
    return best_id


def propose_step(state: dict, archive: list[dict], history: list[dict], budget_left: int) -> dict:
    ops = state.get("ops") or ["op_0"]
    arms = state.get("arms") or ops
    step = int(state.get("step") or 0)
    budget = max(1, int(state.get("budget") or 1))
    progress = float(step) / float(budget)
    stagnation = int(state.get("stagnation") or 0)
    arm_n = state.get("arm_n") or {}
    arm_r = state.get("arm_r") or {}
    arm_raw_n = state.get("arm_raw_n") or {}
    tried_pairs = state.get("tried_pairs") or []

    best = max(archive, key=lambda x: float((x.get("eval") or {}).get("score", -1e9)))

    chosen = None
    for a in arms:
        if a == "crossover" and len(archive) < 2:
            continue
        if int(arm_raw_n.get(a, 0)) == 0:
            chosen = a
            break

    if chosen is None:
        total_n = max(1.0, sum(float(arm_n.get(a, 0.0)) for a in arms))
        c_ucb = 1.1 if progress < 0.6 else 0.55
        best_u = -1e18
        for a in arms:
            if a == "crossover" and len(archive) < 2:
                continue
            n = max(1e-6, float(arm_n.get(a, 0.0)))
            mean_r = float(arm_r.get(a, 0.0)) / n
            u = mean_r + c_ucb * math.sqrt(math.log(total_n + 1.0) / n)
            if u > best_u:
                best_u = u
                chosen = a

    if chosen == "crossover" and len(archive) >= 2:
        partner_id = _pick_partner(best, archive, tried_pairs)
        if partner_id is not None:
            return {"action": "crossover", "parent_id": str(best["id"]), "partner_id": partner_id}
        chosen = max(ops, key=lambda a: float(arm_r.get(a, 0.0)) / max(1e-6, float(arm_n.get(a, 0.0))))

    parent = best
    if stagnation >= 10 and len(archive) >= 2:
        ranked = sorted(archive, key=lambda x: float((x.get("eval") or {}).get("score", -1e9)), reverse=True)
        top_k = ranked[: min(4, len(ranked))]
        parent = top_k[step % len(top_k)]

    return {"action": "mutate", "parent_id": str(parent["id"]), "op_id": str(chosen or ops[0])}


def update_state(
    state: dict,
    parent_eval: dict,
    cand_eval: dict,
    step_info: dict,
    archive: list[dict],
) -> dict:
    ns = dict(state)
    ns["step"] = int(state.get("step") or 0) + 1
    gamma = 0.90
    arm_n = {k: gamma * float(v) for k, v in (state.get("arm_n") or {}).items()}
    arm_r = {k: gamma * float(v) for k, v in (state.get("arm_r") or {}).items()}
    arm_raw_n = dict(state.get("arm_raw_n") or {})
    task_best = dict(state.get("task_best") or {})
    tried_pairs = list(state.get("tried_pairs") or [])
    gain_ema = max(1e-3, float(state.get("gain_ema") or 1.0))

    if not task_best:
        for t, v in _task_scores(parent_eval).items():
            task_best[t] = v

    p_score = float(parent_eval.get("score", -1e9))
    c_score = float(cand_eval.get("score", -1e9))
    p_comp = float(parent_eval.get("complexity", 0.0))
    c_comp = float(cand_eval.get("complexity", 0.0))
    c_tasks = _task_scores(cand_eval)

    new_records = 0
    for t, v in c_tasks.items():
        if t not in task_best or v > task_best[t] + 1e-6:
            task_best[t] = v
            new_records += 1

    champ_score = max((float((x.get("eval") or {}).get("score", -1e9)) for x in archive), default=p_score)
    promote = c_score > champ_score + 1e-6
    exact_simpler = abs(c_score - champ_score) <= 1e-6 and c_comp < p_comp
    is_stone = (not promote) and (new_records > 0 or exact_simpler)

    op_id = str(step_info.get("op_id") or "")
    pid = str(step_info.get("parent_id") or "")
    partner = str(step_info.get("partner_id") or "")
    if op_id == "crossover" and pid and partner:
        tried_pairs.append(f"{pid}+{partner}")
        tried_pairs = tried_pairs[-50:]

    raw_gain = max(0.0, c_score - p_score)
    if raw_gain > 1e-6:
        gain_ema = 0.85 * gain_ema + 0.15 * raw_gain
    norm_gain = min(2.0, raw_gain / max(1e-3, gain_ema))

    if op_id in arm_n:
        arm_n[op_id] = float(arm_n[op_id]) + 1.0
        arm_raw_n[op_id] = int(arm_raw_n.get(op_id, 0)) + 1
        rew = (1.5 if promote else 0.0) + 0.6 * norm_gain + (0.4 if new_records > 0 else 0.0)
        arm_r[op_id] = float(arm_r[op_id]) + rew

    ns["arm_n"] = arm_n
    ns["arm_r"] = arm_r
    ns["arm_raw_n"] = arm_raw_n
    ns["gain_ema"] = gain_ema
    ns["task_best"] = task_best
    ns["tried_pairs"] = tried_pairs
    ns["stagnation"] = 0 if promote else int(state.get("stagnation") or 0) + 1

    return {
        "state": ns,
        "keep_in_archive": promote or is_stone,
        "is_stepping_stone": is_stone,
        "promote_champion": promote,
    }


def select_final(archive: list[dict], history: list[dict], state: dict) -> dict:
    if not archive:
        return {"candidate_id": "c0"}
    max_sc = max(float((x.get("eval") or {}).get("score", -1e9)) for x in archive)
    # Strictly preserve top score; use parsimony + worst-quartile ONLY to break near-exact ties
    tied = [x for x in archive if float((x.get("eval") or {}).get("score", -1e9)) >= max_sc - 1e-5]
    chosen = max(
        tied or archive,
        key=lambda x: (
            float((x.get("eval") or {}).get("score", -1e9)),
            -float((x.get("eval") or {}).get("complexity", 0.0)),
            _worst_q(_task_scores(x.get("eval") or {})),
        ),
    )
    return {"candidate_id": str(chosen.get("id", "c0"))}
'''

_CANDIDATE_2 = r'''"""M2-v2a Candidate 2: Scale-invariant Adaptive-Rate Bandit + Elite Basin-Escape + Complementary Crossover."""
from __future__ import annotations

import math


def _task_scores(ev: dict) -> dict[str, float]:
    raw = (ev or {}).get("per_task_scores") or {}
    return {str(k): float(v) for k, v in raw.items()}


def _worst_q(tmap: dict[str, float]) -> float:
    if not tmap:
        return 0.0
    vals = sorted(tmap.values())
    k = max(1, len(vals) // 4)
    return sum(vals[:k]) / float(k)


def init_state(domain_meta: dict, budget: int) -> dict:
    ops = list(domain_meta.get("operator_ids") or ["op_0"])
    can_x = bool(domain_meta.get("supports_crossover", False))
    arms = ops + (["crossover"] if can_x else [])
    return {
        "ops": ops,
        "arms": arms,
        "can_x": can_x,
        "budget": int(budget),
        "step": 0,
        "stagnation": 0,
        "arm_n": {a: 0.0 for a in arms},
        "arm_r": {a: 0.0 for a in arms},
        "arm_raw_n": {a: 0 for a in arms},
        "gain_ema": 1.0,
        "task_best": {},
        "parent_n": {},
        "tried_pairs": [],
    }


def _pick_partner(parent: dict, archive: list[dict], tried_pairs: list[str]) -> str | None:
    p_tasks = _task_scores(parent.get("eval") or {})
    if not p_tasks:
        return None
    tried = set(tried_pairs[-50:])
    best_id = None
    best_gain = 1e-6
    for allow_rep in (False, True):
        for item in archive:
            if item["id"] == parent["id"]:
                continue
            key = f"{parent['id']}+{item['id']}"
            if not allow_rep and key in tried:
                continue
            it_tasks = _task_scores(item.get("eval") or {})
            gain = sum(max(0.0, it_tasks.get(t, -1e9) - p_tasks[t]) for t in p_tasks)
            if gain > best_gain:
                best_gain = gain
                best_id = str(item["id"])
        if best_id is not None:
            return best_id
    return None


def propose_step(state: dict, archive: list[dict], history: list[dict], budget_left: int) -> dict:
    ops = state.get("ops") or ["op_0"]
    arms = state.get("arms") or ops
    step = int(state.get("step") or 0)
    budget = max(1, int(state.get("budget") or 1))
    progress = float(step) / float(budget)
    stagnation = int(state.get("stagnation") or 0)
    arm_n = state.get("arm_n") or {}
    arm_r = state.get("arm_r") or {}
    arm_raw_n = state.get("arm_raw_n") or {}
    parent_n = state.get("parent_n") or {}
    tried_pairs = state.get("tried_pairs") or []

    ranked = sorted(archive, key=lambda x: float((x.get("eval") or {}).get("score", -1e9)), reverse=True)
    best = ranked[0]

    # Warm-up each arm once before UCB
    chosen = None
    for a in arms:
        if a == "crossover" and len(archive) < 2:
            continue
        if int(arm_raw_n.get(a, 0)) == 0:
            chosen = a
            break

    if chosen is None:
        total_n = max(1.0, sum(float(arm_n.get(a, 0.0)) for a in arms))
        c_ucb = 0.90 if progress < 0.55 else 0.45
        if stagnation >= 8:
            c_ucb = 1.25
        best_u = -1e18
        for a in arms:
            if a == "crossover" and len(archive) < 2:
                continue
            n = max(1e-6, float(arm_n.get(a, 0.0)))
            mean_r = float(arm_r.get(a, 0.0)) / n
            u = mean_r + c_ucb * math.sqrt(math.log(total_n + 1.0) / n)
            if u > best_u:
                best_u = u
                chosen = a

    if chosen == "crossover" and len(archive) >= 2:
        partner_id = _pick_partner(best, archive, tried_pairs)
        if partner_id is not None:
            return {"action": "crossover", "parent_id": str(best["id"]), "partner_id": partner_id}
        chosen = max(ops, key=lambda a: float(arm_r.get(a, 0.0)) / max(1e-6, float(arm_n.get(a, 0.0))))

    # Exploit champion primarily; during stagnation rotate ONLY among top near-champion elites
    parent = best
    if stagnation >= 7 and len(ranked) >= 2:
        best_sc = float((best.get("eval") or {}).get("score", -1e9))
        min_sc = float((ranked[-1].get("eval") or {}).get("score", best_sc))
        span = max(1.0, best_sc - min_sc)
        elites = [x for x in ranked[:5] if float((x.get("eval") or {}).get("score", -1e9)) >= best_sc - 0.12 * span]
        if len(elites) >= 2:
            parent = min(elites, key=lambda x: (int(parent_n.get(str(x["id"]), 0)), -float((x.get("eval") or {}).get("score", -1e9))))

    return {"action": "mutate", "parent_id": str(parent["id"]), "op_id": str(chosen or ops[0])}


def update_state(
    state: dict,
    parent_eval: dict,
    cand_eval: dict,
    step_info: dict,
    archive: list[dict],
) -> dict:
    ns = dict(state)
    ns["step"] = int(state.get("step") or 0) + 1
    gamma = 0.88
    arm_n = {k: gamma * float(v) for k, v in (state.get("arm_n") or {}).items()}
    arm_r = {k: gamma * float(v) for k, v in (state.get("arm_r") or {}).items()}
    arm_raw_n = dict(state.get("arm_raw_n") or {})
    task_best = dict(state.get("task_best") or {})
    parent_n = dict(state.get("parent_n") or {})
    tried_pairs = list(state.get("tried_pairs") or [])
    gain_ema = max(1e-3, float(state.get("gain_ema") or 1.0))

    if not task_best:
        for t, v in _task_scores(parent_eval).items():
            task_best[t] = v

    p_score = float(parent_eval.get("score", -1e9))
    c_score = float(cand_eval.get("score", -1e9))
    p_comp = float(parent_eval.get("complexity", 0.0))
    c_comp = float(cand_eval.get("complexity", 0.0))
    c_tasks = _task_scores(cand_eval)

    new_records = 0
    for t, v in c_tasks.items():
        if t not in task_best or v > task_best[t] + 1e-6:
            task_best[t] = v
            new_records += 1

    champ_score = max((float((x.get("eval") or {}).get("score", -1e9)) for x in archive), default=p_score)
    promote = c_score > champ_score + 1e-6
    neutral_accept = abs(c_score - champ_score) <= 1e-6 and c_comp <= p_comp
    is_stone = (not promote) and (new_records > 0 or neutral_accept or c_score > p_score + 1e-6)

    op_id = str(step_info.get("op_id") or "")
    pid = str(step_info.get("parent_id") or "")
    partner = str(step_info.get("partner_id") or "")
    if pid:
        parent_n[pid] = int(parent_n.get(pid, 0)) + 1
    if op_id == "crossover" and pid and partner:
        tried_pairs.append(f"{pid}+{partner}")
        tried_pairs = tried_pairs[-60:]

    raw_gain = max(0.0, c_score - p_score)
    if raw_gain > 1e-6:
        gain_ema = 0.85 * gain_ema + 0.15 * raw_gain
    norm_gain = min(2.0, raw_gain / max(1e-3, gain_ema))

    if op_id in arm_n:
        arm_n[op_id] = float(arm_n[op_id]) + 1.0
        arm_raw_n[op_id] = int(arm_raw_n.get(op_id, 0)) + 1
        # Reward primarily true score progress so bandit does not chase noisy sub-task churn
        rew = (2.0 if promote else 0.0) + 1.0 * norm_gain + (0.25 if new_records > 0 else 0.0)
        arm_r[op_id] = float(arm_r[op_id]) + rew

    ns["arm_n"] = arm_n
    ns["arm_r"] = arm_r
    ns["arm_raw_n"] = arm_raw_n
    ns["gain_ema"] = gain_ema
    ns["task_best"] = task_best
    ns["parent_n"] = parent_n
    ns["tried_pairs"] = tried_pairs
    ns["stagnation"] = 0 if promote else int(state.get("stagnation") or 0) + 1

    return {
        "state": ns,
        "keep_in_archive": promote or is_stone,
        "is_stepping_stone": is_stone,
        "promote_champion": promote,
    }


def select_final(archive: list[dict], history: list[dict], state: dict) -> dict:
    if not archive:
        return {"candidate_id": "c0"}
    max_sc = max(float((x.get("eval") or {}).get("score", -1e9)) for x in archive)
    tied = [x for x in archive if float((x.get("eval") or {}).get("score", -1e9)) >= max_sc - 1e-5]
    chosen = max(
        tied or archive,
        key=lambda x: (
            float((x.get("eval") or {}).get("score", -1e9)),
            -float((x.get("eval") or {}).get("complexity", 0.0)),
            _worst_q(_task_scores(x.get("eval") or {})),
        ),
    )
    return {"candidate_id": str(chosen.get("id", "c0"))}
'''

_CANDIDATE_3 = r'''"""M2-v2a Candidate 3: Scale-invariant Adaptive-Rate Bandit + Neutral Drift + Normalized Tie-Break Generalization."""
from __future__ import annotations

import math


def _task_scores(ev: dict) -> dict[str, float]:
    raw = (ev or {}).get("per_task_scores") or {}
    return {str(k): float(v) for k, v in raw.items()}


def _worst_q(tmap: dict[str, float]) -> float:
    if not tmap:
        return 0.0
    vals = sorted(tmap.values())
    k = max(1, len(vals) // 4)
    return sum(vals[:k]) / float(k)


def init_state(domain_meta: dict, budget: int) -> dict:
    ops = list(domain_meta.get("operator_ids") or ["op_0"])
    can_x = bool(domain_meta.get("supports_crossover", False))
    arms = ops + (["crossover"] if can_x else [])
    return {
        "ops": ops,
        "arms": arms,
        "can_x": can_x,
        "n_tasks": int(domain_meta.get("n_tasks") or 1),
        "budget": int(budget),
        "step": 0,
        "stagnation": 0,
        "arm_n": {a: 0.0 for a in arms},
        "arm_r": {a: 0.0 for a in arms},
        "arm_raw_n": {a: 0 for a in arms},
        "gain_ema": 1.0,
        "task_best": {},
        "parent_n": {},
        "tried_pairs": [],
    }


def _pick_partner(parent: dict, archive: list[dict], tried_pairs: list[str]) -> str | None:
    p_tasks = _task_scores(parent.get("eval") or {})
    if not p_tasks:
        return None
    tried = set(tried_pairs[-50:])
    best_id = None
    best_gain = 1e-6
    for allow_rep in (False, True):
        for item in archive:
            if item["id"] == parent["id"]:
                continue
            key = f"{parent['id']}+{item['id']}"
            if not allow_rep and key in tried:
                continue
            it_tasks = _task_scores(item.get("eval") or {})
            gain = sum(max(0.0, it_tasks.get(t, -1e9) - p_tasks[t]) for t in p_tasks)
            if gain > best_gain:
                best_gain = gain
                best_id = str(item["id"])
        if best_id is not None:
            return best_id
    return None


def propose_step(state: dict, archive: list[dict], history: list[dict], budget_left: int) -> dict:
    ops = state.get("ops") or ["op_0"]
    arms = state.get("arms") or ops
    step = int(state.get("step") or 0)
    budget = max(1, int(state.get("budget") or 1))
    progress = float(step) / float(budget)
    stagnation = int(state.get("stagnation") or 0)
    arm_n = state.get("arm_n") or {}
    arm_r = state.get("arm_r") or {}
    arm_raw_n = state.get("arm_raw_n") or {}
    parent_n = state.get("parent_n") or {}
    tried_pairs = state.get("tried_pairs") or []

    ranked = sorted(
        archive,
        key=lambda x: (
            float((x.get("eval") or {}).get("score", -1e9)),
            -float((x.get("eval") or {}).get("complexity", 0.0)),
        ),
        reverse=True,
    )
    best = ranked[0]

    # Warm-up each operator twice early (once for crossover when archive>=2)
    chosen = None
    for a in arms:
        if a == "crossover":
            if len(archive) >= 2 and int(arm_raw_n.get(a, 0)) == 0:
                chosen = a
                break
        elif int(arm_raw_n.get(a, 0)) < 2:
            chosen = a
            break

    if chosen is None:
        total_n = max(1.0, sum(float(arm_n.get(a, 0.0)) for a in arms))
        c_ucb = 0.85 if progress < 0.60 else 0.40
        if stagnation >= 10:
            c_ucb = 1.20
        best_u = -1e18
        for a in arms:
            if a == "crossover" and len(archive) < 2:
                continue
            n = max(1e-6, float(arm_n.get(a, 0.0)))
            mean_r = float(arm_r.get(a, 0.0)) / n
            u = mean_r + c_ucb * math.sqrt(math.log(total_n + 1.0) / n)
            if u > best_u:
                best_u = u
                chosen = a

    if chosen == "crossover" and len(archive) >= 2:
        partner_id = _pick_partner(best, archive, tried_pairs)
        if partner_id is not None:
            return {"action": "crossover", "parent_id": str(best["id"]), "partner_id": partner_id}
        chosen = max(ops, key=lambda a: float(arm_r.get(a, 0.0)) / max(1e-6, float(arm_n.get(a, 0.0))))

    parent = best
    if stagnation >= 8 and len(ranked) >= 2:
        best_sc = float((best.get("eval") or {}).get("score", -1e9))
        min_sc = float((ranked[-1].get("eval") or {}).get("score", best_sc))
        span = max(1.0, best_sc - min_sc)
        elites = [x for x in ranked[:4] if float((x.get("eval") or {}).get("score", -1e9)) >= best_sc - 0.10 * span]
        if len(elites) >= 2:
            parent = min(
                elites,
                key=lambda x: (
                    int(parent_n.get(str(x["id"]), 0)),
                    -float((x.get("eval") or {}).get("score", -1e9)),
                ),
            )

    return {"action": "mutate", "parent_id": str(parent["id"]), "op_id": str(chosen or ops[0])}


def update_state(
    state: dict,
    parent_eval: dict,
    cand_eval: dict,
    step_info: dict,
    archive: list[dict],
) -> dict:
    ns = dict(state)
    ns["step"] = int(state.get("step") or 0) + 1
    gamma = 0.90
    arm_n = {k: gamma * float(v) for k, v in (state.get("arm_n") or {}).items()}
    arm_r = {k: gamma * float(v) for k, v in (state.get("arm_r") or {}).items()}
    arm_raw_n = dict(state.get("arm_raw_n") or {})
    task_best = dict(state.get("task_best") or {})
    parent_n = dict(state.get("parent_n") or {})
    tried_pairs = list(state.get("tried_pairs") or [])
    gain_ema = max(1e-3, float(state.get("gain_ema") or 1.0))

    if not task_best:
        for t, v in _task_scores(parent_eval).items():
            task_best[t] = v

    p_score = float(parent_eval.get("score", -1e9))
    c_score = float(cand_eval.get("score", -1e9))
    p_comp = float(parent_eval.get("complexity", 0.0))
    c_comp = float(cand_eval.get("complexity", 0.0))
    c_tasks = _task_scores(cand_eval)

    new_records = 0
    for t, v in c_tasks.items():
        if t not in task_best or v > task_best[t] + 1e-6:
            task_best[t] = v
            new_records += 1

    champ_score = max((float((x.get("eval") or {}).get("score", -1e9)) for x in archive), default=p_score)
    promote = c_score > champ_score + 1e-6
    # Neutral parsimonious drift on exact score ties preserves generalization without hurting score
    parsimonious_tie = abs(c_score - champ_score) <= 1e-6 and c_comp < p_comp
    is_stone = (not promote) and (new_records > 0 or parsimonious_tie or c_score > p_score + 1e-6)

    op_id = str(step_info.get("op_id") or "")
    pid = str(step_info.get("parent_id") or "")
    partner = str(step_info.get("partner_id") or "")
    if pid:
        parent_n[pid] = int(parent_n.get(pid, 0)) + 1
    if op_id == "crossover" and pid and partner:
        tried_pairs.append(f"{pid}+{partner}")
        tried_pairs = tried_pairs[-60:]

    raw_gain = max(0.0, c_score - p_score)
    if raw_gain > 1e-6:
        gain_ema = 0.85 * gain_ema + 0.15 * raw_gain
    norm_gain = min(2.0, raw_gain / max(1e-3, gain_ema))

    if op_id in arm_n:
        arm_n[op_id] = float(arm_n[op_id]) + 1.0
        arm_raw_n[op_id] = int(arm_raw_n.get(op_id, 0)) + 1
        rew = (2.2 if promote else 0.0) + 1.0 * norm_gain + (0.35 if new_records > 0 else 0.0) + (0.4 if parsimonious_tie else 0.0)
        arm_r[op_id] = float(arm_r[op_id]) + rew

    ns["arm_n"] = arm_n
    ns["arm_r"] = arm_r
    ns["arm_raw_n"] = arm_raw_n
    ns["gain_ema"] = gain_ema
    ns["task_best"] = task_best
    ns["parent_n"] = parent_n
    ns["tried_pairs"] = tried_pairs
    ns["stagnation"] = 0 if (promote or parsimonious_tie) else int(state.get("stagnation") or 0) + 1

    return {
        "state": ns,
        "keep_in_archive": promote or is_stone,
        "is_stepping_stone": is_stone,
        "promote_champion": promote,
    }


def select_final(archive: list[dict], history: list[dict], state: dict) -> dict:
    if not archive:
        return {"candidate_id": "c0"}
    max_sc = max(float((x.get("eval") or {}).get("score", -1e9)) for x in archive)
    # Never sacrifice raw score; use lower complexity + worst-quartile ONLY to break ties
    tied = [x for x in archive if float((x.get("eval") or {}).get("score", -1e9)) >= max_sc - 1e-5]
    chosen = max(
        tied or archive,
        key=lambda x: (
            float((x.get("eval") or {}).get("score", -1e9)),
            -float((x.get("eval") or {}).get("complexity", 0.0)),
            _worst_q(_task_scores(x.get("eval") or {})),
        ),
    )
    return {"candidate_id": str(chosen.get("id", "c0"))}
'''


def run_v2a() -> dict[str, Any]:
    EVOLVE_DIR.mkdir(parents=True, exist_ok=True)
    cands = [_CANDIDATE_1, _CANDIDATE_2, _CANDIDATE_3]

    def _proposer(_prompt: str, step: int) -> str:
        return f"```python\n{cands[step - 1]}\n```"

    adapters = {
        "list_functions_train": ListFunctionsDSLSearchAdapter(),
        "r3h_causal_train": R3HCausalModelSearchAdapter(),
    }
    cfg = SearchMetaEvolverConfig(
        inner_budget=150,
        seeds=(0, 1, 2),
        max_steps=3,
        min_fitness_gain=0.2,
        checkpoint_path=str(EVOLVE_DIR / "evolver_ckpt.json"),
    )
    ev = evolve_search_meta_agent(adapters, _proposer, config=cfg)
    best_code = ev["best_code"]
    best_path = EVOLVE_DIR / "m_best_v2a.py"
    best_bytes = best_code.encode("utf-8")
    best_path.write_bytes(best_bytes)
    best_sha = hashlib.sha256(best_bytes).hexdigest()

    # Step 0 check on COP train4 (equal-eval-budget assertion)
    train4, _ = load_cop_instances("train4")
    tr_m0, tr_mb = [], []
    for inst in train4:
        ad = COPInstanceSearchAdapter(inst)
        for s in (0, 1, 2):
            r0 = run_meta_search(ad, META_SEARCH_V0_GREEDY_CODE, budget=200, eval_budget=201, seed=s)
            rb = run_meta_search(ad, best_code, budget=200, eval_budget=201, seed=s)
            assert r0["total_objective_evals"] == 201 and rb["total_objective_evals"] == 201
            tr_m0.append(float(r0["final_train_score"]))
            tr_mb.append(float(rb["final_train_score"]))

    # Official 1-shot equal-eval-budget Holdout16 verification
    cop_rep = run_cop_holdout16_official(
        best_path,
        best_sha,
        out_dir=COP_OUT_DIR,
        budget=200,
        seeds=(0, 1, 2),
    )

    summary = {
        "m_best_v2a_path": str(best_path),
        "m_best_v2a_sha256": best_sha,
        "m_best_v2a_lines": len(best_code.splitlines()),
        "train_fitness": ev["best_eval"]["fitness"],
        "train_history": [
            {"step": h["step"], "fitness": h["fitness"], "promoted": h["promoted"]}
            for h in ev["history"]
        ],
        "cop_train4_step0": {
            "m0_mean": round(statistics.mean(tr_m0), 3),
            "mbest_mean": round(statistics.mean(tr_mb), 3),
            "delta": round(statistics.mean(tr_mb) - statistics.mean(tr_m0), 3),
        },
        "cop_holdout16_equal_budget": {
            "equal_eval_budget_verified": cop_rep["equal_eval_budget_verified"],
            "total_m0_obj_evals": cop_rep["total_m0_obj_evals"],
            "total_mbest_obj_evals": cop_rep["total_mbest_obj_evals"],
            "overall": cop_rep["overall"],
            "by_family": cop_rep["by_family"],
            "gm2_3_gate": cop_rep["gm2_3_gate_mbest_vs_m0_exact2_16"],
        },
    }
    out_p = EVOLVE_DIR / "v2a_summary.json"
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(out_p))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v2a(), ensure_ascii=False, indent=2))
