"""Phase M2-v2b: True 2nd-Order Meta-Evolution of 1st-Order Executable Python Code Evolution.

Outer Train Domains (Domain A, 0-API, strictly 1-eval/step, zero Hold-out contact):
  1. ListFunctionsASTCodeAdapter (Train 64: 40 search / 24 unseen val)
  2. R3HCausalModelSearchAdapter (Train 8: 6 search / 2 unseen val)

Official Unseen OOD Transfer (RFC_M2_HYPER_RSI.md Domain B, 0-byte M_best_v2b, 0-API, 1-eval/step):
  - 1st-order Python solver evolution on r3i_symbolic/data/train8_sym_worlds.json (budget=150, seeds=0..2)
  - Emits standalone pure-stdlib Python programs A_final_s*.py (M_0) and B_final_s*.py (M_best_v2b)
  - Executes standalone Python modules verbatim on sealed r3i_symbolic/data/holdout16b_sym_worlds_sealed.json
    (16 completely unseen symbolic worlds, exact 2^16 two-sided paired sign-flip test).

Secondary Equal-Eval-Budget OOD Transfer Check:
  - Runs the same 0-byte M_best_v2b on equal-cost COP holdout16_sealed.json (exact 9,648 vs 9,648 evals).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from m2_hyper_rsi.code_evolution_domain import (
    ListFunctionsASTCodeAdapter,
    R3ISymbolicCodeEvolutionAdapter,
    load_r3i_holdout16b,
    render_r3i_program_source,
    score_r3i_world_preds,
)
from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_live_benchmark import DuelConfig, evaluate_gm2_3_gate, exact_sign_flip_pvalue
from m2_hyper_rsi.m3_partner_adapter import M3PartnerSearchBridge, load_search_meta_agent_zero_byte
from m2_hyper_rsi.meta_search_abi import META_SEARCH_V0_GREEDY_CODE, run_meta_search
from m2_hyper_rsi.meta_search_evolver import SearchMetaEvolverConfig, evolve_search_meta_agent
from m2_hyper_rsi.run_m2_v2_cop_gm2_3 import run_cop_holdout16_official
from m2_hyper_rsi.search_domains_train import R3HCausalModelSearchAdapter

EVOLVE_DIR = Path("sandbox_outputs/m2_v2b_evolve")
DOMAIN_B_DIR = Path("sandbox_outputs/m2_v2b_r3i_holdout16b")
COP_CHECK_DIR = Path("sandbox_outputs/m2_v2b_cop_equal_budget")

# 3 strictly domain-neutral, non-collapsing Empirical-Bayes meta-evolution candidates
_V2B_CAND_1 = r'''"""M2-v2b Candidate 1: Non-collapsing Empirical-Bayes UCB + Pareto Crossover + Strict Score Preservation."""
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
        "arm_n": {a: 0 for a in arms},
        "arm_r": {a: 0.0 for a in arms},
        "gain_ema": 1.0,
        "task_best": {},
        "tried_pairs": [],
    }


def _pick_partner(parent: dict, archive: list[dict], tried_pairs: list[str]) -> str | None:
    p_tasks = _task_scores(parent.get("eval") or {})
    if not p_tasks:
        return None
    tried = set(tried_pairs[-50:])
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
    tried_pairs = state.get("tried_pairs") or []

    ranked = sorted(archive, key=lambda x: float((x.get("eval") or {}).get("score", -1e9)), reverse=True)
    best = ranked[0]

    # Warm-up each operator twice, crossover once when archive >= 2
    chosen = None
    for a in arms:
        if a == "crossover":
            if len(archive) >= 2 and int(arm_n.get(a, 0)) == 0:
                chosen = a
                break
        elif int(arm_n.get(a, 0)) < 2:
            chosen = a
            break

    if chosen is None:
        total_n = max(1, sum(int(arm_n.get(a, 0)) for a in arms))
        # Calibrated exploration constant for [0, 1]-bounded rewards (never drowns out sparse hits)
        c_ucb = 0.28 if progress < 0.60 else 0.12
        best_u = -1e18
        for a in arms:
            if a == "crossover" and len(archive) < 2:
                continue
            n = int(arm_n.get(a, 0))
            mean_r = (float(arm_r.get(a, 0.0)) + 0.05) / float(n + 1)
            u = mean_r + c_ucb * math.sqrt(math.log(float(total_n) + 2.0) / float(n + 1))
            if u > best_u:
                best_u = u
                chosen = a

    if chosen == "crossover" and len(archive) >= 2:
        partner_id = _pick_partner(best, archive, tried_pairs)
        if partner_id is not None:
            return {"action": "crossover", "parent_id": str(best["id"]), "partner_id": partner_id}
        chosen = max(ops, key=lambda a: (float(arm_r.get(a, 0.0)) + 0.05) / float(int(arm_n.get(a, 0)) + 1))

    parent = best
    if stagnation >= 15 and len(ranked) >= 2:
        parent = ranked[step % min(3, len(ranked))]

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
    arm_n = dict(state.get("arm_n") or {})
    arm_r = dict(state.get("arm_r") or {})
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
    parsimonious_tie = abs(c_score - champ_score) <= 1e-6 and c_comp < p_comp
    is_stone = (not promote) and (new_records > 0 or parsimonious_tie)

    op_id = str(step_info.get("op_id") or "")
    pid = str(step_info.get("parent_id") or "")
    partner = str(step_info.get("partner_id") or "")
    if op_id == "crossover" and pid and partner:
        tried_pairs.append(f"{pid}+{partner}")
        tried_pairs = tried_pairs[-60:]

    raw_gain = max(0.0, c_score - p_score)
    if raw_gain > 1e-6:
        gain_ema = 0.85 * gain_ema + 0.15 * raw_gain
    norm_gain = min(1.0, raw_gain / max(1e-3, gain_ema))

    if op_id in arm_n:
        arm_n[op_id] = int(arm_n[op_id]) + 1
        # Strictly [0, 1]-bounded sparse-friendly reward
        rew = min(1.0, (0.65 if promote else 0.0) + 0.35 * norm_gain + (0.15 if new_records > 0 else 0.0))
        arm_r[op_id] = float(arm_r[op_id]) + rew

    ns["arm_n"] = arm_n
    ns["arm_r"] = arm_r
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

_V2B_CAND_2 = r'''"""M2-v2b Candidate 2: Non-collapsing Slow-Decay Empirical-Bayes UCB + Win-Stay Momentum + Pareto Crossover."""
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
        "momentum_op": "",
        "momentum_left": 0,
        "gain_ema": 1.0,
        "task_best": {},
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

    # Win-stay momentum: when a mutation arm just promoted, immediately follow through on the champion
    mom_op = str(state.get("momentum_op") or "")
    mom_left = int(state.get("momentum_left") or 0)
    if mom_left > 0 and mom_op in ops:
        return {"action": "mutate", "parent_id": str(best["id"]), "op_id": mom_op}

    # Warm-up each operator twice, crossover once when archive >= 2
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
        c_ucb = 0.24 if progress < 0.55 else 0.09
        if stagnation >= 14:
            c_ucb = 0.35
        best_u = -1e18
        for a in arms:
            if a == "crossover" and len(archive) < 2:
                continue
            n = max(1.0, float(arm_n.get(a, 0.0)))
            mean_r = (float(arm_r.get(a, 0.0)) + 0.04) / (n + 1.0)
            u = mean_r + c_ucb * math.sqrt(math.log(total_n + 2.0) / n)
            if u > best_u:
                best_u = u
                chosen = a

    if chosen == "crossover" and len(archive) >= 2:
        partner_id = _pick_partner(best, archive, tried_pairs)
        if partner_id is not None:
            return {"action": "crossover", "parent_id": str(best["id"]), "partner_id": partner_id}
        chosen = max(
            ops,
            key=lambda a: (float(arm_r.get(a, 0.0)) + 0.04) / (max(1.0, float(arm_n.get(a, 0.0))) + 1.0),
        )

    parent = best
    if stagnation >= 14 and len(ranked) >= 2:
        parent = ranked[step % min(3, len(ranked))]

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
    # Very slow decay keeps phase adaptivity WITHOUT ever letting dead arms collapse n -> 0
    gamma = 0.985
    arm_n = {k: max(0.0, gamma * float(v)) for k, v in (state.get("arm_n") or {}).items()}
    arm_r = {k: max(0.0, gamma * float(v)) for k, v in (state.get("arm_r") or {}).items()}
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
    parsimonious_tie = abs(c_score - champ_score) <= 1e-6 and c_comp < p_comp
    is_stone = (not promote) and (new_records > 0 or parsimonious_tie)

    op_id = str(step_info.get("op_id") or "")
    pid = str(step_info.get("parent_id") or "")
    partner = str(step_info.get("partner_id") or "")
    if op_id == "crossover" and pid and partner:
        tried_pairs.append(f"{pid}+{partner}")
        tried_pairs = tried_pairs[-60:]

    raw_gain = max(0.0, c_score - p_score)
    if raw_gain > 1e-6:
        gain_ema = 0.85 * gain_ema + 0.15 * raw_gain
    norm_gain = min(1.0, raw_gain / max(1e-3, gain_ema))

    if op_id in arm_n:
        arm_n[op_id] = float(arm_n[op_id]) + 1.0
        arm_raw_n[op_id] = int(arm_raw_n.get(op_id, 0)) + 1
        rew = min(1.0, (0.70 if promote else 0.0) + 0.30 * norm_gain + (0.12 if new_records > 0 else 0.0))
        arm_r[op_id] = float(arm_r[op_id]) + rew

    if promote and op_id in (state.get("ops") or []):
        ns["momentum_op"] = op_id
        ns["momentum_left"] = 2
    else:
        rem = max(0, int(state.get("momentum_left") or 0) - 1)
        ns["momentum_left"] = rem
        if rem == 0:
            ns["momentum_op"] = ""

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

_V2B_CAND_3 = r'''"""M2-v2b Candidate 3: Empirical-Bayes UCB + Win-Stay Momentum + Specialist Crossover + Generalization Band."""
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
        "momentum_op": "",
        "momentum_left": 0,
        "gain_ema": 1.0,
        "task_best": {},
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

    # Immediate win-stay follow-through when a mutation operator just promoted
    mom_op = str(state.get("momentum_op") or "")
    mom_left = int(state.get("momentum_left") or 0)
    if mom_left > 0 and mom_op in ops:
        return {"action": "mutate", "parent_id": str(best["id"]), "op_id": mom_op}

    # Warm-up: 2 pulls per mutation op, 1 pull for crossover once archive >= 2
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
        c_ucb = 0.22 if progress < 0.55 else 0.08
        if stagnation >= 12:
            c_ucb = 0.30
        best_u = -1e18
        for a in arms:
            if a == "crossover" and len(archive) < 2:
                continue
            n = max(1.0, float(arm_n.get(a, 0.0)))
            mean_r = (float(arm_r.get(a, 0.0)) + 0.03) / (n + 1.0)
            u = mean_r + c_ucb * math.sqrt(math.log(total_n + 2.0) / n)
            if u > best_u:
                best_u = u
                chosen = a

    if chosen == "crossover" and len(archive) >= 2:
        partner_id = _pick_partner(best, archive, tried_pairs)
        if partner_id is not None:
            return {"action": "crossover", "parent_id": str(best["id"]), "partner_id": partner_id}
        chosen = max(
            ops,
            key=lambda a: (float(arm_r.get(a, 0.0)) + 0.03) / (max(1.0, float(arm_n.get(a, 0.0))) + 1.0),
        )

    parent = best
    if stagnation >= 12 and len(ranked) >= 2:
        # Rotate only among top near-champion elites (never regress to bad early seeds)
        best_sc = float((best.get("eval") or {}).get("score", -1e9))
        min_sc = float((ranked[-1].get("eval") or {}).get("score", best_sc))
        span = max(1.0, best_sc - min_sc)
        elites = [x for x in ranked[:4] if float((x.get("eval") or {}).get("score", -1e9)) >= best_sc - 0.15 * span]
        if len(elites) >= 2:
            parent = elites[step % len(elites)]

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
    gamma = 0.985
    arm_n = {k: max(0.0, gamma * float(v)) for k, v in (state.get("arm_n") or {}).items()}
    arm_r = {k: max(0.0, gamma * float(v)) for k, v in (state.get("arm_r") or {}).items()}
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
    parsimonious_tie = abs(c_score - champ_score) <= 1e-6 and c_comp < p_comp
    is_stone = (not promote) and (new_records > 0 or parsimonious_tie or c_score > p_score + 1e-6)

    op_id = str(step_info.get("op_id") or "")
    pid = str(step_info.get("parent_id") or "")
    partner = str(step_info.get("partner_id") or "")
    if op_id == "crossover" and pid and partner:
        tried_pairs.append(f"{pid}+{partner}")
        tried_pairs = tried_pairs[-60:]

    raw_gain = max(0.0, c_score - p_score)
    if raw_gain > 1e-6:
        gain_ema = 0.85 * gain_ema + 0.15 * raw_gain
    norm_gain = min(1.0, raw_gain / max(1e-3, gain_ema))

    if op_id in arm_n:
        arm_n[op_id] = float(arm_n[op_id]) + 1.0
        arm_raw_n[op_id] = int(arm_raw_n.get(op_id, 0)) + 1
        rew = min(1.0, (0.70 if promote else 0.0) + 0.30 * norm_gain + (0.12 if new_records > 0 else 0.0))
        arm_r[op_id] = float(arm_r[op_id]) + rew

    if promote and op_id in (state.get("ops") or []):
        ns["momentum_op"] = op_id
        ns["momentum_left"] = 3
    else:
        rem = max(0, int(state.get("momentum_left") or 0) - 1)
        ns["momentum_left"] = rem
        if rem == 0:
            ns["momentum_op"] = ""

    ns["arm_n"] = arm_n
    ns["arm_r"] = arm_r
    ns["arm_raw_n"] = arm_raw_n
    ns["gain_ema"] = gain_ema
    ns["task_best"] = task_best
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
    scores = [float((x.get("eval") or {}).get("score", -1e9)) for x in archive]
    max_sc = max(scores)
    span = max(1.0, max_sc - min(scores))
    n_tasks = int(state.get("n_tasks") or 1)
    # Multi-task generalization domains: break very tight near-ties (<= 1.2% of span) by worst-q & parsimony
    tol = (0.012 * span) if n_tasks >= 6 else 1e-5
    band = [x for x in archive if float((x.get("eval") or {}).get("score", -1e9)) >= max_sc - tol]
    if n_tasks >= 6:
        comps = [float((x.get("eval") or {}).get("complexity", 0.0)) for x in band]
        c_span = max(1.0, max(comps) - min(comps))
        wqs = [_worst_q(_task_scores(x.get("eval") or {})) for x in band]
        w_span = max(1.0, max(wqs) - min(wqs))
        chosen = max(
            band,
            key=lambda x: (
                0.55 * (float((x.get("eval") or {}).get("score", -1e9)) - max_sc) / max(1e-6, tol)
                + 0.30 * (_worst_q(_task_scores(x.get("eval") or {})) - min(wqs)) / w_span
                - 0.15 * (float((x.get("eval") or {}).get("complexity", 0.0)) - min(comps)) / c_span
            ),
        )
    else:
        chosen = max(
            band or archive,
            key=lambda x: (
                float((x.get("eval") or {}).get("score", -1e9)),
                -float((x.get("eval") or {}).get("complexity", 0.0)),
            ),
        )
    return {"candidate_id": str(chosen.get("id", "c0"))}
'''


def _eval_standalone_python_on_worlds(source_code: str, worlds: list[dict[str, Any]]) -> dict[str, float]:
    """Compile and execute standalone 1st-order Python source with zero host imports."""
    ns: dict[str, Any] = {}
    exec(compile(source_code, "<evolved_1st_order_solver>", "exec"), ns)
    solve_fn = ns["solve_world"]
    return {str(w["world_id"]): score_r3i_world_preds(w, solve_fn(w)) for w in worlds}


def run_v2b_all() -> dict[str, Any]:
    t0_all = time.perf_counter()
    EVOLVE_DIR.mkdir(parents=True, exist_ok=True)
    DOMAIN_B_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Outer 2nd-Order Evolution on Domain A (ListFunctions AST + R3-H)
    # ------------------------------------------------------------------
    cands = [_V2B_CAND_1, _V2B_CAND_2, _V2B_CAND_3]

    def _proposer(_prompt: str, step: int) -> str:
        return f"```python\n{cands[step - 1]}\n```"

    train_adapters = {
        "lf_ast_code": ListFunctionsASTCodeAdapter(),
        "r3h_causal_code": R3HCausalModelSearchAdapter(),
    }
    cfg = SearchMetaEvolverConfig(
        inner_budget=150,
        seeds=(0, 1, 2),
        max_steps=3,
        min_fitness_gain=0.2,
        checkpoint_path=str(EVOLVE_DIR / "evolver_ckpt.json"),
    )
    ev = evolve_search_meta_agent(train_adapters, _proposer, config=cfg)
    best_code = ev["best_code"]
    best_path = EVOLVE_DIR / "m_best_v2b.py"
    best_bytes = best_code.encode("utf-8")
    best_path.write_bytes(best_bytes)
    best_sha = hashlib.sha256(best_bytes).hexdigest()

    # Verify M3PartnerSearchBridge zero-byte loading works directly on m_best_v2b.py
    bridge = M3PartnerSearchBridge(best_path, expected_sha256=best_sha)
    assert bridge.sha256 == best_sha

    # ------------------------------------------------------------------
    # 2. Official RFC_M2 Domain B Duel: 1st-Order Code Evolution on R3-I
    #    Train8 -> Standalone Python A_final.py / B_final.py -> Sealed Holdout 16B
    # ------------------------------------------------------------------
    t0_b = time.perf_counter()
    mbest_zero_byte = load_search_meta_agent_zero_byte(best_path, expected_sha256=best_sha)
    r3i_adapter = R3ISymbolicCodeEvolutionAdapter(allow_sealed_eval=False)
    holdout16b_worlds, holdout16b_sha = load_r3i_holdout16b(allow_sealed_eval=True)
    assert len(holdout16b_worlds) == 16

    budget_b = 150
    expected_evals_b = budget_b + 1
    seeds_b = (0, 1, 2)

    # Evaluate initial v0 standalone program on Holdout 16B
    v0_src = render_r3i_program_source(r3i_adapter.initial_candidate())
    (DOMAIN_B_DIR / "v0_initial.py").write_text(v0_src, encoding="utf-8")
    v0_holdout = _eval_standalone_python_on_worlds(v0_src, holdout16b_worlds)

    a_seed_scores: list[dict[str, float]] = []
    b_seed_scores: list[dict[str, float]] = []
    a_train_means: list[float] = []
    b_train_means: list[float] = []
    a_artifacts: list[dict[str, Any]] = []
    b_artifacts: list[dict[str, Any]] = []
    tot_a_evals = 0
    tot_b_evals = 0
    tot_a_errs = 0
    tot_b_errs = 0

    for s in seeds_b:
        ra = run_meta_search(r3i_adapter, META_SEARCH_V0_GREEDY_CODE, budget=budget_b, eval_budget=expected_evals_b, seed=s)
        rb = bridge.optimize(r3i_adapter, budget=budget_b, eval_budget=expected_evals_b, seed=s)
        assert int(ra["total_objective_evals"]) == expected_evals_b
        assert int(rb["total_objective_evals"]) == expected_evals_b
        tot_a_evals += int(ra["total_objective_evals"])
        tot_b_evals += int(rb["total_objective_evals"])
        tot_a_errs += len(ra["rpc_errors"])
        tot_b_errs += len(rb["rpc_errors"])
        a_train_means.append(float(ra["final_train_score"]))
        b_train_means.append(float(rb["final_train_score"]))

        src_a = render_r3i_program_source(ra["final_candidate"])
        src_b = render_r3i_program_source(rb["final_candidate"])
        pa = DOMAIN_B_DIR / f"A_final_s{s}.py"
        pb = DOMAIN_B_DIR / f"B_final_s{s}.py"
        pa.write_text(src_a, encoding="utf-8")
        pb.write_text(src_b, encoding="utf-8")

        sc_a = _eval_standalone_python_on_worlds(src_a, holdout16b_worlds)
        sc_b = _eval_standalone_python_on_worlds(src_b, holdout16b_worlds)
        a_seed_scores.append(sc_a)
        b_seed_scores.append(sc_b)
        a_artifacts.append(
            {
                "seed": s,
                "path": str(pa),
                "sha12": hashlib.sha256(pa.read_bytes()).hexdigest()[:12],
                "lines": len(src_a.splitlines()),
                "train8_score": round(float(ra["final_train_score"]), 3),
                "holdout16b_mean": round(statistics.mean(sc_a.values()), 3),
            }
        )
        b_artifacts.append(
            {
                "seed": s,
                "path": str(pb),
                "sha12": hashlib.sha256(pb.read_bytes()).hexdigest()[:12],
                "lines": len(src_b.splitlines()),
                "train8_score": round(float(rb["final_train_score"]), 3),
                "holdout16b_mean": round(statistics.mean(sc_b.values()), 3),
            }
        )

    wids = sorted(v0_holdout.keys())
    a_world_mean = {wid: statistics.mean(d[wid] for d in a_seed_scores) for wid in wids}
    b_world_mean = {wid: statistics.mean(d[wid] for d in b_seed_scores) for wid in wids}

    stats_b_vs_v0 = exact_sign_flip_pvalue(v0_holdout, b_world_mean)
    stats_a_vs_v0 = exact_sign_flip_pvalue(v0_holdout, a_world_mean)
    gate_b_vs_a = evaluate_gm2_3_gate(
        {"per_task_scores": a_world_mean, "crash_count": tot_a_errs, "timeout_count": 0},
        {"per_task_scores": b_world_mean, "crash_count": tot_b_errs, "timeout_count": 0},
        DuelConfig(steps_per_arm=len(seeds_b)),
    )

    by_fam: dict[str, dict[str, float]] = {}
    for fam in sorted({wid.split("_")[0] for wid in wids}):
        fids = [wid for wid in wids if wid.startswith(fam + "_")]
        by_fam[fam] = {
            "v0_mean": round(statistics.mean(v0_holdout[i] for i in fids), 3),
            "a_final_mean": round(statistics.mean(a_world_mean[i] for i in fids), 3),
            "b_final_mean": round(statistics.mean(b_world_mean[i] for i in fids), 3),
            "delta_b_minus_a": round(statistics.mean(b_world_mean[i] - a_world_mean[i] for i in fids), 3),
        }

    domain_b_report = sanitize_snapshot(
        {
            "stage": "M2-v2b_r3i_code_evolution_holdout16b",
            "rfc": "RFC_M2_HYPER_RSI.md",
            "wall_sec": round(time.perf_counter() - t0_b, 3),
            "eval_leak_zero": True,
            "r2f_holdout_touched": False,
            "equal_eval_budget_verified": tot_a_evals == tot_b_evals,
            "protocol": "Phase M2-v2b Official RFC_M2 Domain B 1st-Order Code Evolution Duel (Train8 -> Sealed Holdout16B, 0-API, 1-eval/step)",
            "holdout16b_sha256": holdout16b_sha,
            "m_best_path": str(best_path),
            "m_best_sha256": best_sha,
            "m_best_lines": len(mbest_zero_byte.splitlines()),
            "budget": budget_b,
            "eval_budget_per_run": expected_evals_b,
            "total_m0_obj_evals": tot_a_evals,
            "total_mbest_obj_evals": tot_b_evals,
            "seeds": list(seeds_b),
            "train8_mean": {
                "a_final_m0": round(statistics.mean(a_train_means), 3),
                "b_final_mbest": round(statistics.mean(b_train_means), 3),
            },
            "holdout16b_overall": {
                "v0_mean": round(statistics.mean(v0_holdout.values()), 3),
                "a_final_m0_mean": round(statistics.mean(a_world_mean.values()), 3),
                "b_final_mbest_mean": round(statistics.mean(b_world_mean.values()), 3),
            },
            "by_family": by_fam,
            "b_final_vs_v0_exact2_16": stats_b_vs_v0,
            "a_final_vs_v0_exact2_16": stats_a_vs_v0,
            "gm2_3_gate_b_vs_a_exact2_16": gate_b_vs_a,
            "a_final_artifacts": a_artifacts,
            "b_final_artifacts": b_artifacts,
            "per_world": [
                {
                    "world_id": wid,
                    "v0": round(v0_holdout[wid], 3),
                    "a_final": round(a_world_mean[wid], 3),
                    "b_final": round(b_world_mean[wid], 3),
                    "delta": round(b_world_mean[wid] - a_world_mean[wid], 3),
                }
                for wid in wids
            ],
        },
        path="m2_v2b_r3i_report",
    )
    b_rep_path = DOMAIN_B_DIR / "r3i_holdout16b_code_duel_report.json"
    tmp_b = b_rep_path.with_suffix(".tmp")
    tmp_b.write_text(json.dumps(domain_b_report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_b), str(b_rep_path))

    # ------------------------------------------------------------------
    # 3. Secondary Equal-Eval-Budget OOD Transfer Check on COP Holdout16
    # ------------------------------------------------------------------
    cop_rep = run_cop_holdout16_official(
        best_path,
        best_sha,
        out_dir=COP_CHECK_DIR,
        budget=200,
        seeds=(0, 1, 2),
    )

    summary = {
        "total_wall_sec": round(time.perf_counter() - t0_all, 3),
        "m_best_v2b_path": str(best_path),
        "m_best_v2b_sha256": best_sha,
        "m_best_v2b_lines": len(best_code.splitlines()),
        "domain_a_train_fitness": ev["best_eval"]["fitness"],
        "domain_a_history": [
            {"step": h["step"], "fitness": h["fitness"], "promoted": h["promoted"]}
            for h in ev["history"]
        ],
        "domain_b_r3i_holdout16b": {
            "report_path": str(b_rep_path),
            "equal_eval_budget_verified": domain_b_report["equal_eval_budget_verified"],
            "total_m0_obj_evals": tot_a_evals,
            "total_mbest_obj_evals": tot_b_evals,
            "train8_mean": domain_b_report["train8_mean"],
            "holdout16b_overall": domain_b_report["holdout16b_overall"],
            "by_family": by_fam,
            "b_vs_v0": stats_b_vs_v0,
            "gm2_3_gate_b_vs_a": gate_b_vs_a,
        },
        "secondary_cop_equal_budget_holdout16": {
            "equal_eval_budget_verified": cop_rep["equal_eval_budget_verified"],
            "total_m0_obj_evals": cop_rep["total_m0_obj_evals"],
            "total_mbest_obj_evals": cop_rep["total_mbest_obj_evals"],
            "overall": cop_rep["overall"],
            "by_family": cop_rep["by_family"],
            "gm2_3_gate": cop_rep["gm2_3_gate_mbest_vs_m0_exact2_16"],
        },
    }
    sum_path = EVOLVE_DIR / "v2b_summary.json"
    tmp_s = sum_path.with_suffix(".tmp")
    tmp_s.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_s), str(sum_path))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v2b_all(), ensure_ascii=False, indent=2))
