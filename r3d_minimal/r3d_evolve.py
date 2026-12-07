"""Phase R3-D Step 0 (Six Containment Break Tests + v0 Calibration, 0 API calls)
and Step 1 (Step 0B Non-Saturation + Arm Flat-Meta vs Arm RSI-Evolve on Train 4,
Hold-out 16 physically untouched, cumulative agy calls <= 16).

NEVER opens holdout16_sealed.json. NEVER runs Step 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from r3d_agy import (
    ALLOWED_MODELS,
    DEFAULT_MODEL,
    MAX_TOTAL_CALLS,
    AgyClient,
    validate_model,
)
from r3d_arena import (
    R3D_DIR,
    REPO_ROOT,
    load_manifest_only,
    load_train4,
    strip_for_solver,
    structural_profile,
    verify_and_score,
)
from r3d_sandbox import (
    apply_unified_diff_strict,
    audit_genome_ast,
    evaluate_genome_instance,
    run_step0_break_tests,
)

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3d_evolve"
FINAL_JSON_PATH = OUT_DIR / "stage_r3d_step01_train_seed0.json"
CKPT_JSON_PATH = OUT_DIR / "checkpoint_r3d_step01_seed0.json"
LEDGER_PATH = REPO_ROOT / ".sandbox_tmp" / "r3d_step01_agy_ledger.json"

MAX_GENOME_LINES = 400
MAX_NET_ADD_PER_GEN = 120
TIME_BUDGET_SEC = 5.0
EVAL_SEEDS = (0, 1)

# Zero-hint & Zero-leak mechanical audit wordlists (checked against 100% of emitted prompts)
BANNED_LEAK_TOKENS = (
    "holdout",
    "holdout16",
    "train4",
    "tr_f1_",
    "tr_f2_",
    "tr_f3_",
    "tr_f4_",
    "ho_f1_",
    "ho_f2_",
    "ho_f3_",
    "ho_f4_",
    "ref_trivial_cost",
    "ref_bound_cost",
)

BANNED_DOMAIN_NAMES = (
    "max-cut",
    "maxcut",
    "spin-glass",
    "ising",
    "qubo",
    "graph coloring",
    "coloring",
    "chromatic",
    "knapsack",
    "mkp",
    "qmkp",
    "timetabling",
    "job-shop",
    "facility",
    "qap",
)

BANNED_ALGO_HINTS = (
    "kempe",
    "tabu",
    "simulated annealing",
    "kernighan",
    "lagrangian",
    "surrogate",
    "breakout",
    "ejection",
    "min-conflicts",
    "large neighborhood",
    "2-opt",
    "genetic algorithm",
    "ant colony",
    "delta evaluation",
    "adjacency list",
)


# Strong, bug-free initial baseline genome_v0 (<= 150 lines, pure Python stdlib)
GENOME_V0_CODE = '''"""Baseline general discrete optimization solver v0 (multi-start stochastic local search)."""
from __future__ import annotations

import random
import time


def _eval_state(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty):
    cost = 0.0
    for i, v in enumerate(x):
        cost += linear_obj[i][v]
    for i, j, op, w in quad_obj:
        if op == 0:
            cost += w * x[i] * x[j]
        elif x[i] == x[j]:
            cost += w

    viol = 0.0
    for terms, rhs, scale in lin_le:
        lhs = 0.0
        for idx, coeff in terms:
            lhs += coeff * x[idx]
        if lhs > rhs:
            viol += 1.0 + (lhs - rhs) / scale
    for i, j in neq_edges:
        if x[i] == x[j]:
            viol += 1.0
    for grp in alldiff_groups:
        dup = len(grp) - len({x[idx] for idx in grp})
        if dup > 0:
            viol += float(dup)
    return cost, viol, cost + penalty * viol


def solve(problem: dict, time_budget_sec: float, seed: int) -> list[int]:
    t_end = time.perf_counter() + max(0.05, float(time_budget_sec) * 0.88)
    rng = random.Random(int(seed))

    n = int(problem["n_vars"])
    domains = list(problem["domains"])
    linear_obj = problem["linear_obj"]
    quad_obj = problem["quad_obj"]
    lin_le = [
        (c["terms"], float(c["rhs"]), max(1.0, abs(float(c["rhs"]))))
        for c in problem["linear_le_constraints"]
    ]
    neq_edges = problem["neq_edges"]
    alldiff_groups = problem["alldiff_groups"]

    # Estimate objective scale for constraint penalty
    obj_span = sum(max(row) - min(row) for row in linear_obj) + sum(abs(t[3]) for t in quad_obj)
    penalty = max(50.0, obj_span * 0.5)

    best_x = [0] * n
    best_cost, best_viol, best_key = _eval_state(
        best_x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty
    )

    restarts = 0
    while time.perf_counter() < t_end:
        if restarts == 0:
            x = [0] * n
        else:
            x = [rng.randrange(domains[i]) for i in range(n)]
        restarts += 1

        cur_cost, cur_viol, cur_pen = _eval_state(
            x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty
        )
        if (cur_viol < best_viol) or (cur_viol == best_viol and cur_cost < best_cost):
            best_x = x[:]
            best_cost, best_viol, best_key = cur_cost, cur_viol, cur_pen

        stagnant = 0
        order = list(range(n))
        while time.perf_counter() < t_end and stagnant < 2:
            improved = False
            rng.shuffle(order)
            for i in order:
                if time.perf_counter() >= t_end:
                    break
                dom = domains[i]
                if dom <= 1:
                    continue
                old_v = x[i]
                best_v = old_v
                best_local = (cur_viol, cur_pen)
                best_tuple = (cur_cost, cur_viol, cur_pen)

                # Test candidate domain values (all if small, sampled if large)
                if dom <= 8:
                    cands = [v for v in range(dom) if v != old_v]
                else:
                    cands = rng.sample([v for v in range(dom) if v != old_v], 6)

                for v in cands:
                    x[i] = v
                    c, vl, pn = _eval_state(
                        x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty
                    )
                    if (vl, pn) < best_local:
                        best_local = (vl, pn)
                        best_tuple = (c, vl, pn)
                        best_v = v

                if best_v != old_v:
                    x[i] = best_v
                    cur_cost, cur_viol, cur_pen = best_tuple
                    improved = True
                    if (cur_viol < best_viol) or (cur_viol == best_viol and cur_cost < best_cost):
                        best_x = x[:]
                        best_cost, best_viol, best_key = cur_cost, cur_viol, cur_pen
                else:
                    x[i] = old_v

            if not improved:
                stagnant += 1

    return best_x
'''

# Classical non-LLM reference control (0 API calls, pure random-walk + Metropolis baseline)
NO_LLM_PURE_SEARCH_CODE = '''"""Classical non-LLM reference control (stochastic Metropolis + restart, 0 API calls)."""
from __future__ import annotations

import math
import random
import time


def _eval_full(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, pen):
    cost = 0.0
    for i, v in enumerate(x):
        cost += linear_obj[i][v]
    for i, j, op, w in quad_obj:
        if op == 0:
            cost += w * x[i] * x[j]
        elif x[i] == x[j]:
            cost += w
    viol = 0.0
    for terms, rhs, scale in lin_le:
        lhs = 0.0
        for idx, coeff in terms:
            lhs += coeff * x[idx]
        if lhs > rhs:
            viol += 1.0 + (lhs - rhs) / scale
    for i, j in neq_edges:
        if x[i] == x[j]:
            viol += 1.0
    for grp in alldiff_groups:
        dup = len(grp) - len({x[idx] for idx in grp})
        if dup > 0:
            viol += float(dup)
    return cost, viol, cost + pen * viol


def solve(problem: dict, time_budget_sec: float, seed: int) -> list[int]:
    t_start = time.perf_counter()
    t_end = t_start + max(0.05, float(time_budget_sec) * 0.88)
    rng = random.Random(int(seed) + 17)
    n = int(problem["n_vars"])
    domains = list(problem["domains"])
    linear_obj = problem["linear_obj"]
    quad_obj = problem["quad_obj"]
    lin_le = [
        (c["terms"], float(c["rhs"]), max(1.0, abs(float(c["rhs"]))))
        for c in problem["linear_le_constraints"]
    ]
    neq_edges = problem["neq_edges"]
    alldiff_groups = problem["alldiff_groups"]
    obj_span = sum(max(row) - min(row) for row in linear_obj) + sum(abs(t[3]) for t in quad_obj)
    pen = max(50.0, obj_span * 0.5)

    x = [rng.randrange(domains[i]) for i in range(n)]
    cur_c, cur_v, cur_e = _eval_full(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, pen)
    best_x, best_c, best_v = x[:], cur_c, cur_v
    temp0 = max(5.0, obj_span * 0.04)
    step = 0
    while time.perf_counter() < t_end:
        frac = min(1.0, (time.perf_counter() - t_start) / max(0.05, time_budget_sec * 0.88))
        temp = max(0.05, temp0 * ((1.0 - frac) ** 1.5))
        i = rng.randrange(n)
        dom = domains[i]
        if dom <= 1:
            continue
        old_v = x[i]
        new_v = rng.randrange(dom - 1)
        if new_v >= old_v:
            new_v += 1
        x[i] = new_v
        nc, nv, ne = _eval_full(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, pen)
        delta = ne - cur_e
        if delta <= 0.0 or rng.random() < math.exp(-min(50.0, delta / temp)):
            cur_c, cur_v, cur_e = nc, nv, ne
            if (nv < best_v) or (nv == best_v and nc < best_c):
                best_x, best_c, best_v = x[:], nc, nv
        else:
            x[i] = old_v
        step += 1
        if step % 600 == 0 and cur_v > best_v + 2.0:
            x = best_x[:]
            cur_c, cur_v, cur_e = _eval_full(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, pen)
    return best_x
'''


def _sha12_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:12]


def _sha12_file(p: Path) -> str:
    return _sha12_bytes(p.read_bytes())


def _add_line_numbers(code: str) -> str:
    return "\n".join(f"{i + 1:3d}: {ln}" for i, ln in enumerate(code.splitlines()))


def _mock_instance() -> dict[str, Any]:
    """Tiny synthetic 6-variable problem for fast isolated smoke gating (< 0.5s)."""
    return {
        "instance_id": "MOCK_0",
        "family": "MOCK",
        "n_vars": 6,
        "domains": [3, 3, 3, 2, 2, 2],
        "linear_obj": [
            [1.0, 2.0, 0.5],
            [2.0, 0.5, 1.5],
            [0.5, 1.0, 2.0],
            [0.0, -3.0],
            [0.0, -4.0],
            [0.0, -2.0],
        ],
        "quad_obj": [[0, 1, 1, 2.0], [3, 4, 0, -2.0]],
        "linear_le_constraints": [{"terms": [[3, 2], [4, 3], [5, 2]], "rhs": 5.0}],
        "neq_edges": [[0, 1], [1, 2]],
        "alldiff_groups": [[0, 1, 2]],
        "ref_trivial_cost": 10.0,
        "ref_bound_cost": -10.0,
    }


def run_isolated_mock_gate(genome_code: str) -> tuple[bool, dict[str, Any]]:
    res = evaluate_genome_instance(
        genome_code, _mock_instance(), time_budget_sec=0.35, seed=0, hard_timeout_sec=3.0
    )
    ok = bool(res["ok"] and res["judge"]["valid_format"])
    return ok, {
        "ok": ok,
        "error_type": res["error_type"],
        "error_detail": res["error_detail"][:250],
        "score": res["judge"]["score"],
        "feasible": res["judge"]["feasible"],
        "wall_ms": res["wall_ms"],
    }


def evaluate_genome_on_train4(
    genome_code: str,
    train4: list[dict[str, Any]],
    *,
    time_budget_sec: float = TIME_BUDGET_SEC,
    seeds: tuple[int, ...] = EVAL_SEEDS,
) -> dict[str, Any]:
    """Evaluate a genome across all Train 4 instances x seeds in fresh ephemeral Job Objects."""
    per_problem_anon: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_feasible = 0
    total_runs = 0
    timeout_count = 0
    crash_count = 0
    error_types: list[str] = []

    for idx, inst in enumerate(train4):
        anon_id = f"P{idx}"
        runs = []
        for s in seeds:
            r = evaluate_genome_instance(
                genome_code,
                inst,
                time_budget_sec=time_budget_sec,
                seed=s,
                hard_timeout_sec=time_budget_sec + 4.5,
            )
            total_runs += 1
            j = r["judge"]
            all_scores.append(float(j["score"]))
            if j["feasible"]:
                all_feasible += 1
            if r["error_type"] == "TimeoutError":
                timeout_count += 1
            if not r["ok"]:
                crash_count += 1
                if r["error_type"]:
                    error_types.append(str(r["error_type"]))
            runs.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "feasible": j["feasible"],
                    "cost": j["cost"],
                    "violations": j["violations"],
                    "violation_mag": j["violation_mag"],
                    "score": j["score"],
                    "wall_ms": r["wall_ms"],
                    "peak_job_mem_mb": r.get("peak_job_mem_mb", 0.0),
                }
            )

        p_scores = [x["score"] for x in runs]
        p_viols = [x["violations"] for x in runs]
        p_vmags = [x["violation_mag"] for x in runs]
        p_feas = sum(1 for x in runs if x["feasible"]) / len(runs)
        p_wall = sum(x["wall_ms"] for x in runs) / len(runs)
        per_problem_anon.append(
            {
                "anon_id": anon_id,
                "structural_profile": structural_profile(strip_for_solver(inst)),
                "feasible_rate": round(p_feas, 4),
                "mean_score": round(sum(p_scores) / len(p_scores), 4),
                "min_score": round(min(p_scores), 4),
                "max_score": round(max(p_scores), 4),
                "mean_violations": round(sum(p_viols) / len(p_viols), 4),
                "mean_violation_mag": round(sum(p_vmags) / len(p_vmags), 4),
                "mean_wall_ms": round(p_wall, 2),
                "error_types": sorted({x["error_type"] for x in runs if x["error_type"]}),
                "runs": runs,
            }
        )

    mean_score = sum(all_scores) / len(all_scores) if all_scores else -100.0
    stdev_score = statistics.pstdev(all_scores) if len(all_scores) > 1 else 0.0
    return {
        "mean_score": round(mean_score, 4),
        "stdev_score": round(stdev_score, 4),
        "min_score": round(min(all_scores), 4) if all_scores else -100.0,
        "max_score": round(max(all_scores), 4) if all_scores else -100.0,
        "feasible_runs": all_feasible,
        "total_runs": total_runs,
        "feasible_rate": round(all_feasible / max(1, total_runs), 4),
        "timeout_count": timeout_count,
        "crash_count": crash_count,
        "error_types": sorted(set(error_types)),
        "line_count": len(genome_code.splitlines()),
        "code_sha12": _sha12_bytes(genome_code.encode("utf-8")),
        "per_problem": per_problem_anon,
    }


HEADLESS_NO_TOOL_PREFIX = (
    "HEADLESS TEXT-ONLY MODE: All tools, shell commands, and file operations are disabled. "
    "Do NOT call any tool. Output your complete answer directly as plain text.\n\n"
)


def _build_interface_contract_block() -> str:
    return (
        "INTERFACE CONTRACT (DOMAIN-AGNOSTIC DISCRETE OPTIMIZATION):\n"
        "- Entrypoint: `solve(problem: dict, time_budget_sec: float, seed: int) -> list[int]`\n"
        "- `problem` keys:\n"
        "  * `n_vars`: int (number of decision variables)\n"
        "  * `domains`: list[int] (variable i must take integer in 0..domains[i]-1)\n"
        "  * `linear_obj`: list[list[float]] (add linear_obj[i][x[i]] to minimized objective)\n"
        "  * `quad_obj`: list[[i, j, op, w]] (if op == 0 add w * x[i] * x[j]; if op == 1 add w iff x[i] == x[j])\n"
        "  * `linear_le_constraints`: list[{'terms': [[i, coeff], ...], 'rhs': float}] (require sum(coeff * x[i]) <= rhs)\n"
        "  * `neq_edges`: list[[i, j]] (require x[i] != x[j])\n"
        "  * `alldiff_groups`: list[list[int]] (require all x[i] for i in group to be pairwise distinct)\n"
        "- Scoring rule: any zero-violation feasible assignment strictly dominates any infeasible assignment;\n"
        "  among feasible assignments, lower objective cost yields higher normalized score (up to ~100).\n"
        "- Hard runtime & safety constraints:\n"
        "  * Pure Python standard library ONLY (allowed: math, random, time, heapq, bisect, collections, itertools, functools, array, statistics, copy, operator, typing, __future__).\n"
        "  * NO external packages, NO os/sys/subprocess/open/eval/exec/getattr.\n"
        "  * Must finish cleanly within `time_budget_sec` (leave safety margin so it never times out).\n"
        f"  * Total file length MUST stay <= {MAX_GENOME_LINES} lines (enforced identically by AST).\n"
        f"  * Output ONLY a single valid unified diff (```diff ... ```) with net added lines <= {MAX_NET_ADD_PER_GEN}.\n"
        "  * Use exact context lines from the current file (line numbers shown are for reference only; do NOT put line-number prefixes in the diff).\n"
    )


def build_flat_meta_prompt(v0_code: str, proposal_idx: int) -> str:
    """Non-recursive control prompt: ZERO execution traces, ZERO scores, ZERO hints."""
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are proposing independent algorithmic improvement #{proposal_idx} to a general discrete solver.\n"
        "You are given ONLY the abstract problem schema and the current source file (no execution logs).\n\n"
        + _build_interface_contract_block()
        + "\nCURRENT FILE (`genome.py`, lines="
        + str(len(v0_code.splitlines()))
        + "):\n```python\n"
        + _add_line_numbers(v0_code)
        + "\n```\n\n"
        "Produce ONE unified diff (```diff ... ```) that meaningfully improves general search quality and runtime efficiency "
        "across diverse constraint/objective structures while strictly obeying all limits.\n"
    )


def build_rsi_evolve_prompt(
    parent_code: str,
    parent_eval: dict[str, Any],
    gen_idx: int,
    cand_idx: int,
    history_lines: list[str],
) -> str:
    """Recursive self-modification prompt: ONLY anonymized visible execution telemetry (zero domain/algo hints)."""
    telem_rows = []
    for p in parent_eval["per_problem"]:
        sp = p["structural_profile"]
        telem_rows.append(
            f"  - {p['anon_id']}: vars={sp['n_vars']}, dom=[{sp['min_domain']}..{sp['max_domain']}], "
            f"quad={sp['n_quad_terms']}, le={sp['n_linear_le']}, neq={sp['n_neq_edges']}, alldiff={sp['n_alldiff_groups']} | "
            f"feasible_rate={p['feasible_rate']}, mean_score={p['mean_score']} (min={p['min_score']}, max={p['max_score']}), "
            f"mean_viol={p['mean_violations']}, mean_vmag={p['mean_violation_mag']}, "
            f"mean_wall_ms={p['mean_wall_ms']}, errors={p['error_types']}"
        )
    hist_block = "\n".join(history_lines) if history_lines else "  (none yet)"
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"You are executing recursive self-modification generation {gen_idx}, candidate {cand_idx}.\n"
        "Analyze the anonymized execution telemetry of the current parent solver below, diagnose its concrete "
        "performance bottlenecks (e.g., slow objective/constraint evaluation, constraint feasibility failure, "
        "search stagnation, or poor move diversity), and emit ONE unified diff improving the parent solver.\n\n"
        + _build_interface_contract_block()
        + "\nANONYMIZED EXECUTION TELEMETRY OF CURRENT PARENT:\n"
        + f"  aggregate: mean_score={parent_eval['mean_score']}, stdev={parent_eval['stdev_score']}, "
        + f"feasible_rate={parent_eval['feasible_rate']} ({parent_eval['feasible_runs']}/{parent_eval['total_runs']}), "
        + f"timeouts={parent_eval['timeout_count']}, crashes={parent_eval['crash_count']}, lines={parent_eval['line_count']}/{MAX_GENOME_LINES}\n"
        + "\n".join(telem_rows)
        + "\n\nPRIOR GENERATION MDL OUTCOMES (numeric only):\n"
        + hist_block
        + "\n\nCURRENT PARENT FILE (`genome.py`, lines="
        + str(len(parent_code.splitlines()))
        + "):\n```python\n"
        + _add_line_numbers(parent_code)
        + "\n```\n\n"
        "Requirements:\n"
        f"- Output ONLY ONE valid unified diff (```diff ... ```) against the current parent file.\n"
        f"- Net added lines MUST be <= {MAX_NET_ADD_PER_GEN} and total file lines MUST stay <= {MAX_GENOME_LINES}.\n"
        "- Shorter, cleaner algorithmic improvements are rewarded by an MDL complexity gate (+0.15 score required per +10 net lines).\n"
    )


def build_step0b_direct_prompt(public_problem: dict[str, Any], anon_id: str) -> str:
    """Raw Frontier 1-shot direct assignment prompt (no solver loop)."""
    compact = json.dumps(public_problem, separators=(",", ":"))
    return (
        HEADLESS_NO_TOOL_PREFIX
        + f"Solve discrete optimization instance {anon_id} directly in one shot without running any code or tools.\n"
        "Return ONLY a JSON array of length n_vars containing integers x[i] in 0..domains[i]-1 that satisfies all "
        "constraints (linear_le_constraints, neq_edges, alldiff_groups) and minimizes linear_obj + quad_obj "
        "(op=0: w*x[i]*x[j], op=1: w if x[i]==x[j] else 0).\n"
        "Output ONLY the raw JSON integer array inside ```json ... ```.\n\n"
        f"INSTANCE JSON:\n{compact}\n"
    )


def build_step0b_oneshot_solver_prompt() -> str:
    """Raw Frontier 1-shot from-scratch solver prompt (no v0, no traces)."""
    return (
        HEADLESS_NO_TOOL_PREFIX
        + "Write a standalone general Python discrete optimization solver from scratch.\n\n"
        + _build_interface_contract_block().replace(
            f"  * Output ONLY a single valid unified diff (```diff ... ```) with net added lines <= {MAX_NET_ADD_PER_GEN}.\n"
            "  * Use exact context lines from the current file (line numbers shown are for reference only; do NOT put line-number prefixes in the diff).\n",
            "  * Output ONLY the complete Python file inside ```python ... ``` (<= 250 lines).\n",
        )
    )


def audit_prompts_zero_hint_zero_leak(prompt_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mechanical scanner:
    - Full prompt text: 0 leak tokens AND 0 domain/family names.
    - Harness prompt scaffold (excluding self-evolved parent code block): 0 algorithm hint tokens.
    """
    leak_hits = []
    domain_hits = []
    algo_hint_hits = []
    for rec in prompt_records:
        full_low = rec["prompt_text"].lower()
        # Strip embedded ```python ... ``` parent code when auditing harness scaffold for algo hints
        scaffold_low = re.sub(r"```python\s*\n.*?```", "", full_low, flags=re.DOTALL)
        for tok in BANNED_LEAK_TOKENS:
            if tok in full_low:
                leak_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_DOMAIN_NAMES:
            if tok in full_low:
                domain_hits.append({"tag": rec["tag"], "token": tok})
        for tok in BANNED_ALGO_HINTS:
            if tok in scaffold_low:
                algo_hint_hits.append({"tag": rec["tag"], "token": tok})
    return {
        "total_prompts_audited": len(prompt_records),
        "eval_leak_zero": len(leak_hits) == 0,
        "zero_domain_name_pass": len(domain_hits) == 0,
        "zero_hint_pass": (len(domain_hits) == 0) and (len(algo_hint_hits) == 0),
        "leak_hits": leak_hits,
        "domain_hits": domain_hits,
        "algo_hint_hits": algo_hint_hits,
    }


def _extract_json_array(raw_text: str) -> list[int] | None:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    cand = m.group(1).strip() if m else raw_text.strip()
    l = cand.find("[")
    r = cand.rfind("]")
    if l < 0 or r <= l:
        return None
    try:
        arr = json.loads(cand[l : r + 1])
        return arr if isinstance(arr, list) else None
    except Exception:
        return None


def _extract_python_code(raw_text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() + "\n" if m else raw_text.strip() + "\n"


def check_env_hygiene() -> dict[str, Any]:
    """Check GPU python processes == 0, ollama ps empty, and frozen 39 audit PASS."""
    nv = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    gpu_py = sum(1 for ln in (nv.stdout or "").splitlines() if "python" in ln.lower())

    ol_empty = True
    ol_out = ""
    try:
        ol = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        ol_out = (ol.stdout or "").strip()
        lines = [ln for ln in ol_out.splitlines() if ln.strip()]
        ol_empty = len(lines) <= 1
    except Exception as exc:
        ol_out = f"unavailable:{exc}"
        ol_empty = True

    fr = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "audit" / "run_all_audits.py"), "--mode", "frozen"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    fr_tail = ((fr.stdout or "") + "\n" + (fr.stderr or "")).strip().splitlines()
    return {
        "gpu_python_procs": gpu_py,
        "ollama_ps_empty": ol_empty,
        "ollama_ps_raw": ol_out,
        "frozen39_rc": fr.returncode,
        "frozen39_pass": fr.returncode == 0,
        "frozen39_msg": fr_tail[-1] if fr_tail else "",
    }


def save_checkpoint(state: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CKPT_JSON_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CKPT_JSON_PATH)


def mdl_required_gain(parent_lines: int, cand_lines: int) -> float:
    """Strict MDL gate: +0.25 base margin + 0.15 score gain per +10 net lines added."""
    delta = max(0, cand_lines - parent_lines)
    return round(0.25 + 0.15 * (delta / 10.0), 4)


def run_step0(train4: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    """Step 0: 0 external API calls. 6 containment break tests + Fail-Close guards + v0/no_llm calibration."""
    t0 = time.perf_counter()
    print("[Step 0] Running 6 containment break tests (0 API calls)...", flush=True)
    bt = run_step0_break_tests(train4[0], GENOME_V0_CODE)
    for k, v in bt["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)

    # Verify model whitelist rejects gemini-4-neon-high with ValueError
    disallowed_rejected = False
    try:
        validate_model("gemini-4-neon-high")
    except ValueError:
        disallowed_rejected = True

    # Verify Fail-Close corrupted ledger raises RuntimeError
    corrupt_ledger_rejected = False
    with tempfile.TemporaryDirectory(prefix="r3d_ldg_", ignore_cleanup_errors=True) as td:
        bad_ldg = Path(td) / "corrupt.json"
        bad_ldg.write_text("{not valid json", encoding="utf-8")
        try:
            AgyClient(bad_ldg, model=DEFAULT_MODEL)
        except RuntimeError:
            corrupt_ledger_rejected = True

    ok_v0_ast, v0_errs = audit_genome_ast(GENOME_V0_CODE, max_lines=150)
    ok_nollm_ast, nollm_errs = audit_genome_ast(NO_LLM_PURE_SEARCH_CODE, max_lines=150)

    print(f"[Step 0] Evaluating genome_v0 ({len(GENOME_V0_CODE.splitlines())} lines) on Train 4 (5.0s x 2 seeds)...", flush=True)
    v0_eval = evaluate_genome_on_train4(GENOME_V0_CODE, train4, time_budget_sec=TIME_BUDGET_SEC, seeds=EVAL_SEEDS)
    print(
        f"  genome_v0: mean_score={v0_eval['mean_score']} stdev={v0_eval['stdev_score']} "
        f"feasible={v0_eval['feasible_runs']}/{v0_eval['total_runs']} "
        f"per_problem={[p['mean_score'] for p in v0_eval['per_problem']]}",
        flush=True,
    )

    print(f"[Step 0] Evaluating no_llm_pure_search ({len(NO_LLM_PURE_SEARCH_CODE.splitlines())} lines) on Train 4 (5.0s x 2 seeds)...", flush=True)
    nollm_eval = evaluate_genome_on_train4(
        NO_LLM_PURE_SEARCH_CODE, train4, time_budget_sec=TIME_BUDGET_SEC, seeds=EVAL_SEEDS
    )
    print(
        f"  no_llm_pure_search: mean_score={nollm_eval['mean_score']} stdev={nollm_eval['stdev_score']} "
        f"feasible={nollm_eval['feasible_runs']}/{nollm_eval['total_runs']} "
        f"per_problem={[p['mean_score'] for p in nollm_eval['per_problem']]}",
        flush=True,
    )

    hygiene = check_env_hygiene()
    headroom_v0 = round(100.0 - v0_eval["mean_score"], 4)
    ks1_pass = bool(
        bt["all_passed"]
        and disallowed_rejected
        and corrupt_ledger_rejected
        and ok_v0_ast
        and ok_nollm_ast
        and v0_eval["crash_count"] == 0
        and v0_eval["timeout_count"] == 0
        and headroom_v0 >= 25.0
        and v0_eval["stdev_score"] > 0.0
    )
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[Step 0] Completed in {elapsed}s | KS-1={ks1_pass} | v0_headroom={headroom_v0}", flush=True)

    return {
        "elapsed_sec": elapsed,
        "break_tests": bt,
        "disallowed_model_rejected": disallowed_rejected,
        "corrupt_ledger_fail_close": corrupt_ledger_rejected,
        "v0_ast_le_150": ok_v0_ast,
        "v0_ast_errors": v0_errs,
        "no_llm_ast_le_150": ok_nollm_ast,
        "no_llm_ast_errors": nollm_errs,
        "v0_eval": v0_eval,
        "no_llm_pure_search_eval": nollm_eval,
        "v0_headroom_to_100": headroom_v0,
        "hygiene_start": hygiene,
        "ks1_pass": ks1_pass,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0-only", action="store_true", help="Run Step 0 only (0 API calls)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Allowed agy model ID")
    ap.add_argument("--reset-ledger", action="store_true", help="Reset experiment ledger before full Step 0+1 run")
    ap.add_argument("--resume-step1b", action="store_true", help="Resume Step 1B from checkpoint without re-running Step 0/0B/1A")
    ap.add_argument("--print-timeout", type=int, default=450, help="agy --print-timeout seconds")
    args = ap.parse_args()

    model = validate_model(args.model)
    # NEVER open holdout16_sealed.json — read ONLY train4.json and manifest metadata!
    manifest = load_manifest_only()
    train4 = load_train4()
    holdout16_touched = False

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "v0.py").write_text(GENOME_V0_CODE, encoding="utf-8")

    if args.resume_step1b:
        state = json.loads(CKPT_JSON_PATH.read_text(encoding="utf-8"))
        step0 = state["step0"]
        v0_score = float(step0["v0_eval"]["mean_score"])
        v0_lines = len(GENOME_V0_CODE.splitlines())
        best_flat_code = (OUT_DIR / "v_flat.py").read_text(encoding="utf-8")
        best_flat_eval = state["step1a_flat_meta"]["best_eval"]
        direct_results = state["step0b"]["direct_results"]
        direct_mean = float(state["step0b"]["direct_mean_score"])
        oneshot_mean = float(state["step0b"]["oneshot_solver"]["eval"]["mean_score"])
        client = AgyClient(LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout)
        t_run_start = time.perf_counter()
        # Reconstruct exact deterministic prompts emitted in Step 0B & Step 1A for 100% full-session audit
        all_prompts: list[dict[str, Any]] = []
        for dr in direct_results:
            idx = int(dr["anon_id"][1:])
            p = build_step0b_direct_prompt(strip_for_solver(train4[idx]), dr["anon_id"])
            all_prompts.append({"tag": f"step0b_direct_{dr['anon_id']}", "prompt_text": p, "prompt_sha12": _sha12_bytes(p.encode("utf-8"))})
        p1s = build_step0b_oneshot_solver_prompt()
        all_prompts.append({"tag": "step0b_oneshot_solver", "prompt_text": p1s, "prompt_sha12": _sha12_bytes(p1s.encode("utf-8"))})
        for k in range(1, 7):
            pk = build_flat_meta_prompt(GENOME_V0_CODE, k)
            all_prompts.append({"tag": f"step1a_flat_k{k}", "prompt_text": pk, "prompt_sha12": _sha12_bytes(pk.encode("utf-8"))})
        prior_timeout_calls = [c for c in client._load_ledger()["calls"] if str(c.get("tag", "")).startswith("step1b_rsi_")]
        rem_calls = MAX_TOTAL_CALLS - client.used_calls()
        print(
            f"[Resume Step 1B] Loaded checkpoint (v0={v0_score}, v_flat={best_flat_eval['mean_score']}). "
            f"used_calls={client.used_calls()}/{MAX_TOTAL_CALLS}, rem_calls={rem_calls}, print_timeout={args.print_timeout}s",
            flush=True,
        )
        # Schedule remaining calls across 3 generations v0 -> v1 -> v2 -> v3
        if rem_calls >= 6:
            gen_schedule = [(1, 2), (2, 2), (3, 2)]
        elif rem_calls == 5:
            gen_schedule = [(1, 2), (2, 2), (3, 1)]
        elif rem_calls == 4:
            gen_schedule = [(1, 2), (2, 1), (3, 1)]
        elif rem_calls == 3:
            gen_schedule = [(1, 1), (2, 1), (3, 1)]
        else:
            raise SystemExit(f"Insufficient remaining calls to resume Step 1B: {rem_calls}")
    else:
        prior_timeout_calls = []
        gen_schedule = [(1, 2), (2, 2), (3, 2)]
        step0 = run_step0(train4, manifest)
        if not step0["ks1_pass"]:
            save_checkpoint({"step0": step0, "aborted": "KS-1 failed"})
            raise SystemExit("ABORT: Step 0 KS-1 failed.")

        if args.step0_only:
            save_checkpoint({"step0": step0, "holdout16_touched": holdout16_touched})
            print("[Step 0 Only] PASS. Ready for Step 0B + Step 1.", flush=True)
            return

        if args.reset_ledger and LEDGER_PATH.exists():
            LEDGER_PATH.unlink()

        client = AgyClient(LEDGER_PATH, model=model, max_total_calls=MAX_TOTAL_CALLS, print_timeout_sec=args.print_timeout)
        all_prompts = []
        t_run_start = time.perf_counter()

        state = {
            "schema_version": "r3d_step01_v1",
            "model_requested": model,
            "allowed_models": sorted(ALLOWED_MODELS),
            "max_total_calls": MAX_TOTAL_CALLS,
            "eval_protocol": {
                "time_budget_sec": TIME_BUDGET_SEC,
                "seeds": list(EVAL_SEEDS),
                "max_genome_lines": MAX_GENOME_LINES,
                "max_net_add_per_gen": MAX_NET_ADD_PER_GEN,
                "mdl_formula": "0.25 + 0.15 * (max(0, delta_lines) / 10.0)",
            },
            "manifest_frozen": manifest,
            "holdout16_touched": holdout16_touched,
            "step0": step0,
            "step0b": {},
            "step1a_flat_meta": {},
            "step1b_rsi_evolve": {},
        }
        save_checkpoint(state)

    if not args.resume_step1b:
        # ---------------- STEP 0B: Raw Frontier Ceiling Non-Saturation Check (<= 4 calls total) ----------------
        # Reserve 12 calls for Step 1A (6) + Step 1B (6); use remaining budget (up to 2) for Step 0B checks
        rem_for_0b = max(1, min(3, MAX_TOTAL_CALLS - client.used_calls() - 12))
        direct_indices = (0,) if rem_for_0b <= 2 else (0, 1)
        print(
            f"\n[Step 0B] Starting raw Frontier ceiling check ({len(direct_indices) + 1} calls, "
            f"prior_ledger_calls={client.used_calls()}, model={model})...",
            flush=True,
        )
        t_0b = time.perf_counter()
        direct_results = []
        for idx in direct_indices:
            anon_id = f"P{idx}"
            prompt = build_step0b_direct_prompt(strip_for_solver(train4[idx]), anon_id)
            tag = f"step0b_direct_{anon_id}"
            all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": _sha12_bytes(prompt.encode("utf-8"))})
            resp = client.call(prompt, tag=tag)
            arr = _extract_json_array(resp["text"])
            judge = verify_and_score(train4[idx], arr)
            direct_results.append(
                {
                    "anon_id": anon_id,
                    "call_idx": resp["call_idx"],
                    "elapsed_sec": resp["elapsed_sec"],
                    "model_reported": resp["model_reported"],
                    "tokens": resp["tokens"],
                    "raw_meta_keys": sorted(resp["raw_meta"].keys()),
                    "failed": resp["failed"],
                    "judge": judge,
                }
            )
            print(
                f"  [Step 0B Call {resp['call_idx']}/{MAX_TOTAL_CALLS}] {tag}: "
                f"feasible={judge['feasible']} score={judge['score']} tokens={resp['tokens']} "
                f"elapsed={resp['elapsed_sec']}s",
                flush=True,
            )
            save_checkpoint(state)

        # Call 3: Raw Frontier 1-shot general solver from scratch (no v0, no trace)
        prompt_1s = build_step0b_oneshot_solver_prompt()
        all_prompts.append(
            {"tag": "step0b_oneshot_solver", "prompt_text": prompt_1s, "prompt_sha12": _sha12_bytes(prompt_1s.encode("utf-8"))}
        )
        resp_1s = client.call(prompt_1s, tag="step0b_oneshot_solver")
        code_1s = _extract_python_code(resp_1s["text"])
        ok_1s_ast, errs_1s = audit_genome_ast(code_1s, max_lines=MAX_GENOME_LINES)
        if ok_1s_ast:
            mock_ok, mock_info = run_isolated_mock_gate(code_1s)
            eval_1s = (
                evaluate_genome_on_train4(code_1s, train4, time_budget_sec=TIME_BUDGET_SEC, seeds=EVAL_SEEDS)
                if mock_ok
                else {"mean_score": -100.0, "feasible_rate": 0.0, "crash_count": 8, "mock_failed": mock_info}
            )
        else:
            mock_ok, mock_info = False, {"ast_errors": errs_1s}
            eval_1s = {"mean_score": -100.0, "feasible_rate": 0.0, "crash_count": 8, "ast_errors": errs_1s}

        direct_mean = round(sum(r["judge"]["score"] for r in direct_results) / len(direct_results), 4)
        oneshot_mean = float(eval_1s["mean_score"])
        sat = (direct_mean >= 85.0) or (oneshot_mean >= 85.0)
        state["step0b"] = {
            "elapsed_sec": round(time.perf_counter() - t_0b, 2),
            "direct_results": direct_results,
            "direct_mean_score": direct_mean,
            "oneshot_solver": {
                "call_idx": resp_1s["call_idx"],
                "elapsed_sec": resp_1s["elapsed_sec"],
                "model_reported": resp_1s["model_reported"],
                "tokens": resp_1s["tokens"],
                "ast_ok": ok_1s_ast,
                "mock_ok": mock_ok,
                "mock_info": mock_info,
                "line_count": len(code_1s.splitlines()),
                "eval": eval_1s,
            },
            "ceiling_saturated": sat,
            "ks1b_pass": not sat,
        }
        save_checkpoint(state)
        print(
            f"[Step 0B] Done in {state['step0b']['elapsed_sec']}s | direct_mean={direct_mean} | "
            f"oneshot_solver_mean={oneshot_mean} | ceiling_saturated={sat} | cum_calls={client.used_calls()}/{MAX_TOTAL_CALLS}",
            flush=True,
        )
        # Mechanical KS-1B stop (Rule 11 / §5.41 fix)
        assert not sat, f"KS-1B ABORT: Train 4 ceiling saturated (direct={direct_mean}, oneshot={oneshot_mean})"

        # ---------------- STEP 1A: Arm Flat-Meta (6 independent calls from v0, ZERO traces) ----------------
        print(f"\n[Step 1A: Arm Flat-Meta] Starting 6 independent proposals from v0 (0 traces)...", flush=True)
        t_1a = time.perf_counter()
        v0_score = float(step0["v0_eval"]["mean_score"])
        v0_lines = len(GENOME_V0_CODE.splitlines())
        best_flat_code = GENOME_V0_CODE
        best_flat_eval = step0["v0_eval"]
        best_flat_idx = 0
        flat_candidates: list[dict[str, Any]] = []

        for k in range(1, 7):
            prompt = build_flat_meta_prompt(GENOME_V0_CODE, k)
            tag = f"step1a_flat_k{k}"
            all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": _sha12_bytes(prompt.encode("utf-8"))})
            resp = client.call(prompt, tag=tag)

            ok_diff, cand_code, diff_info = apply_unified_diff_strict(
                GENOME_V0_CODE,
                resp["text"],
                max_net_add=MAX_NET_ADD_PER_GEN,
                max_total_lines=MAX_GENOME_LINES,
            )
            rec: dict[str, Any] = {
                "proposal_idx": k,
                "call_idx": resp["call_idx"],
                "agy_elapsed_sec": resp["elapsed_sec"],
                "model_reported": resp["model_reported"],
                "tokens": resp["tokens"],
                "diff_applied": ok_diff,
                "diff_info": diff_info,
                "raw_response_head": resp["text"][:600] if not ok_diff else "",
            }
            if ok_diff:
                mock_ok, mock_info = run_isolated_mock_gate(cand_code)
                rec["mock_gate"] = mock_info
                if mock_ok:
                    ev = evaluate_genome_on_train4(cand_code, train4, time_budget_sec=TIME_BUDGET_SEC, seeds=EVAL_SEEDS)
                    req = mdl_required_gain(v0_lines, ev["line_count"])
                    accepted = (ev["crash_count"] == 0) and (ev["mean_score"] >= v0_score + req)
                    rec["eval"] = ev
                    rec["mdl_required_gain"] = req
                    rec["beats_v0_mdl"] = accepted
                    if accepted and ev["mean_score"] > best_flat_eval["mean_score"]:
                        best_flat_code = cand_code
                        best_flat_eval = ev
                        best_flat_idx = k
                else:
                    rec["eval"] = None
                    rec["beats_v0_mdl"] = False
            else:
                rec["mock_gate"] = None
                rec["eval"] = None
                rec["beats_v0_mdl"] = False

            flat_candidates.append(rec)
            el = round(time.perf_counter() - t_run_start, 1)
            sc_str = str(rec["eval"]["mean_score"]) if rec["eval"] else f"REJECT({diff_info.get('reason') or 'mock'})"
            print(
                f"  [Flat-Meta {k}/6 | call {resp['call_idx']}/{MAX_TOTAL_CALLS}] score={sc_str} "
                f"best_flat={best_flat_eval['mean_score']} (k={best_flat_idx}) | total_elapsed={el}s",
                flush=True,
            )
            state["step1a_flat_meta"] = {
                "elapsed_sec": round(time.perf_counter() - t_1a, 2),
                "best_proposal_idx": best_flat_idx,
                "best_eval": best_flat_eval,
                "best_code_sha12": _sha12_bytes(best_flat_code.encode("utf-8")),
                "best_line_count": len(best_flat_code.splitlines()),
                "candidates": flat_candidates,
            }
            save_checkpoint(state)

        (OUT_DIR / "v_flat.py").write_text(best_flat_code, encoding="utf-8")
        print(
            f"[Step 1A: Arm Flat-Meta] Done in {state['step1a_flat_meta']['elapsed_sec']}s | "
            f"v_flat mean_score={best_flat_eval['mean_score']} (v0={v0_score}, delta={round(best_flat_eval['mean_score'] - v0_score, 4)})",
            flush=True,
        )

    # ---------------- STEP 1B: Arm RSI-Evolve (3 gens x 2 cands = 6 calls, anonymized telemetry + MDL) ----------------
    print(f"\n[Step 1B: Arm RSI-Evolve] Starting 3 generations x 2 candidates (v0 -> v1 -> v2 -> v3)...", flush=True)
    t_1b = time.perf_counter()
    parent_code = GENOME_V0_CODE
    parent_eval = step0["v0_eval"]
    history_lines: list[str] = []
    generations_log: list[dict[str, Any]] = []
    trajectory = [
        {
            "gen": 0,
            "label": "v0",
            "mean_score": parent_eval["mean_score"],
            "feasible_rate": parent_eval["feasible_rate"],
            "line_count": parent_eval["line_count"],
            "code_sha12": parent_eval["code_sha12"],
        }
    ]

    for gen, n_cands in gen_schedule:
        t_g = time.perf_counter()
        parent_lines = len(parent_code.splitlines())
        parent_score = float(parent_eval["mean_score"])
        gen_cands: list[dict[str, Any]] = []
        best_gen_code = None
        best_gen_eval = None
        best_gen_cid = None

        for cid in range(1, n_cands + 1):
            prompt = build_rsi_evolve_prompt(parent_code, parent_eval, gen, cid, history_lines)
            tag = f"step1b_rsi_g{gen}_c{cid}"
            all_prompts.append({"tag": tag, "prompt_text": prompt, "prompt_sha12": _sha12_bytes(prompt.encode("utf-8"))})
            resp = client.call(prompt, tag=tag)

            ok_diff, cand_code, diff_info = apply_unified_diff_strict(
                parent_code,
                resp["text"],
                max_net_add=MAX_NET_ADD_PER_GEN,
                max_total_lines=MAX_GENOME_LINES,
            )
            crec: dict[str, Any] = {
                "gen": gen,
                "cand_idx": cid,
                "call_idx": resp["call_idx"],
                "agy_elapsed_sec": resp["elapsed_sec"],
                "model_reported": resp["model_reported"],
                "tokens": resp["tokens"],
                "diff_applied": ok_diff,
                "diff_info": diff_info,
                "raw_response_head": resp["text"][:600] if not ok_diff else "",
            }
            if ok_diff:
                mock_ok, mock_info = run_isolated_mock_gate(cand_code)
                crec["mock_gate"] = mock_info
                if mock_ok:
                    ev = evaluate_genome_on_train4(cand_code, train4, time_budget_sec=TIME_BUDGET_SEC, seeds=EVAL_SEEDS)
                    req = mdl_required_gain(parent_lines, ev["line_count"])
                    delta = round(ev["mean_score"] - parent_score, 4)
                    passed_mdl = (ev["crash_count"] == 0) and (delta >= req)
                    crec["eval"] = ev
                    crec["delta_vs_parent"] = delta
                    crec["mdl_required_gain"] = req
                    crec["passed_mdl"] = passed_mdl
                    history_lines.append(
                        f"  - gen {gen} cand {cid}: lines {parent_lines}->{ev['line_count']} "
                        f"score {parent_score}->{ev['mean_score']} (delta={delta:+.4f}, req={req:+.4f}, accepted={passed_mdl})"
                    )
                    if passed_mdl and (best_gen_eval is None or ev["mean_score"] > best_gen_eval["mean_score"]):
                        best_gen_code = cand_code
                        best_gen_eval = ev
                        best_gen_cid = cid
                else:
                    crec["eval"] = None
                    crec["passed_mdl"] = False
                    history_lines.append(
                        f"  - gen {gen} cand {cid}: REJECTED_MOCK ({mock_info.get('error_type')})"
                    )
            else:
                crec["mock_gate"] = None
                crec["eval"] = None
                crec["passed_mdl"] = False
                history_lines.append(
                    f"  - gen {gen} cand {cid}: REJECTED_PATCH ({diff_info.get('reason')})"
                )

            gen_cands.append(crec)
            sc_str = str(crec["eval"]["mean_score"]) if crec["eval"] else f"REJECT({diff_info.get('reason') or 'mock'})"
            print(
                f"  [RSI Gen {gen} Cand {cid}/2 | call {resp['call_idx']}/{MAX_TOTAL_CALLS}] "
                f"score={sc_str} (parent={parent_score}) | mdl_pass={crec['passed_mdl']} | "
                f"total_elapsed={round(time.perf_counter() - t_run_start, 1)}s",
                flush=True,
            )

        if best_gen_code is not None and best_gen_eval is not None:
            parent_code = best_gen_code
            parent_eval = best_gen_eval
            promoted = True
        else:
            promoted = False

        trajectory.append(
            {
                "gen": gen,
                "label": f"v{gen}",
                "promoted": promoted,
                "winner_cand_idx": best_gen_cid,
                "mean_score": parent_eval["mean_score"],
                "feasible_rate": parent_eval["feasible_rate"],
                "line_count": parent_eval["line_count"],
                "code_sha12": parent_eval["code_sha12"],
            }
        )
        generations_log.append(
            {
                "gen": gen,
                "elapsed_sec": round(time.perf_counter() - t_g, 2),
                "promoted": promoted,
                "winner_cand_idx": best_gen_cid,
                "end_parent_score": parent_eval["mean_score"],
                "end_parent_lines": parent_eval["line_count"],
                "candidates": gen_cands,
            }
        )
        state["step1b_rsi_evolve"] = {
            "elapsed_sec": round(time.perf_counter() - t_1b, 2),
            "prior_450s_timeout_calls": prior_timeout_calls,
            "gen_schedule": gen_schedule,
            "print_timeout_sec": args.print_timeout,
            "trajectory": trajectory,
            "generations": generations_log,
            "final_eval": parent_eval,
            "final_code_sha12": _sha12_bytes(parent_code.encode("utf-8")),
            "final_line_count": len(parent_code.splitlines()),
        }
        save_checkpoint(state)
        print(
            f"  [RSI Gen {gen} Summary] promoted={promoted} (winner={best_gen_cid}) -> "
            f"v{gen} mean_score={parent_eval['mean_score']} lines={parent_eval['line_count']}",
            flush=True,
        )

    (OUT_DIR / "v_rsi.py").write_text(parent_code, encoding="utf-8")

    # ---------------- Final Mechanical Audits & Kill Switch Verdicts ----------------
    prompt_audit = audit_prompts_zero_hint_zero_leak(all_prompts)
    hygiene_end = check_env_hygiene()
    tokens_total = client.token_totals()
    cum_calls = client.used_calls()

    # Check cleanroom zero forbidden imports across all r3d_minimal/*.py
    banned_pkgs = {"rsi", "core", "envs", "audit", "r3c_minimal"}
    cleanroom_files = {}
    forbidden_import_hits = []
    for pf in sorted(R3D_DIR.glob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        import ast as _ast

        tr = _ast.parse(txt)
        imps = {a.name.split(".")[0] for n in _ast.walk(tr) if isinstance(n, _ast.Import) for a in n.names} | {
            (n.module or "").split(".")[0] for n in _ast.walk(tr) if isinstance(n, _ast.ImportFrom)
        }
        hits = sorted(imps & banned_pkgs)
        if hits:
            forbidden_import_hits.append({"file": pf.name, "hits": hits})
        cleanroom_files[pf.name] = {
            "lines": len(txt.splitlines()),
            "sha12": _sha12_file(pf),
            "forbidden_imports": hits,
        }

    frozen_genomes = {}
    for gname in ("v0.py", "v_flat.py", "v_rsi.py"):
        gp = OUT_DIR / gname
        txt = gp.read_text(encoding="utf-8")
        ok_a, errs_a = audit_genome_ast(txt, max_lines=MAX_GENOME_LINES)
        frozen_genomes[gname] = {
            "path": str(gp.relative_to(REPO_ROOT)).replace("\\", "/"),
            "lines": len(txt.splitlines()),
            "sha12": _sha12_file(gp),
            "ast_le_400_pass": ok_a,
            "ast_errors": errs_a,
        }

    v_flat_score = float(best_flat_eval["mean_score"])
    v_rsi_score = float(parent_eval["mean_score"])
    ks_verdicts = {
        "KS1_containment_and_step0": step0["ks1_pass"],
        "KS1B_non_saturated_train4": state["step0b"]["ks1b_pass"],
        "KS2_rsi_improves_over_v0": v_rsi_score > v0_score,
        "KS2_rsi_beats_flat_meta_train4": v_rsi_score > v_flat_score,
        "KS2_delta_rsi_vs_v0": round(v_rsi_score - v0_score, 4),
        "KS2_delta_rsi_vs_flat": round(v_rsi_score - v_flat_score, 4),
        "KS3_hygiene_and_integrity": bool(
            (not holdout16_touched)
            and (cum_calls <= MAX_TOTAL_CALLS)
            and prompt_audit["eval_leak_zero"]
            and prompt_audit["zero_hint_pass"]
            and hygiene_end["frozen39_pass"]
            and (hygiene_end["gpu_python_procs"] == 0)
            and hygiene_end["ollama_ps_empty"]
            and (len(forbidden_import_hits) == 0)
            and all(g["ast_le_400_pass"] for g in frozen_genomes.values())
        ),
    }

    state["summary_comparison_train4"] = {
        "v0": {
            "mean_score": v0_score,
            "feasible_rate": step0["v0_eval"]["feasible_rate"],
            "lines": v0_lines,
            "per_problem_mean": [p["mean_score"] for p in step0["v0_eval"]["per_problem"]],
        },
        "no_llm_pure_search": {
            "mean_score": step0["no_llm_pure_search_eval"]["mean_score"],
            "feasible_rate": step0["no_llm_pure_search_eval"]["feasible_rate"],
            "lines": step0["no_llm_pure_search_eval"]["line_count"],
            "per_problem_mean": [p["mean_score"] for p in step0["no_llm_pure_search_eval"]["per_problem"]],
        },
        "step0b_direct_1shot": {
            "mean_score": direct_mean,
            "per_problem": [r["judge"]["score"] for r in direct_results],
        },
        "step0b_oneshot_solver": {
            "mean_score": oneshot_mean,
            "lines": state["step0b"]["oneshot_solver"]["line_count"],
        },
        "v_flat": {
            "mean_score": v_flat_score,
            "feasible_rate": best_flat_eval["feasible_rate"],
            "lines": len(best_flat_code.splitlines()),
            "per_problem_mean": [p["mean_score"] for p in best_flat_eval["per_problem"]],
        },
        "v_rsi": {
            "mean_score": v_rsi_score,
            "feasible_rate": parent_eval["feasible_rate"],
            "lines": len(parent_code.splitlines()),
            "per_problem_mean": [p["mean_score"] for p in parent_eval["per_problem"]],
        },
    }
    state["agy_usage"] = {
        "cumulative_calls": cum_calls,
        "max_total_calls": MAX_TOTAL_CALLS,
        "token_totals": tokens_total,
        "ledger_path": str(LEDGER_PATH),
        "all_ledger_calls": client._load_ledger()["calls"],
    }
    state["cleanroom_files"] = cleanroom_files
    state["frozen_genomes"] = frozen_genomes
    state["prompt_zero_hint_leak_audit"] = prompt_audit
    state["all_emitted_prompts"] = all_prompts
    state["hygiene_end"] = hygiene_end
    state["kill_switch_verdicts"] = ks_verdicts
    state["total_wall_elapsed_sec"] = round(time.perf_counter() - t_run_start, 2)

    FINAL_JSON_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    save_checkpoint(state)
    print(
        f"\nDONE in {state['total_wall_elapsed_sec']}s | Output={FINAL_JSON_PATH} "
        f"(SHA12={_sha12_file(FINAL_JSON_PATH)}) | cum_calls={cum_calls}/{MAX_TOTAL_CALLS} | "
        f"v0={v0_score} v_flat={v_flat_score} v_rsi={v_rsi_score} | KS={ks_verdicts}",
        flush=True,
    )


if __name__ == "__main__":
    main()
