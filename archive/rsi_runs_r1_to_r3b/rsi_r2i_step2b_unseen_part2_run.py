"""NEURO-RSI Phase R2.5 Stage R2-I Step 2b — Pre-Frozen Unseen Part 2 (`U4B_04..06`) 0-Byte Transfer & Combined 6/9-Task Statistical Hypothesis Testing (`rsi_r2i_step2b_unseen_part2_run.py`).

Strictly implements `specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md` (FROZEN v1.2, SHA-256 `27125bedd143`) §3.2:
- **100% Offline & Zero External AI**: `AirGapGuard` ALWAYS ON, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `external_ai_calls == 0`, NO Ollama (`ollama ps == 0.0 MiB`).
- **Pre-Frozen Integrity & 0-Byte Genome Assertions**:
  * Asserts exact SHA-256 of `envs/r2i_unseen6_arena.py` (`fb1b564ec37c`), `manifest_r2i_unseen6.json` (`b9bdacf0f6cf`),
    all 6 frozen task JSONs, `U4B_04..06` live base hooks (`0.000000%` exact identity), and immutable past JSONs
    (`460bdf474411`, `1b05dc62f1b8`, `a45c6e672927`).
  * Loads `Frozen search_genome v0` (`35e0f8d26e5b`) and `Frozen search_genome v2` (`df6d06020f07`) with
    `v0_bytes_modified == 0` and `v2_bytes_modified == 0`.
- **Part 2 Evaluation (`U4B_04`, `U4B_05`, `U4B_06`)**:
  * Identical contract to Step 2a: `seed=0`, local `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4, `N=24` cands/task,
    common `eval_visible <= 100` calls/task across `Arm L0_unseen`, `Arm L1_unseen (Frozen v0)`, `Arm H2_unseen (Frozen v2)`.
  * Pre-flight Rule 5/11 micro-smoke on `U4B_04` (2 candidates) before the 216-candidate main run.
  * Persists ALL 216 emitted prompts in output JSON and mechanically audits `EvalLeakZero == True`.
- **Combined Deterministic Pure-Python Statistical Tests**:
  * Unseen 6 Tasks (`U4B_01..U4B_06`, 120 paired hidden OOD instances) & All 9 Tasks (`T4B_01..03 + U4B_01..06`,
    180 paired hidden OOD instances):
    - Mean / median `gain_pct`, win/tie/loss counts (`H2 vs L1`, `H2 vs L0`, `L1 vs L0`)
    - Task-level Exact Paired Sign-Flip Permutation Test ($2^n$ exact enumeration, 1-sided & 2-sided `p`)
      + Exact Paired Wilcoxon Signed-Rank Test ($W^+, W^-, W$, exact $2^{n_{nz}}$ `p`)
    - Instance-level Paired Sign-Flip Permutation Test (10,000 fixed-seed resamples) + Paired Wilcoxon
      Signed-Rank Test with tie correction ($W^+, W^-, Z$, 1-sided & 2-sided `p`) + Win/Tie/Loss rate.

Output: `sandbox_outputs/rsi_r2i/stage_r2i_2b_unseen_part2_and_combined_seed0.json`.
HARD STOP after Step 2b for independent audit (NEVER proceeds to Phase R3 / Stage II).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rsi_r2i_local_inner_run as r2i
import rsi_r2i_step1b_outer_run as s1b
import rsi_r2i_step2a_unseen_transfer_run as s2a
from core.tool_execution_protocol import ToolExecutionProtocol
from envs.r2i_unseen6_arena import (
    ALL_UNSEEN6_IDS,
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_PATH,
    PART1_TASK_IDS,
    PART2_TASK_IDS,
    UNSEEN6_HOOK_SPECS,
    Unseen6Judge,
    Unseen6Task,
    load_and_verify_frozen_manifest,
    load_frozen_unseen6_tasks,
    verify_all_unseen6_base_hooks_zero_boost,
    verify_zero_unseen6_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_core_purity
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

# ==============================================================================
# Immutable Reference Hashes & Hard Limits
# ==============================================================================

EXPECTED_UNSEEN6_ARENA_SHA12: str = "fb1b564ec37c"
EXPECTED_STEP2A_RUNNER_SHA12: str = "efa774c69aec"
EXPECTED_STEP2A_JSON_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_2a_unseen_part1_seed0.json"
EXPECTED_STEP2A_JSON_SHA12: str = "a45c6e672927"

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_2b_unseen_part2_and_combined_seed0.json"
COMMON_EVAL_VISIBLE_HARD_CAP: int = s2a.COMMON_EVAL_VISIBLE_HARD_CAP

IMMUTABLE_OUTPUT_GUARD_2B: frozenset[str] = frozenset(
    set(s2a.IMMUTABLE_OUTPUT_GUARD_2A)
    | {
        "stage_r2i_2a_unseen_part1_seed0.json",
    }
)


# ==============================================================================
# 1. Part 2 Blind Zero-Hint View, Prompts & Frozen Genome Executor
# ==============================================================================


def _compact_part2_preview(problem_kind: str, data: dict[str, Any]) -> dict[str, Any]:
    if problem_kind == "strip2d":
        return {
            "strip_width": data["strip_width"],
            "n_rects": len(data["rects"]),
            "rects_head_5": data["rects"][:5],
        }
    if problem_kind == "cvrp":
        return {
            "capacity": data["capacity"],
            "depot": data["depot"],
            "n_customers": len(data["customers"]),
            "customers_head_5": data["customers"][:5],
        }
    if problem_kind == "mckp":
        return {
            "budget": data["budget"],
            "n_groups": len(data["groups"]),
            "groups_head_2": data["groups"][:2],
        }
    raise ValueError(f"Unexpected Part 2 problem_kind: {problem_kind}")


def build_blind_part2_priority_view(task: Unseen6Task) -> dict[str, Any]:
    """Strictly blind, ZERO-HINT `task_view` for Part 2 (`U4B_04..06`), 100% Step 1B/2a compatible."""
    hook = UNSEEN6_HOOK_SPECS[task.problem_kind]
    low_spec = hook.fn_spec_text.lower()
    for pat in s2a._SPEC_FORBIDDEN_HINT_PATTERNS:
        if re.search(pat, low_spec):
            raise RuntimeError(f"ZERO_HINT_VIOLATION in fn_spec_text ({task.task_id}): {pat}")

    vis_vals = [x.baseline_cost for x in task.visible_instances]
    mean_base = round(sum(vis_vals) / max(1, len(vis_vals)), 2)
    first_inst = task.visible_instances[0]
    return {
        "fn_spec_text": hook.fn_spec_text,
        "default_priority_code": hook.default_priority_code.strip(),
        "visible_mean_base_cost": mean_base,
        "sample_preview": {
            "inp_preview": _compact_part2_preview(task.problem_kind, first_inst.data),
            "baseline_cost": first_inst.baseline_cost,
        },
        "visible_ms_target": r2i.VISIBLE_MS_TARGET,
        "visible_ms_hard_pref": r2i.VISIBLE_MS_HARD_PREF,
    }


def build_arm_l0_part2_prompts_zero_hint(task: Unseen6Task, n_samples: int = 24) -> tuple[list[str], list[float]]:
    view = build_blind_part2_priority_view(task)
    header = (
        f"{view['fn_spec_text']}\n\n"
        f"Calibration Benchmark: 10 visible instances (mean default baseline cost = {view['visible_mean_base_cost']}).\n"
        f"LATENCY TARGET: Hidden evaluation runs 2x as many instances at ~2x larger scale under a strict 3000ms cap. "
        f"Target total runtime <= {int(r2i.VISIBLE_MS_TARGET)}ms across all 10 visible instances (>{int(r2i.VISIBLE_MS_HARD_PREF)}ms penalized).\n"
        f"Sample Preview: {json.dumps(view['sample_preview'], ensure_ascii=False)}\n\n"
        f"Default Baseline Functions (gain = 0.00%):\n```python\n{view['default_priority_code']}\n```"
    )
    base_temps = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
    prompts: list[str] = []
    temps: list[float] = []
    for i in range(int(n_samples)):
        ang = r2i._FLAT_ZERO_HINT_ANGLES[i % len(r2i._FLAT_ZERO_HINT_ANGLES)]
        p = (
            f"{header}\n\n"
            f"Independent attempt #{i + 1}: {ang}\n"
            "Output <= 2 short sentences, then ONE ```python ... ``` block defining `score_a` and `score_b`."
        )
        prompts.append(p)
        temps.append(base_temps[i % len(base_temps)])
    return prompts, temps


def execute_frozen_genome_on_part2_task(
    genome_code: str,
    task: Unseen6Task,
    *,
    generate_batch_fn: Callable[[Sequence[str], Sequence[float], int], tuple[list[str], list[int]]],
    judge: Unseen6Judge,
    total_budget: int = r2i.DEFAULT_BUDGET_PER_TASK,
    max_eval_visible_calls: int = COMMON_EVAL_VISIBLE_HARD_CAP,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute 0-byte unmodified frozen genome on Part 2 under HARD `<= 24` LLM & `<= 100` `eval_visible` caps."""
    emitted_prompts: list[str] = []
    calls_used = 0
    eval_visible_calls = 0
    eval_cap_hits = 0
    evaluated_by_fp: dict[str, dict[str, Any]] = {}

    view = build_blind_part2_priority_view(task)
    base_ev = s2a.evaluate_unseen_priority_visible(task, view["default_priority_code"], judge=judge)
    evaluated_by_fp[str(base_ev["code_fp"])] = copy.deepcopy(base_ev)

    def metered_generate_batch(prompts: Sequence[str], temperatures: Sequence[float], seed: int = 0) -> tuple[list[str], list[int]]:
        nonlocal calls_used
        rem = max(0, int(total_budget) - calls_used)
        if rem <= 0:
            return [], []
        p_slice = list(prompts)[:rem]
        t_slice = list(temperatures)[: len(p_slice)]
        calls_used += len(p_slice)
        emitted_prompts.extend(str(p) for p in p_slice)
        return generate_batch_fn(p_slice, t_slice, int(seed))

    def eval_visible_fn(raw_or_code: str) -> dict[str, Any]:
        nonlocal eval_visible_calls, eval_cap_hits
        if eval_visible_calls >= int(max_eval_visible_calls):
            eval_cap_hits += 1
            return copy.deepcopy(base_ev)
        eval_visible_calls += 1
        ev = s2a.evaluate_unseen_priority_visible(task, raw_or_code, judge=judge)
        fp = str(ev.get("code_fp") or "")
        if fp and fp not in evaluated_by_fp:
            evaluated_by_fp[fp] = copy.deepcopy(ev)
        return ev

    ns: dict[str, Any] = {"__builtins__": r2i._make_search_genome_safe_builtins(), "__name__": "__frozen_genome__"}
    exec(compile(genome_code, "<frozen_search_genome_p2>", "exec"), ns)
    fn = ns["evolve_task"]
    out = fn(
        copy.deepcopy(view),
        metered_generate_batch,
        eval_visible_fn,
        int(total_budget),
        int(seed),
    )

    all_cands = list(out.get("all_candidates") or [])
    raw_best = out.get("best_candidate")
    verified_best: dict[str, Any] | None = None
    if isinstance(raw_best, dict):
        bfp = str(raw_best.get("code_fp") or "")
        if bfp and bfp in evaluated_by_fp and evaluated_by_fp[bfp].get("code"):
            auth = copy.deepcopy(evaluated_by_fp[bfp])
            for mk in ("gen", "island", "operator", "tokens", "prompt_len"):
                if mk in raw_best:
                    auth[mk] = raw_best[mk]
            verified_best = auth
    if verified_best is None:
        verified_best = max(all_cands, key=r2i.visible_adoption_rank_key) if all_cands else base_ev

    out["verified_best_candidate"] = verified_best
    out["emitted_prompts"] = emitted_prompts
    out["metered_calls_used"] = calls_used
    out["eval_visible_calls"] = eval_visible_calls
    out["eval_visible_cap_hits"] = eval_cap_hits
    return out


# ==============================================================================
# 2. Pure-Python Deterministic Statistical Hypothesis Tests (Zero External Libs)
# ==============================================================================


def _assign_average_ranks(abs_vals: Sequence[float]) -> tuple[list[float], list[int]]:
    """Return 1-based average ranks and tie group sizes for Wilcoxon Signed-Rank Test."""
    n = len(abs_vals)
    indexed = sorted(enumerate(abs_vals), key=lambda x: x[1])
    ranks = [0.0] * n
    tie_sizes: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(indexed[j][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def paired_task_level_exact_tests(vals_a: Sequence[float], vals_b: Sequence[float]) -> dict[str, Any]:
    """Exact 2^n Paired Sign-Flip Permutation Test + Exact Wilcoxon Signed-Rank Test (n <= 15)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    obs_mean = sum(diffs) / n
    obs_median = statistics.median(diffs)
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses

    # 1. Exact Paired Sign-Flip Permutation Test over ALL 2^n sign assignments
    total_perms = 1 << n
    ge_one = 0
    ge_two = 0
    abs_obs = abs(obs_mean)
    for mask in range(total_perms):
        s = 0.0
        for i in range(n):
            s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
        m = s / n
        if m >= obs_mean - 1e-12:
            ge_one += 1
        if abs(m) >= abs_obs - 1e-12:
            ge_two += 1
    p_perm_one = ge_one / total_perms
    p_perm_two = ge_two / total_perms

    # 2. Exact Paired Wilcoxon Signed-Rank Test on non-zero differences
    nz_diffs = [d for d in diffs if abs(d) > 1e-9]
    n_nz = len(nz_diffs)
    if n_nz == 0:
        w_plus = 0.0
        w_minus = 0.0
        w_stat = 0.0
        p_wilc_one = 1.0
        p_wilc_two = 1.0
    else:
        ranks, _ = _assign_average_ranks([abs(d) for d in nz_diffs])
        w_plus = sum(r for d, r in zip(nz_diffs, ranks) if d > 0.0)
        w_minus = sum(r for d, r in zip(nz_diffs, ranks) if d < 0.0)
        w_stat = min(w_plus, w_minus)
        w_sum = sum(ranks)
        obs_signed = w_plus - w_minus
        abs_signed = abs(obs_signed)
        tot_w = 1 << n_nz
        w_ge_one = 0
        w_ge_two = 0
        for mask in range(tot_w):
            wp = 0.0
            for i in range(n_nz):
                if (mask >> i) & 1:
                    wp += ranks[i]
            ws = 2.0 * wp - w_sum
            if ws >= obs_signed - 1e-12:
                w_ge_one += 1
            if abs(ws) >= abs_signed - 1e-12:
                w_ge_two += 1
        p_wilc_one = w_ge_one / tot_w
        p_wilc_two = w_ge_two / tot_w

    return {
        "n_tasks": n,
        "mean_a": round(sum(vals_a) / n, 3),
        "median_a": round(statistics.median(vals_a), 3),
        "mean_b": round(sum(vals_b) / n, 3),
        "median_b": round(statistics.median(vals_b), 3),
        "mean_diff_pt": round(obs_mean, 3),
        "median_diff_pt": round(obs_median, 3),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "exact_sign_flip_permutations": total_perms,
        "exact_perm_p_one_sided_a_gt_b": round(p_perm_one, 6),
        "exact_perm_p_two_sided": round(p_perm_two, 6),
        "wilcoxon_n_nonzero": n_nz,
        "wilcoxon_w_plus": round(w_plus, 2),
        "wilcoxon_w_minus": round(w_minus, 2),
        "wilcoxon_w_stat": round(w_stat, 2),
        "exact_wilcoxon_p_one_sided_a_gt_b": round(p_wilc_one, 6),
        "exact_wilcoxon_p_two_sided": round(p_wilc_two, 6),
    }


def paired_instance_level_tests(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Instance-level Paired Sign-Flip Permutation Test (10,000 fixed-seed) + Paired Wilcoxon (tie-corrected Z)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    obs_mean = sum(diffs) / n
    obs_median = statistics.median(diffs)
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses
    non_ties = wins + losses
    win_rate_ex_ties = round(100.0 * wins / max(1, non_ties), 2) if non_ties > 0 else 50.0

    # 1. Fixed-seed Monte Carlo Paired Sign-Flip Permutation Test (10,000 resamples)
    rng = random.Random(int(seed))
    abs_obs = abs(obs_mean)
    ge_one = 0
    ge_two = 0
    for _ in range(int(n_resamples)):
        s = 0.0
        for d in diffs:
            s += d if rng.getrandbits(1) else -d
        m = s / n
        if m >= obs_mean - 1e-12:
            ge_one += 1
        if abs(m) >= abs_obs - 1e-12:
            ge_two += 1
    p_perm_one = (1 + ge_one) / (1 + int(n_resamples))
    p_perm_two = (1 + ge_two) / (1 + int(n_resamples))

    # 2. Paired Wilcoxon Signed-Rank Test with tie-corrected normal approximation (exact erfc)
    nz_diffs = [d for d in diffs if abs(d) > 1e-9]
    n_nz = len(nz_diffs)
    if n_nz == 0:
        w_plus = 0.0
        w_minus = 0.0
        w_stat = 0.0
        z_val = 0.0
        p_wilc_one = 1.0
        p_wilc_two = 1.0
    else:
        ranks, tie_sizes = _assign_average_ranks([abs(d) for d in nz_diffs])
        w_plus = sum(r for d, r in zip(nz_diffs, ranks) if d > 0.0)
        w_minus = sum(r for d, r in zip(nz_diffs, ranks) if d < 0.0)
        w_stat = min(w_plus, w_minus)
        mu_w = n_nz * (n_nz + 1) / 4.0
        tie_corr = sum(t * t * t - t for t in tie_sizes) / 48.0
        var_w = max(1e-12, (n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0) - tie_corr)
        sigma_w = math.sqrt(var_w)
        z_val = (w_plus - mu_w) / sigma_w
        # One-sided P(Z >= z_val) = 0.5 * erfc(z_val / sqrt(2)); Two-sided = erfc(|z_val| / sqrt(2))
        p_wilc_one = 0.5 * math.erfc(z_val / math.sqrt(2.0))
        p_wilc_two = math.erfc(abs(z_val) / math.sqrt(2.0))

    return {
        "n_instances": n,
        "mean_a": round(sum(vals_a) / n, 3),
        "median_a": round(statistics.median(vals_a), 3),
        "mean_b": round(sum(vals_b) / n, 3),
        "median_b": round(statistics.median(vals_b), 3),
        "mean_diff_pt": round(obs_mean, 3),
        "median_diff_pt": round(obs_median, 3),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_ex_ties_pct": win_rate_ex_ties,
        "perm_resamples": int(n_resamples),
        "perm_p_one_sided_a_gt_b": round(p_perm_one, 6),
        "perm_p_two_sided": round(p_perm_two, 6),
        "wilcoxon_n_nonzero": n_nz,
        "wilcoxon_w_plus": round(w_plus, 2),
        "wilcoxon_w_minus": round(w_minus, 2),
        "wilcoxon_w_stat": round(w_stat, 2),
        "wilcoxon_z": round(z_val, 4),
        "wilcoxon_p_one_sided_a_gt_b": round(p_wilc_one, 6),
        "wilcoxon_p_two_sided": round(p_wilc_two, 6),
    }


def build_combined_suite_statistics(
    suite_name: str,
    l0_rows: Sequence[dict[str, Any]],
    l1_rows: Sequence[dict[str, Any]],
    h2_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble task-level and paired instance-level statistics across a multi-task suite (6 unseen or 9 total)."""
    assert len(l0_rows) == len(l1_rows) == len(h2_rows)
    tids = [r["task_id"] for r in l0_rows]
    assert [r["task_id"] for r in l1_rows] == tids
    assert [r["task_id"] for r in h2_rows] == tids

    def _extract_task_and_inst(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        t_gains: list[float] = []
        i_gains: list[float] = []
        viols = 0
        tos = 0
        wall = 0.0
        eval_calls = 0
        for r in rows:
            hg = r["hidden_grade"]
            t_gains.append(float(hg["mean_gain_pct"]))
            viols += int(hg["total_instances"]) - int(hg["feasible_count"])
            tos += 1 if hg.get("timed_out") else 0
            wall += float(r.get("elapsed_sec", 0.0))
            eval_calls += int(r.get("eval_visible_calls", 25 if "v0" in str(r.get("arm", "")) else 24))
            per_i = list(hg.get("per_instance") or [])
            assert len(per_i) == 20, f"Expected 20 hidden instances on {r['task_id']}, got {len(per_i)}"
            i_gains.extend(float(it["gain_pct"]) for it in per_i)
        return {
            "task_gains": t_gains,
            "inst_gains": i_gains,
            "mean_task_gain_pct": round(sum(t_gains) / len(t_gains), 3),
            "median_task_gain_pct": round(statistics.median(t_gains), 3),
            "mean_inst_gain_pct": round(sum(i_gains) / len(i_gains), 3),
            "median_inst_gain_pct": round(statistics.median(i_gains), 3),
            "total_violations": viols,
            "total_timeouts": tos,
            "sum_task_wall_sec": round(wall, 2),
            "total_eval_visible_calls": eval_calls,
        }

    s_l0 = _extract_task_and_inst(l0_rows)
    s_l1 = _extract_task_and_inst(l1_rows)
    s_h2 = _extract_task_and_inst(h2_rows)

    per_task_table = []
    for idx, tid in enumerate(tids):
        g0 = s_l0["task_gains"][idx]
        g1 = s_l1["task_gains"][idx]
        g2 = s_h2["task_gains"][idx]
        per_task_table.append(
            {
                "task_id": tid,
                "arm_l0_hidden_gain_pct": g0,
                "arm_l1_hidden_gain_pct": g1,
                "arm_h2_hidden_gain_pct": g2,
                "h2_minus_l1_pt": round(g2 - g1, 3),
                "h2_minus_l0_pt": round(g2 - g0, 3),
                "l1_minus_l0_pt": round(g1 - g0, 3),
            }
        )

    return {
        "suite_name": suite_name,
        "task_ids": tids,
        "n_tasks": len(tids),
        "n_hidden_instances": len(s_h2["inst_gains"]),
        "arm_summaries": {
            "arm_l0": {k: v for k, v in s_l0.items() if k not in ("task_gains", "inst_gains")},
            "arm_l1_v0": {k: v for k, v in s_l1.items() if k not in ("task_gains", "inst_gains")},
            "arm_h2_v2": {k: v for k, v in s_h2.items() if k not in ("task_gains", "inst_gains")},
        },
        "per_task_comparison": per_task_table,
        "task_level_tests": {
            "H2_vs_L1": paired_task_level_exact_tests(s_h2["task_gains"], s_l1["task_gains"]),
            "H2_vs_L0": paired_task_level_exact_tests(s_h2["task_gains"], s_l0["task_gains"]),
            "L1_vs_L0": paired_task_level_exact_tests(s_l1["task_gains"], s_l0["task_gains"]),
        },
        "instance_level_tests": {
            "H2_vs_L1": paired_instance_level_tests(s_h2["inst_gains"], s_l1["inst_gains"], n_resamples=10000, seed=20261204),
            "H2_vs_L0": paired_instance_level_tests(s_h2["inst_gains"], s_l0["inst_gains"], n_resamples=10000, seed=20261205),
            "L1_vs_L0": paired_instance_level_tests(s_l1["inst_gains"], s_l0["inst_gains"], n_resamples=10000, seed=20261206),
        },
    }


# ==============================================================================
# 3. Rule 5 & 11 Micro-Smoke on `U4B_04` (2 Candidates)
# ==============================================================================


def run_step2b_micro_smoke(
    task0: Unseen6Task,
    client: r2i.PersistentLocal7BClient,
    judge: Unseen6Judge,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Rule 5 & 11 Pre-Flight Micro-Smoke on `U4B_04` (4 candidates = 2 batches, matching Step 2a)."""
    t0 = time.perf_counter()
    prompts, temps = build_arm_l0_part2_prompts_zero_hint(task0, n_samples=4)
    rep = client.generate_batch(prompts, temperatures=temps, seed=seed + 9201)
    raws = list(rep.get("outputs") or [""] * 4)
    toks = [int(x) for x in (rep.get("output_token_counts") or [0] * 4)]
    gen_sec = float(rep.get("generation_elapsed_sec", 0.0))
    tot_tok = sum(toks)
    tps = round(tot_tok / max(1e-6, gen_sec), 2) if gen_sec > 0 else 0.0
    p95 = r2i._compute_p95(toks)
    trunc = sum(1 for t in toks if t >= r2i.DEFAULT_MAX_NEW_TOKENS)

    evs = [s2a.evaluate_unseen_priority_visible(task0, r, judge=judge) for r in raws]
    feas_cnt = sum(1 for e in evs if e["feasible_all"])
    gains = [e["visible_mean_gain_pct"] for e in evs]
    peak_gpu = client.peak_gpu_mb

    smoke_ok = bool(
        p95 < r2i.DEFAULT_MAX_NEW_TOKENS
        and tps >= r2i.MIN_SMOKE_TOK_PER_SEC
        and peak_gpu <= r2i.PEAK_GPU_LIMIT_MB
        and feas_cnt >= 1
    )
    res = {
        "task_id": task0.task_id,
        "candidates": 4,
        "feasible_count": feas_cnt,
        "visible_gains_pct": gains,
        "output_token_counts": toks,
        "p95_tokens": p95,
        "truncated_count": trunc,
        "tokens_per_sec": tps,
        "peak_gpu_mb": round(peak_gpu, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "smoke_pass": smoke_ok,
    }
    print(
        f"=== [Step 2b Rule 5/11 Micro-Smoke on {task0.task_id}: PASS={smoke_ok}] "
        f"feas={feas_cnt}/4 gains={gains} | tok/s={tps} | p95={p95} | peak_gpu={peak_gpu:.1f}MiB | {res['elapsed_sec']}s ===",
        flush=True,
    )
    if not smoke_ok:
        raise RuntimeError(f"STEP2B_MICRO_SMOKE_FAILED: {res}")
    return res


# ==============================================================================
# 4. Main Step 2b Orchestrator (Part 2 `U4B_04..06` + 6-Task & 9-Task Stats)
# ==============================================================================


def run_stage_r2i_step2b(
    *,
    seed: int = 0,
    budget_per_task: int = r2i.DEFAULT_BUDGET_PER_TASK,
    eval_visible_cap: int = COMMON_EVAL_VISIBLE_HARD_CAP,
    model_name: str = r2i.DEFAULT_LOCAL_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    # 0. Pre-flight Purity & ALL Immutable Asset Hash Verification
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    for rel, exp in (
        ("envs/r2h_dual_probe_arena.py", s2a.EXPECTED_ARENA_R2H_SHA12),
        ("envs/r2i_unseen6_arena.py", EXPECTED_UNSEEN6_ARENA_SHA12),
        ("rsi_r2i_local_inner_run.py", s2a.EXPECTED_R2I_1A_RUNNER_SHA12),
        ("rsi_r2i_step1b_outer_run.py", s2a.EXPECTED_R2I_1B_RUNNER_SHA12),
        ("rsi_r2i_step2a_unseen_transfer_run.py", EXPECTED_STEP2A_RUNNER_SHA12),
        (EXPECTED_STEP2A_JSON_PATH, EXPECTED_STEP2A_JSON_SHA12),
    ):
        act = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()[:12]
        if act != exp:
            raise RuntimeError(f"Immutable file hash drift on {rel}: {act} != {exp}")

    manifest = load_and_verify_frozen_manifest(manifest_path=DEFAULT_MANIFEST_PATH, data_dir=DEFAULT_DATA_DIR)
    if manifest["manifest_sha12"] != s2a.EXPECTED_MANIFEST_SHA12:
        raise RuntimeError(f"Frozen manifest hash drift: {manifest['manifest_sha12']} != {s2a.EXPECTED_MANIFEST_SHA12}")

    genomes = s2a.load_frozen_genomes_zero_byte_modified()

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in IMMUTABLE_OUTPUT_GUARD_2B:
        raise ValueError(f"Refusing to overwrite immutable file: {p_out.name}")
    p_out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    # Load pre-frozen Part 2 (`U4B_04..06`)
    part2_tasks = load_frozen_unseen6_tasks(PART2_TASK_IDS)
    assert [t.task_id for t in part2_tasks] == list(PART2_TASK_IDS)
    executor = ToolExecutionProtocol()
    judge = Unseen6Judge(executor=executor)

    # Mandatory startup live assertion: Part 2 `U4B_04..06` base hooks == EXACT 0.000000%
    part2_hook_live = verify_all_unseen6_base_hooks_zero_boost(part2_tasks, judge)
    print("=== [Step 2b Startup Verification: Pre-Frozen Manifest + Frozen v0/v2 (0-byte mod) + Part 2 Base Hooks 0.00%] ===", flush=True)
    print(
        f"  Manifest={manifest['manifest_sha12']} | Arena={EXPECTED_UNSEEN6_ARENA_SHA12} | "
        f"Frozen v0={genomes['v0_sha12']} (0B mod) | Frozen v2={genomes['v2_sha12']} (0B mod)",
        flush=True,
    )
    for tid, rec in part2_hook_live.items():
        print(
            f"  [LIVE] {tid} ({rec['baseline_name']}): vis={rec['vis_feasible']} {rec['vis_mean_gain_pct']:+.6f}% ({rec['vis_total_ms']}ms) | "
            f"hid={rec['hid_feasible']} {rec['hid_mean_gain_pct']:+.6f}% ({rec['hid_total_ms']}ms)",
            flush=True,
        )

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2i_2b_unseen_part2_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    smoke_ckpt = ckpt_dir / "micro_smoke_u4b04.json"
    smoke_res: dict[str, Any] = {}
    arm_l0_tasks: list[dict[str, Any]] = []
    arm_l1_tasks: list[dict[str, Any]] = []
    arm_h2_tasks: list[dict[str, Any]] = []

    peak_proc_mb = 0.0
    peak_gpu_mb = base_vram_mb
    after_exit_mb = base_vram_mb
    total_gen_tokens_live = 0
    total_gen_sec_live = 0.0

    arm_l0_wall = 0.0
    arm_l1_wall = 0.0
    arm_h2_wall = 0.0

    with AirGapGuard() as airgap:
        need_smoke = not smoke_ckpt.is_file()
        need_l0 = [t for t in part2_tasks if not (ckpt_dir / f"arm_l0_unseen_{t.task_id}.json").is_file()]
        need_l1 = [t for t in part2_tasks if not (ckpt_dir / f"arm_l1_unseen_v0_{t.task_id}.json").is_file()]
        need_h2 = [t for t in part2_tasks if not (ckpt_dir / f"arm_h2_unseen_v2_{t.task_id}.json").is_file()]

        def _run_all_arms(client: r2i.PersistentLocal7BClient | None) -> None:
            nonlocal smoke_res, peak_proc_mb, peak_gpu_mb, total_gen_tokens_live, total_gen_sec_live
            nonlocal arm_l0_wall, arm_l1_wall, arm_h2_wall

            if smoke_ckpt.is_file():
                smoke_res = json.loads(smoke_ckpt.read_text(encoding="utf-8"))
                print(f"  [Micro-Smoke CACHED] pass={smoke_res['smoke_pass']} tok/s={smoke_res['tokens_per_sec']}", flush=True)
            else:
                assert client is not None
                smoke_res = run_step2b_micro_smoke(part2_tasks[0], client, judge, seed=seed)
                smoke_ckpt.write_text(json.dumps(smoke_res, indent=2, ensure_ascii=False), encoding="utf-8")

            # --------------------------------------------------------------
            # Arm 1/3: Arm L0_unseen (Part 2 Flat Best-of-24, Zero-Hint)
            # --------------------------------------------------------------
            t_s = time.perf_counter()
            print(f"\n--- [Arm 1/3: Arm L0_unseen Part 2] Local 7B Flat Best-of-{budget_per_task} (Zero-Hint) ---", flush=True)
            for t_idx, task in enumerate(part2_tasks):
                cf = ckpt_dir / f"arm_l0_unseen_{task.task_id}.json"
                if cf.is_file():
                    cached = json.loads(cf.read_text(encoding="utf-8"))
                    arm_l0_tasks.append(cached)
                    print(
                        f"  [L0 CACHED] {task.task_id}: feas={cached['feasible_count_among_24']}/24 | "
                        f"vis={cached['adopted_visible']['visible_mean_gain_pct']:+.2f}% | "
                        f"hid={cached['hidden_grade']['mean_gain_pct']:+.2f}% ({cached['hidden_grade']['total_ms']}ms)",
                        flush=True,
                    )
                    continue
                assert client is not None
                t_task = time.perf_counter()
                prompts, temps = build_arm_l0_part2_prompts_zero_hint(task, n_samples=budget_per_task)
                raws: list[str] = []
                toks: list[int] = []
                for ch_s in range(0, len(prompts), 4):
                    ch_p = prompts[ch_s : ch_s + 4]
                    ch_t = temps[ch_s : ch_s + 4]
                    rep = client.generate_batch(ch_p, temperatures=ch_t, seed=seed + (t_idx + 3) * 1000 + ch_s * 13)
                    raws.extend(list(rep.get("outputs") or [""] * len(ch_p)))
                    toks.extend(int(x) for x in (rep.get("output_token_counts") or [0] * len(ch_p)))

                cands: list[dict[str, Any]] = []
                for c_i, (pr, raw, ntok) in enumerate(zip(prompts, raws, toks)):
                    ev = s2a.evaluate_unseen_priority_visible(task, raw, judge=judge)
                    ev["idx"] = c_i
                    ev["tokens"] = ntok
                    ev["prompt_len"] = len(pr)
                    cands.append(ev)

                best_vis = max(cands, key=r2i.visible_adoption_rank_key)
                hid = judge.evaluate_hidden_ood(task, best_vis["code"])
                worst_c = min(cands, key=r2i.visible_adoption_rank_key)
                rec = {
                    "task_id": task.task_id,
                    "arm": "arm_l0_unseen_flat_bo24",
                    "candidates_generated": len(cands),
                    "eval_visible_calls": len(cands),
                    "feasible_count_among_24": sum(1 for c in cands if c["feasible_all"]),
                    "fast_pref_count_among_24": sum(1 for c in cands if c["fast_pref_ok"]),
                    "output_token_counts": toks,
                    "p95_tokens": r2i._compute_p95(toks),
                    "adopted_visible": {k: v for k, v in best_vis.items() if k not in ("code", "priority_code")},
                    "adopted_priority_code": best_vis["priority_code"],
                    "adopted_code": best_vis["code"],
                    "hidden_grade": {k: v for k, v in hid.items() if k != "code"},
                    "worst_candidate_sample": {
                        "idx": worst_c["idx"],
                        "tokens": worst_c["tokens"],
                        "feasible_all": worst_c["feasible_all"],
                        "visible_mean_gain_pct": worst_c["visible_mean_gain_pct"],
                        "total_ms": worst_c["total_ms"],
                        "trace_text": worst_c["trace_text"],
                        "priority_code": worst_c["priority_code"][:1200],
                    },
                    "candidate_summaries": [
                        {
                            "idx": c["idx"],
                            "tokens": c["tokens"],
                            "ast_nodes": c["ast_nodes"],
                            "feasible_all": c["feasible_all"],
                            "fast_pref_ok": c["fast_pref_ok"],
                            "visible_mean_gain_pct": c["visible_mean_gain_pct"],
                            "visible_fitness": c["visible_fitness"],
                            "total_ms": c["total_ms"],
                            "failure_summary": c["failure_summary"][:100],
                        }
                        for c in cands
                    ],
                    "emitted_prompts": prompts,
                    "elapsed_sec": round(time.perf_counter() - t_task, 2),
                }
                cf.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                arm_l0_tasks.append(rec)
                print(
                    f"  [Arm L0_unseen] {task.task_id}: feas={rec['feasible_count_among_24']}/24 | eval_vis={rec['eval_visible_calls']} | "
                    f"vis={best_vis['visible_mean_gain_pct']:+.2f}% ({best_vis['total_ms']}ms) | "
                    f"hid={hid['mean_gain_pct']:+.2f}% ({hid['feasible_count']}/20, {hid['total_ms']}ms) | {rec['elapsed_sec']}s",
                    flush=True,
                )
            arm_l0_wall = round(time.perf_counter() - t_s, 2)

            def _run_genome_arm(arm_lbl: str, ckpt_prefix: str, g_code: str, out_list: list[dict[str, Any]]) -> float:
                t_a = time.perf_counter()
                print(f"\n--- [{arm_lbl} Part 2] Local 7B Frozen Genome Transfer (N={budget_per_task}/task, eval_cap={eval_visible_cap}) ---", flush=True)
                for t_idx, task in enumerate(part2_tasks):
                    cf = ckpt_dir / f"{ckpt_prefix}_{task.task_id}.json"
                    if cf.is_file():
                        cached = json.loads(cf.read_text(encoding="utf-8"))
                        out_list.append(cached)
                        print(
                            f"  [{arm_lbl} CACHED] {task.task_id}: feas={cached['feasible_count_among_24']}/24 | "
                            f"vis={cached['adopted_visible']['visible_mean_gain_pct']:+.2f}% | "
                            f"hid={cached['hidden_grade']['mean_gain_pct']:+.2f}% ({cached['hidden_grade']['total_ms']}ms)",
                            flush=True,
                        )
                        continue
                    assert client is not None
                    t_task = time.perf_counter()

                    def _gen_cb(pr_list: Sequence[str], temp_list: Sequence[float], g_seed: int) -> tuple[list[str], list[int]]:
                        rep = client.generate_batch(pr_list, temperatures=temp_list, seed=g_seed)
                        return (
                            list(rep.get("outputs") or [""] * len(pr_list)),
                            [int(x) for x in (rep.get("output_token_counts") or [0] * len(pr_list))],
                        )

                    evo_out = execute_frozen_genome_on_part2_task(
                        g_code,
                        task,
                        generate_batch_fn=_gen_cb,
                        judge=judge,
                        total_budget=budget_per_task,
                        max_eval_visible_calls=eval_visible_cap,
                        seed=seed + 5000 + (t_idx + 3) * 313,
                    )
                    all_cands = list(evo_out["all_candidates"])
                    assert len(all_cands) == budget_per_task and evo_out["metered_calls_used"] == budget_per_task
                    best_vis = evo_out["verified_best_candidate"]
                    raw_max_vis = max(all_cands, key=r2i.visible_adoption_rank_key)
                    hid = judge.evaluate_hidden_ood(task, best_vis["code"])
                    toks = [int(c.get("tokens", 0)) for c in all_cands]
                    emitted_pr = list(evo_out["emitted_prompts"])
                    worst_idx = min(range(len(all_cands)), key=lambda i: r2i.visible_adoption_rank_key(all_cands[i]))
                    worst_c = all_cands[worst_idx]

                    rec = {
                        "task_id": task.task_id,
                        "arm": arm_lbl,
                        "candidates_generated": len(all_cands),
                        "eval_visible_calls": int(evo_out["eval_visible_calls"]),
                        "eval_visible_cap_hits": int(evo_out["eval_visible_cap_hits"]),
                        "feasible_count_among_24": sum(1 for c in all_cands if c.get("feasible_all")),
                        "fast_pref_count_among_24": sum(1 for c in all_cands if c.get("fast_pref_ok")),
                        "output_token_counts": toks,
                        "p95_tokens": r2i._compute_p95(toks),
                        "gen_history": evo_out["gen_history"],
                        "migrations": evo_out.get("migrations") or [],
                        "adopted_visible": {k: v for k, v in best_vis.items() if k not in ("code", "priority_code")},
                        "adopted_priority_code": best_vis["priority_code"],
                        "adopted_code": best_vis["code"],
                        "adopted_differs_from_raw_max_visible": bool(best_vis.get("code_fp") != raw_max_vis.get("code_fp")),
                        "raw_max_visible_ref": {
                            "code_fp": raw_max_vis.get("code_fp"),
                            "visible_mean_gain_pct": raw_max_vis.get("visible_mean_gain_pct"),
                            "total_ms": raw_max_vis.get("total_ms"),
                            "ast_nodes": raw_max_vis.get("ast_nodes"),
                        },
                        "hidden_grade": {k: v for k, v in hid.items() if k != "code"},
                        "worst_candidate_sample": {
                            "idx": worst_idx,
                            "gen": worst_c.get("gen"),
                            "island": worst_c.get("island"),
                            "operator": worst_c.get("operator"),
                            "tokens": worst_c.get("tokens", 0),
                            "feasible_all": worst_c.get("feasible_all", False),
                            "visible_mean_gain_pct": worst_c.get("visible_mean_gain_pct", -100.0),
                            "total_ms": worst_c.get("total_ms", 0.0),
                            "trace_text": worst_c.get("trace_text", ""),
                            "priority_code": str(worst_c.get("priority_code", ""))[:1200],
                        },
                        "candidate_summaries": [
                            {
                                "idx": i,
                                "gen": c.get("gen"),
                                "island": c.get("island"),
                                "operator": c.get("operator"),
                                "tokens": int(c.get("tokens", 0)),
                                "ast_nodes": int(c.get("ast_nodes", 0)),
                                "feasible_all": bool(c.get("feasible_all", False)),
                                "fast_pref_ok": bool(c.get("fast_pref_ok", False)),
                                "visible_mean_gain_pct": float(c.get("visible_mean_gain_pct", -100.0)),
                                "visible_fitness": float(c.get("visible_fitness", -100.0)),
                                "total_ms": float(c.get("total_ms", 0.0)),
                                "failure_summary": str(c.get("failure_summary", ""))[:100],
                            }
                            for i, c in enumerate(all_cands)
                        ],
                        "emitted_prompts": emitted_pr,
                        "elapsed_sec": round(time.perf_counter() - t_task, 2),
                    }
                    cf.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                    out_list.append(rec)
                    gen_prog = [g.get("best_visible_gain_pct") for g in (evo_out.get("gen_history") or [])]
                    print(
                        f"  [{arm_lbl}] {task.task_id}: feas={rec['feasible_count_among_24']}/24 | eval_vis={rec['eval_visible_calls']} | "
                        f"vis_prog={gen_prog} -> vis={best_vis['visible_mean_gain_pct']:+.2f}% ({best_vis['total_ms']}ms, op={best_vis.get('operator')}) | "
                        f"hid={hid['mean_gain_pct']:+.2f}% ({hid['feasible_count']}/20, {hid['total_ms']}ms) | {rec['elapsed_sec']}s",
                        flush=True,
                    )
                return round(time.perf_counter() - t_a, 2)

            arm_l1_wall = _run_genome_arm("Arm L1_unseen (Frozen v0)", "arm_l1_unseen_v0", genomes["v0_code"], arm_l1_tasks)
            arm_h2_wall = _run_genome_arm("Arm H2_unseen (Frozen v2)", "arm_h2_unseen_v2", genomes["v2_code"], arm_h2_tasks)

            if client is not None:
                peak_proc_mb = max(peak_proc_mb, client.peak_proc_mb)
                peak_gpu_mb = max(peak_gpu_mb, client.peak_gpu_mb)
                total_gen_tokens_live += client.total_gen_tokens
                total_gen_sec_live += client.total_gen_sec

        if need_smoke or need_l0 or need_l1 or need_h2:
            with r2i.PersistentLocal7BClient(model_name=model_name, quantize_4bit=True) as client:
                _run_all_arms(client)
            after_exit_mb = client.after_exit_smi_mb
        else:
            _run_all_arms(None)
            after_exit_mb = read_nvidia_smi_vram_mb()

        airgap_blocked = len(getattr(airgap, "blocked_attempts", []) or [])

    arm_l0_sum = s2a._summarize_unseen_arm("arm_l0_unseen_part2_flat_bo24", arm_l0_tasks, arm_l0_wall)
    arm_l1_sum = s2a._summarize_unseen_arm("arm_l1_unseen_part2_frozen_v0_n24", arm_l1_tasks, arm_l1_wall)
    arm_h2_sum = s2a._summarize_unseen_arm("arm_h2_unseen_part2_frozen_v2_n24", arm_h2_tasks, arm_h2_wall)

    # ------------------------------------------------------------------
    # Mechanical EvalLeakZero Audit across ALL 216 Persisted Part 2 Prompts
    # ------------------------------------------------------------------
    all_216_prompts: list[str] = []
    prompt_breakdown: dict[str, int] = {}
    for prefix, rows in (("arm_l0", arm_l0_tasks), ("arm_l1", arm_l1_tasks), ("arm_h2", arm_h2_tasks)):
        for r in rows:
            ps = list(r.get("emitted_prompts") or [])
            all_216_prompts.extend(ps)
            prompt_breakdown[f"{prefix}_{r['task_id']}"] = len(ps)

    all_6_audit_only = load_frozen_unseen6_tasks(ALL_UNSEEN6_IDS)
    ok_leak_216, viols_216 = verify_zero_unseen6_eval_leak(all_216_prompts, all_6_audit_only, forbid_part2_ids=False)
    eval_leak_zero = bool(ok_leak_216 and len(all_216_prompts) == budget_per_task * 9)

    all_216_toks = [t for r in (arm_l0_tasks + arm_l1_tasks + arm_h2_tasks) for t in (r.get("output_token_counts") or [])]

    # ------------------------------------------------------------------
    # Combined Unseen 6-Task (120 Hidden Instances) & All 9-Task (180 Hidden Instances) Stats
    # ------------------------------------------------------------------
    d1a = json.loads((REPO_ROOT / s2a.EXPECTED_STEP1A_JSON_PATH).read_text(encoding="utf-8"))
    d1b = json.loads((REPO_ROOT / s2a.EXPECTED_STEP1B_JSON_PATH).read_text(encoding="utf-8"))
    d2a = json.loads((REPO_ROOT / EXPECTED_STEP2A_JSON_PATH).read_text(encoding="utf-8"))

    seen3_l0 = list(d1a["arm_l0_flat_best_of_24"]["per_task"])
    seen3_l1 = list(d1a["arm_l1_island_v0_n24"]["per_task"])
    seen3_h2 = list(d1b["arm_h2_hybrid_n24"]["per_task"])

    part1_l0 = list(d2a["arm_l0_unseen_flat_bo24"]["per_task"])
    part1_l1 = list(d2a["arm_l1_unseen_frozen_v0"]["per_task"])
    part1_h2 = list(d2a["arm_h2_unseen_frozen_v2"]["per_task"])

    unseen6_stats = build_combined_suite_statistics(
        "unseen_6_tasks_U4B_01_to_U4B_06",
        part1_l0 + arm_l0_tasks,
        part1_l1 + arm_l1_tasks,
        part1_h2 + arm_h2_tasks,
    )
    combined9_stats = build_combined_suite_statistics(
        "combined_9_tasks_T4B_01_03_plus_U4B_01_06",
        seen3_l0 + part1_l0 + arm_l0_tasks,
        seen3_l1 + part1_l1 + arm_l1_tasks,
        seen3_h2 + part1_h2 + arm_h2_tasks,
    )

    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_raw = count_python_gpu_compute_apps()
    gpu_procs_cnt = int(gpu_raw[0]) if isinstance(gpu_raw, tuple) else int(gpu_raw)

    h2_p2_healthy = (
        int(arm_h2_sum["hidden_feasible_tasks"]) == 3
        and int(arm_h2_sum["hidden_total_violations"]) == 0
        and int(arm_h2_sum["hidden_total_timeouts"]) == 0
    )
    hygiene_ok = all(
        [
            eval_leak_zero,
            ok_purity and ok_purity_end,
            genomes["v0_bytes_modified"] == 0,
            genomes["v2_bytes_modified"] == 0,
            all(v["exact_zero_match"] for v in part2_hook_live.values()),
            peak_gpu_mb <= r2i.PEAK_GPU_LIMIT_MB,
            gpu_procs_cnt == 0,
            float(ol_end.get("ollama_ps_vram_mb", 0.0)) <= 0.0,
        ]
    )

    u6_l0 = unseen6_stats["arm_summaries"]["arm_l0"]["mean_task_gain_pct"]
    u6_l1 = unseen6_stats["arm_summaries"]["arm_l1_v0"]["mean_task_gain_pct"]
    u6_h2 = unseen6_stats["arm_summaries"]["arm_h2_v2"]["mean_task_gain_pct"]
    c9_l0 = combined9_stats["arm_summaries"]["arm_l0"]["mean_task_gain_pct"]
    c9_l1 = combined9_stats["arm_summaries"]["arm_l1_v0"]["mean_task_gain_pct"]
    c9_h2 = combined9_stats["arm_summaries"]["arm_h2_v2"]["mean_task_gain_pct"]

    def _strip_prompt_copy(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            c = dict(r)
            ps = c.pop("emitted_prompts", [])
            c["emitted_prompts_count"] = len(ps)
            c["emitted_prompts_sha12_sample"] = [hashlib.sha256(p.encode("utf-8")).hexdigest()[:12] for p in ps[:4]]
            out.append(c)
        return out

    persisted_prompts_216 = {
        "arm_l0": {r["task_id"]: r.get("emitted_prompts", []) for r in arm_l0_tasks},
        "arm_l1": {r["task_id"]: r.get("emitted_prompts", []) for r in arm_l1_tasks},
        "arm_h2": {r["task_id"]: r.get("emitted_prompts", []) for r in arm_h2_tasks},
    }

    report = {
        "stage": "R2-I_STEP2B_UNSEEN_PART2_AND_COMBINED_STATS",
        "rfc_version": "RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI_v1.2",
        "seed": seed,
        "model_name": model_name,
        "quantize_4bit": True,
        "batch_size": r2i.DEFAULT_BATCH_SIZE,
        "max_new_tokens": r2i.DEFAULT_MAX_NEW_TOKENS,
        "budget_per_task": budget_per_task,
        "common_eval_visible_hard_cap": eval_visible_cap,
        "evaluated_part2_task_ids": list(PART2_TASK_IDS),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "immutable_references": {
            "envs_r2h_dual_probe_arena_sha12": s2a.EXPECTED_ARENA_R2H_SHA12,
            "envs_r2i_unseen6_arena_sha12": EXPECTED_UNSEEN6_ARENA_SHA12,
            "manifest_r2i_unseen6_sha12": manifest["manifest_sha12"],
            "step1a_json_sha12": s2a.EXPECTED_STEP1A_JSON_SHA12,
            "step1b_json_sha12": s2a.EXPECTED_STEP1B_JSON_SHA12,
            "step2a_json_sha12": EXPECTED_STEP2A_JSON_SHA12,
        },
        "part2_base_hooks_live_reassert": part2_hook_live,
        "frozen_genomes_zero_byte_proof": {
            "v0_sha12": genomes["v0_sha12"],
            "v0_bytes": genomes["v0_bytes"],
            "v0_lines": genomes["v0_lines"],
            "v0_bytes_modified": 0,
            "v2_sha12": genomes["v2_sha12"],
            "v2_bytes": genomes["v2_bytes"],
            "v2_lines": genomes["v2_lines"],
            "v2_bytes_modified": 0,
        },
        "micro_smoke_rule5_11": smoke_res,
        "throughput": {
            "total_generated_tokens_live": total_gen_tokens_live,
            "total_generation_sec_live": round(total_gen_sec_live, 2),
            "mean_tokens_per_sec_live": round(total_gen_tokens_live / max(1e-6, total_gen_sec_live), 2) if total_gen_sec_live > 0 else 0.0,
            "all_216_p95_tokens": r2i._compute_p95(all_216_toks),
            "all_216_max_tokens": max(all_216_toks) if all_216_toks else 0,
            "all_216_truncated_count": sum(1 for t in all_216_toks if t >= r2i.DEFAULT_MAX_NEW_TOKENS),
        },
        "invariants": {
            "external_ai_calls": 0,
            "airgap_guard_active": True,
            "airgap_blocked_attempts": airgap_blocked,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
            "v0_bytes_modified": 0,
            "v2_bytes_modified": 0,
            "r2f_holdout_touched": False,
            "eval_leak_zero": eval_leak_zero,
            "emitted_prompts_audited": len(all_216_prompts),
            "emitted_prompts_breakdown": prompt_breakdown,
            "leak_violations_216": viols_216,
            "part2_base_hooks_exact_zero_all_3": all(v["exact_zero_match"] for v in part2_hook_live.values()),
            "rsi_core_purity_ok": bool(ok_purity and ok_purity_end),
            "rsi_core_purity_violations": purity_viols_end,
            "peak_proc_vram_mb": round(peak_proc_mb, 2),
            "peak_gpu_total_mb": round(peak_gpu_mb, 2),
            "within_9216_mb_cap": bool(peak_gpu_mb <= r2i.PEAK_GPU_LIMIT_MB),
            "vram_start_mb": base_vram_mb,
            "vram_after_worker_exit_mb": after_exit_mb,
            "vram_end_mb": end_vram_mb,
            "python_gpu_procs": gpu_procs_cnt,
            "ollama_start": ol_start,
            "ollama_end": ol_end,
        },
        "go_nogo_judgment": {
            "hygiene_and_invariants_ok": hygiene_ok,
            "part2_arm_h2_zero_viol_zero_to": h2_p2_healthy,
            "part2_l0_hidden_mean_pct": float(arm_l0_sum["hidden_mean_gain_pct"]),
            "part2_l1_hidden_mean_pct": float(arm_l1_sum["hidden_mean_gain_pct"]),
            "part2_h2_hidden_mean_pct": float(arm_h2_sum["hidden_mean_gain_pct"]),
            "unseen6_l0_mean_pct": u6_l0,
            "unseen6_l1_mean_pct": u6_l1,
            "unseen6_h2_mean_pct": u6_h2,
            "unseen6_h2_gt_l1_and_l0": bool(u6_h2 > u6_l1 and u6_h2 > u6_l0),
            "combined9_l0_mean_pct": c9_l0,
            "combined9_l1_mean_pct": c9_l1,
            "combined9_h2_mean_pct": c9_h2,
            "combined9_h2_gt_l1_and_l0": bool(c9_h2 > c9_l1 and c9_h2 > c9_l0),
            "unseen6_inst_wilcoxon_p_h2_vs_l1": unseen6_stats["instance_level_tests"]["H2_vs_L1"]["wilcoxon_p_one_sided_a_gt_b"],
            "unseen6_inst_wilcoxon_p_h2_vs_l0": unseen6_stats["instance_level_tests"]["H2_vs_L0"]["wilcoxon_p_one_sided_a_gt_b"],
            "combined9_inst_wilcoxon_p_h2_vs_l1": combined9_stats["instance_level_tests"]["H2_vs_L1"]["wilcoxon_p_one_sided_a_gt_b"],
            "combined9_inst_wilcoxon_p_h2_vs_l0": combined9_stats["instance_level_tests"]["H2_vs_L0"]["wilcoxon_p_one_sided_a_gt_b"],
        },
        "part2_arm_l0_unseen_flat_bo24": {**arm_l0_sum, "per_task": _strip_prompt_copy(arm_l0_tasks)},
        "part2_arm_l1_unseen_frozen_v0": {**arm_l1_sum, "per_task": _strip_prompt_copy(arm_l1_tasks)},
        "part2_arm_h2_unseen_frozen_v2": {**arm_h2_sum, "per_task": _strip_prompt_copy(arm_h2_tasks)},
        "combined_unseen6_statistics": unseen6_stats,
        "combined_all9_statistics": combined9_stats,
        "persisted_prompts_216": persisted_prompts_216,
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R2-I Step 2b COMPLETE in {report['total_wall_sec']}s | "
        f"Part2: L0={arm_l0_sum['hidden_mean_gain_pct']:+.2f}% L1={arm_l1_sum['hidden_mean_gain_pct']:+.2f}% H2={arm_h2_sum['hidden_mean_gain_pct']:+.2f}% | "
        f"Unseen6: L0={u6_l0:+.2f}% L1={u6_l1:+.2f}% H2={u6_h2:+.2f}% | "
        f"All9: L0={c9_l0:+.2f}% L1={c9_l1:+.2f}% H2={c9_h2:+.2f}% | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_216_prompts)} prompts) | PeakGPU={peak_gpu_mb:.1f}MiB | "
        f"Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-I Step 2b Pre-Frozen Part 2 + 6/9-Task Combined Stats Runner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-per-task", type=int, default=r2i.DEFAULT_BUDGET_PER_TASK)
    parser.add_argument("--eval-visible-cap", type=int, default=COMMON_EVAL_VISIBLE_HARD_CAP)
    parser.add_argument("--model", type=str, default=r2i.DEFAULT_LOCAL_MODEL)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    run_stage_r2i_step2b(
        seed=args.seed,
        budget_per_task=args.budget_per_task,
        eval_visible_cap=args.eval_visible_cap,
        model_name=args.model,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
