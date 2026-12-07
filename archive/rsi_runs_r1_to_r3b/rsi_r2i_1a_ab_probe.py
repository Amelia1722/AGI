"""Stage R2-I Step 1A Rule 9 Lightweight A/B Probe on `T4B_01` (`rsi_r2i_1a_ab_probe.py`).

Compares two 7B-compatible local evolution designs under IDENTICAL budget (8 candidates each: 4 Gen0 + 4 Gen1),
IDENTICAL local model (`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4, `AirGapGuard` ON, `external_ai_calls == 0`),
and IDENTICAL visible latency target (`<= 350ms` across 10 visible calibration instances):

- **Plan A (Principal / Highest Ceiling — AlphaEvolve Full-Code Mutation)**:
  Seeds the 7B model with the working classical `FFD-L1` baseline `def solve(x):` code and evolves full `solve(x)`.
- **Plan B (Fastest Verification — FunSearch / EoH Priority-Function Evolution)**:
  Fixes the exact `FFD-L1` feasibility-preserving decoder in a runner-side temporary wrapper (ZERO edits to
  `envs/r2h_dual_probe_arena.py`) and evolves ONLY the compact priority functions `item_priority` + `bin_priority`.

Winner Criterion (User / Audit §5.28):
- If Plan A achieves `visible_feasible_rate >= 50%` (`>= 4/8`) AND `hidden_ood_gain_pct >= +1.5%` AND
  `hidden_timed_out == False` (`20/20` feasible), ADOPT Plan A for Step 1A main run; otherwise compare with Plan B.

STOPS immediately after saving `sandbox_outputs/rsi_r2i/stage_r2i_1a_ab_probe_seed0.json` for independent audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rsi_r2i_local_inner_run as r2i
from core.tool_execution_protocol import ToolExecutionProtocol
from envs.r2h_dual_probe_arena import (
    DomainBJudge,
    DomainBTask,
    build_domain_b_tasks,
    verify_zero_r2h_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_core_purity
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi.r2b_bootstrap_engine import extract_python_code_block
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_1a_ab_probe_seed0.json"

# Exact classical FFD-L1 baseline implementation of `def solve(x):` (verified 0.00% gain, 100% feasible)
BASELINE_FFD_L1_SOLVE_CODE: str = r'''def solve(x):
    cap = x["capacity"]
    items = x["items"]
    n = len(items)
    order = sorted(range(n), key=lambda i: sum(items[i][k] / cap[k] for k in range(4)), reverse=True)
    bins = []
    loads = []
    for idx in order:
        it = items[idx]
        placed = False
        for b_i, ld in enumerate(loads):
            if (
                ld[0] + it[0] <= cap[0]
                and ld[1] + it[1] <= cap[1]
                and ld[2] + it[2] <= cap[2]
                and ld[3] + it[3] <= cap[3]
            ):
                bins[b_i].append(idx)
                ld[0] += it[0]
                ld[1] += it[1]
                ld[2] += it[2]
                ld[3] += it[3]
                placed = True
                break
        if not placed:
            bins.append([idx])
            loads.append([it[0], it[1], it[2], it[3]])
    return bins
'''

# Plan B: Baseline priority functions (reproduces FFD-L1 identically when plugged into the fixed decoder)
BASELINE_PLAN_B_PRIORITY_CODE: str = r'''def item_priority(item, cap):
    return sum(item[k] / cap[k] for k in range(4))

def bin_priority(item, rem, cap):
    return 0.0
'''

# Runner-side temporary feasibility-preserving decoder wrapper for Plan B (replaces ONLY priority functions of FFD-L1)
PLAN_B_FIXED_DECODER_TAIL: str = r'''
def solve(x):
    cap = x["capacity"]
    items = x["items"]
    n = len(items)
    order = sorted(range(n), key=lambda i: item_priority(items[i], cap), reverse=True)
    bins = []
    rems = []
    for idx in order:
        it = items[idx]
        i0, i1, i2, i3 = it[0], it[1], it[2], it[3]
        best_b = -1
        best_sc = -1e30
        for b_i, rm in enumerate(rems):
            if i0 <= rm[0] and i1 <= rm[1] and i2 <= rm[2] and i3 <= rm[3]:
                sc = float(bin_priority(it, rm, cap))
                if sc > best_sc:
                    best_sc = sc
                    best_b = b_i
        if best_b >= 0:
            bins[best_b].append(idx)
            rm = rems[best_b]
            rm[0] -= i0
            rm[1] -= i1
            rm[2] -= i2
            rm[3] -= i3
        else:
            bins.append([idx])
            rems.append([cap[0] - i0, cap[1] - i1, cap[2] - i2, cap[3] - i3])
    return bins
'''

PLAN_B_SYSTEM_PROMPT: str = (
    "You are an expert mathematical heuristic designer (FunSearch / EoH style).\n"
    "Output AT MOST 2 short sentences explaining your priority idea, then ONE clean ```python ... ``` block defining EXACTLY two fast pure-Python functions:\n"
    "1. `def item_priority(item, cap):` -> float (higher = item placed earlier).\n"
    "2. `def bin_priority(item, rem, cap):` -> float (higher = open feasible bin preferred; ONLY called on bins where item fits in all 4 dims).\n"
    "STRICT RULES:\n"
    "- Keep both functions ultra-fast O(1) arithmetic (called ~15,000 times per instance; avoid loops/imports if direct 4-dim math suffices).\n"
    "- Allowed imports ONLY: math. Do NOT define `solve(x)` (the fixed feasibility decoder calls your two functions automatically).\n"
    "- NEVER call `.remove(...)` or `type(...)`."
)


def extract_plan_b_code(raw: str) -> str:
    s = str(raw or "").strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if "def item_priority(" in b and "def bin_priority(" in b:
            return b.strip()
    if blocks:
        return blocks[-1].strip()
    return extract_python_code_block(s)


def wrap_plan_b_priority_as_solve(priority_code: str) -> str:
    src = str(priority_code or "").strip()
    if not src or "def item_priority(" not in src or "def bin_priority(" not in src:
        return ""
    # Strip any accidental def solve(x) if model ignored instructions
    if "\ndef solve(" in src or src.startswith("def solve("):
        src = src.split("def solve(")[0].rstrip()
    return src + "\n\n" + PLAN_B_FIXED_DECODER_TAIL.strip() + "\n"


def run_plan_a(
    task: DomainBTask,
    client: r2i.PersistentLocal7BClient,
    judge: DomainBJudge,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Plan A: AlphaEvolve full-code mutation seeded with working classical FFD-L1 baseline (4 Gen0 + 4 Gen1 = 8)."""
    t0 = time.perf_counter()
    view = r2i.build_blind_opt_view(task)
    base_ev = r2i.evaluate_candidate_visible_fair(task, BASELINE_FFD_L1_SOLVE_CODE, judge=judge)
    header = (
        f"Input/Output Schema: {view['input_schema']}\n"
        f"Specification:\n{view['spec_text']}\n\n"
        f"Sample Instance Preview:\n{json.dumps(view['sample_preview'], ensure_ascii=False)}\n\n"
        f"Working Baseline Code (100% feasible, visible gain={base_ev['visible_mean_gain_pct']:+.2f}%, total_ms={base_ev['total_ms']}ms):\n"
        f"```python\n{BASELINE_FFD_L1_SOLVE_CODE.strip()}\n```"
    )

    # Gen 0: 4 diverse mutations of the working baseline
    g0_dirs = [
        "Upgrade the bin-selection criterion from First-Fit to a tight Best-Fit / dot-product / residual-balance score while keeping `order` and exact capacity checks bug-free (<= 350ms visible).",
        "Change the constructive algorithm to a bin-centric packing loop (seed each new bin with a high max-dim item, then greedily add the best complementary fitting item using normalized dot-product / balance score) keeping <= 350ms visible.",
        "Build a fast multi-rule portfolio inside `solve(x)` that runs 4–5 distinct fast ordering & best-fit scoring rules (e.g. L_inf, L2, dot-product, residual imbalance) and returns the packing with fewest bins (<= 350ms visible).",
        "Keep a strong fast constructive packing, then add a lean bounded post-processing pass (try emptying the least-loaded bins by relocating their items into other bins with slack) strictly keeping <= 350ms visible and NEVER calling `.remove()`.",
    ]
    g0_prompts = [
        f"{header}\n\nModification #{i + 1}: {d}\n"
        "IMPORTANT: Preserve exact original item indices `0..N-1` (do NOT sort `items` in-place!), keep `loads` separate from `bins`, NEVER use `.remove()`. "
        "Output ONE clean, bug-free ```python ... ``` block defining `def solve(x):`."
        for i, d in enumerate(g0_dirs)
    ]
    g0_temps = [0.20, 0.30, 0.40, 0.50]

    print("\n--- [Plan A: AlphaEvolve Seeded Mutation] Gen 0 (4 candidates) ---", flush=True)
    rep0 = client.generate_batch(g0_prompts, temperatures=g0_temps, seed=seed + 101)
    cands: list[dict[str, Any]] = []
    all_prompts = list(g0_prompts)
    for i, (raw, ntok) in enumerate(zip(rep0["outputs"], rep0["output_token_counts"])):
        ev = r2i.evaluate_candidate_visible_fair(task, raw, judge=judge)
        ev["gen"] = 0
        ev["idx"] = i
        ev["tokens"] = int(ntok)
        cands.append(ev)
        print(
            f"  [A Gen0 #{i}] feas={ev['feasible_all']} ({ev['feasible_count']}/10) vis_gain={ev['visible_mean_gain_pct']:+.2f}% "
            f"ms={ev['total_ms']}ms toks={ntok} err={ev['failure_summary'][:70]}",
            flush=True,
        )

    # Select top elites (fall back to baseline if none feasible)
    pool = [base_ev] + cands
    pool_sorted = sorted(pool, key=r2i.visible_adoption_rank_key, reverse=True)
    e0 = pool_sorted[0]
    e1 = next((c for c in pool_sorted[1:] if c["code_fp"] != e0["code_fp"] and c["feasible_all"]), e0)

    # Gen 1: 4 visible-feedback mutations from Gen 0 elites
    g1_prompts = [
        (
            f"{header}\n\nBest Gen-0 Candidate (vis_gain={e0['visible_mean_gain_pct']:+.2f}%, total_ms={e0['total_ms']}ms):\n"
            f"```python\n{e0['code']}\n```\nVisible Trace: {e0['trace_text']}\n\n"
            "Mutation #1 (Bottleneck Scoring Refinement): Improve the scoring formula and tie-breaking to gain more bins on the worst3 instances while keeping 100% feasibility and <= 350ms total. Output ONE ```python ... ``` block."
        ),
        (
            f"{header}\n\nBest Gen-0 Candidate (vis_gain={e0['visible_mean_gain_pct']:+.2f}%, total_ms={e0['total_ms']}ms):\n"
            f"```python\n{e0['code']}\n```\nVisible Trace: {e0['trace_text']}\n\n"
            "Mutation #2 (Add Fast Post-Packing Bin-Emptying / 1-2 Swap Polish): Add a fast bounded cleanup pass that tries to empty the 3–5 least-loaded bins by moving or 1-for-1 swapping items into remaining bins, keeping total_ms <= 350ms and NEVER calling `.remove()`. Output ONE ```python ... ``` block."
        ),
        (
            f"{header}\n\nElite A (vis_gain={e0['visible_mean_gain_pct']:+.2f}%, {e0['total_ms']}ms):\n```python\n{e0['code'][:1800]}\n```\n"
            f"Elite B (vis_gain={e1['visible_mean_gain_pct']:+.2f}%, {e1['total_ms']}ms):\n```python\n{e1['code'][:1800]}\n```\n\n"
            "Mutation #3 (Hybrid Portfolio): Combine the best mechanisms of Elite A and Elite B (or run both strategies + a third complementary variant and return the minimum-bin packing) strictly within <= 350ms total. Output ONE ```python ... ``` block."
        ),
        (
            f"{header}\n\nBest Gen-0 Candidate (vis_gain={e0['visible_mean_gain_pct']:+.2f}%, total_ms={e0['total_ms']}ms):\n"
            f"```python\n{e0['code']}\n```\nVisible Trace: {e0['trace_text']}\n\n"
            "Mutation #4 (Alternative Bin-Centric / Dynamic-Weight Heuristic): Redesign using dynamic dimension weights (scaling each dimension by remaining demand) + complementary bin filling, staying 100% feasible and <= 350ms total. Output ONE ```python ... ``` block."
        ),
    ]
    g1_temps = [0.25, 0.35, 0.40, 0.55]
    all_prompts.extend(g1_prompts)

    print("--- [Plan A: AlphaEvolve Seeded Mutation] Gen 1 (4 mutations) ---", flush=True)
    rep1 = client.generate_batch(g1_prompts, temperatures=g1_temps, seed=seed + 202)
    for i, (raw, ntok) in enumerate(zip(rep1["outputs"], rep1["output_token_counts"])):
        ev = r2i.evaluate_candidate_visible_fair(task, raw, judge=judge)
        ev["gen"] = 1
        ev["idx"] = 4 + i
        ev["tokens"] = int(ntok)
        cands.append(ev)
        print(
            f"  [A Gen1 #{4+i}] feas={ev['feasible_all']} ({ev['feasible_count']}/10) vis_gain={ev['visible_mean_gain_pct']:+.2f}% "
            f"ms={ev['total_ms']}ms toks={ntok} err={ev['failure_summary'][:70]}",
            flush=True,
        )

    best = max(cands, key=r2i.visible_adoption_rank_key)
    hid = judge.evaluate_hidden_ood(task, best["code"])
    feas_cnt = sum(1 for c in cands if c["feasible_all"])
    print(
        f"=== [Plan A SUMMARY] vis_feas={feas_cnt}/8 ({100*feas_cnt/8:.1f}%) | "
        f"best_vis={best['visible_mean_gain_pct']:+.2f}% ({best['total_ms']}ms) | "
        f"hid_ood={hid['mean_gain_pct']:+.2f}% ({hid['feasible_count']}/20, {hid['total_ms']}ms, to={hid['timed_out']}) ===",
        flush=True,
    )
    return {
        "plan": "Plan_A_AlphaEvolve_Baseline_Seeded",
        "candidates_total": len(cands),
        "visible_feasible_count": feas_cnt,
        "visible_feasible_rate_pct": round(100.0 * feas_cnt / len(cands), 1),
        "best_visible_gain_pct": best["visible_mean_gain_pct"],
        "best_visible_ms": best["total_ms"],
        "hidden_ood_feasible_all": bool(hid["feasible_all"]),
        "hidden_ood_feasible_count": int(hid["feasible_count"]),
        "hidden_ood_timed_out": bool(hid["timed_out"]),
        "hidden_ood_gain_pct": float(hid["mean_gain_pct"]),
        "hidden_ood_total_ms": float(hid["total_ms"]),
        "adopted_code": best["code"],
        "adopted_trace": best["trace_text"],
        "candidates": [
            {
                "gen": c["gen"],
                "idx": c["idx"],
                "tokens": c["tokens"],
                "feasible_all": c["feasible_all"],
                "visible_mean_gain_pct": c["visible_mean_gain_pct"],
                "total_ms": c["total_ms"],
                "failure_summary": c["failure_summary"][:120],
                "code": c["code"][:2200],
            }
            for c in cands
        ],
        "emitted_prompts": all_prompts,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_plan_b(
    task: DomainBTask,
    client: r2i.PersistentLocal7BClient,
    judge: DomainBJudge,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Plan B: FunSearch / EoH Priority-Function Evolution inside fixed FFD-L1 feasibility decoder (4 Gen0 + 4 Gen1 = 8)."""
    t0 = time.perf_counter()
    view = r2i.build_blind_opt_view(task)
    base_wrapped = wrap_plan_b_priority_as_solve(BASELINE_PLAN_B_PRIORITY_CODE)
    base_ev = r2i.evaluate_candidate_visible_fair(task, base_wrapped, judge=judge)

    header = (
        "Task: Evolve priority functions for 4-Dimensional Vector Bin Packing.\n"
        "A fixed feasibility-preserving decoder sorts all items descending by `item_priority(item, cap)`, "
        "then places each item into the open feasible bin (`item[k] <= rem[k]` for k=0..3) that MAXIMIZES `bin_priority(item, rem, cap)`.\n"
        f"Calibration: 10 visible instances (baseline FFD-L1 gain={base_ev['visible_mean_gain_pct']:+.2f}%, total_ms={base_ev['total_ms']}ms). "
        "Target visible total_ms <= 350ms (so 20 larger hidden OOD instances stay well under 3000ms).\n"
        f"Sample Preview: {json.dumps(view['sample_preview'], ensure_ascii=False)}\n\n"
        f"Baseline Priority Functions (identical to FFD-L1):\n```python\n{BASELINE_PLAN_B_PRIORITY_CODE.strip()}\n```"
    )

    g0_dirs = [
        "Dot-Product / Complementary Fit: prioritize high max-dim items first, and score bins by high normalized dot product between `item` and `rem` (favoring complementary alignment).",
        "Residual Balance / Tightness: score bins by minimizing remaining capacity after placement AND penalizing max-minus-min imbalance of remaining dimensions `(rem[k] - item[k]) / cap[k]`.",
        "L2 / Bottleneck Tight-Fit: prioritize items by L2 or L_inf + L1 blend, and score bins by negative sum-of-squares of residual ratios `((rem[k] - item[k]) / cap[k]) ** 2`.",
        "Exponential / Barrier Tightness: score bins by rewarding dimensions that become nearly full (`rem[k] - item[k]` very small) while discouraging stranding tiny unusable slivers across dimensions.",
    ]
    g0_prompts = [
        f"{header}\n\nIdea #{i + 1}: {d}\nOutput ONE clean fast ```python ... ``` block defining `item_priority(item, cap)` and `bin_priority(item, rem, cap)`."
        for i, d in enumerate(g0_dirs)
    ]
    g0_temps = [0.20, 0.30, 0.40, 0.50]

    print("\n--- [Plan B: FunSearch Priority-Function Evolution] Gen 0 (4 candidates) ---", flush=True)
    rep0 = client.generate_batch(g0_prompts, temperatures=g0_temps, seed=seed + 303, system_prompt=PLAN_B_SYSTEM_PROMPT)
    cands: list[dict[str, Any]] = []
    all_prompts = list(g0_prompts)
    for i, (raw, ntok) in enumerate(zip(rep0["outputs"], rep0["output_token_counts"])):
        pcode = extract_plan_b_code(raw)
        wrapped = wrap_plan_b_priority_as_solve(pcode)
        ev = r2i.evaluate_candidate_visible_fair(task, wrapped, judge=judge)
        ev["priority_code"] = pcode
        ev["gen"] = 0
        ev["idx"] = i
        ev["tokens"] = int(ntok)
        cands.append(ev)
        print(
            f"  [B Gen0 #{i}] feas={ev['feasible_all']} ({ev['feasible_count']}/10) vis_gain={ev['visible_mean_gain_pct']:+.2f}% "
            f"ms={ev['total_ms']}ms toks={ntok} err={ev['failure_summary'][:70]}",
            flush=True,
        )

    pool = [{**base_ev, "priority_code": BASELINE_PLAN_B_PRIORITY_CODE}] + cands
    pool_sorted = sorted(pool, key=r2i.visible_adoption_rank_key, reverse=True)
    e0 = pool_sorted[0]
    e1 = next((c for c in pool_sorted[1:] if c["code_fp"] != e0["code_fp"] and c["feasible_all"]), e0)

    g1_prompts = [
        (
            f"{header}\n\nBest Gen-0 Priority (vis_gain={e0['visible_mean_gain_pct']:+.2f}%, {e0['total_ms']}ms):\n"
            f"```python\n{e0['priority_code']}\n```\nVisible Trace: {e0['trace_text']}\n\n"
            "Mutation #1: Refine the weighting terms and nonlinear penalties in `item_priority` and `bin_priority` to improve the worst3 visible instances while staying ultra-fast O(1). Output ONE ```python ... ``` block."
        ),
        (
            f"{header}\n\nParent A (vis_gain={e0['visible_mean_gain_pct']:+.2f}%):\n```python\n{e0['priority_code']}\n```\n"
            f"Parent B (vis_gain={e1['visible_mean_gain_pct']:+.2f}%):\n```python\n{e1['priority_code']}\n```\n\n"
            "Mutation #2 (Crossover): Combine the strongest mathematical terms of Parent A and Parent B into one clean O(1) pair of priority functions. Output ONE ```python ... ``` block."
        ),
        (
            f"{header}\n\nBest Gen-0 Priority (vis_gain={e0['visible_mean_gain_pct']:+.2f}%):\n"
            f"```python\n{e0['priority_code']}\n```\nVisible Trace: {e0['trace_text']}\n\n"
            "Mutation #3 (Cosine/Angle + Residual Variance): Incorporate angle/cosine similarity between `item` and `rem` plus explicit variance penalty on post-placement residuals. Output ONE ```python ... ``` block."
        ),
        (
            f"{header}\n\nBest Gen-0 Priority (vis_gain={e0['visible_mean_gain_pct']:+.2f}%):\n"
            f"```python\n{e0['priority_code']}\n```\nVisible Trace: {e0['trace_text']}\n\n"
            "Mutation #4 (Dominant-Spike Ordering + Exact-Fill Bonus): Order items by dominant-dimension spike ratio (`max(r) + alpha*sum(r)`) and add a strong bonus when placing `item` leaves remaining capacity tightly balanced across all 4 dims. Output ONE ```python ... ``` block."
        ),
    ]
    g1_temps = [0.25, 0.35, 0.45, 0.55]
    all_prompts.extend(g1_prompts)

    print("--- [Plan B: FunSearch Priority-Function Evolution] Gen 1 (4 mutations) ---", flush=True)
    rep1 = client.generate_batch(g1_prompts, temperatures=g1_temps, seed=seed + 404, system_prompt=PLAN_B_SYSTEM_PROMPT)
    for i, (raw, ntok) in enumerate(zip(rep1["outputs"], rep1["output_token_counts"])):
        pcode = extract_plan_b_code(raw)
        wrapped = wrap_plan_b_priority_as_solve(pcode)
        ev = r2i.evaluate_candidate_visible_fair(task, wrapped, judge=judge)
        ev["priority_code"] = pcode
        ev["gen"] = 1
        ev["idx"] = 4 + i
        ev["tokens"] = int(ntok)
        cands.append(ev)
        print(
            f"  [B Gen1 #{4+i}] feas={ev['feasible_all']} ({ev['feasible_count']}/10) vis_gain={ev['visible_mean_gain_pct']:+.2f}% "
            f"ms={ev['total_ms']}ms toks={ntok} err={ev['failure_summary'][:70]}",
            flush=True,
        )

    best = max(cands, key=r2i.visible_adoption_rank_key)
    hid = judge.evaluate_hidden_ood(task, best["code"])
    feas_cnt = sum(1 for c in cands if c["feasible_all"])
    print(
        f"=== [Plan B SUMMARY] vis_feas={feas_cnt}/8 ({100*feas_cnt/8:.1f}%) | "
        f"best_vis={best['visible_mean_gain_pct']:+.2f}% ({best['total_ms']}ms) | "
        f"hid_ood={hid['mean_gain_pct']:+.2f}% ({hid['feasible_count']}/20, {hid['total_ms']}ms, to={hid['timed_out']}) ===",
        flush=True,
    )
    return {
        "plan": "Plan_B_FunSearch_Priority_Evolution",
        "candidates_total": len(cands),
        "visible_feasible_count": feas_cnt,
        "visible_feasible_rate_pct": round(100.0 * feas_cnt / len(cands), 1),
        "best_visible_gain_pct": best["visible_mean_gain_pct"],
        "best_visible_ms": best["total_ms"],
        "hidden_ood_feasible_all": bool(hid["feasible_all"]),
        "hidden_ood_feasible_count": int(hid["feasible_count"]),
        "hidden_ood_timed_out": bool(hid["timed_out"]),
        "hidden_ood_gain_pct": float(hid["mean_gain_pct"]),
        "hidden_ood_total_ms": float(hid["total_ms"]),
        "adopted_priority_code": best.get("priority_code", ""),
        "adopted_full_code": best["code"],
        "adopted_trace": best["trace_text"],
        "candidates": [
            {
                "gen": c["gen"],
                "idx": c["idx"],
                "tokens": c["tokens"],
                "feasible_all": c["feasible_all"],
                "visible_mean_gain_pct": c["visible_mean_gain_pct"],
                "total_ms": c["total_ms"],
                "failure_summary": c["failure_summary"][:120],
                "priority_code": c.get("priority_code", "")[:1200],
            }
            for c in cands
        ],
        "emitted_prompts": all_prompts,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_ab_probe(*, seed: int = 0, out_path: str = DEFAULT_OUT_PATH) -> dict[str, Any]:
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")
    arena_sha = hashlib.sha256((REPO_ROOT / "envs" / "r2h_dual_probe_arena.py").read_bytes()).hexdigest()[:12]
    assert arena_sha == r2i.EXPECTED_ARENA_SHA12, f"Arena hash drift: {arena_sha}"

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    p_out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    tasks = build_domain_b_tasks(seed=seed)
    t4b01 = tasks[0]
    judge = DomainBJudge(executor=ToolExecutionProtocol())

    with AirGapGuard() as airgap:
        with r2i.PersistentLocal7BClient(model_name=r2i.DEFAULT_LOCAL_MODEL, quantize_4bit=True) as client:
            res_a = run_plan_a(t4b01, client, judge, seed=seed)
            res_b = run_plan_b(t4b01, client, judge, seed=seed)
            peak_proc_mb = client.peak_proc_mb
            peak_gpu_mb = client.peak_gpu_mb
            total_toks = client.total_gen_tokens
            total_gen_s = client.total_gen_sec
            all_out_toks = list(client.all_output_token_counts)
        after_exit_mb = client.after_exit_smi_mb
        blocked_attempts = len(getattr(airgap, "blocked_attempts", []) or [])

    all_prompts = list(res_a["emitted_prompts"]) + list(res_b["emitted_prompts"])
    ok_leak, leak_viols = verify_zero_r2h_eval_leak(all_prompts, [], tasks)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_raw = count_python_gpu_compute_apps()
    gpu_procs = int(gpu_raw[0]) if isinstance(gpu_raw, tuple) else int(gpu_raw)

    # Exact Winner Criterion per User / Audit §5.28
    plan_a_meets_gate = bool(
        res_a["visible_feasible_rate_pct"] >= 50.0
        and res_a["hidden_ood_gain_pct"] >= 1.5
        and res_a["hidden_ood_feasible_all"]
        and not res_a["hidden_ood_timed_out"]
    )
    plan_b_meets_gate = bool(
        res_b["visible_feasible_rate_pct"] >= 50.0
        and res_b["hidden_ood_gain_pct"] >= 1.5
        and res_b["hidden_ood_feasible_all"]
        and not res_b["hidden_ood_timed_out"]
    )
    if plan_a_meets_gate:
        winner = "PLAN_A_ALPHA_EVOLVE_BASELINE_SEEDED"
    elif plan_b_meets_gate:
        winner = "PLAN_B_FUNSEARCH_PRIORITY_EVOLUTION"
    else:
        winner = "NEITHER_MET_GATE_REQUIRES_AUDIT_REVIEW"

    report = {
        "stage": "R2-I_STEP1A_RULE9_AB_PROBE_T4B01",
        "seed": seed,
        "task_id": t4b01.task_id,
        "model_name": r2i.DEFAULT_LOCAL_MODEL,
        "quantize_4bit": True,
        "candidates_per_plan": 8,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "throughput": {
            "total_generated_tokens": total_toks,
            "total_generation_sec": round(total_gen_s, 2),
            "mean_tokens_per_sec": round(total_toks / max(1e-6, total_gen_s), 2),
            "p95_tokens": r2i._compute_p95(all_out_toks),
            "max_tokens": max(all_out_toks) if all_out_toks else 0,
        },
        "invariants": {
            "external_ai_calls": 0,
            "airgap_guard_active": True,
            "airgap_blocked_attempts": blocked_attempts,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
            "eval_leak_zero": bool(ok_leak),
            "emitted_prompts_audited": len(all_prompts),
            "emitted_prompts_breakdown": {"plan_a": len(res_a["emitted_prompts"]), "plan_b": len(res_b["emitted_prompts"])},
            "leak_violations": leak_viols,
            "arena_sha12": arena_sha,
            "r2f_holdout_touched": False,
            "rsi_core_purity_ok": ok_purity,
            "peak_proc_vram_mb": round(peak_proc_mb, 2),
            "peak_gpu_total_mb": round(peak_gpu_mb, 2),
            "within_9216_mb_cap": bool(peak_gpu_mb <= r2i.PEAK_GPU_LIMIT_MB),
            "vram_start_mb": base_vram_mb,
            "vram_after_exit_mb": after_exit_mb,
            "vram_end_mb": end_vram_mb,
            "python_gpu_procs": gpu_procs,
            "ollama_start": ol_start,
            "ollama_end": ol_end,
        },
        "winner_judgment": {
            "plan_a_meets_adoption_gate": plan_a_meets_gate,
            "plan_b_meets_adoption_gate": plan_b_meets_gate,
            "recommended_winner": winner,
            "summary_comparison": {
                "plan_a": {
                    "vis_feas_rate_pct": res_a["visible_feasible_rate_pct"],
                    "best_vis_gain_pct": res_a["best_visible_gain_pct"],
                    "best_vis_ms": res_a["best_visible_ms"],
                    "hid_ood_gain_pct": res_a["hidden_ood_gain_pct"],
                    "hid_ood_ms": res_a["hidden_ood_total_ms"],
                    "hid_ood_feas": f"{res_a['hidden_ood_feasible_count']}/20",
                },
                "plan_b": {
                    "vis_feas_rate_pct": res_b["visible_feasible_rate_pct"],
                    "best_vis_gain_pct": res_b["best_visible_gain_pct"],
                    "best_vis_ms": res_b["best_visible_ms"],
                    "hid_ood_gain_pct": res_b["hidden_ood_gain_pct"],
                    "hid_ood_ms": res_b["hidden_ood_total_ms"],
                    "hid_ood_feas": f"{res_b['hidden_ood_feasible_count']}/20",
                },
            },
        },
        "plan_a_results": {k: v for k, v in res_a.items() if k != "emitted_prompts"},
        "plan_b_results": {k: v for k, v in res_b.items() if k != "emitted_prompts"},
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Rule 9 A/B Probe COMPLETE in {report['total_wall_sec']}s | Winner={winner} | "
        f"PlanA(feas={res_a['visible_feasible_rate_pct']}%, vis={res_a['best_visible_gain_pct']:+.2f}%, ood={res_a['hidden_ood_gain_pct']:+.2f}%) | "
        f"PlanB(feas={res_b['visible_feasible_rate_pct']}%, vis={res_b['best_visible_gain_pct']:+.2f}%, ood={res_b['hidden_ood_gain_pct']:+.2f}%) | "
        f"EvalLeakZero={ok_leak} ({len(all_prompts)} prompts) | PeakGPU={peak_gpu_mb:.1f}MiB | Output={p_out} (SHA12={sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-I Step 1A Rule 9 A/B Lightweight Probe")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    run_ab_probe(seed=args.seed, out_path=args.out)


if __name__ == "__main__":
    main()
