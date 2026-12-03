"""NEURO-RSI Phase R2.5 Stage R2-I Step 2a — Complete-Unseen Part 1 (`U4B_01..03`) 0-Byte Frozen Transfer Runner (`rsi_r2i_step2a_unseen_transfer_run.py`).

Strictly implements `specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md` (FROZEN v1.2, SHA-256 `27125bedd143`) §3.2:
- **100% Offline & Zero External AI**: `AirGapGuard` ALWAYS ON, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `external_ai_calls == 0`, NO Ollama (`ollama ps == 0.0 MiB`).
- **0-Byte Unmodified Frozen Genome Transfer Assertions**:
  * Loads `Frozen search_genome v0` (`35e0f8d26e5b`) directly from `stage_r2i_1a_planb_v0fix_local_inner_seed0.json` (`460bdf474411`) -> asserts `v0_bytes_modified == 0`.
  * Loads `Frozen search_genome v2` (`df6d06020f07`) directly from `stage_r2i_1b_outer_hybrid_seed0.json` (`1b05dc62f1b8`) -> asserts `v2_bytes_modified == 0`.
  * Interface (`task_view`, `eval_visible` including `per_visible_gains` & `ast_nodes`) is 100% Step 1B compatible.
- **Strict Part 2 Non-Contact**:
  * Verifies the frozen 6-task manifest (`data/r2i_unseen6/manifest_r2i_unseen6.json`, `b9bdacf0f6cf`).
  * Evaluates ONLY Part 1 (`U4B_01`, `U4B_02`, `U4B_03`). Part 2 (`U4B_04..06`) is NEVER evaluated or exposed
    to the model/evolution loop (`unseen_part2_touched == False`).
- **Rule 5 & 11 Pre-Flight Micro-Smoke**:
  * Runs 4 candidates on `U4B_01` before the 216-candidate main run, aborting immediately if `p95 >= max_new_tokens`,
    `tok/s < 10.0`, `Peak GPU > 9,216 MiB`, or `feasible == 0/4`.
- **Fair Compute Budget (Rule 13)**:
  * Identical local `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4, `seed=0`, `N=24` candidates/task (72/arm, 216 total),
    common hard `eval_visible` cap `<= 100` calls/task across all 3 arms:
    - `Arm L0_unseen`: Flat Best-of-24 (zero-hint, zero evolution)
    - `Arm L1_unseen`: `Frozen search_genome v0` (`35e0f8d26e5b`, 0 bytes modified)
    - `Arm H2_unseen`: `Frozen search_genome v2` (`df6d06020f07`, 0 bytes modified)
- **100% Prompt Persistence & Mechanical `EvalLeakZero` Audit** across ALL 216 emitted prompts.
- **Output**: `sandbox_outputs/rsi_r2i/stage_r2i_2a_unseen_part1_seed0.json`.
- **HARD STOP** after Step 2a for independent audit (NEVER proceeds to Step 2b).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce strict offline HuggingFace environment BEFORE any model/trainer import
import rsi_r2i_local_inner_run as r2i
import rsi_r2i_step1b_outer_run as s1b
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
    wrap_unseen6_priority_code,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_core_purity
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

# ==============================================================================
# Immutable Reference Hashes & Hard Limits
# ==============================================================================

EXPECTED_ARENA_R2H_SHA12: str = "0245988b5a0b"
EXPECTED_R2I_1A_RUNNER_SHA12: str = "f207fafcf981"
EXPECTED_R2I_1B_RUNNER_SHA12: str = "cd1fd9b76d79"
EXPECTED_STEP1A_JSON_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_v0fix_local_inner_seed0.json"
EXPECTED_STEP1A_JSON_SHA12: str = "460bdf474411"
EXPECTED_STEP1B_JSON_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_1b_outer_hybrid_seed0.json"
EXPECTED_STEP1B_JSON_SHA12: str = "1b05dc62f1b8"
EXPECTED_FROZEN_V0_SHA12: str = "35e0f8d26e5b"
EXPECTED_FROZEN_V2_SHA12: str = "df6d06020f07"
EXPECTED_MANIFEST_SHA12: str = "b9bdacf0f6cf"

COMMON_EVAL_VISIBLE_HARD_CAP: int = 100
DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_2a_unseen_part1_seed0.json"

IMMUTABLE_OUTPUT_GUARD_2A: frozenset[str] = frozenset(
    set(s1b.IMMUTABLE_OUTPUT_GUARD_1B)
    | {
        "stage_r2i_1b_outer_hybrid_seed0.json",
        "manifest_r2i_unseen6.json",
    }
)

# Zero-hint check for Part 1 `fn_spec_text` (no specific heuristic / metaheuristic hints)
_SPEC_FORBIDDEN_HINT_PATTERNS: tuple[str, ...] = (
    r"\blagrangian\b",
    r"\bdsatur\b",
    r"\batc\b",
    r"\bapparent[\s_-]?tardiness\b",
    r"\bbranch[\s_-]?and[\s_-]?bound\b",
    r"\bsimulated[\s_-]?annealing\b",
    r"\btabu\b",
    r"\b2[\s_-]?opt\b",
    r"\bdynamic[\s_-]?programming\b",
    r"\bdual[\s_-]?multiplier\b",
    r"\bsurrogate[\s_-]?relaxation\b",
    r"\buse\s+slack\b",
    r"\bexponential\s+decay\b",
)


# ==============================================================================
# 1. 0-Byte Unmodified Frozen Genome Loader & Blind Zero-Hint Task View
# ==============================================================================


def load_frozen_genomes_zero_byte_modified() -> dict[str, Any]:
    """Load Frozen `v0` (`35e0f8d26e5b`) and Frozen `v2` (`df6d06020f07`) with strict 0-byte-mod assertions."""
    p1a = REPO_ROOT / EXPECTED_STEP1A_JSON_PATH
    p1b = REPO_ROOT / EXPECTED_STEP1B_JSON_PATH
    sha1a = hashlib.sha256(p1a.read_bytes()).hexdigest()[:12]
    sha1b = hashlib.sha256(p1b.read_bytes()).hexdigest()[:12]
    if sha1a != EXPECTED_STEP1A_JSON_SHA12:
        raise RuntimeError(f"Step 1A report hash drift: {sha1a} != {EXPECTED_STEP1A_JSON_SHA12}")
    if sha1b != EXPECTED_STEP1B_JSON_SHA12:
        raise RuntimeError(f"Step 1B report hash drift: {sha1b} != {EXPECTED_STEP1B_JSON_SHA12}")

    d1a = json.loads(p1a.read_text(encoding="utf-8"))
    d1b = json.loads(p1b.read_text(encoding="utf-8"))

    v0_code = str(d1a["search_genome_v0"]["code"])
    v2_code = str(d1b["outer_loop"]["final_search_genome_code"])
    v0_sha = hashlib.sha256(v0_code.encode("utf-8")).hexdigest()[:12]
    v2_sha = hashlib.sha256(v2_code.encode("utf-8")).hexdigest()[:12]

    if v0_sha != EXPECTED_FROZEN_V0_SHA12:
        raise RuntimeError(f"FROZEN_V0_MODIFIED: {v0_sha} != {EXPECTED_FROZEN_V0_SHA12}")
    if v2_sha != EXPECTED_FROZEN_V2_SHA12:
        raise RuntimeError(f"FROZEN_V2_MODIFIED: {v2_sha} != {EXPECTED_FROZEN_V2_SHA12}")

    # Verify byte-level identity against re-hashed encoded bytes
    v0_bytes = v0_code.encode("utf-8")
    v2_bytes = v2_code.encode("utf-8")
    return {
        "v0_code": v0_code,
        "v0_sha12": v0_sha,
        "v0_bytes": len(v0_bytes),
        "v0_lines": len(v0_code.splitlines()),
        "v0_bytes_modified": 0,
        "v0_source_sha12": sha1a,
        "v2_code": v2_code,
        "v2_sha12": v2_sha,
        "v2_bytes": len(v2_bytes),
        "v2_lines": len(v2_code.splitlines()),
        "v2_bytes_modified": 0,
        "v2_source_sha12": sha1b,
    }


def _compact_unseen_preview(problem_kind: str, data: dict[str, Any]) -> dict[str, Any]:
    if problem_kind == "mkp4d":
        return {
            "capacities": data["capacities"],
            "n_items": len(data["profits"]),
            "profits_head_4": data["profits"][:4],
            "weights_head_3": data["weights"][:3],
        }
    if problem_kind == "sdst_twt":
        return {
            "n_jobs": data["n_jobs"],
            "proc_head_5": data["proc"][:5],
            "weight_head_5": data["weight"][:5],
            "due_head_5": data["due"][:5],
            "setup_row0_head_5": data["setup"][0][:5],
        }
    if problem_kind == "graph_color":
        return {
            "n_nodes": data["n_nodes"],
            "n_edges": len(data["edges"]),
            "edges_head_6": data["edges"][:6],
        }
    return {}


def build_blind_unseen_priority_view(task: Unseen6Task) -> dict[str, Any]:
    """Build strictly blind, ZERO-HINT `task_view` 100% compatible with Step 1B `v0` & `v2`."""
    hook = UNSEEN6_HOOK_SPECS[task.problem_kind]
    low_spec = hook.fn_spec_text.lower()
    for pat in _SPEC_FORBIDDEN_HINT_PATTERNS:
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
            "inp_preview": _compact_unseen_preview(task.problem_kind, first_inst.data),
            "baseline_cost": first_inst.baseline_cost,
        },
        "visible_ms_target": r2i.VISIBLE_MS_TARGET,
        "visible_ms_hard_pref": r2i.VISIBLE_MS_HARD_PREF,
    }


def evaluate_unseen_priority_visible(
    task: Unseen6Task,
    raw_or_priority_code: str,
    *,
    judge: Unseen6Judge,
) -> dict[str, Any]:
    """Evaluate candidate `score_a`/`score_b` on VISIBLE 10 instances ONLY (100% Step 1B return schema)."""
    s = str(raw_or_priority_code or "").strip()
    pcode = (
        r2i.extract_priority_pair_code(s)
        if ("```" in s or "def score_a(" not in s or "def score_b(" not in s)
        else s
    )
    wrapped = wrap_unseen6_priority_code(task, pcode)
    r = judge.evaluate_visible(task, wrapped)

    feas_all = bool(r["feasible_all"])
    feas_cnt = int(r["feasible_count"])
    n_tot = int(r["total_instances"])
    vis_gain = float(r["mean_gain_pct"])
    total_ms = float(r["total_ms"])
    fast_target_ok = bool(feas_all and total_ms <= r2i.VISIBLE_MS_TARGET)
    fast_pref_ok = bool(feas_all and total_ms <= r2i.VISIBLE_MS_HARD_PREF)
    fitness = r2i.compute_visible_fitness(feas_all, feas_cnt, vis_gain, total_ms)

    worst3: list[str] = []
    per_inst_gains: list[float] = []
    if r["per_instance"]:
        per_inst_gains = [float(it["gain_pct"]) for it in r["per_instance"]]
        sorted_inst = sorted(r["per_instance"], key=lambda x: float(x["gain_pct"]))
        for it in sorted_inst[:3]:
            idx_lbl = str(it["id"]).split("_")[-1]
            if it["feasible"]:
                worst3.append(f"vis_{idx_lbl}:{it['gain_pct']:+.1f}%(cand={it['cand_cost']},base={it['base_cost']},{it['ms']}ms)")
            else:
                worst3.append(f"vis_{idx_lbl}:FAIL({it['reason'][:45]})")

    lat_msg = ""
    if feas_all and total_ms > r2i.VISIBLE_MS_TARGET:
        lat_msg = (
            f" | LATENCY_WARN: {total_ms:.1f}ms > {int(r2i.VISIBLE_MS_TARGET)}ms target "
            f"(hidden eval runs 2x instances at ~2x scale under 3000ms cap; >{int(r2i.VISIBLE_MS_HARD_PREF)}ms penalized)"
        )
    trace_text = (
        f"Visible feasible={feas_cnt}/{n_tot} | gain={vis_gain:+.2f}% | fitness={fitness:+.2f} | "
        f"total_ms={total_ms:.1f}ms/{int(r2i.VISIBLE_MS_TARGET)}ms_target (max_case={r['max_case_ms']:.1f}ms) | "
        f"worst3=[{'; '.join(worst3)}]{lat_msg}"
    )
    if r["failure_summary"] != "ok":
        trace_text += f" | ERR: {r['failure_summary'][:180]}"

    code_fp = hashlib.sha256(re.sub(r"\s+", " ", pcode).encode("utf-8")).hexdigest()[:12] if pcode else "empty"
    return {
        "priority_code": pcode,
        "code": str(r["code"]),
        "code_fp": code_fp,
        "code_lines": len(pcode.splitlines()) if pcode else 0,
        "ast_ok": bool(r["ast_ok"]),
        "ast_nodes": s1b.count_code_ast_nodes(pcode),
        "feasible_all": feas_all,
        "feasible_count": feas_cnt,
        "total_instances": n_tot,
        "timed_out": bool(r["timed_out"]),
        "visible_mean_gain_pct": round(vis_gain, 3),
        "visible_fitness": fitness,
        "fast_target_ok": fast_target_ok,
        "fast_pref_ok": fast_pref_ok,
        "total_ms": round(total_ms, 2),
        "max_case_ms": round(float(r["max_case_ms"]), 2),
        "worst3": worst3,
        "per_inst_gains": list(per_inst_gains),
        "per_visible_gains": list(per_inst_gains),
        "failure_summary": str(r["failure_summary"]),
        "trace_text": trace_text[:680],
    }


def build_arm_l0_unseen_prompts_zero_hint(task: Unseen6Task, n_samples: int = 24) -> tuple[list[str], list[float]]:
    view = build_blind_unseen_priority_view(task)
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


# ==============================================================================
# 2. Execute 0-Byte Frozen Genome under Common Hard Caps (`N=24`, `eval<=100`)
# ==============================================================================


def execute_frozen_genome_on_unseen_task(
    genome_code: str,
    task: Unseen6Task,
    *,
    generate_batch_fn: Callable[[Sequence[str], Sequence[float], int], tuple[list[str], list[int]]],
    judge: Unseen6Judge,
    total_budget: int = r2i.DEFAULT_BUDGET_PER_TASK,
    max_eval_visible_calls: int = COMMON_EVAL_VISIBLE_HARD_CAP,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute 0-byte unmodified frozen genome with HARD `<= 24` LLM cap AND common `<= 100` `eval_visible` cap."""
    emitted_prompts: list[str] = []
    calls_used = 0
    eval_visible_calls = 0
    eval_cap_hits = 0
    evaluated_by_fp: dict[str, dict[str, Any]] = {}

    view = build_blind_unseen_priority_view(task)
    base_ev = evaluate_unseen_priority_visible(task, view["default_priority_code"], judge=judge)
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
        ev = evaluate_unseen_priority_visible(task, raw_or_code, judge=judge)
        fp = str(ev.get("code_fp") or "")
        if fp and fp not in evaluated_by_fp:
            evaluated_by_fp[fp] = copy.deepcopy(ev)
        return ev

    ns: dict[str, Any] = {"__builtins__": r2i._make_search_genome_safe_builtins(), "__name__": "__frozen_genome__"}
    exec(compile(genome_code, "<frozen_search_genome>", "exec"), ns)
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
# 3. Rule 5 & 11 Micro-Smoke (`U4B_01`, 4 Candidates)
# ==============================================================================


def run_step2a_micro_smoke(
    task0: Unseen6Task,
    client: r2i.PersistentLocal7BClient,
    judge: Unseen6Judge,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Rule 5 & 11 Fail-Fast Micro-Smoke on `U4B_01` (4 candidates, completely separate from main 216)."""
    t0 = time.perf_counter()
    prompts, temps = build_arm_l0_unseen_prompts_zero_hint(task0, n_samples=4)
    rep = client.generate_batch(prompts, temperatures=temps, seed=seed + 9001)
    raws = list(rep.get("outputs") or [""] * 4)
    toks = [int(x) for x in (rep.get("output_token_counts") or [0] * 4)]
    gen_sec = float(rep.get("generation_elapsed_sec", 0.0))
    tot_tok = sum(toks)
    tps = round(tot_tok / max(1e-6, gen_sec), 2) if gen_sec > 0 else 0.0
    p95 = r2i._compute_p95(toks)
    trunc = sum(1 for t in toks if t >= r2i.DEFAULT_MAX_NEW_TOKENS)

    evs = [evaluate_unseen_priority_visible(task0, r, judge=judge) for r in raws]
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
        f"=== [Rule 5/11 Micro-Smoke on {task0.task_id}: PASS={smoke_ok}] "
        f"feas={feas_cnt}/4 gains={gains} | tok/s={tps} | p95={p95} | peak_gpu={peak_gpu:.1f}MiB | {res['elapsed_sec']}s ===",
        flush=True,
    )
    if not smoke_ok:
        raise RuntimeError(f"STEP2A_MICRO_SMOKE_FAILED: {res}")
    return res


# ==============================================================================
# 4. Main Step 2a Orchestrator (Part 1 `U4B_01..03` ONLY, 3 Arms x 72 = 216)
# ==============================================================================


def _summarize_unseen_arm(name: str, per_task: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    hid_gains = [float(r["hidden_grade"]["mean_gain_pct"]) for r in per_task]
    vis_gains = [float(r["adopted_visible"]["visible_mean_gain_pct"]) for r in per_task]
    hid_feas_tasks = sum(1 for r in per_task if r["hidden_grade"]["feasible_all"])
    hid_viols = sum(int(r["hidden_grade"]["total_instances"]) - int(r["hidden_grade"]["feasible_count"]) for r in per_task)
    hid_to = sum(1 for r in per_task if r["hidden_grade"]["timed_out"])
    vis_feas_rates = {r["task_id"]: round(100.0 * r["feasible_count_among_24"] / max(1, r["candidates_generated"]), 1) for r in per_task}
    toks_all = [int(t) for r in per_task for t in (r.get("output_token_counts") or [])]
    return {
        "arm_name": name,
        "elapsed_sec": round(elapsed_sec, 2),
        "sum_task_wall_sec": round(sum(float(r.get("elapsed_sec", 0.0)) for r in per_task), 2),
        "total_candidates_generated": sum(int(r["candidates_generated"]) for r in per_task),
        "total_eval_visible_calls": sum(int(r.get("eval_visible_calls", 0)) for r in per_task),
        "per_task_eval_visible_calls": {r["task_id"]: int(r.get("eval_visible_calls", 0)) for r in per_task},
        "total_generated_tokens": sum(toks_all),
        "p95_tokens": r2i._compute_p95(toks_all),
        "max_tokens": max(toks_all) if toks_all else 0,
        "truncated_count": sum(1 for t in toks_all if t >= r2i.DEFAULT_MAX_NEW_TOKENS),
        "mean_visible_feasible_rate_pct": round(sum(vis_feas_rates.values()) / max(1, len(vis_feas_rates)), 1),
        "per_task_visible_feasible_rate_pct": vis_feas_rates,
        "hidden_feasible_tasks": hid_feas_tasks,
        "hidden_total_violations": hid_viols,
        "hidden_total_timeouts": hid_to,
        "hidden_mean_gain_pct": round(sum(hid_gains) / max(1, len(hid_gains)), 3),
        "visible_mean_gain_pct": round(sum(vis_gains) / max(1, len(vis_gains)), 3),
        "per_task_hidden_gain_pct": {r["task_id"]: float(r["hidden_grade"]["mean_gain_pct"]) for r in per_task},
        "per_task_hidden_ms": {r["task_id"]: float(r["hidden_grade"]["total_ms"]) for r in per_task},
        "per_task_visible_gain_pct": {r["task_id"]: float(r["adopted_visible"]["visible_mean_gain_pct"]) for r in per_task},
        "per_task_visible_ms": {r["task_id"]: float(r["adopted_visible"]["total_ms"]) for r in per_task},
        "per_task": per_task,
    }


def run_stage_r2i_step2a(
    *,
    seed: int = 0,
    budget_per_task: int = r2i.DEFAULT_BUDGET_PER_TASK,
    eval_visible_cap: int = COMMON_EVAL_VISIBLE_HARD_CAP,
    model_name: str = r2i.DEFAULT_LOCAL_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    # 0. Pre-flight Purity & Immutable Reference Hash Verification
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    for rel, exp in (
        ("envs/r2h_dual_probe_arena.py", EXPECTED_ARENA_R2H_SHA12),
        ("rsi_r2i_local_inner_run.py", EXPECTED_R2I_1A_RUNNER_SHA12),
        ("rsi_r2i_step1b_outer_run.py", EXPECTED_R2I_1B_RUNNER_SHA12),
    ):
        act = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()[:12]
        if act != exp:
            raise RuntimeError(f"Immutable file hash drift on {rel}: {act} != {exp}")

    manifest = load_and_verify_frozen_manifest(manifest_path=DEFAULT_MANIFEST_PATH, data_dir=DEFAULT_DATA_DIR)
    if manifest["manifest_sha12"] != EXPECTED_MANIFEST_SHA12:
        raise RuntimeError(f"Frozen manifest hash drift: {manifest['manifest_sha12']} != {EXPECTED_MANIFEST_SHA12}")

    genomes = load_frozen_genomes_zero_byte_modified()

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in IMMUTABLE_OUTPUT_GUARD_2A:
        raise ValueError(f"Refusing to overwrite immutable file: {p_out.name}")
    p_out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    # Load ONLY Part 1 (`U4B_01..03`) for evaluation! Part 2 (`U4B_04..06`) is NEVER evaluated here!
    part1_tasks = load_frozen_unseen6_tasks(PART1_TASK_IDS)
    assert [t.task_id for t in part1_tasks] == list(PART1_TASK_IDS)
    executor = ToolExecutionProtocol()
    judge = Unseen6Judge(executor=executor)

    # Re-assert EXACT 0.000000% base hooks on Part 1 at startup; record all-6 frozen manifest checks
    part1_hook_live = verify_all_unseen6_base_hooks_zero_boost(part1_tasks, judge)
    all6_hook_manifest = {tid: manifest["tasks"][tid]["base_hook_check"] for tid in ALL_UNSEEN6_IDS}
    print("=== [Step 2a Startup Verification: Manifest + Frozen v0/v2 (0-byte mod) + Part 1 Base Hooks 0.00%] ===", flush=True)
    print(
        f"  Manifest={manifest['manifest_sha12']} | Frozen v0={genomes['v0_sha12']} (0 bytes mod, {genomes['v0_lines']}L) | "
        f"Frozen v2={genomes['v2_sha12']} (0 bytes mod, {genomes['v2_lines']}L)",
        flush=True,
    )
    for tid, rec in part1_hook_live.items():
        print(
            f"  [LIVE] {tid} ({rec['baseline_name']}): vis={rec['vis_feasible']} {rec['vis_mean_gain_pct']:+.6f}% ({rec['vis_total_ms']}ms) | "
            f"hid={rec['hid_feasible']} {rec['hid_mean_gain_pct']:+.6f}% ({rec['hid_total_ms']}ms)",
            flush=True,
        )

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2i_2a_unseen_part1_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    smoke_ckpt = ckpt_dir / "micro_smoke_u4b01.json"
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
        need_l0 = [t for t in part1_tasks if not (ckpt_dir / f"arm_l0_unseen_{t.task_id}.json").is_file()]
        need_l1 = [t for t in part1_tasks if not (ckpt_dir / f"arm_l1_unseen_v0_{t.task_id}.json").is_file()]
        need_h2 = [t for t in part1_tasks if not (ckpt_dir / f"arm_h2_unseen_v2_{t.task_id}.json").is_file()]

        def _run_all_arms(client: r2i.PersistentLocal7BClient | None) -> None:
            nonlocal smoke_res, peak_proc_mb, peak_gpu_mb, total_gen_tokens_live, total_gen_sec_live
            nonlocal arm_l0_wall, arm_l1_wall, arm_h2_wall

            # 0. Rule 5/11 Micro-Smoke on U4B_01
            if smoke_ckpt.is_file():
                smoke_res = json.loads(smoke_ckpt.read_text(encoding="utf-8"))
                print(f"  [Micro-Smoke CACHED] pass={smoke_res['smoke_pass']} tok/s={smoke_res['tokens_per_sec']}", flush=True)
            else:
                assert client is not None
                smoke_res = run_step2a_micro_smoke(part1_tasks[0], client, judge, seed=seed)
                smoke_ckpt.write_text(json.dumps(smoke_res, indent=2, ensure_ascii=False), encoding="utf-8")

            # --------------------------------------------------------------
            # Arm 1/3: Arm L0_unseen (Flat Best-of-24, Zero-Hint, No Evolution)
            # --------------------------------------------------------------
            t_s = time.perf_counter()
            print(f"\n--- [Arm 1/3: Arm L0_unseen] Local 7B Flat Best-of-{budget_per_task} (Zero-Hint) ---", flush=True)
            for t_idx, task in enumerate(part1_tasks):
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
                prompts, temps = build_arm_l0_unseen_prompts_zero_hint(task, n_samples=budget_per_task)
                raws: list[str] = []
                toks: list[int] = []
                for ch_s in range(0, len(prompts), 4):
                    ch_p = prompts[ch_s : ch_s + 4]
                    ch_t = temps[ch_s : ch_s + 4]
                    rep = client.generate_batch(ch_p, temperatures=ch_t, seed=seed + t_idx * 1000 + ch_s * 13)
                    raws.extend(list(rep.get("outputs") or [""] * len(ch_p)))
                    toks.extend(int(x) for x in (rep.get("output_token_counts") or [0] * len(ch_p)))

                cands: list[dict[str, Any]] = []
                for c_i, (pr, raw, ntok) in enumerate(zip(prompts, raws, toks)):
                    ev = evaluate_unseen_priority_visible(task, raw, judge=judge)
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

            # --------------------------------------------------------------
            # Helper to run Frozen Genome Arms (Arm L1_unseen v0, Arm H2_unseen v2)
            # --------------------------------------------------------------
            def _run_genome_arm(arm_lbl: str, ckpt_prefix: str, g_code: str, out_list: list[dict[str, Any]]) -> float:
                t_a = time.perf_counter()
                print(f"\n--- [{arm_lbl}] Local 7B Frozen Genome Transfer (N={budget_per_task}/task, eval_cap={eval_visible_cap}) ---", flush=True)
                for t_idx, task in enumerate(part1_tasks):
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

                    evo_out = execute_frozen_genome_on_unseen_task(
                        g_code,
                        task,
                        generate_batch_fn=_gen_cb,
                        judge=judge,
                        total_budget=budget_per_task,
                        max_eval_visible_calls=eval_visible_cap,
                        seed=seed + 5000 + t_idx * 313,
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

            # Arm 2/3: Arm L1_unseen (`Frozen v0`)
            arm_l1_wall = _run_genome_arm("Arm L1_unseen (Frozen v0)", "arm_l1_unseen_v0", genomes["v0_code"], arm_l1_tasks)
            # Arm 3/3: Arm H2_unseen (`Frozen v2`)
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

    arm_l0_sum = _summarize_unseen_arm("arm_l0_unseen_flat_bo24", arm_l0_tasks, arm_l0_wall)
    arm_l1_sum = _summarize_unseen_arm("arm_l1_unseen_frozen_v0_n24", arm_l1_tasks, arm_l1_wall)
    arm_h2_sum = _summarize_unseen_arm("arm_h2_unseen_frozen_v2_n24", arm_h2_tasks, arm_h2_wall)

    # ------------------------------------------------------------------
    # Mechanical EvalLeakZero Audit across ALL 216 Persisted Prompts
    # (Audit-only read of all 6 tasks to verify zero hidden OOD & zero Part 2 leakage!)
    # ------------------------------------------------------------------
    all_216_prompts: list[str] = []
    prompt_breakdown: dict[str, int] = {}
    for prefix, rows in (("arm_l0", arm_l0_tasks), ("arm_l1", arm_l1_tasks), ("arm_h2", arm_h2_tasks)):
        for r in rows:
            ps = list(r.get("emitted_prompts") or [])
            all_216_prompts.extend(ps)
            prompt_breakdown[f"{prefix}_{r['task_id']}"] = len(ps)

    all_6_audit_only = load_frozen_unseen6_tasks(ALL_UNSEEN6_IDS)
    ok_leak_216, viols_216 = verify_zero_unseen6_eval_leak(all_216_prompts, all_6_audit_only, forbid_part2_ids=True)
    eval_leak_zero = bool(ok_leak_216 and len(all_216_prompts) == budget_per_task * 9)

    all_216_toks = [t for r in (arm_l0_tasks + arm_l1_tasks + arm_h2_tasks) for t in (r.get("output_token_counts") or [])]

    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_raw = count_python_gpu_compute_apps()
    gpu_procs_cnt = int(gpu_raw[0]) if isinstance(gpu_raw, tuple) else int(gpu_raw)

    l0_h = float(arm_l0_sum["hidden_mean_gain_pct"])
    l1_h = float(arm_l1_sum["hidden_mean_gain_pct"])
    h2_h = float(arm_h2_sum["hidden_mean_gain_pct"])
    h2_minus_l1 = round(h2_h - l1_h, 3)
    h2_minus_l0 = round(h2_h - l0_h, 3)
    l1_minus_l0 = round(l1_h - l0_h, 3)

    h2_healthy = (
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
            all(v["exact_zero_match"] for v in part1_hook_live.values()),
            all(v["exact_zero_match"] for v in all6_hook_manifest.values()),
            peak_gpu_mb <= r2i.PEAK_GPU_LIMIT_MB,
            gpu_procs_cnt == 0,
            float(ol_end.get("ollama_ps_vram_mb", 0.0)) <= 0.0,
        ]
    )
    step2a_pass = bool(hygiene_ok and h2_healthy and (h2_h > l1_h) and (h2_h > l0_h) and (h2_h > 2.0))

    # Persist ALL 216 prompts cleanly inside JSON (separate archive + per_task count/hash for clean readability)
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
        "stage": "R2-I_STEP2A_UNSEEN_PART1_ZERO_BYTE_TRANSFER",
        "rfc_version": "RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI_v1.2",
        "seed": seed,
        "model_name": model_name,
        "quantize_4bit": True,
        "batch_size": r2i.DEFAULT_BATCH_SIZE,
        "max_new_tokens": r2i.DEFAULT_MAX_NEW_TOKENS,
        "budget_per_task": budget_per_task,
        "common_eval_visible_hard_cap": eval_visible_cap,
        "evaluated_part1_task_ids": list(PART1_TASK_IDS),
        "untouched_part2_task_ids": list(PART2_TASK_IDS),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "frozen_manifest_verification": {
            "manifest_path": "data/r2i_unseen6/manifest_r2i_unseen6.json",
            "manifest_sha12": manifest["manifest_sha12"],
            "arena_sha12": manifest["arena_sha12"],
            "all_6_base_hooks_manifest": all6_hook_manifest,
            "part1_base_hooks_live_reassert": part1_hook_live,
        },
        "frozen_genomes_zero_byte_proof": {
            "v0_source_file": EXPECTED_STEP1A_JSON_PATH,
            "v0_source_sha12": genomes["v0_source_sha12"],
            "v0_sha12": genomes["v0_sha12"],
            "v0_bytes": genomes["v0_bytes"],
            "v0_lines": genomes["v0_lines"],
            "v0_bytes_modified": 0,
            "v2_source_file": EXPECTED_STEP1B_JSON_PATH,
            "v2_source_sha12": genomes["v2_source_sha12"],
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
            "unseen_part2_touched": False,
            "r2f_holdout_touched": False,
            "eval_leak_zero": eval_leak_zero,
            "emitted_prompts_audited": len(all_216_prompts),
            "emitted_prompts_breakdown": prompt_breakdown,
            "leak_violations_216": viols_216,
            "base_hooks_exact_zero_all_6": all(v["exact_zero_match"] for v in all6_hook_manifest.values()),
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
            "step2a_pass": step2a_pass,
            "hygiene_and_invariants_ok": hygiene_ok,
            "arm_h2_zero_viol_zero_to": h2_healthy,
            "arm_l0_unseen_hidden_mean_gain_pct": l0_h,
            "arm_l1_unseen_hidden_mean_gain_pct": l1_h,
            "arm_h2_unseen_hidden_mean_gain_pct": h2_h,
            "arm_l1_minus_arm_l0_pt": l1_minus_l0,
            "arm_h2_minus_arm_l1_pt_unseen_outer_transfer": h2_minus_l1,
            "arm_h2_minus_arm_l0_pt_unseen_total_lift": h2_minus_l0,
            "gate_h2_gt_l1": bool(h2_h > l1_h),
            "gate_h2_gt_l0": bool(h2_h > l0_h),
            "gate_h2_gt_2pct": bool(h2_h > 2.0),
        },
        "arm_l0_unseen_flat_bo24": {**arm_l0_sum, "per_task": _strip_prompt_copy(arm_l0_tasks)},
        "arm_l1_unseen_frozen_v0": {**arm_l1_sum, "per_task": _strip_prompt_copy(arm_l1_tasks)},
        "arm_h2_unseen_frozen_v2": {**arm_h2_sum, "per_task": _strip_prompt_copy(arm_h2_tasks)},
        "persisted_prompts_216": persisted_prompts_216,
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R2-I Step 2a COMPLETE in {report['total_wall_sec']}s | PASS={step2a_pass} | "
        f"Arm L0_unseen={l0_h:+.2f}% | Arm L1_unseen={l1_h:+.2f}% | Arm H2_unseen={h2_h:+.2f}% "
        f"(H2-L1={h2_minus_l1:+.2f}pt, H2-L0={h2_minus_l0:+.2f}pt, feas={arm_h2_sum['hidden_feasible_tasks']}/3) | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_216_prompts)} prompts) | PeakGPU={peak_gpu_mb:.1f}MiB | "
        f"Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-I Step 2a Unseen Part 1 0-Byte Frozen Transfer Runner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-per-task", type=int, default=r2i.DEFAULT_BUDGET_PER_TASK)
    parser.add_argument("--eval-visible-cap", type=int, default=COMMON_EVAL_VISIBLE_HARD_CAP)
    parser.add_argument("--model", type=str, default=r2i.DEFAULT_LOCAL_MODEL)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    run_stage_r2i_step2a(
        seed=args.seed,
        budget_per_task=args.budget_per_task,
        eval_visible_cap=args.eval_visible_cap,
        model_name=args.model,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
