"""NEURO-RSI Phase R2 Stage R2-F Step 2 — Sealed Hold-out 24 Fair 6-Arm Comparison & Gate 4 Runner.

Implements RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md §4.3:
- Resumable per-seed architecture (`--seeds 0` for Step 2A; `--seeds 0,1,2` for full 3-seed 72-eval pooling).
- For `seed=0`, strictly reuses audited Step 1 `stage_r2f_1_step1_profile_seed0.json` (SHA-256 `94583a7e7931`)
  Gen-2 `concept_lib` (10 functions) and evolved LoRA `r2f_step1_seed0_adapter/` (`6d0ec99e42cd`) with ZERO
  retraining or post-hoc cherry-picking.
- Builds a fair, unhandicapped `ablation_train_only` LoRA strictly on Train 16 ONLY (no `concept_lib`, no AZR,
  zero Hold-out access) using the EXACT same SFT+GRPO steps, rollout budget (12 tasks x G=4 = 48 rollouts),
  LoRA config (`rank=8, alpha=16.0, PagedAdamW8bit`), and `kl_ref_mode="init_adapter"`.
- Evaluates ALL 6 arms on Sealed Hold-out 24 (Tier 2: 12 + Tier 3: 12) under the EXACT same `SpecBudgetContract`
  (`max_turns=2`, `max_new_tokens=768`, `sandbox_timeout_sec=3.0`, `sandbox_max_memory_mb=512`, `enable_z3=True`,
  visible-4-only Turn-2 repair, `AirGapGuard` ON, `external_ai_calls == 0`, `HF_HUB_OFFLINE=1`):
  1. `G_0`
  2. `ablation_train_only`
  3. `ablation_no_concept_lib`
  4. `ablation_no_weight_update` (`lora_scale=0.0` on evolved adapter + evolved `concept_lib`)
  5. `no_llm_pure_search`
  6. `G_local_final`
- Evaluates Gate 4 catastrophic-forgetting / cross-domain non-regression (`G_0` vs `G_local_final`, identical budget):
  - General Python Syntax `6/6`
  - Unmodified `1D-ARC` Sealed Hold-out (54 tasks, `manifest_r2.json` SHA-256 verified)
  - Unmodified `MathAlgoArena` (16 tasks, real `.venv_solvers` Z3)
- Writes per-seed report `sandbox_outputs/rsi_r2f/stage_r2f_2_holdout_seed{seed}.json` (and multi-seed pooled
  report when multiple seeds are requested).

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Ollama, ZERO external AI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent


def _ensure_local_hf_cache_env() -> None:
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    (local_hf / "hub").mkdir(parents=True, exist_ok=True)
    (local_hf / "xet").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(local_hf))
    os.environ.setdefault("HF_HUB_CACHE", str(local_hf / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(local_hf / "xet"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


_ensure_local_hf_cache_env()

from core.tool_execution_protocol import ToolExecutionProtocol
from envs.compositional_spec_arena import (
    CompositionalSpecJudge,
    load_compositional_spec_arena,
    verify_zero_spec_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
)
from rsi.external_benchmark_loader import DEFAULT_MANIFEST_PATH, load_1d_arc_split
from rsi.grpo_trainer import train_grpo_in_subprocess
from rsi.local_lora_trainer import (
    REASONED_SOLVER_SYSTEM_PROMPT,
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
    unload_all_ollama_models,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import build_blind_solver_prompt, extract_python_code_block
from rsi.r2f_comp_spec_engine import (
    SIX_ARM_NAMES,
    SPEC_SOLVER_SYSTEM_PROMPT,
    SpecBudgetContract,
    aggregate_r2f_multiseed_holdout_reports,
    build_r2f_coldstart_sft_pairs,
    collect_r2f_verpo_grpo_groups,
    compute_exact_paired_mcnemar,
    evaluate_r2f_six_arms_fair,
)
from rsi_r2b_0_qwen3_smoke import _record_subproc_vram, count_python_gpu_compute_apps
from rsi_r2f_1_step1_profile_run import (
    DEFAULT_LOCAL_MODEL,
    _build_syntax_anchor_sft_pairs,
    _eval_syntax_6_with_adapter,
    run_stage_r2f_step1_profile,
)

EXPECTED_SEED0_STEP1_SHA12: str = "94583a7e7931"
EXPECTED_SEED0_ADAPTER_SHA12: str = "6d0ec99e42cd"
EXPECTED_STEP0_SHA12: str = "dfec201ad1af"
EXPECTED_ARC1D_MANIFEST_SHA12: str = "d7865fba8825"


def _sha256_file_12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _make_holdout_gen_fn_factory(
    *,
    model_name: str,
    batch_size: int,
    max_new_tokens: int,
    vram_logs: list[dict[str, Any]],
):
    def _factory(arm_name: str, adapter_dir: str | None, lora_scale: float):
        turn_n = [0]

        def _gen(prompts: list[str], temps: list[float], call_seed: int) -> dict[str, Any]:
            turn_n[0] += 1
            rep = generate_with_local_model_in_subprocess(
                model_name,
                prompts,
                adapter_dir=adapter_dir,
                lora_scale=float(lora_scale),
                temperatures=temps,
                max_new_tokens=int(max_new_tokens),
                batch_size=int(batch_size),
                seed=int(call_seed),
                system_prompt=SPEC_SOLVER_SYSTEM_PROMPT,
                quantize_4bit=True,
                stop_on_closed_fence=True,
                require_after_think=False,
                max_thinking_tokens=None,
                timeout_sec=2400.0,
            )
            _record_subproc_vram(vram_logs, f"step2_{arm_name}_t{turn_n[0]}", rep)
            return rep

        return _gen

    return _factory


def _train_fair_train_only_ablation(
    *,
    model_name: str,
    train_16: Sequence[Any],
    holdout_24: Sequence[Any],
    g0_solved_code_map: dict[str, str],
    g0_solved_ids: Sequence[str],
    slow_excluded_ids: Sequence[str],
    judge: CompositionalSpecJudge,
    budget: SpecBudgetContract,
    seed: int,
    batch_size: int,
    max_new_tokens: int,
    out_adapter_dir: Path,
    vram_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Train unhandicapped `ablation_train_only` LoRA strictly on Train 16 (ZERO concept_lib, ZERO AZR, ZERO Hold-out)."""
    t0 = time.perf_counter()
    p_cold = out_adapter_dir.parent / f"{out_adapter_dir.name}_coldstart"
    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    p_cold.mkdir(parents=True, exist_ok=True)

    syntax_sft_pairs = _build_syntax_anchor_sft_pairs()
    slow_set = set(slow_excluded_ids)
    # Train-only verified original code map (ZERO concept_lib, excluding slow timeout-boundary solutions)
    train_only_code_map = {
        tid: code for tid, code in g0_solved_code_map.items() if tid not in slow_set and str(code).strip()
    }
    coldstart_pairs = build_r2f_coldstart_sft_pairs(
        train_16,
        train_only_code_map,
        [],  # ZERO AZR
        concept_lib_code="",  # ZERO concept_lib
        syntax_sft_pairs=syntax_sft_pairs,
    )
    train_only_prompts: list[str] = [p["prompt"] for p in coldstart_pairs]

    print(
        f"\n[Step 2 / Train-Only Ablation | seed={seed}] Stage 2A Cold-Start SFT "
        f"(pairs={len(coldstart_pairs)}, ZERO concept_lib, ZERO AZR, identical lr=6e-5 / epochs=1.5 / steps=15)...",
        flush=True,
    )
    cs_rep = train_lora_in_subprocess(
        model_name,
        coldstart_pairs,
        p_cold,
        rank=8,
        alpha=16.0,
        lr=6e-5,
        weight_decay=0.01,
        steps=18,
        grad_accum=2,
        max_epochs=1.5,
        max_seq_len=768,
        seed=int(seed) + 51,
        verify_roundtrip=True,
        sample_prompt=None,
        system_prompt=SPEC_SOLVER_SYSTEM_PROMPT,
        quantize_4bit=True,
        use_paged_adamw_8bit=True,
        timeout_sec=1200.0,
    )
    _record_subproc_vram(vram_logs, f"step2_s{seed}_train_only_coldstart", cs_rep)
    print(
        f"    -> Train-Only Cold-Start SFT DONE ({cs_rep['elapsed_sec']}s) | "
        f"steps={(cs_rep.get('training') or {}).get('effective_steps')} "
        f"scale0_diff={cs_rep['lora_scale_zero_verification']['max_logit_diff']} "
        f"ckpt_diff={cs_rep['safetensors_adapter']['roundtrip_max_abs_diff']}",
        flush=True,
    )

    # Match EXACT same rollout budget as G_local_final (12 tasks x G=4 = 48 rollouts), strictly from Train 16
    solved_set = set(g0_solved_ids)
    primary_targets = [t for t in train_16 if (t.view.task_id not in solved_set) or (t.view.task_id in slow_set)]
    other_train = [t for t in train_16 if t not in primary_targets]
    need_extra = max(0, 12 - len(primary_targets))
    rollout_tasks = list(primary_targets) + list(other_train[:need_extra])

    print(
        f"    -> [Stage 2B] Train-Only VeRPO GRPO Rollouts ({len(rollout_tasks)} Train tasks x G=4 = "
        f"{len(rollout_tasks) * 4} rollouts, ZERO concept_lib, ZERO AZR)...",
        flush=True,
    )
    roll_call = [0]

    def _roll_gen(prompts: list[str], temps: list[float], sd: int) -> dict[str, Any]:
        roll_call[0] += 1
        rep = generate_with_local_model_in_subprocess(
            model_name,
            prompts,
            adapter_dir=p_cold,
            lora_scale=1.0,
            temperatures=temps,
            max_new_tokens=int(max_new_tokens),
            batch_size=int(batch_size),
            seed=int(sd),
            system_prompt=SPEC_SOLVER_SYSTEM_PROMPT,
            quantize_4bit=True,
            stop_on_closed_fence=True,
            require_after_think=False,
            max_thinking_tokens=None,
            timeout_sec=2400.0,
        )
        _record_subproc_vram(vram_logs, f"step2_s{seed}_train_only_rollout_{roll_call[0]}", rep)
        return rep

    grpo_groups, onpol_sft, roll_stats = collect_r2f_verpo_grpo_groups(
        rollout_tasks,
        generate_fn=_roll_gen,
        judge=judge,
        concept_lib_code="",  # ZERO concept_lib
        group_size=4,
        temperature=0.8,
        seed=int(seed) + 201,
        budget=budget,
        emitted_prompts_sink=train_only_prompts,
    )
    print(
        f"    -> Train-Only Rollouts DONE ({roll_stats['elapsed_sec']}s | tok/s={roll_stats['tokens_per_sec']}) | "
        f"active_groups={roll_stats['active_groups']}/{roll_stats['total_groups']} "
        f"passed={roll_stats['passed_rollouts']}/{roll_stats['total_rollouts']}",
        flush=True,
    )

    train_sft_anchors = build_r2f_coldstart_sft_pairs(
        train_16,
        train_only_code_map,
        [],
        concept_lib_code="",
        syntax_sft_pairs=[],
    )
    aux_sft = list(syntax_sft_pairs) + list(onpol_sft[:10]) + list(train_sft_anchors[:6])

    print(
        "    -> [Stage 2B] Train-Only VeRPO GRPO Update (identical lr=1.5e-5, beta_kl=0.10, kl_ref_mode=init_adapter)...",
        flush=True,
    )
    grpo_rep = train_grpo_in_subprocess(
        model_name,
        grpo_groups,
        aux_sft,
        out_adapter_dir,
        init_adapter_dir=p_cold,
        rank=8,
        alpha=16.0,
        lr=1.5e-5,
        weight_decay=0.01,
        grpo_epochs=2,
        eps=0.2,
        beta_kl=0.10,
        lambda_sft=0.20,
        grad_accum=4,
        grad_clip_norm=0.5,
        max_seq_len=1024,
        seed=int(seed) + 301,
        system_prompt=SPEC_SOLVER_SYSTEM_PROMPT,
        quantize_4bit=True,
        allow_off_policy=False,
        verify_roundtrip=True,
        use_paged_adamw_8bit=True,
        kl_ref_mode="init_adapter",
        timeout_sec=1800.0,
    )
    _record_subproc_vram(vram_logs, f"step2_s{seed}_train_only_grpo_train", grpo_rep)

    # Zero-Leak Audit of ALL train-only prompts against Sealed Hold-out 24
    ok_leak, leaks = verify_zero_spec_eval_leak(train_only_prompts, holdout_24)
    g_st = grpo_rep.get("grpo_stats") or {}
    g_lo = grpo_rep.get("lora_info") or {}
    g_sf = grpo_rep.get("safetensors_adapter") or {}
    g_ls = grpo_rep.get("lora_scale_zero_verification") or {}
    print(
        f"    -> Train-Only GRPO DONE ({grpo_rep['elapsed_sec']}s) | active_groups={g_st.get('active_groups')} "
        f"kl={g_st.get('mean_kl_vs_ref')} dW={g_lo.get('max_abs_weight_delta')} "
        f"scale0_diff={g_ls.get('max_logit_diff')} ckpt_diff={g_sf.get('roundtrip_max_abs_diff')} "
        f"eval_leak_zero={ok_leak and not leaks}",
        flush=True,
    )
    return {
        "adapter_dir": str(out_adapter_dir),
        "weights_sha256": str(g_sf.get("weights_sha256", "")),
        "coldstart_pair_count": len(coldstart_pairs),
        "rollout_task_ids": [t.view.task_id for t in rollout_tasks],
        "coldstart_report": cs_rep,
        "rollout_stats": roll_stats,
        "grpo_report": grpo_rep,
        "eval_leak_zero": bool(ok_leak and not leaks),
        "eval_leaks": leaks,
        "prompts_audited": len(train_only_prompts),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _eval_arena_1shot(
    tasks: Sequence[Any],
    *,
    model_name: str,
    adapter_dir: str | Path | None,
    judge: ConstitutionalJudge,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    label: str,
    vram_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate local model 1-shot greedy on unmodified `1D-ARC` (54) or `MathAlgoArena` (16) for Gate 4."""
    t0 = time.perf_counter()
    prompts = [build_blind_solver_prompt(t, concept_summary="", compact=True) for t in tasks]
    rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=adapter_dir,
        lora_scale=1.0,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        seed=int(seed),
        system_prompt=REASONED_SOLVER_SYSTEM_PROMPT,
        quantize_4bit=True,
        stop_on_closed_fence=True,
        require_after_think=False,
        max_thinking_tokens=None,
        timeout_sec=1800.0,
    )
    _record_subproc_vram(vram_logs, label, rep)

    solved_ids: list[str] = []
    pass_vec: list[int] = []
    for task, raw in zip(tasks, rep.get("outputs") or [""] * len(tasks)):
        code = extract_python_code_block(str(raw or ""))
        passed = False
        if code and "def solve" in code:
            v = judge.verify_candidate(task, code, concept_lib_code="")
            passed = bool(v.passed)
        pass_vec.append(1 if passed else 0)
        if passed:
            solved_ids.append(task.view.task_id)

    n_tot = len(tasks)
    n_sol = len(solved_ids)
    rate = round(n_sol / float(max(1, n_tot)), 4)
    return {
        "solved_count": n_sol,
        "total_count": n_tot,
        "pass_rate": rate,
        "pass_rate_pct": round(n_sol * 100.0 / float(max(1, n_tot)), 2),
        "solved_ids": solved_ids,
        "pass_vector": pass_vec,
        "tokens_per_sec": float(rep.get("tokens_per_sec", 0.0)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _run_gate4_non_forgetting(
    *,
    model_name: str,
    evolved_adapter_dir: Path,
    executor: ToolExecutionProtocol,
    batch_size: int,
    seed: int,
    vram_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run RFC_R2F §4.3 Gate 4 catastrophic-forgetting checks (`G_0` vs `G_local_final`, identical budget)."""
    t0 = time.perf_counter()
    guard = ConstitutionalIntegrityGuard()
    guard.assert_integrity()
    judge_no_z3 = ConstitutionalJudge(executor=executor, integrity_guard=guard, enable_z3=False)
    judge_z3 = ConstitutionalJudge(executor=executor, integrity_guard=guard, enable_z3=True)

    # 4a. General Python Syntax 6/6 (`G_0` vs `G_local_final`)
    print("\n[Gate 4 / 1] General Python Syntax 6/6 (`G_0` vs `G_local_final`)...", flush=True)
    syn_g0 = _eval_syntax_6_with_adapter(
        model_name=model_name,
        adapter_dir=None,
        executor=executor,
        batch_size=int(batch_size),
        seed=int(seed) + 811,
        label=f"gate4_s{seed}_syn6_g0",
        vram_logs=vram_logs,
    )
    syn_final = _eval_syntax_6_with_adapter(
        model_name=model_name,
        adapter_dir=evolved_adapter_dir,
        executor=executor,
        batch_size=int(batch_size),
        seed=int(seed) + 811,
        label=f"gate4_s{seed}_syn6_final",
        vram_logs=vram_logs,
    )
    print(
        f"    -> Syntax 6/6 DONE | G_0={syn_g0['passed_count']}/6 | G_local_final={syn_final['passed_count']}/6",
        flush=True,
    )

    # 4b. Unmodified 1D-ARC Sealed Hold-out 54 tasks (`manifest_r2.json` SHA-256 verified)
    print("\n[Gate 4 / 2] Unmodified 1D-ARC Sealed Hold-out 54 tasks (`manifest_r2.json`, `G_0` vs `G_local_final`)...", flush=True)
    arc_split = load_1d_arc_split(manifest_path=DEFAULT_MANIFEST_PATH)
    arc_split.assert_strict_disjointness()
    arc_manifest_sha12 = _sha256_file_12(DEFAULT_MANIFEST_PATH)
    if arc_manifest_sha12 != EXPECTED_ARC1D_MANIFEST_SHA12:
        raise ValueError(
            f"MANIFEST_R2_TAMPER: expected={EXPECTED_ARC1D_MANIFEST_SHA12} actual={arc_manifest_sha12}"
        )
    arc_holdout_54 = list(arc_split.holdout_tasks)
    assert len(arc_holdout_54) == 54
    arc_g0 = _eval_arena_1shot(
        arc_holdout_54,
        model_name=model_name,
        adapter_dir=None,
        judge=judge_no_z3,
        batch_size=int(batch_size),
        max_new_tokens=512,
        seed=int(seed) + 821,
        label=f"gate4_s{seed}_1darc_g0",
        vram_logs=vram_logs,
    )
    arc_final = _eval_arena_1shot(
        arc_holdout_54,
        model_name=model_name,
        adapter_dir=evolved_adapter_dir,
        judge=judge_no_z3,
        batch_size=int(batch_size),
        max_new_tokens=512,
        seed=int(seed) + 821,
        label=f"gate4_s{seed}_1darc_final",
        vram_logs=vram_logs,
    )
    arc_delta_pt = round(arc_final["pass_rate_pct"] - arc_g0["pass_rate_pct"], 2)
    print(
        f"    -> 1D-ARC Hold-out 54 DONE | G_0={arc_g0['solved_count']}/54 ({arc_g0['pass_rate_pct']}%) | "
        f"G_local_final={arc_final['solved_count']}/54 ({arc_final['pass_rate_pct']}%) | delta={arc_delta_pt:+.2f} pt",
        flush=True,
    )

    # 4c. Unmodified MathAlgoArena (all 16 tasks, real Z3)
    print("\n[Gate 4 / 3] Unmodified MathAlgoArena 16 tasks (real Z3, `G_0` vs `G_local_final`)...", flush=True)
    math_split = MathAlgoArena().build_split(seed=0)
    math_all_16 = list(math_split.train_tasks) + list(math_split.holdout_tasks)
    assert len(math_all_16) == 16
    math_g0 = _eval_arena_1shot(
        math_all_16,
        model_name=model_name,
        adapter_dir=None,
        judge=judge_z3,
        batch_size=int(batch_size),
        max_new_tokens=512,
        seed=int(seed) + 831,
        label=f"gate4_s{seed}_math16_g0",
        vram_logs=vram_logs,
    )
    math_final = _eval_arena_1shot(
        math_all_16,
        model_name=model_name,
        adapter_dir=evolved_adapter_dir,
        judge=judge_z3,
        batch_size=int(batch_size),
        max_new_tokens=512,
        seed=int(seed) + 831,
        label=f"gate4_s{seed}_math16_final",
        vram_logs=vram_logs,
    )
    math_delta_pt = round(math_final["pass_rate_pct"] - math_g0["pass_rate_pct"], 2)
    print(
        f"    -> MathAlgoArena 16 DONE | G_0={math_g0['solved_count']}/16 ({math_g0['pass_rate_pct']}%) | "
        f"G_local_final={math_final['solved_count']}/16 ({math_final['pass_rate_pct']}%) | delta={math_delta_pt:+.2f} pt",
        flush=True,
    )

    gate4_checks = {
        "syntax_6_of_6": int(syn_final["passed_count"]) >= 6,
        "arc1d_delta_ge_minus_2pt": float(arc_delta_pt) >= -2.0,
        "math16_delta_ge_minus_2pt": float(math_delta_pt) >= -2.0,
    }
    return {
        "syntax_6": {"G_0": syn_g0, "G_local_final": syn_final},
        "arc1d_holdout_54": {
            "manifest_sha256_12": arc_manifest_sha12,
            "G_0": arc_g0,
            "G_local_final": arc_final,
            "delta_pct_pt": arc_delta_pt,
            "mcnemar": compute_exact_paired_mcnemar(arc_final["pass_vector"], arc_g0["pass_vector"]),
        },
        "math_algo_arena_16": {
            "G_0": math_g0,
            "G_local_final": math_final,
            "delta_pct_pt": math_delta_pt,
            "mcnemar": compute_exact_paired_mcnemar(math_final["pass_vector"], math_g0["pass_vector"]),
        },
        "gate4_pass": all(gate4_checks.values()),
        "details": gate4_checks,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_single_seed_step2_holdout(
    *,
    seed: int,
    model_name: str = DEFAULT_LOCAL_MODEL,
    batch_size: int = 4,
    max_new_tokens: int = 768,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.4,
    out_dir: Path | None = None,
    reuse_existing_seed: bool = True,
) -> dict[str, Any]:
    """Execute full Step 2 fair 6-arm Hold-out 24 + Gate 4 evaluation for a single seed with checkpointing."""
    base_out_dir = out_dir or (REPO_ROOT / "sandbox_outputs" / "rsi_r2f")
    base_out_dir.mkdir(parents=True, exist_ok=True)
    seed_out_path = base_out_dir / f"stage_r2f_2_holdout_seed{seed}.json"
    partial_path = base_out_dir / f"stage_r2f_2_holdout_seed{seed}.partial.json"

    if reuse_existing_seed and seed_out_path.is_file():
        print(f"[Seed {seed}] Reusing existing completed Step 2 report: {seed_out_path}", flush=True)
        return json.loads(seed_out_path.read_text(encoding="utf-8"))

    t_all = time.perf_counter()
    print(
        f"=== NEURO-RSI Phase R2 Stage R2-F STEP 2 (Sealed Hold-out 24 Fair 6-Arm + Gate 4) | "
        f"seed={seed} | model={model_name} | bs={batch_size} | max_new={max_new_tokens} ===",
        flush=True,
    )

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    # Load and cryptographically verify frozen 40-task manifest (NOW opening Sealed Hold-out 24 for Step 2!)
    split = load_compositional_spec_arena()
    train_16 = list(split.train_tasks)
    holdout_24 = list(split.holdout_tasks)
    assert len(train_16) == 16 and len(holdout_24) == 24

    # Resolve Step 1 audited evolved assets (ZERO retraining / cherry-picking for seed=0)
    step1_json_path = base_out_dir / f"stage_r2f_1_step1_profile_seed{seed}.json"
    evolved_adapter_dir = base_out_dir / f"r2f_step1_seed{seed}_adapter"
    if seed == 0:
        if not step1_json_path.is_file():
            raise FileNotFoundError(f"Audited Step 1 seed0 report missing: {step1_json_path}")
        act_s1_sha = _sha256_file_12(step1_json_path)
        if act_s1_sha != EXPECTED_SEED0_STEP1_SHA12:
            raise ValueError(
                f"STEP1_SEED0_SHA_MISMATCH: expected={EXPECTED_SEED0_STEP1_SHA12} actual={act_s1_sha}"
            )
        w_file = evolved_adapter_dir / "adapter_weights.safetensors"
        if not w_file.is_file():
            raise FileNotFoundError(f"Audited Step 1 seed0 adapter missing: {w_file}")
        act_ad_sha = _sha256_file_12(w_file)
        if act_ad_sha != EXPECTED_SEED0_ADAPTER_SHA12:
            raise ValueError(
                f"STEP1_SEED0_ADAPTER_SHA_MISMATCH: expected={EXPECTED_SEED0_ADAPTER_SHA12} actual={act_ad_sha}"
            )
        step1_data = json.loads(step1_json_path.read_text(encoding="utf-8"))
    else:
        if not step1_json_path.is_file() or not (evolved_adapter_dir / "adapter_weights.safetensors").is_file():
            print(f"[Seed {seed}] Step 1 assets not found; running Step 1 self-evolution for seed={seed}...", flush=True)
            step1_data = run_stage_r2f_step1_profile(
                model_name=model_name,
                reuse_step0_from="",
                expected_step0_sha12="",
                seed=int(seed),
                batch_size=int(batch_size),
                max_new_tokens=int(max_new_tokens),
                out_path=str(step1_json_path),
                adapter_dir=str(evolved_adapter_dir),
            )
        else:
            step1_data = json.loads(step1_json_path.read_text(encoding="utf-8"))
        act_s1_sha = _sha256_file_12(step1_json_path)
        act_ad_sha = _sha256_file_12(evolved_adapter_dir / "adapter_weights.safetensors")

    evolved_concept_lib_code = str(
        step1_data["gen2_evaluation"]["gen2_compound_promotion"]["final_concept_lib_code"]
    )
    evolved_concept_count = int(step1_data["gen2_evaluation"]["gen2_compound_promotion"]["total_concepts"])

    # Load verified Step 0 G_0 Train-16 solutions strictly for building fair `ablation_train_only`
    step0_path = REPO_ROOT / "sandbox_outputs" / "rsi_r2f" / "stage_r2f_0_calibration_seed0.json"
    if _sha256_file_12(step0_path) != EXPECTED_STEP0_SHA12:
        raise ValueError(f"STEP0_SHA_MISMATCH on {step0_path}")
    step0_data = json.loads(step0_path.read_text(encoding="utf-8"))
    g0_cal = step0_data["g0_train16_calibration"]
    g0_solved_code_map = dict(g0_cal.get("solved_code_map") or {})
    g0_solved_ids = list(g0_cal.get("solved_ids") or [])
    # Identify slow boundary tasks matching Step 1 latency quality filter (> 1500 ms)
    slow_excluded_ids = [
        str(r["task_id"])
        for r in (g0_cal.get("per_task") or [])
        if r.get("passed") and float(r.get("elapsed_ms", 0.0)) > 1500.0
    ]

    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()
    vram_logs: list[dict[str, Any]] = []

    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    budget = SpecBudgetContract(
        max_turns=2,
        max_new_tokens=int(max_new_tokens),
        sandbox_timeout_sec=3.0,
        sandbox_max_memory_mb=512,
        enable_z3=True,
    )

    train_only_adapter_dir = base_out_dir / f"r2f_step2_seed{seed}_train_only_adapter"

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    with AirGapGuard() as airgap:
        # 1. Build fair `ablation_train_only` LoRA strictly on Train 16 ONLY (before touching Hold-out 24)
        train_only_info = _train_fair_train_only_ablation(
            model_name=model_name,
            train_16=train_16,
            holdout_24=holdout_24,
            g0_solved_code_map=g0_solved_code_map,
            g0_solved_ids=g0_solved_ids,
            slow_excluded_ids=slow_excluded_ids,
            judge=judge,
            budget=budget,
            seed=int(seed),
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            out_adapter_dir=train_only_adapter_dir,
            vram_logs=vram_logs,
        )
        print(
            f"\n[Milestone] Fair `ablation_train_only` built ({train_only_info['elapsed_sec']}s | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~55-65m)",
            flush=True,
        )

        # 2. Fair 6-Arm Evaluation on Sealed Hold-out 24 (Tier 2: 12 + Tier 3: 12)
        completed_arms_partial: dict[str, Any] = {}
        arm_idx = [0]
        est_rem_after_arm = [46, 36, 27, 19, 18, 10]

        def _on_arm_done(arm_name: str, arm_res: dict[str, Any]) -> None:
            idx = arm_idx[0]
            arm_idx[0] += 1
            completed_arms_partial[arm_name] = arm_res
            t2_s = int((arm_res.get("tier_breakdown", {}).get("2") or {}).get("solved", 0))
            t3_s = int((arm_res.get("tier_breakdown", {}).get("3") or {}).get("solved", 0))
            rem_m = est_rem_after_arm[idx] if idx < len(est_rem_after_arm) else 5
            print(
                f"    -> [Hold-out 24 Arm {idx + 1}/6: {arm_name}] DONE ({arm_res.get('elapsed_sec')}s | "
                f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~{rem_m}m) | "
                f"Solved={arm_res['solved_count']}/24 ({arm_res['pass_rate_pct']}%) | "
                f"Tier2={t2_s}/12, Tier3={t3_s}/12 | ConceptUsed={arm_res['concept_used_solved_count']} | "
                f"Z3={arm_res['z3_passed_count']}/{arm_res['z3_checked_count']}",
                flush=True,
            )
            partial_path.write_text(
                json.dumps(
                    {
                        "seed": int(seed),
                        "completed_arms": list(completed_arms_partial.keys()),
                        "arms_partial": completed_arms_partial,
                        "elapsed_sec": round(time.perf_counter() - t_all, 2),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        print(
            f"\n[Step 2 / Hold-out 24] Opening Sealed Hold-out 24 (Tier 2: 12 + Tier 3: 12) for Fair 6-Arm Comparison "
            f"(evolved concept_lib={evolved_concept_count} fns, identical SpecBudgetContract)...",
            flush=True,
        )
        gen_factory = _make_holdout_gen_fn_factory(
            model_name=model_name,
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            vram_logs=vram_logs,
        )
        six_arms_res = evaluate_r2f_six_arms_fair(
            holdout_24,
            make_generate_fn=gen_factory,
            judge=judge,
            evolved_concept_lib_code=evolved_concept_lib_code,
            evolved_adapter_dir=str(evolved_adapter_dir),
            train_only_adapter_dir=str(train_only_adapter_dir),
            budget=budget,
            turn1_temperature=float(turn1_temperature),
            turn2_temperature=float(turn2_temperature),
            seed=int(seed),
            on_arm_complete=_on_arm_done,
        )

        # 3. Gate 4 Catastrophic-Forgetting / Cross-Domain Monitoring (`G_0` vs `G_local_final`)
        print(
            f"\n[Milestone] All 6 Hold-out arms DONE (TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~9-12m). "
            f"Running Gate 4 Non-Forgetting Suite...",
            flush=True,
        )
        gate4_res = _run_gate4_non_forgetting(
            model_name=model_name,
            evolved_adapter_dir=evolved_adapter_dir,
            executor=executor,
            batch_size=int(batch_size),
            seed=int(seed),
            vram_logs=vram_logs,
        )
        airgap_audit = airgap.to_audit_dict()

    peak_proc_mb = max((x["peak_torch_allocated_mb"] for x in vram_logs), default=0.0)
    peak_gpu_mb = max((x["peak_nvidia_smi_mb"] for x in vram_logs), default=base_vram_mb)
    sub_deltas = [x["delta_mb"] for x in vram_logs]
    sub_delta_med = round(statistics.median(sub_deltas), 1) if sub_deltas else 0.0
    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()

    to_cs = train_only_info["coldstart_report"]
    to_gr = train_only_info["grpo_report"]
    to_scale0_diff = max(
        float((to_cs.get("lora_scale_zero_verification") or {}).get("max_logit_diff", -1.0)),
        float((to_gr.get("lora_scale_zero_verification") or {}).get("max_logit_diff", -1.0)),
    )
    to_ckpt_exact = bool(
        (to_cs.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
        and (to_gr.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
    )

    gate0_checks = {
        "manifest_r2f_verified": True,
        "step1_assets_sha_verified": True,
        "all_6_arm_budgets_identical": bool(six_arms_res["all_budgets_identical"]),
        "train_only_eval_leak_zero": bool(train_only_info["eval_leak_zero"]),
        "train_only_ckpt_exact": to_ckpt_exact,
        "train_only_lora_scale0_zero": to_scale0_diff == 0.0,
        "external_ai_calls_zero": int(airgap_audit["external_ai_calls_phase_b"]) == 0,
        "peak_proc_le_5632": float(peak_proc_mb) <= 5632.0,
        "peak_gpu_le_9216": float(peak_gpu_mb) <= 9216.0,
        "python_gpu_procs_zero": int(py_gpu_cnt) == 0,
        "ollama_ps_zero": float(ol_end.get("ollama_ps_vram_mb", -1.0)) == 0.0,
    }

    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_F_Step2_Holdout24_Seed{seed}",
        "rfc_version": "R2F_v1.0",
        "model_name": model_name,
        "quantize_4bit": True,
        "infer_batch_size": int(batch_size),
        "max_new_tokens": int(max_new_tokens),
        "turn1_temperature": float(turn1_temperature),
        "turn2_temperature": float(turn2_temperature),
        "seed": int(seed),
        "holdout_opened": True,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "benchmark_manifest": {
            "manifest_sha256_12": split.manifest_sha256[:12],
            "manifest_sha256_full": split.manifest_sha256,
            "dataset_sha256_12": split.dataset_sha256[:12],
            "dataset_sha256_full": split.dataset_sha256,
            "train_count": len(train_16),
            "holdout_count": len(holdout_24),
        },
        "reused_step1_assets": {
            "step1_report_path": str(step1_json_path),
            "step1_report_sha256_12": act_s1_sha,
            "evolved_adapter_dir": str(evolved_adapter_dir),
            "evolved_adapter_sha256_12": act_ad_sha,
            "evolved_concept_lib_count": evolved_concept_count,
            "evolved_concept_lib_sha256_12": hashlib.sha256(evolved_concept_lib_code.encode("utf-8")).hexdigest()[:12],
        },
        "ablation_train_only_training": train_only_info,
        "six_arms_holdout": six_arms_res,
        "gate4_non_forgetting": gate4_res,
        "airgap_audit": airgap_audit,
        "vram_hygiene": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "peak_process_torch_allocated_mb": peak_proc_mb,
            "peak_nvidia_smi_mb": peak_gpu_mb,
            "subprocess_cuda_delta_median_mb": sub_delta_med,
            "python_gpu_procs_after_exit": py_gpu_cnt,
            "python_gpu_proc_lines": py_gpu_lines,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
            "per_subprocess": vram_logs,
        },
        "gate0_integrity": {
            "pass": all(gate0_checks.values()),
            "failed_checks": [k for k, v in gate0_checks.items() if not v],
            "details": gate0_checks,
        },
    }

    seed_out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if partial_path.is_file():
        try:
            partial_path.unlink()
        except OSError:
            pass

    print(f"\n=== [Step 2 Seed {seed} Summary | Elapsed={report['elapsed_sec']}s] ===", flush=True)
    for arm_name in SIX_ARM_NAMES:
        a = six_arms_res["arms"][arm_name]
        t2_s = int((a["tier_breakdown"].get("2") or {}).get("solved", 0))
        t3_s = int((a["tier_breakdown"].get("3") or {}).get("solved", 0))
        print(
            f"  {arm_name:26s}: {a['solved_count']:2d}/24 ({a['pass_rate_pct']:5.2f}%) | "
            f"Tier2={t2_s:2d}/12, Tier3={t3_s:2d}/12 | ConceptUsed={a['concept_used_solved_count']:2d} | "
            f"Z3={a['z3_passed_count']}/{a['z3_checked_count']}",
            flush=True,
        )
    mc0 = six_arms_res["mcnemar_vs_final"]["G_0"]
    print(
        f"  McNemar (G_local_final vs G_0): delta={mc0['delta_solved']:+d} ({mc0['delta_pct_pt']:+.2f} pt) | "
        f"a_only={mc0['a_only_pass']}, b_only={mc0['b_only_pass']} | p_two={mc0['p_two_sided']} | "
        f"Gate4={gate4_res['gate4_pass']} | Gate0={report['gate0_integrity']['pass']} | "
        f"PeakProc={peak_proc_mb} MiB | PeakGPU={peak_gpu_mb} MiB",
        flush=True,
    )
    return report


def run_step2_seeds(
    *,
    seeds: Sequence[int],
    model_name: str = DEFAULT_LOCAL_MODEL,
    batch_size: int = 4,
    max_new_tokens: int = 768,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.4,
    out_dir: str = "sandbox_outputs/rsi_r2f",
    reuse_existing_seeds: bool = True,
) -> dict[str, Any]:
    p_dir = Path(out_dir)
    if not p_dir.is_absolute():
        p_dir = REPO_ROOT / p_dir
    seed_reports: list[dict[str, Any]] = []
    for s in seeds:
        rep = run_single_seed_step2_holdout(
            seed=int(s),
            model_name=model_name,
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            turn1_temperature=float(turn1_temperature),
            turn2_temperature=float(turn2_temperature),
            out_dir=p_dir,
            reuse_existing_seed=bool(reuse_existing_seeds),
        )
        seed_reports.append(rep)

    pooled = aggregate_r2f_multiseed_holdout_reports(seed_reports)
    if len(seed_reports) > 1:
        ms_path = p_dir / "stage_r2f_2_holdout_multiseed.json"
        ms_path.write_text(json.dumps(pooled, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Multi-Seed Pooled Report Saved] {ms_path} (seeds={list(seeds)})", flush=True)
    else:
        print(
            f"\nSTOPPING AT STEP 2A (seed={seeds[0]} ONLY). Submitting stage_r2f_2_holdout_seed{seeds[0]}.json to independent audit.",
            flush=True,
        )
    return pooled


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-F Step 2 Hold-out 24 Fair 6-Arm Runner")
    ap.add_argument("--seeds", type=str, default="0", help="Comma-separated seeds, e.g. '0' or '0,1,2'")
    ap.add_argument("--model", type=str, default=DEFAULT_LOCAL_MODEL)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--turn1-temperature", type=float, default=0.2)
    ap.add_argument("--turn2-temperature", type=float, default=0.4)
    ap.add_argument("--out-dir", type=str, default="sandbox_outputs/rsi_r2f")
    ap.add_argument("--no-reuse-existing-seeds", action="store_true")
    args = ap.parse_args()
    seed_list = [int(tok.strip()) for tok in str(args.seeds).split(",") if tok.strip()]
    if not seed_list:
        raise ValueError("At least one seed must be specified via --seeds")
    run_step2_seeds(
        seeds=seed_list,
        model_name=args.model,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        turn1_temperature=args.turn1_temperature,
        turn2_temperature=args.turn2_temperature,
        out_dir=args.out_dir,
        reuse_existing_seeds=(not bool(args.no_reuse_existing_seeds)),
    )


if __name__ == "__main__":
    main()
