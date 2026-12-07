"""NEURO-RSI Phase R2 Stage R2-C — Neurosymbolic Program Sketching × Z3 CEGIS Independence Runner.

Implements RFC_R2C_SKETCH_Z3_CEGIS.md §1–§4:
- Step 1 (`--step1-only`, Train 8 + Unseen AZR 10 ONLY, `holdout_touched == False`):
  * Phase A reuse (`--reuse-phase-a-from`) with SHA-256 verification + real Z3 8/8 re-verification
    + deterministic AST sketch abstraction (`abstract_phase_a_solutions_to_sketches`, `>= 4/8` Z3 restored).
  * Phase B (`AirGapGuard` ON, `external_ai_calls_phase_b == 0`):
    - Stage 2A: Sketch Cold-Start SFT (`max_epochs <= 2.5`, concrete non-trivial Train coefficients hidden
      behind `HOLE_k` + 6 generic syntax anchors, `PagedAdamW8bit`, `batch_size=1`).
    - Stage 2B Gen 1: Unseen local AZR synthesis (`>= 10` tasks, `holdout_fingerprint_overlap == 0`)
      + on-policy Sketch-CEGIS GRPO (`G=4`, `kl_ref_mode="init_adapter"`, `mean_kl_vs_ref <= 0.50`,
      `beta_kl=0.08`, `allow_off_policy=False`, syntax 6/6 protection)
      + Train 8 2-turn Sketch-CEGIS evaluation (`>= 4/8`, `concept_lib` non-`None` calls `>= 3`).
  * Evaluates strict RFC_R2C §4.2 3 Fail-Fast conditions -> `sandbox_outputs/rsi_r2c/stage_r2c_step1_profile_seed0.json`.
  * Stops immediately WITHOUT touching Hold-out if `--step1-only` or any Step 1 condition fails.

- Step 2 (ONLY when Step 1 passes):
  * Phase B Gen 2 (`AirGapGuard` ON): Fresh unseen AZR (`>= 10`) + 2nd-gen on-policy Sketch-CEGIS GRPO
    + simple Cold-Start SFT control `ablation_sft_distill_only` (empty `concept_lib`, no RLVR).
  * Sealed Hold-out 8 (Tier 2/3, real Z3) fair 7-arm comparison under unified `BudgetContract`
    (6 local arms inside `AirGapGuard`, plus `agy_1shot_ref` pure evaluation arm outside).
  * Gate 4 (`syntax 6/6`, `list_functions` Hold-out 64, `1D-ARC` Hold-out 54 for `G_0_local` vs `G_local_final`).
  * Evaluates strict RFC_R2C §4.3 Gate 0–4 -> `sandbox_outputs/rsi_r2c/stage_r2c_sketch_cegis_seed0.json`.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Ollama.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent


def _ensure_local_hf_cache_env() -> None:
    """Prefer workspace D:-drive HF cache automatically (Rule 8: no compound shell env chaining)."""
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    if (local_hf / "hub").is_dir():
        os.environ.setdefault("HF_HOME", str(local_hf))
        os.environ.setdefault("HF_HUB_CACHE", str(local_hf / "hub"))
        os.environ.setdefault("HF_XET_CACHE", str(local_hf / "xet"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


_ensure_local_hf_cache_env()

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_candidate_ast,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.external_benchmark_loader import (
    load_1d_arc_split,
    load_list_functions_primary_split,
)
from rsi.grpo_trainer import train_grpo_in_subprocess
from rsi.local_lora_trainer import (
    REASONED_SOLVER_SYSTEM_PROMPT,
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
    unload_all_ollama_models,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import (
    BudgetContract,
    ExternalAgyClient,
    build_blind_solver_prompt,
    build_coldstart_sft_pairs,
    evaluate_stage_r2b_1_gates,
    extract_python_code_block,
    load_and_verify_reused_phase_a,
    run_phase_a_bootstrap,
    synthesize_phase_b_azr_tasks,
)
from rsi.r2c_sketch_engine import (
    SKETCH_SOLVER_SYSTEM_PROMPT,
    abstract_phase_a_solutions_to_sketches,
    build_sketch_coldstart_sft_pairs,
    collect_on_policy_sketch_grpo_groups,
    evaluate_fair_seven_arms_r2c,
    evaluate_r2c_step1_failfast_gate,
    solve_tasks_sketch_cegis,
)
from rsi.soar_engine import SYNTAX_REGRESSION_TASKS, _SYNTAX_REG_WORKER, build_default_syntax_anchors
from rsi.task_protocol import ArenaTask
from rsi_r2b_0_qwen3_smoke import (
    DEFAULT_MODEL_NAME,
    _record_subproc_vram,
    count_python_gpu_compute_apps,
)


def _build_syntax_anchor_sft_pairs() -> list[dict[str, str]]:
    anchors = build_default_syntax_anchors()
    pairs: list[dict[str, str]] = []
    for a in anchors:
        ex_lines = [f"  f({json.dumps(inp)}) == {json.dumps(out)}" for inp, out in a.train_examples]
        pr = "\n".join(
            [
                f"Synthesize a pure Python function `def solve(x):` for input schema `{a.input_schema}`.",
                "Observed input/output examples:",
                *ex_lines,
                "First write 2-4 concise lines analyzing the pattern, then output one ```python ... ``` block defining `def solve(x):` and stop after ```.",
            ]
        )
        pairs.append({"prompt": pr, "completion": f"```python\n{a.solution_code.strip()}\n```"})
    return pairs


def _eval_syntax_6_with_adapter(
    *,
    model_name: str,
    adapter_dir: str | Path | None,
    executor: ToolExecutionProtocol,
    batch_size: int,
    seed: int,
    label: str,
    vram_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate canonical 6 generic Python syntax regression tasks (`SYNTAX_REGRESSION_TASKS`) with optional LoRA."""
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=adapter_dir,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=512,
        batch_size=int(batch_size),
        seed=int(seed),
        system_prompt=REASONED_SOLVER_SYSTEM_PROMPT,
        quantize_4bit=True,
        stop_on_closed_fence=True,
        timeout_sec=600.0,
    )
    _record_subproc_vram(vram_logs, label, rep)
    passed_ids: list[str] = []
    details: dict[str, str] = {}
    for task_spec, raw in zip(SYNTAX_REGRESSION_TASKS, rep.get("outputs") or []):
        tid = str(task_spec["task_id"])
        code = extract_python_code_block(str(raw or ""))
        if not code:
            details[tid] = "empty_code"
            continue
        ok_ast, reason_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            details[tid] = f"ast_shield:{reason_ast}"
            continue
        res = executor.execute_python_json(
            _SYNTAX_REG_WORKER,
            payload={"code": code, "cases": task_spec["cases"]},
            policy=SandboxPolicy(
                timeout_sec=3.0,
                max_memory_mb=256,
                max_processes=2,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if res.ok and res.parsed_json and res.parsed_json.get("ok"):
            passed_ids.append(tid)
            details[tid] = "PASS"
        else:
            details[tid] = str((res.parsed_json or {}).get("error") or res.stderr or "exec_failed")[:120]
    return {
        "passed_count": len(passed_ids),
        "total_count": len(SYNTAX_REGRESSION_TASKS),
        "pass_rate": round(len(passed_ids) / max(1, len(SYNTAX_REGRESSION_TASKS)), 4),
        "passed_ids": passed_ids,
        "details": details,
        "tokens_per_sec": float(rep.get("tokens_per_sec", 0.0)),
        "elapsed_sec": float(rep.get("elapsed_sec", 0.0)),
    }


def _evaluate_external_benchmark_1shot(
    tasks: Sequence[ArenaTask],
    *,
    model_name: str,
    adapter_dir: str | Path | None,
    judge_no_z3: ConstitutionalJudge,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    label: str,
    vram_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate local model 1-shot greedy on external transfer benchmark (`list_functions` or `1D-ARC`)."""
    t0 = time.perf_counter()
    prompts = [build_blind_solver_prompt(t, concept_summary="", compact=True) for t in tasks]
    rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=adapter_dir,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        seed=int(seed),
        system_prompt=REASONED_SOLVER_SYSTEM_PROMPT,
        quantize_4bit=True,
        stop_on_closed_fence=True,
        timeout_sec=1800.0,
    )
    _record_subproc_vram(vram_logs, label, rep)

    solved_ids: list[str] = []
    for task, raw in zip(tasks, rep.get("outputs") or []):
        code = extract_python_code_block(str(raw or ""))
        if not code:
            continue
        v = judge_no_z3.verify_candidate(task, code, concept_lib_code="")
        if v.passed:
            solved_ids.append(task.view.task_id)
    rate = round(len(solved_ids) / max(1, len(tasks)), 4)
    return {
        "solved_count": len(solved_ids),
        "total_count": len(tasks),
        "pass_rate": rate,
        "pass_rate_pct": round(rate * 100.0, 2),
        "solved_ids": solved_ids,
        "tokens_per_sec": float(rep.get("tokens_per_sec", 0.0)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _make_sketch_generate_fn(
    *,
    model_name: str,
    adapter_dir: str | Path | None,
    batch_size: int,
    max_new_tokens: int,
    label_prefix: str,
    vram_logs: list[dict[str, Any]],
):
    call_counter = {"n": 0}

    def _gen(prompts: list[str], temps: list[float], sd: int) -> dict[str, Any]:
        call_counter["n"] += 1
        rep = generate_with_local_model_in_subprocess(
            model_name,
            prompts,
            adapter_dir=adapter_dir,
            temperatures=temps,
            max_new_tokens=int(max_new_tokens),
            batch_size=int(batch_size),
            seed=int(sd),
            system_prompt=SKETCH_SOLVER_SYSTEM_PROMPT,
            quantize_4bit=True,
            stop_on_closed_fence=True,
            timeout_sec=1800.0,
        )
        _record_subproc_vram(vram_logs, f"{label_prefix}_{call_counter['n']}", rep)
        return rep

    return _gen


def run_stage_r2c(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    seed: int = 0,
    batch_size: int = 4,
    agy_model: str = "",
    step1_only: bool = False,
    resume_step1_path: str = "",
    reuse_phase_a_from: str = "sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json",
    out_step1: str = "sandbox_outputs/rsi_r2c/stage_r2c_step1_profile_seed0.json",
    out_step2: str = "sandbox_outputs/rsi_r2c/stage_r2c_sketch_cegis_seed0.json",
) -> dict[str, Any]:
    t_all = time.perf_counter()

    # 0. Gate 0 preflight: purity, constitution integrity, Ollama unload
    purity_ok, purity_violations = audit_rsi_core_purity(REPO_ROOT)
    if not purity_ok:
        raise RuntimeError(f"Gate 0 purity violation: {purity_violations}")
    guard = ConstitutionalIntegrityGuard()
    guard.assert_integrity()

    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()
    executor = ToolExecutionProtocol()
    judge_z3 = ConstitutionalJudge(executor=executor, integrity_guard=guard, enable_z3=True)
    judge_no_z3 = ConstitutionalJudge(executor=executor, integrity_guard=guard, enable_z3=False)

    math_split = MathAlgoArena().build_split(seed=0)
    math_train_8 = list(math_split.train_tasks)
    # Opaque Hold-out fingerprints ONLY (zero Hold-out inputs/oracles accessed during Step 1!)
    holdout_fps = frozenset(t.view.train_fingerprint for t in math_split.holdout_tasks)

    budget = BudgetContract(
        max_turns=2,
        max_new_tokens=1024,
        sandbox_timeout_sec=3.0,
        sandbox_max_memory_mb=512,
        enable_z3=True,
    )
    syntax_sft_pairs = _build_syntax_anchor_sft_pairs()
    vram_logs: list[dict[str, Any]] = []
    emitted_prompts_phase_a_and_b: list[str] = []

    work_dir = REPO_ROOT / "sandbox_outputs" / "rsi_r2c" / f"r2c_seed{seed}_adapters"
    work_dir.mkdir(parents=True, exist_ok=True)
    coldstart_adapter_dir = work_dir / "sketch_coldstart_sft_adapter"
    gen1_adapter_dir = work_dir / "gen1_sketch_grpo_adapter"
    gen2_adapter_dir = work_dir / "gen2_sketch_grpo_adapter"
    distill_adapter_dir = work_dir / "sft_distill_only_adapter"

    print(
        f"=== NEURO-RSI Phase R2 Stage R2-C ({'STEP 1 ONLY' if step1_only else 'FULL 2-STAGE'}) | "
        f"model={model_name} | infer_bs={batch_size} | seed={seed} ===",
        flush=True,
    )

    # ==========================================================================
    # STEP 1: Phase A Reuse + Z3 Sketch Restore + Phase B Gen 1 (`AirGapGuard` ON)
    # ==========================================================================
    if resume_step1_path and Path(resume_step1_path).is_file():
        print(f"\n[Resume] Loading verified Step 1 state from {resume_step1_path}...", flush=True)
        step1_report = json.loads(Path(resume_step1_path).read_text(encoding="utf-8"))
        if not (step1_report.get("step1_failfast_gate") or {}).get("step1_pass", False):
            raise RuntimeError("Cannot resume Step 2 from a non-passing Step 1 profile.")
        phase_a_res = step1_report["phase_a"]
        sketch_abs_res = step1_report["phase_a_sketch_abstraction"]
        concept_lib_code = str(phase_a_res.get("concept_lib_code") or "")
        verified_train_solutions = dict(phase_a_res.get("verified_solutions") or {})
        refactored_train_solutions = dict(phase_a_res.get("refactored_solutions") or verified_train_solutions)
        gen1_res = step1_report["phase_b_gen1"]
        coldstart_sft_rep = gen1_res["sketch_coldstart_sft"]
        gen1_grpo_rep = gen1_res["grpo_training"]
        gen1_train_eval = gen1_res["train_8_eval"]
        gen1_syntax = gen1_res["syntax_6"]
        step1_gate = step1_report["step1_failfast_gate"]
        vram_logs.extend(list((step1_report.get("vram_hygiene") or {}).get("per_subprocess") or []))
    else:
        # ------------------------------------------------------------------
        # Phase A: Re-verify Phase A with real Z3 + AST Sketch Abstraction & Z3 Restoration
        # ------------------------------------------------------------------
        t_pa = time.perf_counter()
        if reuse_phase_a_from and Path(reuse_phase_a_from).is_file():
            print(
                f"\n[Step 1 / Phase A] Reusing & real-Z3 re-verifying Phase A from {reuse_phase_a_from}...",
                flush=True,
            )
            phase_a_res = load_and_verify_reused_phase_a(
                reuse_phase_a_from,
                train_tasks=math_train_8,
                judge=judge_z3,
                executor=executor,
            )
            phase_a_emitted: list[str] = []
        else:
            print("\n[Step 1 / Phase A] Running fresh Phase A external bootstrap on Train 8...", flush=True)
            agy_client = ExternalAgyClient(model=agy_model, timeout_sec=150.0)
            phase_a_res = run_phase_a_bootstrap(
                math_train_8,
                external_generate_fn=agy_client.generate,
                judge=judge_z3,
                executor=executor,
                max_turns_per_task=4,
                max_lilo_rounds=3,
                min_concepts=2,
            )
            phase_a_emitted = list(phase_a_res.pop("emitted_prompts", []))
        emitted_prompts_phase_a_and_b.extend(phase_a_emitted)
        concept_lib_code = str(phase_a_res["concept_lib_code"] or "")
        verified_train_solutions = dict(phase_a_res["verified_solutions"] or {})
        refactored_train_solutions = dict(phase_a_res["refactored_solutions"] or {})
        c_aud = phase_a_res["concept_lib_audit"]

        sketch_abs_res = abstract_phase_a_solutions_to_sketches(
            math_train_8,
            refactored_train_solutions,
            concept_lib_code=concept_lib_code,
            judge=judge_z3,
            executor=executor,
        )
        print(
            f"    -> Phase A + Z3 Sketch Abstraction DONE ({time.perf_counter()-t_pa:.1f}s | TotalElapsed={time.perf_counter()-t_all:.1f}s | EstRem~12-18m) | "
            f"Train8={phase_a_res['train_solved_count']}/8 | Concepts={len(c_aud['kept_concepts'])} ({c_aud['kept_concepts']}) | "
            f"Z3_Restored_Sketches={sketch_abs_res['restored_count']}/8 ({sketch_abs_res['restored_ids']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Phase B Gen 1: Physical Air-Gap ON (`external_ai_calls_phase_b == 0`)
        # ------------------------------------------------------------------
        print("\n[Step 1 / Phase B] Activating AirGapGuard (external_ai_calls_phase_b == 0)...", flush=True)
        t_pb1 = time.perf_counter()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        with AirGapGuard() as airgap_step1:
            # 1a. Stage 2A: Lightweight Sketch Cold-Start SFT (`max_epochs <= 2.5`)
            print("    -> [Stage 2A] Sketch Cold-Start SFT (HOLE_k sketches 8 + syntax 6, max_epochs<=2.5, PagedAdamW8bit)...", flush=True)
            sketch_cs_pairs = build_sketch_coldstart_sft_pairs(
                math_train_8,
                sketch_abs_res["sketches_by_id"],
                concept_lib_code=concept_lib_code,
                syntax_sft_pairs=syntax_sft_pairs,
            )
            emitted_prompts_phase_a_and_b.extend(p["prompt"] for p in sketch_cs_pairs)
            coldstart_sft_rep = train_lora_in_subprocess(
                model_name,
                sketch_cs_pairs,
                coldstart_adapter_dir,
                rank=8,
                alpha=16.0,
                lr=2.0e-4,
                weight_decay=0.01,
                steps=35,
                grad_accum=1,
                max_epochs=2.5,
                max_seq_len=768,
                seed=int(seed) + 51,
                verify_roundtrip=True,
                sample_prompt=None,
                system_prompt=SKETCH_SOLVER_SYSTEM_PROMPT,
                quantize_4bit=True,
                use_paged_adamw_8bit=True,
                timeout_sec=1200.0,
            )
            _record_subproc_vram(vram_logs, "pb_sketch_coldstart_sft", coldstart_sft_rep)
            cs_tr = coldstart_sft_rep.get("training") or {}
            print(
                f"    -> Sketch Cold-Start SFT DONE ({coldstart_sft_rep['elapsed_sec']}s) | "
                f"opt={cs_tr.get('optimizer_name')} steps={cs_tr.get('effective_steps')} epochs={cs_tr.get('approx_epochs')} | "
                f"loss={cs_tr.get('step_losses', [0])[:1]}->{cs_tr.get('step_losses', [0])[-1:]} | "
                f"scale0_diff={coldstart_sft_rep['lora_scale_zero_verification']['max_logit_diff']} | "
                f"ckpt_diff={coldstart_sft_rep['safetensors_adapter']['roundtrip_max_abs_diff']}",
                flush=True,
            )

            # 1b. Unseen local AZR synthesis (`>= 10` tasks, strictly excluded from Cold-Start SFT, `Overlap == 0`)
            azr_gen1_tasks, azr_gen1_stats = synthesize_phase_b_azr_tasks(
                train_tasks=math_train_8,
                verified_train_solutions=verified_train_solutions,
                concept_lib_code=concept_lib_code,
                executor=executor,
                seed=int(seed) + 101,
                max_tasks=10,
                holdout_fingerprints=holdout_fps,
            )
            print(
                f"    -> Gen 1 Unseen AZR synthesized {len(azr_gen1_tasks)} verified tasks "
                f"(holdout_overlap={azr_gen1_stats['holdout_fingerprint_overlap']})",
                flush=True,
            )

            # 1c. Stage 2B: On-policy Sketch-CEGIS G=4 rollouts starting from Sketch Cold-Start LoRA
            gen1_rollout_tasks = list(math_train_8) + list(azr_gen1_tasks)
            gen_fn_cs = _make_sketch_generate_fn(
                model_name=model_name,
                adapter_dir=coldstart_adapter_dir,
                batch_size=int(batch_size),
                max_new_tokens=budget.max_new_tokens,
                label_prefix="pb_gen1_sketch_rollout",
                vram_logs=vram_logs,
            )
            gen1_groups, gen1_onpolicy_sft, gen1_roll_stats = collect_on_policy_sketch_grpo_groups(
                gen1_rollout_tasks,
                generate_fn=gen_fn_cs,
                judge=judge_z3,
                executor=executor,
                concept_lib_code=concept_lib_code,
                group_size=4,
                temperature=0.7,
                seed=int(seed) + 201,
                budget=budget,
                enable_turn2_repair=True,
                emitted_prompts_sink=emitted_prompts_phase_a_and_b,
            )
            print(
                f"    -> Gen 1 Sketch-CEGIS Rollouts DONE ({gen1_roll_stats['elapsed_sec']}s | tok/s={gen1_roll_stats['gen_meta'].get('tokens_per_sec')}) | "
                f"total={gen1_roll_stats['total_rollouts']} passed={gen1_roll_stats['passed_rollouts']} "
                f"(azr={gen1_roll_stats['azr_passed_rollouts']}, z3_sat={gen1_roll_stats['z3_sat_passed_rollouts']}) | "
                f"active_groups={gen1_roll_stats['active_dapo_groups']} (azr={gen1_roll_stats['azr_active_dapo_groups']}) | "
                f"concept_pass={gen1_roll_stats['concept_called_passed_rollouts']}",
                flush=True,
            )

            # 1d. On-policy GRPO starting from `coldstart_adapter_dir` with `kl_ref_mode="init_adapter"` (0 extra VRAM)
            # Balanced diversity anchors: syntax 6 + diverse HOLE_k sketches 8 + up to 4 unique-task newly verified on-policy rollouts
            sketch_only_anchors = [p for p in sketch_cs_pairs if p.get("task_id") != "SYNTAX_ANCHOR"]
            gen1_sft_anchors = list(syntax_sft_pairs) + list(sketch_only_anchors) + list(gen1_onpolicy_sft[:4])
            gen1_grpo_rep = train_grpo_in_subprocess(
                model_name,
                gen1_groups,
                gen1_sft_anchors,
                gen1_adapter_dir,
                init_adapter_dir=coldstart_adapter_dir,
                rank=8,
                alpha=16.0,
                lr=1.5e-5,
                weight_decay=0.01,
                grpo_epochs=2,
                eps=0.2,
                beta_kl=0.10,
                lambda_sft=0.25,
                grad_accum=4,
                grad_clip_norm=0.5,
                max_seq_len=1024,
                seed=int(seed) + 301,
                system_prompt=SKETCH_SOLVER_SYSTEM_PROMPT,
                quantize_4bit=True,
                allow_off_policy=False,
                verify_roundtrip=True,
                use_paged_adamw_8bit=True,
                kl_ref_mode="init_adapter",
                timeout_sec=1800.0,
            )
            _record_subproc_vram(vram_logs, "pb_gen1_sketch_grpo_train", gen1_grpo_rep)
            g1_stats = gen1_grpo_rep.get("grpo_stats") or {}
            g1_lora = gen1_grpo_rep.get("lora_info") or {}
            g1_st = gen1_grpo_rep.get("safetensors_adapter") or {}
            g1_ls0 = gen1_grpo_rep.get("lora_scale_zero_verification") or {}
            print(
                f"    -> Gen 1 Sketch-GRPO Train DONE ({gen1_grpo_rep['elapsed_sec']}s) | "
                f"opt={g1_stats.get('optimizer_name')} kl_ref={g1_stats.get('kl_ref_mode')} "
                f"steps={g1_stats.get('opt_steps')} active_groups={g1_stats.get('active_groups')} "
                f"dW={g1_lora.get('max_abs_weight_delta')} mean_kl_vs_ref={g1_stats.get('mean_kl_vs_ref')} "
                f"scale0_diff={g1_ls0.get('max_logit_diff')} ckpt_diff={g1_st.get('roundtrip_max_abs_diff')}",
                flush=True,
            )

            # 1e. Syntax 6/6 regression check after Gen 1 update
            gen1_syntax = _eval_syntax_6_with_adapter(
                model_name=model_name,
                adapter_dir=gen1_adapter_dir,
                executor=executor,
                batch_size=int(batch_size),
                seed=int(seed) + 402,
                label="pb_gen1_syntax6",
                vram_logs=vram_logs,
            )

            # 1f. Evaluate Phase B Gen 1 (4B LoRA + LILO concept_lib + Z3 Sketch CEGIS) on Train 8
            gen_fn_g1 = _make_sketch_generate_fn(
                model_name=model_name,
                adapter_dir=gen1_adapter_dir,
                batch_size=int(batch_size),
                max_new_tokens=budget.max_new_tokens,
                label_prefix="pb_gen1_train8_eval",
                vram_logs=vram_logs,
            )
            gen1_train_eval = solve_tasks_sketch_cegis(
                math_train_8,
                generate_fn=gen_fn_g1,
                judge=judge_z3,
                executor=executor,
                concept_lib_code=concept_lib_code,
                budget=budget,
                temperature=0.0,
                seed=int(seed) + 501,
                enable_z3_sketch=True,
                emitted_prompts_sink=emitted_prompts_phase_a_and_b,
            )
            step1_airgap_audit = airgap_step1.to_audit_dict()

        # Post-Step-1 zero-leak & VRAM hygiene audit (Hold-out NEVER touched!)
        leak_ok_s1, leaks_s1 = verify_zero_eval_leak(emitted_prompts_phase_a_and_b, list(math_split.holdout_tasks))
        eval_leak_zero_s1 = bool(leak_ok_s1 and len(leaks_s1) == 0)
        peak_proc_s1 = max((x["peak_torch_allocated_mb"] for x in vram_logs), default=0.0)
        peak_gpu_s1 = max((x["peak_nvidia_smi_mb"] for x in vram_logs), default=base_vram_mb)
        sub_deltas_s1 = [x["delta_mb"] for x in vram_logs]
        sub_delta_med_s1 = round(statistics.median(sub_deltas_s1), 1) if sub_deltas_s1 else 0.0
        ol_s1 = unload_all_ollama_models()
        py_gpu_s1, _ = count_python_gpu_compute_apps()

        step1_gate = evaluate_r2c_step1_failfast_gate(
            phase_a_solved=int(phase_a_res["train_solved_count"]),
            concept_lib_count=len(c_aud["kept_concepts"]),
            concept_duplicate_count=int(c_aud["duplicate_count"]),
            concept_train_regression=int(c_aud["train_regression_count"]),
            z3_sketch_restored_count=int(sketch_abs_res["restored_count"]),
            phase_b_train_solved=int(gen1_train_eval["solved_count"]),
            phase_b_concept_used_tasks=int(gen1_train_eval["concept_used_solved_count"]),
            grpo_active_groups=int(gen1_roll_stats.get("active_dapo_groups", 0)),
            grpo_azr_active_groups=int(gen1_roll_stats.get("azr_active_dapo_groups", 0)),
            concept_called_passed_rollouts=int(gen1_roll_stats.get("concept_called_passed_rollouts", 0)),
            azr_unseen_count=int(azr_gen1_stats.get("proposed_verified_count", 0)),
            azr_holdout_overlap=int(azr_gen1_stats.get("holdout_fingerprint_overlap", 0)),
            external_ai_calls_phase_b=int(step1_airgap_audit["external_ai_calls_phase_b"]),
            max_abs_weight_delta=float((gen1_grpo_rep.get("lora_info") or {}).get("max_abs_weight_delta", 0.0)),
            mean_kl_vs_ref=float((gen1_grpo_rep.get("grpo_stats") or {}).get("mean_kl_vs_ref", 0.0)),
            peak_proc_mb=peak_proc_s1,
            peak_gpu_mb=peak_gpu_s1,
            syntax_passed=int(gen1_syntax["passed_count"]),
            ckpt_exact=bool(
                (coldstart_sft_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
                and (gen1_grpo_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
            ),
            lora_scale0_diff=max(
                float((coldstart_sft_rep.get("lora_scale_zero_verification") or {}).get("max_logit_diff", -1.0)),
                float((gen1_grpo_rep.get("lora_scale_zero_verification") or {}).get("max_logit_diff", -1.0)),
            ),
            eval_leak_zero=eval_leak_zero_s1,
        )

        gen1_res = {
            "sketch_coldstart_sft": coldstart_sft_rep,
            "azr_stats": azr_gen1_stats,
            "rollout_stats": gen1_roll_stats,
            "grpo_training": gen1_grpo_rep,
            "syntax_6": gen1_syntax,
            "train_8_eval": gen1_train_eval,
            "airgap_audit": step1_airgap_audit,
            "elapsed_sec": round(time.perf_counter() - t_pb1, 2),
        }

        step1_report = {
            "phase": f"Phase_R2_Stage_R2_C_Step1_FailFast_Seed{seed}",
            "model_name": model_name,
            "quantize_4bit": True,
            "infer_batch_size": int(batch_size),
            "train_batch_size": 1,
            "seed": int(seed),
            "holdout_touched": False,
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
            "budget_contract": budget.to_dict(),
            "phase_a": phase_a_res,
            "phase_a_sketch_abstraction": sketch_abs_res,
            "phase_b_gen1": gen1_res,
            "eval_leak_audit": {
                "holdout_touched": False,
                "eval_leak_zero": eval_leak_zero_s1,
                "eval_leaks": leaks_s1,
                "prompts_audited": len(emitted_prompts_phase_a_and_b),
            },
            "vram_hygiene": {
                "baseline_nvidia_smi_mb": base_vram_mb,
                "peak_process_torch_allocated_mb": peak_proc_s1,
                "peak_nvidia_smi_mb": peak_gpu_s1,
                "subprocess_cuda_delta_median_mb": sub_delta_med_s1,
                "python_gpu_procs_after_exit": py_gpu_s1,
                "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
                "ollama_ps_final_mb": float(ol_s1.get("ollama_ps_vram_mb", -1.0)),
                "per_subprocess": list(vram_logs),
            },
            "step1_failfast_gate": step1_gate,
        }

        p_s1 = Path(out_step1)
        if not p_s1.is_absolute():
            p_s1 = REPO_ROOT / p_s1
        p_s1.parent.mkdir(parents=True, exist_ok=True)
        p_s1.write_text(json.dumps(step1_report, indent=2, ensure_ascii=False), encoding="utf-8")

        print(
            f"\n[Step 1 Fail-Fast Gate R2-C] PASS={step1_gate['step1_pass']} | "
            f"Cond1={step1_gate['cond1_phase_a_and_z3_sketch_restore']} | "
            f"Cond2={step1_gate['cond2_phase_b_cegis_train_concept_and_azr']} | "
            f"Cond3={step1_gate['cond3_weight_kl_vram_syntax_ckpt_leak']} | "
            f"Z3_Restored={sketch_abs_res['restored_count']}/8 | "
            f"PhaseB_Train8={gen1_train_eval['solved_count']}/8 (z3_filled={gen1_train_eval['z3_filled_solved_count']}, concept_used={gen1_train_eval['concept_used_solved_count']}) | "
            f"GRPO_Active={gen1_roll_stats['active_dapo_groups']} (azr={gen1_roll_stats['azr_active_dapo_groups']}) | "
            f"ConceptPassRollouts={gen1_roll_stats['concept_called_passed_rollouts']} | "
            f"mean_kl_vs_ref={gen1_grpo_rep['grpo_stats']['mean_kl_vs_ref']} | "
            f"Syn={gen1_syntax['passed_count']}/6 | PeakProc={peak_proc_s1:.1f} MiB | PeakGPU={peak_gpu_s1:.1f} MiB | "
            f"Elapsed={step1_report['elapsed_sec']}s",
            flush=True,
        )

    if step1_only or not step1_gate["step1_pass"]:
        if not step1_gate["step1_pass"]:
            print("STOPPING AT STEP 1 FAIL-FAST GATE (holdout_touched=False). Submitting to independent audit.", flush=True)
        return step1_report

    # ==========================================================================
    # STEP 2: Phase B Gen 2 + Control Distill + Sealed Hold-out 7 Arms + Gate 4
    # ==========================================================================
    print("\n=== STEP 1 PASSED -> PROCEEDING TO STEP 2 (Phase B Gen 2 + Sealed Hold-out 7 Arms + Gate 4) ===", flush=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    math_holdout_8 = list(math_split.holdout_tasks)
    lf_split = load_list_functions_primary_split(verify_manifest=True)
    arc_split = load_1d_arc_split(verify_manifest=True)

    t_pb2 = time.perf_counter()
    with AirGapGuard() as airgap_step2:
        # 2a. Post-airgap Gen 2 unseen AZR + on-policy Sketch-CEGIS GRPO (starting from Gen 1 LoRA)
        print("\n[Step 2 / Phase B Gen 2] External-cut AZR additional self-evolution (AirGapGuard ON)...", flush=True)
        azr_gen2_tasks, azr_gen2_stats = synthesize_phase_b_azr_tasks(
            train_tasks=math_train_8,
            verified_train_solutions=verified_train_solutions,
            concept_lib_code=concept_lib_code,
            executor=executor,
            seed=int(seed) + 202,
            max_tasks=10,
            holdout_fingerprints=holdout_fps,
        )
        gen2_rollout_tasks = list(math_train_8) + list(azr_gen2_tasks)
        gen_fn_g1_roll = _make_sketch_generate_fn(
            model_name=model_name,
            adapter_dir=gen1_adapter_dir,
            batch_size=int(batch_size),
            max_new_tokens=budget.max_new_tokens,
            label_prefix="pb_gen2_sketch_rollout",
            vram_logs=vram_logs,
        )
        gen2_groups, gen2_onpolicy_sft, gen2_roll_stats = collect_on_policy_sketch_grpo_groups(
            gen2_rollout_tasks,
            generate_fn=gen_fn_g1_roll,
            judge=judge_z3,
            executor=executor,
            concept_lib_code=concept_lib_code,
            group_size=4,
            temperature=0.7,
            seed=int(seed) + 601,
            budget=budget,
            enable_turn2_repair=True,
            emitted_prompts_sink=emitted_prompts_phase_a_and_b,
        )
        sketch_g2_anchors = build_sketch_coldstart_sft_pairs(
            math_train_8,
            sketch_abs_res["sketches_by_id"],
            concept_lib_code=concept_lib_code,
            syntax_sft_pairs=(),
        )
        gen2_sft_anchors = list(syntax_sft_pairs) + list(sketch_g2_anchors) + list(gen2_onpolicy_sft[:4])
        gen2_grpo_rep = train_grpo_in_subprocess(
            model_name,
            gen2_groups,
            gen2_sft_anchors,
            gen2_adapter_dir,
            init_adapter_dir=gen1_adapter_dir,
            rank=8,
            alpha=16.0,
            lr=1.5e-5,
            weight_decay=0.01,
            grpo_epochs=2,
            eps=0.2,
            beta_kl=0.10,
            lambda_sft=0.25,
            grad_accum=4,
            grad_clip_norm=0.5,
            max_seq_len=1024,
            seed=int(seed) + 701,
            system_prompt=SKETCH_SOLVER_SYSTEM_PROMPT,
            quantize_4bit=True,
            allow_off_policy=False,
            verify_roundtrip=True,
            use_paged_adamw_8bit=True,
            kl_ref_mode="init_adapter",
            timeout_sec=1800.0,
        )
        _record_subproc_vram(vram_logs, "pb_gen2_sketch_grpo_train", gen2_grpo_rep)
        print(
            f"    -> Gen 2 Sketch-GRPO DONE ({time.perf_counter()-t_pb2:.1f}s | TotalElapsed={time.perf_counter()-t_all:.1f}s | EstRem~20-30m) | "
            f"dW={gen2_grpo_rep['lora_info']['max_abs_weight_delta']} | "
            f"mean_kl_vs_ref={gen2_grpo_rep['grpo_stats']['mean_kl_vs_ref']} | "
            f"scale0_diff={gen2_grpo_rep['lora_scale_zero_verification']['max_logit_diff']} | "
            f"ckpt_diff={gen2_grpo_rep['safetensors_adapter']['roundtrip_max_abs_diff']}",
            flush=True,
        )

        # 2b. Simple Cold-Start SFT distillation control (`ablation_sft_distill_only`, empty concept_lib, NO RLVR)
        print("\n[Step 2 / Control] Training `ablation_sft_distill_only` LoRA (Cold-Start SFT only, empty concept_lib, AirGapGuard ON)...", flush=True)
        distill_pairs = build_coldstart_sft_pairs(
            math_train_8,
            verified_train_solutions,
            concept_lib_code="",
            syntax_sft_pairs=syntax_sft_pairs,
        )
        distill_sft_rep = train_lora_in_subprocess(
            model_name,
            distill_pairs,
            distill_adapter_dir,
            rank=8,
            alpha=16.0,
            lr=2.0e-4,
            weight_decay=0.01,
            steps=35,
            grad_accum=1,
            max_epochs=2.5,
            max_seq_len=768,
            seed=int(seed) + 801,
            verify_roundtrip=True,
            sample_prompt=None,
            system_prompt=SKETCH_SOLVER_SYSTEM_PROMPT,
            quantize_4bit=True,
            use_paged_adamw_8bit=True,
            timeout_sec=1200.0,
        )
        _record_subproc_vram(vram_logs, "ablation_sft_distill_train", distill_sft_rep)
        print(
            f"    -> Control SFT Distill DONE ({distill_sft_rep['elapsed_sec']}s) | "
            f"ckpt_exact={distill_sft_rep['safetensors_adapter']['roundtrip_exact']}",
            flush=True,
        )

        # 2c. Sealed Hold-out 8 (Tier 2/3, real Z3) — 6 Local Arms strictly inside AirGapGuard
        print("\n[Step 2 / Hold-out 8] Evaluating 6 Local Arms strictly inside AirGapGuard...", flush=True)
        t_eval = time.perf_counter()

        def _local_gen_for_adapter(
            ad_dir: str | None, prompts: list[str], temps: list[float], sd: int
        ) -> dict[str, Any]:
            lbl = Path(ad_dir).name if ad_dir else "frozen_theta0"
            rep = generate_with_local_model_in_subprocess(
                model_name,
                prompts,
                adapter_dir=ad_dir,
                temperatures=temps,
                max_new_tokens=budget.max_new_tokens,
                batch_size=int(batch_size),
                seed=int(sd),
                system_prompt=SKETCH_SOLVER_SYSTEM_PROMPT,
                quantize_4bit=True,
                stop_on_closed_fence=True,
                timeout_sec=1800.0,
            )
            _record_subproc_vram(vram_logs, f"holdout_{lbl}", rep)
            return rep

        seven_arms = evaluate_fair_seven_arms_r2c(
            math_holdout_8,
            concept_lib_code=concept_lib_code,
            judge=judge_z3,
            executor=executor,
            local_generate_for_adapter=_local_gen_for_adapter,
            external_1shot_fn=None,
            final_adapter_dir=gen2_adapter_dir,
            distill_adapter_dir=distill_adapter_dir,
            budget=budget,
            seed=int(seed) + 900,
            run_local_arms=True,
            run_external_ref=False,
        )
        print(
            f"    -> 6 Local Hold-out Arms DONE ({time.perf_counter()-t_eval:.1f}s | TotalElapsed={time.perf_counter()-t_all:.1f}s | EstRem~10-15m) | "
            f"G0={seven_arms['G_0_local']['solved_count']}/8, "
            f"G_local_final={seven_arms['G_local_final']['solved_count']}/8 (T3={seven_arms['G_local_final']['tier3_solved_count']}/4), "
            f"sft_distill={seven_arms['ablation_sft_distill_only']['solved_count']}/8, "
            f"no_concept={seven_arms['ablation_no_concept_lib']['solved_count']}/8, "
            f"no_weight={seven_arms['ablation_no_weight_update']['solved_count']}/8, "
            f"no_llm={seven_arms['no_llm_pure_search']['solved_count']}/8",
            flush=True,
        )

        # 2d. Gate 4: Syntax 6/6 + External Transfer (`list_functions` Hold-out 64 & `1D-ARC` Hold-out 54)
        print("\n[Step 2 / Gate 4] Evaluating Syntax 6/6 + External Transfer (`list_functions` 64 & `1D-ARC` 54)...", flush=True)
        g4_syn_res = _eval_syntax_6_with_adapter(
            model_name=model_name,
            adapter_dir=gen2_adapter_dir,
            executor=executor,
            batch_size=int(batch_size),
            seed=int(seed) + 1001,
            label="gate4_syntax6_final",
            vram_logs=vram_logs,
        )
        g4_lf_g0 = _evaluate_external_benchmark_1shot(
            list(lf_split.holdout_tasks),
            model_name=model_name,
            adapter_dir=None,
            judge_no_z3=judge_no_z3,
            batch_size=int(batch_size),
            max_new_tokens=512,
            seed=int(seed) + 1100,
            label="gate4_lf_g0",
            vram_logs=vram_logs,
        )
        g4_lf_final = _evaluate_external_benchmark_1shot(
            list(lf_split.holdout_tasks),
            model_name=model_name,
            adapter_dir=gen2_adapter_dir,
            judge_no_z3=judge_no_z3,
            batch_size=int(batch_size),
            max_new_tokens=512,
            seed=int(seed) + 1101,
            label="gate4_lf_final",
            vram_logs=vram_logs,
        )
        g4_arc_g0 = _evaluate_external_benchmark_1shot(
            list(arc_split.holdout_tasks),
            model_name=model_name,
            adapter_dir=None,
            judge_no_z3=judge_no_z3,
            batch_size=int(batch_size),
            max_new_tokens=512,
            seed=int(seed) + 1200,
            label="gate4_arc_g0",
            vram_logs=vram_logs,
        )
        g4_arc_final = _evaluate_external_benchmark_1shot(
            list(arc_split.holdout_tasks),
            model_name=model_name,
            adapter_dir=gen2_adapter_dir,
            judge_no_z3=judge_no_z3,
            batch_size=int(batch_size),
            max_new_tokens=512,
            seed=int(seed) + 1201,
            label="gate4_arc_final",
            vram_logs=vram_logs,
        )
        step2_airgap_audit = airgap_step2.to_audit_dict()

    # 2e. Pure Reference Arm `agy_1shot_ref` (OUTSIDE Phase B AirGapGuard, never fed back)
    print("\n[Step 2 / Reference Arm] Running `agy_1shot_ref` on Hold-out 8 (pure eval only, outside Phase B)...", flush=True)
    agy_ref_client = ExternalAgyClient(model=agy_model, timeout_sec=150.0)
    ref_arm = evaluate_fair_seven_arms_r2c(
        math_holdout_8,
        concept_lib_code="",
        judge=judge_z3,
        executor=executor,
        local_generate_for_adapter=lambda *_: {"outputs": []},
        external_1shot_fn=agy_ref_client.generate,
        final_adapter_dir=None,
        distill_adapter_dir=None,
        budget=budget,
        seed=int(seed) + 1300,
        run_local_arms=False,
        run_external_ref=True,
    )
    seven_arms["agy_1shot_ref"] = ref_arm["agy_1shot_ref"]
    print(
        f"    -> agy_1shot_ref DONE | solved={seven_arms['agy_1shot_ref']['solved_count']}/8 "
        f"({seven_arms['agy_1shot_ref']['solved_ids']})",
        flush=True,
    )

    # Final Gate 0–4 Audit
    leak_ok_all, leaks_all = verify_zero_eval_leak(emitted_prompts_phase_a_and_b, math_holdout_8)
    eval_leak_zero_all = bool(leak_ok_all and len(leaks_all) == 0)
    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()
    guard.assert_integrity()

    peak_proc_all = max((x["peak_torch_allocated_mb"] for x in vram_logs), default=0.0)
    peak_gpu_all = max((x["peak_nvidia_smi_mb"] for x in vram_logs), default=base_vram_mb)
    sub_deltas_all = [x["delta_mb"] for x in vram_logs]
    sub_delta_med_all = round(statistics.median(sub_deltas_all), 1) if sub_deltas_all else 0.0

    lf_delta_pt = round(g4_lf_final["pass_rate_pct"] - g4_lf_g0["pass_rate_pct"], 2)
    arc_delta_pt = round(g4_arc_final["pass_rate_pct"] - g4_arc_g0["pass_rate_pct"], 2)

    c_aud_final = phase_a_res["concept_lib_audit"]
    ext_calls_pb = int(gen1_res["airgap_audit"]["external_ai_calls_phase_b"]) + int(
        step2_airgap_audit["external_ai_calls_phase_b"]
    )
    azr_overlap_total = int(gen1_res["azr_stats"]["holdout_fingerprint_overlap"]) + int(
        azr_gen2_stats["holdout_fingerprint_overlap"]
    )
    ckpt_exact_all = bool(
        (coldstart_sft_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
        and (gen1_grpo_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
        and (gen2_grpo_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
        and (distill_sft_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
    )
    max_dw_pb = max(
        float((gen1_grpo_rep.get("lora_info") or {}).get("max_abs_weight_delta", 0.0)),
        float((gen2_grpo_rep.get("lora_info") or {}).get("max_abs_weight_delta", 0.0)),
    )

    gate0_checks = {
        "rsi_core_purity_ok": purity_ok,
        "constitution_integrity_ok": True,
        "eval_leak_zero": eval_leak_zero_all,
        "azr_holdout_overlap_zero": azr_overlap_total == 0,
        "external_ai_calls_phase_b_zero": ext_calls_pb == 0,
        "ckpt_exact_all": ckpt_exact_all,
        "peak_process_vram_le_5632": peak_proc_all <= 5632.0,
        "peak_gpu_total_le_9216": peak_gpu_all <= 9216.0,
        "python_gpu_procs_zero": py_gpu_cnt == 0,
        "subproc_cuda_delta_median_le_32": sub_delta_med_all <= 32.0,
        "ollama_ps_zero": float(ol_end.get("ollama_ps_vram_mb", -1.0)) == 0.0,
    }
    gates_report = evaluate_stage_r2b_1_gates(
        gate0_checks=gate0_checks,
        concept_lib_count=len(c_aud_final["kept_concepts"]),
        concept_duplicate_count=int(c_aud_final["duplicate_count"]),
        concept_train_regression=int(c_aud_final["train_regression_count"]),
        max_abs_weight_delta_phase_b=max_dw_pb,
        concept_non_none_observed=(
            int(gen1_train_eval["concept_used_solved_count"]) > 0
            or int(seven_arms["G_local_final"]["concept_used_solved_count"]) > 0
        ),
        seven_arms=seven_arms,
        gate4_syntax_passed=int(g4_syn_res["passed_count"]),
        gate4_lf_delta_pt=lf_delta_pt,
        gate4_arc_delta_pt=arc_delta_pt,
    )

    final_report = {
        "phase": f"Phase_R2_Stage_R2_C_Sketch_CEGIS_Seed{seed}",
        "model_name": model_name,
        "quantize_4bit": True,
        "infer_batch_size": int(batch_size),
        "train_batch_size": 1,
        "seed": int(seed),
        "holdout_touched": True,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "budget_contract": budget.to_dict(),
        "step1_failfast_gate": step1_gate,
        "phase_a": phase_a_res,
        "phase_a_sketch_abstraction": sketch_abs_res,
        "phase_b_gen1": gen1_res,
        "phase_b_gen2": {
            "azr_stats": azr_gen2_stats,
            "rollout_stats": gen2_roll_stats,
            "grpo_training": gen2_grpo_rep,
            "airgap_audit": step2_airgap_audit,
        },
        "ablation_sft_distill_only_training": distill_sft_rep,
        "sealed_holdout_8_seven_arms": seven_arms,
        "gate4_transfer_and_non_forgetting": {
            "syntax_6_final": g4_syn_res,
            "list_functions_holdout_64": {
                "G_0_local": g4_lf_g0,
                "G_local_final": g4_lf_final,
                "delta_pt": lf_delta_pt,
            },
            "1d_arc_holdout_54": {
                "G_0_local": g4_arc_g0,
                "G_local_final": g4_arc_final,
                "delta_pt": arc_delta_pt,
            },
        },
        "eval_leak_audit": {
            "eval_leak_zero": eval_leak_zero_all,
            "eval_leaks": leaks_all,
            "prompts_audited": len(emitted_prompts_phase_a_and_b),
            "azr_holdout_overlap_total": azr_overlap_total,
            "external_ai_calls_phase_b": ext_calls_pb,
        },
        "vram_hygiene": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "peak_process_torch_allocated_mb": peak_proc_all,
            "peak_nvidia_smi_mb": peak_gpu_all,
            "subprocess_cuda_delta_median_mb": sub_delta_med_all,
            "python_gpu_procs_after_exit": py_gpu_cnt,
            "python_gpu_proc_lines": py_gpu_lines,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
            "per_subprocess": vram_logs,
        },
        "rfc_4_3_gates": gates_report,
    }

    p_s2 = Path(out_step2)
    if not p_s2.is_absolute():
        p_s2 = REPO_ROOT / p_s2
    p_s2.parent.mkdir(parents=True, exist_ok=True)
    p_s2.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nStage R2-C Verdict={gates_report['verdict']} | "
        f"Gate0={gates_report['gate0_pass']} Gate1={gates_report['gate1_pass']} "
        f"Gate2_3={gates_report['gate2_3_pass']} Gate4={gates_report['gate4_pass']} | "
        f"Elapsed={final_report['elapsed_sec']}s",
        flush=True,
    )
    return final_report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-C Sketch-CEGIS Independence Runner")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--agy-model", type=str, default="")
    ap.add_argument("--step1-only", action="store_true")
    ap.add_argument("--resume-step1", type=str, default="")
    ap.add_argument(
        "--reuse-phase-a-from",
        type=str,
        default="sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json",
    )
    ap.add_argument("--out-step1", type=str, default="sandbox_outputs/rsi_r2c/stage_r2c_step1_profile_seed0.json")
    ap.add_argument("--out-step2", type=str, default="sandbox_outputs/rsi_r2c/stage_r2c_sketch_cegis_seed0.json")
    args = ap.parse_args()
    run_stage_r2c(
        model_name=args.model,
        seed=args.seed,
        batch_size=args.batch_size,
        agy_model=args.agy_model,
        step1_only=bool(args.step1_only),
        resume_step1_path=args.resume_step1,
        reuse_phase_a_from=args.reuse_phase_a_from,
        out_step1=args.out_step1,
        out_step2=args.out_step2,
    )


if __name__ == "__main__":
    main()
