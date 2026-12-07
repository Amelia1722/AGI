"""NEURO-RSI Phase R2 Stage R2-F Step 1 — 2-Generation Local Self-Evolution Pre-Profile Runner.

Implements RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md §3 & §4.2:
- 100% local RTX 3080 (`Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4 + `StaticCache` + PureTorchLoRALinear
  rank=8/alpha=16.0 + `PagedAdamW8bit`), ZERO external AI (`AirGapGuard` ON, `HF_HUB_OFFLINE=1`,
  `external_ai_calls == 0`), ZERO Ollama, ZERO Colab.
- Train 16 + domain-agnostic AZR synthetic curriculum ONLY (`holdout_touched == False`, `EvalLeak == 0`).
  Sealed Hold-out 24 is NEVER evaluated (used read-only solely for `verify_zero_spec_eval_leak`).
- Gen 1: Reuses SHA-256-verified Step 0 `G_0` solutions (`--reuse-step0-from`) or runs `G_0`, extracts
  non-trivial AutoDoc `concept_lib` helpers (`ast_nodes >= 15`, no builtin alias, zero duplicates,
  `train_regression == 0`), refactors callers, and synthesizes OS-isolated verified 2-stage AZR tasks.
- 2-Stage 100% Self-Generated Weight Update:
  1. Cold-Start SFT on refactored Train solutions + Cold-Start AZR trajectories + Syntax 6 anchors.
  2. On-Policy VeRPO dense-reward GRPO (`kl_ref_mode="init_adapter"`, `allow_off_policy=False`,
     `mean_kl_vs_ref <= 0.50`, `lora_scale=0.0` diff `== 0.0`, `CkptExact == True`).
- Gen 2: Re-evaluates evolved `G_local_step1` on Train 16 under identical `SpecBudgetContract` (2-turn
  visible-only execution falsification), evaluates Syntax 6/6, promotes newly solved Train tasks into
  `concept_lib` with `train_regression == 0`, audits real non-`None` `reuse >= 2`, and STOPS at Step 1
  completion for independent audit (NEVER proceeds to Step 2 / Hold-out 24).

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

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

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from envs.compositional_spec_arena import (
    CompositionalSpecJudge,
    load_compositional_spec_arena,
    verify_zero_spec_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_candidate_ast, audit_rsi_core_purity
from rsi.grpo_trainer import train_grpo_in_subprocess
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
    unload_all_ollama_models,
)
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi.r2f_comp_spec_engine import (
    SPEC_SOLVER_SYSTEM_PROMPT,
    SpecBudgetContract,
    build_gen1_concept_lib_and_refactor,
    build_r2f_coldstart_sft_pairs,
    collect_r2f_verpo_grpo_groups,
    compute_concept_reuse_audit,
    evaluate_r2f_step1_gate,
    generate_azr_compositional_tasks,
    run_spec_two_turn_eval,
)
from rsi.soar_engine import SYNTAX_REGRESSION_TASKS, _SYNTAX_REG_WORKER, build_default_syntax_anchors
from rsi_r2b_0_qwen3_smoke import _record_subproc_vram, count_python_gpu_compute_apps

DEFAULT_LOCAL_MODEL: str = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_STEP0_PATH: str = "sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json"
DEFAULT_EXPECTED_STEP0_SHA12: str = "dfec201ad1af"

CONCISE_SYNTAX_SYSTEM_PROMPT: str = (
    "You are a precise Python engineer. "
    "Output exactly one compact ```python ... ``` block defining `def solve(x):` with no docstrings or extra prose."
)


def _sha256_file_12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _build_syntax_anchor_sft_pairs() -> list[dict[str, str]]:
    anchors = build_default_syntax_anchors()
    pairs: list[dict[str, str]] = []
    for a in anchors:
        ex_lines = [f"  Example {i + 1}: solve({json.dumps(inp)}) == {json.dumps(out)}" for i, (inp, out) in enumerate(a.train_examples)]
        pr = "\n".join(
            [
                f"Implement pure Python function `def solve(x):` matching signature `{a.input_schema}`.",
                "",
                "Visible examples:",
                *ex_lines,
                "",
                "Output ONLY one clean ```python ... ``` block defining `def solve(x):`.",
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
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    gen_rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=adapter_dir,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=512,
        batch_size=int(batch_size),
        seed=int(seed),
        system_prompt=CONCISE_SYNTAX_SYSTEM_PROMPT,
        quantize_4bit=True,
        stop_on_closed_fence=True,
        require_after_think=False,
        max_thinking_tokens=None,
        timeout_sec=600.0,
    )
    _record_subproc_vram(vram_logs, label, gen_rep)
    raws = list(gen_rep.get("outputs") or [""] * len(prompts))
    toks = list(gen_rep.get("output_token_counts") or [])

    passed_ids: list[str] = []
    details: dict[str, str] = {}
    for task_spec, raw in zip(SYNTAX_REGRESSION_TASKS, raws):
        tid = str(task_spec["task_id"])
        code = extract_code_after_think(raw, prefer_solve=True)
        if not code:
            details[tid] = "NO_CODE_EXTRACTED"
            continue
        ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            details[tid] = f"AST_SHIELD:{r_ast}"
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
        if res.ok and isinstance(res.parsed_json, dict) and bool(res.parsed_json.get("ok", False)):
            passed_ids.append(tid)
            details[tid] = "PASS"
        else:
            err = (res.parsed_json or {}).get("error") if isinstance(res.parsed_json, dict) else (res.stderr or "exec_error")
            details[tid] = f"FAIL:{err}"

    return {
        "passed_count": len(passed_ids),
        "total_count": len(SYNTAX_REGRESSION_TASKS),
        "pass_rate": round(len(passed_ids) / max(1, len(SYNTAX_REGRESSION_TASKS)), 4),
        "passed_ids": passed_ids,
        "details": details,
        "output_token_counts": toks,
        "tokens_per_sec": gen_rep.get("tokens_per_sec"),
        "elapsed_sec": gen_rep.get("elapsed_sec"),
    }


def _make_local_gen_fn(
    *,
    model_name: str,
    adapter_dir: str | Path | None,
    batch_size: int,
    max_new_tokens: int,
    label_prefix: str,
    vram_logs: list[dict[str, Any]],
):
    call_n = [0]

    def _gen(prompts: list[str], temps: list[float], call_seed: int) -> dict[str, Any]:
        call_n[0] += 1
        rep = generate_with_local_model_in_subprocess(
            model_name,
            prompts,
            adapter_dir=adapter_dir,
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
        _record_subproc_vram(vram_logs, f"{label_prefix}_{call_n[0]}", rep)
        return rep

    return _gen


def run_stage_r2f_step1_profile(
    *,
    model_name: str = DEFAULT_LOCAL_MODEL,
    reuse_step0_from: str = DEFAULT_STEP0_PATH,
    expected_step0_sha12: str = DEFAULT_EXPECTED_STEP0_SHA12,
    seed: int = 0,
    batch_size: int = 4,
    max_new_tokens: int = 768,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.4,
    grpo_group_size: int = 4,
    grpo_temperature: float = 0.8,
    out_path: str = "sandbox_outputs/rsi_r2f/stage_r2f_1_step1_profile_seed0.json",
    adapter_dir: str = "sandbox_outputs/rsi_r2f/r2f_step1_seed0_adapter",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    print(
        f"=== NEURO-RSI Phase R2 Stage R2-F STEP 1 PRE-PROFILE (2-Gen Local Self-Evolution, Train 16 + AZR ONLY, Hold-out SEALED) | "
        f"model={model_name} | bs={batch_size} | max_new={max_new_tokens} | G={grpo_group_size} | seed={seed} ===",
        flush=True,
    )

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    # Load and cryptographically verify frozen 40-task manifest (Hold-out 24 NEVER evaluated!)
    split = load_compositional_spec_arena()
    train_16 = list(split.train_tasks)
    holdout_24 = list(split.holdout_tasks)
    assert len(train_16) == 16 and len(holdout_24) == 24

    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()
    vram_logs: list[dict[str, Any]] = []
    emitted_prompts: list[str] = []

    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    budget = SpecBudgetContract(
        max_turns=2,
        max_new_tokens=int(max_new_tokens),
        sandbox_timeout_sec=3.0,
        sandbox_max_memory_mb=512,
        enable_z3=True,
    )

    p_adapter_final = Path(adapter_dir)
    if not p_adapter_final.is_absolute():
        p_adapter_final = REPO_ROOT / p_adapter_final
    p_adapter_coldstart = p_adapter_final.parent / f"{p_adapter_final.name}_coldstart"
    p_adapter_final.mkdir(parents=True, exist_ok=True)
    p_adapter_coldstart.mkdir(parents=True, exist_ok=True)

    # Lock offline HF cache + physical AirGapGuard ON across entire Step 1
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    syntax_sft_pairs = _build_syntax_anchor_sft_pairs()

    with AirGapGuard() as airgap:
        # ------------------------------------------------------------------
        # Stage 1 / Gen 1: Load/Verify G_0 solutions -> Extract AutoDoc concept_lib + Refactor + AZR Synthesis
        # ------------------------------------------------------------------
        print("\n[Step 1 / 1] Gen 1: Loading Step 0 G_0 solutions, extracting AutoDoc concept_lib & synthesizing AZR tasks...", flush=True)
        step0_meta: dict[str, Any] = {"reused": False, "path": "", "sha256_12": ""}
        if reuse_step0_from and str(reuse_step0_from).strip():
            p_s0 = Path(reuse_step0_from)
            if not p_s0.is_absolute():
                p_s0 = REPO_ROOT / p_s0
            if not p_s0.is_file():
                raise FileNotFoundError(f"Step 0 report not found: {p_s0}")
            actual_sha12 = _sha256_file_12(p_s0)
            if expected_step0_sha12 and p_s0.name == Path(DEFAULT_STEP0_PATH).name and actual_sha12 != expected_step0_sha12:
                raise ValueError(
                    f"STEP0_SHA256_MISMATCH: expected={expected_step0_sha12} actual={actual_sha12}"
                )
            s0_data = json.loads(p_s0.read_text(encoding="utf-8"))
            g0_cal = s0_data["g0_train16_calibration"]
            g0_solved_code_map = dict(g0_cal.get("solved_code_map") or {})
            g0_train16_solved = int(g0_cal.get("solved_count", len(g0_solved_code_map)))
            g0_solved_ids = list(g0_cal.get("solved_ids") or sorted(g0_solved_code_map.keys()))
            step0_meta = {
                "reused": True,
                "path": str(p_s0),
                "sha256_12": actual_sha12,
                "g0_train16_solved": g0_train16_solved,
                "g0_solved_ids": g0_solved_ids,
            }
        else:
            gen_fn_g0 = _make_local_gen_fn(
                model_name=model_name,
                adapter_dir=None,
                batch_size=int(batch_size),
                max_new_tokens=int(max_new_tokens),
                label_prefix="step1_r2f_g0_fresh",
                vram_logs=vram_logs,
            )
            g0_fresh = run_spec_two_turn_eval(
                train_16,
                generate_fn=gen_fn_g0,
                judge=judge,
                concept_lib_code="",
                turn1_temperature=float(turn1_temperature),
                turn2_temperature=float(turn2_temperature),
                seed=int(seed),
                budget=budget,
                emitted_prompts_sink=emitted_prompts,
            )
            g0_solved_code_map = dict(g0_fresh["solved_code_map"])
            g0_train16_solved = int(g0_fresh["solved_count"])
            g0_solved_ids = list(g0_fresh["solved_ids"])
            step0_meta = {
                "reused": False,
                "path": "",
                "sha256_12": "",
                "g0_train16_solved": g0_train16_solved,
                "g0_solved_ids": g0_solved_ids,
            }

        gen1_concept = build_gen1_concept_lib_and_refactor(
            train_16,
            g0_solved_code_map,
            judge=judge,
            budget=budget,
            min_ast_nodes=15,
            max_new_concepts=12,
            max_promote_elapsed_ms=1500.0,
        )
        concept_lib_code = str(gen1_concept["concept_lib_code"])
        source_to_helper_map = dict(gen1_concept["source_to_helper_map"])
        refactored_code_map = dict(gen1_concept["refactored_code_map"])
        slow_excluded_ids = set(gen1_concept.get("slow_verified_excluded_ids") or [])

        azr_res = generate_azr_compositional_tasks(
            train_16,
            source_to_helper_map,
            concept_lib_code,
            judge=judge,
            executor=executor,
            holdout_tasks=holdout_24,
            leak_check_fn=verify_zero_spec_eval_leak,
            seed=int(seed) + 101,
            max_tasks=10,
            budget=budget,
        )
        azr_all_tasks = list(azr_res["tasks"])
        # Partition AZR tasks strictly: first half for Cold-Start SFT, remaining unseen tasks (including unseen batch_map template) for GRPO rollouts
        n_azr_sft = min(5, max(2, len(azr_all_tasks) // 2))
        azr_sft_tasks = azr_all_tasks[:n_azr_sft]
        azr_unseen_tasks = azr_all_tasks[n_azr_sft : n_azr_sft + 4]

        print(
            f"    -> Gen 1 Concept & AZR DONE (TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~17-20m) | "
            f"G_0={g0_train16_solved}/16 | Promoted={gen1_concept['promoted_count']} ({gen1_concept['promoted_names']}) | "
            f"SlowExcluded={sorted(slow_excluded_ids)} | TrainReg={gen1_concept['train_regression_count']} | "
            f"AZR={len(azr_all_tasks)} (sft={len(azr_sft_tasks)}, unseen_grpo={len(azr_unseen_tasks)}, leak={azr_res['stats']['eval_leak_count']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 2A: Cold-Start SFT (balanced mix: refactored concept callers + full implementations + AZR + Syntax 6)
        # ------------------------------------------------------------------
        print(
            "\n[Step 1 / 2] Stage 2A: Cold-Start SFT (LoRA rank=8/alpha=16.0, PagedAdamW8bit, lr=6e-5, max_epochs=1.5)...",
            flush=True,
        )
        # Keep Tier-0 refactored callers + Tier-1 original verified implementations so the model preserves full-algorithm synthesis
        balanced_train_code_map: dict[str, str] = {}
        for t in train_16:
            tid = t.view.task_id
            if tid not in refactored_code_map:
                continue
            if int(t.view.tier) == 0:
                balanced_train_code_map[tid] = refactored_code_map[tid]
            else:
                balanced_train_code_map[tid] = g0_solved_code_map.get(tid, refactored_code_map[tid])

        coldstart_pairs = build_r2f_coldstart_sft_pairs(
            train_16,
            balanced_train_code_map,
            azr_sft_tasks,
            concept_lib_code=concept_lib_code,
            syntax_sft_pairs=syntax_sft_pairs,
        )
        emitted_prompts.extend(p["prompt"] for p in coldstart_pairs)

        coldstart_sft_rep = train_lora_in_subprocess(
            model_name,
            coldstart_pairs,
            p_adapter_coldstart,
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
        _record_subproc_vram(vram_logs, "step1_r2f_coldstart_sft", coldstart_sft_rep)
        cs_tr = coldstart_sft_rep.get("training") or {}
        print(
            f"    -> Cold-Start SFT DONE ({coldstart_sft_rep['elapsed_sec']}s | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~16-20m) | "
            f"pairs={len(coldstart_pairs)} opt={cs_tr.get('optimizer_name')} "
            f"steps={cs_tr.get('effective_steps')} epochs={cs_tr.get('approx_epochs')} | "
            f"scale0_diff={coldstart_sft_rep['lora_scale_zero_verification']['max_logit_diff']} | "
            f"ckpt_diff={coldstart_sft_rep['safetensors_adapter']['roundtrip_max_abs_diff']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 2B: On-Policy VeRPO Dense-Reward GRPO (`kl_ref_mode="init_adapter"`)
        # ------------------------------------------------------------------
        # Target unsolved Train tasks + latency-unstable boundary tasks (so model can discover fast concept_lib solutions)
        target_train_tasks = [
            t for t in train_16 if (t.view.task_id not in set(g0_solved_ids)) or (t.view.task_id in slow_excluded_ids)
        ]
        grpo_rollout_tasks = list(target_train_tasks) + list(azr_unseen_tasks)
        print(
            f"\n[Step 1 / 3] Stage 2B: On-Policy VeRPO GRPO Rollouts "
            f"({len(target_train_tasks)} target Train + {len(azr_unseen_tasks)} unseen AZR = {len(grpo_rollout_tasks)} tasks x G={grpo_group_size})...",
            flush=True,
        )
        gen_fn_cs = _make_local_gen_fn(
            model_name=model_name,
            adapter_dir=p_adapter_coldstart,
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            label_prefix="step1_r2f_grpo_rollout",
            vram_logs=vram_logs,
        )
        grpo_groups, onpolicy_sft_pairs, rollout_stats = collect_r2f_verpo_grpo_groups(
            grpo_rollout_tasks,
            generate_fn=gen_fn_cs,
            judge=judge,
            concept_lib_code=concept_lib_code,
            group_size=int(grpo_group_size),
            temperature=float(grpo_temperature),
            seed=int(seed) + 201,
            budget=budget,
            emitted_prompts_sink=emitted_prompts,
        )
        print(
            f"    -> VeRPO Rollouts DONE ({rollout_stats['elapsed_sec']}s | tok/s={rollout_stats['tokens_per_sec']} | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~7-9m) | "
            f"active_groups={rollout_stats['active_groups']}/{rollout_stats['total_groups']} "
            f"(azr={rollout_stats['azr_active_groups']}) | "
            f"passed={rollout_stats['passed_rollouts']}/{rollout_stats['total_rollouts']} "
            f"(azr_pass={rollout_stats['azr_passed_rollouts']}, concept_called_pass={rollout_stats['concept_called_passed_rollouts']})",
            flush=True,
        )

        # Auxiliary SFT anchors during GRPO (100% self-generated: syntax 6 + on-policy passed + balanced Tier0/Tier1 Train solutions)
        all_bal_train_sft = build_r2f_coldstart_sft_pairs(
            train_16,
            balanced_train_code_map,
            [],
            concept_lib_code=concept_lib_code,
            syntax_sft_pairs=[],
        )
        ref_train_sft_subset = all_bal_train_sft[:4] + all_bal_train_sft[-2:]
        grpo_aux_sft = list(syntax_sft_pairs) + list(onpolicy_sft_pairs[:10]) + list(ref_train_sft_subset)

        print(
            "\n[Step 1 / 4] Stage 2B: VeRPO GRPO Weight Update (`kl_ref_mode=init_adapter`, `lr=1.5e-5`, `beta_kl=0.10`, `grad_clip=0.5`, `PagedAdamW8bit`)...",
            flush=True,
        )
        grpo_train_rep = train_grpo_in_subprocess(
            model_name,
            grpo_groups,
            grpo_aux_sft,
            p_adapter_final,
            init_adapter_dir=p_adapter_coldstart,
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
        _record_subproc_vram(vram_logs, "step1_r2f_grpo_train", grpo_train_rep)
        g_st = grpo_train_rep.get("grpo_stats") or {}
        g_lo = grpo_train_rep.get("lora_info") or {}
        g_sf = grpo_train_rep.get("safetensors_adapter") or {}
        g_ls = grpo_train_rep.get("lora_scale_zero_verification") or {}
        print(
            f"    -> VeRPO GRPO Train DONE ({grpo_train_rep['elapsed_sec']}s | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~5-6m) | "
            f"opt={g_st.get('optimizer_name')} steps={g_st.get('opt_steps')} active_groups={g_st.get('active_groups')} | "
            f"kl_mode={g_st.get('kl_ref_mode')} mean_kl_vs_ref={g_st.get('mean_kl_vs_ref')} dW={g_lo.get('max_abs_weight_delta')} | "
            f"scale0_diff={g_ls.get('max_logit_diff')} ckpt_diff={g_sf.get('roundtrip_max_abs_diff')}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Gen 2: Syntax 6/6 + Train 16 Re-evaluation (identical SpecBudgetContract) + Unseen AZR Reuse Eval + Compound Promotion
        # ------------------------------------------------------------------
        print(
            "\n[Step 1 / 5] Gen 2: Evaluating evolved G_local_step1 on Syntax 6/6 and Train 16 (2-turn execution falsification)...",
            flush=True,
        )
        gen2_syntax = _eval_syntax_6_with_adapter(
            model_name=model_name,
            adapter_dir=p_adapter_final,
            executor=executor,
            batch_size=int(batch_size),
            seed=int(seed) + 402,
            label="step1_r2f_gen2_syntax6",
            vram_logs=vram_logs,
        )

        gen_fn_g2 = _make_local_gen_fn(
            model_name=model_name,
            adapter_dir=p_adapter_final,
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            label_prefix="step1_r2f_gen2_train16",
            vram_logs=vram_logs,
        )
        gen2_train16 = run_spec_two_turn_eval(
            train_16,
            generate_fn=gen_fn_g2,
            judge=judge,
            concept_lib_code=concept_lib_code,
            turn1_temperature=float(turn1_temperature),
            turn2_temperature=float(turn2_temperature),
            seed=int(seed) + 501,
            budget=budget,
            emitted_prompts_sink=emitted_prompts,
        )

        # Also evaluate evolved G_local_step1 on the unseen AZR compositional tasks to prove real model-driven cross-task reuse
        gen2_azr_eval: dict[str, Any] = {"total_count": 0, "solved_count": 0, "per_task": []}
        if azr_unseen_tasks:
            gen_fn_g2_azr = _make_local_gen_fn(
                model_name=model_name,
                adapter_dir=p_adapter_final,
                batch_size=int(batch_size),
                max_new_tokens=int(max_new_tokens),
                label_prefix="step1_r2f_gen2_azr_eval",
                vram_logs=vram_logs,
            )
            gen2_azr_eval = run_spec_two_turn_eval(
                azr_unseen_tasks,
                generate_fn=gen_fn_g2_azr,
                judge=judge,
                concept_lib_code=concept_lib_code,
                turn1_temperature=0.0,
                turn2_temperature=0.3,
                seed=int(seed) + 601,
                budget=budget,
                emitted_prompts_sink=emitted_prompts,
            )

        # Gen 2 compound promotion of any newly solved Train tasks (verifying zero regression across ALL solved Train tasks)
        merged_solved_map = dict(refactored_code_map)
        for tid, code in (gen2_train16.get("solved_code_map") or {}).items():
            if tid not in merged_solved_map:
                merged_solved_map[tid] = code
        gen2_concept = build_gen1_concept_lib_and_refactor(
            train_16,
            merged_solved_map,
            judge=judge,
            existing_concept_lib_code=concept_lib_code,
            existing_source_to_helper_map=source_to_helper_map,
            budget=budget,
            min_ast_nodes=15,
            max_new_concepts=4,
        )
        final_concept_lib_code = str(gen2_concept["concept_lib_code"])

        # Build strict non-None cross-task reuse trace map:
        #   (a) model_only_traces: tasks solved strictly by `G_local_step1` (Gen 2 Train 16 + Gen 2 Unseen AZR + on-policy GRPO passed AZR)
        #   (b) verified_all_traces: model_only_traces + Gen 1 refactored Train tasks + verified AZR compositional tasks
        model_task_calls: dict[str, list[str]] = {}
        for row in gen2_train16.get("per_task") or []:
            if row.get("passed") and row.get("called_concepts_non_none"):
                model_task_calls[str(row["task_id"])] = list(row["called_concepts_non_none"])
        for row in gen2_azr_eval.get("per_task") or []:
            if row.get("passed") and row.get("called_concepts_non_none"):
                model_task_calls[str(row["task_id"])] = list(row["called_concepts_non_none"])
        for fn_nm, tids in (rollout_stats.get("passed_concept_task_traces") or {}).items():
            for tid in tids:
                model_task_calls.setdefault(str(tid), [])
                if fn_nm not in model_task_calls[str(tid)]:
                    model_task_calls[str(tid)].append(fn_nm)

        verified_all_task_calls: dict[str, list[str]] = {k: list(v) for k, v in model_task_calls.items()}
        for tid, fns in (gen1_concept.get("refactored_traces") or {}).items():
            verified_all_task_calls.setdefault(str(tid), [])
            for fn_nm in fns:
                if fn_nm not in verified_all_task_calls[str(tid)]:
                    verified_all_task_calls[str(tid)].append(fn_nm)
        for tid, fns in (azr_res["stats"].get("per_task_called_concepts") or {}).items():
            verified_all_task_calls.setdefault(str(tid), [])
            for fn_nm in fns:
                if fn_nm not in verified_all_task_calls[str(tid)]:
                    verified_all_task_calls[str(tid)].append(fn_nm)

        reuse_audit_model_only = compute_concept_reuse_audit(
            final_concept_lib_code,
            task_to_called_concepts=model_task_calls,
            min_ast_nodes=15,
        )
        reuse_audit_verified_all = compute_concept_reuse_audit(
            final_concept_lib_code,
            task_to_called_concepts=verified_all_task_calls,
            min_ast_nodes=15,
        )

        airgap_audit = airgap.to_audit_dict()

    # Zero-Leak Audit against Sealed Hold-out 24
    leak_ok, leaks = verify_zero_spec_eval_leak(emitted_prompts, holdout_24)
    eval_leak_zero = bool(leak_ok and len(leaks) == 0 and azr_res["stats"]["eval_leak_zero"])

    peak_proc_mb = max((x["peak_torch_allocated_mb"] for x in vram_logs), default=0.0)
    peak_gpu_mb = max((x["peak_nvidia_smi_mb"] for x in vram_logs), default=base_vram_mb)
    sub_deltas = [x["delta_mb"] for x in vram_logs]
    sub_delta_med = round(statistics.median(sub_deltas), 1) if sub_deltas else 0.0
    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()

    lora_scale0_diff = max(
        float((coldstart_sft_rep.get("lora_scale_zero_verification") or {}).get("max_logit_diff", -1.0)),
        float((grpo_train_rep.get("lora_scale_zero_verification") or {}).get("max_logit_diff", -1.0)),
    )
    ckpt_exact = bool(
        (coldstart_sft_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
        and (grpo_train_rep.get("safetensors_adapter") or {}).get("roundtrip_exact", False)
    )
    total_train_reg = int(gen1_concept["train_regression_count"]) + int(gen2_concept["train_regression_count"])

    step1_gate = evaluate_r2f_step1_gate(
        g0_train16_solved=g0_train16_solved,
        gen2_train16_solved=int(gen2_train16["solved_count"]),
        gen2_concept_used_solved=int(gen2_train16["concept_used_solved_count"]),
        promoted_nontrivial_reuse_ge2=int(reuse_audit_verified_all["nontrivial_reuse_ge2_count"]),
        train_regression_count=total_train_reg,
        grpo_active_groups=int((grpo_train_rep.get("grpo_stats") or {}).get("active_groups", 0)),
        max_abs_weight_delta=float((grpo_train_rep.get("lora_info") or {}).get("max_abs_weight_delta", 0.0)),
        kl_ref_mode=str((grpo_train_rep.get("grpo_stats") or {}).get("kl_ref_mode", "")),
        mean_kl_vs_ref=float((grpo_train_rep.get("grpo_stats") or {}).get("mean_kl_vs_ref", 999.0)),
        syntax_passed=int(gen2_syntax["passed_count"]),
        lora_scale0_diff=lora_scale0_diff,
        ckpt_exact=ckpt_exact,
        peak_proc_mb=peak_proc_mb,
        peak_gpu_mb=peak_gpu_mb,
        python_gpu_procs=py_gpu_cnt,
        ollama_ps_mb=float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        holdout_touched=False,
        eval_leak_zero=eval_leak_zero,
        external_ai_calls=int(airgap_audit["external_ai_calls_phase_b"]),
        manifest_verified=True,
    )

    t0_solved = int((gen2_train16["tier_breakdown"].get("0") or {}).get("solved", 0))
    t1_solved = int((gen2_train16["tier_breakdown"].get("1") or {}).get("solved", 0))

    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_F_Step1_PreProfile_Seed{seed}",
        "rfc_version": "R2F_v1.0",
        "model_name": model_name,
        "quantize_4bit": True,
        "infer_batch_size": int(batch_size),
        "train_batch_size": 1,
        "max_new_tokens": int(max_new_tokens),
        "turn1_temperature": float(turn1_temperature),
        "turn2_temperature": float(turn2_temperature),
        "grpo_group_size": int(grpo_group_size),
        "grpo_temperature": float(grpo_temperature),
        "seed": int(seed),
        "holdout_touched": False,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "benchmark_manifest": {
            "manifest_sha256_12": split.manifest_sha256[:12],
            "manifest_sha256_full": split.manifest_sha256,
            "dataset_sha256_12": split.dataset_sha256[:12],
            "dataset_sha256_full": split.dataset_sha256,
            "train_count": len(train_16),
            "holdout_count_sealed": len(holdout_24),
        },
        "step0_reference": step0_meta,
        "gen1_concept_lib": {
            "promoted_names": gen1_concept["promoted_names"],
            "promoted_count": gen1_concept["promoted_count"],
            "promoted_meta": gen1_concept["promoted_meta"],
            "total_concepts": gen1_concept["total_concepts"],
            "source_to_helper_map": gen1_concept["source_to_helper_map"],
            "verified_train_count": gen1_concept["verified_train_count"],
            "train_regression_count": gen1_concept["train_regression_count"],
            "refactored_traces": gen1_concept["refactored_traces"],
            "rejected": gen1_concept["rejected"],
            "concept_lib_code": concept_lib_code,
        },
        "azr_curriculum": {
            "stats": azr_res["stats"],
            "coldstart_azr_ids": [t.view.task_id for t in azr_sft_tasks],
            "unseen_grpo_azr_ids": [t.view.task_id for t in azr_unseen_tasks],
        },
        "coldstart_sft": {
            "pair_count": len(coldstart_pairs),
            "report": coldstart_sft_rep,
        },
        "verpo_grpo": {
            "rollout_task_ids": [t.view.task_id for t in grpo_rollout_tasks],
            "rollout_stats": rollout_stats,
            "aux_sft_count": len(grpo_aux_sft),
            "training_report": grpo_train_rep,
        },
        "gen2_evaluation": {
            "syntax_6": gen2_syntax,
            "train16_eval": gen2_train16,
            "unseen_azr_eval": gen2_azr_eval,
            "gen2_compound_promotion": {
                "newly_promoted_names": gen2_concept["promoted_names"],
                "newly_promoted_count": gen2_concept["promoted_count"],
                "total_concepts": gen2_concept["total_concepts"],
                "train_regression_count": gen2_concept["train_regression_count"],
                "final_concept_lib_code": final_concept_lib_code,
            },
            "concept_reuse_audit_model_only": reuse_audit_model_only,
            "concept_reuse_audit_verified_all": reuse_audit_verified_all,
        },
        "evolved_adapter": {
            "final_adapter_dir": str(p_adapter_final),
            "coldstart_adapter_dir": str(p_adapter_coldstart),
            "weights_sha256": (grpo_train_rep.get("safetensors_adapter") or {}).get("weights_sha256", ""),
            "ckpt_exact": ckpt_exact,
            "lora_scale0_diff": lora_scale0_diff,
        },
        "airgap_audit": airgap_audit,
        "eval_leak_audit": {
            "holdout_touched": False,
            "eval_leak_zero": eval_leak_zero,
            "eval_leaks": leaks,
            "prompts_audited": len(emitted_prompts),
        },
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
        "step1_gate": step1_gate,
    }

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[Step 1 Gate R2-F] VERDICT={step1_gate['verdict']} | "
        f"Train16: G_0={g0_train16_solved}/16 -> G_step1={gen2_train16['solved_count']}/16 "
        f"(Tier0={t0_solved}/8, Tier1={t1_solved}/8, delta={step1_gate['train16_delta']:+d}) | "
        f"ConceptUsedSolved={gen2_train16['concept_used_solved_count']} | "
        f"Reuse>=2(all={reuse_audit_verified_all['nontrivial_reuse_ge2_count']}, model_only={reuse_audit_model_only['nontrivial_reuse_ge2_count']}) | "
        f"ActiveGrp={(grpo_train_rep.get('grpo_stats') or {}).get('active_groups')} | "
        f"KL={(grpo_train_rep.get('grpo_stats') or {}).get('mean_kl_vs_ref')} | "
        f"dW={(grpo_train_rep.get('lora_info') or {}).get('max_abs_weight_delta')} | "
        f"Syn={gen2_syntax['passed_count']}/6 | "
        f"PeakProc={peak_proc_mb} MiB | PeakGPU={peak_gpu_mb} MiB | Elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    if step1_gate["failed_checks"]:
        print(f"    Failed checks: {step1_gate['failed_checks']}", flush=True)
    print("STOPPING AT STEP 1 COMPLETION (holdout_touched=False). Submitting to independent audit.", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-F Step 1 Pre-Profile Runner")
    ap.add_argument("--model", type=str, default=DEFAULT_LOCAL_MODEL)
    ap.add_argument("--reuse-step0-from", type=str, default=DEFAULT_STEP0_PATH)
    ap.add_argument("--expected-step0-sha12", type=str, default=DEFAULT_EXPECTED_STEP0_SHA12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--turn1-temperature", type=float, default=0.2)
    ap.add_argument("--turn2-temperature", type=float, default=0.4)
    ap.add_argument("--grpo-group-size", type=int, default=4)
    ap.add_argument("--grpo-temperature", type=float, default=0.8)
    ap.add_argument(
        "--out",
        type=str,
        default="sandbox_outputs/rsi_r2f/stage_r2f_1_step1_profile_seed0.json",
    )
    ap.add_argument(
        "--adapter-dir",
        type=str,
        default="sandbox_outputs/rsi_r2f/r2f_step1_seed0_adapter",
    )
    args = ap.parse_args()
    run_stage_r2f_step1_profile(
        model_name=args.model,
        reuse_step0_from=args.reuse_step0_from,
        expected_step0_sha12=args.expected_step0_sha12,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        turn1_temperature=args.turn1_temperature,
        turn2_temperature=args.turn2_temperature,
        grpo_group_size=args.grpo_group_size,
        grpo_temperature=args.grpo_temperature,
        out_path=args.out,
        adapter_dir=args.adapter_dir,
    )


if __name__ == "__main__":
    main()
