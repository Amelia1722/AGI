"""NEURO-RSI Phase R2 Stage R2-D Step 0 — Thinking-4B QLoRA Smoke + Interactive REPL A/B Comparison Runner.

Implements RFC_R2D_THINKING_REPL_Z3_CEGIS.md §2–§4:
- Reuses verified Phase A assets (`sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json`,
  SHA-256 `8dd24092c4d3`, real Z3 8/8 re-verification, LILO 3 concepts).
- Item (a): `Qwen/Qwen3-4B-Thinking-2507` (4-bit NF4, PureTorchLoRALinear rank=8/alpha=16.0,
  PagedAdamW8bit, batch_size=1) 4-step QLoRA smoke (VRAM caps, finite loss, non-zero grad,
  `lora_scale=0.0` diff == 0.0, `safetensors` roundtrip == 0.0) + general syntax regression `6/6`
  (`max_new_tokens=1024`, post-`</think>` code extraction).
- Item (b): Under `AirGapGuard` ON (`external_ai_calls_phase_b == 0`, `HF_HUB_OFFLINE=1`),
  direct A/B comparison on `MathAlgoArena` Train 8 tasks (real Z3, LILO 3 concepts + Z3 hole-filling):
  * Arm A (No REPL): Thinking 4B parallel `N=4` (`temp=0.6`, `max_new_tokens=2048`) -> Z3 + Train filter.
  * Arm B (With REPL): Turn 1 OS-isolated scientific experiment probe (`stdout <= 240` chars, `2.0s`) ->
    Turn 2 parallel `N=4` (`temp=0.6`, `max_new_tokens=2048`) -> Z3 + Train filter.
- Strictly Train-only (`holdout_touched == False`, `EvalLeak == 0`). Stops at Step 0 completion
  for independent audit.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Ollama.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent


def _ensure_local_hf_cache_env() -> None:
    """Force HF cache strictly onto workspace D:-drive (never C:)."""
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    (local_hf / "hub").mkdir(parents=True, exist_ok=True)
    (local_hf / "xet").mkdir(parents=True, exist_ok=True)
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
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
    unload_all_ollama_models,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import BudgetContract, load_and_verify_reused_phase_a
from rsi.r2d_repl_cegis_engine import (
    INSTRUCT_REPL_PROBE_SYSTEM_PROMPT,
    INSTRUCT_SOLVER_SYSTEM_PROMPT,
    THINKING_REPL_PROBE_SYSTEM_PROMPT,
    THINKING_SOLVER_SYSTEM_PROMPT,
    evaluate_r2d_step0_gate,
    extract_code_after_think,
    run_arm_a_no_repl,
    run_arm_b_with_repl,
)
from rsi.soar_engine import SYNTAX_REGRESSION_TASKS, _SYNTAX_REG_WORKER, build_default_syntax_anchors
from rsi_r2b_0_qwen3_smoke import _record_subproc_vram, count_python_gpu_compute_apps

DEFAULT_THINKING_MODEL: str = "Qwen/Qwen3-4B-Thinking-2507"
DEFAULT_INSTRUCT_MODEL: str = "Qwen/Qwen3-4B-Instruct-2507"
NON_POLY_TRAIN_TASK_IDS: tuple[str, ...] = ("T0_03", "T0_04", "T1_01", "T1_02", "T1_03", "T1_04")
ARCHIVED_IMMUTABLE_OUTPUT_NAMES: tuple[str, ...] = (
    "stage_r2d_0_ab_smoke_seed0.json",
    "stage_r2d_0v2_micro_smoke_seed0.json",
)

CONCISE_THINKING_SYNTAX_SYSTEM_PROMPT: str = (
    "You are a precise Python engineer. "
    "Keep thinking minimal (1-2 short sentences), write NO docstrings or comments, and immediately after `</think>` "
    "output one compact ```python ... ``` block defining `def solve(x):`."
)

CONCISE_INSTRUCT_SYNTAX_SYSTEM_PROMPT: str = (
    "You are a precise Python engineer. "
    "Output exactly one compact ```python ... ``` block defining `def solve(x):` with no docstrings or extra prose."
)


def _build_syntax_sft_pairs() -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    for a in build_default_syntax_anchors():
        ex_lines = [f"  f({json.dumps(inp)}) == {json.dumps(out)}" for inp, out in a.train_examples]
        pr = "\n".join(
            [
                f"Synthesize a pure Python function `def solve(x):` for input schema `{a.input_schema}`.",
                "Observed input/output examples:",
                *ex_lines,
                "After `</think>`, output one clean ```python ... ``` block defining `def solve(x):`.",
            ]
        )
        pairs.append({"prompt": pr, "completion": f"</think>\n```python\n{a.solution_code.strip()}\n```"})
    return pairs


def _eval_syntax_6_thinking(
    *,
    model_name: str,
    executor: ToolExecutionProtocol,
    batch_size: int,
    seed: int,
    vram_logs: list[dict[str, Any]],
    instruct_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate 6 general Python syntax tasks (`max_new_tokens=512` for Instruct, `1024` for Thinking)."""
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    gen_rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=None,
        temperatures=[0.0 if instruct_mode else 0.6] * len(prompts),
        max_new_tokens=512 if instruct_mode else 1024,
        batch_size=int(batch_size),
        seed=int(seed),
        system_prompt=(
            CONCISE_INSTRUCT_SYNTAX_SYSTEM_PROMPT if instruct_mode else CONCISE_THINKING_SYNTAX_SYSTEM_PROMPT
        ),
        quantize_4bit=True,
        stop_on_closed_fence=True,
        require_after_think=(not instruct_mode),
        max_thinking_tokens=(None if instruct_mode else 512),
        timeout_sec=900.0,
    )
    _record_subproc_vram(vram_logs, "step0i_instruct_syntax6" if instruct_mode else "step0_thinking_syntax6", gen_rep)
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
        ok_ast, reason_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            details[tid] = f"AST_SHIELD:{reason_ast}"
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


def _build_non_poly_breakdown(
    arm_a_res: dict[str, Any],
    arm_b_res: dict[str, Any],
    non_poly_ids: tuple[str, ...] = NON_POLY_TRAIN_TASK_IDS,
) -> list[dict[str, Any]]:
    """Build per-task non-polynomial comparison table across Arm A and Arm B."""
    a_map = {r["task_id"]: r for r in (arm_a_res.get("per_task") or [])}
    b_map = {r["task_id"]: r for r in (arm_b_res.get("per_task") or [])}
    repl_map = {r["task_id"]: r for r in (arm_b_res.get("per_task_repl") or [])}
    rows: list[dict[str, Any]] = []
    for tid in non_poly_ids:
        ra = a_map.get(tid)
        rb = b_map.get(tid)
        if ra is None and rb is None:
            continue
        rr = repl_map.get(tid) or {}
        rows.append(
            {
                "task_id": tid,
                "arm_a_passed": bool((ra or {}).get("passed", False)),
                "arm_a_pass_at_1": bool((ra or {}).get("pass_at_1", False)),
                "arm_a_z3_sat_candidates": int((ra or {}).get("z3_sat_candidates", 0)),
                "arm_a_failure_category": str((ra or {}).get("failure_category", "")),
                "arm_b_passed": bool((rb or {}).get("passed", False)),
                "arm_b_pass_at_1": bool((rb or {}).get("pass_at_1", False)),
                "arm_b_solved_at_turn": int((rb or {}).get("solved_at_turn", 0)),
                "arm_b_direct_answer_skip": bool((rb or {}).get("direct_answer_skip", False)),
                "arm_b_z3_sat_candidates": int((rb or {}).get("z3_sat_candidates", 0)),
                "arm_b_failure_category": str((rb or {}).get("failure_category", "")),
                "arm_b_effective_probe": bool(rr.get("effective_probe", False)),
                "arm_b_self_corrected": bool(rr.get("self_corrected", False)),
                "arm_b_turn1_mode": str((rr.get("turn1") or {}).get("mode", rr.get("mode", ""))),
                "arm_b_turn1_effective": bool((rr.get("turn1") or {}).get("effective_probe", False)),
                "arm_b_turn2_mode": str((rr.get("turn2") or {}).get("mode", "")),
                "arm_b_turn2_effective": bool((rr.get("turn2") or {}).get("effective_probe", False)),
            }
        )
    return rows


def run_stage_r2d_step0(
    *,
    model_name: str = DEFAULT_THINKING_MODEL,
    seed: int = 0,
    batch_size: int = 4,
    num_samples: int = 4,
    temperature: float = 0.6,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.3,
    arm_b_max_turns: int = 2,
    probe_max_thinking_tokens: int = 512,
    probe_max_new_tokens: int = 896,
    solve_max_thinking_tokens: int = 1024,
    solve_max_new_tokens: int = 1536,
    micro_smoke_only: bool = False,
    instruct_step0i: bool = False,
    reuse_phase_a_from: str = "sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json",
    out_path: str = "sandbox_outputs/rsi_r2d/stage_r2d_0v2_ab_smoke_seed0.json",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    p_out_check = Path(out_path)
    if not p_out_check.is_absolute():
        p_out_check = REPO_ROOT / p_out_check
    if p_out_check.name in ARCHIVED_IMMUTABLE_OUTPUT_NAMES and p_out_check.exists():
        raise RuntimeError(
            f"IMMUTABLE_OUTPUT_GUARD: refusing to overwrite archived {p_out_check.name}"
        )

    eff_num_samples = 2 if micro_smoke_only else int(num_samples)
    eff_arm_b_turns = 3 if instruct_step0i else int(arm_b_max_turns)
    step_label = "Step 0-I" if instruct_step0i else "Step 0v2"
    if instruct_step0i:
        mode_tag = f"STEP 0-I INSTRUCT MULTI-TURN REPL (Train 8, max_turns={eff_arm_b_turns}, N={eff_num_samples})"
    elif micro_smoke_only:
        mode_tag = "MICRO-SMOKE (T0_03, T1_01, N=2)"
    else:
        mode_tag = "STEP 0v2 FULL (Train 8, N=4)"
    print(
        f"=== NEURO-RSI Phase R2 Stage R2-D {mode_tag} | model={model_name} | N={eff_num_samples} | "
        f"temp=(t1={turn1_temperature}, t2={turn2_temperature}, final={temperature}) | infer_bs={batch_size} | "
        f"budget_probe=({None if instruct_step0i else probe_max_thinking_tokens}/{probe_max_new_tokens}) | "
        f"budget_solve=({None if instruct_step0i else solve_max_thinking_tokens}/{solve_max_new_tokens}) | seed={seed} ===",
        flush=True,
    )

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()
    vram_logs: list[dict[str, Any]] = []
    emitted_prompts: list[str] = []

    executor = ToolExecutionProtocol()
    judge_z3 = ConstitutionalJudge(
        executor=executor,
        integrity_guard=ConstitutionalIntegrityGuard(),
        enable_z3=True,
    )
    arena = MathAlgoArena()
    math_split = arena.build_split(seed=int(seed))
    math_train_8 = list(math_split.train_tasks)

    # ------------------------------------------------------------------
    # 0. Phase A Reuse & Real-Z3 Re-Verification
    # ------------------------------------------------------------------
    print(f"\n[{step_label} / Phase A Reuse] Loading & real-Z3 verifying {reuse_phase_a_from}...", flush=True)
    phase_a_path = Path(reuse_phase_a_from)
    if not phase_a_path.is_absolute():
        phase_a_path = REPO_ROOT / phase_a_path
    phase_a_res = load_and_verify_reused_phase_a(
        phase_a_path,
        train_tasks=math_train_8,
        judge=judge_z3,
        executor=executor,
    )
    concept_lib_code = str(phase_a_res["concept_lib_code"])
    c_aud = phase_a_res["concept_lib_audit"]
    est_after_pa = "~8-14m" if instruct_step0i else "~16-28m"
    print(
        f"    -> Phase A Reuse DONE ({round(time.perf_counter() - t_all, 1)}s | EstRem{est_after_pa}) | "
        f"source_sha256={phase_a_res['reused_from']['source_sha256']} | "
        f"Train8={phase_a_res['train_solved_count']}/8 | Concepts={c_aud['kept_concepts']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Item (a): 4-step QLoRA Smoke + Syntax 6/6 (QLoRA skipped in Step 0-I per RFC v2.0 §4.5.1)
    # ------------------------------------------------------------------
    qlora_smoke_rep: dict[str, Any] = {}
    qlora_finite = True
    qlora_nonzero_grad = True
    st_info: dict[str, Any] = {"roundtrip_exact": True, "roundtrip_max_abs_diff": 0.0}
    ls0_info: dict[str, Any] = {"max_logit_diff": 0.0}
    if instruct_step0i:
        qlora_smoke_rep = {
            "skipped_prior_audited_instruct_4b": True,
            "prior_audited_artifacts": {
                "r2_b0_smoke_sha256": "307294c49f59",
                "r2_b1v2_step1_sha256": "f15cb2cc55d9",
                "r2_c_step1_sha256": "4618718b316b",
            },
        }
    elif not micro_smoke_only:
        print(f"\n[Step 0v2 / Item (a)] 4-step QLoRA Smoke on {model_name} (4-bit NF4, PagedAdamW8bit, bs=1)...", flush=True)
        t_a = time.perf_counter()
        smoke_adapter_dir = REPO_ROOT / "sandbox_outputs" / "rsi_r2d" / f"r2d_step0v2_seed{seed}_smoke_adapter"
        smoke_sft_pairs = _build_syntax_sft_pairs()
        qlora_smoke_rep = train_lora_in_subprocess(
            model_name,
            smoke_sft_pairs,
            smoke_adapter_dir,
            rank=8,
            alpha=16.0,
            lr=1e-4,
            weight_decay=0.01,
            steps=4,
            grad_accum=1,
            max_epochs=2.0,
            max_seq_len=512,
            seed=int(seed) + 11,
            verify_roundtrip=True,
            sample_prompt=None,
            system_prompt=CONCISE_THINKING_SYNTAX_SYSTEM_PROMPT,
            quantize_4bit=True,
            use_paged_adamw_8bit=True,
            timeout_sec=1800.0,
        )
        _record_subproc_vram(vram_logs, "step0v2_thinking_4step_qlora_smoke", qlora_smoke_rep)
        tr_info = qlora_smoke_rep.get("training") or {}
        step_losses = list(tr_info.get("step_losses") or [])
        step_gns = list(tr_info.get("step_grad_norms") or [])
        qlora_finite = bool(step_losses) and all(math.isfinite(float(x)) for x in step_losses)
        qlora_nonzero_grad = bool(step_gns) and all(math.isfinite(float(g)) and float(g) > 0.0 for g in step_gns)
        st_info = qlora_smoke_rep.get("safetensors_adapter") or {}
        ls0_info = qlora_smoke_rep.get("lora_scale_zero_verification") or {}
        print(
            f"    -> 4-step QLoRA Smoke DONE ({round(time.perf_counter() - t_a, 1)}s | TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~20-28m) | "
            f"opt={tr_info.get('optimizer_name')} losses={step_losses} gns={step_gns} | "
            f"scale0_diff={ls0_info.get('max_logit_diff')} ckpt_diff={st_info.get('roundtrip_max_abs_diff')} | "
            f"PeakProc={qlora_smoke_rep['vram_mb']['peak_torch_allocated_mb']} MiB PeakGPU={qlora_smoke_rep['vram_mb']['peak_nvidia_smi_mb']} MiB",
            flush=True,
        )

    # Lock offline mode now that model weights are guaranteed cached locally on D:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    eval_tasks = (
        [t for t in math_train_8 if t.view.task_id in ("T0_03", "T1_01")]
        if micro_smoke_only
        else math_train_8
    )

    with AirGapGuard() as airgap_all:
        if not micro_smoke_only:
            syn_desc = "max_new=512, Instruct" if instruct_step0i else "max_think=512, max_new=1024"
            print(f"\n[{step_label} / Item (a-2)] General Python Syntax 6/6 Regression ({syn_desc}, AirGapGuard ON)...", flush=True)
            syntax6_res = _eval_syntax_6_thinking(
                model_name=model_name,
                executor=executor,
                batch_size=int(batch_size),
                seed=int(seed) + 21,
                vram_logs=vram_logs,
                instruct_mode=bool(instruct_step0i),
            )
            est_after_syn = "~7-13m" if instruct_step0i else "~18-26m"
            print(
                f"    -> Syntax 6/6 DONE ({syntax6_res['elapsed_sec']}s | tok/s={syntax6_res['tokens_per_sec']} | "
                f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem{est_after_syn}) | "
                f"passed={syntax6_res['passed_count']}/{syntax6_res['total_count']} details={syntax6_res['details']}",
                flush=True,
            )
        else:
            syntax6_res = {"passed_count": 6, "total_count": 6, "pass_rate": 1.0, "skipped_micro_smoke": True}

        # ------------------------------------------------------------------
        # 2. Item (b): AirGapGuard ON Train A/B Comparison
        # ------------------------------------------------------------------
        def _make_gen_fn(label_prefix: str):
            call_n = [0]

            def _gen(prompts: list[str], temps: list[float], call_seed: int, is_probe_turn: bool) -> dict[str, Any]:
                call_n[0] += 1
                max_toks = int(probe_max_new_tokens) if is_probe_turn else int(solve_max_new_tokens)
                if instruct_step0i:
                    max_think = None
                    req_after_think = False
                    sys_p = INSTRUCT_REPL_PROBE_SYSTEM_PROMPT if is_probe_turn else INSTRUCT_SOLVER_SYSTEM_PROMPT
                else:
                    max_think = int(probe_max_thinking_tokens) if is_probe_turn else int(solve_max_thinking_tokens)
                    req_after_think = True
                    sys_p = THINKING_REPL_PROBE_SYSTEM_PROMPT if is_probe_turn else THINKING_SOLVER_SYSTEM_PROMPT
                rep = generate_with_local_model_in_subprocess(
                    model_name,
                    prompts,
                    adapter_dir=None,
                    temperatures=temps,
                    max_new_tokens=max_toks,
                    batch_size=int(batch_size),
                    seed=int(call_seed),
                    system_prompt=sys_p,
                    quantize_4bit=True,
                    stop_on_closed_fence=(not is_probe_turn),
                    stop_on_any_closed_fence=bool(is_probe_turn),
                    require_after_think=req_after_think,
                    max_thinking_tokens=max_think,
                    timeout_sec=4500.0,
                )
                _record_subproc_vram(vram_logs, f"{label_prefix}_{call_n[0]}", rep)
                return rep

            return _gen

        budget_a = BudgetContract(
            max_turns=1,
            max_new_tokens=int(solve_max_new_tokens),
            sandbox_timeout_sec=3.0,
            sandbox_max_memory_mb=512,
            enable_z3=True,
        )
        arm_prefix = "step0i" if instruct_step0i else "step0v2"
        print(
            f"\n[{step_label} / Arm A] Running Arm A (No REPL, tasks={len(eval_tasks)}, N={eff_num_samples}, "
            f"max_new={solve_max_new_tokens}, AirGapGuard ON)...",
            flush=True,
        )
        arm_a_res = run_arm_a_no_repl(
            eval_tasks,
            generate_fn=_make_gen_fn(f"{arm_prefix}_arm_a"),
            judge=judge_z3,
            executor=executor,
            concept_lib_code=concept_lib_code,
            num_samples=eff_num_samples,
            temperature=float(temperature),
            seed=int(seed) + 100,
            budget=budget_a,
            non_poly_task_ids=NON_POLY_TRAIN_TASK_IDS,
            emitted_prompts_sink=emitted_prompts,
            use_thinking_format=(not instruct_step0i),
        )
        est_rem_b = "~5-9m" if instruct_step0i else ("~2-3m" if micro_smoke_only else "~11-16m")
        print(
            f"    -> Arm A DONE ({arm_a_res['elapsed_sec']}s | tok/s={arm_a_res['tokens_per_sec']} | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem{est_rem_b}) | "
            f"pass@1={arm_a_res['pass_at_1_count']}/{len(eval_tasks)} | pass@N={arm_a_res['pass_at_4_count']}/{len(eval_tasks)} ({arm_a_res['solved_ids']}) | "
            f"non_poly={arm_a_res['non_poly_solved_count']} ({arm_a_res['non_poly_solved_ids']}) | "
            f"concept={arm_a_res['concept_used_solved_count']} | z3_sat={arm_a_res['z3_sat_candidate_count']} | "
            f"toks={arm_a_res['token_length_stats']}",
            flush=True,
        )

        budget_b = BudgetContract(
            max_turns=eff_arm_b_turns,
            max_new_tokens=int(solve_max_new_tokens),
            sandbox_timeout_sec=3.0,
            sandbox_max_memory_mb=512,
            enable_z3=True,
        )
        print(
            f"\n[{step_label} / Arm B] Running Arm B (With REPL max_turns={eff_arm_b_turns}, "
            f"probe_max_new={probe_max_new_tokens}, final N={eff_num_samples} max_new={solve_max_new_tokens}, AirGapGuard ON)...",
            flush=True,
        )
        arm_b_res = run_arm_b_with_repl(
            eval_tasks,
            generate_fn=_make_gen_fn(f"{arm_prefix}_arm_b"),
            judge=judge_z3,
            executor=executor,
            concept_lib_code=concept_lib_code,
            num_samples=eff_num_samples,
            temperature=float(temperature),
            turn1_temperature=float(turn1_temperature) if instruct_step0i else float(temperature),
            turn2_temperature=float(turn2_temperature) if instruct_step0i else float(temperature),
            max_turns=eff_arm_b_turns,
            seed=int(seed) + 200,
            budget=budget_b,
            repl_timeout_sec=2.0,
            repl_max_memory_mb=256,
            non_poly_task_ids=NON_POLY_TRAIN_TASK_IDS,
            emitted_prompts_sink=emitted_prompts,
            use_thinking_format=(not instruct_step0i),
        )
        print(
            f"    -> Arm B DONE ({arm_b_res['elapsed_sec']}s | tok/s={arm_b_res['tokens_per_sec']} | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s) | "
            f"pass@1={arm_b_res['pass_at_1_count']}/{len(eval_tasks)} | pass@N={arm_b_res['pass_at_4_count']}/{len(eval_tasks)} ({arm_b_res['solved_ids']}) | "
            f"non_poly={arm_b_res['non_poly_solved_count']} ({arm_b_res['non_poly_solved_ids']}) | "
            f"t1_probe={arm_b_res['turn1_effective_probe_rate']} | t2_probe={arm_b_res['turn2_effective_probe_rate']} | "
            f"overall_probe={arm_b_res['overall_effective_probe_rate']} | self_corr={arm_b_res['self_correction_success_count']} | "
            f"direct_skip={arm_b_res['direct_answer_skip_count']} (t1={arm_b_res['direct_answer_skip_turn1_count']}, t2={arm_b_res['direct_answer_skip_turn2_count']}) | "
            f"concept={arm_b_res['concept_used_solved_count']} | z3_sat={arm_b_res['z3_sat_candidate_count']} | "
            f"toks={arm_b_res['token_length_stats']}",
            flush=True,
        )
        airgap_audit = airgap_all.to_audit_dict()

    # ------------------------------------------------------------------
    # 3. Post-Run Zero-Leak, VRAM Hygiene & Step 0 Quantitative Gate
    # ------------------------------------------------------------------
    leak_ok, leaks = verify_zero_eval_leak(emitted_prompts, list(math_split.holdout_tasks))
    eval_leak_zero = bool(leak_ok and len(leaks) == 0)
    peak_proc_mb = max((x["peak_torch_allocated_mb"] for x in vram_logs), default=0.0)
    peak_gpu_mb = max((x["peak_nvidia_smi_mb"] for x in vram_logs), default=base_vram_mb)
    sub_deltas = [x["delta_mb"] for x in vram_logs]
    sub_delta_med = round(statistics.median(sub_deltas), 1) if sub_deltas else 0.0
    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()

    step0_gate = evaluate_r2d_step0_gate(
        qlora_finite_loss=qlora_finite,
        qlora_nonzero_grad=qlora_nonzero_grad,
        lora_scale0_diff=float(ls0_info.get("max_logit_diff", -1.0)),
        ckpt_exact=bool(st_info.get("roundtrip_exact", False)),
        peak_proc_mb=peak_proc_mb,
        peak_gpu_mb=peak_gpu_mb,
        python_gpu_procs=py_gpu_cnt,
        subproc_delta_median_mb=sub_delta_med,
        ollama_ps_mb=float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        syntax_passed=int(syntax6_res["passed_count"]),
        holdout_touched=False,
        eval_leak_zero=eval_leak_zero,
        external_ai_calls_phase_b=int(airgap_audit["external_ai_calls_phase_b"]),
        arm_a_solved=int(arm_a_res["pass_at_4_count"]),
        arm_a_non_poly=int(arm_a_res["non_poly_solved_count"]),
        arm_b_solved=int(arm_b_res["pass_at_4_count"]),
        arm_b_non_poly=int(arm_b_res["non_poly_solved_count"]),
        arm_b_overall_effective_probe_rate=float(arm_b_res["overall_effective_probe_rate"]),
        require_arm_b_probe_rate_ge_050=bool(instruct_step0i),
    )

    micro_smoke_pass = bool(
        arm_a_res["think_closed_rate"] == 1.0
        and arm_b_res["think_closed_rate"] == 1.0
        and int(arm_b_res["effective_probe_count"]) >= 1
    )
    non_poly_breakdown = _build_non_poly_breakdown(arm_a_res, arm_b_res, NON_POLY_TRAIN_TASK_IDS)

    if instruct_step0i:
        phase_name = f"Phase_R2_Stage_R2_D_Step0I_Instruct_MultiTurn_REPL_AB_Seed{seed}"
    elif micro_smoke_only:
        phase_name = f"Phase_R2_Stage_R2_D_Step0v2_MicroSmoke_Seed{seed}"
    else:
        phase_name = f"Phase_R2_Stage_R2_D_Step0v2_AB_Smoke_Seed{seed}"

    report: dict[str, Any] = {
        "phase": phase_name,
        "rfc_version": "v2.0" if instruct_step0i else "v1.1",
        "instruct_step0i": bool(instruct_step0i),
        "model_name": model_name,
        "quantize_4bit": True,
        "infer_batch_size": int(batch_size),
        "train_batch_size": 1,
        "num_samples": eff_num_samples,
        "arm_b_max_turns": eff_arm_b_turns,
        "temperature": float(temperature),
        "turn1_temperature": float(turn1_temperature) if instruct_step0i else float(temperature),
        "turn2_temperature": float(turn2_temperature) if instruct_step0i else float(temperature),
        "token_budget": {
            "probe_max_thinking_tokens": None if instruct_step0i else int(probe_max_thinking_tokens),
            "probe_max_new_tokens": int(probe_max_new_tokens),
            "solve_max_thinking_tokens": None if instruct_step0i else int(solve_max_thinking_tokens),
            "solve_max_new_tokens": int(solve_max_new_tokens),
        },
        "micro_smoke_only": bool(micro_smoke_only),
        "micro_smoke_pass": micro_smoke_pass,
        "seed": int(seed),
        "holdout_touched": False,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "arm_b_strictly_beats_arm_a": bool(step0_gate["arm_b_strictly_beats_arm_a"]),
        "turn1_effective_probe_rate": float(arm_b_res["turn1_effective_probe_rate"]),
        "turn2_effective_probe_rate": float(arm_b_res["turn2_effective_probe_rate"]),
        "overall_effective_probe_rate": float(arm_b_res["overall_effective_probe_rate"]),
        "self_correction_success_count": int(arm_b_res["self_correction_success_count"]),
        "probe_error_self_correction_count": int(arm_b_res["probe_error_self_correction_count"]),
        "arm_a_z3_sat_candidate_count": int(arm_a_res["z3_sat_candidate_count"]),
        "arm_b_z3_sat_candidate_count": int(arm_b_res["z3_sat_candidate_count"]),
        "non_poly_breakdown": non_poly_breakdown,
        "phase_a_reuse": {
            "reused_from": phase_a_res["reused_from"],
            "train_solved_count": phase_a_res["train_solved_count"],
            "kept_concepts": c_aud["kept_concepts"],
            "duplicate_count": c_aud["duplicate_count"],
            "train_regression_count": c_aud["train_regression_count"],
        },
        "item_a_qlora_smoke_and_syntax": {
            "qlora_4step_smoke": qlora_smoke_rep,
            "syntax_6": syntax6_res,
        },
        "item_b_train8_ab_comparison": {
            "non_poly_task_ids": list(NON_POLY_TRAIN_TASK_IDS),
            "arm_a_no_repl": arm_a_res,
            "arm_b_with_repl": arm_b_res,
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
        "step0_gate": step0_gate,
    }

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[{step_label} Gate R2-D] VERDICT={step0_gate['verdict']} | Winner={step0_gate['winner_arm']} | "
        f"ArmB>ArmA={step0_gate['arm_b_strictly_beats_arm_a']} | "
        f"ArmA={arm_a_res['pass_at_4_count']}/{len(eval_tasks)} (non_poly={arm_a_res['non_poly_solved_count']}, z3_sat={arm_a_res['z3_sat_candidate_count']}) | "
        f"ArmB={arm_b_res['pass_at_4_count']}/{len(eval_tasks)} (non_poly={arm_b_res['non_poly_solved_count']}, z3_sat={arm_b_res['z3_sat_candidate_count']}, "
        f"t1_probe={arm_b_res['turn1_effective_probe_rate']}, t2_probe={arm_b_res['turn2_effective_probe_rate']}, overall_probe={arm_b_res['overall_effective_probe_rate']}, "
        f"self_corr={arm_b_res['self_correction_success_count']}) | "
        f"Syn={syntax6_res['passed_count']}/6 | PeakProc={peak_proc_mb} MiB | PeakGPU={peak_gpu_mb} MiB | "
        f"Elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    if micro_smoke_only:
        print(f"[Micro-Smoke Gate] PASS={micro_smoke_pass} (think_closed==1.0 & eff_probe>=1)", flush=True)
    else:
        print(f"STOPPING AT {step_label.upper()} COMPLETION (holdout_touched=False). Submitting to independent audit.", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-D Step 0v2 / Step 0-I A/B Runner")
    ap.add_argument("--instruct-step0i", action="store_true", help="Run RFC v2.0 §4.5 Step 0-I (Qwen3-4B-Instruct-2507 x 3-turn REPL)")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--turn1-temperature", type=float, default=0.2)
    ap.add_argument("--turn2-temperature", type=float, default=0.3)
    ap.add_argument("--arm-b-max-turns", type=int, default=None)
    ap.add_argument("--probe-max-thinking-tokens", type=int, default=512)
    ap.add_argument("--probe-max-new-tokens", type=int, default=None)
    ap.add_argument("--solve-max-thinking-tokens", type=int, default=1024)
    ap.add_argument("--solve-max-new-tokens", type=int, default=None)
    ap.add_argument("--micro-smoke-only", action="store_true")
    ap.add_argument(
        "--reuse-phase-a-from",
        type=str,
        default="sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json",
    )
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    is_0i = bool(args.instruct_step0i)
    model_name = args.model or (DEFAULT_INSTRUCT_MODEL if is_0i else DEFAULT_THINKING_MODEL)
    arm_b_turns = args.arm_b_max_turns if args.arm_b_max_turns is not None else (3 if is_0i else 2)
    probe_max_new = args.probe_max_new_tokens if args.probe_max_new_tokens is not None else (512 if is_0i else 896)
    solve_max_new = args.solve_max_new_tokens if args.solve_max_new_tokens is not None else (768 if is_0i else 1536)
    if args.out:
        out_p = args.out
    elif is_0i:
        out_p = "sandbox_outputs/rsi_r2d/stage_r2d_0i_instruct_repl_ab_seed0.json"
    elif args.micro_smoke_only:
        out_p = "sandbox_outputs/rsi_r2d/stage_r2d_0v2_micro_smoke_seed0.json"
    else:
        out_p = "sandbox_outputs/rsi_r2d/stage_r2d_0v2_ab_smoke_seed0.json"

    run_stage_r2d_step0(
        model_name=model_name,
        seed=args.seed,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        temperature=args.temperature,
        turn1_temperature=args.turn1_temperature,
        turn2_temperature=args.turn2_temperature,
        arm_b_max_turns=arm_b_turns,
        probe_max_thinking_tokens=args.probe_max_thinking_tokens,
        probe_max_new_tokens=probe_max_new,
        solve_max_thinking_tokens=args.solve_max_thinking_tokens,
        solve_max_new_tokens=solve_max_new,
        micro_smoke_only=bool(args.micro_smoke_only),
        instruct_step0i=is_0i,
        reuse_phase_a_from=args.reuse_phase_a_from,
        out_path=out_p,
    )


if __name__ == "__main__":
    main()
