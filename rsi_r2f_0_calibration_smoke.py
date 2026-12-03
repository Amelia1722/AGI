"""NEURO-RSI Phase R2 Stage R2-F Step 0 — Local RTX 3080 Train-16 Difficulty Calibration Runner.

Implements RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md §4.1:
- 100% local RTX 3080 (`Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4 + `StaticCache`), ZERO external AI
  (`AirGapGuard` ON, `HF_HUB_OFFLINE=1`, `external_ai_calls == 0`), ZERO Ollama, ZERO Colab.
- Verifies frozen `data/r2f_compositional_spec/manifest_r2f.json` SHA-256 integrity.
- Runs general Python syntax regression `6/6` (`max_new_tokens=512`) and `G_0` 2-turn execution-guided
  calibration strictly on **Train 16 tasks ONLY** (`holdout_touched == False`, `EvalLeak == 0`).
- Also runs `no_llm_pure_search` on Train 16 under the identical `SpecBudgetContract` as a sanity check.
- Outputs `sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json` and STOPS at Step 0 completion
  for independent audit (NEVER proceeds to Step 1 or touches Sealed Hold-out 24).

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`.
"""

from __future__ import annotations

import argparse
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
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    unload_all_ollama_models,
)
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi.r2f_comp_spec_engine import (
    SPEC_SOLVER_SYSTEM_PROMPT,
    SpecBudgetContract,
    evaluate_r2f_step0_gate,
    run_no_llm_pure_search,
    run_spec_two_turn_eval,
)
from rsi.soar_engine import SYNTAX_REGRESSION_TASKS, _SYNTAX_REG_WORKER
from rsi_r2b_0_qwen3_smoke import _record_subproc_vram, count_python_gpu_compute_apps

DEFAULT_LOCAL_MODEL: str = "Qwen/Qwen3-4B-Instruct-2507"
CONCISE_SYNTAX_SYSTEM_PROMPT: str = (
    "You are a precise Python engineer. "
    "Output exactly one compact ```python ... ``` block defining `def solve(x):` with no docstrings or extra prose."
)


def _eval_syntax_6(
    *,
    model_name: str,
    executor: ToolExecutionProtocol,
    batch_size: int,
    seed: int,
    vram_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    gen_rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=None,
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
    _record_subproc_vram(vram_logs, "step0_r2f_syntax6", gen_rep)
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


def run_stage_r2f_step0_calibration(
    *,
    model_name: str = DEFAULT_LOCAL_MODEL,
    seed: int = 0,
    batch_size: int = 4,
    max_new_tokens: int = 768,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.4,
    out_path: str = "sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    print(
        f"=== NEURO-RSI Phase R2 Stage R2-F STEP 0 CALIBRATION (Train 16 ONLY, Hold-out SEALED) | "
        f"model={model_name} | bs={batch_size} | max_new={max_new_tokens} | "
        f"t1={turn1_temperature} t2={turn2_temperature} | seed={seed} ===",
        flush=True,
    )

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    # Load and cryptographically verify frozen 40-task manifest (Hold-out 24 NEVER evaluated!)
    split = load_compositional_spec_arena()
    train_16 = list(split.train_tasks)
    assert len(train_16) == 16 and len(split.holdout_tasks) == 24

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

    # Lock offline HF cache + physical AirGapGuard ON across entire Step 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    with AirGapGuard() as airgap:
        print("\n[Step 0 / 1] General Python Syntax 6/6 Regression (max_new=512, AirGapGuard ON)...", flush=True)
        syntax6_res = _eval_syntax_6(
            model_name=model_name,
            executor=executor,
            batch_size=int(batch_size),
            seed=int(seed) + 11,
            vram_logs=vram_logs,
        )
        print(
            f"    -> Syntax 6/6 DONE ({syntax6_res['elapsed_sec']}s | tok/s={syntax6_res['tokens_per_sec']} | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~6-10m) | "
            f"passed={syntax6_res['passed_count']}/6",
            flush=True,
        )

        call_n = [0]

        def _local_gen_fn(prompts: list[str], temps: list[float], call_seed: int) -> dict[str, Any]:
            call_n[0] += 1
            rep = generate_with_local_model_in_subprocess(
                model_name,
                prompts,
                adapter_dir=None,
                temperatures=temps,
                max_new_tokens=int(max_new_tokens),
                batch_size=int(batch_size),
                seed=int(call_seed),
                system_prompt=SPEC_SOLVER_SYSTEM_PROMPT,
                quantize_4bit=True,
                stop_on_closed_fence=True,
                require_after_think=False,
                max_thinking_tokens=None,
                timeout_sec=1800.0,
            )
            _record_subproc_vram(vram_logs, f"step0_r2f_g0_turn{call_n[0]}", rep)
            return rep

        print(
            "\n[Step 0 / 2] Running G_0 (Qwen3-4B-Instruct-2507, 2-turn execution falsification) on Train 16 ONLY...",
            flush=True,
        )
        g0_res = run_spec_two_turn_eval(
            train_16,
            generate_fn=_local_gen_fn,
            judge=judge,
            concept_lib_code="",
            turn1_temperature=float(turn1_temperature),
            turn2_temperature=float(turn2_temperature),
            seed=int(seed),
            budget=budget,
            emitted_prompts_sink=emitted_prompts,
        )
        t0_solved = int((g0_res["tier_breakdown"].get("0") or {}).get("solved", 0))
        t1_solved = int((g0_res["tier_breakdown"].get("1") or {}).get("solved", 0))
        print(
            f"    -> G_0 Train 16 DONE ({g0_res['elapsed_sec']}s | tok/s={g0_res['tokens_per_sec']} | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~1m) | "
            f"Total={g0_res['solved_count']}/16 (Tier0={t0_solved}/8, Tier1={t1_solved}/8) | "
            f"Turn1={g0_res['turn1_solved_count']}/16 | Turn2Repaired={g0_res['turn2_repaired_count']} | "
            f"MeanVeRPO={g0_res['mean_verpo_reward']} | Z3={g0_res['z3_passed_count']}/{g0_res['z3_checked_count']}",
            flush=True,
        )

        print("\n[Step 0 / 3] Running no_llm_pure_search sanity control on Train 16...", flush=True)
        pure_search_res = run_no_llm_pure_search(
            train_16,
            judge=judge,
            concept_lib_code="",
            budget=budget,
        )
        print(
            f"    -> no_llm_pure_search DONE ({pure_search_res['elapsed_sec']}s) | "
            f"Solved={pure_search_res['solved_count']}/16",
            flush=True,
        )
        airgap_audit = airgap.to_audit_dict()

    # Zero-Leak Audit against Sealed Hold-out 24
    leak_ok, leaks = verify_zero_spec_eval_leak(emitted_prompts, split.holdout_tasks)
    eval_leak_zero = bool(leak_ok and len(leaks) == 0)

    peak_proc_mb = max((x["peak_torch_allocated_mb"] for x in vram_logs), default=0.0)
    peak_gpu_mb = max((x["peak_nvidia_smi_mb"] for x in vram_logs), default=base_vram_mb)
    sub_deltas = [x["delta_mb"] for x in vram_logs]
    sub_delta_med = round(statistics.median(sub_deltas), 1) if sub_deltas else 0.0
    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()

    step0_gate = evaluate_r2f_step0_gate(
        train16_solved=int(g0_res["solved_count"]),
        tier1_solved=t1_solved,
        syntax_passed=int(syntax6_res["passed_count"]),
        peak_proc_mb=peak_proc_mb,
        peak_gpu_mb=peak_gpu_mb,
        python_gpu_procs=py_gpu_cnt,
        ollama_ps_mb=float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        holdout_touched=False,
        eval_leak_zero=eval_leak_zero,
        external_ai_calls=int(airgap_audit["external_ai_calls_phase_b"]),
        manifest_verified=True,
    )

    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_F_Step0_Calibration_Seed{seed}",
        "rfc_version": "R2F_v1.0",
        "model_name": model_name,
        "quantize_4bit": True,
        "infer_batch_size": int(batch_size),
        "max_new_tokens": int(max_new_tokens),
        "turn1_temperature": float(turn1_temperature),
        "turn2_temperature": float(turn2_temperature),
        "seed": int(seed),
        "holdout_touched": False,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "benchmark_manifest": {
            "manifest_sha256_12": split.manifest_sha256[:12],
            "manifest_sha256_full": split.manifest_sha256,
            "dataset_sha256_12": split.dataset_sha256[:12],
            "dataset_sha256_full": split.dataset_sha256,
            "train_count": len(train_16),
            "holdout_count_sealed": len(split.holdout_tasks),
        },
        "syntax_6": syntax6_res,
        "g0_train16_calibration": g0_res,
        "no_llm_pure_search_train16": pure_search_res,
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
        f"\n[Step 0 Gate R2-F] VERDICT={step0_gate['verdict']} | "
        f"G_0 Train16={g0_res['solved_count']}/16 (Tier0={t0_solved}/8, Tier1={t1_solved}/8; window 4..12 & T1<=5) | "
        f"PureSearch={pure_search_res['solved_count']}/16 | Syn={syntax6_res['passed_count']}/6 | "
        f"PeakProc={peak_proc_mb} MiB | PeakGPU={peak_gpu_mb} MiB | Elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    print("STOPPING AT STEP 0 COMPLETION (holdout_touched=False). Submitting to independent audit.", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-F Step 0 Train-16 Calibration Runner")
    ap.add_argument("--model", type=str, default=DEFAULT_LOCAL_MODEL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--turn1-temperature", type=float, default=0.2)
    ap.add_argument("--turn2-temperature", type=float, default=0.4)
    ap.add_argument(
        "--out",
        type=str,
        default="sandbox_outputs/rsi_r2f/stage_r2f_0_calibration_seed0.json",
    )
    args = ap.parse_args()
    run_stage_r2f_step0_calibration(
        model_name=args.model,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        turn1_temperature=args.turn1_temperature,
        turn2_temperature=args.turn2_temperature,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
