"""NEURO-RSI Phase R1-SOAR Stage S2.1 (Route B) — Fair 8-Arm Growth Curve, Ablations & Preflight (`rsi_soar_benchmark.py`).

Evaluates on `Qwen/Qwen2.5-Coder-1.5B-Instruct` with 100% identical Chat Template + `synth_script_v4`
OS-isolated execution privilege and identical inference budget (`eval_iters=3`):
1. `--preflight-g0-only`: 1-minute sanity gate verifying `G_0` basic syntax (`>= 5/6`) + Train (8 tasks)
   under the unified Chat Template BEFORE launching the full 3-generation smoke.
2. 8-arm comparison (`seed=0`):
   - `G_0`: static frozen base model + `G_0` `concept_lib`
   - `ablation_r1a_seed_only`: 1-shot offline LoRA over R1a train seed + syntax/AZR anchors ONLY (NO AZR/SOAR)
   - `G_1`, `G_2`, `G_3`: full 4-layer Neuro-Symbolic SOAR-AZR (R1a train seed + AST `concept_lib` + AZR + SOAR)
   - `ablation_no_concept_lib`: `G_3` LoRA weights + `G_0` `concept_lib`
   - `ablation_no_weight_update`: frozen `G_0` base weights + `G_3` `concept_lib` / `solver_genome`
   - `ablation_no_hindsight`: R1a train seed + AZR, `enable_hindsight=False`, 3 gens
3. Held-out basic Python syntax regression (`G_0` vs `G_3`, 6 non-Hold-out tasks).
4. Gate 0 guarantees: `EvalLeak == 0`, `CkptExact == True`, zero `pickle`, subprocess GPU VRAM recovery.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi.math_algo_arena import MathAlgoArena
from rsi.soar_engine import SOAREvolutionEngine


def _split_tier_metrics(eval_res: dict[str, Any], tier2_ids: list[str], tier3_ids: list[str]) -> dict[str, Any]:
    hits = eval_res.get("hits") or {}
    t2_hits = {tid: bool(hits.get(tid, False)) for tid in tier2_ids}
    t3_hits = {tid: bool(hits.get(tid, False)) for tid in tier3_ids}
    t2_rate = round(sum(t2_hits.values()) / max(1, len(tier2_ids)), 4)
    t3_rate = round(sum(t3_hits.values()) / max(1, len(tier3_ids)), 4)
    ho_rate = round((sum(t2_hits.values()) + sum(t3_hits.values())) / max(1, len(tier2_ids) + len(tier3_ids)), 4)
    return {
        "t2_rate": t2_rate,
        "t3_rate": t3_rate,
        "holdout_rate": ho_rate,
        "t2_hits": t2_hits,
        "t3_hits": t3_hits,
        "solved_ids": list(eval_res.get("solved_ids") or []),
        "solved_via": dict(eval_res.get("solved_via") or {}),
        "traced_synthesis_concepts": list(eval_res.get("traced_synthesis_concepts") or []),
        "runtime_solve_concepts": list(eval_res.get("runtime_solve_concepts") or []),
        "z3_proven_ids": list(eval_res.get("z3_proven_ids") or []),
        "llm_calls": int(eval_res.get("llm_calls", 0)),
        "proposer_errors": int(eval_res.get("proposer_errors", 0)),
        "vram_peak_torch_mb": float(eval_res.get("vram_peak_torch_mb", 0.0)),
        "vram_peak_smi_mb": float(eval_res.get("vram_peak_smi_mb", -1.0)),
    }


def run_preflight_g0(
    *,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    seed: int = 0,
    out_path: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_soar" / "s2_1_preflight_g0.json",
) -> dict[str, Any]:
    """1-minute Stage S2.1 preflight gate: verify Chat Template `G_0` syntax (`>= 5/6`) + Train (8 tasks)."""
    t0 = time.perf_counter()
    unload_all_ollama_models()
    baseline_smi = read_nvidia_smi_vram_mb()

    arena = MathAlgoArena()
    split = arena.build_split(seed=seed)
    engine = SOAREvolutionEngine(
        model_name=model_name,
        work_dir=REPO_ROOT / "sandbox_outputs" / "rsi_soar" / "stage_s2_1_runs",
        repo_root=REPO_ROOT,
    )

    syn_g0 = engine.evaluate_syntax_regression(adapter_dir=None, seed=seed)
    train_g0 = engine.evaluate_arm_fairly(
        list(split.train_tasks),
        adapter_dir=None,
        concept_lib_code=engine.rsi_engine.seed_concept_code,
        solver_genome_code=engine.rsi_engine.seed_solver_code,
        max_iters=1,
        seed=seed,
    )
    final_smi = read_nvidia_smi_vram_mb()
    gate_passed = int(syn_g0["passed_count"]) >= 5

    report = {
        "phase": "R1_SOAR_Stage_S2_1_Preflight_G0",
        "model_name": model_name,
        "seed": seed,
        "gate_passed": gate_passed,
        "syntax_g0": syn_g0,
        "train_g0_iter1": train_g0,
        "vram_mb": {
            "baseline_nvidia_smi_mb": baseline_smi,
            "final_after_subprocess_exit_nvidia_smi_mb": final_smi,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_p = Path(out_path)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Preflight G_0] model={model_name} | syntax={syn_g0['passed_count']}/{syn_g0['total_count']} "
        f"({syn_g0['pass_rate']*100:.1f}%) | train_iter1={train_g0['solved_count']}/{train_g0['total_count']} "
        f"({train_g0['pass_rate']*100:.1f}%, solved={train_g0['solved_ids']}) | "
        f"gate_passed={gate_passed} | elapsed={report['elapsed_sec']}s | out={out_p}",
        flush=True,
    )
    return report


def run_soar_benchmark(
    *,
    seeds: int = 1,
    generations: int = 3,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    eval_iters: int = 3,
    train_steps: int = 24,
    max_epochs: float = 2.0,
    lr: float = 8e-5,
    weight_decay: float = 0.01,
    samples_per_task: int = 4,
    azr_max_tasks: int = 10,
    r1a_seed_solver: str | None = "sandbox_outputs/rsi_r1a/seed0_best_solver_genome.py",
    r1a_seed_concept: str | None = "rsi/seed_genome/concept_lib.py",
    out_path: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_soar" / "s2_1_soar_seed0_smoke_results.json",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    purity_ok, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not purity_ok:
        raise RuntimeError(f"Gate 0 purity violation: {purity_viols}")

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()

    ollama_info = unload_all_ollama_models()
    baseline_smi_mb = read_nvidia_smi_vram_mb()

    arena = MathAlgoArena()
    work_dir = REPO_ROOT / "sandbox_outputs" / "rsi_soar" / "stage_s2_1_runs"
    engine = SOAREvolutionEngine(model_name=model_name, work_dir=work_dir, repo_root=REPO_ROOT)

    resolved_seed_solver = r1a_seed_solver if (r1a_seed_solver and r1a_seed_solver.strip()) else None
    resolved_seed_concept = r1a_seed_concept if (r1a_seed_concept and r1a_seed_concept.strip()) else None

    print(
        f"=== NEURO-RSI Phase R1-SOAR Stage S2.1 (Route B) Benchmark "
        f"(seeds={seeds}, gens={generations}, model={model_name}, eval_iters={eval_iters}, "
        f"train_steps={train_steps}, max_epochs={max_epochs}, lr={lr}, r1a_seed={resolved_seed_solver}) ===",
        flush=True,
    )

    seed_results: list[dict[str, Any]] = []
    all_eval_leak_ok = True
    all_eval_leaks: list[str] = []
    total_prompts_audited = 0
    all_ckpt_exact = True
    global_peak_torch_mb = 0.0
    global_peak_smi_mb = baseline_smi_mb

    for seed in range(int(seeds)):
        split = arena.build_split(seed=seed)
        split.assert_zero_overlap()
        train_tasks = list(split.train_tasks)
        holdout_tasks = list(split.holdout_tasks)
        tier2_ids = [t.view.task_id for t in holdout_tasks if t.view.tier == 2]
        tier3_ids = [t.view.task_id for t in holdout_tasks if t.view.tier == 3]
        holdout_fps = {t.view.train_fingerprint for t in holdout_tasks}

        # 1. Ablation: `ablation_r1a_seed_only` (1-shot R1a train seed LoRA distillation ONLY, ZERO AZR/SOAR!)
        seed_only_res: dict[str, Any] | None = None
        seed_only_prompts: list[str] = []
        if resolved_seed_solver:
            print(f"  [seed={seed}] Running ablation_r1a_seed_only (1-shot R1a train seed distillation)...", flush=True)
            seed_only_res = engine.distill_r1a_seed_only(
                train_tasks,
                seed=seed,
                r1a_seed_solver_path=resolved_seed_solver,
                r1a_seed_concept_path=resolved_seed_concept,
                train_steps=train_steps,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
            )
            seed_only_prompts = list(seed_only_res.get("prompt_logs") or [])
            v_so = seed_only_res.get("vram_stats") or {}
            global_peak_torch_mb = max(global_peak_torch_mb, float(v_so.get("peak_torch_allocated_mb", 0.0)))
            global_peak_smi_mb = max(global_peak_smi_mb, float(v_so.get("peak_nvidia_smi_mb", -1.0)))

        # 2. Main SOAR-AZR Evolution (G_0 -> G_k; strictly Train + AZR; ZERO Hold-out access!)
        print(f"  [seed={seed}] Running main SOAR-AZR evolution (G_0 -> G_{generations})...", flush=True)
        main_run = engine.evolve(
            train_tasks,
            run_label="soar_main",
            seed=seed,
            generations=generations,
            samples_per_task=samples_per_task,
            azr_max_tasks=azr_max_tasks,
            train_steps=train_steps,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            enable_hindsight=True,
            enable_concept_mining=True,
            r1a_seed_solver_path=resolved_seed_solver,
            r1a_seed_concept_path=resolved_seed_concept,
            holdout_fingerprints=holdout_fps,
        )

        # 3. Ablation: NO SOAR Hindsight (`enable_hindsight=False`, identical generations & R1a seed)
        print(f"  [seed={seed}] Running ablation_no_hindsight evolution (G_0 -> G_{generations})...", flush=True)
        no_hs_run = engine.evolve(
            train_tasks,
            run_label="soar_no_hindsight",
            seed=seed,
            generations=generations,
            samples_per_task=samples_per_task,
            azr_max_tasks=azr_max_tasks,
            train_steps=train_steps,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            enable_hindsight=False,
            enable_concept_mining=True,
            r1a_seed_solver_path=resolved_seed_solver,
            r1a_seed_concept_path=resolved_seed_concept,
            holdout_fingerprints=holdout_fps,
        )

        # Gate 0 EvalLeak audit across ALL evolution, seed-only, & LoRA prompts
        combined_prompts = main_run.all_prompt_logs + no_hs_run.all_prompt_logs + seed_only_prompts
        total_prompts_audited += len(combined_prompts)
        leak_ok, leaks = verify_zero_eval_leak(combined_prompts, holdout_tasks)
        if not leak_ok:
            all_eval_leak_ok = False
            all_eval_leaks.extend(leaks)

        for sn in main_run.snapshots + no_hs_run.snapshots:
            if not sn.replay_ckpt_exact:
                all_ckpt_exact = False
            pt = float(sn.vram_stats.get("peak_torch_allocated_mb", 0.0))
            ps = float(sn.vram_stats.get("peak_nvidia_smi_mb", -1.0))
            if pt > global_peak_torch_mb:
                global_peak_torch_mb = pt
            if ps > global_peak_smi_mb:
                global_peak_smi_mb = ps

        # 4. Fair Evaluation of ALL 8 arms with IDENTICAL Chat Template, synth_script_v4, & eval_iters!
        gk_snap = main_run.snapshots[-1]
        no_hs_snap = no_hs_run.snapshots[-1]
        seed_c_g0 = engine.rsi_engine.seed_concept_code
        seed_s_g0 = engine.rsi_engine.seed_solver_code

        arms_to_eval: list[tuple[str, str | None, str, str]] = [
            ("G_0", None, seed_c_g0, seed_s_g0),
        ]
        if seed_only_res is not None:
            arms_to_eval.append(
                (
                    "ablation_r1a_seed_only",
                    seed_only_res["adapter_dir"],
                    seed_only_res["concept_lib_code"],
                    seed_only_res["solver_genome_code"],
                )
            )
        for sn in main_run.snapshots[1:]:
            arms_to_eval.append((f"G_{sn.generation}", sn.adapter_dir, sn.concept_lib_code, sn.solver_genome_code))
        arms_to_eval.append(
            ("ablation_no_concept_lib", gk_snap.adapter_dir, seed_c_g0, seed_s_g0)
        )
        arms_to_eval.append(
            ("ablation_no_weight_update", None, gk_snap.concept_lib_code, gk_snap.solver_genome_code)
        )
        arms_to_eval.append(
            ("ablation_no_hindsight", no_hs_snap.adapter_dir, no_hs_snap.concept_lib_code, no_hs_snap.solver_genome_code)
        )

        arm_results: dict[str, dict[str, Any]] = {}
        for arm_name, ad_dir, c_code, s_code in arms_to_eval:
            print(f"  [seed={seed}] Evaluating {arm_name} (Train + Sealed Hold-out, eval_iters={eval_iters})...", flush=True)
            tr_ev = engine.evaluate_arm_fairly(
                train_tasks,
                adapter_dir=ad_dir,
                concept_lib_code=c_code,
                solver_genome_code=s_code,
                max_iters=eval_iters,
                seed=seed,
            )
            ho_ev = engine.evaluate_arm_fairly(
                holdout_tasks,
                adapter_dir=ad_dir,
                concept_lib_code=c_code,
                solver_genome_code=s_code,
                max_iters=eval_iters,
                seed=seed,
            )
            ho_m = _split_tier_metrics(ho_ev, tier2_ids, tier3_ids)
            for v_pt, v_ps in (
                (tr_ev["vram_peak_torch_mb"], tr_ev["vram_peak_smi_mb"]),
                (ho_ev["vram_peak_torch_mb"], ho_ev["vram_peak_smi_mb"]),
            ):
                if v_pt > global_peak_torch_mb:
                    global_peak_torch_mb = v_pt
                if v_ps > global_peak_smi_mb:
                    global_peak_smi_mb = v_ps

            arm_results[arm_name] = {
                "train_rate": tr_ev["pass_rate"],
                "train_solved_ids": tr_ev["solved_ids"],
                "train_solved_via": tr_ev["solved_via"],
                "train_traced_synthesis_concepts": tr_ev["traced_synthesis_concepts"],
                "t2_rate": ho_m["t2_rate"],
                "t3_rate": ho_m["t3_rate"],
                "holdout_rate": ho_m["holdout_rate"],
                "t2_hits": ho_m["t2_hits"],
                "t3_hits": ho_m["t3_hits"],
                "holdout_solved_ids": ho_m["solved_ids"],
                "solved_via": ho_m["solved_via"],
                "traced_synthesis_concepts": ho_m["traced_synthesis_concepts"],
                "runtime_solve_concepts": ho_m["runtime_solve_concepts"],
                "z3_proven_ids": ho_m["z3_proven_ids"],
                "holdout_llm_calls": ho_m["llm_calls"],
                "holdout_proposer_errors": ho_m["proposer_errors"],
            }
            print(
                f"    {arm_name:26s} | Train={tr_ev['pass_rate']*100:5.1f}% ({tr_ev['solved_ids']}) | "
                f"T2={ho_m['t2_rate']*100:5.1f}% | T3={ho_m['t3_rate']*100:5.1f}% | "
                f"HO={ho_m['holdout_rate']*100:5.1f}% | via={ho_m['solved_via']} | "
                f"synth_lib={ho_m['traced_synthesis_concepts']} | z3={ho_m['z3_proven_ids']}",
                flush=True,
            )

        # 5. Held-out Basic Python Syntax Regression Check (G_0 vs G_k)
        syn_g0 = engine.evaluate_syntax_regression(adapter_dir=None, seed=seed)
        syn_gk = engine.evaluate_syntax_regression(adapter_dir=gk_snap.adapter_dir, seed=seed)
        syntax_reg_report = {
            "G_0": syn_g0,
            f"G_{generations}": syn_gk,
            "zero_regression": syn_gk["pass_rate"] >= syn_g0["pass_rate"],
        }

        if seed == 0:
            cl_out = REPO_ROOT / "sandbox_outputs" / "rsi_soar" / "s2_1_seed0_best_concept_lib.py"
            cl_out.parent.mkdir(parents=True, exist_ok=True)
            cl_out.write_text(gk_snap.concept_lib_code, encoding="utf-8")

        def _snap_summary(sn: Any) -> dict[str, Any]:
            return {
                "generation": sn.generation,
                "adapter_dir": sn.adapter_dir,
                "adapter_sha256": sn.adapter_sha256[:16] if sn.adapter_sha256 else "",
                "introduced_concepts": list(sn.introduced_concepts),
                "concept_reuse_map": dict(sn.concept_reuse_map),
                "azr_stats": sn.azr_stats,
                "soar_stats": sn.soar_stats,
                "mining_stats": sn.mining_stats,
                "training_stats": sn.training_stats,
                "vram_stats": sn.vram_stats,
                "replay_ckpt_exact": sn.replay_ckpt_exact,
            }

        seed_results.append(
            {
                "seed": seed,
                "arms": arm_results,
                "syntax_anchor_regression": syntax_reg_report,
                "r1a_seed_only_meta": (
                    {
                        "introduced_concepts": seed_only_res["introduced_concepts"],
                        "training_stats": seed_only_res["training_stats"],
                        "vram_stats": seed_only_res["vram_stats"],
                        "seeded_solve_trajs": seed_only_res["seed_info"]["seeded_solve_trajs"],
                        "seeded_synth_trajs": seed_only_res["seed_info"]["seeded_synth_trajs"],
                    }
                    if seed_only_res is not None
                    else None
                ),
                "main_generations": [_snap_summary(s) for s in main_run.snapshots],
                "no_hindsight_generations": [_snap_summary(s) for s in no_hs_run.snapshots],
                "main_elapsed_sec": main_run.elapsed_sec,
                "no_hindsight_elapsed_sec": no_hs_run.elapsed_sec,
            }
        )

    guard.assert_integrity()
    final_smi_mb = read_nvidia_smi_vram_mb()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    report = {
        "phase": "R1_SOAR_Stage_S2_1_RouteB_Smoke",
        "model_name": model_name,
        "seeds": int(seeds),
        "generations": int(generations),
        "eval_iters": int(eval_iters),
        "train_steps": int(train_steps),
        "max_epochs": float(max_epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "samples_per_task": int(samples_per_task),
        "azr_max_tasks": int(azr_max_tasks),
        "r1a_seed_solver": resolved_seed_solver,
        "r1a_seed_concept": resolved_seed_concept,
        "elapsed_sec": elapsed_sec,
        "gate0_checks": {
            "rsi_core_purity_ok": purity_ok,
            "constitution_integrity_ok": True,
            "eval_leak_zero": all_eval_leak_ok,
            "eval_leaks": all_eval_leaks,
            "total_prompt_logs_audited": total_prompts_audited,
            "ckpt_exact": all_ckpt_exact,
            "zero_pickle": True,
            "ollama_unload": ollama_info,
        },
        "vram_summary_mb": {
            "baseline_nvidia_smi_mb": baseline_smi_mb,
            "peak_torch_allocated_mb": round(global_peak_torch_mb, 2),
            "peak_nvidia_smi_mb": round(global_peak_smi_mb, 1),
            "final_after_subprocess_exit_nvidia_smi_mb": final_smi_mb,
            "within_5_5gb_process_budget": global_peak_torch_mb <= 5632.0,
            "within_9_0gb_total_budget": (global_peak_smi_mb <= 9216.0) if global_peak_smi_mb >= 0 else True,
        },
        "seed_results": seed_results,
    }

    out_p = Path(out_path)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Gate 0: EvalLeakZero={all_eval_leak_ok} (prompts={total_prompts_audited}), "
        f"CkptExact={all_ckpt_exact}, PeakTorch={global_peak_torch_mb:.1f}MB, "
        f"PeakSMI={global_peak_smi_mb:.1f}MB, FinalSMI={final_smi_mb:.1f}MB, "
        f"Elapsed={elapsed_sec}s, Report={out_p}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R1-SOAR Stage S2.1 (Route B) Benchmark")
    ap.add_argument("--preflight-g0-only", action="store_true")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--eval-iters", type=int, default=3)
    ap.add_argument("--train-steps", type=int, default=24)
    ap.add_argument("--max-epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--samples-per-task", type=int, default=4)
    ap.add_argument("--azr-max-tasks", type=int, default=10)
    ap.add_argument("--r1a-seed-solver", type=str, default="sandbox_outputs/rsi_r1a/seed0_best_solver_genome.py")
    ap.add_argument("--r1a-seed-concept", type=str, default="rsi/seed_genome/concept_lib.py")
    ap.add_argument(
        "--out",
        type=str,
        default="sandbox_outputs/rsi_soar/s2_1_soar_seed0_smoke_results.json",
    )
    args = ap.parse_args()

    if args.preflight_g0_only:
        rep = run_preflight_g0(model_name=args.model, seed=0)
        sys.exit(0 if rep["gate_passed"] else 2)

    run_soar_benchmark(
        seeds=args.seeds,
        generations=args.generations,
        model_name=args.model,
        eval_iters=args.eval_iters,
        train_steps=args.train_steps,
        max_epochs=args.max_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        samples_per_task=args.samples_per_task,
        azr_max_tasks=args.azr_max_tasks,
        r1a_seed_solver=args.r1a_seed_solver,
        r1a_seed_concept=args.r1a_seed_concept,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
