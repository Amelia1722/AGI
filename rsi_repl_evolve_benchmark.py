"""NEURO-RSI Policy C Step 1 — 3-Generation REPL × Self-Evolving `concept_lib` Smoke Benchmark (`rsi_repl_evolve_benchmark.py`).

Fair, strictly zero-leak single-seed (`seed = 0`, 3 generations `G_0 -> G_3`) smoke benchmark on
`agy:gemini-3.8-flash-low` (`timeout = 45s`, `max_turns = 4`, tool-call-zero contract):
1. `G_0` (`static_with_repl`): full 16 tasks (Train 8 + Hold-out 8); reuses Train 8 trajectories for Gen 1 Wake.
2. Evolution `Gen 1 -> Gen 2 -> Gen 3`:
   - Wake (Gen 1: AZR 2 tasks + reused `G_0` Train 8; Gen 2-3: Train 8 + AZR 2 tasks)
   - Natural selection pruning (2 consecutive gens with `traced_calls == 0`)
   - Sleep tool extraction (Route A AST miner + Route B lightweight single-tool abstraction) + 5-fold mechanical gate
   - Zero-`pickle` JSON + SHA-256 checkpoint roundtrip (`CkptExact == True`)
   - Sealed Hold-out (8 tasks) evaluation (reuses prior Hold-out result if `concept_lib` & cards are identical)
3. `ablation_no_concept_lib`: strips evolved `concept_lib` & tool cards back to `G_0` and runs fresh Hold-out (8 tasks).
4. `random_mutation_dgm_like`: identical 3-gen Sleep budget with 5-fold usefulness filter & pruning DISABLED,
   then runs fresh Hold-out (8 tasks).

Saves raw results to `sandbox_outputs/rsi_repl/step1_evolve_seed0.json` and evolved library to
`sandbox_outputs/rsi_repl/step1_concept_lib_g3.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.causal_mutator import _invoke_agy_raw
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import unload_all_ollama_models
from rsi.math_algo_arena import MathAlgoArena
from rsi.repl_tool_evolver import (
    accept_random_tool_candidate,
    build_tool_abstraction_prompt,
    generate_generation_azr_tasks,
    init_tool_evolution_state,
    run_sleep_tool_evolution,
    update_usage_and_prune,
    verify_checkpoint_exact,
)
from rsi.rsi_engine import load_seed_genome_codes
from rsi.scientific_repl import extract_repl_code_block, run_scientific_repl_wave_batch
from rsi.task_protocol import ArenaTask

_AGY_TOOL_ZERO_CONTRACT = (
    "STRICT CONTRACT: Output ONLY plain text containing a single fenced Python code block. "
    "Do NOT call any tools, shell commands, or file operations. "
    "No prose and no long # comments.\n\n"
)


def _summarize_arm_records(
    arm_name: str,
    *,
    train_records: Sequence[dict[str, Any]] | None,
    holdout_records: Sequence[dict[str, Any]],
    promoted_tools: Sequence[str] = (),
    pruned_tools: Sequence[str] = (),
    active_tools: Sequence[str] = (),
    elapsed_sec: float = 0.0,
    extra_proposer_errors: int = 0,
    holdout_reused_identical: bool = False,
) -> dict[str, Any]:
    def _rate(rs: Sequence[dict[str, Any]]) -> float:
        return round(sum(1 for x in rs if x["passed"]) / max(1, len(rs)), 4)

    t2_rs = [r for r in holdout_records if int(r["tier"]) == 2]
    t3_rs = [r for r in holdout_records if int(r["tier"]) == 3]
    ho_r = _rate(holdout_records)
    t2_r = _rate(t2_rs)
    t3_r = _rate(t3_rs)

    train_r = _rate(train_records) if train_records else None
    t0_r = _rate([r for r in (train_records or []) if int(r["tier"]) == 0]) if train_records else None
    t1_r = _rate([r for r in (train_records or []) if int(r["tier"]) == 1]) if train_records else None

    all_eval = list(train_records or []) + list(holdout_records)
    ho_solved = [r["task_id"] for r in holdout_records if r["passed"]]
    tr_solved = [r["task_id"] for r in (train_records or []) if r["passed"]]
    ho_z3 = [r["task_id"] for r in holdout_records if r["passed"] and r["z3_proven"]]
    tr_z3 = [r["task_id"] for r in (train_records or []) if r["passed"] and r["z3_proven"]]

    traced_ho_total = sum(len(r.get("traced_repl_concept_calls") or []) for r in holdout_records)
    traced_ho_tasks = sum(1 for r in holdout_records if (r.get("traced_repl_concept_calls") or []))
    runtime_ho_total = sum(len(r.get("runtime_solve_concept_calls") or []) for r in holdout_records)
    runtime_ho_tasks = sum(1 for r in holdout_records if (r.get("runtime_solve_concept_calls") or []))

    traced_all_total = sum(len(r.get("traced_repl_concept_calls") or []) for r in all_eval)
    traced_all_tasks = sum(1 for r in all_eval if (r.get("traced_repl_concept_calls") or []))
    runtime_all_total = sum(len(r.get("runtime_solve_concept_calls") or []) for r in all_eval)
    runtime_all_tasks = sum(1 for r in all_eval if (r.get("runtime_solve_concept_calls") or []))

    proposer_errs = int(extra_proposer_errors) + sum(int(r.get("proposer_errors", 0)) for r in all_eval)

    per_holdout = [
        {
            "task_id": r["task_id"],
            "tier": r["tier"],
            "passed": r["passed"],
            "z3_proven": r["z3_proven"],
            "failure_category": r["failure_category"],
            "turns_used": r["turns_used"],
            "probe_turns": r["probe_turns"],
            "valid_probe_turns": r["valid_probe_turns"],
            "hypothesis_turns": r["hypothesis_turns"],
            "best_train_passed": r["best_train_passed"],
            "train_total": r["train_total"],
            "traced_repl_concept_calls": list(r.get("traced_repl_concept_calls") or []),
            "runtime_solve_concept_calls": list(r.get("runtime_solve_concept_calls") or []),
            "proposer_errors": r["proposer_errors"],
        }
        for r in holdout_records
    ]

    # Collect representative Hold-out transcripts where evolved `concept_lib` was actually traced
    tool_used_transcripts = [
        {
            "task_id": r["task_id"],
            "tier": r["tier"],
            "passed": r["passed"],
            "z3_proven": r["z3_proven"],
            "turns_used": r["turns_used"],
            "best_train_passed": r["best_train_passed"],
            "train_total": r["train_total"],
            "traced_repl_concept_calls": list(r.get("traced_repl_concept_calls") or []),
            "runtime_solve_concept_calls": list(r.get("runtime_solve_concept_calls") or []),
            "transcript": r["transcript"],
        }
        for r in holdout_records
        if (r.get("traced_repl_concept_calls") or []) or (r.get("runtime_solve_concept_calls") or [])
    ]

    return {
        "arm": arm_name,
        "rates": {
            "T0": t0_r,
            "T1": t1_r,
            "Train": train_r,
            "T2": t2_r,
            "T3": t3_r,
            "Holdout": ho_r,
        },
        "train_solved_ids": tr_solved,
        "holdout_solved_ids": ho_solved,
        "solved_ids": tr_solved + ho_solved,
        "z3_proven_ids": tr_z3 + ho_z3,
        "z3_proven_count": len(tr_z3) + len(ho_z3),
        "holdout_z3_proven_count": len(ho_z3),
        "traced_repl_concept_calls": {
            "holdout_total": traced_ho_total,
            "holdout_tasks": traced_ho_tasks,
            "all_total": traced_all_total,
            "all_tasks": traced_all_tasks,
        },
        "runtime_solve_concept_calls": {
            "holdout_total": runtime_ho_total,
            "holdout_tasks": runtime_ho_tasks,
            "all_total": runtime_all_total,
            "all_tasks": runtime_all_tasks,
        },
        "promoted_tools": list(promoted_tools),
        "pruned_tools": list(pruned_tools),
        "active_tools": list(active_tools),
        "proposer_errors": proposer_errs,
        "elapsed_sec": round(elapsed_sec, 2),
        "holdout_reused_identical_concept_lib": bool(holdout_reused_identical),
        "per_holdout_task": per_holdout,
        "holdout_tool_used_transcripts": tool_used_transcripts[:3],
    }


def run_step1_evolve_benchmark(
    *,
    seed: int = 0,
    generations: int = 3,
    max_turns: int = 4,
    azr_per_gen: int = 2,
    sleep_proposals_per_gen: int = 2,
    agy_model: str = "gemini-3.8-flash-low",
    agy_timeout: float = 45.0,
    out_dir: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_repl",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    unload_all_ollama_models()

    purity_ok, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not purity_ok:
        raise RuntimeError(f"Gate 0 purity violation: {purity_viols}")

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()

    arena = MathAlgoArena()
    split = arena.build_split(seed=seed)
    split.assert_zero_overlap()
    train_tasks = list(split.train_tasks)
    holdout_tasks = list(split.holdout_tasks)
    holdout_fps = {t.view.train_fingerprint for t in holdout_tasks}

    seed_concept_code, _ = load_seed_genome_codes(REPO_ROOT)
    judge = ConstitutionalJudge()
    out_root = Path(out_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    all_prompt_logs: list[str] = []
    all_azr_overlap_count = 0
    all_azr_ids: list[str] = []
    ckpt_records: list[dict[str, Any]] = []
    agy_err_samples: list[str] = []

    def _agy_call_one(prompt: str, tag: str = "") -> str:
        ok, raw, err = _invoke_agy_raw(
            _AGY_TOOL_ZERO_CONTRACT + prompt,
            model=agy_model,
            timeout_sec=float(agy_timeout),
        )
        if not ok and err and len(agy_err_samples) < 20:
            agy_err_samples.append(f"{tag}:{err}")
        return raw if ok else ""

    def _run_repl_batch(
        tasks: Sequence[ArenaTask],
        *,
        concept_lib_code: str,
        evolved_names: Sequence[str],
        tool_cards: Sequence[str],
        tag: str,
    ) -> list[dict[str, Any]]:
        def _batch_gen(prompts: list[str], turn_idx: int) -> list[str]:
            return [_agy_call_one(p, f"{tag}_t{turn_idx}") for p in prompts]

        recs = run_scientific_repl_wave_batch(
            list(tasks),
            _batch_gen,
            judge=judge,
            concept_lib_code=concept_lib_code,
            evolved_concept_names=evolved_names,
            concept_tool_cards=tool_cards,
            max_turns=int(max_turns),
            timeout_sec=3.0,
        )
        for r in recs:
            all_prompt_logs.extend(r["prompt_logs"])
        return recs

    print(
        f"=== NEURO-RSI Policy C Step 1: 3-Gen REPL × Tool Evolution Smoke "
        f"(seed={seed}, gens={generations}, model=agy:{agy_model}, timeout={int(agy_timeout)}s) ===",
        flush=True,
    )

    arms_summary: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. G_0 (static_with_repl): Train 8 + Hold-out 8
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("  [1/4] Running G_0 (static_with_repl: Train 8 + Hold-out 8)...", flush=True)
    g0_train_recs = _run_repl_batch(
        train_tasks,
        concept_lib_code=seed_concept_code,
        evolved_names=(),
        tool_cards=(),
        tag="G0_tr",
    )
    g0_ho_recs = _run_repl_batch(
        holdout_tasks,
        concept_lib_code=seed_concept_code,
        evolved_names=(),
        tool_cards=(),
        tag="G0_ho",
    )
    arms_summary["G_0"] = _summarize_arm_records(
        "G_0",
        train_records=g0_train_recs,
        holdout_records=g0_ho_recs,
        elapsed_sec=time.perf_counter() - t0,
    )
    s0 = arms_summary["G_0"]
    print(
        f"    -> G_0: Train={s0['rates']['Train']*100:5.1f}% | HO={s0['rates']['Holdout']*100:5.1f}% "
        f"(T2={s0['rates']['T2']*100:.0f}%, T3={s0['rates']['T3']*100:.0f}%) | Z3={s0['z3_proven_count']} | "
        f"HO_solved={s0['holdout_solved_ids']} | {s0['elapsed_sec']}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Evolution: Gen 1 -> Gen 2 -> Gen 3 (Strictly Train + AZR only!)
    # ------------------------------------------------------------------
    evo_state = init_tool_evolution_state(seed_concept_code)
    seen_azr_fps: set[str] = set()
    prev_eval_key = (seed_concept_code, ())
    prev_ho_recs = g0_ho_recs
    last_train_recs = g0_train_recs
    wake_records_by_gen: dict[int, list[dict[str, Any]]] = {}

    for gen in range(1, int(generations) + 1):
        tg = time.perf_counter()
        print(f"  [2/4] Evolution Gen {gen}/{generations} (active_tools={evo_state.active_tool_names()})...", flush=True)

        solved_codes = [str(r.get("final_solve_code") or "") for r in last_train_recs if r.get("passed")]
        azr_tasks = generate_generation_azr_tasks(
            solved_codes,
            seed=seed,
            gen=gen,
            holdout_fingerprints=holdout_fps,
            seen_azr_fingerprints=seen_azr_fps,
            num_tasks=int(azr_per_gen),
        )
        for at in azr_tasks:
            all_azr_ids.append(at.view.task_id)
            if at.view.train_fingerprint in holdout_fps:
                all_azr_overlap_count += 1

        if gen == 1:
            gen_train_recs = list(g0_train_recs)
        else:
            gen_train_recs = _run_repl_batch(
                train_tasks,
                concept_lib_code=evo_state.concept_lib_code,
                evolved_names=evo_state.active_tool_names(),
                tool_cards=evo_state.active_tool_cards(),
                tag=f"G{gen}_tr",
            )
        gen_azr_recs = (
            _run_repl_batch(
                azr_tasks,
                concept_lib_code=evo_state.concept_lib_code,
                evolved_names=evo_state.active_tool_names(),
                tool_cards=evo_state.active_tool_cards(),
                tag=f"G{gen}_azr",
            )
            if azr_tasks
            else []
        )

        wake_recs = list(gen_train_recs) + list(gen_azr_recs)
        wake_records_by_gen[gen] = wake_recs
        last_train_recs = gen_train_recs

        # Natural selection pruning on Train+AZR Wake usage ONLY
        pruned_now = update_usage_and_prune(evo_state, wake_recs, current_gen=gen)

        # Sleep: AST extraction + lightweight LLM tool abstraction + 5-fold mechanical gate
        sleep_res = run_sleep_tool_evolution(
            evo_state,
            wake_recs,
            list(train_tasks) + list(azr_tasks),
            current_gen=gen,
            propose_tool_fn=lambda p, idx, _g=gen: _agy_call_one(p, f"G{gen}_sleep_{idx}"),
            llm_proposals=int(sleep_proposals_per_gen),
            prompt_log_sink=all_prompt_logs,
        )

        # Checkpoint roundtrip verification (`CkptExact == True`)
        ckpt_path = out_root / f"step1_ckpt_g{gen}.json"
        ckpt_exact, ckpt_sha = verify_checkpoint_exact(evo_state, ckpt_path)
        ckpt_records.append({"gen": gen, "path": str(ckpt_path), "exact": ckpt_exact, "sha256": ckpt_sha[:12]})

        # Sealed Hold-out evaluation (skip redundant run ONLY if concept_lib & cards are identical)
        cur_eval_key = (evo_state.concept_lib_code, tuple(evo_state.active_tool_cards()))
        if cur_eval_key == prev_eval_key:
            gen_ho_recs = prev_ho_recs
            reused_ho = True
        else:
            gen_ho_recs = _run_repl_batch(
                holdout_tasks,
                concept_lib_code=evo_state.concept_lib_code,
                evolved_names=evo_state.active_tool_names(),
                tool_cards=evo_state.active_tool_cards(),
                tag=f"G{gen}_ho",
            )
            prev_eval_key = cur_eval_key
            prev_ho_recs = gen_ho_recs
            reused_ho = False

        arms_summary[f"G_{gen}"] = _summarize_arm_records(
            f"G_{gen}",
            train_records=gen_train_recs,
            holdout_records=gen_ho_recs,
            promoted_tools=sleep_res["promoted"],
            pruned_tools=pruned_now,
            active_tools=evo_state.active_tool_names(),
            elapsed_sec=time.perf_counter() - tg,
            extra_proposer_errors=int(sleep_res["proposer_errors"]),
            holdout_reused_identical=reused_ho,
        )
        sg = arms_summary[f"G_{gen}"]
        print(
            f"    -> G_{gen}: Train={sg['rates']['Train']*100:5.1f}% | HO={sg['rates']['Holdout']*100:5.1f}% "
            f"(T2={sg['rates']['T2']*100:.0f}%, T3={sg['rates']['T3']*100:.0f}%) | "
            f"promoted={sleep_res['promoted']} | pruned={pruned_now} | "
            f"traced_HO={sg['traced_repl_concept_calls']['holdout_total']}({sg['traced_repl_concept_calls']['holdout_tasks']}t) | "
            f"reused_HO={reused_ho} | CkptExact={ckpt_exact} | {sg['elapsed_sec']}s",
            flush=True,
        )

    # Save evolved G_3 concept_lib.py artifact
    g3_lib_path = out_root / "step1_concept_lib_g3.py"
    g3_lib_path.write_text(evo_state.concept_lib_code, encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. ablation_no_concept_lib: fresh Hold-out (8 tasks) with G_0 only
    # ------------------------------------------------------------------
    t_ab = time.perf_counter()
    print("  [3/4] Running ablation_no_concept_lib (fresh Hold-out 8 tasks, concept_lib stripped to G_0)...", flush=True)
    ab_ho_recs = _run_repl_batch(
        holdout_tasks,
        concept_lib_code=seed_concept_code,
        evolved_names=(),
        tool_cards=(),
        tag="ablation_ho",
    )
    arms_summary["ablation_no_concept_lib"] = _summarize_arm_records(
        "ablation_no_concept_lib",
        train_records=None,
        holdout_records=ab_ho_recs,
        elapsed_sec=time.perf_counter() - t_ab,
    )
    sab = arms_summary["ablation_no_concept_lib"]
    print(
        f"    -> ablation_no_concept_lib: HO={sab['rates']['Holdout']*100:5.1f}% "
        f"(T2={sab['rates']['T2']*100:.0f}%, T3={sab['rates']['T3']*100:.0f}%) | "
        f"HO_solved={sab['holdout_solved_ids']} | {sab['elapsed_sec']}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. random_mutation_dgm_like: same 3-gen Sleep budget, NO 5-gate filter
    # ------------------------------------------------------------------
    t_rnd = time.perf_counter()
    print("  [4/4] Running random_mutation_dgm_like (3-gen unfiltered Sleep + Hold-out 8 tasks)...", flush=True)
    rnd_state = init_tool_evolution_state(seed_concept_code)
    rnd_sleep_errs = 0
    rnd_promoted: list[str] = []
    for gen in range(1, int(generations) + 1):
        w_recs = wake_records_by_gen.get(gen) or g0_train_recs
        for p_idx in range(int(sleep_proposals_per_gen)):
            prompt = build_tool_abstraction_prompt(
                w_recs,
                list(rnd_state.tools.keys()),
                proposal_idx=p_idx + gen + 10,
            )
            all_prompt_logs.append(prompt)
            raw = _agy_call_one(prompt, f"rnd_g{gen}_s{p_idx}")
            if not raw.strip():
                rnd_sleep_errs += 1
                continue
            cand_code = extract_repl_code_block(raw)
            ar = accept_random_tool_candidate(rnd_state, cand_code, gen=gen)
            if ar.get("accepted"):
                rnd_promoted.append(str(ar["fn_name"]))

    rnd_ho_recs = _run_repl_batch(
        holdout_tasks,
        concept_lib_code=rnd_state.concept_lib_code,
        evolved_names=rnd_state.active_tool_names(),
        tool_cards=rnd_state.active_tool_cards(),
        tag="random_ho",
    )
    arms_summary["random_mutation_dgm_like"] = _summarize_arm_records(
        "random_mutation_dgm_like",
        train_records=None,
        holdout_records=rnd_ho_recs,
        promoted_tools=rnd_promoted,
        pruned_tools=[],
        active_tools=rnd_state.active_tool_names(),
        elapsed_sec=time.perf_counter() - t_rnd,
        extra_proposer_errors=rnd_sleep_errs,
    )
    srnd = arms_summary["random_mutation_dgm_like"]
    print(
        f"    -> random_mutation_dgm_like: HO={srnd['rates']['Holdout']*100:5.1f}% "
        f"(T2={srnd['rates']['T2']*100:.0f}%, T3={srnd['rates']['T3']*100:.0f}%) | "
        f"active={rnd_state.active_tool_names()} | traced_HO={srnd['traced_repl_concept_calls']['holdout_total']} | "
        f"{srnd['elapsed_sec']}s",
        flush=True,
    )

    leak_ok, eval_leaks = verify_zero_eval_leak(all_prompt_logs, holdout_tasks)
    guard.assert_integrity()
    final_ol = unload_all_ollama_models()
    all_ckpt_exact = all(bool(c["exact"]) for c in ckpt_records)
    elapsed_total = round(time.perf_counter() - t_all, 2)

    report = {
        "phase": "R1_SOAR_PolicyC_Step1_Evolve_Smoke",
        "seed": int(seed),
        "generations": int(generations),
        "max_turns": int(max_turns),
        "backend": f"agy:{agy_model}",
        "timeout_sec": float(agy_timeout),
        "elapsed_sec": elapsed_total,
        "gate0_checks": {
            "rsi_core_purity_ok": purity_ok,
            "constitution_integrity_ok": True,
            "eval_leak_zero": leak_ok,
            "eval_leaks": eval_leaks,
            "total_prompt_logs_audited": len(all_prompt_logs),
            "azr_tasks_generated": all_azr_ids,
            "azr_holdout_overlap_count": all_azr_overlap_count,
            "ckpt_exact_all": all_ckpt_exact,
            "ckpt_records": ckpt_records,
            "ollama_ps_final_mb": float(final_ol.get("ollama_ps_vram_mb", -1.0)),
        },
        "arms": arms_summary,
        "evolved_g3_concept_lib": {
            "path": str(g3_lib_path),
            "active_tools": {
                k: {
                    "signature": v.signature,
                    "card": v.card,
                    "introduced_gen": v.introduced_gen,
                    "source_route": v.source_route,
                    "total_traced_uses": v.total_traced_uses,
                    "zero_use_streak": v.zero_use_streak,
                    "verified_tasks_count": v.verified_tasks_count,
                    "distinct_outputs_count": v.distinct_outputs_count,
                    "max_case_sec": v.max_case_sec,
                }
                for k, v in evo_state.tools.items()
            },
            "promotion_log": evo_state.promotion_log,
            "pruning_log": evo_state.pruning_log,
            "rejection_log": evo_state.rejection_log,
        },
        "random_control_tools": {
            "active_tools": rnd_state.active_tool_names(),
            "cards": rnd_state.active_tool_cards(),
            "promotion_log": rnd_state.promotion_log,
        },
        "agy_error_samples": agy_err_samples,
    }

    out_json = out_root / f"step1_evolve_seed{int(seed)}.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Gate 0: EvalLeakZero={leak_ok} (prompts={len(all_prompt_logs)}), Overlap={all_azr_overlap_count}, "
        f"CkptExact={all_ckpt_exact}, Elapsed={elapsed_total}s, Report={out_json}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Policy C Step 1 3-Gen REPL Tool Evolution Smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--azr-per-gen", type=int, default=2)
    ap.add_argument("--sleep-proposals", type=int, default=2)
    ap.add_argument("--agy-model", type=str, default="gemini-3.8-flash-low")
    ap.add_argument("--agy-timeout", type=float, default=45.0)
    ap.add_argument("--out-dir", type=str, default="sandbox_outputs/rsi_repl")
    args = ap.parse_args()
    run_step1_evolve_benchmark(
        seed=args.seed,
        generations=args.generations,
        max_turns=args.max_turns,
        azr_per_gen=args.azr_per_gen,
        sleep_proposals_per_gen=args.sleep_proposals,
        agy_model=args.agy_model,
        agy_timeout=args.agy_timeout,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
