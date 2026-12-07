"""NEURO-AIF Step 6B — 5-Seed Benchmark: OS-Isolated Tool Synthesis, OR-Tools/Z3 Dual-Falsification & D3 Sleep.

Compares 4 fair conditions across 5 independent seeds with 95% bootstrap CI and pass^3:
1. `single_pass_no_dual_falsify`
2. `fixed_enum_baseline`
3. `no_rag_ablation`
4. `step6b_full`
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.solver_dual_falsifier import Lean4OraclePlugin
from core.tool_synthesis_agent import Step6BToolSynthesisAgent
from envs.step6b_code_opt_benchmark_suite import (
    build_code_synthesis_suite,
    build_optimization_suite,
    run_d3_aging_stress_suite,
)

CONDITIONS: tuple[str, ...] = (
    "single_pass_no_dual_falsify",
    "fixed_enum_baseline",
    "no_rag_ablation",
    "step6b_full",
)


def bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1 or float(arr.std()) == 0.0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _make_agent(cond: str) -> Step6BToolSynthesisAgent:
    if cond == "single_pass_no_dual_falsify":
        return Step6BToolSynthesisAgent(mode=cond, use_rag=False, enable_dual_falsification=False)
    if cond == "fixed_enum_baseline":
        return Step6BToolSynthesisAgent(mode=cond, use_rag=False, enable_dual_falsification=True)
    if cond == "no_rag_ablation":
        return Step6BToolSynthesisAgent(mode=cond, use_rag=False, enable_dual_falsification=True)
    return Step6BToolSynthesisAgent(mode="step6b_full", use_rag=True, enable_dual_falsification=True)


def run_benchmark(*, num_seeds: int = 5, verbose: bool = True) -> dict[str, Any]:
    t_start = time.perf_counter()
    seeds = list(range(int(num_seeds)))

    total_overlap = 0
    freeze_all_exact = True
    ckpt_all_exact = True

    metrics: dict[str, dict[str, list[float]]] = {
        c: {
            "opt_verified": [],
            "opt_silent_wrong": [],
            "opt_lo_verified": [],
            "opt_rh_verified": [],
            "opt_iters": [],
            "code_verified": [],
            "code_lo_verified": [],
            "code_rh_verified": [],
            "code_iters": [],
            "all_verified": [],
            "pass_cubed_opt": [],
            "pass_cubed_code": [],
        }
        for c in CONDITIONS
    }

    sandbox_tmp_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_tmp_root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        opt_tr, opt_lo, opt_rh, ov_opt = build_optimization_suite(seed)
        code_tr, code_lo, code_rh, ov_code = build_code_synthesis_suite(seed)
        total_overlap += ov_opt + ov_code

        for cond in CONDITIONS:
            agent = _make_agent(cond)

            # 1. Training phase (populates VerifiedSkillStructuralRAG + D3 sleep compression for step6b_full)
            if cond == "step6b_full":
                agent.set_eval_frozen(False)
                for t in opt_tr:
                    agent.solve_optimization_task(
                        task_id=t.task_id,
                        regime=t.regime,
                        spec=t.spec,
                        noisy_draft_constraints=t.noisy_draft_constraints,
                        clause_catalog=t.clause_catalog,
                    )
                for ct in code_tr:
                    agent.solve_code_synthesis_task(
                        task_id=ct.task_id,
                        regime=ct.regime,
                        train_examples=ct.train_examples,
                        test_examples=ct.test_examples,
                    )
                agent.run_sleep_compression()

                # Verify zero-pickle safe_checkpoint roundtrip (seed 0)
                if seed == 0:
                    snap_before = agent.get_long_term_state_snapshot()
                    with tempfile.TemporaryDirectory(dir=sandbox_tmp_root, prefix="ckpt_") as td:
                        cp = Path(td) / "step6b.safe.ckpt"
                        agent.save_checkpoint(cp)
                        reloaded = _make_agent(cond)
                        reloaded.load_checkpoint(cp)
                        if reloaded.get_long_term_state_snapshot() != snap_before:
                            ckpt_all_exact = False
                        agent = reloaded

            # 2. Frozen Evaluation Phase (strictly FreezeBitExact == True!)
            agent.set_eval_frozen(True)
            snap_eval_before = agent.get_long_term_state_snapshot()

            lo_opt_res = [
                agent.solve_optimization_task(
                    task_id=t.task_id,
                    regime=t.regime,
                    spec=t.spec,
                    noisy_draft_constraints=t.noisy_draft_constraints,
                    clause_catalog=t.clause_catalog,
                )
                for t in opt_lo
            ]
            rh_opt_res = [
                agent.solve_optimization_task(
                    task_id=t.task_id,
                    regime=t.regime,
                    spec=t.spec,
                    noisy_draft_constraints=t.noisy_draft_constraints,
                    clause_catalog=t.clause_catalog,
                )
                for t in opt_rh
            ]
            all_opt = lo_opt_res + rh_opt_res

            lo_code_res = [
                agent.solve_code_synthesis_task(
                    task_id=ct.task_id,
                    regime=ct.regime,
                    train_examples=ct.train_examples,
                    test_examples=ct.test_examples,
                )
                for ct in code_lo
            ]
            rh_code_res = [
                agent.solve_code_synthesis_task(
                    task_id=ct.task_id,
                    regime=ct.regime,
                    train_examples=ct.train_examples,
                    test_examples=ct.test_examples,
                )
                for ct in code_rh
            ]
            all_code = lo_code_res + rh_code_res

            snap_eval_after = agent.get_long_term_state_snapshot()
            if snap_eval_after != snap_eval_before:
                freeze_all_exact = False

            m = metrics[cond]
            for r in all_opt:
                m["opt_verified"].append(1.0 if r.verified_solved else 0.0)
                m["opt_silent_wrong"].append(1.0 if r.silent_wrong else 0.0)
                m["opt_iters"].append(float(r.iterations))
                m["all_verified"].append(1.0 if r.verified_solved else 0.0)
            for r in lo_opt_res:
                m["opt_lo_verified"].append(1.0 if r.verified_solved else 0.0)
            for r in rh_opt_res:
                m["opt_rh_verified"].append(1.0 if r.verified_solved else 0.0)

            for r in all_code:
                m["code_verified"].append(1.0 if r.verified_solved else 0.0)
                m["code_iters"].append(float(r.iterations))
                m["all_verified"].append(1.0 if r.verified_solved else 0.0)
            for r in lo_code_res:
                m["code_lo_verified"].append(1.0 if r.verified_solved else 0.0)
            for r in rh_code_res:
                m["code_rh_verified"].append(1.0 if r.verified_solved else 0.0)

            # Seed-level pass^3 proxy: cubic reliability of per-seed solve rate
            seed_opt_p = sum(1.0 for r in all_opt if r.verified_solved) / float(max(1, len(all_opt)))
            seed_code_p = sum(1.0 for r in all_code if r.verified_solved) / float(max(1, len(all_code)))
            m["pass_cubed_opt"].append(seed_opt_p ** 3)
            m["pass_cubed_code"].append(seed_code_p ** 3)

    d3_report = run_d3_aging_stress_suite(max_bank_size=18)
    lean4_status = Lean4OraclePlugin().status_report()

    summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        m = metrics[cond]
        opt_m, opt_lo_ci, opt_hi_ci = bootstrap_ci(m["opt_verified"])
        sw_m, sw_lo, sw_hi = bootstrap_ci(m["opt_silent_wrong"])
        opt_rh_m, _, _ = bootstrap_ci(m["opt_rh_verified"])
        opt_it_m, _, _ = bootstrap_ci(m["opt_iters"])
        code_m, code_lo_ci, code_hi_ci = bootstrap_ci(m["code_verified"])
        code_rh_m, _, _ = bootstrap_ci(m["code_rh_verified"])
        code_it_m, _, _ = bootstrap_ci(m["code_iters"])
        all_m, all_lo, all_hi = bootstrap_ci(m["all_verified"])
        p3_opt = float(np.mean(m["pass_cubed_opt"]))
        p3_code = float(np.mean(m["pass_cubed_code"]))
        summary[cond] = {
            "opt_verified": round(opt_m, 4),
            "opt_ci95": [round(opt_lo_ci, 4), round(opt_hi_ci, 4)],
            "opt_silent_wrong": round(sw_m, 4),
            "opt_silent_wrong_ci95": [round(sw_lo, 4), round(sw_hi, 4)],
            "opt_rule_holdout": round(opt_rh_m, 4),
            "opt_mean_iters": round(opt_it_m, 3),
            "code_verified": round(code_m, 4),
            "code_ci95": [round(code_lo_ci, 4), round(code_hi_ci, 4)],
            "code_rule_holdout": round(code_rh_m, 4),
            "code_mean_iters": round(code_it_m, 3),
            "overall_verified": round(all_m, 4),
            "overall_ci95": [round(all_lo, 4), round(all_hi, 4)],
            "pass3_opt": round(p3_opt, 4),
            "pass3_code": round(p3_code, 4),
        }

    full = summary["step6b_full"]
    sp = summary["single_pass_no_dual_falsify"]
    fe = summary["fixed_enum_baseline"]
    nr = summary["no_rag_ablation"]

    gates = {
        "silent_wrong_zero": full["opt_silent_wrong"] == 0.0 and sp["opt_silent_wrong"] >= 0.30,
        "opt_verified_ge_90": full["opt_verified"] >= 0.90 and full["opt_rule_holdout"] >= 0.90,
        "code_verified_ge_90": full["code_verified"] >= 0.90 and full["code_rule_holdout"] >= 0.90,
        "beats_fixed_enum": full["overall_verified"] > fe["overall_verified"],
        "rag_fewer_iters": (full["opt_mean_iters"] < nr["opt_mean_iters"]) and (full["code_mean_iters"] < nr["code_mean_iters"]),
        "d3_compression_pass": (
            d3_report["post_sleep_skills"] <= d3_report["max_bank_size"]
            and d3_report["max_retrieval_ms"] < 5.0
            and d3_report["stale_pollution_rate"] == 0.0
        ),
        "invariants_pass": (total_overlap == 0 and freeze_all_exact and ckpt_all_exact),
    }

    report = {
        "num_seeds": int(num_seeds),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "overlap": total_overlap,
        "freeze_bit_exact": freeze_all_exact,
        "ckpt_exact": ckpt_all_exact,
        "lean4_plugin": lean4_status,
        "d3_aging_stress": d3_report,
        "summary": summary,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }

    if verbose:
        print(
            f"\n=== NEURO-AIF Step 6B Benchmark ({num_seeds} seeds, Overlap={total_overlap}, "
            f"FreezeBitExact={freeze_all_exact}, CkptExact={ckpt_all_exact}, Elapsed={report['elapsed_sec']}s) ==="
        )
        hdr = f"{'Condition':<28} | {'OptVer':>7} {'95%CI':>15} | {'SilWrng':>7} | {'OptRH':>6} | {'OptIt':>5} | {'CodeVer':>7} | {'CodeRH':>6} | {'CodIt':>5} | {'pass^3(O/C)':>11}"
        print(hdr)
        print("-" * len(hdr))
        for cond in CONDITIONS:
            s = summary[cond]
            ci_s = f"[{s['opt_ci95'][0]*100:4.1f},{s['opt_ci95'][1]*100:5.1f}]"
            p3_s = f"{s['pass3_opt']*100:4.0f}%/{s['pass3_code']*100:4.0f}%"
            print(
                f"{cond:<28} | {s['opt_verified']*100:6.1f}% {ci_s:>15} | {s['opt_silent_wrong']*100:6.1f}% | "
                f"{s['opt_rule_holdout']*100:5.1f}% | {s['opt_mean_iters']:5.2f} | {s['code_verified']*100:6.1f}% | "
                f"{s['code_rule_holdout']*100:5.1f}% | {s['code_mean_iters']:5.2f} | {p3_s:>11}"
            )
        print(
            f"\nD3 Sleep Stress: {d3_report['initial_skills']} -> {d3_report['post_sleep_skills']}/{d3_report['max_bank_size']} skills "
            f"(dedup={d3_report['dedup_merged']}, pruned={d3_report['pruned_count']}, logs_cleared={d3_report['raw_logs_cleared']}, "
            f"max_ret={d3_report['max_retrieval_ms']:.3f}ms, stale_pollution={d3_report['stale_pollution_rate']*100:.1f}%)"
        )
        print(f"Lean4 Plugin: available={lean4_status['available']} (optional)")
        print(f"Gates: {gates}")
        print(f"VERDICT: {'PASS' if report['all_gates_pass'] else 'FAIL'}")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEURO-AIF Step 6B Tool Synthesis & Solver Dual-Falsification Benchmark")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    rep = run_benchmark(num_seeds=args.seeds, verbose=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
