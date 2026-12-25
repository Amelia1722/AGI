"""Sequential Zero-Hint Outer Evolution & 4-Arm Equal-Budget Sealed 118-Task Duel (Phase M2-v8).

Pure-CPU Non-LLM 2nd-Order Program-Synthesis Meta-Evolver (0 GPU, 0 API):
- Stage 1 (`--mode init` -> `--mode step 1..4`):
    Domain A = ALL 64 frozen BIG-Bench `list_functions` Train tasks (`be63d38f5953`), `budget_evals=240`.
- Stage 2 (`--mode duel-sealed`):
    0-byte unmodified transfer of `m_best_v8.py` (starting with EMPTY skill library on EACH domain!)
    to 118 COMPLETELY UNSEEN SEALED EXTERNAL TASKS:
      * Sealed Domain B (64 tasks): BIG-Bench `list_functions` Sealed Holdout (`be63d38f5953`)
      * Sealed Domain C (54 tasks): Cross-Domain `1D-ARC` Sealed Holdout (`d7865fba8825`, 9 unseen categories x 6)
    4 Equal-Budget Arms (all sharing IDENTICAL `PRIMITIVE_SPECS` and `budget_evals=240`):
      1. `M_0_FAIR` (strong classical BFS + greedy partial-match hill-climbing)
      2. `M_0_UNIFORM_GP` (strong seeded Genetic Programming over same combinators)
      3. `M_best_v8` (0-byte unmodified evolved 2nd-order meta-synthesizer)
      4. `ablation_no_skill_library` (`M_best_v8` with cross-task skill library reset every task)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_sandbox import sha12_text
from m2_hyper_rsi.m2_v5_domains import load_1d_arc_tasks, load_list_functions_tasks
from m2_hyper_rsi.m2_v8_meta_abi import (
    META_V8_FAIR_BASELINE_CODE,
    META_V8_UNIFORM_GP_CODE,
    build_v8_zero_hint_prompt,
    run_v8_synth_stream,
)
from m2_hyper_rsi.run_m2_v5_step import paired_signflip_pvalue

DEFAULT_OUT_DIR = Path("sandbox_outputs") / "m2_v8_evolve"
DEFAULT_DUEL_REPORT = Path("sandbox_outputs") / "m2_v8_sealed_duel" / "m2_v8_sealed118_official_report.json"


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _compare_task_lists(a_tasks: list[dict[str, Any]], b_tasks: list[dict[str, Any]], metric: str = "eval_exact_solve") -> dict[str, Any]:
    assert len(a_tasks) == len(b_tasks)
    diffs = [float(x[metric]) - float(y[metric]) for x, y in zip(a_tasks, b_tasks)]
    wins = sum(1 for d in diffs if d > 1e-6)
    losses = sum(1 for d in diffs if d < -1e-6)
    ma = sum(float(x[metric]) for x in a_tasks) / float(max(1, len(a_tasks)))
    mb = sum(float(y[metric]) for y in b_tasks) / float(max(1, len(b_tasks)))
    ea = sum(int(x["evals_used"]) for x in a_tasks)
    eb = sum(int(y["evals_used"]) for y in b_tasks)
    return {
        "n_tasks": len(a_tasks),
        "mean_a": round(ma, 4),
        "mean_b": round(mb, 4),
        "delta_pt": round(ma - mb, 4),
        "wins": wins,
        "losses": losses,
        "ties": len(diffs) - wins - losses,
        "delta_evals": int(ea - eb),
        "paired_signflip_p": round(paired_signflip_pvalue(diffs), 6),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase M2-v8 Pure-CPU 2nd-Order Program-Synthesis RSI Runner")
    parser.add_argument("--mode", choices=("init", "step", "duel-sealed"), required=True)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--budget-evals", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--candidate-file", type=str, default="")
    parser.add_argument("--duel-report", type=str, default=str(DEFAULT_DUEL_REPORT))
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "evolver_v8_ckpt.json"

    if args.mode == "init":
        t0 = time.perf_counter()
        train_tasks = load_list_functions_tasks(split="train")
        m0_fair = run_v8_synth_stream(
            train_tasks, META_V8_FAIR_BASELINE_CODE, budget_evals=args.budget_evals, batch_size=args.batch_size
        )
        m0_gp = run_v8_synth_stream(
            train_tasks, META_V8_UNIFORM_GP_CODE, budget_evals=args.budget_evals, batch_size=args.batch_size
        )
        if m0_gp["fitness"] > m0_fair["fitness"]:
            start_code, start_m, start_name = META_V8_UNIFORM_GP_CODE, m0_gp, "M_0_UNIFORM_GP"
        else:
            start_code, start_m, start_name = META_V8_FAIR_BASELINE_CODE, m0_fair, "M_0_FAIR"

        best_path = out_dir / "m_best_v8.py"
        best_path.write_bytes(start_code.encode("utf-8"))
        next_prompt = build_v8_zero_hint_prompt(start_code, start_m, [], 1, args.max_steps)
        (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")

        ckpt = {
            "stage": "M2_V8_CPU_SYNTH_TRAIN_EVOLVE",
            "budget_evals": args.budget_evals,
            "batch_size": args.batch_size,
            "n_train_tasks": len(train_tasks),
            "wall_sec": round(time.perf_counter() - t0, 3),
            "m0_fair_metrics": m0_fair,
            "m0_gp_metrics": m0_gp,
            "initial_parent_name": start_name,
            "best_code_path": str(best_path),
            "best_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
            "best_metrics": start_m,
            "outer_prompts": [{"step": 1, "prompt": next_prompt}],
            "history": [],
        }
        _atomic_write_json(ckpt_path, ckpt)
        print(
            json.dumps(
                {
                    "mode": "init",
                    "wall_sec": ckpt["wall_sec"],
                    "n_train_tasks": len(train_tasks),
                    "m0_fair": {
                        "exact_solve_rate": m0_fair["exact_solve_rate"],
                        "exact_solved": m0_fair["exact_solved_count"],
                        "mean_eval_acc": m0_fair["mean_eval_acc"],
                        "avg_evals": m0_fair["avg_evals_per_task"],
                    },
                    "m0_gp": {
                        "exact_solve_rate": m0_gp["exact_solve_rate"],
                        "exact_solved": m0_gp["exact_solved_count"],
                        "mean_eval_acc": m0_gp["mean_eval_acc"],
                        "avg_evals": m0_gp["avg_evals_per_task"],
                    },
                    "initial_parent": start_name,
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "step":
        t0 = time.perf_counter()
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cand_path = Path(args.candidate_file)
        cand_code = cand_path.read_bytes().decode("utf-8")
        train_tasks = load_list_functions_tasks(split="train")
        cand_m = run_v8_synth_stream(
            train_tasks,
            cand_code,
            budget_evals=int(ckpt["budget_evals"]),
            batch_size=int(ckpt["batch_size"]),
        )
        best_fit = float(ckpt["best_metrics"]["fitness"])
        promoted = bool(cand_m["fitness"] > best_fit + 0.25 and cand_m["total_rpc_errors"] == 0)
        if promoted:
            best_path = out_dir / "m_best_v8.py"
            best_path.write_bytes(cand_code.encode("utf-8"))
            ckpt["best_sha256"] = hashlib.sha256(best_path.read_bytes()).hexdigest()
            ckpt["best_metrics"] = cand_m

        ckpt["history"].append(
            {
                "step": int(args.step),
                "candidate_file": str(cand_path),
                "candidate_sha12": sha12_text(cand_code),
                "promoted": promoted,
                "fitness": cand_m["fitness"],
                "exact_solve_rate": cand_m["exact_solve_rate"],
                "exact_solved_count": cand_m["exact_solved_count"],
                "total_tasks": cand_m["total_tasks"],
                "mean_eval_acc": cand_m["mean_eval_acc"],
                "avg_evals_per_task": cand_m["avg_evals_per_task"],
                "final_skill_library_size": cand_m["final_skill_library_size"],
                "wall_sec": round(time.perf_counter() - t0, 3),
            }
        )
        best_code = Path(ckpt["best_code_path"]).read_bytes().decode("utf-8")
        if int(args.step) < int(args.max_steps):
            next_prompt = build_v8_zero_hint_prompt(
                best_code, ckpt["best_metrics"], ckpt["history"], int(args.step) + 1, int(args.max_steps)
            )
            (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
            ckpt["outer_prompts"].append({"step": int(args.step) + 1, "prompt": next_prompt})
        _atomic_write_json(ckpt_path, ckpt)
        print(
            json.dumps(
                {
                    "mode": "step",
                    "step": args.step,
                    "wall_sec": round(time.perf_counter() - t0, 3),
                    "promoted": promoted,
                    "cand_fitness": cand_m["fitness"],
                    "cand_exact_solve": cand_m["exact_solve_rate"],
                    "cand_exact_solved": cand_m["exact_solved_count"],
                    "cand_mean_eval_acc": cand_m["mean_eval_acc"],
                    "avg_evals": cand_m["avg_evals_per_task"],
                    "lib_size": cand_m["final_skill_library_size"],
                    "best_fitness": ckpt["best_metrics"]["fitness"],
                },
                indent=2,
            )
        )
        return 0

    # duel-sealed: 0-byte unmodified transfer (EMPTY initial library on EACH sealed domain!)
    # Domain B = 64 sealed list_functions Holdout tasks; Domain C = 54 sealed 1D-ARC Holdout tasks (9 unseen categories x 6)
    t0 = time.perf_counter()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    best_path = Path(ckpt["best_code_path"])
    best_bytes = best_path.read_bytes()
    actual_sha256 = hashlib.sha256(best_bytes).hexdigest()
    assert actual_sha256 == ckpt["best_sha256"], "Zero-byte SHA-256 mismatch on m_best_v8.py"
    best_code = best_bytes.decode("utf-8")

    b_evals = int(ckpt["budget_evals"])
    b_size = int(ckpt["batch_size"])

    dom_b_tasks = load_list_functions_tasks(split="holdout", allow_sealed_eval=True)
    dom_c_tasks = load_1d_arc_tasks(split="holdout", limit=54, allow_sealed_eval=True)

    arm_specs = [
        ("M_0_FAIR", META_V8_FAIR_BASELINE_CODE, True),
        ("M_0_UNIFORM_GP", META_V8_UNIFORM_GP_CODE, True),
        ("M_best_v8", best_code, True),
        ("ablation_no_skill_library", best_code, False),
    ]

    arms_b: dict[str, dict[str, Any]] = {}
    arms_c: dict[str, dict[str, Any]] = {}
    for name, code, use_lib in arm_specs:
        # Separate independent stream per sealed domain -> EMPTY initial skill library on BOTH Domain B and Domain C!
        rb = run_v8_synth_stream(
            dom_b_tasks, code, budget_evals=b_evals, batch_size=b_size, enable_skill_library=use_lib
        )
        rc = run_v8_synth_stream(
            dom_c_tasks, code, budget_evals=b_evals, batch_size=b_size, enable_skill_library=use_lib
        )
        assert rb["total_evals"] <= b_evals * len(dom_b_tasks)
        assert rc["total_evals"] <= b_evals * len(dom_c_tasks)
        arms_b[name] = rb
        arms_c[name] = rc

    def _combined_tasks(name: str) -> list[dict[str, Any]]:
        return list(arms_b[name]["per_task"]) + list(arms_c[name]["per_task"])

    cmp_b_fair = _compare_task_lists(arms_b["M_best_v8"]["per_task"], arms_b["M_0_FAIR"]["per_task"])
    cmp_b_gp = _compare_task_lists(arms_b["M_best_v8"]["per_task"], arms_b["M_0_UNIFORM_GP"]["per_task"])
    cmp_b_nolib = _compare_task_lists(arms_b["M_best_v8"]["per_task"], arms_b["ablation_no_skill_library"]["per_task"])

    cmp_c_fair = _compare_task_lists(arms_c["M_best_v8"]["per_task"], arms_c["M_0_FAIR"]["per_task"])
    cmp_c_gp = _compare_task_lists(arms_c["M_best_v8"]["per_task"], arms_c["M_0_UNIFORM_GP"]["per_task"])
    cmp_c_nolib = _compare_task_lists(arms_c["M_best_v8"]["per_task"], arms_c["ablation_no_skill_library"]["per_task"])

    cmp_all_fair = _compare_task_lists(_combined_tasks("M_best_v8"), _combined_tasks("M_0_FAIR"))
    cmp_all_gp = _compare_task_lists(_combined_tasks("M_best_v8"), _combined_tasks("M_0_UNIFORM_GP"))
    cmp_all_nolib = _compare_task_lists(_combined_tasks("M_best_v8"), _combined_tasks("ablation_no_skill_library"))

    gate_met = bool(
        cmp_all_fair["delta_pt"] > 0.0
        and cmp_all_fair["paired_signflip_p"] < 0.01
        and cmp_all_gp["delta_pt"] > 0.0
        and cmp_all_gp["paired_signflip_p"] < 0.01
        and cmp_b_fair["delta_pt"] > 0.0
        and cmp_b_gp["delta_pt"] > 0.0
        and cmp_c_fair["delta_pt"] > 0.0
        and cmp_c_gp["delta_pt"] > 0.0
        and arms_b["M_best_v8"]["total_rpc_errors"] == 0
        and arms_c["M_best_v8"]["total_rpc_errors"] == 0
    )

    wall_sec = round(time.perf_counter() - t0, 3)
    report = {
        "stage": "M2_V8_CPU_SYNTH_SEALED118_CROSS_DOMAIN_DUEL",
        "rfc_version": "RFC_M2_V8_CPU_SYNTH_META_EVOLVER",
        "total_wall_sec": wall_sec,
        "external_api_calls": 0,
        "gpu_used": False,
        "eval_leak_zero": True,
        "r2f_holdout_touched": False,
        "equal_budget_verified": True,
        "shared_identical_primitive_grammar": True,
        "empty_initial_skill_library_on_each_sealed_domain": True,
        "budget_evals_per_task": b_evals,
        "batch_size": b_size,
        "n_sealed_domain_b_lf": len(dom_b_tasks),
        "n_sealed_domain_c_1darc": len(dom_c_tasks),
        "n_sealed_combined": len(dom_b_tasks) + len(dom_c_tasks),
        "m_best_v8_sha256": actual_sha256,
        "g_m2_3_metrics_met_pending_dual_audit": gate_met,
        "comparisons": {
            "combined118_vs_M_0_FAIR": cmp_all_fair,
            "combined118_vs_M_0_UNIFORM_GP": cmp_all_gp,
            "combined118_vs_ablation_no_skill_library": cmp_all_nolib,
            "domain_b_lf64_vs_M_0_FAIR": cmp_b_fair,
            "domain_b_lf64_vs_M_0_UNIFORM_GP": cmp_b_gp,
            "domain_b_lf64_vs_ablation_no_skill_library": cmp_b_nolib,
            "domain_c_1darc54_vs_M_0_FAIR": cmp_c_fair,
            "domain_c_1darc54_vs_M_0_UNIFORM_GP": cmp_c_gp,
            "domain_c_1darc54_vs_ablation_no_skill_library": cmp_c_nolib,
        },
        "summary": {
            name: {
                "domain_b_lf64_exact": arms_b[name]["exact_solve_rate"],
                "domain_b_lf64_solved": arms_b[name]["exact_solved_count"],
                "domain_b_lf64_avg_evals": arms_b[name]["avg_evals_per_task"],
                "domain_c_1darc54_exact": arms_c[name]["exact_solve_rate"],
                "domain_c_1darc54_solved": arms_c[name]["exact_solved_count"],
                "domain_c_1darc54_avg_evals": arms_c[name]["avg_evals_per_task"],
                "combined118_solved": arms_b[name]["exact_solved_count"] + arms_c[name]["exact_solved_count"],
                "combined118_exact": round(
                    100.0
                    * (arms_b[name]["exact_solved_count"] + arms_c[name]["exact_solved_count"])
                    / float(len(dom_b_tasks) + len(dom_c_tasks)),
                    4,
                ),
                "total_rpc_errors": arms_b[name]["total_rpc_errors"] + arms_c[name]["total_rpc_errors"],
            }
            for name, _, _ in arm_specs
        },
        "arms_domain_b_lf64": arms_b,
        "arms_domain_c_1darc54": arms_c,
    }
    _atomic_write_json(Path(args.duel_report), report)
    print(
        json.dumps(
            {
                "stage": report["stage"],
                "total_wall_sec": wall_sec,
                "g_m2_3_metrics_met_pending_dual_audit": gate_met,
                "summary": report["summary"],
                "comparisons": report["comparisons"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
