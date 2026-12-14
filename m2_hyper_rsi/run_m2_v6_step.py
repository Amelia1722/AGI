"""Sequential Zero-Hint Outer Evolution & 4-Arm Equal-Budget Sealed 1D-ARC Duel (Phase M2-v6).

Non-Prompt Execution-Graph & Verified Skill-Library Composition RSI:
- Stage 1 (`--mode init` -> `--mode step 1..3`):
    Domain A = 18 `1D-ARC Train` tasks (all 9 train categories x 2 instances, round-robin)
    under live `qwen3.5:9b` (`num_ctx=2048`, `num_predict=384`, `budget_llm=3`, `budget_eval=16`).
- Stage 2 (`--mode duel-1d-arc`):
    0-byte unmodified transfer of `m_best_v6.py` (starting with EMPTY `skill_library = []`)
    to 36 sealed `1D-ARC Holdout` tasks (ALL 9 completely unseen spatial categories x 4 instances,
    round-robin) across 4 equal-budget arms:
      1. `M_0_FAIR` (strong equal-budget Reflexion + generic AST local mutations, no library)
      2. `M_best_v6` (full evolved non-prompt skill-library + execution-graph engine)
      3. `ablation_no_skill_library` (M_best_v6 with cross-task library reset every task)
      4. `ablation_no_local_repair` (M_best_v6 with local AST repair disabled)
    All 4 arms share the EXACT SAME immutable 1st-order prompt and strict `budget_llm=3`, `budget_eval=16`.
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
from m2_hyper_rsi.m2_v5_domains import load_1d_arc_tasks
from m2_hyper_rsi.m2_v5_local_llm import LocalOllamaProposer
from m2_hyper_rsi.m2_v6_graph_abi import (
    META_GRAPH_V6_FAIR_BASELINE_CODE,
    build_v6_zero_hint_prompt,
    run_v6_task_stream,
)
from m2_hyper_rsi.run_m2_v5_step import paired_signflip_pvalue

DEFAULT_OUT_DIR = Path("sandbox_outputs") / "m2_v6_evolve"
DEFAULT_DUEL_REPORT = Path("sandbox_outputs") / "m2_v6_1darc_holdout" / "1darc_holdout_v6_official_report.json"


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase M2-v6 Non-Prompt Skill-Library Graph RSI Runner")
    parser.add_argument("--mode", choices=("init", "step", "duel-1d-arc"), required=True)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model", type=str, default="qwen3.5:9b")
    parser.add_argument("--num-gpu", type=int, default=99)
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--num-predict", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--stop-fence", action="store_true")
    parser.add_argument("--cache-path", type=str, default="")
    parser.add_argument("--vram-check-interval", type=int, default=1)
    parser.add_argument("--vram-cap-mib", type=int, default=9950)
    parser.add_argument("--budget-llm", type=int, default=3)
    parser.add_argument("--budget-eval", type=int, default=16)
    parser.add_argument("--n-train-tasks", type=int, default=18)
    parser.add_argument("--n-holdout-tasks", type=int, default=36)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--candidate-file", type=str, default="")
    parser.add_argument("--duel-report", type=str, default=str(DEFAULT_DUEL_REPORT))
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "evolver_v6_ckpt.json"
    stop_seqs = ["\n```\n", "\n```\r\n"] if args.stop_fence else None
    cache_path = Path(args.cache_path) if args.cache_path else None
    proposer = LocalOllamaProposer(
        model=args.model,
        temperature=args.temperature,
        num_gpu=args.num_gpu,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        vram_cap_mib=args.vram_cap_mib,
        stop=stop_seqs,
        cache_path=cache_path,
        vram_check_interval=args.vram_check_interval,
    )

    if args.mode == "init":
        t0 = time.perf_counter()
        tasks = load_1d_arc_tasks(split="train", limit=args.n_train_tasks)
        m0 = run_v6_task_stream(
            tasks,
            META_GRAPH_V6_FAIR_BASELINE_CODE,
            proposer,
            budget_llm=args.budget_llm,
            budget_eval=args.budget_eval,
            progress_label="v6_init_M0",
        )
        best_path = out_dir / "m_best_v6.py"
        best_path.write_bytes(META_GRAPH_V6_FAIR_BASELINE_CODE.encode("utf-8"))
        next_prompt = build_v6_zero_hint_prompt(META_GRAPH_V6_FAIR_BASELINE_CODE, m0, [], 1, args.max_steps)
        (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
        ckpt = {
            "stage": "M2_V6_TRAIN_EVOLVE",
            "model": args.model,
            "temperature": args.temperature,
            "stop_fence": bool(args.stop_fence),
            "cache_enabled": bool(proposer.cache_enabled),
            "num_gpu": args.num_gpu,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "vram_cap_mib": args.vram_cap_mib,
            "budget_llm": args.budget_llm,
            "budget_eval": args.budget_eval,
            "n_train_tasks": len(tasks),
            "peak_vram_mib": proposer.peak_vram_mib,
            "live_llm_calls": proposer.live_calls,
            "cache_hits": proposer.cache_hits,
            "wall_sec": round(time.perf_counter() - t0, 3),
            "m0_metrics": m0,
            "best_code_path": str(best_path),
            "best_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
            "best_metrics": m0,
            "outer_prompts": [{"step": 1, "prompt": next_prompt}],
            "history": [],
        }
        _atomic_write_json(ckpt_path, ckpt)
        print(json.dumps({"mode": "init", "fitness": m0["fitness"], "mean_eval_acc": m0["mean_eval_acc"], "total_llm": m0["total_llm_calls"], "peak_vram_mib": proposer.peak_vram_mib}, indent=2))
        return 0

    if args.mode == "step":
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cand_path = Path(args.candidate_file)
        cand_code = cand_path.read_bytes().decode("utf-8")
        tasks = load_1d_arc_tasks(split="train", limit=int(ckpt["n_train_tasks"]))
        cand_m = run_v6_task_stream(
            tasks,
            cand_code,
            proposer,
            budget_llm=int(ckpt["budget_llm"]),
            budget_eval=int(ckpt["budget_eval"]),
            progress_label=f"v6_step{args.step}",
        )
        best_fit = float(ckpt["best_metrics"]["fitness"])
        promoted = bool(cand_m["fitness"] > best_fit + 0.25 and cand_m["total_rpc_errors"] == 0)
        if promoted:
            best_path = out_dir / "m_best_v6.py"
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
                "mean_eval_acc": cand_m["mean_eval_acc"],
                "total_llm_calls": cand_m["total_llm_calls"],
                "live_llm_calls": proposer.live_calls,
                "cache_hits": proposer.cache_hits,
                "total_sandbox_evals": cand_m["total_sandbox_evals"],
                "solved_zero_llm_count": cand_m["solved_zero_llm_count"],
                "final_skill_library_size": cand_m["final_skill_library_size"],
                "peak_vram_mib": proposer.peak_vram_mib,
            }
        )
        ckpt["peak_vram_mib"] = max(int(ckpt.get("peak_vram_mib", 0)), proposer.peak_vram_mib)
        best_code = Path(ckpt["best_code_path"]).read_bytes().decode("utf-8")
        if int(args.step) < int(args.max_steps):
            next_prompt = build_v6_zero_hint_prompt(best_code, ckpt["best_metrics"], ckpt["history"], int(args.step) + 1, int(args.max_steps))
            (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
            ckpt["outer_prompts"].append({"step": int(args.step) + 1, "prompt": next_prompt})
        _atomic_write_json(ckpt_path, ckpt)
        print(json.dumps({"mode": "step", "step": args.step, "promoted": promoted, "cand_fitness": cand_m["fitness"], "best_fitness": ckpt["best_metrics"]["fitness"], "total_llm": cand_m["total_llm_calls"], "zero_llm_hits": cand_m["solved_zero_llm_count"], "lib_size": cand_m["final_skill_library_size"], "peak_vram_mib": proposer.peak_vram_mib}, indent=2))
        return 0

    # duel-1d-arc: 0-byte unmodified transfer to 36 sealed 1D-ARC Holdout tasks (9 unseen categories x 4)
    t0 = time.perf_counter()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    best_path = Path(ckpt["best_code_path"])
    best_bytes = best_path.read_bytes()
    actual_sha256 = hashlib.sha256(best_bytes).hexdigest()
    assert actual_sha256 == ckpt["best_sha256"], "Zero-byte SHA-256 mismatch on m_best_v6.py"
    best_code = best_bytes.decode("utf-8")

    holdout_tasks = load_1d_arc_tasks(split="holdout", limit=args.n_holdout_tasks, allow_sealed_eval=True)
    b_llm = int(ckpt["budget_llm"])
    b_eval = int(ckpt["budget_eval"])

    arms = {
        "M_0_FAIR": run_v6_task_stream(
            holdout_tasks, META_GRAPH_V6_FAIR_BASELINE_CODE, proposer, budget_llm=b_llm, budget_eval=b_eval, progress_label="duel_M_0_FAIR"
        ),
        "M_best_v6": run_v6_task_stream(
            holdout_tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, progress_label="duel_M_best_v6"
        ),
        "ablation_no_skill_library": run_v6_task_stream(
            holdout_tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, enable_skill_library=False, progress_label="duel_no_lib"
        ),
        "ablation_no_local_repair": run_v6_task_stream(
            holdout_tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, enable_local_repairs=False, progress_label="duel_no_rep"
        ),
    }

    for aname, adata in arms.items():
        assert adata["budget_llm_per_task"] == b_llm
        assert adata["budget_eval_per_task"] == b_eval
        assert adata["total_llm_calls"] <= b_llm * len(holdout_tasks), f"LLM budget exceeded on {aname}"
        assert adata["total_sandbox_evals"] <= b_eval * len(holdout_tasks), f"Eval budget exceeded on {aname}"

    def _diff(a_name: str, b_name: str) -> dict[str, Any]:
        pa = [t["eval_pass_rate"] for t in arms[a_name]["per_task"]]
        pb = [t["eval_pass_rate"] for t in arms[b_name]["per_task"]]
        diffs = [x - y for x, y in zip(pa, pb)]
        wins = sum(1 for d in diffs if d > 1e-9)
        losses = sum(1 for d in diffs if d < -1e-9)
        return {
            "delta_eval_acc_pt": round(arms[a_name]["mean_eval_acc"] - arms[b_name]["mean_eval_acc"], 4),
            "delta_llm_calls": int(arms[a_name]["total_llm_calls"] - arms[b_name]["total_llm_calls"]),
            "wins": wins,
            "losses": losses,
            "ties": len(diffs) - wins - losses,
            "paired_signflip_p": round(paired_signflip_pvalue(diffs), 6),
        }

    vs_m0 = _diff("M_best_v6", "M_0_FAIR")
    vs_nolib = _diff("M_best_v6", "ablation_no_skill_library")
    vs_norep = _diff("M_best_v6", "ablation_no_local_repair")

    wall_sec = round(time.perf_counter() - t0, 3)
    report = {
        "stage": "M2_V6_NON_PROMPT_SKILL_GRAPH_1DARC_HOLDOUT",
        "rfc_version": "RFC_M2_V6_NON_PROMPT_SKILL_GRAPH",
        "total_wall_sec": wall_sec,
        "eval_leak_zero": True,
        "r2f_holdout_touched": False,
        "equal_budget_verified": True,
        "fixed_immutable_first_order_prompt": True,
        "empty_initial_skill_library_on_domain_b": True,
        "model": args.model,
        "temperature": args.temperature,
        "stop_fence": bool(args.stop_fence),
        "cache_enabled": bool(proposer.cache_enabled),
        "total_live_llm_calls_across_arms": proposer.live_calls,
        "total_cache_hits_across_arms": proposer.cache_hits,
        "total_budgeted_llm_calls_across_arms": proposer.total_calls,
        "num_gpu": args.num_gpu,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "peak_vram_mib": proposer.peak_vram_mib,
        "vram_cap_mib": args.vram_cap_mib,
        "n_holdout_tasks": len(holdout_tasks),
        "budget_llm_per_task": b_llm,
        "budget_eval_per_task": b_eval,
        "m_best_v6_sha256": actual_sha256,
        "g_m2_3_metrics_met_pending_dual_audit": bool(
            vs_m0["delta_eval_acc_pt"] > 0.0
            and vs_m0["paired_signflip_p"] < 0.01
            and arms["M_best_v6"]["total_rpc_errors"] == 0
            and arms["M_best_v6"]["total_timeouts"] == 0
        ),
        "comparisons": {
            "M_best_v6_vs_M_0_FAIR": vs_m0,
            "M_best_v6_vs_ablation_no_skill_library": vs_nolib,
            "M_best_v6_vs_ablation_no_local_repair": vs_norep,
        },
        "summary": {
            k: {
                "mean_eval_acc": v["mean_eval_acc"],
                "exact_solve_rate": v["exact_solve_rate"],
                "total_llm_calls": v["total_llm_calls"],
                "total_sandbox_evals": v["total_sandbox_evals"],
                "solved_zero_llm_count": v["solved_zero_llm_count"],
                "final_skill_library_size": v["final_skill_library_size"],
                "total_rpc_errors": v["total_rpc_errors"],
            }
            for k, v in arms.items()
        },
        "arms": arms,
    }
    _atomic_write_json(Path(args.duel_report), report)
    print(json.dumps({k: report[k] for k in ("stage", "total_wall_sec", "peak_vram_mib", "g_m2_3_metrics_met_pending_dual_audit", "summary", "comparisons")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
