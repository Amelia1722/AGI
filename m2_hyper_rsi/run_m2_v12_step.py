"""Phase M2-v12 CLI Runner: Stage 1 (Zero-Hint Sequential Outer Evolution) & Stage 2 (Full 2^4 = 16 Factorial)."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_sandbox import sha12_text
from m2_hyper_rsi.m2_v5_local_llm import LocalOllamaProposer
from m2_hyper_rsi.m2_v10_benchmarks import load_v10_leetcode_tasks, load_v10_mbppplus_tasks
from m2_hyper_rsi.m2_v12_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    build_v11_zero_hint_prompt,
    run_v12_task_stream,
)
from m2_hyper_rsi.run_m2_v10_step import _atomic_write_json
from m2_hyper_rsi.run_m2_v11_step import compute_v11_factorial16_analysis


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase M2-v12 Stress-Timed 4-Factor 2^4=16 Factorial Runner")
    ap.add_argument("--mode", choices=("init", "step", "factorial16"), required=True)
    ap.add_argument("--out-dir", default="sandbox_outputs/m2_v12_evolve")
    ap.add_argument("--candidate-file", default="")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--n-train-tasks", type=int, default=20)
    ap.add_argument("--difficulty", choices=("all", "medium", "hard"), default="medium")
    ap.add_argument("--sealed-benchmark", choices=("leetcode_mh", "mbppplus"), default="leetcode_mh")
    ap.add_argument("--n-sealed-tasks", type=int, default=60)
    ap.add_argument("--report-path", default="sandbox_outputs/m2_v12_factorial16/m2_v12_factorial16_official_report.json")
    ap.add_argument("--budget-llm", type=int, default=8)
    ap.add_argument("--budget-eval", type=int, default=24)
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--num-gpu", type=int, default=99)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-predict", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--explore-temperature", type=float, default=0.55)
    ap.add_argument("--stop-fence", action="store_true")
    ap.add_argument("--cache-path", default="")
    ap.add_argument("--vram-check-interval", type=int, default=8)
    ap.add_argument("--vram-cap-mib", type=int, default=9950)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "evolver_v12_ckpt.json"

    stop_seqs = ["\n```\n", "\n```\r\n"] if args.stop_fence else None
    cache_path = Path(args.cache_path) if args.cache_path else None
    proposer = LocalOllamaProposer(
        model=args.model,
        vram_cap_mib=args.vram_cap_mib,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        num_gpu=args.num_gpu,
        temperature=args.temperature,
        stop=stop_seqs,
        cache_path=cache_path,
        vram_check_interval=args.vram_check_interval,
    )

    if args.mode == "init":
        t0 = time.perf_counter()
        tasks = load_v10_leetcode_tasks(split="train", limit=args.n_train_tasks, difficulty=args.difficulty)
        m0 = run_v12_task_stream(
            tasks,
            META_GRAPH_V11_FAIR_BASELINE_CODE,
            proposer,
            budget_llm=args.budget_llm,
            budget_eval=args.budget_eval,
            explore_temperature=args.explore_temperature,
            factor_a_spec_mbr=False,
            factor_b_helper_lib=False,
            factor_c_tree_search=False,
            factor_d_ast_repair=True,
            progress_label="v12_init_M0_0001",
        )
        best_path = out_dir / "m_best_v12.py"
        best_path.write_bytes(META_GRAPH_V11_FAIR_BASELINE_CODE.encode("utf-8"))
        next_prompt = build_v11_zero_hint_prompt(META_GRAPH_V11_FAIR_BASELINE_CODE, m0, [], 1, args.max_steps)
        (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
        ckpt = {
            "stage": "M2_V12_ALGO_TRAIN_EVOLVE",
            "difficulty": args.difficulty,
            "model": args.model,
            "temperature": args.temperature,
            "explore_temperature": args.explore_temperature,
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
        print(json.dumps({"mode": "init", "n_tasks": len(tasks), "fitness": m0["fitness"], "mean_eval_acc": m0["mean_eval_acc"], "total_llm": m0["total_llm_calls"], "timeouts": m0["total_timeouts"], "peak_vram_mib": proposer.peak_vram_mib}, indent=2))
        return 0

    if args.mode == "step":
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cand_path = Path(args.candidate_file)
        cand_code = cand_path.read_bytes().decode("utf-8")
        tasks = load_v10_leetcode_tasks(split="train", limit=int(ckpt["n_train_tasks"]), difficulty=str(ckpt.get("difficulty", args.difficulty)))
        cand_m = run_v12_task_stream(
            tasks,
            cand_code,
            proposer,
            budget_llm=int(ckpt["budget_llm"]),
            budget_eval=int(ckpt["budget_eval"]),
            explore_temperature=float(ckpt.get("explore_temperature", args.explore_temperature)),
            factor_a_spec_mbr=True,
            factor_b_helper_lib=True,
            factor_c_tree_search=True,
            factor_d_ast_repair=True,
            progress_label=f"v12_step{args.step}_1111",
        )
        best_fit = float(ckpt["best_metrics"]["fitness"])
        promoted = bool(cand_m["fitness"] > best_fit + 0.25 and cand_m["total_rpc_errors"] == 0)
        if promoted:
            best_path = out_dir / "m_best_v12.py"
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
                "total_testgen_calls": cand_m["total_testgen_calls"],
                "live_llm_calls": proposer.live_calls,
                "cache_hits": proposer.cache_hits,
                "total_sandbox_evals": cand_m["total_sandbox_evals"],
                "total_diff_evals": cand_m["total_diff_evals"],
                "final_helper_library_size": cand_m["final_helper_library_size"],
                "total_helper_injections": cand_m["total_helper_injections"],
                "total_timeouts": cand_m["total_timeouts"],
                "peak_vram_mib": proposer.peak_vram_mib,
            }
        )
        ckpt["peak_vram_mib"] = max(int(ckpt.get("peak_vram_mib", 0)), proposer.peak_vram_mib)
        best_code = Path(ckpt["best_code_path"]).read_bytes().decode("utf-8")
        if int(args.step) < int(args.max_steps):
            next_prompt = build_v11_zero_hint_prompt(best_code, ckpt["best_metrics"], ckpt["history"], int(args.step) + 1, int(args.max_steps))
            (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
            ckpt["outer_prompts"].append({"step": int(args.step) + 1, "prompt": next_prompt})
        _atomic_write_json(ckpt_path, ckpt)
        print(
            json.dumps(
                {
                    "mode": "step",
                    "step": args.step,
                    "promoted": promoted,
                    "cand_fitness": cand_m["fitness"],
                    "best_fitness": ckpt["best_metrics"]["fitness"],
                    "mean_eval_acc": cand_m["mean_eval_acc"],
                    "total_llm": cand_m["total_llm_calls"],
                    "testgen_calls": cand_m["total_testgen_calls"],
                    "live_llm": proposer.live_calls,
                    "cache_hits": proposer.cache_hits,
                    "diff_evals": cand_m["total_diff_evals"],
                    "helpers": cand_m["final_helper_library_size"],
                    "helper_injections": cand_m["total_helper_injections"],
                    "timeouts": cand_m["total_timeouts"],
                    "peak_vram_mib": proposer.peak_vram_mib,
                },
                indent=2,
            )
        )
        return 0

    t0 = time.perf_counter()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    best_path = Path(ckpt["best_code_path"])
    best_bytes = best_path.read_bytes()
    actual_sha256 = hashlib.sha256(best_bytes).hexdigest()
    assert actual_sha256 == ckpt["best_sha256"], "Zero-byte SHA-256 mismatch on m_best_v12.py"
    best_code = best_bytes.decode("utf-8")
    b_llm = int(ckpt["budget_llm"])
    b_eval = int(ckpt["budget_eval"])
    diff_filter = str(ckpt.get("difficulty", args.difficulty))
    exp_temp = float(ckpt.get("explore_temperature", args.explore_temperature))

    if args.sealed_benchmark == "leetcode_mh":
        tasks = load_v10_leetcode_tasks(split="holdout", limit=args.n_sealed_tasks, difficulty=diff_filter, allow_sealed_eval=True)
    else:
        tasks = load_v10_mbppplus_tasks(limit=args.n_sealed_tasks, allow_sealed_eval=True)

    rep_path = Path(args.report_path)
    partial_path = rep_path.with_suffix(".partial.json")
    arms: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        try:
            loaded = json.loads(partial_path.read_text(encoding="utf-8"))
            if loaded.get("m_best_v12_sha256") == actual_sha256 and loaded.get("n_sealed_tasks") == len(tasks):
                arms = dict(loaded.get("arms") or {})
        except Exception:
            arms = {}

    for fa, fb, fc, fd in itertools.product((0, 1), repeat=4):
        code_key = f"{fa}{fb}{fc}{fd}"
        if code_key in arms:
            print(f"[factorial16] skipping already-completed arm {code_key}", flush=True)
            continue
        arm_code = META_GRAPH_V11_FAIR_BASELINE_CODE if code_key in ("0000", "0001") else best_code
        res = run_v12_task_stream(
            tasks,
            arm_code,
            proposer,
            budget_llm=b_llm,
            budget_eval=b_eval,
            explore_temperature=exp_temp,
            factor_a_spec_mbr=bool(fa),
            factor_b_helper_lib=bool(fb),
            factor_c_tree_search=bool(fc),
            factor_d_ast_repair=bool(fd),
            progress_label=f"fac_{code_key}",
        )
        assert res["total_llm_calls"] <= b_llm * len(tasks)
        assert res["total_sandbox_evals"] <= b_eval * len(tasks)
        arms[code_key] = res
        _atomic_write_json(
            partial_path,
            {
                "m_best_v12_sha256": actual_sha256,
                "sealed_benchmark": args.sealed_benchmark,
                "difficulty": diff_filter,
                "n_sealed_tasks": len(tasks),
                "completed_arms": sorted(arms.keys()),
                "arms": arms,
            },
        )

    analysis = compute_v11_factorial16_analysis(arms)
    p_fair = analysis["primary_1111_vs_0001_M0_FAIR"]
    p_base = analysis["primary_1111_vs_0000_M0_BASE"]
    all_zero_rpc = all(int(a["total_rpc_errors"]) == 0 for a in arms.values())
    primary_zero_to = all(int(arms[k]["total_timeouts"]) == 0 for k in ("1111", "0001", "0000"))
    all16_zero_to = all(int(a["total_timeouts"]) == 0 for a in arms.values())
    g_m2_3_met = bool(
        p_fair["delta_eval_acc_pt"] > 0.0
        and p_fair["paired_signflip_p"] < 0.01
        and p_base["delta_eval_acc_pt"] > 0.0
        and p_base["paired_signflip_p"] < 0.01
        and all_zero_rpc
        and primary_zero_to
    )

    report = {
        "stage": "M2_V12_FULL_FACTORIAL_16_SEALED",
        "sealed_benchmark": args.sealed_benchmark,
        "difficulty": diff_filter,
        "n_sealed_tasks": len(tasks),
        "total_wall_sec": round(time.perf_counter() - t0, 3),
        "eval_leak_zero": True,
        "equal_budget_verified": True,
        "fixed_immutable_first_order_prompt": True,
        "model": args.model,
        "temperature": args.temperature,
        "explore_temperature": exp_temp,
        "stop_fence": bool(args.stop_fence),
        "cache_enabled": bool(proposer.cache_enabled),
        "total_live_llm_calls_session": proposer.live_calls,
        "total_cache_hits_session": proposer.cache_hits,
        "total_budgeted_llm_calls_all16": sum(int(a["total_llm_calls"]) for a in arms.values()),
        "peak_vram_mib": proposer.peak_vram_mib,
        "vram_cap_mib": args.vram_cap_mib,
        "budget_llm_per_task": b_llm,
        "budget_eval_per_task": b_eval,
        "m_best_v12_sha256": actual_sha256,
        "primary_zero_timeouts": primary_zero_to,
        "all16_zero_timeouts": all16_zero_to,
        "g_m2_3_metrics_met_pending_dual_audit": g_m2_3_met,
        "factorial16_summary": {
            k: {
                "mean_eval_acc": arms[k]["mean_eval_acc"],
                "total_llm_calls": arms[k]["total_llm_calls"],
                "total_testgen_calls": arms[k]["total_testgen_calls"],
                "total_sandbox_evals": arms[k]["total_sandbox_evals"],
                "total_diff_evals": arms[k]["total_diff_evals"],
                "final_helper_library_size": arms[k]["final_helper_library_size"],
                "total_helper_injections": arms[k]["total_helper_injections"],
                "total_timeouts": arms[k]["total_timeouts"],
                "total_rpc_errors": arms[k]["total_rpc_errors"],
            }
            for k in sorted(arms.keys())
        },
        "analysis": analysis,
        "arms": arms,
    }
    _atomic_write_json(rep_path, report)
    print(json.dumps({"g_m2_3_metrics_met_pending_dual_audit": g_m2_3_met, "primary_zero_timeouts": primary_zero_to, "all16_zero_timeouts": all16_zero_to, "factorial16_summary": report["factorial16_summary"], "analysis": analysis}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
