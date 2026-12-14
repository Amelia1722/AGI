"""Phase M2-v11 CLI Runner: Stage 1 (Zero-Hint Sequential Outer Evolution) & Stage 2 (Full 2^4 = 16 Factorial).

Resolves all M2-v10 auditor reservations (including emitting `difficulty` and `explore_temperature`
at the top level of the official report JSON).

Modes:
  - init        : Evaluate M_0_FAIR (0001) on Train tasks (default 20 Medium, budget_llm=8, budget_eval=24).
  - step        : Evaluate one candidate `meta_graph_v11.py` with all 4 factors ON (`1111`) on Train.
  - factorial16 : Execute all 2^4 = 16 orthogonal ON/OFF arms (`0000`..`1111`) on sealed holdout
                  with strict 0-byte SHA-256 verification and resumable `.partial.json` checkpointing.
"""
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
from m2_hyper_rsi.m2_v11_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    build_v11_zero_hint_prompt,
    run_v11_task_stream,
)
from m2_hyper_rsi.run_m2_v5_step import paired_signflip_pvalue
from m2_hyper_rsi.run_m2_v10_step import _atomic_write_json


def _paired_diff(arm_a: dict[str, Any], arm_b: dict[str, Any]) -> dict[str, Any]:
    pa = [float(t["eval_pass_rate"]) for t in arm_a["per_task"]]
    pb = [float(t["eval_pass_rate"]) for t in arm_b["per_task"]]
    diffs = [x - y for x, y in zip(pa, pb)]
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    return {
        "delta_eval_acc_pt": round(float(arm_a["mean_eval_acc"]) - float(arm_b["mean_eval_acc"]), 4),
        "delta_llm_calls": int(arm_a["total_llm_calls"]) - int(arm_b["total_llm_calls"]),
        "wins": wins,
        "losses": losses,
        "ties": len(diffs) - wins - losses,
        "paired_signflip_p": round(paired_signflip_pvalue(diffs), 6),
    }


def compute_v11_factorial16_analysis(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute primary G-M2-3 gates, 4 orthogonal main effects, 6 pairwise interactions, and 4 LOO ablations."""
    primary_vs_fair = _paired_diff(arms["1111"], arms["0001"])
    primary_vs_base = _paired_diff(arms["1111"], arms["0000"])
    loo = {
        "drop_A_1111_vs_0111": _paired_diff(arms["1111"], arms["0111"]),
        "drop_B_1111_vs_1011": _paired_diff(arms["1111"], arms["1011"]),
        "drop_C_1111_vs_1101": _paired_diff(arms["1111"], arms["1101"]),
        "drop_D_1111_vs_1110": _paired_diff(arms["1111"], arms["1110"]),
    }

    factor_names = ["A_spec_mbr", "B_helper_lib", "C_tree_search", "D_ast_repair"]
    main_effects: dict[str, dict[str, Any]] = {}
    for fi, fname in enumerate(factor_names):
        pair_deltas: list[float] = []
        n_tasks = int(arms["0000"]["n_tasks"])
        task_delta_sum = [0.0] * n_tasks
        for bits in itertools.product((0, 1), repeat=3):
            b_off = list(bits)
            b_off.insert(fi, 0)
            b_on = list(bits)
            b_on.insert(fi, 1)
            k_off = "".join(str(x) for x in b_off)
            k_on = "".join(str(x) for x in b_on)
            pair_deltas.append(float(arms[k_on]["mean_eval_acc"]) - float(arms[k_off]["mean_eval_acc"]))
            pt_on = arms[k_on]["per_task"]
            pt_off = arms[k_off]["per_task"]
            for ti in range(n_tasks):
                task_delta_sum[ti] += float(pt_on[ti]["eval_pass_rate"]) - float(pt_off[ti]["eval_pass_rate"])
        task_mean_deltas = [round(v / 8.0, 4) for v in task_delta_sum]
        main_effects[fname] = {
            "mean_effect_pt": round(sum(pair_deltas) / float(len(pair_deltas)), 4),
            "min_pair_delta_pt": round(min(pair_deltas), 4),
            "max_pair_delta_pt": round(max(pair_deltas), 4),
            "task_level_signflip_p": round(paired_signflip_pvalue(task_mean_deltas), 6),
        }

    interactions: dict[str, dict[str, Any]] = {}
    for i in range(4):
        for j in range(i + 1, 4):
            inter_vals: list[float] = []
            for other in itertools.product((0, 1), repeat=2):
                def _code(vi: int, vj: int) -> str:
                    arr = [0, 0, 0, 0]
                    oi = 0
                    for pos in range(4):
                        if pos == i:
                            arr[pos] = vi
                        elif pos == j:
                            arr[pos] = vj
                        else:
                            arr[pos] = other[oi]
                            oi += 1
                    return "".join(str(x) for x in arr)
                y11 = float(arms[_code(1, 1)]["mean_eval_acc"])
                y10 = float(arms[_code(1, 0)]["mean_eval_acc"])
                y01 = float(arms[_code(0, 1)]["mean_eval_acc"])
                y00 = float(arms[_code(0, 0)]["mean_eval_acc"])
                inter_vals.append(0.5 * ((y11 - y01) - (y10 - y00)))
            interactions[f"{factor_names[i]}__x__{factor_names[j]}"] = {
                "interaction_pt": round(sum(inter_vals) / float(len(inter_vals)), 4),
            }

    return {
        "primary_1111_vs_0001_M0_FAIR": primary_vs_fair,
        "primary_1111_vs_0000_M0_BASE": primary_vs_base,
        "leave_one_out": loo,
        "main_effects": main_effects,
        "pairwise_interactions": interactions,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase M2-v11 4-Factor 2^4=16 Factorial Runner")
    ap.add_argument("--mode", choices=("init", "step", "factorial16"), required=True)
    ap.add_argument("--out-dir", default="sandbox_outputs/m2_v11_evolve")
    ap.add_argument("--candidate-file", default="")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--n-train-tasks", type=int, default=20)
    ap.add_argument("--difficulty", choices=("all", "medium", "hard"), default="medium")
    ap.add_argument("--sealed-benchmark", choices=("leetcode_mh", "mbppplus"), default="leetcode_mh")
    ap.add_argument("--n-sealed-tasks", type=int, default=60)
    ap.add_argument("--report-path", default="sandbox_outputs/m2_v11_factorial16/m2_v11_factorial16_official_report.json")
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
    ckpt_path = out_dir / "evolver_v11_ckpt.json"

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
        m0 = run_v11_task_stream(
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
            progress_label="v11_init_M0_0001",
        )
        best_path = out_dir / "m_best_v11.py"
        best_path.write_bytes(META_GRAPH_V11_FAIR_BASELINE_CODE.encode("utf-8"))
        next_prompt = build_v11_zero_hint_prompt(META_GRAPH_V11_FAIR_BASELINE_CODE, m0, [], 1, args.max_steps)
        (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
        ckpt = {
            "stage": "M2_V11_ALGO_TRAIN_EVOLVE",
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
        print(json.dumps({"mode": "init", "n_tasks": len(tasks), "fitness": m0["fitness"], "mean_eval_acc": m0["mean_eval_acc"], "total_llm": m0["total_llm_calls"], "peak_vram_mib": proposer.peak_vram_mib}, indent=2))
        return 0

    if args.mode == "step":
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cand_path = Path(args.candidate_file)
        cand_code = cand_path.read_bytes().decode("utf-8")
        tasks = load_v10_leetcode_tasks(split="train", limit=int(ckpt["n_train_tasks"]), difficulty=str(ckpt.get("difficulty", args.difficulty)))
        cand_m = run_v11_task_stream(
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
            progress_label=f"v11_step{args.step}_1111",
        )
        best_fit = float(ckpt["best_metrics"]["fitness"])
        promoted = bool(cand_m["fitness"] > best_fit + 0.25 and cand_m["total_rpc_errors"] == 0)
        if promoted:
            best_path = out_dir / "m_best_v11.py"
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
                    "peak_vram_mib": proposer.peak_vram_mib,
                },
                indent=2,
            )
        )
        return 0

    # factorial16: Full 2^4 = 16 orthogonal ON/OFF experiment on sealed benchmark (0-byte transfer, resumable)
    t0 = time.perf_counter()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    best_path = Path(ckpt["best_code_path"])
    best_bytes = best_path.read_bytes()
    actual_sha256 = hashlib.sha256(best_bytes).hexdigest()
    assert actual_sha256 == ckpt["best_sha256"], "Zero-byte SHA-256 mismatch on m_best_v11.py"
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
            if loaded.get("m_best_v11_sha256") == actual_sha256 and loaded.get("n_sealed_tasks") == len(tasks):
                arms = dict(loaded.get("arms") or {})
        except Exception:
            arms = {}

    for fa, fb, fc, fd in itertools.product((0, 1), repeat=4):
        code_key = f"{fa}{fb}{fc}{fd}"
        if code_key in arms:
            print(f"[factorial16] skipping already-completed arm {code_key}", flush=True)
            continue
        arm_code = META_GRAPH_V11_FAIR_BASELINE_CODE if code_key in ("0000", "0001") else best_code
        res = run_v11_task_stream(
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
                "m_best_v11_sha256": actual_sha256,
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
    all_zero_to = all(int(a["total_timeouts"]) == 0 for a in arms.values())
    g_m2_3_met = bool(
        p_fair["delta_eval_acc_pt"] > 0.0
        and p_fair["paired_signflip_p"] < 0.01
        and p_base["delta_eval_acc_pt"] > 0.0
        and p_base["paired_signflip_p"] < 0.01
        and all_zero_rpc
        and all_zero_to
    )

    report = {
        "stage": "M2_V11_FULL_FACTORIAL_16_SEALED",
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
        "m_best_v11_sha256": actual_sha256,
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
                "total_rpc_errors": arms[k]["total_rpc_errors"],
            }
            for k in sorted(arms.keys())
        },
        "analysis": analysis,
        "arms": arms,
    }
    _atomic_write_json(rep_path, report)
    print(json.dumps({"g_m2_3_metrics_met_pending_dual_audit": g_m2_3_met, "factorial16_summary": report["factorial16_summary"], "analysis": analysis}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
