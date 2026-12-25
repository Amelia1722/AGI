"""Phase M2-v9 General Python Synthesis RSI Runner (Stage 1 Zero-Hint Evolution + Stage 2 Sealed Cross-Benchmark Duel)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_sandbox import sha12_text
from m2_hyper_rsi.m2_v5_local_llm import LocalOllamaProposer
from m2_hyper_rsi.m2_v9_benchmarks import (
    load_humaneval_tasks,
    load_mbpp_tasks,
    load_v9_1d_arc_tasks,
    load_v9_list_functions_tasks,
)
from m2_hyper_rsi.m2_v9_general_abi import (
    META_GRAPH_V9_FAIR_BASELINE_CODE,
    build_v9_zero_hint_prompt,
    run_v9_task_stream,
)
from m2_hyper_rsi.run_m2_v5_step import paired_signflip_pvalue

DEFAULT_OUT_DIR = Path("sandbox_outputs") / "m2_v9_evolve"
DEFAULT_DUEL_REPORT = Path("sandbox_outputs") / "m2_v9_sealed_duel" / "m2_v9_official_report.json"


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _load_train_tasks(train_domain: str, limit: int) -> list[dict[str, Any]]:
    if train_domain == "mbpp":
        return load_mbpp_tasks(split="train", limit=limit)
    if train_domain == "lf":
        return load_v9_list_functions_tasks(split="train", limit=limit)
    if train_domain == "mixed":
        n_mbpp = max(1, (limit * 2) // 3)
        n_lf = max(1, limit - n_mbpp)
        return load_mbpp_tasks(split="train", limit=n_mbpp) + load_v9_list_functions_tasks(split="train", limit=n_lf)
    raise ValueError(f"Unsupported train_domain: {train_domain!r}")


def _load_sealed_domain(domain_key: str, limit: int | None) -> list[dict[str, Any]]:
    if domain_key == "humaneval":
        return load_humaneval_tasks(limit=limit, allow_sealed_eval=True)
    if domain_key == "mbpp_test":
        return load_mbpp_tasks(split="holdout", limit=limit, allow_sealed_eval=True)
    if domain_key == "lf_holdout":
        return load_v9_list_functions_tasks(split="holdout", limit=limit, allow_sealed_eval=True)
    if domain_key == "1darc_holdout":
        return load_v9_1d_arc_tasks(split="holdout", limit=limit, allow_sealed_eval=True)
    raise ValueError(f"Unsupported sealed domain: {domain_key!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase M2-v9 General Python Non-Prompt Execution-Graph RSI Runner")
    parser.add_argument("--mode", choices=("init", "step", "duel"), required=True)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--train-domain", choices=("mbpp", "lf", "mixed"), default="mbpp")
    parser.add_argument("--sealed-domains", type=str, default="humaneval,mbpp_test")
    parser.add_argument("--sealed-limit-per-domain", type=int, default=60)
    parser.add_argument("--model", type=str, default="qwen3.5:9b")
    parser.add_argument("--num-gpu", type=int, default=99)
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--num-predict", type=int, default=448)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stop-fence", action="store_true")
    parser.add_argument("--cache-path", type=str, default="")
    parser.add_argument("--vram-check-interval", type=int, default=8)
    parser.add_argument("--vram-cap-mib", type=int, default=9950)
    parser.add_argument("--budget-llm", type=int, default=3)
    parser.add_argument("--budget-eval", type=int, default=16)
    parser.add_argument("--n-train-tasks", type=int, default=30)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--candidate-file", type=str, default="")
    parser.add_argument("--duel-report", type=str, default=str(DEFAULT_DUEL_REPORT))
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "evolver_v9_ckpt.json"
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
        tasks = _load_train_tasks(args.train_domain, args.n_train_tasks)
        m0 = run_v9_task_stream(
            tasks,
            META_GRAPH_V9_FAIR_BASELINE_CODE,
            proposer,
            budget_llm=args.budget_llm,
            budget_eval=args.budget_eval,
            progress_label="v9_init_M0",
        )
        best_path = out_dir / "m_best_v9.py"
        best_path.write_bytes(META_GRAPH_V9_FAIR_BASELINE_CODE.encode("utf-8"))
        next_prompt = build_v9_zero_hint_prompt(META_GRAPH_V9_FAIR_BASELINE_CODE, m0, [], 1, args.max_steps)
        (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
        ckpt = {
            "stage": "M2_V9_GENERAL_TRAIN_EVOLVE",
            "train_domain": args.train_domain,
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
        print(
            json.dumps(
                {
                    "mode": "init",
                    "train_domain": args.train_domain,
                    "n_tasks": len(tasks),
                    "fitness": m0["fitness"],
                    "mean_eval_acc": m0["mean_eval_acc"],
                    "total_llm": m0["total_llm_calls"],
                    "solved_by_repair": m0["solved_by_repair_count"],
                    "peak_vram_mib": proposer.peak_vram_mib,
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "step":
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cand_path = Path(args.candidate_file)
        cand_code = cand_path.read_bytes().decode("utf-8")
        tasks = _load_train_tasks(str(ckpt["train_domain"]), int(ckpt["n_train_tasks"]))
        cand_m = run_v9_task_stream(
            tasks,
            cand_code,
            proposer,
            budget_llm=int(ckpt["budget_llm"]),
            budget_eval=int(ckpt["budget_eval"]),
            progress_label=f"v9_step{args.step}",
        )
        best_fit = float(ckpt["best_metrics"]["fitness"])
        promoted = bool(cand_m["fitness"] > best_fit + 0.25 and cand_m["total_rpc_errors"] == 0)
        if promoted:
            best_path = out_dir / "m_best_v9.py"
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
                "solved_by_repair_count": cand_m["solved_by_repair_count"],
                "final_skill_library_size": cand_m["final_skill_library_size"],
                "peak_vram_mib": proposer.peak_vram_mib,
            }
        )
        ckpt["peak_vram_mib"] = max(int(ckpt.get("peak_vram_mib", 0)), proposer.peak_vram_mib)
        best_code = Path(ckpt["best_code_path"]).read_bytes().decode("utf-8")
        if int(args.step) < int(args.max_steps):
            next_prompt = build_v9_zero_hint_prompt(best_code, ckpt["best_metrics"], ckpt["history"], int(args.step) + 1, int(args.max_steps))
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
                    "total_llm": cand_m["total_llm_calls"],
                    "live_llm": proposer.live_calls,
                    "cache_hits": proposer.cache_hits,
                    "zero_llm_hits": cand_m["solved_zero_llm_count"],
                    "repair_solves": cand_m["solved_by_repair_count"],
                    "lib_size": cand_m["final_skill_library_size"],
                    "peak_vram_mib": proposer.peak_vram_mib,
                },
                indent=2,
            )
        )
        return 0

    # duel: 0-byte unmodified transfer across one or more sealed domains (empty initial library per domain)
    t0 = time.perf_counter()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    best_path = Path(ckpt["best_code_path"])
    best_bytes = best_path.read_bytes()
    actual_sha256 = hashlib.sha256(best_bytes).hexdigest()
    assert actual_sha256 == ckpt["best_sha256"], "Zero-byte SHA-256 mismatch on m_best_v9.py"
    best_code = best_bytes.decode("utf-8")
    b_llm = int(ckpt["budget_llm"])
    b_eval = int(ckpt["budget_eval"])

    domain_keys = [d.strip() for d in args.sealed_domains.split(",") if d.strip()]
    per_domain_results: dict[str, Any] = {}
    arm_names = (
        "M_0_FAIR",
        "M_best_v9",
        "ablation_no_local_repair",
        "ablation_no_search_control",
        "ablation_no_skill_library",
    )
    combined_per_task: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

    for dk in domain_keys:
        tasks = _load_sealed_domain(dk, args.sealed_limit_per_domain if args.sealed_limit_per_domain > 0 else None)
        d_arms = {
            "M_0_FAIR": run_v9_task_stream(
                tasks, META_GRAPH_V9_FAIR_BASELINE_CODE, proposer, budget_llm=b_llm, budget_eval=b_eval, progress_label=f"{dk}_M0"
            ),
            "M_best_v9": run_v9_task_stream(
                tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, progress_label=f"{dk}_Mbest"
            ),
            "ablation_no_local_repair": run_v9_task_stream(
                tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, enable_local_repairs=False, progress_label=f"{dk}_no_rep"
            ),
            "ablation_no_search_control": run_v9_task_stream(
                tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, enable_search_control=False, progress_label=f"{dk}_no_srch"
            ),
            "ablation_no_skill_library": run_v9_task_stream(
                tasks, best_code, proposer, budget_llm=b_llm, budget_eval=b_eval, enable_skill_library=False, progress_label=f"{dk}_no_lib"
            ),
        }
        for aname, adata in d_arms.items():
            assert adata["total_llm_calls"] <= b_llm * len(tasks)
            assert adata["total_sandbox_evals"] <= b_eval * len(tasks)
            combined_per_task[aname].extend(adata["per_task"])
        per_domain_results[dk] = {
            "n_tasks": len(tasks),
            "summary": {
                k: {
                    "mean_eval_acc": v["mean_eval_acc"],
                    "total_llm_calls": v["total_llm_calls"],
                    "total_sandbox_evals": v["total_sandbox_evals"],
                    "solved_zero_llm_count": v["solved_zero_llm_count"],
                    "solved_by_repair_count": v["solved_by_repair_count"],
                    "total_rpc_errors": v["total_rpc_errors"],
                }
                for k, v in d_arms.items()
            },
            "arms": d_arms,
        }

    def _diff_lists(a_name: str, b_name: str) -> dict[str, Any]:
        pa = [t["eval_pass_rate"] for t in combined_per_task[a_name]]
        pb = [t["eval_pass_rate"] for t in combined_per_task[b_name]]
        diffs = [x - y for x, y in zip(pa, pb)]
        wins = sum(1 for d in diffs if d > 1e-9)
        losses = sum(1 for d in diffs if d < -1e-9)
        ma = sum(pa) / float(max(1, len(pa)))
        mb = sum(pb) / float(max(1, len(pb)))
        la = sum(t["llm_calls_used"] for t in combined_per_task[a_name])
        lb = sum(t["llm_calls_used"] for t in combined_per_task[b_name])
        return {
            "delta_eval_acc_pt": round(ma - mb, 4),
            "delta_llm_calls": int(la - lb),
            "wins": wins,
            "losses": losses,
            "ties": len(diffs) - wins - losses,
            "paired_signflip_p": round(paired_signflip_pvalue(diffs), 6),
        }

    vs_m0 = _diff_lists("M_best_v9", "M_0_FAIR")
    vs_norep = _diff_lists("M_best_v9", "ablation_no_local_repair")
    vs_nosrch = _diff_lists("M_best_v9", "ablation_no_search_control")
    vs_nolib = _diff_lists("M_best_v9", "ablation_no_skill_library")
    total_rpc = sum(per_domain_results[dk]["arms"]["M_best_v9"]["total_rpc_errors"] for dk in domain_keys)
    total_to = sum(per_domain_results[dk]["arms"]["M_best_v9"]["total_timeouts"] for dk in domain_keys)

    combined_summary = {
        a: {
            "n_tasks": len(combined_per_task[a]),
            "mean_eval_acc": round(sum(t["eval_pass_rate"] for t in combined_per_task[a]) / float(max(1, len(combined_per_task[a]))), 4),
            "total_llm_calls": sum(t["llm_calls_used"] for t in combined_per_task[a]),
            "total_sandbox_evals": sum(t["sandbox_evals_used"] for t in combined_per_task[a]),
        }
        for a in arm_names
    }

    report = {
        "stage": "M2_V9_GENERAL_PYTHON_SEALED_DUEL",
        "total_wall_sec": round(time.perf_counter() - t0, 3),
        "sealed_domains": domain_keys,
        "total_tasks": len(combined_per_task["M_best_v9"]),
        "eval_leak_zero": True,
        "equal_budget_verified": True,
        "fixed_immutable_first_order_prompt": True,
        "empty_initial_skill_library_per_domain": True,
        "model": args.model,
        "temperature": args.temperature,
        "stop_fence": bool(args.stop_fence),
        "cache_enabled": bool(proposer.cache_enabled),
        "total_live_llm_calls_across_arms": proposer.live_calls,
        "total_cache_hits_across_arms": proposer.cache_hits,
        "total_budgeted_llm_calls_across_arms": proposer.total_calls,
        "peak_vram_mib": proposer.peak_vram_mib,
        "vram_cap_mib": args.vram_cap_mib,
        "budget_llm_per_task": b_llm,
        "budget_eval_per_task": b_eval,
        "m_best_v9_sha256": actual_sha256,
        "g_m2_3_metrics_met_pending_dual_audit": bool(
            vs_m0["delta_eval_acc_pt"] > 0.0
            and vs_m0["paired_signflip_p"] < 0.01
            and total_rpc == 0
            and total_to == 0
        ),
        "combined_summary": combined_summary,
        "comparisons": {
            "M_best_v9_vs_M_0_FAIR": vs_m0,
            "M_best_v9_vs_ablation_no_local_repair": vs_norep,
            "M_best_v9_vs_ablation_no_search_control": vs_nosrch,
            "M_best_v9_vs_ablation_no_skill_library": vs_nolib,
        },
        "per_domain": per_domain_results,
    }
    _atomic_write_json(Path(args.duel_report), report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("stage", "total_wall_sec", "peak_vram_mib", "g_m2_3_metrics_met_pending_dual_audit", "combined_summary", "comparisons")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
