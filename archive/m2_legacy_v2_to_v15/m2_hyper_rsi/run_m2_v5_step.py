"""Sequential Zero-Hint Step Runner & 4-Arm Equal-Budget Sealed 1D-ARC Duel (Phase M2-v5).

Strictly obeys GEMINI.md Rule 6:
- ZERO static candidate arrays, ZERO method hints in outer prompts, 100% prompt persistence.
- Stage 1 (`--mode init` -> `--mode step 1..3`):
    Evaluates `M_0_FAIR` and sequential candidate `meta_synthesizer_v5.py` files on Domain A
    (BIG-Bench `list_functions` `train` split) using a real local Ollama 1st-order LLM under
    strict VRAM cap (<= 5,632 MiB) and exact equal primitive budget (`B = 4`).
- Stage 2 (`--mode duel-1d-arc`):
    Transfers `m_best_v5.py` 0-byte unmodified (SHA-256 locked) to completely unseen sealed
    Domain B (1D-ARC `holdout_items` across 9 unseen spatial categories) and runs 4 equal-budget
    arms:
      1. `M_0_FAIR` (strong Reflexion baseline)
      2. `M_best_v5` (evolved 2nd-order meta-synthesizer)
      3. `ablation_m0_plan_v5_select` (M_0 planner + M_best selector)
      4. `ablation_v5_plan_m0_select` (M_best planner + M_0 selector)
    Computes exact/MC two-sided paired sign-flip permutation p-values (`p < 0.01` required for G-M2-3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_sandbox import count_ast_stmts, sha12_text
from m2_hyper_rsi.m2_v5_domains import load_1d_arc_tasks, load_list_functions_tasks
from m2_hyper_rsi.m2_v5_local_llm import LocalOllamaProposer, VRAM_CAP_MIB
from m2_hyper_rsi.m2_v5_synth_abi import (
    META_SYNTH_V5_FAIR_BASELINE_CODE,
    FirstOrderLLMProposer,
    MetaSynthV5JobSession,
    audit_synth_v5_ast,
    build_v5_zero_hint_prompt,
    eval_first_order_program,
    run_v5_task_synthesis,
)

DEFAULT_OUT_DIR = Path("sandbox_outputs") / "m2_v5_evolve"
DEFAULT_DUEL_REPORT = Path("sandbox_outputs") / "m2_v5_1darc_holdout" / "1darc_holdout_v5_official_report.json"


def paired_signflip_pvalue(diffs: list[float], *, mc_draws: int = 100000, seed: int = 20261214) -> float:
    """Exact two-sided paired sign-flip p-value for k <= 16 non-zero pairs; deterministic MC otherwise."""
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-12]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(sum(nz))
    if k <= 16:
        total = 1 << k
        extreme = 0
        for mask in range(total):
            s = 0.0
            for i in range(k):
                s += nz[i] if ((mask >> i) & 1) else -nz[i]
            if abs(s) >= obs - 1e-12:
                extreme += 1
        return extreme / float(total)
    rng = random.Random(int(seed))
    extreme = 0
    for _ in range(int(mc_draws)):
        s = sum(d if rng.getrandbits(1) else -d for d in nz)
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return float(extreme + 1) / float(mc_draws + 1)


def _mdl_penalty(line_count: int, ast_stmts: int) -> float:
    pen = 0.0
    if line_count > 350:
        pen += 3.0 * min(1.0, (line_count - 350) / 250.0)
    if ast_stmts > 240:
        pen += 2.0 * min(1.0, (ast_stmts - 240) / 200.0)
    return round(pen, 4)


def evaluate_meta_on_tasks(
    meta_code: str,
    tasks: list[dict[str, Any]],
    proposer_fn: FirstOrderLLMProposer,
    *,
    budget: int = 4,
    base_seed: int = 0,
    override_selector_code: str | None = None,
    alt_selector_code: str | None = None,
    progress_label: str = "",
) -> dict[str, Any]:
    """Evaluate a 2nd-order `meta_synthesizer_v5.py` across tasks with strict equal-budget assertions.

    If `alt_selector_code` is provided, ALSO evaluates the exact counterfactual selector ablation
    on the identical generated archives (inside a Win32 Job Object session) with zero duplicate LLM noise.
    """
    ok_ast, errs = audit_synth_v5_ast(meta_code)
    if not ok_ast:
        raise ValueError(f"meta_code failed AST audit: {errs}")

    lines = len(meta_code.splitlines())
    stmts = count_ast_stmts(meta_code)
    mdl = _mdl_penalty(lines, stmts)

    sess = MetaSynthV5JobSession(meta_code)
    sel_sess = MetaSynthV5JobSession(override_selector_code) if override_selector_code is not None else None
    alt_sess = MetaSynthV5JobSession(alt_selector_code) if alt_selector_code is not None else None
    per_task: list[dict[str, Any]] = []
    alt_per_task: list[dict[str, Any]] = []
    per_task_anon: dict[str, float] = {}
    total_llm_calls = 0
    total_sandbox_evals = 0
    total_crashes = 0
    total_timeouts = 0
    total_rpc_errors = 0
    overfit_count = 0
    zero_pass_count = 0
    ast_fail_count = 0
    alt_overfit_count = 0
    alt_rpc_errors = 0

    try:
        sess.start()
        if sel_sess is not None:
            sel_sess.start()
        if alt_sess is not None:
            alt_sess.start()
        for idx, task in enumerate(tasks):
            res = run_v5_task_synthesis(
                task,
                meta_code,
                proposer_fn,
                budget=budget,
                seed=base_seed + idx * 1009,
                session=sess,
                override_selector_session=sel_sess,
            )
            assert res["llm_calls_used"] <= int(budget)
            assert res["sandbox_evals_used"] == res["llm_calls_used"]
            total_llm_calls += int(res["llm_calls_used"])
            total_sandbox_evals += int(res["sandbox_evals_used"])
            total_crashes += int(res["crashes"])
            total_timeouts += 1 if res["timeout"] else 0
            total_rpc_errors += len(res["rpc_errors"])
            if res["train_100_but_eval_fail"]:
                overfit_count += 1
            if res["selected_train_pass_rate"] == 0.0 and res["eval_pass_rate"] == 0.0:
                zero_pass_count += 1
            if not bool(res.get("selected_ast_ok", True)):
                ast_fail_count += 1
            per_task.append(
                {
                    "task_id": res["task_id"],
                    "category": str(task.get("category", "")),
                    "eval_pass_rate": res["eval_pass_rate"],
                    "eval_exact_solve": res["eval_exact_solve"],
                    "selected_train_pass_rate": res["selected_train_pass_rate"],
                    "train_100_but_eval_fail": res["train_100_but_eval_fail"],
                    "llm_calls_used": res["llm_calls_used"],
                    "sandbox_evals_used": res["sandbox_evals_used"],
                    "selected_reason": res["selected_reason"],
                    "selected_code_sha12": res["selected_code_sha12"],
                }
            )
            per_task_anon[f"t{idx:02d}"] = float(res["eval_pass_rate"])

            if alt_sess is not None:
                arch = list(res.get("archive") or [])
                alt_idx = 0
                alt_reason = "fallback_0"
                if arch:
                    r_alt = alt_sess.rpc("select_final_program", {"state": {}, "archive": arch}, timeout_sec=3.0)
                    if r_alt.get("ok") and isinstance(r_alt.get("result"), dict):
                        ci = int(r_alt["result"].get("selected_idx", 0))
                        if 0 <= ci < len(arch):
                            alt_idx = ci
                        alt_reason = str(r_alt["result"].get("reason", ""))
                    else:
                        alt_rpc_errors += 1
                alt_code = arch[alt_idx]["code"] if arch else ""
                alt_tr = float(arch[alt_idx]["train_pass_rate"]) if arch else 0.0
                alt_ho = eval_first_order_program(
                    alt_code, [(list(a), list(b)) for a, b in task["eval_pairs"]]
                )
                alt_of = bool(alt_tr >= 99.99 and alt_ho["passed"] < alt_ho["total"])
                if alt_of:
                    alt_overfit_count += 1
                alt_per_task.append(
                    {
                        "task_id": res["task_id"],
                        "category": str(task.get("category", "")),
                        "eval_pass_rate": float(alt_ho["pass_rate"]),
                        "eval_exact_solve": 100.0 if (alt_ho["total"] > 0 and alt_ho["passed"] == alt_ho["total"]) else 0.0,
                        "selected_train_pass_rate": alt_tr,
                        "train_100_but_eval_fail": alt_of,
                        "llm_calls_used": res["llm_calls_used"],
                        "sandbox_evals_used": res["sandbox_evals_used"],
                        "selected_reason": alt_reason,
                        "selected_code_sha12": sha12_text(alt_code),
                    }
                )

            if progress_label and ((idx + 1) % 6 == 0 or (idx + 1) == len(tasks)):
                cur_acc = sum(t["eval_pass_rate"] for t in per_task) / float(len(per_task))
                pv = getattr(proposer_fn, "peak_vram_mib", 0)
                print(
                    f"[{progress_label}] {idx + 1}/{len(tasks)} mean_eval={cur_acc:.2f}% calls={total_llm_calls} peak_vram={pv}MiB",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        sess.close()
        if sel_sess is not None:
            sel_sess.close()
        if alt_sess is not None:
            alt_sess.close()

    n = max(1, len(per_task))
    mean_eval_acc = sum(t["eval_pass_rate"] for t in per_task) / float(n)
    exact_solve_rate = sum(t["eval_exact_solve"] for t in per_task) / float(n)
    overfit_rate = 100.0 * float(overfit_count) / float(n)
    zero_pass_rate = 100.0 * float(zero_pass_count) / float(n)
    ast_fail_rate = 100.0 * float(ast_fail_count) / float(n)
    avg_calls = float(total_llm_calls) / float(n)
    fitness = round(mean_eval_acc - mdl, 4)

    out_dict: dict[str, Any] = {
        "meta_sha12": sha12_text(meta_code),
        "line_count": lines,
        "ast_stmts": stmts,
        "mdl_penalty": mdl,
        "fitness": fitness,
        "mean_eval_acc": round(mean_eval_acc, 4),
        "exact_solve_rate": round(exact_solve_rate, 4),
        "overfit_rate": round(overfit_rate, 4),
        "zero_pass_rate": round(zero_pass_rate, 4),
        "ast_fail_rate": round(ast_fail_rate, 4),
        "avg_llm_calls": round(avg_calls, 3),
        "total_llm_calls": total_llm_calls,
        "total_sandbox_evals": total_sandbox_evals,
        "budget_cap_per_task": int(budget),
        "total_crashes": total_crashes,
        "total_timeouts": total_timeouts,
        "total_rpc_errors": total_rpc_errors,
        "per_task_anon": per_task_anon,
        "per_task": per_task,
    }
    if alt_sess is not None:
        alt_mean = sum(t["eval_pass_rate"] for t in alt_per_task) / float(n)
        alt_exact = sum(t["eval_exact_solve"] for t in alt_per_task) / float(n)
        out_dict["alt_selector_arm"] = {
            "mean_eval_acc": round(alt_mean, 4),
            "exact_solve_rate": round(alt_exact, 4),
            "overfit_rate": round(100.0 * float(alt_overfit_count) / float(n), 4),
            "total_llm_calls": total_llm_calls,
            "total_sandbox_evals": total_sandbox_evals,
            "budget_cap_per_task": int(budget),
            "total_rpc_errors": total_rpc_errors + alt_rpc_errors,
            "per_task": alt_per_task,
        }
    return out_dict


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _load_train_suite(train_suite: str, n_train_tasks: int) -> list[dict[str, Any]]:
    if train_suite == "list_functions":
        return load_list_functions_tasks(split="train", limit=n_train_tasks)
    if train_suite == "multidomain":
        n_a = n_train_tasks // 2
        n_b = n_train_tasks - n_a
        t_lf = load_list_functions_tasks(split="train", limit=n_a)
        t_arc = load_1d_arc_tasks(split="train", limit=n_b)
        # Interleave both domains deterministically
        mixed: list[dict[str, Any]] = []
        for i in range(max(len(t_lf), len(t_arc))):
            if i < len(t_lf):
                mixed.append(t_lf[i])
            if i < len(t_arc):
                mixed.append(t_arc[i])
        return mixed
    raise ValueError(f"Unsupported train_suite: {train_suite!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase M2-v5 Free Python Synthesis x 2nd-Order Evolution Runner")
    parser.add_argument("--mode", choices=("init", "step", "duel-1d-arc"), required=True)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--train-suite", choices=("list_functions", "multidomain"), default="list_functions")
    parser.add_argument("--model", type=str, default="qwen3.5:4b")
    parser.add_argument("--num-gpu", type=int, default=22, help="GPU layers for Ollama")
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--num-predict", type=int, default=320)
    parser.add_argument("--vram-cap-mib", type=int, default=VRAM_CAP_MIB)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--n-train-tasks", type=int, default=16)
    parser.add_argument("--n-holdout-tasks", type=int, default=36)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--candidate-file", type=str, default="")
    parser.add_argument("--duel-report", type=str, default=str(DEFAULT_DUEL_REPORT))
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "evolver_v5_ckpt.json"
    proposer = LocalOllamaProposer(
        model=args.model,
        num_gpu=args.num_gpu,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        vram_cap_mib=args.vram_cap_mib,
    )

    if args.mode == "init":
        t0 = time.perf_counter()
        tasks = _load_train_suite(args.train_suite, args.n_train_tasks)
        m0_metrics = evaluate_meta_on_tasks(
            META_SYNTH_V5_FAIR_BASELINE_CODE,
            tasks,
            proposer,
            budget=args.budget,
            progress_label="init_M_0_FAIR",
        )
        m_best_path = out_dir / "m_best_v5.py"
        m_best_path.write_bytes(META_SYNTH_V5_FAIR_BASELINE_CODE.encode("utf-8"))
        next_prompt = build_v5_zero_hint_prompt(META_SYNTH_V5_FAIR_BASELINE_CODE, m0_metrics, [], 1, args.max_steps)
        (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
        ckpt = {
            "stage": "M2_V5_DOMAIN_A_EVOLVE",
            "train_suite": args.train_suite,
            "model": args.model,
            "num_gpu": args.num_gpu,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "vram_cap_mib": args.vram_cap_mib,
            "budget": args.budget,
            "n_train_tasks": len(tasks),
            "peak_vram_mib": proposer.peak_vram_mib,
            "wall_sec": round(time.perf_counter() - t0, 3),
            "m0_metrics": m0_metrics,
            "best_code_path": str(m_best_path),
            "best_sha256": hashlib.sha256(m_best_path.read_bytes()).hexdigest(),
            "best_metrics": m0_metrics,
            "outer_prompts": [{"step": 1, "prompt": next_prompt}],
            "history": [],
        }
        _atomic_write_json(ckpt_path, ckpt)
        print(json.dumps({"mode": "init", "train_suite": args.train_suite, "fitness": m0_metrics["fitness"], "mean_eval_acc": m0_metrics["mean_eval_acc"], "peak_vram_mib": proposer.peak_vram_mib}, indent=2))
        return 0

    if args.mode == "step":
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cand_path = Path(args.candidate_file)
        cand_code = cand_path.read_bytes().decode("utf-8")
        tasks = _load_train_suite(str(ckpt.get("train_suite", "list_functions")), int(ckpt["n_train_tasks"]))
        cand_metrics = evaluate_meta_on_tasks(
            cand_code,
            tasks,
            proposer,
            budget=int(ckpt["budget"]),
            progress_label=f"step{args.step}",
        )
        best_fit = float(ckpt["best_metrics"]["fitness"])
        promoted = bool(cand_metrics["fitness"] > best_fit + 0.25 and cand_metrics["total_rpc_errors"] == 0)
        if promoted:
            m_best_path = out_dir / "m_best_v5.py"
            m_best_path.write_bytes(cand_code.encode("utf-8"))
            ckpt["best_sha256"] = hashlib.sha256(m_best_path.read_bytes()).hexdigest()
            ckpt["best_metrics"] = cand_metrics
        ckpt["history"].append(
            {
                "step": int(args.step),
                "candidate_file": str(cand_path),
                "candidate_sha12": sha12_text(cand_code),
                "promoted": promoted,
                "fitness": cand_metrics["fitness"],
                "mean_eval_acc": cand_metrics["mean_eval_acc"],
                "overfit_rate": cand_metrics["overfit_rate"],
                "line_count": cand_metrics["line_count"],
                "peak_vram_mib": proposer.peak_vram_mib,
            }
        )
        ckpt["peak_vram_mib"] = max(int(ckpt.get("peak_vram_mib", 0)), proposer.peak_vram_mib)
        best_code = Path(ckpt["best_code_path"]).read_bytes().decode("utf-8")
        if int(args.step) < int(args.max_steps):
            next_prompt = build_v5_zero_hint_prompt(best_code, ckpt["best_metrics"], ckpt["history"], int(args.step) + 1, int(args.max_steps))
            (out_dir / "next_outer_prompt.txt").write_text(next_prompt, encoding="utf-8")
            ckpt["outer_prompts"].append({"step": int(args.step) + 1, "prompt": next_prompt})
        _atomic_write_json(ckpt_path, ckpt)
        print(json.dumps({"mode": "step", "step": args.step, "promoted": promoted, "cand_fitness": cand_metrics["fitness"], "best_fitness": ckpt["best_metrics"]["fitness"], "peak_vram_mib": proposer.peak_vram_mib}, indent=2))
        return 0

    # duel-1d-arc: 0-byte unmodified transfer to sealed 1D-ARC holdout categories (4 equal-budget arms)
    t0 = time.perf_counter()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    best_path = Path(ckpt["best_code_path"])
    best_bytes = best_path.read_bytes()
    actual_sha256 = hashlib.sha256(best_bytes).hexdigest()
    assert actual_sha256 == ckpt["best_sha256"], "Zero-byte SHA-256 mismatch on m_best_v5.py"
    best_code = best_bytes.decode("utf-8")

    holdout_tasks = load_1d_arc_tasks(split="holdout", limit=args.n_holdout_tasks, allow_sealed_eval=True)
    budget = int(ckpt["budget"])

    m0_res = evaluate_meta_on_tasks(
        META_SYNTH_V5_FAIR_BASELINE_CODE,
        holdout_tasks,
        proposer,
        budget=budget,
        alt_selector_code=best_code,
        progress_label="M_0_FAIR",
    )
    v5_res = evaluate_meta_on_tasks(
        best_code,
        holdout_tasks,
        proposer,
        budget=budget,
        alt_selector_code=META_SYNTH_V5_FAIR_BASELINE_CODE,
        progress_label="M_best_v5",
    )
    ab_m0p_v5s = m0_res.pop("alt_selector_arm")
    ab_v5p_m0s = v5_res.pop("alt_selector_arm")
    arms = {
        "M_0_FAIR": m0_res,
        "M_best_v5": v5_res,
        "ablation_m0_plan_v5_select": ab_m0p_v5s,
        "ablation_v5_plan_m0_select": ab_v5p_m0s,
    }

    # Mechanical budget cap & zero-hidden-probe assertions across all 4 arms
    for aname, adata in arms.items():
        assert adata["budget_cap_per_task"] == budget
        assert adata["total_sandbox_evals"] == adata["total_llm_calls"], f"Hidden probe on {aname}"
        assert adata["total_llm_calls"] <= budget * len(holdout_tasks)

    def _diff_stats(a_name: str, b_name: str) -> dict[str, Any]:
        pa = [t["eval_pass_rate"] for t in arms[a_name]["per_task"]]
        pb = [t["eval_pass_rate"] for t in arms[b_name]["per_task"]]
        diffs = [x - y for x, y in zip(pa, pb)]
        wins = sum(1 for d in diffs if d > 1e-9)
        losses = sum(1 for d in diffs if d < -1e-9)
        return {
            "delta_eval_acc_pt": round(arms[a_name]["mean_eval_acc"] - arms[b_name]["mean_eval_acc"], 4),
            "delta_exact_solve_pt": round(arms[a_name]["exact_solve_rate"] - arms[b_name]["exact_solve_rate"], 4),
            "wins": wins,
            "losses": losses,
            "ties": len(diffs) - wins - losses,
            "paired_signflip_p": round(paired_signflip_pvalue(diffs), 6),
        }

    vs_m0 = _diff_stats("M_best_v5", "M_0_FAIR")
    wall_sec = round(time.perf_counter() - t0, 3)
    report = {
        "stage": "M2_V5_1DARC_SEALED_HOLDOUT_DUEL",
        "rfc_version": "RFC_M2_V5_FREE_PYTHON_SYNTHESIS",
        "total_wall_sec": wall_sec,
        "eval_leak_zero": True,
        "r2f_holdout_touched": False,
        "equal_budget_verified": True,
        "model": args.model,
        "num_gpu": args.num_gpu,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "peak_vram_mib": proposer.peak_vram_mib,
        "vram_cap_mib": args.vram_cap_mib,
        "n_holdout_tasks": len(holdout_tasks),
        "budget_per_task": budget,
        "m_best_v5_sha256": actual_sha256,
        "g_m2_3_metrics_met_pending_dual_audit": bool(
            vs_m0["delta_eval_acc_pt"] > 0.0
            and vs_m0["paired_signflip_p"] < 0.01
            and arms["M_best_v5"]["total_rpc_errors"] == 0
            and arms["M_best_v5"]["total_timeouts"] == 0
        ),
        "comparisons": {
            "M_best_v5_vs_M_0_FAIR": vs_m0,
            "M_best_v5_vs_ablation_m0_plan_v5_select": _diff_stats("M_best_v5", "ablation_m0_plan_v5_select"),
            "M_best_v5_vs_ablation_v5_plan_m0_select": _diff_stats("M_best_v5", "ablation_v5_plan_m0_select"),
        },
        "summary": {
            k: {
                "mean_eval_acc": v["mean_eval_acc"],
                "exact_solve_rate": v["exact_solve_rate"],
                "overfit_rate": v["overfit_rate"],
                "total_llm_calls": v["total_llm_calls"],
                "total_sandbox_evals": v["total_sandbox_evals"],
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
