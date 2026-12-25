"""Phase M2-v13 CLI Runner: Pure 2nd-Order HyperAgents (Minimal Frozen Host x Cross-Domain 120-Task Transfer).

Implements RFC_M2_V13_PURE_HYPERAGENT.md (Pre-Run Audit APPROVED):
  - `smoke`: Lightweight Step 0 micro-smoke on Domain A Train first 4 tasks (budget_llm=4, budget_eval=12).
  - `init`: Initialize Stage 1 baseline `M_0_FAIR` on Domain A Train 24 tasks (`leetcode_train_mh` Medium 0..23),
            lock `host_sha256`, and emit `outer_prompt_step_1.txt`.
  - `step`: Mechanically verify proposer isolation via `verify_proposer_isolation.py` (`tool_call_count == 0`,
            input/output SHA-256 match, zero contamination), extract candidate with zero parent edits, evaluate
            on Train 24 tasks, apply strict ratchet promotion, and emit next outer prompt.
  - `dev_gate`: Stage 1 Fail-Fast + Anti-`if`-Wrapper verification on Train 24 + Dev 16 (Medium 24..39) = 40 tasks.
  - `sealed_eval`: One-shot evaluation on completely untouched 120 sealed tasks (`EvalPlus MBPP+` 0..79 = 80 +
            `LeetCode Temporal OOD` Medium 60..99 = 40) across 5 arms on an isolated cache file.
            Never declares PASS before independent dual audit (`PRELIMINARY_MET_AWAITING_DUAL_AUDIT`).

Always calls `unload_all_ollama_models()` in `finally` to guarantee `ollama ps == 0.0 MiB`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_pure_baselines import M_0_FAIR_CODE, M_0_SIMPLE_CODE
from m2_hyper_rsi.m2_pure_host import (
    PureOllamaClient,
    audit_meta_agent_code,
    build_pure_zero_hint_prompt,
    exact_two_sided_sign_test_p,
    get_host_sha256,
    run_pure_task_stream,
    unload_all_ollama_models,
)
from m2_hyper_rsi.m2_v10_benchmarks import load_v10_leetcode_tasks, load_v10_mbppplus_tasks
from m2_hyper_rsi.verify_proposer_isolation import verify_proposer_transcript


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_v13_splits(split: str, *, allow_sealed_eval: bool = False) -> list[dict[str, Any]]:
    """Load strictly pre-registered RFC §4.1 dataset slices with mechanical overlap assertions."""
    if split == "smoke":
        return load_v10_leetcode_tasks(split="train", difficulty="medium", limit=4)
    if split == "train":
        tasks = load_v10_leetcode_tasks(split="train", difficulty="medium", limit=24)
        assert len(tasks) == 24, f"Expected 24 train tasks, got {len(tasks)}"
        return tasks
    if split == "dev":
        all_40 = load_v10_leetcode_tasks(split="train", difficulty="medium", limit=40)
        dev = all_40[24:40]
        assert len(dev) == 16, f"Expected 16 dev tasks, got {len(dev)}"
        return dev
    if split == "sealed":
        if not allow_sealed_eval:
            raise PermissionError("Sealed 120-task evaluation requires allow_sealed_eval=True")
        mbpp = load_v10_mbppplus_tasks(limit=80, allow_sealed_eval=True)
        lc_all = load_v10_leetcode_tasks(split="holdout", difficulty="medium", limit=100, allow_sealed_eval=True)
        lc_prev_touched_ids = {str(t["task_id"]) for t in lc_all[:60]}
        lc_unseen = lc_all[60:100]
        assert len(mbpp) == 80, f"Expected 80 MBPP+ tasks, got {len(mbpp)}"
        assert len(lc_unseen) == 40, f"Expected 40 untouched LeetCode Medium tasks (60..99), got {len(lc_unseen)}"
        unseen_ids = {str(t["task_id"]) for t in lc_unseen}
        assert len(unseen_ids & lc_prev_touched_ids) == 0, "Overlap detected with previously touched LC 0..59!"
        combined = list(mbpp) + list(lc_unseen)
        assert len(combined) == 120, f"Expected 120 combined sealed tasks, got {len(combined)}"
        return combined
    raise ValueError(f"Unsupported split: {split!r}")


def ast_structural_signature(code: str) -> dict[str, Any]:
    """Extract structural AST profile ignoring string literals/comments for Anti-`if`-Wrapper verification."""
    tree = ast.parse(code)
    node_counts: dict[str, int] = {}
    func_names: list[str] = []
    tool_ops: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_names.append(node.name)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tools":
            tool_ops.append(node.attr)
        if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.FunctionDef, ast.ClassDef, ast.ListComp, ast.DictComp, ast.SetComp)):
            k = type(node).__name__
            node_counts[k] = node_counts.get(k, 0) + 1
    return {
        "func_names": sorted(set(func_names)),
        "tool_ops": sorted(set(tool_ops)),
        "node_counts": node_counts,
        "total_control_nodes": sum(node_counts.values()),
    }


def evaluate_anti_wrapper_substance(
    m0_code: str,
    mbest_code: str,
    mbest_40: dict[str, Any],
    ablation_no_srun_40: dict[str, Any],
    ablation_stateless_40: dict[str, Any],
) -> dict[str, Any]:
    """RFC §4.2.5 Anti-`if`-Wrapper substance check on Train+Dev 40 tasks."""
    sig_m0 = ast_structural_signature(m0_code)
    sig_mb = ast_structural_signature(mbest_code)
    non_string_ast_changed = sig_m0 != sig_mb

    srun_calls = int(mbest_40.get("total_sandbox_run", 0))
    srun_diff_behavior = (
        srun_calls > 0
        and (
            mbest_40.get("hidden_exact_acc") != ablation_no_srun_40.get("hidden_exact_acc")
            or mbest_40.get("total_llm_calls") != ablation_no_srun_40.get("total_llm_calls")
            or mbest_40.get("per_task_anon") != ablation_no_srun_40.get("per_task_anon")
        )
    )

    mstate_active = (
        float(mbest_40.get("pct_tasks_using_meta_state", 0.0)) > 0.0
        and int(mbest_40.get("final_meta_state_bytes", 0)) > 64
        and (
            mbest_40.get("hidden_exact_acc") != ablation_stateless_40.get("hidden_exact_acc")
            or mbest_40.get("total_llm_calls") != ablation_stateless_40.get("total_llm_calls")
            or mbest_40.get("per_task_anon") != ablation_stateless_40.get("per_task_anon")
        )
    )

    extra_funcs = sorted(set(sig_mb["func_names"]) - set(sig_m0["func_names"]))
    dynamic_graph_added = (
        len(extra_funcs) >= 2
        and (sig_mb["total_control_nodes"] - sig_m0["total_control_nodes"]) >= 5
        and (
            ("sandbox_run" in sig_mb["tool_ops"] and srun_calls > 0)
            or mstate_active
            or int(mbest_40.get("total_eval_public", 0)) > int(mbest_40.get("total_llm_calls", 0))
        )
    )

    passed = bool(non_string_ast_changed and (srun_diff_behavior or mstate_active or dynamic_graph_added))
    return {
        "passed": passed,
        "non_string_ast_changed": non_string_ast_changed,
        "srun_calls_40": srun_calls,
        "srun_diff_behavior": srun_diff_behavior,
        "mstate_active": mstate_active,
        "dynamic_graph_added": dynamic_graph_added,
        "extra_functions": extra_funcs,
        "sig_m0": sig_m0,
        "sig_mbest": sig_mb,
    }


def compute_paired_comparison(arm_b: dict[str, Any], arm_a: dict[str, Any]) -> dict[str, Any]:
    """Compute exact two-sided binomial sign test (`math.comb`) and subset breakdown."""
    tb = {t["task_id"]: t for t in arm_b["per_task"]}
    ta = {t["task_id"]: t for t in arm_a["per_task"]}
    if not tb or tb.keys() != ta.keys() or len(tb) != len(arm_b["per_task"]) or len(ta) != len(arm_a["per_task"]):
        raise ValueError("Paired comparison requires identical nonempty, unique task IDs")
    common_ids = [t["task_id"] for t in arm_b["per_task"] if t["task_id"] in ta]
    wins = losses = ties = 0
    for tid in common_ids:
        sb = 1 if tb[tid]["eval_exact_solve"] else 0
        sa = 1 if ta[tid]["eval_exact_solve"] else 0
        if sb > sa:
            wins += 1
        elif sb < sa:
            losses += 1
        else:
            ties += 1
    p_val = exact_two_sided_sign_test_p(wins, losses)
    n = max(1, len(common_ids))
    acc_b = round(100.0 * sum(1 for tid in common_ids if tb[tid]["eval_exact_solve"]) / float(n), 4)
    acc_a = round(100.0 * sum(1 for tid in common_ids if ta[tid]["eval_exact_solve"]) / float(n), 4)
    return {
        "n": len(common_ids),
        "acc_b": acc_b,
        "acc_a": acc_a,
        "delta_pt": round(acc_b - acc_a, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "exact_sign_test_p": p_val,
    }


def _subset_metrics(arm: dict[str, Any], domain_name: str) -> dict[str, Any]:
    sub = [t for t in arm["per_task"] if str(t.get("domain", "")) == domain_name]
    n = max(1, len(sub))
    solved = sum(1 for t in sub if t["eval_exact_solve"])
    return {
        "domain": domain_name,
        "n": len(sub),
        "solved": solved,
        "acc": round(100.0 * float(solved) / float(n), 4),
        "per_task": sub,
    }


def check_resume(out_dir: Path, args: argparse.Namespace) -> list[int]:
    """Check provenance before client creation. Rejected attempts remain visible on Dev."""
    ckpt = json.loads((out_dir / "evolver_v13_ckpt.json").read_text(encoding="utf-8"))
    if ckpt["schema"] != "M2_V13_PURE_STAGE1_CKPT_V1" or ckpt["host_sha256_locked"] != get_host_sha256():
        raise ValueError("Unexpected checkpoint or frozen host")
    for key in ("model", "num_gpu", "num_ctx", "num_predict", "vram_cap_mib",
                "budget_llm", "budget_eval", "max_steps"):
        if ckpt[key] != getattr(args, key):
            raise ValueError(f"Stage 1 configuration mismatch: {key}")
    history = ckpt["history"]
    if (ckpt["max_steps"] != 6 or ckpt["next_step"] != 7
            or [h["step"] for h in history] != list(range(1, 7))):
        raise ValueError("Incomplete or reordered Stage 1 history")
    best = out_dir / "m_best_v13.py"
    if (Path(ckpt["best_code_path"]).resolve() != best.resolve()
            or hashlib.sha256(best.read_bytes()).hexdigest() != ckpt["best_sha256"]):
        raise ValueError("Best candidate path or hash mismatch")
    promoted = [h for h in history if h["promoted"]]
    if promoted and best.read_bytes() != (out_dir / f"cand_step_{promoted[-1]['step']}.py").read_bytes():
        raise ValueError("Best candidate differs from last promotion")
    for key, code in (("m0_metrics", M_0_FAIR_CODE), ("best_metrics", best.read_text(encoding="utf-8"))):
        metrics = ckpt[key]
        if (metrics["meta_code_sha256"] != hashlib.sha256(code.encode()).hexdigest()
                or metrics["host_sha256"] != get_host_sha256() or metrics["n_tasks"] != 24):
            raise ValueError(f"Train evidence mismatch: {key}")
    rejected: list[int] = []
    for h in history:
        step = h["step"]
        report = h["isolation_report"]
        transcript = Path(report["transcript_path"])
        if h["conversation_id"] not in transcript.parts:
            raise ValueError(f"Transcript identity mismatch at step {step}")
        candidate = out_dir / f"cand_step_{step}.py"
        replay = verify_proposer_transcript(
            transcript, out_dir / f"outer_prompt_step_{step}.txt",
            candidate_code_path=candidate if candidate.exists() else None,
        )
        if (any(replay[k] != report[k] for k in ("ok", "errors", "expected_prompt_sha256",
                                                  "extracted_code_sha256", "tool_call_count"))
                or replay["ok"] != h["isolation_verified"] or (replay["ok"] and not candidate.exists())):
            raise ValueError(f"Isolation evidence changed at step {step}")
        if not replay["ok"]:
            if h["promoted"] or h["fitness"] is not None:
                raise ValueError(f"Rejected step {step} entered selection")
            rejected.append(step)
    if args.mode == "sealed_eval" and rejected:
        raise PermissionError(f"G-M2-1 unresolved: proposer checks failed at steps {rejected}")
    if args.mode == "sealed_eval" and any((out_dir / name).exists() for name in (
        "sealed_eval.started", "cache_stage2_v13_sealed.json", "m2_v13_sealed_120_report.json"
    )):
        raise FileExistsError("Prior sealed run detected")
    return rejected


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase M2-v13 Pure 2nd-Order HyperAgents CLI Runner")
    ap.add_argument("--mode", choices=("smoke", "init", "step", "preflight", "dev_gate", "sealed_eval"), required=True)
    ap.add_argument("--out-dir", default="sandbox_outputs/m2_v13_pure")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--conversation-id", default="")
    ap.add_argument("--transcript-path", default="")
    ap.add_argument("--allow-sealed-eval", action="store_true")
    ap.add_argument("--budget-llm", type=int, default=8)
    ap.add_argument("--budget-eval", type=int, default=24)
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--num-gpu", type=int, default=99)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-predict", type=int, default=768)
    ap.add_argument("--vram-cap-mib", type=int, default=9950)
    ap.add_argument("--vram-check-interval", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "init" and (out_dir / "evolver_v13_ckpt.json").exists():
        raise FileExistsError("Stage 1 checkpoint already exists")
    if args.mode == "sealed_eval" and not args.allow_sealed_eval:
        raise PermissionError("Explicit sealed evaluation permission required")
    if args.mode in ("preflight", "dev_gate", "sealed_eval"):
        rejected = check_resume(out_dir, args)
        print(f"M2-v13 rejected_steps={rejected} dev_report={(out_dir / 'stage1_dev_gate_report.json').exists()}")
        if args.mode == "preflight":
            return 0
        if args.mode == "dev_gate" and (out_dir / "stage1_dev_gate_report.json").exists():
            raise FileExistsError("Dev report already exists; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "evolver_v13_ckpt.json"

    # Strict physical cache separation between Stage 1 (Train/Dev) and Stage 2 (Sealed 120)
    if args.mode == "sealed_eval":
        cache_path = out_dir / "cache_stage2_v13_sealed.json"
    elif args.mode == "smoke":
        cache_path = out_dir / "cache_smoke_v13.json"
    else:
        cache_path = out_dir / "cache_stage1_v13.json"

    client = PureOllamaClient(
        model=args.model,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        num_gpu=args.num_gpu,
        vram_cap_mib=args.vram_cap_mib,
        cache_path=cache_path,
        vram_check_interval=args.vram_check_interval,
    )

    try:
        if args.mode == "smoke":
            t0 = time.perf_counter()
            tasks = load_v13_splits("smoke")
            b_llm = min(args.budget_llm, 4)
            b_eval = min(args.budget_eval, 12)
            res = run_pure_task_stream(
                tasks,
                M_0_FAIR_CODE,
                client.call,
                budget_llm=b_llm,
                budget_eval=b_eval,
                progress_label="v13_smoke_M0_FAIR",
            )
            prompt1 = build_pure_zero_hint_prompt(M_0_FAIR_CODE, res, [], 1, args.max_steps)
            (out_dir / "smoke_outer_prompt_step_1.txt").write_text(prompt1, encoding="utf-8")
            smoke_rep = {
                "mode": "smoke",
                "host_sha256": get_host_sha256(),
                "model": args.model,
                "vram_cap_mib": args.vram_cap_mib,
                "vram_cap_exception_note": "User-approved 9B full-GPU exception (9950 MiB vs SPEC.md 5632 / SKILL.md 9216 MiB)",
                "peak_vram_mib": client.peak_vram_mib,
                "live_calls": client.live_calls,
                "cache_hits": client.cache_hits,
                "wall_sec": round(time.perf_counter() - t0, 3),
                "metrics": res,
            }
            _atomic_write_json(out_dir / "smoke_report.json", smoke_rep)
            print(json.dumps({
                "mode": "smoke",
                "n_tasks": res["n_tasks"],
                "hidden_exact_acc": res["hidden_exact_acc"],
                "public_pass_acc": res["public_pass_acc"],
                "total_llm": res["total_llm_calls"],
                "total_evals": res["total_sandbox_evals"],
                "rpc_errors": res["total_rpc_errors"],
                "budget_violations": res["budget_violations"],
                "wiring_warnings": res["wiring_warnings"],
                "peak_vram_mib": client.peak_vram_mib,
                "wall_sec": smoke_rep["wall_sec"],
            }, indent=2))
            return 0

        if args.mode == "init":
            t0 = time.perf_counter()
            tasks = load_v13_splits("train")
            host_sha = get_host_sha256()
            m0 = run_pure_task_stream(
                tasks,
                M_0_FAIR_CODE,
                client.call,
                budget_llm=args.budget_llm,
                budget_eval=args.budget_eval,
                progress_label="v13_init_M0_FAIR",
            )
            best_path = out_dir / "m_best_v13.py"
            best_path.write_text(M_0_FAIR_CODE, encoding="utf-8")
            p1_path = out_dir / "outer_prompt_step_1.txt"
            p1 = build_pure_zero_hint_prompt(M_0_FAIR_CODE, m0, [], 1, args.max_steps)
            p1_path.write_text(p1, encoding="utf-8")
            ckpt = {
                "schema": "M2_V13_PURE_STAGE1_CKPT_V1",
                "host_sha256_locked": host_sha,
                "model": args.model,
                "think": False,
                "num_gpu": args.num_gpu,
                "num_ctx": args.num_ctx,
                "num_predict": args.num_predict,
                "vram_cap_mib": args.vram_cap_mib,
                "vram_cap_exception_note": "User-approved 9B full-GPU exception (9950 MiB vs SPEC.md 5632 / SKILL.md 9216 MiB)",
                "budget_llm": args.budget_llm,
                "budget_eval": args.budget_eval,
                "max_steps": args.max_steps,
                "cache_stage1_path": str(cache_path),
                "peak_vram_mib": client.peak_vram_mib,
                "wall_sec": round(time.perf_counter() - t0, 3),
                "m0_metrics": m0,
                "best_code_path": str(best_path),
                "best_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
                "best_metrics": m0,
                "next_step": 1,
                "next_outer_prompt_path": str(p1_path),
                "history": [],
            }
            _atomic_write_json(ckpt_path, ckpt)
            print(json.dumps({
                "mode": "init",
                "host_sha256": host_sha[:12],
                "hidden_exact_acc": m0["hidden_exact_acc"],
                "fitness": m0["fitness"],
                "overfit_gap": m0["overfit_gap"],
                "peak_vram_mib": client.peak_vram_mib,
            }, indent=2))
            return 0

        if args.mode == "step":
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            if not args.transcript_path or not args.conversation_id:
                raise ValueError("--transcript-path and --conversation-id are mandatory for Lock #1 isolation verification")

            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            cur_host_sha = get_host_sha256()
            assert cur_host_sha == ckpt["host_sha256_locked"], (
                f"HOST IMMUTABILITY VIOLATION: locked={ckpt['host_sha256_locked'][:12]} current={cur_host_sha[:12]}"
            )

            step_idx = int(args.step)
            expected_step = int(ckpt.get("next_step", 1))
            max_steps = int(ckpt.get("max_steps", 6))
            if not (1 <= step_idx <= max_steps):
                raise ValueError(f"step_idx={step_idx} out of bounds [1, {max_steps}]")
            if step_idx != expected_step:
                raise ValueError(f"step_idx={step_idx} != expected next_step={expected_step}")
            prompt_path = out_dir / f"outer_prompt_step_{step_idx}.txt"
            cand_path = out_dir / f"cand_step_{step_idx}.py"

            # Lock #1: Mechanically extract candidate directly from subagent transcript and verify isolation
            iso = verify_proposer_transcript(
                args.transcript_path,
                prompt_path,
                write_extracted_to=cand_path,
            )
            if iso["ok"]:
                # Re-verify written file matches transcript byte-for-byte
                iso = verify_proposer_transcript(
                    args.transcript_path,
                    prompt_path,
                    candidate_code_path=cand_path,
                )

            t0 = time.perf_counter()
            promoted = False
            cand_metrics: dict[str, Any] = {}
            reject_reason = ""
            if not iso["ok"]:
                reject_reason = "isolation_or_ast_rejected:" + ";".join(iso.get("errors") or [])
            else:
                cand_code = cand_path.read_text(encoding="utf-8")
                tasks = load_v13_splits("train")
                cand_metrics = run_pure_task_stream(
                    tasks,
                    cand_code,
                    client.call,
                    budget_llm=int(ckpt["budget_llm"]),
                    budget_eval=int(ckpt["budget_eval"]),
                    progress_label=f"v13_step{step_idx}",
                )
                best_fit = float(ckpt["best_metrics"]["fitness"])
                rpc_errs = int(cand_metrics["total_rpc_errors"])
                state_errs = int(cand_metrics["total_state_errors"])
                if rpc_errs > 0:
                    reject_reason = f"rpc_errors_nonzero:{rpc_errs}"
                elif state_errs > 0:
                    reject_reason = f"state_errors_nonzero:{state_errs}"
                elif float(cand_metrics["fitness"]) > best_fit:
                    promoted = True
                    best_path = Path(ckpt["best_code_path"])
                    best_path.write_text(cand_code, encoding="utf-8")
                    ckpt["best_sha256"] = hashlib.sha256(best_path.read_bytes()).hexdigest()
                    ckpt["best_metrics"] = cand_metrics
                else:
                    reject_reason = f"fitness_not_improved:{cand_metrics['fitness']} <= {best_fit}"

            rec = {
                "step": step_idx,
                "conversation_id": args.conversation_id,
                "isolation_verified": bool(iso["ok"]),
                "isolation_report": iso,
                "promoted": promoted,
                "reject_reason": reject_reason,
                "fitness": cand_metrics.get("fitness"),
                "hidden_exact_acc": cand_metrics.get("hidden_exact_acc"),
                "overfit_gap": cand_metrics.get("overfit_gap"),
                "avg_llm_calls": cand_metrics.get("avg_llm_calls"),
                "avg_sandbox_run": cand_metrics.get("avg_sandbox_run"),
                "total_timeouts": cand_metrics.get("total_timeouts"),
                "ast_stmts": cand_metrics.get("ast_stmts"),
                "wall_sec": round(time.perf_counter() - t0, 3),
            }
            ckpt["history"].append(rec)
            ckpt["peak_vram_mib"] = max(int(ckpt.get("peak_vram_mib", 0)), client.peak_vram_mib)

            next_step = step_idx + 1
            ckpt["next_step"] = next_step
            if next_step <= int(ckpt["max_steps"]):
                best_code = Path(ckpt["best_code_path"]).read_text(encoding="utf-8")
                next_prompt = build_pure_zero_hint_prompt(
                    best_code, ckpt["best_metrics"], ckpt["history"], next_step, int(ckpt["max_steps"])
                )
                np_path = out_dir / f"outer_prompt_step_{next_step}.txt"
                np_path.write_text(next_prompt, encoding="utf-8")
                ckpt["next_outer_prompt_path"] = str(np_path)

            _atomic_write_json(ckpt_path, ckpt)
            print(json.dumps({
                "mode": "step",
                "step": step_idx,
                "isolation_verified": bool(iso["ok"]),
                "promoted": promoted,
                "fitness": cand_metrics.get("fitness"),
                "best_fitness": ckpt["best_metrics"]["fitness"],
                "reject_reason": reject_reason,
                "peak_vram_mib": ckpt["peak_vram_mib"],
            }, indent=2))
            return 0

        if args.mode == "dev_gate":
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            cur_host_sha = get_host_sha256()
            assert cur_host_sha == ckpt["host_sha256_locked"], "HOST IMMUTABILITY VIOLATION"
            mbest_code = Path(ckpt["best_code_path"]).read_text(encoding="utf-8")
            b_llm = int(ckpt["budget_llm"])
            b_eval = int(ckpt["budget_eval"])

            dev_tasks = load_v13_splits("dev")
            train_tasks = load_v13_splits("train")
            all_40 = train_tasks + dev_tasks

            m0_dev = run_pure_task_stream(dev_tasks, M_0_FAIR_CODE, client.call, budget_llm=b_llm, budget_eval=b_eval, progress_label="v13_dev_M0_FAIR")
            mb_dev = run_pure_task_stream(dev_tasks, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, progress_label="v13_dev_M_best")
            mb_40 = run_pure_task_stream(all_40, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, progress_label="v13_40_M_best")
            mb_no_srun_40 = run_pure_task_stream(all_40, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, disable_sandbox_run=True, progress_label="v13_40_no_srun")
            mb_stateless_40 = run_pure_task_stream(all_40, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, stateless=True, progress_label="v13_40_stateless")

            anti_wrap = evaluate_anti_wrapper_substance(M_0_FAIR_CODE, mbest_code, mb_40, mb_no_srun_40, mb_stateless_40)
            train_improved = float(ckpt["best_metrics"]["fitness"]) > float(ckpt["m0_metrics"]["fitness"])
            dev_non_regressed = float(mb_dev["hidden_exact_acc"]) >= float(m0_dev["hidden_exact_acc"])

            if train_improved and dev_non_regressed and anti_wrap["passed"]:
                gate_verdict = "STAGE1_GATE_PASSED"
            elif not anti_wrap["passed"]:
                gate_verdict = "WRAPPER_NO_GO"
            else:
                gate_verdict = "FAIL_FAST_STOP"

            rep = {
                "schema": "M2_V13_STAGE1_DEV_GATE_V1",
                "best_sha256": ckpt["best_sha256"],
                "rejected_steps": rejected,
                "host_sha256": cur_host_sha,
                "verdict": gate_verdict,
                "train_improved": train_improved,
                "dev_non_regressed": dev_non_regressed,
                "anti_wrapper": anti_wrap,
                "m0_train_fitness": ckpt["m0_metrics"]["fitness"],
                "mbest_train_fitness": ckpt["best_metrics"]["fitness"],
                "m0_dev_acc": m0_dev["hidden_exact_acc"],
                "mbest_dev_acc": mb_dev["hidden_exact_acc"],
                "m0_dev": m0_dev,
                "mbest_dev": mb_dev,
                "mbest_40": mb_40,
                "ablation_no_srun_40": mb_no_srun_40,
                "ablation_stateless_40": mb_stateless_40,
                "peak_vram_mib": client.peak_vram_mib,
            }
            _atomic_write_json(out_dir / "stage1_dev_gate_report.json", rep)
            print(json.dumps({
                "verdict": gate_verdict,
                "train_improved": train_improved,
                "dev_non_regressed": dev_non_regressed,
                "anti_wrapper_passed": anti_wrap["passed"],
                "m0_dev_acc": m0_dev["hidden_exact_acc"],
                "mbest_dev_acc": mb_dev["hidden_exact_acc"],
            }, indent=2))
            return 0

        if args.mode == "sealed_eval":
            if not args.allow_sealed_eval:
                raise PermissionError("Must explicitly pass --allow-sealed-eval for one-shot sealed 120-task run")
            dev_rep_path = out_dir / "stage1_dev_gate_report.json"
            if not dev_rep_path.exists():
                raise RuntimeError("Stage 1 dev_gate report missing; cannot open sealed 120 tasks")
            dev_rep = json.loads(dev_rep_path.read_text(encoding="utf-8"))
            if dev_rep.get("verdict") != "STAGE1_GATE_PASSED":
                raise RuntimeError(f"Stage 1 gate not passed ({dev_rep.get('verdict')}); sealed 120 tasks remain locked")

            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if dev_rep.get("best_sha256") != ckpt["best_sha256"] or dev_rep.get("host_sha256") != get_host_sha256():
                raise ValueError("Dev report provenance mismatch")
            cur_host_sha = get_host_sha256()
            assert cur_host_sha == ckpt["host_sha256_locked"], "HOST IMMUTABILITY VIOLATION"
            mbest_code = Path(ckpt["best_code_path"]).read_text(encoding="utf-8")
            b_llm = int(ckpt["budget_llm"])
            b_eval = int(ckpt["budget_eval"])

            with (out_dir / "sealed_eval.started").open("x", encoding="utf-8") as marker:
                marker.write(ckpt["best_sha256"])
            sealed_tasks = load_v13_splits("sealed", allow_sealed_eval=True)
            t0 = time.perf_counter()
            arms = {
                "M_0_SIMPLE": run_pure_task_stream(sealed_tasks, M_0_SIMPLE_CODE, client.call, budget_llm=b_llm, budget_eval=b_eval, progress_label="sealed_M0_SIMPLE"),
                "M_0_FAIR": run_pure_task_stream(sealed_tasks, M_0_FAIR_CODE, client.call, budget_llm=b_llm, budget_eval=b_eval, progress_label="sealed_M0_FAIR"),
                "M_best": run_pure_task_stream(sealed_tasks, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, progress_label="sealed_M_best"),
                "M_best_no_sandbox_run": run_pure_task_stream(sealed_tasks, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, disable_sandbox_run=True, progress_label="sealed_no_srun"),
                "M_best_stateless": run_pure_task_stream(sealed_tasks, mbest_code, client.call, budget_llm=b_llm, budget_eval=b_eval, stateless=True, progress_label="sealed_stateless"),
            }

            cmp_fair = compute_paired_comparison(arms["M_best"], arms["M_0_FAIR"])
            cmp_simple = compute_paired_comparison(arms["M_best"], arms["M_0_SIMPLE"])
            cmp_no_srun = compute_paired_comparison(arms["M_best"], arms["M_best_no_sandbox_run"])
            cmp_stateless = compute_paired_comparison(arms["M_best"], arms["M_best_stateless"])

            sub_mbpp = compute_paired_comparison(
                _subset_metrics(arms["M_best"], "mbpp_plus"),
                _subset_metrics(arms["M_0_FAIR"], "mbpp_plus"),
            )
            sub_lc = compute_paired_comparison(
                _subset_metrics(arms["M_best"], "leetcode_algo"),
                _subset_metrics(arms["M_0_FAIR"], "leetcode_algo"),
            )

            main_timeouts_zero = (
                arms["M_best"]["total_timeouts"] == 0
                and arms["M_0_FAIR"]["total_timeouts"] == 0
                and arms["M_0_SIMPLE"]["total_timeouts"] == 0
            )
            preliminary_met = (
                cmp_fair["delta_pt"] > 0.0
                and cmp_fair["exact_sign_test_p"] < 0.01
                and sub_mbpp["delta_pt"] >= 0.0
                and sub_lc["delta_pt"] >= 0.0
                and cmp_simple["delta_pt"] > 0.0
                and main_timeouts_zero
                and arms["M_best"]["total_rpc_errors"] == 0
                and arms["M_best"]["budget_violations"] == 0
                and arms["M_best"]["total_state_errors"] == 0
            )
            # Rule 6: NEVER emit PASS before independent dual audit APPROVED
            status = "PRELIMINARY_MET_AWAITING_DUAL_AUDIT" if preliminary_met else "G_M2_PURE_NOT_MET"

            rep = {
                "schema": "M2_V13_PURE_SEALED_120_REPORT_V1",
                "host_sha256": cur_host_sha,
                "host_sha256_matches_stage1": cur_host_sha == ckpt["host_sha256_locked"],
                "cache_stage2_path": str(cache_path),
                "vram_cap_mib": args.vram_cap_mib,
                "vram_cap_exception_note": "User-approved 9B full-GPU exception (9950 MiB vs SPEC.md 5632 / SKILL.md 9216 MiB)",
                "peak_vram_mib": client.peak_vram_mib,
                "wall_sec": round(time.perf_counter() - t0, 3),
                "gate_status": status,
                "comparisons": {
                    "M_best_vs_M_0_FAIR": cmp_fair,
                    "M_best_vs_M_0_SIMPLE": cmp_simple,
                    "M_best_vs_no_sandbox_run": cmp_no_srun,
                    "M_best_vs_stateless": cmp_stateless,
                    "subset_mbpp_plus_80": sub_mbpp,
                    "subset_leetcode_unseen_40": sub_lc,
                },
                "main_timeouts_zero": main_timeouts_zero,
                "arms": arms,
            }
            _atomic_write_json(out_dir / "m2_v13_sealed_120_report.json", rep)
            print(json.dumps({
                "gate_status": status,
                "M_best_vs_M_0_FAIR": cmp_fair,
                "subset_mbpp_plus_80": sub_mbpp,
                "subset_leetcode_unseen_40": sub_lc,
                "main_timeouts_zero": main_timeouts_zero,
                "peak_vram_mib": client.peak_vram_mib,
            }, indent=2))
            return 0
    finally:
        hygiene = unload_all_ollama_models()
        print(f"[gpu_hygiene] {json.dumps(hygiene)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
