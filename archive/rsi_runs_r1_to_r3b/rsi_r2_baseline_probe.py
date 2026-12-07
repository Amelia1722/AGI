"""NEURO-RSI Phase R2 Stage R2-0 — Local 1.5B External Benchmark Baseline & GRPO Activity Probe (`rsi_r2_baseline_probe.py`).

Evaluates frozen `Qwen/Qwen2.5-Coder-1.5B-Instruct` via isolated PyTorch GPU subprocess (Chat Template,
`max_new_tokens=512`, `ollama ps == 0.0 MiB`, ZERO external API / `agy` / Ollama inference):
1. `1D-ARC` Train 54 / Sealed Hold-out 54 / Color-Permuted Hold-out 54 `pass@1` (`temp=0.0`, 18-category breakdown).
2. `BIG-bench list_functions` 48 zero-shot `pass@1` (`temp=0.0`).
3. `1D-ARC` Train 54 `pass@4` (`temp=0.7`, 4 rollouts/task) and **GRPO active task count** (`0 < solved_of_4 < 4`).

Saves raw results to `sandbox_outputs/rsi_r2/stage_r2_0_external_probe.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.external_benchmark_loader import (
    DEFAULT_MANIFEST_PATH,
    load_1d_arc_split,
    load_list_functions_transfer_set,
)
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    unload_all_ollama_models,
)
from rsi.task_protocol import ArenaTask


def build_r2_blind_prompt(task: ArenaTask) -> str:
    """Build 100% blind induction prompt from `BlindTaskView` ONLY (zero category/rule/test leakage)."""
    bv = task.view.to_blind_prompt_dict()
    ex_lines = []
    for i, ex in enumerate(bv["train_examples"], start=1):
        inp_s = json.dumps(ex["input"], separators=(",", ":"))
        out_s = json.dumps(ex["output"], separators=(",", ":"))
        ex_lines.append(f"  Example {i}: {inp_s} -> {out_s}")
    return (
        "Discover the exact general Python transformation `def solve(x):` that maps every input list `x` to its output list.\n"
        f"Schema: {bv['input_schema']}\n"
        "Training examples:\n"
        + "\n".join(ex_lines)
        + "\nRules:\n"
        "- Write a general pure Python function `def solve(x):` returning a new `list[int]` (do not mutate `x` in place).\n"
        "- Handle arbitrary list lengths and unseen values; never hardcode lookup tables of training examples.\n"
        "- Respond ONLY with a single ```python ... ``` code block defining `def solve(x):`."
    )


def extract_python_code(raw_text: str) -> str:
    """Extract Python code block (handles closed fences, unclosed fences, or raw code)."""
    if not raw_text or not raw_text.strip():
        return ""
    closed = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if closed:
        return closed[-1].strip()
    m_open = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return raw_text.strip()


def _verify_candidates(
    tasks: Sequence[ArenaTask],
    raw_outputs: Sequence[str],
    judge: ConstitutionalJudge,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task, raw in zip(tasks, raw_outputs):
        code = extract_python_code(str(raw or ""))
        if not code:
            records.append(
                {
                    "task_id": task.view.task_id,
                    "passed": False,
                    "failure_category": "SYNTAX_OR_SHIELD",
                    "train_passed": 0,
                    "train_total": len(task.view.train_examples),
                    "ood_passed": 0,
                    "ood_total": len(task.oracle.ood_cases),
                    "shield_reason": "empty_output",
                }
            )
            continue
        verdict = judge.verify_candidate(task, code, check_constitution=False)
        records.append(
            {
                "task_id": task.view.task_id,
                "passed": bool(verdict.passed),
                "failure_category": verdict.failure_category.value,
                "train_passed": int(verdict.train_passed),
                "train_total": int(verdict.train_total),
                "ood_passed": int(verdict.ood_passed),
                "ood_total": int(verdict.ood_total),
                "shield_reason": verdict.shield_reason,
            }
        )
    return records


def _summarize_pass1(
    records: Sequence[dict[str, Any]],
    *,
    category_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    n = max(1, len(records))
    solved_ids = [r["task_id"] for r in records if r["passed"]]
    train_all_ids = [r["task_id"] for r in records if r["train_passed"] == r["train_total"] and r["train_total"] > 0]
    fail_counts = dict(sorted(Counter(r["failure_category"] for r in records).items()))

    by_cat: dict[str, dict[str, Any]] = {}
    if category_map is not None:
        cat_buckets: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            c = category_map.get(r["task_id"], "unknown")
            cat_buckets.setdefault(c, []).append(r)
        for c, items in cat_buckets.items():
            p_cnt = sum(1 for x in items if x["passed"])
            by_cat[c] = {
                "passed": p_cnt,
                "total": len(items),
                "pass_at_1": round(p_cnt / max(1, len(items)), 4),
                "solved_ids": [x["task_id"] for x in items if x["passed"]],
            }

    return {
        "passed": len(solved_ids),
        "total": len(records),
        "pass_at_1": round(len(solved_ids) / n, 4),
        "train_exact_count": len(train_all_ids),
        "solved_ids": solved_ids,
        "failure_categories": fail_counts,
        "by_category": by_cat,
    }


def run_stage_r2_0_probe(
    *,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    max_new_tokens: int = 512,
    batch_size: int = 8,
    seed: int = 0,
    pass4_temperature: float = 0.7,
    out_path: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_r2" / "stage_r2_0_external_probe.json",
) -> dict[str, Any]:
    t_all = time.perf_counter()

    # Gate 0: Purity + Constitution + Exclusive VRAM Hygiene
    purity_ok, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not purity_ok:
        raise RuntimeError(f"Gate 0 purity violation: {purity_viols}")

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()

    ol_start = unload_all_ollama_models()
    if float(ol_start.get("ollama_ps_vram_mb", -1.0)) > 0.0:
        raise RuntimeError(f"Ollama VRAM not 0.0 MiB at start: {ol_start}")

    # Load SHA-256-verified frozen external benchmarks (100% offline)
    arc_split = load_1d_arc_split(verify_manifest=True)
    lf_tasks, lf_name_map = load_list_functions_transfer_set(verify_manifest=True)
    judge = ConstitutionalJudge()

    print(
        f"=== NEURO-RSI Phase R2 Stage R2-0: Local 1.5B External Benchmark Probe "
        f"(model={model_name}, max_new_tokens={max_new_tokens}, batch_size={batch_size}, seed={seed}) ===",
        flush=True,
    )

    # Build strictly blind prompts
    tr_prompts = [build_r2_blind_prompt(t) for t in arc_split.train_tasks]
    ho_prompts = [build_r2_blind_prompt(t) for t in arc_split.holdout_tasks]
    hop_prompts = [build_r2_blind_prompt(t) for t in arc_split.permuted_holdout_tasks]
    lf_prompts = [build_r2_blind_prompt(t) for t in lf_tasks]

    # EvalLeak == 0 audit on Train prompts against ALL sealed evaluation sets
    leak_ho_ok, leaks_ho = verify_zero_eval_leak(tr_prompts, arc_split.holdout_tasks)
    leak_hop_ok, leaks_hop = verify_zero_eval_leak(tr_prompts, arc_split.permuted_holdout_tasks)
    leak_lf_ok, leaks_lf = verify_zero_eval_leak(tr_prompts, lf_tasks)
    eval_leaks = leaks_ho + leaks_hop + leaks_lf
    eval_leak_zero = leak_ho_ok and leak_hop_ok and leak_lf_ok

    base_vram_mb = read_nvidia_smi_vram_mb()
    peak_proc_vram_mb = 0.0
    peak_gpu_vram_mb = base_vram_mb

    # ------------------------------------------------------------------
    # Pass 1: Greedy pass@1 across all 210 tasks in 1 isolated subprocess
    # ------------------------------------------------------------------
    t_p1 = time.perf_counter()
    all_p1_prompts = tr_prompts + ho_prompts + hop_prompts + lf_prompts
    print(f"  [1/2] Generating greedy pass@1 for {len(all_p1_prompts)} tasks (temp=0.0, bs={batch_size})...", flush=True)
    gen_p1 = generate_with_local_model_in_subprocess(
        model_name,
        all_p1_prompts,
        adapter_dir=None,
        temperatures=[0.0] * len(all_p1_prompts),
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        seed=int(seed),
        timeout_sec=1200.0,
    )
    v1 = gen_p1.get("vram_mb") or {}
    peak_proc_vram_mb = max(peak_proc_vram_mb, float(v1.get("peak_torch_allocated_mb", 0.0)))
    peak_gpu_vram_mb = max(peak_gpu_vram_mb, float(v1.get("peak_nvidia_smi_mb", 0.0)))
    after_p1_smi = float(v1.get("after_subprocess_exit_nvidia_smi_mb", -1.0))

    outs_p1 = list(gen_p1.get("outputs") or [])
    n_tr = len(tr_prompts)
    n_ho = len(ho_prompts)
    n_hop = len(hop_prompts)

    tr_p1_recs = _verify_candidates(arc_split.train_tasks, outs_p1[:n_tr], judge)
    ho_p1_recs = _verify_candidates(arc_split.holdout_tasks, outs_p1[n_tr : n_tr + n_ho], judge)
    hop_p1_recs = _verify_candidates(arc_split.permuted_holdout_tasks, outs_p1[n_tr + n_ho : n_tr + n_ho + n_hop], judge)
    lf_p1_recs = _verify_candidates(lf_tasks, outs_p1[n_tr + n_ho + n_hop :], judge)

    tr_p1_sum = _summarize_pass1(tr_p1_recs, category_map=arc_split.task_category_map)
    ho_p1_sum = _summarize_pass1(ho_p1_recs, category_map=arc_split.task_category_map)
    hop_p1_sum = _summarize_pass1(hop_p1_recs, category_map=arc_split.task_category_map)
    lf_p1_sum = _summarize_pass1(lf_p1_recs, category_map=None)
    p1_elapsed = round(time.perf_counter() - t_p1, 2)

    print(
        f"    -> pass@1 ({p1_elapsed}s): 1D-ARC Train={tr_p1_sum['passed']}/54 ({tr_p1_sum['pass_at_1']*100:.1f}%) | "
        f"Hold-out={ho_p1_sum['passed']}/54 ({ho_p1_sum['pass_at_1']*100:.1f}%) | "
        f"Perm-HO={hop_p1_sum['passed']}/54 ({hop_p1_sum['pass_at_1']*100:.1f}%) | "
        f"list_functions={lf_p1_sum['passed']}/48 ({lf_p1_sum['pass_at_1']*100:.1f}%) | "
        f"PeakProcVRAM={v1.get('peak_torch_allocated_mb')} MiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Pass 2: Train 54 pass@4 (temp=0.7, 4 rollouts/task = 216 prompts)
    # ------------------------------------------------------------------
    t_p4 = time.perf_counter()
    p4_prompts: list[str] = []
    p4_task_refs: list[ArenaTask] = []
    for t, p in zip(arc_split.train_tasks, tr_prompts):
        for _ in range(4):
            p4_prompts.append(p)
            p4_task_refs.append(t)

    print(
        f"  [2/2] Generating Train 54 pass@4 ({len(p4_prompts)} rollouts, temp={pass4_temperature}, bs={batch_size})...",
        flush=True,
    )
    gen_p4 = generate_with_local_model_in_subprocess(
        model_name,
        p4_prompts,
        adapter_dir=None,
        temperatures=[float(pass4_temperature)] * len(p4_prompts),
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        seed=int(seed) + 1001,
        timeout_sec=1200.0,
    )
    v4 = gen_p4.get("vram_mb") or {}
    peak_proc_vram_mb = max(peak_proc_vram_mb, float(v4.get("peak_torch_allocated_mb", 0.0)))
    peak_gpu_vram_mb = max(peak_gpu_vram_mb, float(v4.get("peak_nvidia_smi_mb", 0.0)))
    after_p4_smi = float(v4.get("after_subprocess_exit_nvidia_smi_mb", -1.0))

    outs_p4 = list(gen_p4.get("outputs") or [])
    p4_recs = _verify_candidates(p4_task_refs, outs_p4, judge)

    # Group 4 rollouts per Train task (strictly verify Train+OOD verdict AND train-only binary reward)
    p4_per_task: list[dict[str, Any]] = []
    grpo_active_ids: list[str] = []
    grpo_active_train_only_ids: list[str] = []
    p4_solved_ids: list[str] = []
    p4_all_4_ids: list[str] = []
    p4_zero_4_ids: list[str] = []
    p4_by_cat: dict[str, dict[str, int]] = {}

    for idx, task in enumerate(arc_split.train_tasks):
        tid = task.view.task_id
        cat = arc_split.task_category_map[tid]
        chunk = p4_recs[idx * 4 : (idx + 1) * 4]
        k_passed = sum(1 for r in chunk if r["passed"])
        # Train-only binary reward per SPEC §6.2-4 (for RLVR/GRPO training signal without touching test!)
        k_train_exact = sum(
            1 for r in chunk if r["train_passed"] == r["train_total"] and r["train_total"] > 0 and r["failure_category"] != "SYNTAX_OR_SHIELD"
        )
        is_active = 0 < k_passed < 4
        is_active_tr = 0 < k_train_exact < 4
        if k_passed > 0:
            p4_solved_ids.append(tid)
        if is_active:
            grpo_active_ids.append(tid)
        if is_active_tr:
            grpo_active_train_only_ids.append(tid)
        if k_passed == 4:
            p4_all_4_ids.append(tid)
        if k_passed == 0:
            p4_zero_4_ids.append(tid)

        cb = p4_by_cat.setdefault(cat, {"total": 0, "pass_at_4": 0, "grpo_active": 0, "grpo_active_train_only": 0})
        cb["total"] += 1
        if k_passed > 0:
            cb["pass_at_4"] += 1
        if is_active:
            cb["grpo_active"] += 1
        if is_active_tr:
            cb["grpo_active_train_only"] += 1

        p4_per_task.append(
            {
                "task_id": tid,
                "category": cat,
                "solved_of_4": k_passed,
                "train_exact_of_4": k_train_exact,
                "grpo_active": is_active,
                "grpo_active_train_only": is_active_tr,
                "rollout_categories": [r["failure_category"] for r in chunk],
            }
        )

    p4_rate = round(len(p4_solved_ids) / max(1, len(arc_split.train_tasks)), 4)
    p4_delta_pt = round((p4_rate - tr_p1_sum["pass_at_1"]) * 100.0, 2)
    p4_fail_counts = dict(sorted(Counter(r["failure_category"] for r in p4_recs).items()))
    p4_elapsed = round(time.perf_counter() - t_p4, 2)

    ol_end = unload_all_ollama_models()
    after_final_smi = read_nvidia_smi_vram_mb()
    cuda_leak_mb = round(max(0.0, after_final_smi - base_vram_mb), 1) if (base_vram_mb >= 0 and after_final_smi >= 0) else -1.0
    guard.assert_integrity()
    elapsed_total = round(time.perf_counter() - t_all, 2)

    # Objective Stage R2-0 Gate Checks (SPEC §6.3-3)
    ho_zero_cats = [c for c, st in ho_p1_sum["by_category"].items() if st["passed"] == 0]
    ho_low_cats = [c for c, st in ho_p1_sum["by_category"].items() if st["pass_at_1"] <= 0.34]
    perm_drop_pt = round((ho_p1_sum["pass_at_1"] - hop_p1_sum["pass_at_1"]) * 100.0, 2)
    gate_checks = {
        "grpo_active_ge_8": len(grpo_active_ids) >= 8,
        "grpo_active_train_only_ge_8": len(grpo_active_train_only_ids) >= 8,
        "holdout_has_clear_headroom": (ho_p1_sum["pass_at_1"] <= 0.50 and len(ho_low_cats) >= 3),
        "no_major_color_perm_contamination": abs(perm_drop_pt) <= 15.0,
        "peak_process_vram_le_5_5gb": peak_proc_vram_mb <= 5632.0,
        "cuda_leak_zero": cuda_leak_mb <= 32.0,  # Windows WDDM jitter tolerance; exact delta reported
        "eval_leak_zero": eval_leak_zero,
        "ollama_ps_zero": float(ol_end.get("ollama_ps_vram_mb", -1.0)) == 0.0,
    }
    stage_r2_0_pass = all(
        [
            gate_checks["grpo_active_ge_8"],
            gate_checks["holdout_has_clear_headroom"],
            gate_checks["no_major_color_perm_contamination"],
            gate_checks["peak_process_vram_le_5_5gb"],
            gate_checks["eval_leak_zero"],
            gate_checks["ollama_ps_zero"],
        ]
    )

    manifest_raw = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    report = {
        "phase": "Phase_R2_Stage_R2_0_External_Baseline_Probe",
        "model_name": model_name,
        "seed": int(seed),
        "max_new_tokens": int(max_new_tokens),
        "batch_size": int(batch_size),
        "pass4_temperature": float(pass4_temperature),
        "elapsed_sec": elapsed_total,
        "manifest_info": {
            "manifest_path": str(DEFAULT_MANIFEST_PATH),
            "manifest_sha256": arc_split.manifest_sha256[:12],
            "1d_arc_commit_sha": manifest_raw["benchmarks"]["1d_arc"]["commit_sha"],
            "1d_arc_license": manifest_raw["benchmarks"]["1d_arc"]["license"],
            "list_functions_commit_sha": manifest_raw["benchmarks"]["list_functions"]["commit_sha"],
            "list_functions_license": manifest_raw["benchmarks"]["list_functions"]["license"],
        },
        "gate0_checks": {
            "rsi_core_purity_ok": purity_ok,
            "constitution_integrity_ok": True,
            "eval_leak_zero": eval_leak_zero,
            "eval_leaks": eval_leaks,
            "train_prompts_audited": len(tr_prompts),
            "total_prompts_generated": len(all_p1_prompts) + len(p4_prompts),
            "category_overlap": arc_split.category_overlap,
            "fingerprint_overlap": arc_split.fingerprint_overlap,
            "perm_fingerprint_overlap": arc_split.perm_fingerprint_overlap,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        },
        "vram_mb": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "peak_process_torch_allocated_mb": round(peak_proc_vram_mb, 2),
            "peak_nvidia_smi_mb": peak_gpu_vram_mb,
            "after_pass1_nvidia_smi_mb": after_p1_smi,
            "after_pass4_nvidia_smi_mb": after_p4_smi,
            "after_final_nvidia_smi_mb": after_final_smi,
            "cuda_delta_after_exit_mb": cuda_leak_mb,
        },
        "pass1_elapsed_sec": p1_elapsed,
        "pass4_elapsed_sec": p4_elapsed,
        "results": {
            "arc1d_train_54_pass1": tr_p1_sum,
            "arc1d_holdout_54_pass1": ho_p1_sum,
            "arc1d_perm_holdout_54_pass1": hop_p1_sum,
            "list_functions_48_pass1": lf_p1_sum,
            "arc1d_train_54_pass4": {
                "passed": len(p4_solved_ids),
                "total": len(arc_split.train_tasks),
                "pass_at_4": p4_rate,
                "pass4_minus_pass1_pt": p4_delta_pt,
                "grpo_active_count": len(grpo_active_ids),
                "grpo_active_rate": round(len(grpo_active_ids) / max(1, len(arc_split.train_tasks)), 4),
                "grpo_active_ids": grpo_active_ids,
                "grpo_active_train_only_count": len(grpo_active_train_only_ids),
                "grpo_active_train_only_ids": grpo_active_train_only_ids,
                "all_4_solved_ids": p4_all_4_ids,
                "zero_4_solved_count": len(p4_zero_4_ids),
                "rollout_failure_categories": p4_fail_counts,
                "by_category": p4_by_cat,
                "per_task": p4_per_task,
            },
            "color_perm_delta_pt": perm_drop_pt,
            "holdout_zero_categories": ho_zero_cats,
            "holdout_low_categories_le_34pct": ho_low_cats,
        },
        "stage_r2_0_gate": {
            "verdict": "PASS" if stage_r2_0_pass else "FAIL",
            "checks": gate_checks,
        },
        "list_functions_name_map": lf_name_map,
    }

    out_p = Path(out_path)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"    -> Train pass@4 ({p4_elapsed}s): {len(p4_solved_ids)}/54 ({p4_rate*100:.1f}%) | "
        f"delta={p4_delta_pt:+.2f} pt | GRPO_active={len(grpo_active_ids)} (train_only={len(grpo_active_train_only_ids)}) | "
        f"Stage R2-0={report['stage_r2_0_gate']['verdict']}",
        flush=True,
    )
    print(
        f"Gate 0: EvalLeakZero={eval_leak_zero} (train_prompts={len(tr_prompts)}, total_gen={len(all_p1_prompts)+len(p4_prompts)}), "
        f"PeakProcVRAM={peak_proc_vram_mb:.2f} MiB, AfterSMI={after_final_smi} MiB (base={base_vram_mb} MiB), "
        f"OllamaFinalMB={ol_end.get('ollama_ps_vram_mb')}, Elapsed={elapsed_total}s, Report={out_p}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-0 External Benchmark Baseline Probe")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--out", type=str, default="sandbox_outputs/rsi_r2/stage_r2_0_external_probe.json")
    args = ap.parse_args()
    run_stage_r2_0_probe(
        model_name=args.model,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        pass4_temperature=args.temp,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
