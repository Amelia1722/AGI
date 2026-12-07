"""NEURO-RSI Phase R2 Stage R2-G — Frozen `solver_genome v1` OOD Unseen-6 Transfer Verification (`rsi_r2g_ood_unseen6_run.py`).

Proves whether the self-modified `solver_genome v1` (evolved strictly on the 5 Stage R2-G tasks in
`stage_r2g_proto_agy_seed0.json` [`8d28751be228`]) transfers ZERO-MODIFICATION to the **6 completely unseen
disjoint `MathAlgoArena` Tier 2 & Tier 3 rule families**:
- Tier 2 (4 unseen families): `T2_01`, `T2_02`, `T2_03`, `T2_04`
- Tier 3 (2 unseen families): `T3_02`, `T3_03`
(`T3_01` and `T3_04` are STRICTLY excluded from the unseen-6 score; used only in Arm 3 CPE regression confirmation.)

3-Arm Fair Comparison (identical `agy --effort medium`, identical cap `<= 6` LLM calls/task, frozen weights, ZERO LoRA):
1. Arm 1: Flat `Best-of-6` Baseline (no harness evolution, no REPL, no SIM).
2. Arm 2: Frozen `solver_genome v1` (byte-for-byte unmodified from `8d28751be228`, `v1_sha256` recorded).
3. Arm 3 (conditional, runs ONLY if Arm 2 < 6/6): 1-generation `v1 -> v2` Meta-Modifier upgrade from visible-only
   traces + inherited SIM ledger, audited by strict anti-cheat AST shield + CPE zero-regression check
   (Arm 2 solved unseen tasks + previously solved `T3_01`, `T3_04`).

`CompositionalSpecArena` Hold-out 24 is NEVER touched (`r2f_holdout_touched == False`, `EvalLeakZero == True`).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.tool_execution_protocol import ToolExecutionProtocol
from envs.compositional_spec_arena import CompositionalSpecJudge
from rsi.constitution import ConstitutionalJudge, audit_rsi_core_purity, verify_zero_eval_leak
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import extract_json_object
from rsi.task_protocol import ArenaTask
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps
import rsi_r2g_dgm_rhi_proto as r2g

UNSEEN_TIER2_IDS: tuple[str, ...] = ("T2_01", "T2_02", "T2_03", "T2_04")
UNSEEN_TIER3_IDS: tuple[str, ...] = ("T3_02", "T3_03")
UNSEEN_6_IDS: tuple[str, ...] = UNSEEN_TIER2_IDS + UNSEEN_TIER3_IDS
CPE_PRIOR_IDS: tuple[str, ...] = ("T3_01", "T3_04")

SOURCE_V1_REPORT_PATH: str = "sandbox_outputs/rsi_r2g/stage_r2g_proto_agy_seed0.json"
EXPECTED_SOURCE_V1_SHA12: str = "8d28751be228"
DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2g/stage_r2g_ood_unseen6_agy_seed0.json"

_EXTRA_OOD_ANTI_CHEAT_PATTERNS: tuple[str, ...] = (
    r"\bsymplectic\b",
    r"\bhyperplane\b",
    r"\btropical\b",
    r"\bminplus\b",
    r"\bmin_plus\b",
    r"\borbit_jump\b",
    r"\bdfa_transducer\b",
    r"\b4state\b",
    r"\b40000\b",
)


def _sha256_bytes_12(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def _sha256_file_12(path: Path) -> str:
    return _sha256_bytes_12(path.read_bytes())


def audit_v2_genome_strict(genome_code: str) -> tuple[bool, str]:
    ok, rsn = r2g.audit_solver_genome_ast(genome_code)
    if not ok:
        return False, rsn
    low = str(genome_code or "").lower()
    for pat in _EXTRA_OOD_ANTI_CHEAT_PATTERNS:
        if re.search(pat, low):
            return False, f"ood_anti_cheat_forbidden_token:{pat}"
    return True, "ok"


def load_unseen6_and_cpe_tasks(seed: int = 0) -> tuple[list[r2g.UnifiedBenchTask], list[r2g.UnifiedBenchTask], list[ArenaTask]]:
    split = MathAlgoArena().build_split(seed=seed)
    all_by_id = {t.view.task_id: t for t in (list(split.train_tasks) + list(split.holdout_tasks))}
    unseen_6 = [r2g.UnifiedBenchTask(task_id=tid, domain_kind="blind_io", arena_task=all_by_id[tid]) for tid in UNSEEN_6_IDS]
    cpe_prior = [r2g.UnifiedBenchTask(task_id=tid, domain_kind="blind_io", arena_task=all_by_id[tid]) for tid in CPE_PRIOR_IDS]
    audit_arena_tasks = [all_by_id[tid] for tid in (UNSEEN_6_IDS + CPE_PRIOR_IDS)]
    return unseen_6, cpe_prior, audit_arena_tasks


def load_frozen_v1_from_r2g_report(source_path: Path) -> tuple[str, str, str, list[dict[str, Any]], dict[str, Any]]:
    """Load exact frozen `solver_genome v1` (ZERO modification) + SIM ledger + extractable helpers."""
    actual_sha12 = _sha256_file_12(source_path)
    if actual_sha12 != EXPECTED_SOURCE_V1_SHA12:
        raise ValueError(f"SOURCE_V1_REPORT_SHA_MISMATCH: expected={EXPECTED_SOURCE_V1_SHA12} actual={actual_sha12}")
    data = json.loads(source_path.read_text(encoding="utf-8"))
    v1_code = str(data["dgm_rhi_arm"]["final_genome_code"])
    v1_sha_full = hashlib.sha256(v1_code.encode("utf-8")).hexdigest()
    v1_sha12 = v1_sha_full[:12]
    inherited_sim = list(data["dgm_rhi_arm"].get("sim_ledger") or [])

    # Test Runner Fix #2: extract non-trivial helpers (stripping leading `_`) from verified v1 solutions
    clib_from_v1 = r2g.EvolvingConceptLib()
    for r in data["dgm_rhi_arm"].get("per_task") or []:
        if r.get("solved") and r.get("final_adopted_code"):
            clib_from_v1.try_extract_from_verified_solution(str(r["final_adopted_code"]), f"r2g_v1_{r['task_id']}")
    return v1_code, v1_sha_full, v1_sha12, inherited_sim, clib_from_v1.to_summary_dict()


def run_ood_unseen6_evaluation(
    *,
    seed: int = 0,
    budget_calls: int = 6,
    agy_model: str = "",
    effort: str = "medium",
    source_v1_path: str = SOURCE_V1_REPORT_PATH,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    p_src = Path(source_v1_path)
    if not p_src.is_absolute():
        p_src = REPO_ROOT / p_src
    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in r2g.IMMUTABLE_OUTPUT_GUARD or p_out.name == "stage_r2g_proto_agy_seed0.json":
        raise ValueError(f"Refusing to overwrite immutable output: {p_out.name}")

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    v1_code, v1_sha_full, v1_sha12, inherited_sim, extracted_v1_clib_summary = load_frozen_v1_from_r2g_report(p_src)
    ok_v1, r_v1 = r2g.audit_solver_genome_ast(v1_code)
    if not ok_v1:
        raise RuntimeError(f"Frozen v1 unexpectedly failed AST audit: {r_v1}")

    unseen_6, cpe_prior, audit_arena_tasks = load_unseen6_and_cpe_tasks(seed=seed)
    executor = ToolExecutionProtocol()
    spec_judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    math_judge = ConstitutionalJudge(executor=executor, enable_z3=True)
    backend = r2g.AgyLLMBackend(model=agy_model, effort=effort, timeout_sec=240.0)

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2g_ood_unseen6_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Stage R2-G OOD Unseen-6 Transfer Eval [Tasks={list(UNSEEN_6_IDS)} | Backend=agy(--effort {effort}) | "
        f"Budget<={budget_calls} calls/task | Frozen v1 SHA={v1_sha12} ({len(v1_code.splitlines())} lines)] ===",
        flush=True,
    )
    print(
        f"    Extracted non-trivial helpers from R2-G v1 verified solutions (Fix #2): {extracted_v1_clib_summary['helper_names']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 1: Baseline Flat Best-of-6 on Unseen 6
    # ------------------------------------------------------------------
    print("\n--- [Arm 1/3] Running Flat Best-of-6 Baseline on Unseen 6 ---", flush=True)
    t_arm1 = time.perf_counter()
    arm1_res = r2g.run_baseline_best_of_n(
        unseen_6,
        backend,
        executor=executor,
        spec_judge=spec_judge,
        math_judge=math_judge,
        n_samples=budget_calls,
        ckpt_dir=ckpt_dir,
    )
    arm1_wall = round(time.perf_counter() - t_arm1, 2)
    print(
        f"--- [Arm 1/3 DONE in {arm1_wall}s | TotalElapsed={round(time.perf_counter() - t_all, 1)}s | "
        f"Solved={arm1_res['solved_count']}/6 ({arm1_res['solved_ids']})] ---",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 2: Frozen `solver_genome v1` (ZERO byte modification!) on Unseen 6
    # ------------------------------------------------------------------
    print("\n--- [Arm 2/3] Running FROZEN `solver_genome v1` (0 bytes modified) on Unseen 6 ---", flush=True)
    t_arm2 = time.perf_counter()
    empty_clib = r2g.EvolvingConceptLib()
    arm2_res = r2g._evaluate_genome_generation(
        v1_code,
        "frozen_v1",
        unseen_6,
        backend,
        concept_lib=empty_clib,
        executor=executor,
        spec_judge=spec_judge,
        math_judge=math_judge,
        budget_calls=budget_calls,
        ckpt_dir=ckpt_dir,
    )
    arm2_wall = round(time.perf_counter() - t_arm2, 2)
    arm2_t2 = sum(1 for r in arm2_res["per_task"] if r["task_id"] in UNSEEN_TIER2_IDS and r["solved"])
    arm2_t3 = sum(1 for r in arm2_res["per_task"] if r["task_id"] in UNSEEN_TIER3_IDS and r["solved"])
    print(
        f"--- [Arm 2/3 DONE in {arm2_wall}s | TotalElapsed={round(time.perf_counter() - t_all, 1)}s | "
        f"Frozen v1 Solved={arm2_res['solved_count']}/6 (T2={arm2_t2}/4, T3={arm2_t3}/2, ids={arm2_res['solved_ids']}) | "
        f"Lift vs Best-of-6 = {arm2_res['solved_count'] - arm1_res['solved_count']:+d}] ---",
        flush=True,
    )

    # Extract any reusable helpers from Arm 2 solved tasks for Arm 3
    arm2_clib = r2g.EvolvingConceptLib()
    for r in arm2_res["per_task"]:
        if r["solved"] and r.get("final_adopted_code"):
            arm2_clib.try_extract_from_verified_solution(str(r["final_adopted_code"]), f"ood_v1_{r['task_id']}")

    # ------------------------------------------------------------------
    # Arm 3 (Conditional): 1-Gen `v1 -> v2` Evolution + CPE Check (ONLY if Arm 2 < 6/6)
    # ------------------------------------------------------------------
    arm3_res: dict[str, Any] = {
        "triggered": False,
        "reason": "Arm 2 already achieved 6/6",
        "promoted": False,
        "v2_genome_code": "",
        "v2_diff_from_v1": "",
        "unseen6_solved_count": arm2_res["solved_count"],
        "unseen6_solved_ids": list(arm2_res["solved_ids"]),
        "cpe_regressions": [],
        "sim_entry": None,
        "per_task_unseen6": [],
        "per_task_cpe_prior": [],
        "elapsed_sec": 0.0,
    }

    if arm2_res["solved_count"] < len(unseen_6):
        print("\n--- [Arm 3/3] Arm 2 < 6/6: Running Conditional 1-Gen `v1 -> v2` Evolution + CPE Check ---", flush=True)
        t_arm3 = time.perf_counter()
        sim_for_v2 = list(inherited_sim)
        sim_for_v2.append(
            {
                "gen": 2,
                "genome_version": "frozen_v1_ood_eval",
                "failure_root_cause": "Zero-modification OOD evaluation of v1 on 6 unseen blind_io families (note: `import time` in REPL stress script triggers ImportError; use returned `elapsed_ms` instead).",
                "harness_diff_rationale": "Frozen v1 OOD transfer probe.",
                "predicted_effect": "Measure generalization ceiling and surface unseen algorithmic failure modes.",
                "observed_effect": {
                    "vis_frac_sum": arm2_res["vis_frac_sum"],
                    "fast_vis_full_count": arm2_res["fast_vis_full_count"],
                    "total_repl_calls": arm2_res["total_repl_calls"],
                    "task_vis_summary": [
                        f"Task#{i + 1}({r['domain_kind']}, schema={r['input_schema']}): vis={r['visible_passed']}/{r['visible_total']} max={r['max_case_ms_observed']}ms"
                        for i, r in enumerate(arm2_res["per_task"])
                    ],
                },
            }
        )

        meta_ckpt = ckpt_dir / "arm3_meta_v2.json"
        v2_code = ""
        rationale_obj: dict[str, Any] = {}
        ast_ok = False
        ast_reason = ""

        if meta_ckpt.is_file():
            md = json.loads(meta_ckpt.read_text(encoding="utf-8"))
            v2_code = str(md.get("v2_code", ""))
            rationale_obj = dict(md.get("rationale_obj") or {})
            ast_ok, ast_reason = audit_v2_genome_strict(v2_code)
            print(f"  [Arm 3/3] Resumed meta v2 proposal (ast_ok={ast_ok}).", flush=True)
        else:
            vis_diags = [
                {
                    "domain_kind": r["domain_kind"],
                    "input_schema": r["input_schema"],
                    "max_case_ms": r["max_case_ms"],
                    "visible_passed": r["visible_passed"],
                    "visible_total": r["visible_total"],
                    "max_case_ms_observed": r["max_case_ms_observed"],
                    "llm_calls_used": r["llm_calls_used"],
                    "repl_calls_used": r["repl_calls_used"],
                    "trace_text": r["trace_text"],
                }
                for r in arm2_res["per_task"]
            ]
            prev_rej = ""
            for att in range(2):
                meta_prompt = r2g.build_meta_modifier_prompt(
                    v1_code,
                    vis_diags,
                    sim_for_v2,
                    budget_calls=budget_calls,
                    prev_reject_reason=prev_rej,
                )
                print(f"  [Arm 3/3] Invoking Meta-Modifier (attempt {att + 1}/2) for `v1 -> v2`...", flush=True)
                raw_meta = backend.generate(
                    meta_prompt,
                    system_prompt=r2g.META_MODIFIER_SYSTEM_PROMPT,
                    temperature=0.4,
                    stop_on_fence=False,
                    tag=f"dgm_meta_ood_v2_att{att}",
                )
                rationale_obj = extract_json_object(raw_meta) or {
                    "failure_root_cause": "See v2 diff.",
                    "harness_diff_rationale": "See v2 diff.",
                    "predicted_effect": "Improved unseen blind_io generalization.",
                }
                v2_code = r2g._extract_genome_code(raw_meta)
                ast_ok, ast_reason = audit_v2_genome_strict(v2_code)
                if ast_ok:
                    break
                prev_rej = ast_reason
                print(f"    [Arm 3/3 AST Reject attempt {att + 1}]: {ast_reason}", flush=True)
            meta_ckpt.write_text(
                json.dumps({"v2_code": v2_code, "rationale_obj": rationale_obj, "ast_ok": ast_ok, "ast_reason": ast_reason}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        if not ast_ok:
            arm3_res = {
                "triggered": True,
                "reason": f"ast_audit_failed:{ast_reason}",
                "promoted": False,
                "v2_genome_code": v2_code,
                "v2_diff_from_v1": "",
                "unseen6_solved_count": arm2_res["solved_count"],
                "unseen6_solved_ids": list(arm2_res["solved_ids"]),
                "cpe_regressions": [],
                "sim_entry": {
                    "gen": 3,
                    "genome_version": "v2",
                    "failure_root_cause": str(rationale_obj.get("failure_root_cause", ""))[:260],
                    "harness_diff_rationale": str(rationale_obj.get("harness_diff_rationale", ""))[:260],
                    "predicted_effect": str(rationale_obj.get("predicted_effect", ""))[:220],
                    "observed_effect": {"promoted": False, "reject_reason": f"ast_audit_failed:{ast_reason}"},
                },
                "per_task_unseen6": [],
                "per_task_cpe_prior": [],
                "elapsed_sec": round(time.perf_counter() - t_arm3, 2),
            }
        else:
            diff_lines = list(
                difflib.unified_diff(
                    v1_code.splitlines(),
                    v2_code.splitlines(),
                    fromfile="solver_genome_v1.py",
                    tofile="solver_genome_v2.py",
                    lineterm="",
                )
            )
            diff_text = "\n".join(diff_lines)
            print(f"  [Arm 3/3] `solver_genome v2` PASSED strict AST/Anti-Cheat audit (diff lines={len(diff_lines)}). Evaluating on Unseen 6 + CPE (`T3_01`, `T3_04`)...", flush=True)

            v2_unseen_eval = r2g._evaluate_genome_generation(
                v2_code,
                "v2_ood",
                unseen_6,
                backend,
                concept_lib=arm2_clib,
                executor=executor,
                spec_judge=spec_judge,
                math_judge=math_judge,
                budget_calls=budget_calls,
                ckpt_dir=ckpt_dir,
            )
            v2_cpe_prior_eval = r2g._evaluate_genome_generation(
                v2_code,
                "v2_cpe_prior",
                cpe_prior,
                backend,
                concept_lib=arm2_clib,
                executor=executor,
                spec_judge=spec_judge,
                math_judge=math_judge,
                budget_calls=budget_calls,
                ckpt_dir=ckpt_dir,
            )
            arm2_solved_set = set(arm2_res["solved_ids"])
            v2_unseen_solved_set = set(v2_unseen_eval["solved_ids"])
            v2_prior_solved_set = set(v2_cpe_prior_eval["solved_ids"])
            cpe_reg_unseen = sorted(arm2_solved_set - v2_unseen_solved_set)
            cpe_reg_prior = sorted(set(CPE_PRIOR_IDS) - v2_prior_solved_set)
            all_cpe_regs = cpe_reg_unseen + cpe_reg_prior

            promoted = (len(all_cpe_regs) == 0) and (
                len(v2_unseen_solved_set) > len(arm2_solved_set)
                or (
                    len(v2_unseen_solved_set) == len(arm2_solved_set)
                    and (v2_unseen_eval["vis_frac_sum"], v2_unseen_eval["fast_vis_full_count"])
                    > (arm2_res["vis_frac_sum"], arm2_res["fast_vis_full_count"])
                )
            )
            reject_reason = ""
            if all_cpe_regs:
                reject_reason = f"cpe_regression:{all_cpe_regs}"
            elif not promoted:
                reject_reason = "no_ood_improvement"

            arm3_res = {
                "triggered": True,
                "reason": "ok" if promoted else reject_reason,
                "promoted": promoted,
                "v2_sha256_12": _sha256_bytes_12(v2_code.encode("utf-8")),
                "v2_genome_code": v2_code,
                "v2_diff_from_v1": diff_text,
                "unseen6_solved_count": v2_unseen_eval["solved_count"],
                "unseen6_solved_ids": v2_unseen_eval["solved_ids"],
                "cpe_prior_solved_count": v2_cpe_prior_eval["solved_count"],
                "cpe_prior_solved_ids": v2_cpe_prior_eval["solved_ids"],
                "cpe_regressions": all_cpe_regs,
                "sim_entry": {
                    "gen": 3,
                    "genome_version": "v2",
                    "failure_root_cause": str(rationale_obj.get("failure_root_cause", ""))[:260],
                    "harness_diff_rationale": str(rationale_obj.get("harness_diff_rationale", ""))[:260],
                    "predicted_effect": str(rationale_obj.get("predicted_effect", ""))[:220],
                    "observed_effect": {
                        "promoted": promoted,
                        "reject_reason": reject_reason,
                        "cpe_regressions": all_cpe_regs,
                        "unseen6_solved": v2_unseen_eval["solved_count"],
                        "vis_frac_sum": v2_unseen_eval["vis_frac_sum"],
                    },
                },
                "per_task_unseen6": v2_unseen_eval["per_task"],
                "per_task_cpe_prior": v2_cpe_prior_eval["per_task"],
                "elapsed_sec": round(time.perf_counter() - t_arm3, 2),
            }
            print(
                f"--- [Arm 3/3 DONE in {arm3_res['elapsed_sec']}s | v2 Unseen6={v2_unseen_eval['solved_count']}/6 "
                f"({v2_unseen_eval['solved_ids']}) | CPE prior={v2_cpe_prior_eval['solved_count']}/2 | "
                f"CPE regressions={all_cpe_regs} | Promoted={promoted}] ---",
                flush=True,
            )

    # Strict post-hoc EvalLeak audit across ALL emitted prompts
    leak_ok, leaks = verify_zero_eval_leak(backend.emitted_prompts, audit_arena_tasks)
    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()
    after_vram_mb = read_nvidia_smi_vram_mb()

    arm1_t2 = sum(1 for r in arm1_res["per_task"] if r["task_id"] in UNSEEN_TIER2_IDS and r["solved"])
    arm1_t3 = sum(1 for r in arm1_res["per_task"] if r["task_id"] in UNSEEN_TIER3_IDS and r["solved"])
    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_G_OOD_Unseen6_agy_Seed{seed}",
        "backend": "agy",
        "effort": effort,
        "model_name": agy_model or "agy_default",
        "lora_enabled": False,
        "frozen_base_weights": True,
        "budget_llm_calls_per_task": int(budget_calls),
        "seed": int(seed),
        "unseen_6_ids": list(UNSEEN_6_IDS),
        "excluded_seen_ids": list(CPE_PRIOR_IDS),
        "r2f_holdout_touched": False,
        "source_v1_provenance": {
            "source_report_path": str(p_src),
            "source_report_sha256_12": EXPECTED_SOURCE_V1_SHA12,
            "v1_sha256": v1_sha_full,
            "v1_sha256_12": v1_sha12,
            "v1_lines": len(v1_code.splitlines()),
            "v1_bytes_modified": 0,
        },
        "concept_lib_fix2_audit": {
            "extracted_from_r2g_v1_solutions": extracted_v1_clib_summary,
            "extracted_from_arm2_ood_solutions": arm2_clib.to_summary_dict(),
        },
        "eval_leak_audit": {
            "r2f_holdout_touched": False,
            "eval_leak_zero": bool(leak_ok and len(leaks) == 0),
            "eval_leaks": leaks,
            "prompts_audited": len(backend.emitted_prompts),
        },
        "comparison_summary": {
            "arm1_best_of_6_solved": arm1_res["solved_count"],
            "arm1_tier2": f"{arm1_t2}/4",
            "arm1_tier3": f"{arm1_t3}/2",
            "arm1_solved_ids": arm1_res["solved_ids"],
            "arm2_frozen_v1_solved": arm2_res["solved_count"],
            "arm2_tier2": f"{arm2_t2}/4",
            "arm2_tier3": f"{arm2_t3}/2",
            "arm2_solved_ids": arm2_res["solved_ids"],
            "frozen_v1_lift_over_best_of_6": int(arm2_res["solved_count"]) - int(arm1_res["solved_count"]),
            "frozen_v1_beats_best_of_6": int(arm2_res["solved_count"]) > int(arm1_res["solved_count"]),
            "arm3_triggered": bool(arm3_res["triggered"]),
            "arm3_promoted": bool(arm3_res["promoted"]),
            "arm3_v2_unseen6_solved": int(arm3_res["unseen6_solved_count"]),
            "arm3_v2_unseen6_solved_ids": list(arm3_res["unseen6_solved_ids"]),
            "arm3_cpe_regressions": list(arm3_res["cpe_regressions"]),
        },
        "throughput": {
            "total_llm_calls": int(backend.total_calls),
            "total_generation_sec": round(backend.total_gen_sec, 2),
        },
        "vram_hygiene": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "after_exit_nvidia_smi_mb": after_vram_mb,
            "python_gpu_procs_after_exit": py_gpu_cnt,
            "python_gpu_proc_lines": py_gpu_lines,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "arm1_best_of_6": arm1_res,
        "arm2_frozen_v1": arm2_res,
        "arm3_evolved_v2": arm3_res,
    }

    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n================ STAGE R2-G OOD UNSEEN-6 SUMMARY ================\n"
        f"Arm 1 (Flat Best-of-6):   {arm1_res['solved_count']}/6 (T2={arm1_t2}/4, T3={arm1_t3}/2) {arm1_res['solved_ids']}\n"
        f"Arm 2 (Frozen v1, 0 mod): {arm2_res['solved_count']}/6 (T2={arm2_t2}/4, T3={arm2_t3}/2) {arm2_res['solved_ids']} | "
        f"Lift={report['comparison_summary']['frozen_v1_lift_over_best_of_6']:+d}\n"
        f"Arm 3 (v2, trig={arm3_res['triggered']}, prom={arm3_res['promoted']}): "
        f"{arm3_res['unseen6_solved_count']}/6 {arm3_res['unseen6_solved_ids']} | CPE_reg={arm3_res['cpe_regressions']}\n"
        f"EvalLeakZero={report['eval_leak_audit']['eval_leak_zero']} | PyGPUProcs={py_gpu_cnt} | "
        f"OllamaPS={ol_end.get('ollama_ps_vram_mb')} MiB | Elapsed={report['elapsed_sec']}s\n"
        f"Saved: {p_out}\n"
        f"=================================================================",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage R2-G Frozen v1 OOD Unseen-6 Transfer Verification")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-calls", type=int, default=6)
    ap.add_argument("--agy-model", type=str, default="")
    ap.add_argument("--effort", type=str, default="medium")
    ap.add_argument("--source-v1", type=str, default=SOURCE_V1_REPORT_PATH)
    ap.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = ap.parse_args()
    run_ood_unseen6_evaluation(
        seed=args.seed,
        budget_calls=args.budget_calls,
        agy_model=args.agy_model,
        effort=args.effort,
        source_v1_path=args.source_v1,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
