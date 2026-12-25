"""Stage 4 CLI Runner: Track B Sealed Domain B 1-shot evaluation (8 arms, Wilson + McNemar + Holm)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary
from hyper_rsi.harness.budget import BudgetConfig
from hyper_rsi.harness.isolation import ProposerIsolationVerifier
from hyper_rsi.harness.manifest import HarnessTamperedError
from hyper_rsi.harness.sandbox import Win32JobSandbox
from hyper_rsi.runners.backends import HFNF4SubprocessLLMBackend, MockLLMBackend
from hyper_rsi.runners.common import (
    EXIT_KC1,
    EXIT_KC4,
    EXIT_KC5,
    EXIT_PASS,
    STAGE1_MAX_TRUNC_RATE,
    GPUHygieneReport,
    assert_harness_unmodified,
    atomic_write_json,
    check_gpu_hygiene_limits,
    holm_bonferroni_adjust,
    mcnemar_exact_two_sided_p,
    query_nvidia_smi_snapshot,
    resolve_repo_root,
    unload_all_ollama_models,
    wilson_ci_95,
)
from hyper_rsi.runners.datasets import (
    SealedSetAlreadyOpenedError,
    TaskBundle,
    load_track_b_sealed_domain_b,
)
from hyper_rsi.runners.orchestrator import (
    ArmSpec,
    SplitEvalResult,
    evaluate_agent_on_split,
    load_builtin_arm_source,
)

_SMOKE_BEST_HYPER_AGENT: str = '''"""Synthetic M_BEST_HYPER agent for Stage 4 CPU-only smoke."""

import copy
import re
from typing import Any, Dict, List, Tuple


def _extract_code(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\\s*\\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m[-1].strip() if m else text.strip()


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    return {"seed": int((meta_config or {}).get("seed", 101)), "episodes_seen": 0}


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state)
    ep = str(task_view.get("entry_point", ""))
    tid = str(task_view.get("task_id", ""))
    sandbox_ok = False
    sandbox_calls = 0
    try:
        sbx = primitives.sandbox_run("print('stage4_probe')", {}, {"time_limit_ms": 1000})
        sandbox_calls = 1
        sandbox_ok = bool(sbx.get("ok", False))
    except Exception:
        sandbox_ok = False
    episodes_seen = int(state.get("episodes_seen", 0))
    use_hyper_tag = sandbox_ok and (episodes_seen >= 1)
    prefix = f"[STAGE4_HYPER] task_id={tid} entry_point={ep}\\n" if use_hyper_tag else f"task_id={tid} entry_point={ep}\\n"
    prompt = f"{prefix}{task_view.get('prompt', '')}"
    llm_res = primitives.llm_call(prompt, {"temperature": 0.0})
    code = _extract_code(str(llm_res.get("text", "")))
    state["episodes_seen"] = episodes_seen + 1
    telemetry = {
        "llm_calls": 1,
        "output_tokens": int(llm_res.get("output_tokens", 0)),
        "eval_public_calls": 0,
        "sandbox_run_calls": sandbox_calls,
        "state_reads": 2,
        "state_writes": 2,
        "restarts": 0,
        "refutation_fixes": 1 if sandbox_ok else 0,
        "wall_ms": float(llm_res.get("wall_ms", 0.0)),
        "stop_reason": "stage4_hyper_complete",
    }
    return code, state, telemetry


def improve_self(
    current_code: str,
    meta_history: List[Dict[str, Any]],
    eval_ledger_view: List[Dict[str, Any]],
    meta_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    return current_code, copy.deepcopy(meta_state), {
        "outer_llm_calls": 0,
        "candidate_evals": 0,
        "sandbox_probes": 0,
        "ast_diff_nodes": 0,
        "control_flow_novelty": 0,
        "temporary_regression": False,
        "wall_ms": 0.0,
        "decision_reason": "sealed_eval_no_outer",
    }
'''


def _create_smoke_sealed_fixture(fixture_dir: Path) -> tuple[Path, dict[str, str]]:
    """Create synthetic temporary sealed files (NEVER touches real sealed benchmark files)."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    mbpp_records: list[dict[str, Any]] = []
    lc_records: list[dict[str, Any]] = []
    solutions: dict[str, str] = {}

    for idx in range(12):
        fn_name = f"add_k_{idx}"
        tid = f"syn_mbpp_{idx:03d}"
        k = idx + 1
        mbpp_records.append(
            {
                "task_id": tid,
                "domain": "python_func",
                "difficulty": "Medium",
                "entry_point": fn_name,
                "prompt": f"Return x + {k}.",
                "public_tests": [{"args": [1], "kwargs": {}, "expected": 1 + k}],
                "sealed_tests": [
                    {"args": [2], "kwargs": {}, "expected": 2 + k},
                    {"args": [10], "kwargs": {}, "expected": 10 + k},
                ],
                "test_imports": [],
            }
        )
        solutions[f"[STAGE4_HYPER] task_id={tid}"] = f"def {fn_name}(x):\n    return x + {k}\n"

    for idx in range(12):
        m_name = f"mul_k_{idx}"
        tid = f"syn_lc_{idx:03d}"
        k = idx + 2
        lc_records.append(
            {
                "task_id": tid,
                "domain": "leetcode_algo",
                "difficulty": "Medium",
                "entry_point": f"Solution().{m_name}",
                "method_name": m_name,
                "spec_prompt": f"Return x * {k}.",
                "public_tests": [{"args": [2], "kwargs": {}, "expected": 2 * k}],
                "sealed_tests": [
                    {"args": [3], "kwargs": {}, "expected": 3 * k},
                    {"args": [5], "kwargs": {}, "expected": 5 * k},
                ],
                "prelude": "",
                "test_imports": [],
            }
        )
        solutions[f"[STAGE4_HYPER] task_id={tid}"] = (
            f"class Solution:\n    def {m_name}(self, x):\n        return x * {k}\n"
        )

    atomic_write_json(fixture_dir / "evalplus_mbppplus_sealed.json", mbpp_records)  # type: ignore[arg-type]
    atomic_write_json(fixture_dir / "leetcode_test_mh_sealed.json", lc_records)  # type: ignore[arg-type]
    return fixture_dir, solutions


def _stratified_arm_summary(eval_res: SplitEvalResult) -> dict[str, Any]:
    lo, hi = wilson_ci_95(eval_res.passed_count, eval_res.total_count)
    by_subset: dict[str, dict[str, int]] = {}
    for tr in eval_res.task_results:
        sub = str(tr["subset_name"])
        bucket = by_subset.setdefault(sub, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if tr["passed"]:
            bucket["passed"] += 1
    subsets_out: dict[str, Any] = {}
    for sub, counts in sorted(by_subset.items()):
        s_lo, s_hi = wilson_ci_95(counts["passed"], counts["total"])
        rate = (counts["passed"] / counts["total"]) if counts["total"] > 0 else 0.0
        subsets_out[sub] = {
            "passed": counts["passed"],
            "total": counts["total"],
            "pass_rate": rate,
            "wilson_ci_95": [s_lo, s_hi],
        }
    return {
        "arm_name": eval_res.arm_name,
        "passed": eval_res.passed_count,
        "total": eval_res.total_count,
        "pass_rate": eval_res.pass_rate,
        "wilson_ci_95": [lo, hi],
        "trunc_rate": eval_res.trunc_rate,
        "timeouts": eval_res.timeouts,
        "compute_units": eval_res.compute_units,
        "subsets": subsets_out,
    }


def _paired_discordant_counts(
    target: SplitEvalResult,
    baseline: SplitEvalResult,
) -> tuple[int, int]:
    t_map = {tr["task_id"]: bool(tr["passed"]) for tr in target.task_results}
    b_map = {tr["task_id"]: bool(tr["passed"]) for tr in baseline.task_results}
    b_only_target = 0
    c_only_base = 0
    for tid, t_pass in t_map.items():
        b_pass = b_map.get(tid, False)
        if t_pass and not b_pass:
            b_only_target += 1
        elif b_pass and not t_pass:
            c_only_base += 1
    return b_only_target, c_only_base


def evaluate_stage4_kc4_gate(
    eval_results: dict[str, SplitEvalResult],
) -> dict[str, Any]:
    """Evaluate all RFC §8.1 G-M2-3 / §8.2 KC-4 criteria on Stage 4 sealed results."""
    hyper_res = eval_results["M_BEST_HYPER"]
    baseline_names = ("M_0_SEED", "M_0_FAIR_MI_REFL", "M_0_ORACLE_TUNED")
    ablation_names = ("ABL_FROZEN_META", "ABL_NO_SANDBOX_RUN", "ABL_STATELESS")

    raw_p: dict[str, float] = {}
    mcnemar_baselines: dict[str, Any] = {}
    for bname in baseline_names:
        b, c = _paired_discordant_counts(hyper_res, eval_results[bname])
        p_val = mcnemar_exact_two_sided_p(b, c)
        raw_p[bname] = p_val
        mcnemar_baselines[bname] = {
            "b_hyper_only": b,
            "c_baseline_only": c,
            "p_exact_two_sided": p_val,
        }
    holm_p = holm_bonferroni_adjust(raw_p)
    for bname in baseline_names:
        mcnemar_baselines[bname]["p_holm"] = holm_p[bname]

    mcnemar_ablations: dict[str, Any] = {}
    ablation_positive_count = 0
    for aname in ablation_names:
        b, c = _paired_discordant_counts(hyper_res, eval_results[aname])
        p_val = mcnemar_exact_two_sided_p(b, c)
        pos = b > c
        if pos:
            ablation_positive_count += 1
        mcnemar_ablations[aname] = {
            "b_hyper_only": b,
            "c_ablation_only": c,
            "p_exact_two_sided": p_val,
            "positive_contribution": bool(pos),
        }

    baselines_ok = all(
        (hyper_res.pass_rate > eval_results[bname].pass_rate) and (holm_p[bname] < 0.01)
        for bname in baseline_names
    )
    timeouts_ok = int(hyper_res.timeouts) == 0
    trunc_rate_ok = float(hyper_res.trunc_rate) <= STAGE1_MAX_TRUNC_RATE
    ablations_ok = ablation_positive_count >= 2
    kc4_passed = bool(baselines_ok and timeouts_ok and trunc_rate_ok and ablations_ok)

    return {
        "kc4_passed": kc4_passed,
        "baselines_ok": bool(baselines_ok),
        "timeouts_ok": bool(timeouts_ok),
        "trunc_rate_ok": bool(trunc_rate_ok),
        "ablations_ok": bool(ablations_ok),
        "ablation_positive_count": int(ablation_positive_count),
        "mcnemar_vs_baselines": mcnemar_baselines,
        "mcnemar_vs_ablations": mcnemar_ablations,
    }


def _load_oracle_config(path: Path, default_max_attempts: int) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("oracle_best_config"), dict):
        cfg = dict(raw["oracle_best_config"])
    elif isinstance(raw, dict):
        cfg = dict(raw)
    else:
        raise ValueError(f"Invalid oracle config JSON in {path}")
    cfg.setdefault("seed", 101)
    cfg.setdefault("max_attempts", default_max_attempts)
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 4: Track B Sealed Domain B 1-shot evaluation (Outer==0)."
    )
    parser.add_argument("--agent-path", type=Path, default=None)
    parser.add_argument(
        "--abl-frozen-meta-path",
        type=Path,
        default=None,
        help="Path to evolved ABL_FROZEN_META agent source (required in non-smoke runs).",
    )
    parser.add_argument(
        "--oracle-config-path",
        type=Path,
        default=None,
        help="Path to Domain A oracle-selected config JSON (or Stage 3 report.json) for M_0_ORACLE_TUNED.",
    )
    parser.add_argument("--llm-backend", choices=("mock", "hf_nf4"), default="mock")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument(
        "--confirm-one-shot-open",
        action="store_true",
        help="Explicit confirmation required to open real Sealed Domain B once.",
    )
    parser.add_argument(
        "--seal-receipt",
        type=Path,
        default=Path("results/hyper_rsi/stage4_sealed/sealed_open_receipt.json"),
    )
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-sha256", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/hyper_rsi/stage4_sealed"),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run exclusively against temporary synthetic fixture inside --output-dir.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = resolve_repo_root(args.repo_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"

    try:
        manifest_info = assert_harness_unmodified(repo_root)
    except HarnessTamperedError as exc:
        atomic_write_json(
            report_path,
            {
                "stage": "stage4_sealed",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "harness_manifest_verified": False,
                "verdict": "FAIL_KC5",
                "error": str(exc),
            },
        )
        return EXIT_KC5

    ast_guard = ASTSafetyBoundary()
    if args.resume_checkpoint is not None:
        isolation = ProposerIsolationVerifier(output_dir / "resume_audit.jsonl", ast_guard)
        if not args.resume_sha256:
            atomic_write_json(
                report_path,
                {
                    "stage": "stage4_sealed",
                    "harness_manifest_verified": True,
                    "verdict": "FAIL_KC5",
                    "error": "resume_sha256 required with resume_checkpoint",
                },
            )
            return EXIT_KC5
        try:
            isolation.verify_resume_checkpoint(args.resume_checkpoint, args.resume_sha256)
        except Exception as exc:
            atomic_write_json(
                report_path,
                {
                    "stage": "stage4_sealed",
                    "harness_manifest_verified": True,
                    "verdict": "FAIL_KC5",
                    "error": str(exc),
                },
            )
            return EXIT_KC5

    smoke_solutions: dict[str, str] = {}
    seed_code = load_builtin_arm_source(repo_root, "m0_seed")
    fair_code = load_builtin_arm_source(repo_root, "m0_fair_mi_refl")
    pure_search_code = load_builtin_arm_source(repo_root, "no_llm_pure_search")
    max_att = 1 if args.smoke else 6

    if args.smoke:
        fixture_dir, smoke_solutions = _create_smoke_sealed_fixture(
            output_dir / "_smoke_sealed_fixture"
        )
        # KC-5 safety: isolate smoke receipt strictly inside _smoke_sealed_fixture;
        # NEVER touch or unlink a real Stage 4 sealed_open_receipt.json.
        receipt_path = fixture_dir / "smoke_sealed_open_receipt.json"
        if receipt_path.exists():
            receipt_path.unlink()
        tasks: list[TaskBundle] = load_track_b_sealed_domain_b(
            repo_root,
            receipt_path,
            allow_sealed_open=True,
            data_dir_override=fixture_dir,
        )
        best_hyper_source = _SMOKE_BEST_HYPER_AGENT
        abl_frozen_meta_source = (
            Path(args.abl_frozen_meta_path).read_text(encoding="utf-8")
            if args.abl_frozen_meta_path is not None
            else seed_code
        )
        oracle_meta_cfg = (
            _load_oracle_config(Path(args.oracle_config_path), max_att)
            if args.oracle_config_path is not None
            else {
                "seed": 101,
                "temperature": 0.2,
                "stagnation_limit": 2,
                "max_islands": 3,
                "max_attempts": max_att,
            }
        )
    else:
        if args.agent_path is None:
            raise SystemExit("--agent-path is required unless --smoke is set")
        if args.abl_frozen_meta_path is None:
            raise SystemExit("--abl-frozen-meta-path is required unless --smoke is set")
        if args.oracle_config_path is None:
            raise SystemExit("--oracle-config-path is required unless --smoke is set")
        best_hyper_source = Path(args.agent_path).read_text(encoding="utf-8")
        abl_frozen_meta_source = Path(args.abl_frozen_meta_path).read_text(encoding="utf-8")
        oracle_meta_cfg = _load_oracle_config(Path(args.oracle_config_path), max_att)
        try:
            tasks = load_track_b_sealed_domain_b(
                repo_root,
                Path(args.seal_receipt),
                allow_sealed_open=bool(args.confirm_one_shot_open),
                data_dir_override=None,
            )
        except (SealedSetAlreadyOpenedError, PermissionError) as exc:
            atomic_write_json(
                report_path,
                {
                    "stage": "stage4_sealed",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "harness_manifest_verified": True,
                    "verdict": "FAIL_KC5",
                    "error": str(exc),
                },
            )
            return EXIT_KC5

    llm_mode = "mock" if args.smoke else str(args.llm_backend)
    ollama_residual = 0.0
    pre_gpu: dict[str, Any] | None = None
    if llm_mode == "mock":
        llm_backend: Any = MockLLMBackend(
            task_solutions=smoke_solutions,
            default_code="class Solution:\n    pass\n",
            output_tokens=32,
            wall_ms=2.0,
        )
    else:
        # RFC §8.1 G-M2-4 hardware hygiene before loading 4-bit NF4 model
        ollama_residual = unload_all_ollama_models(dry_run=False)
        pre_gpu = query_nvidia_smi_snapshot()
        llm_backend = HFNF4SubprocessLLMBackend(model_id=args.model_id)

    arms: list[ArmSpec] = [
        ArmSpec(name="M_0_SEED", agent_source=seed_code, meta_config={"seed": 101, "max_attempts": 1 if args.smoke else 2}),
        ArmSpec(name="M_0_FAIR_MI_REFL", agent_source=fair_code, meta_config={"seed": 101, "max_attempts": max_att}),
        ArmSpec(name="M_0_ORACLE_TUNED", agent_source=fair_code, meta_config=oracle_meta_cfg),
        ArmSpec(name="M_BEST_HYPER", agent_source=best_hyper_source, meta_config={"seed": 101}),
        ArmSpec(name="ABL_NO_SANDBOX_RUN", agent_source=best_hyper_source, meta_config={"seed": 101}, disable_sandbox_run=True),
        ArmSpec(name="ABL_STATELESS", agent_source=best_hyper_source, meta_config={"seed": 101}, stateless=True),
        ArmSpec(name="ABL_FROZEN_META", agent_source=abl_frozen_meta_source, meta_config={"seed": 101}, freeze_improve_self=True),
        ArmSpec(name="NO_LLM_PURE_SEARCH", agent_source=pure_search_code, meta_config={"seed": 101}, pure_search_no_llm=True),
    ]

    sandbox = Win32JobSandbox()
    eval_results: dict[str, SplitEvalResult] = {}

    try:
        for arm in arms:
            b_cfg = BudgetConfig(
                budget_llm=0 if arm.pure_search_no_llm else 720,
                budget_eval=720,
                max_output_tokens=0 if arm.pure_search_no_llm else 262144,
                max_wall_ms=3600000.0,
                max_compute_units=2000.0,
                max_outer_calls=0,
            )
            eval_results[arm.name] = evaluate_agent_on_split(
                repo_root=repo_root,
                arm=arm,
                tasks=tasks,
                split_name="domain_b_eval",
                budget_config=b_cfg,
                llm_backend=llm_backend,
                sandbox=sandbox,
                ast_guard=ast_guard,
                use_sealed_judge=True,
            )
    finally:
        llm_backend.close()

    gpu_hygiene: GPUHygieneReport | None = None
    gpu_hygiene_failures: list[str] = []
    if llm_mode == "hf_nf4" and pre_gpu is not None:
        post_gpu = query_nvidia_smi_snapshot()
        peak_proc_mib = float(getattr(llm_backend, "peak_process_allocated_mib", 0.0))
        backend_peak_gpu = float(getattr(llm_backend, "peak_gpu_total_mib", 0.0))
        peak_gpu_total_mib = max(
            float(pre_gpu["gpu_total_used_mib"]),
            float(post_gpu["gpu_total_used_mib"]),
            peak_proc_mib,
            backend_peak_gpu,
        )
        vram_delta = abs(
            float(post_gpu["gpu_total_used_mib"]) - float(pre_gpu["gpu_total_used_mib"])
        )
        gpu_hygiene = GPUHygieneReport(
            pre_run_idle_vram_mib=float(pre_gpu["gpu_total_used_mib"]),
            ollama_ps_vram_mib=float(ollama_residual),
            peak_process_allocated_mib=peak_proc_mib,
            peak_gpu_total_mib=peak_gpu_total_mib,
            post_run_python_gpu_procs=int(post_gpu["python_gpu_procs"]),
            vram_delta_median_mib=vram_delta,
            rpc_errors=int(getattr(llm_backend, "rpc_errors", 0)),
            vram_profile="nf4_frozen",
        )
        gpu_hygiene_failures = check_gpu_hygiene_limits(gpu_hygiene)

    kc4_gate = evaluate_stage4_kc4_gate(eval_results)
    kc4_passed = bool(kc4_gate["kc4_passed"])

    harness_ok = True
    try:
        assert_harness_unmodified(repo_root)
    except HarnessTamperedError:
        harness_ok = False

    if not harness_ok:
        verdict = "FAIL_KC5"
        exit_code = EXIT_KC5
    elif gpu_hygiene_failures:
        verdict = "FAIL_KC1"
        exit_code = EXIT_KC1
    elif not kc4_passed:
        verdict = "FAIL_KC4"
        exit_code = EXIT_KC4
    else:
        verdict = "PASS"
        exit_code = EXIT_PASS

    atomic_write_json(
        report_path,
        {
            "stage": "stage4_sealed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "harness_manifest_verified": harness_ok,
            "harness_manifest_digest": manifest_info["manifest_digest_sha256"],
            "verdict": verdict,
            "task_count": len(tasks),
            "oracle_meta_config": oracle_meta_cfg,
            "gpu_hygiene": gpu_hygiene.to_dict() if gpu_hygiene is not None else None,
            "gpu_hygiene_failures": gpu_hygiene_failures,
            "arms": {
                name: _stratified_arm_summary(res) for name, res in eval_results.items()
            },
            "kc4_gate": kc4_gate,
            "mcnemar_vs_baselines": kc4_gate["mcnemar_vs_baselines"],
            "mcnemar_vs_ablations": kc4_gate["mcnemar_vs_ablations"],
        },
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
