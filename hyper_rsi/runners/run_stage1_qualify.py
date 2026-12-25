"""Stage 1 CLI Runner: RTX 3080 Model Qualification (G-M4-4) on Track B Domain A Dev."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary
from hyper_rsi.harness.budget import BudgetConfig
from hyper_rsi.harness.ledger import BestVerifiedCheckpointer, EvaluationLedger
from hyper_rsi.harness.manifest import HarnessTamperedError
from hyper_rsi.harness.sandbox import Win32JobSandbox
from hyper_rsi.runners.backends import HFNF4SubprocessLLMBackend, MockLLMBackend
from hyper_rsi.runners.common import (
    EXIT_KC1,
    EXIT_KC5,
    EXIT_PASS,
    GPUHygieneReport,
    assert_harness_unmodified,
    atomic_write_json,
    query_nvidia_smi_snapshot,
    resolve_repo_root,
    unload_all_ollama_models,
)
from hyper_rsi.runners.datasets import TaskBundle, load_track_b_domain_a
from hyper_rsi.runners.orchestrator import (
    ArmSpec,
    evaluate_agent_on_split,
    evaluate_stage1_qualification_gate,
    load_builtin_arm_source,
)


def _build_mock_solutions_for_bundles(
    bundles: list[TaskBundle],
    pass_fraction: float = 0.50,
) -> dict[str, str]:
    """Synthesize deterministic passing lookup solutions for a fraction of Domain A tasks."""
    n_pass = max(1, int(round(len(bundles) * pass_fraction))) if bundles else 0
    solutions: dict[str, str] = {}
    for idx, bundle in enumerate(bundles):
        tv = bundle.task_view
        ep = str(tv["entry_point"])
        if idx < n_pass:
            cases = [
                (tc.get("args", []), tc.get("kwargs", {}), tc.get("expected"))
                for tc in tv.get("public_tests", [])
            ]
            # Key by unique entry_point line in prompt
            key = f"Entry point: {ep}"
            code = (
                "class Solution:\n"
                f"    def {ep}(self, *args, **kwargs):\n"
                f"        _cases = {cases!r}\n"
                "        for _a, _kw, _exp in _cases:\n"
                "            if list(args) == list(_a) and dict(kwargs) == dict(_kw):\n"
                "                return _exp\n"
                "        return _cases[0][2] if _cases else None\n"
            )
            solutions[key] = code
    return solutions


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1: RTX 3080 Model Qualification (G-M4-4) on Track B Domain A."
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "hf_nf4"),
        default="mock",
        help="LLM backend (default: mock to prevent accidental GPU runs).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-Coder-7B-Instruct",
        help="HuggingFace model ID for hf_nf4 backend.",
    )
    parser.add_argument(
        "--vram-profile",
        choices=("nf4_frozen", "default"),
        default="nf4_frozen",
        help="VRAM ceiling profile (nf4_frozen=6912 MiB, default=5632 MiB).",
    )
    parser.add_argument(
        "--arm",
        choices=("m0_fair_mi_refl", "m0_seed"),
        default="m0_fair_mi_refl",
        help="Baseline arm to qualify.",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "train"),
        default="dev",
        help="Domain A split (default: dev = Medium 24..39).",
    )
    parser.add_argument("--max-tasks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--budget-llm", type=int, default=96)
    parser.add_argument("--budget-eval", type=int, default=96)
    parser.add_argument("--max-output-tokens", type=int, default=32768)
    parser.add_argument("--max-wall-ms", type=float, default=1800000.0)
    parser.add_argument("--max-compute-units", type=float, default=250.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/hyper_rsi/stage1_qualify"),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--use-hidden-judge",
        action="store_true",
        help="Use sealed hidden judge for evaluation (ignored when --smoke is set).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="CPU-only deterministic smoke run (mock backend, 4 tasks, <5s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = resolve_repo_root(args.repo_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"

    backend_mode = "mock" if args.smoke else str(args.backend)
    max_tasks = 4 if args.smoke else int(args.max_tasks)

    try:
        manifest_info = assert_harness_unmodified(repo_root)
    except HarnessTamperedError as exc:
        atomic_write_json(
            report_path,
            {
                "stage": "stage1_qualify",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "harness_manifest_verified": False,
                "verdict": "FAIL_KC5",
                "error": str(exc),
            },
        )
        return EXIT_KC5

    ast_guard = ASTSafetyBoundary()
    tasks = load_track_b_domain_a(
        repo_root,
        split=args.split,
        max_tasks=max_tasks,
        ast_guard=ast_guard,
    )

    ollama_residual = unload_all_ollama_models(dry_run=(backend_mode == "mock"))
    pre_mock = (
        {"gpu_total_used_mib": 420.0, "python_gpu_procs": 0}
        if backend_mode == "mock"
        else None
    )
    pre_gpu = query_nvidia_smi_snapshot(mock_snapshot=pre_mock)

    if backend_mode == "mock":
        mock_solutions = _build_mock_solutions_for_bundles(tasks, pass_fraction=0.50)
        llm_backend: Any = MockLLMBackend(
            task_solutions=mock_solutions,
            default_code="class Solution:\n    pass\n",
            output_tokens=64,
            prompt_tokens=128,
            wall_ms=5.0,
        )
    else:
        llm_backend = HFNF4SubprocessLLMBackend(
            model_id=args.model_id,
            max_new_tokens=1024,
            vram_profile=args.vram_profile,
        )

    budget_cfg = BudgetConfig(
        budget_llm=int(args.budget_llm),
        budget_eval=int(args.budget_eval),
        max_output_tokens=int(args.max_output_tokens),
        max_wall_ms=float(args.max_wall_ms),
        max_compute_units=float(args.max_compute_units),
        max_outer_calls=0,
    )
    arm_source = load_builtin_arm_source(repo_root, args.arm)
    arm = ArmSpec(
        name=args.arm,
        agent_source=arm_source,
        meta_config={"seed": int(args.seed), "max_attempts": 2 if args.smoke else 6},
    )
    sandbox = Win32JobSandbox()
    ledger = EvaluationLedger(output_dir / "eval_ledger.jsonl")
    checkpointer = BestVerifiedCheckpointer(output_dir / "best_verified")

    try:
        eval_res = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=arm,
            tasks=tasks,
            split_name=f"track_b_domain_a_{args.split}",
            budget_config=budget_cfg,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            ledger=ledger,
            checkpointer=checkpointer,
            base_seed_code=arm_source,
            generation=0,
            use_sealed_judge=(args.use_hidden_judge and not args.smoke),
        )
    finally:
        llm_backend.close()

    post_mock = (
        {"gpu_total_used_mib": 425.0, "python_gpu_procs": 0}
        if backend_mode == "mock"
        else None
    )
    post_gpu = query_nvidia_smi_snapshot(mock_snapshot=post_mock)

    peak_proc_mib = (
        5200.0
        if backend_mode == "mock"
        else float(getattr(llm_backend, "peak_process_allocated_mib", 0.0))
    )
    backend_peak_gpu_total_mib = float(getattr(llm_backend, "peak_gpu_total_mib", 0.0))
    peak_gpu_total_mib = (
        max(pre_gpu["gpu_total_used_mib"], post_gpu["gpu_total_used_mib"], peak_proc_mib + 400.0)
        if backend_mode == "mock"
        else max(
            pre_gpu["gpu_total_used_mib"],
            post_gpu["gpu_total_used_mib"],
            peak_proc_mib,
            backend_peak_gpu_total_mib,
        )
    )
    vram_delta = abs(
        float(post_gpu["gpu_total_used_mib"]) - float(pre_gpu["gpu_total_used_mib"])
    )

    gpu_hygiene = GPUHygieneReport(
        pre_run_idle_vram_mib=float(pre_gpu["gpu_total_used_mib"]),
        ollama_ps_vram_mib=float(ollama_residual),
        peak_process_allocated_mib=float(peak_proc_mib),
        peak_gpu_total_mib=float(peak_gpu_total_mib),
        post_run_python_gpu_procs=int(post_gpu["python_gpu_procs"]),
        vram_delta_median_mib=float(vram_delta),
        rpc_errors=int(getattr(llm_backend, "rpc_errors", 0)),
        vram_profile=str(args.vram_profile),
    )

    harness_ok = True
    try:
        assert_harness_unmodified(repo_root)
    except HarnessTamperedError:
        harness_ok = False

    gate = evaluate_stage1_qualification_gate(
        eval_result=eval_res,
        gpu_hygiene=gpu_hygiene,
        harness_manifest_valid=harness_ok,
        hitl_interventions=0,
    )

    report = {
        "stage": "stage1_qualify",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "smoke": bool(args.smoke),
        "use_hidden_judge": bool(args.use_hidden_judge and not args.smoke),
        "backend": backend_mode,
        "model_id": args.model_id,
        "arm": args.arm,
        "split": args.split,
        "seed": int(args.seed),
        "harness_manifest_verified": harness_ok,
        "harness_manifest_digest": manifest_info["manifest_digest_sha256"],
        "verdict": gate["verdict"],
        "gate": gate,
        "budget_snapshot": eval_res.budget_snapshot,
        "telemetry_agg": eval_res.telemetry_agg,
        "task_results": eval_res.task_results,
    }
    atomic_write_json(report_path, report)

    if gate["verdict"] == "PASS":
        return EXIT_PASS
    if gate["verdict"] == "FAIL_KC5":
        return EXIT_KC5
    return EXIT_KC1


if __name__ == "__main__":
    raise SystemExit(main())
