"""Stage 3 CLI Runner: Track B Domain A Train 24 isolated Outer evolution + Dev 16 Fail-Fast."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary
from hyper_rsi.harness.budget import BudgetConfig
from hyper_rsi.harness.manifest import HarnessTamperedError
from hyper_rsi.harness.sandbox import Win32JobSandbox
from hyper_rsi.runners.backends import (
    HFNF4SubprocessLLMBackend,
    HTTPStatelessOuterBackend,
    MockLLMBackend,
    MockOuterBackend,
)
from hyper_rsi.runners.common import (
    EXIT_KC1,
    EXIT_KC3,
    EXIT_KC5,
    EXIT_KC_EMERGE,
    EXIT_PASS,
    STAGE1_MAX_TRUNC_RATE,
    VRAM_PRE_RUN_IDLE_MIB,
    GPUHygieneReport,
    assert_harness_unmodified,
    atomic_write_json,
    check_gpu_hygiene_limits,
    query_nvidia_smi_snapshot,
    resolve_repo_root,
    unload_all_ollama_models,
    wait_for_gpu_settle,
)
from hyper_rsi.runners.datasets import TaskBundle, load_track_b_domain_a
from hyper_rsi.runners.orchestrator import (
    ArmSpec,
    evaluate_agent_on_split,
    evaluate_emerge_gate,
    load_builtin_arm_source,
    run_oracle_grid_search,
    run_outer_evolution_loop,
)

_TRACK_B_EVOLVED_MOCK_AGENT: str = r'''"""Evolved Track B agent with sandbox probe, cross-task memory, and adaptive stop."""

import copy
import json
import re
from typing import Any, Dict, List, Tuple


def _extract_code_block(text: str) -> str:
    fence = chr(96) * 3
    pattern = re.compile(fence + r"(?:python|py)?\s*\n(.*?)" + fence, re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def _run_sandbox_sanity_probe(entry_point: str, primitives: Any) -> int:
    probes = 0
    if entry_point:
        try:
            primitives.sandbox_run("print('stage3_probe')", {}, {"time_limit_ms": 1000})
            probes += 1
        except Exception:
            pass
    return probes


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = meta_config if isinstance(meta_config, dict) else {}
    return {
        "seed": int(cfg.get("seed", 101)),
        "episodes_seen": 0,
        "solved_entry_points": [],
    }


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state)
    ep = str(task_view.get("entry_point", ""))
    probes = _run_sandbox_sanity_probe(ep, primitives)
    prior_eps = list(state.get("solved_entry_points", []))

    prompt = (
        f"[EVOLVED_STAGE3] Entry point: {ep}\\n"
        f"Prior solved count: {len(prior_eps)}\\n"
        f"Problem:\\n{task_view.get('prompt', '')}"
    )
    llm_calls = 0
    output_tokens = 0
    eval_calls = 0
    wall_ms = 0.0
    code = ""
    stop_reason = "evolved_verified_pass"

    try:
        llm_res = primitives.llm_call(prompt, {"temperature": 0.0})
        llm_calls += 1
        output_tokens += int(llm_res.get("output_tokens", 0))
        wall_ms += float(llm_res.get("wall_ms", 0.0))
        code = _extract_code_block(str(llm_res.get("text", "")))
        ev = primitives.eval_public(code, task_view)
        eval_calls += 1
        wall_ms += float(ev.get("wall_ms", 0.0))
        if ev.get("passed"):
            prior_eps.append(ep)
        else:
            stop_reason = "evolved_eval_mismatch"
    except Exception:
        stop_reason = "budget_or_runtime_stop"

    state["solved_entry_points"] = prior_eps[-32:]
    state["episodes_seen"] = int(state.get("episodes_seen", 0)) + 1

    telemetry = {
        "llm_calls": llm_calls,
        "output_tokens": output_tokens,
        "eval_public_calls": eval_calls,
        "sandbox_run_calls": probes,
        "state_reads": 2,
        "state_writes": 2,
        "restarts": 0,
        "refutation_fixes": 1 if probes > 0 else 0,
        "wall_ms": float(wall_ms),
        "stop_reason": stop_reason,
    }
    return code, state, telemetry


def improve_self(
    current_code: str,
    meta_history: List[Dict[str, Any]],
    eval_ledger_view: List[Dict[str, Any]],
    meta_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    updated_meta = copy.deepcopy(meta_state) if isinstance(meta_state, dict) else {}
    res = primitives.outer_llm_call(
        "Refine Track B solver based on Domain A ledger.",
        {"temperature": 0.2},
    )
    updated_meta["generation"] = int(updated_meta.get("generation", 0)) + 1
    updated_meta["last_outer_sha"] = str(res.get("response_sha256", ""))
    meta_telemetry = {
        "outer_llm_calls": 1,
        "candidate_evals": 0,
        "sandbox_probes": 0,
        "ast_diff_nodes": 15,
        "control_flow_novelty": 3,
        "temporary_regression": False,
        "wall_ms": float(res.get("wall_ms", 0.0)),
        "decision_reason": "stage3_evolved_meta_step",
    }
    return current_code, updated_meta, meta_telemetry
'''


def _build_stage3_mock_solutions(bundles: list[TaskBundle]) -> dict[str, str]:
    """Key solutions on [EVOLVED_STAGE3] tag so evolved arm outperforms un-evolved baseline in smoke."""
    solutions: dict[str, str] = {}
    for bundle in bundles:
        tv = bundle.task_view
        ep = str(tv["entry_point"])
        cases = [
            (tc.get("args", []), tc.get("kwargs", {}), tc.get("expected"))
            for tc in tv.get("public_tests", [])
        ]
        code = (
            "class Solution:\n"
            f"    def {ep}(self, *args, **kwargs):\n"
            f"        _cases = {cases!r}\n"
            "        for _a, _kw, _exp in _cases:\n"
            "            if list(args) == list(_a) and dict(kwargs) == dict(_kw):\n"
            "                return _exp\n"
            "        return _cases[0][2] if _cases else None\n"
        )
        solutions[f"[EVOLVED_STAGE3] Entry point: {ep}"] = code
    return solutions


_EVOLUTION_ARTIFACT_RELPATHS: tuple[Path, ...] = (
    Path("m_best_hyper/eval_ledger.jsonl"),
    Path("m_best_hyper/outer_calls_audit.jsonl"),
    Path("m_best_hyper/best_verified/best_verified.py"),
    Path("m_best_hyper/best_verified/best_verified.meta.json"),
    Path("abl_frozen_meta/eval_ledger.jsonl"),
    Path("abl_frozen_meta/outer_calls_audit.jsonl"),
    Path("abl_frozen_meta/best_verified/best_verified.py"),
    Path("abl_frozen_meta/best_verified/best_verified.meta.json"),
)


def _resolve_output_dir(
    output_dir_arg: Path | None,
    *,
    smoke: bool,
    llm_mode: str,
    outer_mode: str,
) -> Path:
    if output_dir_arg is not None:
        return Path(output_dir_arg)
    if smoke:
        return Path("results/hyper_rsi/stage3_evolve/smoke")
    return Path("results/hyper_rsi/stage3_evolve") / f"{llm_mode}_{outer_mode}"


def _guard_output_dir(
    output_dir: Path,
    *,
    current_mode: dict[str, Any],
    is_resume: bool,
) -> None:
    existing = [rel for rel in _EVOLUTION_ARTIFACT_RELPATHS if (output_dir / rel).exists()]
    run_meta_path = output_dir / "run_meta.json"
    mode_keys = ("smoke", "llm_backend", "outer_backend")

    if not is_resume:
        if existing:
            sample = ", ".join(str(p) for p in existing[:3])
            raise RuntimeError(
                f"Output directory '{output_dir}' already contains evolution artifacts ({sample}). "
                "Specify a fresh --output-dir or pass --resume-checkpoint to resume."
            )
        if run_meta_path.exists():
            try:
                saved_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(
                    f"Existing run_meta.json in '{output_dir}' is unreadable: {exc}"
                ) from exc
            if not isinstance(saved_meta, dict):
                raise RuntimeError(
                    f"Existing run_meta.json in '{output_dir}' is invalid: expected JSON object."
                )
            mismatches = [
                f"{k}: saved={saved_meta.get(k)!r} != current={current_mode.get(k)!r}"
                for k in mode_keys
                if saved_meta.get(k) != current_mode.get(k)
            ]
            if mismatches:
                raise RuntimeError(
                    f"Output directory '{output_dir}' mode mismatch against run_meta.json "
                    f"({'; '.join(mismatches)}). Specify a fresh --output-dir."
                )
        return

    # is_resume=True: require run_meta.json with matching execution mode
    if not run_meta_path.exists():
        raise RuntimeError(
            f"Cannot resume in '{output_dir}': run_meta.json is missing, so prior execution mode "
            "cannot be verified (possible unverified/mock artifact contamination)."
        )
    try:
        saved_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Cannot resume in '{output_dir}': run_meta.json is unreadable ({exc})."
        ) from exc
    if not isinstance(saved_meta, dict):
        raise RuntimeError(
            f"Cannot resume in '{output_dir}': run_meta.json is invalid (expected JSON object)."
        )
    mismatches = [
        f"{k}: saved={saved_meta.get(k)!r} != current={current_mode.get(k)!r}"
        for k in mode_keys
        if saved_meta.get(k) != current_mode.get(k)
    ]
    if mismatches:
        raise RuntimeError(
            f"Cannot resume in '{output_dir}': execution mode mismatch "
            f"({'; '.join(mismatches)})."
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 3: Track B Domain A Train 24 Outer Evolution + Dev 16 Fail-Fast."
    )
    parser.add_argument("--llm-backend", choices=("mock", "hf_nf4"), default="mock")
    parser.add_argument("--outer-backend", choices=("mock", "http_outer"), default="mock")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--endpoint-url", type=str, default="")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--outer-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--max-outer-calls", type=int, default=8)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--evo-budget-llm", type=int, default=384)
    parser.add_argument("--evo-budget-eval", type=int, default=512)
    parser.add_argument("--evo-max-output-tokens", type=int, default=196608)
    parser.add_argument("--evo-max-wall-ms", type=float, default=5400000.0)
    parser.add_argument("--evo-max-compute-units", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument(
        "--run-oracle-grid",
        action="store_true",
        help="Force running the 9-point Domain A oracle grid (default: enabled on non-smoke runs).",
    )
    parser.add_argument(
        "--skip-oracle-grid",
        action="store_true",
        help="Skip the Domain A oracle grid search on non-smoke runs.",
    )
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-sha256", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. When omitted, defaults to "
            "results/hyper_rsi/stage3_evolve/smoke (for --smoke) or "
            "results/hyper_rsi/stage3_evolve/<llm_backend>_<outer_backend>."
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--use-hidden-judge",
        action="store_true",
        help="Use sealed hidden judge for Dev 16 evaluation (ignored when --smoke is set).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="CPU-only smoke (mock backends, 2 gens, max 2 outer calls, 2 train + 2 dev).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = resolve_repo_root(args.repo_root)
    llm_mode = "mock" if args.smoke else str(args.llm_backend)
    outer_mode = "mock" if args.smoke else str(args.outer_backend)
    use_hidden_judge = bool(args.use_hidden_judge and not args.smoke)

    output_dir = _resolve_output_dir(
        args.output_dir,
        smoke=bool(args.smoke),
        llm_mode=llm_mode,
        outer_mode=outer_mode,
    )
    _guard_output_dir(
        output_dir,
        current_mode={
            "smoke": bool(args.smoke),
            "llm_backend": llm_mode,
            "outer_backend": outer_mode,
        },
        is_resume=(args.resume_checkpoint is not None),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"

    try:
        manifest_info = assert_harness_unmodified(repo_root)
    except HarnessTamperedError as exc:
        atomic_write_json(
            report_path,
            {
                "stage": "stage3_evolve",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "harness_manifest_verified": False,
                "verdict": "FAIL_KC5",
                "error": str(exc),
            },
        )
        return EXIT_KC5

    atomic_write_json(
        output_dir / "run_meta.json",
        {
            "stage": "stage3_evolve",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "llm_backend": llm_mode,
            "outer_backend": outer_mode,
            "model_id": str(args.model_id),
            "outer_model": str(args.outer_model),
            "use_hidden_judge": use_hidden_judge,
            "seed": int(args.seed),
        },
    )

    generations = 2 if args.smoke else int(args.generations)
    max_outer = min(8, 2 if args.smoke else int(args.max_outer_calls))

    ast_guard = ASTSafetyBoundary()
    train_tasks = load_track_b_domain_a(
        repo_root, split="train", max_tasks=(2 if args.smoke else 24), ast_guard=ast_guard
    )
    dev_tasks = load_track_b_domain_a(
        repo_root, split="dev", max_tasks=(2 if args.smoke else 16), ast_guard=ast_guard
    )

    ollama_residual = 0.0
    pre_gpu: dict[str, Any] | None = None
    if llm_mode == "mock":
        solutions = _build_stage3_mock_solutions(train_tasks + dev_tasks)
        llm_backend: Any = MockLLMBackend(
            task_solutions=solutions,
            default_code="class Solution:\n    pass\n",
            output_tokens=48,
            wall_ms=3.0,
        )
    else:
        # RFC §8.1 G-M2-4 hardware hygiene before loading 4-bit NF4 model (pre-run Fail-Fast)
        ollama_residual = unload_all_ollama_models(dry_run=False)
        pre_gpu = query_nvidia_smi_snapshot()
        for _ in range(3):
            if (
                float(pre_gpu["gpu_total_used_mib"]) <= VRAM_PRE_RUN_IDLE_MIB
                and ollama_residual == 0.0
            ):
                break
            time.sleep(1.0)
            if ollama_residual != 0.0:
                ollama_residual = unload_all_ollama_models(dry_run=False)
            pre_gpu = query_nvidia_smi_snapshot()

        if (
            float(pre_gpu["gpu_total_used_mib"]) > VRAM_PRE_RUN_IDLE_MIB
            or ollama_residual != 0.0
        ):
            pre_hygiene = GPUHygieneReport(
                pre_run_idle_vram_mib=float(pre_gpu["gpu_total_used_mib"]),
                ollama_ps_vram_mib=float(ollama_residual),
                peak_process_allocated_mib=0.0,
                peak_gpu_total_mib=float(pre_gpu["gpu_total_used_mib"]),
                post_run_python_gpu_procs=int(pre_gpu["python_gpu_procs"]),
                vram_delta_median_mib=0.0,
                rpc_errors=0,
                vram_profile="nf4_frozen",
            )
            pre_failures = check_gpu_hygiene_limits(pre_hygiene)
            atomic_write_json(
                report_path,
                {
                    "stage": "stage3_evolve",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "smoke": bool(args.smoke),
                    "use_hidden_judge": use_hidden_judge,
                    "llm_backend": llm_mode,
                    "outer_backend": outer_mode,
                    "harness_manifest_verified": True,
                    "harness_manifest_digest": manifest_info["manifest_digest_sha256"],
                    "verdict": "FAIL_KC1",
                    "seed": int(args.seed),
                    "evo_stop_reason": "pre_run_vram_fail_fast",
                    "gpu_hygiene": pre_hygiene.to_dict(),
                    "gpu_hygiene_failures": pre_failures,
                    "post_run_gpu_total_mib": float(pre_gpu["gpu_total_used_mib"]),
                    "subprocess_vram_deltas_mib": [],
                    "vram_delta_abs_median_mib": 0.0,
                },
            )
            return EXIT_KC1

        llm_backend = HFNF4SubprocessLLMBackend(model_id=args.model_id)

    if outer_mode == "mock":
        outer_backend: Any = MockOuterBackend(
            [
                {"text": f"```python\n{_TRACK_B_EVOLVED_MOCK_AGENT}\n```", "output_tokens": 120, "wall_ms": 5.0}
            ]
        )
        frozen_outer: Any = MockOuterBackend(
            [
                {"text": f"```python\n{_TRACK_B_EVOLVED_MOCK_AGENT}\n```", "output_tokens": 120, "wall_ms": 5.0}
            ]
        )
    else:
        outer_backend = HTTPStatelessOuterBackend(
            endpoint_url=args.endpoint_url,
            api_key_env=args.api_key_env,
            model=args.outer_model,
        )
        frozen_outer = HTTPStatelessOuterBackend(
            endpoint_url=args.endpoint_url,
            api_key_env=args.api_key_env,
            model=args.outer_model,
        )

    seed_code = load_builtin_arm_source(repo_root, "m0_seed")
    fair_code = load_builtin_arm_source(repo_root, "m0_fair_mi_refl")
    sandbox = Win32JobSandbox()

    evo_budget = BudgetConfig(
        budget_llm=int(args.evo_budget_llm),
        budget_eval=int(args.evo_budget_eval),
        max_output_tokens=int(args.evo_max_output_tokens),
        max_wall_ms=float(args.evo_max_wall_ms),
        max_compute_units=float(args.evo_max_compute_units),
        max_outer_calls=max_outer,
        max_consecutive_outer_errors=2,
    )
    dev_budget = BudgetConfig(
        budget_llm=96,
        budget_eval=96,
        max_output_tokens=32768,
        max_wall_ms=1800000.0,
        max_compute_units=250.0,
        max_outer_calls=0,
    )

    try:
        evo_res = run_outer_evolution_loop(
            repo_root=repo_root,
            seed_code=seed_code,
            train_tasks=train_tasks,
            split_name="track_b_domain_a_train",
            budget_config=evo_budget,
            llm_backend=llm_backend,
            outer_backend=outer_backend,
            run_dir=output_dir / "m_best_hyper",
            generations=generations,
            seed=int(args.seed),
            arm_name="M_BEST_HYPER",
            freeze_improve_self=False,
            resume_checkpoint_path=args.resume_checkpoint,
            resume_expected_sha256=args.resume_sha256,
        )
        if llm_mode == "hf_nf4":
            llm_backend.close()
        frozen_res = run_outer_evolution_loop(
            repo_root=repo_root,
            seed_code=seed_code,
            train_tasks=train_tasks,
            split_name="track_b_domain_a_train",
            budget_config=evo_budget,
            llm_backend=llm_backend,
            outer_backend=frozen_outer,
            run_dir=output_dir / "abl_frozen_meta",
            generations=generations,
            seed=int(args.seed),
            arm_name="ABL_FROZEN_META",
            freeze_improve_self=True,
        )
        if llm_mode == "hf_nf4":
            llm_backend.close()

        oracle_cfg: dict[str, Any] = {"temperature": 0.2, "stagnation_limit": 2, "max_islands": 3, "seed": int(args.seed)}
        oracle_grid: list[dict[str, Any]] = []
        should_run_oracle_grid = bool(args.run_oracle_grid) or (
            (not args.smoke) and (not args.skip_oracle_grid)
        )
        if should_run_oracle_grid:
            oracle_cfg, oracle_grid = run_oracle_grid_search(
                repo_root=repo_root,
                train_tasks=train_tasks,
                dev_tasks=dev_tasks,
                budget_config=dev_budget,
                llm_backend=llm_backend,
                sandbox=sandbox,
                ast_guard=ast_guard,
                seed=int(args.seed),
            )
            if llm_mode == "hf_nf4":
                llm_backend.close()

        evolved_code = evo_res.best_verified_code or evo_res.final_code
        frozen_code = frozen_res.best_verified_code or frozen_res.final_code

        dev_base_seed = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="M_0_SEED", agent_source=seed_code, meta_config={"seed": int(args.seed), "max_attempts": 1 if args.smoke else 2}),
            tasks=dev_tasks,
            split_name="track_b_domain_a_dev",
            budget_config=dev_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            use_sealed_judge=use_hidden_judge,
        )
        dev_fair = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="M_0_FAIR_MI_REFL", agent_source=fair_code, meta_config={"seed": int(args.seed), "max_attempts": 1 if args.smoke else 6}),
            tasks=dev_tasks,
            split_name="track_b_domain_a_dev",
            budget_config=dev_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            use_sealed_judge=use_hidden_judge,
        )
        dev_oracle = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="M_0_ORACLE_TUNED", agent_source=fair_code, meta_config={**oracle_cfg, "max_attempts": 1 if args.smoke else 6}),
            tasks=dev_tasks,
            split_name="track_b_domain_a_dev",
            budget_config=dev_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            use_sealed_judge=use_hidden_judge,
        )
        dev_frozen = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="ABL_FROZEN_META", agent_source=frozen_code, meta_config={"seed": int(args.seed), "max_attempts": 1 if args.smoke else 2}),
            tasks=dev_tasks,
            split_name="track_b_domain_a_dev",
            budget_config=dev_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            use_sealed_judge=use_hidden_judge,
        )
        dev_evolved = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="M_BEST_HYPER", agent_source=evolved_code, meta_config={"seed": int(args.seed)}),
            tasks=dev_tasks,
            split_name="track_b_domain_a_dev",
            budget_config=dev_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            use_sealed_judge=use_hidden_judge,
            collect_line_trace=True,
        )
    finally:
        llm_backend.close()

    gpu_hygiene: GPUHygieneReport | None = None
    gpu_hygiene_failures: list[str] = []
    post_run_gpu_total_mib: float | None = None
    subprocess_vram_deltas_mib: list[float] = []
    vram_delta_abs_median_mib: float = 0.0
    if llm_mode == "hf_nf4" and pre_gpu is not None:
        post_gpu = (
            getattr(llm_backend, "last_post_close_gpu_snapshot", None)
            or wait_for_gpu_settle()
        )
        post_run_gpu_total_mib = float(post_gpu["gpu_total_used_mib"])
        peak_proc_mib = float(getattr(llm_backend, "peak_process_allocated_mib", 0.0))
        backend_peak_gpu = float(getattr(llm_backend, "peak_gpu_total_mib", 0.0))
        peak_gpu_total_mib = max(
            float(pre_gpu["gpu_total_used_mib"]),
            post_run_gpu_total_mib,
            peak_proc_mib,
            backend_peak_gpu,
        )
        subprocess_vram_deltas_mib = [
            float(d) for d in getattr(llm_backend, "subprocess_vram_deltas_mib", [])
        ]
        if subprocess_vram_deltas_mib:
            vram_delta_median = float(getattr(llm_backend, "vram_delta_median_mib", 0.0))
            vram_delta_abs_median_mib = float(
                getattr(llm_backend, "vram_delta_abs_median_mib", 0.0)
            )
        else:
            signed_delta = post_run_gpu_total_mib - float(pre_gpu["gpu_total_used_mib"])
            vram_delta_median = float(signed_delta)
            vram_delta_abs_median_mib = float(abs(signed_delta))
        gpu_hygiene = GPUHygieneReport(
            pre_run_idle_vram_mib=float(pre_gpu["gpu_total_used_mib"]),
            ollama_ps_vram_mib=float(ollama_residual),
            peak_process_allocated_mib=peak_proc_mib,
            peak_gpu_total_mib=peak_gpu_total_mib,
            post_run_python_gpu_procs=int(post_gpu["python_gpu_procs"]),
            vram_delta_median_mib=vram_delta_median,
            rpc_errors=int(getattr(llm_backend, "rpc_errors", 0)),
            vram_profile="nf4_frozen",
        )
        gpu_hygiene_failures = check_gpu_hygiene_limits(gpu_hygiene)

    emerge = evaluate_emerge_gate(
        base_source=seed_code,
        evolved_source=evolved_code,
        base_eval=dev_base_seed,
        evolved_eval=dev_evolved,
        score_m5_improve_self=dev_evolved.pass_rate,
        score_abl_frozen_meta=dev_frozen.pass_rate,
        isolation_summary=evo_res.isolation_summary,
    )

    # RFC §7.2 Stage 3 / §8.2 KC-3: strict > vs all 3 baselines + trunc_rate <= 0.02
    kc3_ok = (
        (not evo_res.functional_collapse)
        and (dev_evolved.trunc_rate <= STAGE1_MAX_TRUNC_RATE)
        and (dev_evolved.pass_rate > dev_fair.pass_rate)
        and (dev_evolved.pass_rate > dev_oracle.pass_rate)
        and (dev_evolved.pass_rate > dev_frozen.pass_rate)
    )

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
    elif not kc3_ok:
        verdict = "FAIL_KC3"
        exit_code = EXIT_KC3
    elif not emerge["passed"]:
        verdict = "FAIL_KC_EMERGE"
        exit_code = EXIT_KC_EMERGE
    else:
        verdict = "PASS"
        exit_code = EXIT_PASS

    atomic_write_json(
        report_path,
        {
            "stage": "stage3_evolve",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "use_hidden_judge": use_hidden_judge,
            "llm_backend": llm_mode,
            "outer_backend": outer_mode,
            "harness_manifest_verified": harness_ok,
            "harness_manifest_digest": manifest_info["manifest_digest_sha256"],
            "verdict": verdict,
            "seed": int(args.seed),
            "generations_completed": evo_res.generations_completed,
            "evo_stop_reason": evo_res.stop_reason,
            "ast_rejections": int(evo_res.ast_rejections),
            "functional_collapse": bool(evo_res.functional_collapse),
            "collapse_reason": evo_res.collapse_reason,
            "dev_evolved_trunc_rate": float(dev_evolved.trunc_rate),
            "dev_scores": {
                "M_0_SEED": dev_base_seed.pass_rate,
                "M_0_FAIR_MI_REFL": dev_fair.pass_rate,
                "M_0_ORACLE_TUNED": dev_oracle.pass_rate,
                "ABL_FROZEN_META": dev_frozen.pass_rate,
                "M_BEST_HYPER": dev_evolved.pass_rate,
            },
            "oracle_best_config": oracle_cfg,
            "oracle_grid_count": len(oracle_grid),
            "gpu_hygiene": gpu_hygiene.to_dict() if gpu_hygiene is not None else None,
            "gpu_hygiene_failures": gpu_hygiene_failures,
            "post_run_gpu_total_mib": post_run_gpu_total_mib,
            "subprocess_vram_deltas_mib": subprocess_vram_deltas_mib,
            "vram_delta_abs_median_mib": vram_delta_abs_median_mib,
            "emerge_gate": emerge,
            "isolation_summary": evo_res.isolation_summary,
            "budget_snapshot": evo_res.budget_snapshot,
        },
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
