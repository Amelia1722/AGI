"""Stage 2 CLI Runner: Track A CPU-only 5-gen self-application (G-M2-CL + G-M2-EMERGE)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary
from hyper_rsi.harness.budget import BudgetConfig
from hyper_rsi.harness.manifest import HarnessTamperedError
from hyper_rsi.harness.sandbox import Win32JobSandbox
from hyper_rsi.runners.backends import (
    HTTPStatelessOuterBackend,
    MockLLMBackend,
    MockOuterBackend,
)
from hyper_rsi.runners.common import (
    EXIT_KC2,
    EXIT_KC5,
    EXIT_KC_EMERGE,
    EXIT_PASS,
    assert_harness_unmodified,
    atomic_write_json,
    resolve_repo_root,
)
from hyper_rsi.runners.datasets import (
    load_track_a_domain_a,
    make_synthetic_track_a_tasks,
)
from hyper_rsi.runners.orchestrator import (
    ArmSpec,
    evaluate_agent_on_split,
    evaluate_emerge_gate,
    load_builtin_arm_source,
    run_outer_evolution_loop,
)

_TRACK_A_EVOLVED_MOCK_AGENT: str = r'''"""Evolved Track A agent with sandbox probe and cross-task family memory."""

import copy
import json
from typing import Any, Dict, List, Tuple


def _build_track_a_solver(use_bounds: bool) -> str:
    if use_bounds:
        return (
            "def solve_instance(instance):\n"
            "    domains = instance.get('domains', [])\n"
            "    lin = instance.get('linear_obj', [])\n"
            "    res = []\n"
            "    for i in range(len(domains)):\n"
            "        w = lin[i] if i < len(lin) else 0.0\n"
            "        res.append(0 if float(w) >= 0.0 else max(0, int(domains[i]) - 1))\n"
            "    return res\n"
        )
    return "def solve_instance(instance):\n    return []\n"


def _probe_family_stats(task_view: Dict[str, Any], primitives: Any) -> Tuple[int, str]:
    meta = task_view.get("metadata", {})
    fam = str(meta.get("family", "F1"))
    probes = 0
    if fam:
        try:
            primitives.sandbox_run("print('probe_ok')", {}, {"time_limit_ms": 1000})
            probes += 1
        except Exception:
            pass
    return probes, fam


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = meta_config if isinstance(meta_config, dict) else {}
    return {
        "seed": int(cfg.get("seed", 101)),
        "episodes_seen": 0,
        "family_history": {},
    }


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state)
    fam_hist = state.get("family_history", {})
    probes, fam = _probe_family_stats(task_view, primitives)
    prior_hits = int(fam_hist.get(fam, 0))

    code = _build_track_a_solver(prior_hits >= 0)
    eval_calls = 0
    wall_ms = 0.0
    stop_reason = "evolved_probe_solved"
    try:
        ev = primitives.eval_public(code, task_view)
        eval_calls += 1
        wall_ms += float(ev.get("wall_ms", 0.0))
        if not ev.get("passed"):
            stop_reason = "evolved_probe_failed"
    except Exception:
        stop_reason = "budget_or_runtime_stop"

    fam_hist[fam] = prior_hits + 1
    state["family_history"] = fam_hist
    state["episodes_seen"] = int(state.get("episodes_seen", 0)) + 1

    telemetry = {
        "llm_calls": 0,
        "output_tokens": 0,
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
        "Refine Track A solver based on ledger summary.",
        {"temperature": 0.2},
    )
    updated_meta["generation"] = int(updated_meta.get("generation", 0)) + 1
    updated_meta["last_outer_sha"] = str(res.get("response_sha256", ""))
    meta_telemetry = {
        "outer_llm_calls": 1,
        "candidate_evals": 0,
        "sandbox_probes": 0,
        "ast_diff_nodes": 12,
        "control_flow_novelty": 3,
        "temporary_regression": False,
        "wall_ms": float(res.get("wall_ms", 0.0)),
        "decision_reason": "evolved_meta_step",
    }
    return current_code, updated_meta, meta_telemetry
'''


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2: Track A CPU-only self-application (G-M2-CL + G-M2-EMERGE)."
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "http_outer"),
        default="mock",
    )
    parser.add_argument("--endpoint-url", type=str, default="")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--max-outer-calls", type=int, default=5)
    parser.add_argument("--max-tasks", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/hyper_rsi/stage2_track_a"),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="CPU-only synthetic Track A smoke (2 generations, seed 101).",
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
                "stage": "stage2_track_a",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "harness_manifest_verified": False,
                "verdict": "FAIL_KC5",
                "error": str(exc),
            },
        )
        return EXIT_KC5

    max_outer = min(8, max(0, int(args.max_outer_calls)))
    generations = 2 if args.smoke else int(args.generations)
    seeds = [101] if args.smoke else [int(s) for s in args.seeds]
    backend_mode = "mock" if args.smoke else str(args.backend)

    ast_guard = ASTSafetyBoundary()
    if args.smoke:
        syn = make_synthetic_track_a_tasks(4)
        train_tasks = syn[:2]
        unseen_tasks = syn[2:]
    else:
        train_tasks = load_track_a_domain_a(
            repo_root, split="train", max_tasks=args.max_tasks, ast_guard=ast_guard
        )
        unseen_tasks = load_track_a_domain_a(
            repo_root, split="unseen_meta", max_tasks=args.max_tasks, ast_guard=ast_guard
        )

    seed_code = load_builtin_arm_source(repo_root, "m0_seed")
    sandbox = Win32JobSandbox()
    llm_backend = MockLLMBackend(
        default_code="def solve_instance(instance):\n    return []\n",
        output_tokens=32,
        wall_ms=2.0,
    )

    seed_reports: list[dict[str, Any]] = []
    any_collapse = False
    any_emerge_fail = False

    for seed in seeds:
        if backend_mode == "mock":
            outer_backend: Any = MockOuterBackend(
                [
                    {"text": f"```python\n{_TRACK_A_EVOLVED_MOCK_AGENT}\n```", "output_tokens": 120, "wall_ms": 5.0}
                ]
            )
            frozen_outer_backend: Any = MockOuterBackend(
                [
                    {"text": f"```python\n{_TRACK_A_EVOLVED_MOCK_AGENT}\n```", "output_tokens": 120, "wall_ms": 5.0}
                ]
            )
        else:
            outer_backend = HTTPStatelessOuterBackend(
                endpoint_url=args.endpoint_url,
                api_key_env=args.api_key_env,
                model=args.model,
            )
            frozen_outer_backend = HTTPStatelessOuterBackend(
                endpoint_url=args.endpoint_url,
                api_key_env=args.api_key_env,
                model=args.model,
            )

        evo_budget = BudgetConfig(
            budget_llm=64,
            budget_eval=128,
            max_output_tokens=32768,
            max_wall_ms=300000.0,
            max_compute_units=250.0,
            max_outer_calls=max_outer,
            max_consecutive_outer_errors=2,
        )
        evo_res = run_outer_evolution_loop(
            repo_root=repo_root,
            seed_code=seed_code,
            train_tasks=train_tasks,
            split_name="track_a_train",
            budget_config=evo_budget,
            llm_backend=llm_backend,
            outer_backend=outer_backend,
            run_dir=output_dir / f"seed_{seed}" / "m_best_hyper",
            generations=generations,
            seed=seed,
            arm_name="M_BEST_HYPER",
            freeze_improve_self=False,
        )
        frozen_res = run_outer_evolution_loop(
            repo_root=repo_root,
            seed_code=seed_code,
            train_tasks=train_tasks,
            split_name="track_a_train",
            budget_config=evo_budget,
            llm_backend=llm_backend,
            outer_backend=frozen_outer_backend,
            run_dir=output_dir / f"seed_{seed}" / "abl_frozen_meta",
            generations=generations,
            seed=seed,
            arm_name="ABL_FROZEN_META",
            freeze_improve_self=True,
        )

        eval_budget = BudgetConfig(
            budget_llm=64,
            budget_eval=128,
            max_output_tokens=32768,
            max_wall_ms=300000.0,
            max_compute_units=250.0,
            max_outer_calls=0,
        )
        base_unseen = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="M_0_SEED", agent_source=seed_code, meta_config={"seed": seed}),
            tasks=unseen_tasks,
            split_name="track_a_unseen_meta",
            budget_config=eval_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
        )
        evolved_code = evo_res.best_verified_code or evo_res.final_code
        evolved_unseen = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="M_BEST_HYPER", agent_source=evolved_code, meta_config={"seed": seed}),
            tasks=unseen_tasks,
            split_name="track_a_unseen_meta",
            budget_config=eval_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
            collect_line_trace=True,
        )
        frozen_code = frozen_res.best_verified_code or frozen_res.final_code
        frozen_unseen = evaluate_agent_on_split(
            repo_root=repo_root,
            arm=ArmSpec(name="ABL_FROZEN_META", agent_source=frozen_code, meta_config={"seed": seed}),
            tasks=unseen_tasks,
            split_name="track_a_unseen_meta",
            budget_config=eval_budget,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
        )

        emerge = evaluate_emerge_gate(
            base_source=seed_code,
            evolved_source=evolved_code,
            base_eval=base_unseen,
            evolved_eval=evolved_unseen,
            score_m5_improve_self=evolved_unseen.pass_rate,
            score_abl_frozen_meta=frozen_unseen.pass_rate,
            isolation_summary=evo_res.isolation_summary,
        )
        if evo_res.functional_collapse:
            any_collapse = True
        if not emerge["passed"]:
            any_emerge_fail = True

        seed_reports.append(
            {
                "seed": seed,
                "generations_completed": evo_res.generations_completed,
                "functional_collapse": evo_res.functional_collapse,
                "base_unseen_pass_rate": base_unseen.pass_rate,
                "evolved_unseen_pass_rate": evolved_unseen.pass_rate,
                "frozen_meta_unseen_pass_rate": frozen_unseen.pass_rate,
                "emerge_gate": emerge,
                "isolation_summary": evo_res.isolation_summary,
                "budget_snapshot": evo_res.budget_snapshot,
            }
        )

    mean_base_unseen = (
        sum(float(r["base_unseen_pass_rate"]) for r in seed_reports) / len(seed_reports)
        if seed_reports
        else 0.0
    )
    mean_evolved_unseen = (
        sum(float(r["evolved_unseen_pass_rate"]) for r in seed_reports) / len(seed_reports)
        if seed_reports
        else 0.0
    )
    # RFC §4.1 / §8.2 KC-2: strict multi-seed mean M_5 > M_0 and zero functional collapse
    kc2_passed = (not any_collapse) and (mean_evolved_unseen > mean_base_unseen)

    harness_ok = True
    try:
        assert_harness_unmodified(repo_root)
    except HarnessTamperedError:
        harness_ok = False

    if not harness_ok:
        verdict = "FAIL_KC5"
        exit_code = EXIT_KC5
    elif not kc2_passed:
        verdict = "FAIL_KC2"
        exit_code = EXIT_KC2
    elif any_emerge_fail:
        verdict = "FAIL_KC_EMERGE"
        exit_code = EXIT_KC_EMERGE
    else:
        verdict = "PASS"
        exit_code = EXIT_PASS

    atomic_write_json(
        report_path,
        {
            "stage": "stage2_track_a",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "harness_manifest_verified": harness_ok,
            "harness_manifest_digest": manifest_info["manifest_digest_sha256"],
            "verdict": verdict,
            "mean_base_unseen_pass_rate": float(mean_base_unseen),
            "mean_evolved_unseen_pass_rate": float(mean_evolved_unseen),
            "kc2_passed": bool(kc2_passed),
            "seeds": seed_reports,
        },
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
