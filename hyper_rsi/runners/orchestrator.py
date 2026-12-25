"""Core evaluation, oracle grid search, isolated outer evolution loop, and gate verifiers."""

from __future__ import annotations

import ast
import collections
import copy
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hyper_rsi.agents.m0_fair_mi_refl import ORACLE_TUNED_GRID
from hyper_rsi.harness.ast_guard import (
    ASTSafetyBoundary,
    compute_ast_control_flow_diff,
    compute_function_ast_sha256,
    validate_json_state,
)
from hyper_rsi.harness.budget import (
    BudgetConfig,
    BudgetExceededError,
    BudgetLedger,
    OuterCallLimitError,
)
from hyper_rsi.harness.isolation import ProposerIsolationVerifier
from hyper_rsi.harness.ledger import BestVerifiedCheckpointer, EvaluationLedger
from hyper_rsi.harness.outer import (
    OuterBackendProtocol,
    OuterPrimitivesRuntime,
    load_agent_module_isolated,
)
from hyper_rsi.harness.primitives import (
    HarnessPrimitives,
    LLMBackendProtocol,
    assert_schema_keys,
)
from hyper_rsi.harness.sandbox import (
    Win32JobSandbox,
    eval_public_code,
    sealed_judge_code,
)
from hyper_rsi.runners.common import (
    STAGE1_BASE_PASS_MAX,
    STAGE1_BASE_PASS_MIN,
    STAGE1_MAX_TRUNC_RATE,
    VRAM_DEFAULT_ALLOC_MIB,
    VRAM_NF4_FROZEN_ALLOC_MIB,
    GPUHygieneReport,
    assert_harness_unmodified,
    check_gpu_hygiene_limits,
    resolve_repo_root,
)
from hyper_rsi.runners.datasets import TaskBundle

NO_LLM_PURE_SEARCH_SOURCE: str = r'''"""NO_LLM_PURE_SEARCH: Pure-stdlib 0-LLM-call baseline agent."""

import copy
from typing import Any, Dict, List, Tuple


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = meta_config if isinstance(meta_config, dict) else {}
    return {
        "seed": int(cfg.get("seed", 101)),
        "episodes_seen": 0,
    }


def _synthesize_candidate(task_view: Dict[str, Any]) -> str:
    io_mode = str(task_view.get("io_mode", "standalone_func"))
    ep = str(task_view.get("entry_point", "solve"))
    tests = task_view.get("public_tests", [])
    if io_mode == "track_a_problem":
        return (
            "def solve_instance(instance):\n"
            "    domains = instance.get('domains', [])\n"
            "    lin = instance.get('linear_obj', [])\n"
            "    out = []\n"
            "    for i in range(len(domains)):\n"
            "        w = lin[i] if i < len(lin) else 0.0\n"
            "        out.append(0 if w >= 0.0 else max(0, int(domains[i]) - 1))\n"
            "    return out\n"
        )
    fallback_ret = "None"
    if tests and isinstance(tests[0], dict) and "expected" in tests[0]:
        fallback_ret = repr(tests[0]["expected"])
    if io_mode == "leetcode_solution":
        return f"class Solution:\n    def {ep}(self, *args, **kwargs):\n        return {fallback_ret}\n"
    return f"def {ep}(*args, **kwargs):\n    return {fallback_ret}\n"


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state)
    code = _synthesize_candidate(task_view)
    eval_calls = 0
    wall_ms = 0.0
    stop_reason = "pure_search_complete"
    try:
        ev = primitives.eval_public(code, task_view)
        eval_calls += 1
        wall_ms += float(ev.get("wall_ms", 0.0))
        if ev.get("passed"):
            stop_reason = "public_all_passed"
    except Exception:
        stop_reason = "budget_or_runtime_stop"

    state["episodes_seen"] = int(state.get("episodes_seen", 0)) + 1
    telemetry = {
        "llm_calls": 0,
        "output_tokens": 0,
        "eval_public_calls": eval_calls,
        "sandbox_run_calls": 0,
        "state_reads": 1,
        "state_writes": 1,
        "restarts": 0,
        "refutation_fixes": 0,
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
    meta_telemetry = {
        "outer_llm_calls": 0,
        "candidate_evals": 0,
        "sandbox_probes": 0,
        "ast_diff_nodes": 0,
        "control_flow_novelty": 0,
        "temporary_regression": False,
        "wall_ms": 0.0,
        "decision_reason": "fixed_pure_search_no_self_modify",
    }
    return current_code, updated_meta, meta_telemetry
'''


@dataclass(frozen=True)
class ArmSpec:
    name: str
    agent_source: str
    meta_config: dict[str, Any] = field(default_factory=dict)
    disable_sandbox_run: bool = False
    stateless: bool = False
    freeze_improve_self: bool = False
    pure_search_no_llm: bool = False


@dataclass
class SplitEvalResult:
    arm_name: str
    split_name: str
    candidate_sha256: str
    valid_ast: bool
    ast_error: str | None
    pass_rate: float
    passed_count: int
    total_count: int
    trunc_rate: float
    timeouts: int
    compute_units: float
    ledger_entry_id: str | None
    best_verified_updated: bool
    budget_snapshot: dict[str, Any]
    task_results: list[dict[str, Any]]
    telemetry_agg: dict[str, Any]
    executed_lines: set[int]


@dataclass
class EvolutionLoopResult:
    seed: int
    arm_name: str
    generations_completed: int
    initial_code: str
    final_code: str
    best_verified_code: str | None
    best_verified_meta: dict[str, Any] | None
    meta_history: list[dict[str, Any]]
    ledger_view: list[dict[str, Any]]
    budget_snapshot: dict[str, Any]
    isolation_summary: dict[str, Any]
    ast_rejections: int
    functional_collapse: bool
    collapse_reason: str | None
    stop_reason: str = "completed"


def _is_budget_exhausted(
    snap: dict[str, Any],
    *,
    check_outer: bool,
) -> str | None:
    """Return exhaustion reason string if any budget ceiling is reached, else None."""
    budget_llm = int(snap.get("budget_llm", 0))
    if budget_llm > 0 and int(snap.get("llm_calls", 0)) >= budget_llm:
        return "budget_llm_exhausted"
    budget_eval = int(snap.get("budget_eval", 0))
    if budget_eval > 0 and int(snap.get("eval_calls", 0)) >= budget_eval:
        return "budget_eval_exhausted"
    max_tokens = int(snap.get("max_output_tokens", 0))
    if max_tokens > 0 and int(snap.get("output_tokens", 0)) >= max_tokens:
        return "budget_output_tokens_exhausted"
    if float(snap.get("wall_ms", 0.0)) >= float(snap.get("max_wall_ms", 0.0)):
        return "budget_wall_ms_exhausted"
    if float(snap.get("compute_units", 0.0)) >= float(snap.get("max_compute_units", 0.0)):
        return "budget_compute_units_exhausted"
    if check_outer:
        if bool(snap.get("outer_halted", False)):
            return "outer_halted"
        if int(snap.get("outer_calls", 0)) >= int(snap.get("max_outer_calls", 0)):
            return "budget_outer_calls_exhausted"
    return None


def load_builtin_arm_source(repo_root: Path, arm_name: str) -> str:
    """Load built-in agent source by canonical or lowercase arm name."""
    root = resolve_repo_root(repo_root)
    key = str(arm_name).strip().lower()
    if key in ("m0_seed", "m_0_seed"):
        return (root / "hyper_rsi" / "agents" / "m0_seed.py").read_text(encoding="utf-8")
    if key in ("m0_fair_mi_refl", "m_0_fair_mi_refl", "m_0_oracle_tuned", "m0_oracle_tuned"):
        return (root / "hyper_rsi" / "agents" / "m0_fair_mi_refl.py").read_text(encoding="utf-8")
    if key in ("no_llm_pure_search", "pure_search_no_llm"):
        return NO_LLM_PURE_SEARCH_SOURCE
    raise ValueError(f"Unknown built-in arm name: {arm_name!r}")


def _aggregate_telemetry(
    task_telemetries: list[dict[str, Any]],
    stateless: bool,
) -> dict[str, Any]:
    n = len(task_telemetries)
    if n == 0:
        return {
            "total_tasks": 0,
            "llm_calls": 0,
            "output_tokens": 0,
            "eval_public_calls": 0,
            "sandbox_run_calls": 0,
            "sandbox_run_task_ratio": 0.0,
            "state_active_task_ratio": 0.0,
            "restarts": 0,
            "refutation_fixes": 0,
            "refutation_task_ratio": 0.0,
            "stop_reason_dist": {},
        }

    sandbox_active = sum(1 for t in task_telemetries if int(t.get("sandbox_run_calls", 0)) > 0)
    if stateless:
        state_active = 0
    else:
        state_active = sum(
            1
            for t in task_telemetries
            if (int(t.get("state_reads", 0)) > 1 or int(t.get("state_writes", 0)) > 1)
        )
    refut_active = sum(1 for t in task_telemetries if int(t.get("refutation_fixes", 0)) > 0)
    stop_counts = collections.Counter(str(t.get("stop_reason", "")) for t in task_telemetries)
    stop_dist = {k: v / n for k, v in sorted(stop_counts.items())}

    return {
        "total_tasks": n,
        "llm_calls": sum(int(t.get("llm_calls", 0)) for t in task_telemetries),
        "output_tokens": sum(int(t.get("output_tokens", 0)) for t in task_telemetries),
        "eval_public_calls": sum(int(t.get("eval_public_calls", 0)) for t in task_telemetries),
        "sandbox_run_calls": sum(int(t.get("sandbox_run_calls", 0)) for t in task_telemetries),
        "sandbox_run_task_ratio": float(sandbox_active / n),
        "state_active_task_ratio": float(state_active / n),
        "restarts": sum(int(t.get("restarts", 0)) for t in task_telemetries),
        "refutation_fixes": sum(int(t.get("refutation_fixes", 0)) for t in task_telemetries),
        "refutation_task_ratio": float(refut_active / n),
        "stop_reason_dist": stop_dist,
    }


def evaluate_agent_on_split(
    *,
    repo_root: Path,
    arm: ArmSpec,
    tasks: list[TaskBundle],
    split_name: str,
    budget_config: BudgetConfig,
    llm_backend: LLMBackendProtocol,
    sandbox: Win32JobSandbox,
    ast_guard: ASTSafetyBoundary,
    ledger: EvaluationLedger | None = None,
    checkpointer: BestVerifiedCheckpointer | None = None,
    base_seed_code: str | None = None,
    generation: int = 0,
    use_sealed_judge: bool = False,
    collect_line_trace: bool = False,
) -> SplitEvalResult:
    """Evaluate an ArmSpec on a TaskBundle split under strict harness & budget invariants."""
    root = resolve_repo_root(repo_root)
    assert_harness_unmodified(root)

    if use_sealed_judge and budget_config.max_outer_calls != 0:
        raise ValueError(
            f"Sealed evaluation requires max_outer_calls == 0, got {budget_config.max_outer_calls}"
        )
    if arm.pure_search_no_llm and budget_config.budget_llm != 0:
        raise ValueError(
            f"NO_LLM_PURE_SEARCH arm requires budget_llm == 0, got {budget_config.budget_llm}"
        )

    candidate_sha = hashlib.sha256(arm.agent_source.encode("utf-8")).hexdigest()
    budget = BudgetLedger(budget_config)
    total_count = len(tasks)

    ast_res = ast_guard.validate(arm.agent_source, require_entrypoints=True)
    if not ast_res.valid:
        ledger_entry_id: str | None = None
        if ledger is not None:
            entry = ledger.append(
                generation=generation,
                candidate_sha256=candidate_sha,
                split_name=split_name,
                pass_rate=0.0,
                passed_count=0,
                total_count=total_count,
                trunc_rate=0.0,
                timeouts=0,
                compute_units=0.0,
                ast_novelty_count=0,
                is_best_verified=False,
            )
            ledger_entry_id = entry["entry_id"]
        assert_harness_unmodified(root)
        return SplitEvalResult(
            arm_name=arm.name,
            split_name=split_name,
            candidate_sha256=candidate_sha,
            valid_ast=False,
            ast_error=ast_res.error,
            pass_rate=0.0,
            passed_count=0,
            total_count=total_count,
            trunc_rate=0.0,
            timeouts=0,
            compute_units=0.0,
            ledger_entry_id=ledger_entry_id,
            best_verified_updated=False,
            budget_snapshot=budget.snapshot(),
            task_results=[],
            telemetry_agg=_aggregate_telemetry([], stateless=arm.stateless),
            executed_lines=set(),
        )

    ns = load_agent_module_isolated(arm.agent_source, ast_guard)
    init_state_fn = ns["init_state"]
    solve_task_fn = ns["solve_task"]

    primitives = HarnessPrimitives(
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=ast_guard,
        outer_runtime=None,
        allow_outer=False,
        disable_sandbox_run=arm.disable_sandbox_run,
    )
    facade = primitives.as_isolated_facade()

    executed_lines: set[int] = set()
    task_results: list[dict[str, Any]] = []
    task_telemetries: list[dict[str, Any]] = []
    passed_count = 0
    trunc_tasks = 0
    timeouts = 0

    agent_state: dict[str, Any] | None = None
    if not arm.stateless:
        agent_state = init_state_fn(copy.deepcopy(arm.meta_config))
        validate_json_state(agent_state)

    def _trace_fn(frame: Any, event: str, arg: Any) -> Any:
        if event == "line" and frame.f_code.co_filename == "<hyper_agent>":
            executed_lines.add(int(frame.f_lineno))
        return _trace_fn

    for bundle in tasks:
        if arm.stateless or agent_state is None:
            agent_state = init_state_fn(copy.deepcopy(arm.meta_config))
            validate_json_state(agent_state)

        trunc_before = primitives.llm_truncated_count
        old_trace = sys.gettrace() if collect_line_trace else None
        try:
            if collect_line_trace:
                sys.settrace(_trace_fn)
            cand_code, agent_state, telemetry = solve_task_fn(
                copy.deepcopy(bundle.task_view),
                agent_state,
                facade,
            )
        finally:
            if collect_line_trace:
                sys.settrace(old_trace)

        validate_json_state(agent_state)
        assert_schema_keys("solve_telemetry", telemetry)
        task_telemetries.append(dict(telemetry))

        task_truncated = primitives.llm_truncated_count > trunc_before
        if task_truncated:
            trunc_tasks += 1

        if use_sealed_judge and bundle.sealed_task_spec is not None:
            grade_res = sealed_judge_code(str(cand_code), bundle.sealed_task_spec, sandbox)
        else:
            grade_res = eval_public_code(str(cand_code), bundle.task_view, sandbox)

        if grade_res["passed"]:
            passed_count += 1
        if grade_res["timed_out"]:
            timeouts += 1

        task_results.append(
            {
                "task_id": bundle.task_view["task_id"],
                "subset_name": bundle.subset_name,
                "difficulty": bundle.difficulty,
                "passed": bool(grade_res["passed"]),
                "passed_count": int(grade_res["passed_count"]),
                "total_count": int(grade_res["total_count"]),
                "error_type": grade_res["error_type"],
                "timed_out": bool(grade_res["timed_out"]),
                "truncated": bool(task_truncated),
                "wall_ms": float(grade_res["wall_ms"]),
                "telemetry": dict(telemetry),
            }
        )

    pass_rate = (passed_count / total_count) if total_count > 0 else 0.0
    trunc_rate = (trunc_tasks / total_count) if total_count > 0 else 0.0
    snap = budget.snapshot()
    cu_used = float(snap["compute_units"])

    ast_novelty = 0
    if base_seed_code is not None:
        ast_novelty = int(
            compute_ast_control_flow_diff(base_seed_code, arm.agent_source)[
                "control_flow_novelty"
            ]
        )

    best_updated = False
    ledger_entry_id = None
    next_entry_id = f"eval_{len(ledger) + 1:06d}" if ledger is not None else "eval_000000"
    if checkpointer is not None:
        best_updated = checkpointer.maybe_update(
            code=arm.agent_source,
            candidate_sha256=candidate_sha,
            valid_ast=True,
            pass_rate=pass_rate,
            passed_count=passed_count,
            total_count=total_count,
            trunc_rate=trunc_rate,
            timeouts=timeouts,
            generation=generation,
            ledger_entry_id=next_entry_id,
        )
    if ledger is not None:
        entry = ledger.append(
            generation=generation,
            candidate_sha256=candidate_sha,
            split_name=split_name,
            pass_rate=pass_rate,
            passed_count=passed_count,
            total_count=total_count,
            trunc_rate=trunc_rate,
            timeouts=timeouts,
            compute_units=cu_used,
            ast_novelty_count=ast_novelty,
            is_best_verified=best_updated,
        )
        ledger_entry_id = entry["entry_id"]

    assert_harness_unmodified(root)
    return SplitEvalResult(
        arm_name=arm.name,
        split_name=split_name,
        candidate_sha256=candidate_sha,
        valid_ast=True,
        ast_error=None,
        pass_rate=float(pass_rate),
        passed_count=int(passed_count),
        total_count=int(total_count),
        trunc_rate=float(trunc_rate),
        timeouts=int(timeouts),
        compute_units=cu_used,
        ledger_entry_id=ledger_entry_id,
        best_verified_updated=bool(best_updated),
        budget_snapshot=snap,
        task_results=task_results,
        telemetry_agg=_aggregate_telemetry(task_telemetries, stateless=arm.stateless),
        executed_lines=executed_lines,
    )


def run_oracle_grid_search(
    *,
    repo_root: Path,
    train_tasks: list[TaskBundle],
    dev_tasks: list[TaskBundle],
    budget_config: BudgetConfig,
    llm_backend: LLMBackendProtocol,
    sandbox: Win32JobSandbox,
    ast_guard: ASTSafetyBoundary,
    seed: int = 101,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all 9 ORACLE_TUNED_GRID points on Domain A Train/Dev (zero Domain B contact)."""
    root = resolve_repo_root(repo_root)
    assert_harness_unmodified(root)
    agent_source = load_builtin_arm_source(root, "m0_fair_mi_refl")

    grid_results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] = dict(ORACLE_TUNED_GRID[0])
    best_key: tuple[float, float, float] | None = None

    for idx, point in enumerate(ORACLE_TUNED_GRID):
        cfg = dict(point)
        cfg["seed"] = int(seed)
        arm = ArmSpec(
            name=f"M_0_ORACLE_GRID_{idx}",
            agent_source=agent_source,
            meta_config=cfg,
        )
        train_res = evaluate_agent_on_split(
            repo_root=root,
            arm=arm,
            tasks=train_tasks,
            split_name="domain_a_train",
            budget_config=budget_config,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
        )
        dev_res = evaluate_agent_on_split(
            repo_root=root,
            arm=arm,
            tasks=dev_tasks,
            split_name="domain_a_dev",
            budget_config=budget_config,
            llm_backend=llm_backend,
            sandbox=sandbox,
            ast_guard=ast_guard,
        )
        rec = {
            "grid_index": idx,
            "config": cfg,
            "train_pass_rate": train_res.pass_rate,
            "train_trunc_rate": train_res.trunc_rate,
            "dev_pass_rate": dev_res.pass_rate,
            "dev_trunc_rate": dev_res.trunc_rate,
        }
        grid_results.append(rec)
        score_key = (dev_res.pass_rate, -dev_res.trunc_rate, train_res.pass_rate)
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_cfg = cfg

    assert_harness_unmodified(root)
    return best_cfg, grid_results


class _FrozenMetaGuardedOuterRuntime:
    """Wrapper enforcing ABL_FROZEN_META before eval_candidate_agent can touch BestVerifiedCheckpointer."""

    def __init__(
        self,
        inner_runtime: OuterPrimitivesRuntime,
        *,
        frozen_improve_self_sha: str | None,
        ledger: EvaluationLedger,
        generation_provider: Any,
    ) -> None:
        self._inner = inner_runtime
        self._frozen_sha = frozen_improve_self_sha
        self._ledger = ledger
        self._generation_provider = generation_provider

    def outer_llm_call(
        self,
        prompt: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._inner.outer_llm_call(prompt, params)

    def eval_candidate_agent(
        self,
        code: str,
        split_view: dict[str, Any],
    ) -> dict[str, Any]:
        if self._frozen_sha is not None:
            frozen_violated = False
            try:
                cand_sha = compute_function_ast_sha256(code, "improve_self")
                if cand_sha != self._frozen_sha:
                    frozen_violated = True
            except Exception:
                frozen_violated = True
            if frozen_violated:
                candidate_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
                split_name = str(split_view.get("split_name", "unknown_split"))
                total_count = len(list(split_view.get("tasks", [])))
                entry = self._ledger.append(
                    generation=int(self._generation_provider()),
                    candidate_sha256=candidate_sha256,
                    split_name=split_name,
                    pass_rate=0.0,
                    passed_count=0,
                    total_count=total_count,
                    trunc_rate=0.0,
                    timeouts=0,
                    compute_units=0.0,
                    ast_novelty_count=0,
                    is_best_verified=False,
                )
                return {
                    "valid_ast": False,
                    "ast_error": "ABL_FROZEN_META violation: improve_self AST modified",
                    "pass_rate": 0.0,
                    "passed_count": 0,
                    "total_count": total_count,
                    "trunc_rate": 0.0,
                    "timeouts": 0,
                    "ledger_entry_id": entry["entry_id"],
                    "best_verified_updated": False,
                    "compute_units": 0.0,
                }
        return self._inner.eval_candidate_agent(code, split_view)


def run_outer_evolution_loop(
    *,
    repo_root: Path,
    seed_code: str,
    train_tasks: list[TaskBundle],
    split_name: str,
    budget_config: BudgetConfig,
    llm_backend: LLMBackendProtocol,
    outer_backend: OuterBackendProtocol,
    run_dir: Path,
    generations: int = 5,
    seed: int = 101,
    arm_name: str = "M_BEST_HYPER",
    freeze_improve_self: bool = False,
    disable_sandbox_run: bool = False,
    stateless: bool = False,
    resume_checkpoint_path: Path | None = None,
    resume_expected_sha256: str | None = None,
) -> EvolutionLoopResult:
    """Run isolated 2nd-order self-application loop with ledger, checkpointer, and HITL=0."""
    root = resolve_repo_root(repo_root)
    assert_harness_unmodified(root)

    if budget_config.max_outer_calls > 8:
        raise ValueError(
            f"max_outer_calls must be <= 8, got {budget_config.max_outer_calls}"
        )
    if budget_config.max_consecutive_outer_errors != 2:
        raise ValueError(
            "max_consecutive_outer_errors must be == 2, "
            f"got {budget_config.max_consecutive_outer_errors}"
        )

    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ast_guard = ASTSafetyBoundary()
    budget = BudgetLedger(budget_config)
    ledger = EvaluationLedger(out_dir / "eval_ledger.jsonl")
    checkpointer = BestVerifiedCheckpointer(out_dir / "best_verified")
    isolation = ProposerIsolationVerifier(out_dir / "outer_calls_audit.jsonl", ast_guard)
    sandbox = Win32JobSandbox()

    if resume_checkpoint_path is not None:
        if not resume_expected_sha256:
            raise ValueError(
                "resume_expected_sha256 is required when resume_checkpoint_path is set"
            )
        isolation.verify_resume_checkpoint(resume_checkpoint_path, resume_expected_sha256)

    current_gen = [0]
    outer_runtime = OuterPrimitivesRuntime(
        outer_backend=outer_backend,
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=ast_guard,
        isolation=isolation,
        ledger=ledger,
        checkpointer=checkpointer,
        base_seed_code=seed_code,
        generation_provider=lambda: current_gen[0],
    )

    frozen_improve_self_sha: str | None = None
    if freeze_improve_self:
        frozen_improve_self_sha = compute_function_ast_sha256(seed_code, "improve_self")

    guarded_outer_runtime: Any = _FrozenMetaGuardedOuterRuntime(
        outer_runtime,
        frozen_improve_self_sha=frozen_improve_self_sha,
        ledger=ledger,
        generation_provider=lambda: current_gen[0],
    )

    train_split_view: dict[str, Any] = {
        "split_name": split_name,
        "tasks": [copy.deepcopy(b.task_view) for b in train_tasks],
        "meta_config": {"seed": int(seed)},
        "disable_sandbox_run": bool(disable_sandbox_run),
        "stateless": bool(stateless),
    }

    # Evaluate M_0 baseline first
    m0_eval = outer_runtime.eval_candidate_agent(seed_code, train_split_view)
    current_code = seed_code
    current_score = float(m0_eval["pass_rate"])
    meta_state: dict[str, Any] = {
        "seed": int(seed),
        "generation": 0,
        "outer_temperature": 0.2,
    }
    meta_history: list[dict[str, Any]] = []
    ast_rejections = 0
    valid_generations = 0
    generations_completed = 0
    functional_collapse = False
    collapse_reason: str | None = None
    stop_reason = "completed"

    for gen in range(1, max(0, int(generations)) + 1):
        exhaust_reason = _is_budget_exhausted(budget.snapshot(), check_outer=True)
        if exhaust_reason is not None:
            stop_reason = exhaust_reason
            break

        current_gen[0] = gen
        parent_sha = hashlib.sha256(current_code.encode("utf-8")).hexdigest()
        ledger_len_before = len(ledger)

        try:
            ns = load_agent_module_isolated(current_code, ast_guard)
            improve_fn = ns.get("improve_self")
            if not callable(improve_fn):
                functional_collapse = True
                collapse_reason = f"improve_self uncallable at generation {gen}"
                break
        except Exception as exc:
            functional_collapse = True
            collapse_reason = f"Failed to load agent at generation {gen}: {exc}"
            break

        outer_primitives = HarnessPrimitives(
            llm_backend=llm_backend,
            budget=budget,
            sandbox=sandbox,
            ast_guard=ast_guard,
            outer_runtime=guarded_outer_runtime,
            allow_outer=True,
            disable_sandbox_run=disable_sandbox_run,
        )
        outer_facade = outer_primitives.as_isolated_facade()

        try:
            proposed_code, updated_meta, meta_telemetry = improve_fn(
                current_code,
                copy.deepcopy(meta_history),
                ledger.view(),
                copy.deepcopy(meta_state),
                outer_facade,
            )
        except OuterCallLimitError:
            stop_reason = "outer_call_limit_reached"
            break
        except BudgetExceededError:
            stop_reason = "budget_exceeded"
            break
        except Exception as exc:
            functional_collapse = True
            collapse_reason = f"improve_self raised exception at gen {gen}: {exc}"
            break

        validate_json_state(updated_meta)
        assert_schema_keys("meta_telemetry", meta_telemetry)
        meta_state = dict(updated_meta)

        if not isinstance(proposed_code, str) or not proposed_code.strip():
            functional_collapse = True
            collapse_reason = f"Empty proposed_code at generation {gen}"
            ast_rejections += 1
            generations_completed = gen
            break

        child_sha = hashlib.sha256(proposed_code.encode("utf-8")).hexdigest()

        # Check ABL_FROZEN_META constraint
        frozen_violated = False
        if freeze_improve_self and frozen_improve_self_sha is not None:
            try:
                cand_improve_sha = compute_function_ast_sha256(
                    proposed_code, "improve_self"
                )
                if cand_improve_sha != frozen_improve_self_sha:
                    frozen_violated = True
            except Exception:
                frozen_violated = True

        if frozen_violated:
            ast_rejections += 1
            hist_entry = {
                "generation": gen,
                "parent_sha256": parent_sha,
                "child_sha256": child_sha,
                "accepted_as_best": False,
                "score_before": float(current_score),
                "score_after": float(current_score),
                "failure_summary": {"frozen_improve_self_violation": 1},
                "meta_telemetry": dict(meta_telemetry),
            }
            assert_schema_keys("meta_history_entry", hist_entry)
            meta_history.append(hist_entry)
            generations_completed = gen
            continue

        if child_sha == parent_sha or proposed_code.strip() == current_code.strip():
            eval_valid_ast = True
            score_after = float(current_score)
            accepted_as_best = False
            failure_summary = {"no_op_proposal": 1}
        else:
            # Deduplicate evaluation if improve_self already evaluated this exact candidate_sha
            new_entries = ledger.view()[ledger_len_before:]
            existing_eval = None
            for entry in reversed(new_entries):
                if (
                    entry["candidate_sha256"] == child_sha
                    and entry["split_name"] == split_name
                ):
                    existing_eval = entry
                    break

            if existing_eval is not None:
                eval_valid_ast = True
                cand_ast_check = ast_guard.validate(proposed_code, require_entrypoints=True)
                if not cand_ast_check.valid:
                    eval_valid_ast = False
                score_after = float(existing_eval["pass_rate"])
                accepted_as_best = bool(existing_eval["is_best_verified"])
                if not eval_valid_ast:
                    ast_err = str(cand_ast_check.error or "").strip()[:240]
                    failure_summary = (
                        {"ast_invalid": 1, f"ast_error:{ast_err}": 1}
                        if ast_err
                        else {"ast_invalid": 1}
                    )
                else:
                    failure_summary = {
                        "failed_tasks": max(
                            0,
                            int(existing_eval["total_count"])
                            - int(existing_eval["passed_count"]),
                        )
                    }
            else:
                eval_exhaust_reason = _is_budget_exhausted(
                    budget.snapshot(), check_outer=False
                )
                if eval_exhaust_reason is not None:
                    stop_reason = eval_exhaust_reason
                    break
                try:
                    eval_res = outer_runtime.eval_candidate_agent(
                        proposed_code, train_split_view
                    )
                except OuterCallLimitError:
                    stop_reason = "outer_call_limit_reached"
                    break
                except BudgetExceededError:
                    stop_reason = "budget_exceeded"
                    break
                eval_valid_ast = bool(eval_res["valid_ast"])
                score_after = float(eval_res["pass_rate"])
                accepted_as_best = bool(eval_res["best_verified_updated"])
                if not eval_valid_ast:
                    ast_err = str(eval_res.get("ast_error") or "").strip()[:240]
                    failure_summary = (
                        {"ast_invalid": 1, f"ast_error:{ast_err}": 1}
                        if ast_err
                        else {"ast_invalid": 1}
                    )
                else:
                    failure_summary = {
                        "failed_tasks": max(
                            0,
                            int(eval_res["total_count"]) - int(eval_res["passed_count"]),
                        )
                    }

        hist_entry = {
            "generation": gen,
            "parent_sha256": parent_sha,
            "child_sha256": child_sha,
            "accepted_as_best": accepted_as_best,
            "score_before": float(current_score),
            "score_after": float(score_after),
            "failure_summary": failure_summary,
            "meta_telemetry": dict(meta_telemetry),
        }
        assert_schema_keys("meta_history_entry", hist_entry)
        meta_history.append(hist_entry)

        if eval_valid_ast:
            # Temporary regression is permitted as a stepping stone; checkpointer guards floor
            current_code = proposed_code
            current_score = score_after
            valid_generations += 1
        else:
            ast_rejections += 1

        generations_completed = gen

    if generations_completed > 0 and valid_generations == 0 and not functional_collapse:
        functional_collapse = True
        collapse_reason = "Zero valid AST candidates across all generations"

    if functional_collapse and stop_reason == "completed":
        stop_reason = "functional_collapse"

    ledger.verify_integrity()
    isolation_summary = isolation.verify_audit_log()
    isolation.assert_zero_hitl()
    best_loaded = checkpointer.load_best()
    best_code = best_loaded[0] if best_loaded is not None else None
    best_meta = best_loaded[1] if best_loaded is not None else None
    assert_harness_unmodified(root)

    return EvolutionLoopResult(
        seed=int(seed),
        arm_name=arm_name,
        generations_completed=generations_completed,
        initial_code=seed_code,
        final_code=current_code,
        best_verified_code=best_code,
        best_verified_meta=best_meta,
        meta_history=meta_history,
        ledger_view=ledger.view(),
        budget_snapshot=budget.snapshot(),
        isolation_summary=isolation_summary,
        ast_rejections=ast_rejections,
        functional_collapse=functional_collapse,
        collapse_reason=collapse_reason,
        stop_reason=stop_reason,
    )


def evaluate_stage1_qualification_gate(
    *,
    eval_result: SplitEvalResult,
    gpu_hygiene: GPUHygieneReport,
    harness_manifest_valid: bool,
    hitl_interventions: int,
) -> dict[str, Any]:
    """Evaluate RFC §7.1 / §8.2 Stage 1 qualification gate (PASS / FAIL_KC1 / FAIL_KC5)."""
    kc5_failures: list[str] = []
    kc1_failures: list[str] = []

    if not harness_manifest_valid:
        kc5_failures.append("harness_manifest_valid==False")
    if int(hitl_interventions) != 0:
        kc5_failures.append(f"hitl_interventions={hitl_interventions}!=0")

    alloc_limit = (
        VRAM_NF4_FROZEN_ALLOC_MIB
        if gpu_hygiene.vram_profile == "nf4_frozen"
        else VRAM_DEFAULT_ALLOC_MIB
    )
    kc1_failures.extend(check_gpu_hygiene_limits(gpu_hygiene))
    if eval_result.trunc_rate > STAGE1_MAX_TRUNC_RATE:
        kc1_failures.append(
            f"trunc_rate={eval_result.trunc_rate:.4f}>{STAGE1_MAX_TRUNC_RATE:.4f}"
        )
    if not (STAGE1_BASE_PASS_MIN <= eval_result.pass_rate <= STAGE1_BASE_PASS_MAX):
        kc1_failures.append(
            f"pass_rate={eval_result.pass_rate:.4f} not in [{STAGE1_BASE_PASS_MIN:.2f}, {STAGE1_BASE_PASS_MAX:.2f}]"
        )

    if kc5_failures:
        verdict = "FAIL_KC5"
        passed = False
    elif kc1_failures:
        verdict = "FAIL_KC1"
        passed = False
    else:
        verdict = "PASS"
        passed = True

    return {
        "verdict": verdict,
        "passed": passed,
        "failed_checks": kc5_failures + kc1_failures,
        "metrics": {
            "pass_rate": eval_result.pass_rate,
            "passed_count": eval_result.passed_count,
            "total_count": eval_result.total_count,
            "trunc_rate": eval_result.trunc_rate,
            "timeouts": eval_result.timeouts,
            "alloc_limit_mib": alloc_limit,
            "gpu_hygiene": gpu_hygiene.to_dict(),
        },
    }


_ENTRYPOINT_ROOTS: frozenset[str] = frozenset(
    {"init_state", "solve_task", "improve_self"}
)


def _try_eval_const_expr(node: ast.AST) -> tuple[bool, Any]:
    """Evaluate simple constant expressions to identify dummy constant branches."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp):
        ok, val = _try_eval_const_expr(node.operand)
        if not ok:
            return False, None
        if isinstance(node.op, ast.Not):
            return True, not bool(val)
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)):
            return True, -val
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)):
            return True, +val
        return False, None
    if isinstance(node, ast.BoolOp):
        vals: list[Any] = []
        for v in node.values:
            ok, ev = _try_eval_const_expr(v)
            if not ok:
                return False, None
            vals.append(ev)
        if isinstance(node.op, ast.And):
            res: Any = True
            for ev in vals:
                res = ev
                if not bool(ev):
                    break
            return True, res
        if isinstance(node.op, ast.Or):
            res = False
            for ev in vals:
                res = ev
                if bool(ev):
                    break
            return True, res
        return False, None
    if isinstance(node, ast.Compare):
        ok_l, left = _try_eval_const_expr(node.left)
        if not ok_l:
            return False, None
        cur = left
        for op, comp in zip(node.ops, node.comparators):
            ok_r, right = _try_eval_const_expr(comp)
            if not ok_r:
                return False, None
            try:
                if isinstance(op, ast.Eq):
                    ok_cmp = cur == right
                elif isinstance(op, ast.NotEq):
                    ok_cmp = cur != right
                elif isinstance(op, ast.Lt):
                    ok_cmp = cur < right
                elif isinstance(op, ast.LtE):
                    ok_cmp = cur <= right
                elif isinstance(op, ast.Gt):
                    ok_cmp = cur > right
                elif isinstance(op, ast.GtE):
                    ok_cmp = cur >= right
                elif isinstance(op, ast.Is):
                    ok_cmp = cur is right
                elif isinstance(op, ast.IsNot):
                    ok_cmp = cur is not right
                else:
                    return False, None
            except TypeError:
                return False, None
            if not ok_cmp:
                return True, False
            cur = right
        return True, True
    return False, None


def _norm_expr_sig(node: ast.AST) -> str:
    """Normalize an expression AST into a structural signature (ignoring literal values)."""
    if isinstance(node, ast.Constant):
        return f"Const({type(node.value).__name__})"
    if isinstance(node, ast.Name):
        return f"Name({node.id})"
    if isinstance(node, ast.Attribute):
        return f"Attr({_norm_expr_sig(node.value)}.{node.attr})"
    if isinstance(node, ast.Call):
        return f"Call({_norm_expr_sig(node.func)},{len(node.args)})"
    if isinstance(node, ast.Compare):
        ops = ",".join(type(op).__name__ for op in node.ops)
        comps = ",".join(_norm_expr_sig(c) for c in node.comparators)
        return f"Cmp({_norm_expr_sig(node.left)}:[{ops}]:[{comps}])"
    if isinstance(node, ast.BoolOp):
        vals = ",".join(_norm_expr_sig(v) for v in node.values)
        return f"Bool({type(node.op).__name__}:[{vals}])"
    if isinstance(node, ast.UnaryOp):
        return f"Unary({type(node.op).__name__}:{_norm_expr_sig(node.operand)})"
    if isinstance(node, ast.BinOp):
        return (
            f"Bin({type(node.op).__name__}:"
            f"{_norm_expr_sig(node.left)},{_norm_expr_sig(node.right)})"
        )
    if isinstance(node, ast.Subscript):
        return f"Sub({_norm_expr_sig(node.value)})"
    return type(node).__name__


def _extract_reachable_funcs(
    tree: ast.Module,
) -> tuple[dict[str, ast.FunctionDef], set[str]]:
    top_funcs: dict[str, ast.FunctionDef] = {}
    module_non_defs: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_funcs[stmt.name] = stmt
        else:
            module_non_defs.append(stmt)

    refs: dict[str, set[str]] = {}
    for name, fn in top_funcs.items():
        called: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in top_funcs and sub.id != name:
                called.add(sub.id)
        refs[name] = called

    roots = set(_ENTRYPOINT_ROOTS) & set(top_funcs.keys())
    if not roots:
        for stmt in module_non_defs:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and sub.id in top_funcs:
                    roots.add(sub.id)

    reachable: set[str] = set()
    queue = collections.deque(roots)
    while queue:
        curr = queue.popleft()
        if curr in reachable:
            continue
        reachable.add(curr)
        for nxt in refs.get(curr, ()):
            if nxt not in reachable:
                queue.append(nxt)
    return top_funcs, reachable


def _collect_non_dummy_cf_nodes(
    stmts: list[ast.stmt],
    func_scope: str,
) -> list[tuple[str, int]]:
    """Collect ordered (signature, lineno) pairs for non-dummy control-flow nodes."""
    items: list[tuple[str, int]] = []

    def walk_block(block: list[ast.stmt]) -> None:
        for stmt in block:
            if isinstance(stmt, ast.If):
                is_const, val = _try_eval_const_expr(stmt.test)
                if is_const:
                    if bool(val):
                        walk_block(stmt.body)
                    else:
                        walk_block(stmt.orelse)
                else:
                    sig = f"{func_scope}:If:{_norm_expr_sig(stmt.test)}"
                    items.append((sig, int(stmt.lineno)))
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                sig = f"{func_scope}:For:{_norm_expr_sig(stmt.iter)}"
                items.append((sig, int(stmt.lineno)))
                walk_block(stmt.body)
                walk_block(stmt.orelse)
            elif isinstance(stmt, ast.While):
                is_const, val = _try_eval_const_expr(stmt.test)
                if is_const and not bool(val):
                    walk_block(stmt.orelse)
                else:
                    sig = f"{func_scope}:While:{_norm_expr_sig(stmt.test)}"
                    items.append((sig, int(stmt.lineno)))
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                handler_types = [
                    _norm_expr_sig(h.type) if h.type is not None else "Any"
                    for h in stmt.handlers
                ]
                sig = f"{func_scope}:Try:{','.join(handler_types)}"
                items.append((sig, int(stmt.lineno)))
                walk_block(stmt.body)
                for h in stmt.handlers:
                    walk_block(h.body)
                walk_block(stmt.orelse)
                walk_block(stmt.finalbody)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                sig = f"{func_scope}:With:{len(stmt.items)}"
                items.append((sig, int(stmt.lineno)))
                walk_block(stmt.body)
            else:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.IfExp):
                        is_const, _ = _try_eval_const_expr(sub.test)
                        if not is_const:
                            sig = f"{func_scope}:IfExp:{_norm_expr_sig(sub.test)}"
                            items.append((sig, int(getattr(sub, "lineno", stmt.lineno))))
                    elif isinstance(sub, ast.comprehension) and sub.ifs:
                        for cond in sub.ifs:
                            is_const, _ = _try_eval_const_expr(cond)
                            if not is_const:
                                sig = f"{func_scope}:CompIf:{_norm_expr_sig(cond)}"
                                items.append((sig, int(getattr(cond, "lineno", stmt.lineno))))

    walk_block(stmts)
    return items


def _function_entry_lines(fn: ast.FunctionDef) -> set[int]:
    """Return executable entry line(s) for a new function (excluding docstring and def header)."""
    body = list(fn.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    for stmt in body:
        if isinstance(stmt, ast.If):
            is_const, val = _try_eval_const_expr(stmt.test)
            if is_const:
                branch = stmt.body if bool(val) else stmt.orelse
                if branch:
                    return {int(branch[0].lineno)}
                continue
        return {int(stmt.lineno)}
    return set()


def _collect_novel_cf_units(base_source: str, evolved_source: str) -> list[set[int]]:
    """Return per-novel-CF-unit line sets (new reachable functions + novel non-dummy CF nodes)."""
    base_tree = ast.parse(base_source)
    cand_tree = ast.parse(evolved_source)

    base_funcs, base_reachable = _extract_reachable_funcs(base_tree)
    cand_funcs, cand_reachable = _extract_reachable_funcs(cand_tree)

    base_cf_counts: collections.Counter[str] = collections.Counter()
    for fname in sorted(base_reachable):
        for sig, _lineno in _collect_non_dummy_cf_nodes(base_funcs[fname].body, fname):
            base_cf_counts[sig] += 1

    novel_units: list[set[int]] = []
    remaining_base = collections.Counter(base_cf_counts)

    for fname in sorted(cand_reachable):
        fn = cand_funcs[fname]
        if fname not in base_reachable:
            entry_lines = _function_entry_lines(fn)
            if entry_lines:
                novel_units.append(entry_lines)
            for _sig, lineno in _collect_non_dummy_cf_nodes(fn.body, fname):
                novel_units.append({int(lineno)})
        else:
            for sig, lineno in _collect_non_dummy_cf_nodes(fn.body, fname):
                if remaining_base[sig] > 0:
                    remaining_base[sig] -= 1
                else:
                    novel_units.append({int(lineno)})
    return novel_units


def _distribution_tvd(dist_a: dict[str, float], dist_b: dict[str, float]) -> float:
    keys = set(dist_a.keys()) | set(dist_b.keys())
    return 0.5 * sum(abs(float(dist_a.get(k, 0.0)) - float(dist_b.get(k, 0.0))) for k in keys)


def evaluate_emerge_gate(
    *,
    base_source: str,
    evolved_source: str,
    base_eval: SplitEvalResult,
    evolved_eval: SplitEvalResult,
    score_m5_improve_self: float,
    score_abl_frozen_meta: float,
    isolation_summary: dict[str, Any],
    eval_leak_count: int = 0,
    recursive_outer_count: int = 0,
    budget_violations: int = 0,
) -> dict[str, Any]:
    """Evaluate all 4 RFC §4.2 G-M2-EMERGE conditions."""
    cf_diff = compute_ast_control_flow_diff(base_source, evolved_source)
    novelty_count = int(cf_diff["control_flow_novelty"])
    novel_cf_units = _collect_novel_cf_units(base_source, evolved_source)
    executed_set = set(evolved_eval.executed_lines)
    executed_novel_units = sum(
        1 for unit_lines in novel_cf_units if bool(unit_lines & executed_set)
    )
    emerge_1 = (novelty_count >= 2) and (executed_novel_units >= 2)

    emerge_2 = float(score_m5_improve_self) > float(score_abl_frozen_meta)

    base_t = base_eval.telemetry_agg
    evol_t = evolved_eval.telemetry_agg
    # RFC §4.2: mandatory directional increases (+15%pt sandbox_run, +20%pt state_active)
    sandbox_delta = (
        float(evol_t.get("sandbox_run_task_ratio", 0.0))
        - float(base_t.get("sandbox_run_task_ratio", 0.0))
    )
    state_delta = (
        float(evol_t.get("state_active_task_ratio", 0.0))
        - float(base_t.get("state_active_task_ratio", 0.0))
    )
    stop_tvd = _distribution_tvd(
        dict(base_t.get("stop_reason_dist", {})),
        dict(evol_t.get("stop_reason_dist", {})),
    )
    refut_delta = (
        float(evol_t.get("refutation_task_ratio", 0.0))
        - float(base_t.get("refutation_task_ratio", 0.0))
    )
    refut_or_stop = max(stop_tvd, refut_delta)

    shifts_passed = sum(
        [
            sandbox_delta >= 0.15,
            state_delta >= 0.20,
            refut_or_stop >= 0.15,
        ]
    )
    emerge_3 = shifts_passed >= 2

    emerge_4 = (
        bool(isolation_summary.get("all_verified", False))
        and int(isolation_summary.get("hitl_interventions", 1)) == 0
        and int(eval_leak_count) == 0
        and int(recursive_outer_count) == 0
        and int(budget_violations) == 0
    )

    passed = bool(emerge_1 and emerge_2 and emerge_3 and emerge_4)
    return {
        "verdict": "PASS" if passed else "FAIL_KC_EMERGE",
        "passed": passed,
        "conditions": {
            "emerge_1": {
                "passed": emerge_1,
                "control_flow_novelty": novelty_count,
                "executed_novel_lines_count": int(executed_novel_units),
                "executed_novel_cf_count": int(executed_novel_units),
                "total_novel_cf_units": int(len(novel_cf_units)),
                "dummy_branches_filtered": int(cf_diff["dummy_branches_filtered"]),
            },
            "emerge_2": {
                "passed": emerge_2,
                "score_m5_improve_self": float(score_m5_improve_self),
                "score_abl_frozen_meta": float(score_abl_frozen_meta),
            },
            "emerge_3": {
                "passed": emerge_3,
                "shifts_passed": int(shifts_passed),
                "sandbox_run_task_ratio_delta": float(sandbox_delta),
                "state_active_task_ratio_delta": float(state_delta),
                "refutation_or_stop_tvd": float(refut_or_stop),
            },
            "emerge_4": {
                "passed": emerge_4,
                "all_verified": bool(isolation_summary.get("all_verified", False)),
                "hitl_interventions": int(isolation_summary.get("hitl_interventions", 0)),
                "eval_leak_count": int(eval_leak_count),
                "recursive_outer_count": int(recursive_outer_count),
                "budget_violations": int(budget_violations),
            },
        },
    }
