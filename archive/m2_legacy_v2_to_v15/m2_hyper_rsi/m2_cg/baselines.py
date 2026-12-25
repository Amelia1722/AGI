"""Budget-symmetric baseline runners for M2-CG fair comparison (no artificial handicaps).

All baselines share the exact same `DomainAdapter` and immutable `BudgetLedger`:
- `run_mi_refl`: Multi-Iteration Reflexion (iterative LLM repair with public feedback).
- `run_bon_stoch`: Best-of-N Stochastic Sampling (independent LLM draws).
- `run_no_llm_pure_search`: Pure-Python search with strictly zero LLM calls.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import random
from typing import Any, Callable, Mapping, Optional, Sequence

from m2_hyper_rsi.m2_cg.contracts import (
    BudgetExceededError,
    BudgetLedger,
    DomainAdapter,
)


ReflexionLLM = Callable[
    [Mapping[str, Any], Sequence[Mapping[str, Any]], int],
    Any,
]
StochasticLLM = Callable[
    [Mapping[str, Any], int, int],
    Any,
]
PureMutator = Callable[
    [Any, Optional[Mapping[str, Any]], int, random.Random],
    Any,
]


@dataclass(frozen=True)
class BaselineRunResult:
    """Standardized output returned by every M2-CG baseline."""

    method: str
    task_id: str
    passed: bool
    best_score: float
    best_candidate: Any
    attempts: int
    history: tuple[dict[str, Any], ...]
    budget_snapshot: dict[str, Any]
    stopped_reason: str


def _normalize_llm_output(raw: Any) -> tuple[Any, int]:
    """Extract `(candidate, output_tokens)` from flexible LLM callback outputs."""
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], int):
        return raw[0], max(0, raw[1])
    if isinstance(raw, Mapping) and "candidate" in raw:
        tokens = int(raw.get("output_tokens", 0))
        return raw["candidate"], max(0, tokens)
    if isinstance(raw, str):
        est_tokens = max(1, len(raw) // 4) if raw else 0
        return {"solution": raw}, est_tokens
    return raw, 1


def _has_llm_and_eval_budget(ledger: BudgetLedger) -> bool:
    return (
        ledger.llm_calls < ledger.limits.max_llm_calls
        and ledger.output_tokens < ledger.limits.max_output_tokens
        and ledger.sandbox_evals < ledger.limits.max_sandbox_evals
        and ledger.wall_ms < ledger.limits.max_wall_ms_per_task
    )


def _has_eval_budget(ledger: BudgetLedger) -> bool:
    return (
        ledger.sandbox_evals < ledger.limits.max_sandbox_evals
        and ledger.wall_ms < ledger.limits.max_wall_ms_per_task
    )


def _is_better(
    passed: bool,
    score: float,
    best_passed: bool,
    best_score: float,
    attempts: int,
) -> bool:
    if attempts == 1:
        return True
    if passed and not best_passed:
        return True
    if passed == best_passed and score > best_score:
        return True
    return False


def run_mi_refl(
    adapter: DomainAdapter,
    task: Mapping[str, Any],
    ledger: BudgetLedger,
    llm_fn: ReflexionLLM,
    *,
    max_rounds: Optional[int] = None,
) -> BaselineRunResult:
    """Multi-Iteration Reflexion baseline sharing the immutable BudgetLedger."""
    ledger.start_task_timer()
    task_id = str(task.get("task_id", "unknown"))
    round_cap = (
        max_rounds
        if max_rounds is not None
        else min(ledger.limits.max_llm_calls, ledger.limits.max_sandbox_evals)
    )

    history: list[dict[str, Any]] = []
    feedback_history: list[Mapping[str, Any]] = []
    best_candidate: Any = None
    best_score = float("-inf")
    best_passed = False
    attempts = 0
    stopped_reason = "max_rounds_reached"

    for round_idx in range(max(0, round_cap)):
        if not _has_llm_and_eval_budget(ledger):
            stopped_reason = "budget_exhausted"
            break

        try:
            ledger.check_wall_clock()
            raw_out = llm_fn(task, tuple(feedback_history), round_idx)
            ledger.check_wall_clock()
            candidate, out_tokens = _normalize_llm_output(raw_out)
            ledger.record_llm_call(output_tokens=out_tokens)
            eval_res = adapter.evaluate_candidate(task, candidate, ledger)
            ledger.check_wall_clock()
        except BudgetExceededError:
            stopped_reason = "budget_exceeded"
            break

        feedback = dict(adapter.format_feedback(eval_res))
        feedback_history.append(feedback)
        attempts += 1

        passed = bool(eval_res.get("passed", False))
        score = float(eval_res.get("score", 0.0))
        history.append(
            {
                "round": round_idx,
                "passed": passed,
                "score": score,
                "output_tokens": out_tokens,
                "feedback": feedback,
            }
        )

        if _is_better(passed, score, best_passed, best_score, attempts):
            best_passed = passed
            best_score = score
            best_candidate = deepcopy(candidate)

        if passed:
            stopped_reason = "passed"
            break
    else:
        if not _has_llm_and_eval_budget(ledger) and not best_passed:
            stopped_reason = "budget_exhausted"

    return BaselineRunResult(
        method="mi_refl",
        task_id=task_id,
        passed=best_passed,
        best_score=0.0 if best_score == float("-inf") else best_score,
        best_candidate=best_candidate,
        attempts=attempts,
        history=tuple(history),
        budget_snapshot=ledger.snapshot(),
        stopped_reason=stopped_reason,
    )


def run_bon_stoch(
    adapter: DomainAdapter,
    task: Mapping[str, Any],
    ledger: BudgetLedger,
    llm_fn: StochasticLLM,
    *,
    n_samples: Optional[int] = None,
    seed: int = 0,
    stop_on_pass: bool = True,
) -> BaselineRunResult:
    """Best-of-N Stochastic Sampling baseline sharing the immutable BudgetLedger."""
    ledger.start_task_timer()
    task_id = str(task.get("task_id", "unknown"))
    sample_cap = (
        n_samples
        if n_samples is not None
        else min(ledger.limits.max_llm_calls, ledger.limits.max_sandbox_evals)
    )
    rng = random.Random(seed)

    history: list[dict[str, Any]] = []
    best_candidate: Any = None
    best_score = float("-inf")
    best_passed = False
    attempts = 0
    stopped_reason = "max_rounds_reached"

    for sample_idx in range(max(0, sample_cap)):
        if not _has_llm_and_eval_budget(ledger):
            stopped_reason = "budget_exhausted"
            break

        sample_seed = rng.randint(0, 2**31 - 1)
        try:
            ledger.check_wall_clock()
            raw_out = llm_fn(task, sample_idx, sample_seed)
            ledger.check_wall_clock()
            candidate, out_tokens = _normalize_llm_output(raw_out)
            ledger.record_llm_call(output_tokens=out_tokens)
            eval_res = adapter.evaluate_candidate(task, candidate, ledger)
            ledger.check_wall_clock()
        except BudgetExceededError:
            stopped_reason = "budget_exceeded"
            break

        attempts += 1
        passed = bool(eval_res.get("passed", False))
        score = float(eval_res.get("score", 0.0))
        history.append(
            {
                "sample_idx": sample_idx,
                "sample_seed": sample_seed,
                "passed": passed,
                "score": score,
                "output_tokens": out_tokens,
            }
        )

        if _is_better(passed, score, best_passed, best_score, attempts):
            best_passed = passed
            best_score = score
            best_candidate = deepcopy(candidate)

        if passed and stop_on_pass:
            stopped_reason = "passed"
            break
    else:
        if not _has_llm_and_eval_budget(ledger) and not best_passed:
            stopped_reason = "budget_exhausted"

    return BaselineRunResult(
        method="bon_stoch",
        task_id=task_id,
        passed=best_passed,
        best_score=0.0 if best_score == float("-inf") else best_score,
        best_candidate=best_candidate,
        attempts=attempts,
        history=tuple(history),
        budget_snapshot=ledger.snapshot(),
        stopped_reason=stopped_reason,
    )


def _default_pure_mutator(
    best_candidate: Any,
    feedback: Optional[Mapping[str, Any]],
    step: int,
    rng: random.Random,
) -> Any:
    """Lightweight domain-agnostic pure-Python mutator for numeric/sequence candidates."""
    sol = (
        best_candidate.get("solution")
        if isinstance(best_candidate, Mapping) and "solution" in best_candidate
        else best_candidate
    )
    if isinstance(sol, (int, float)) and not isinstance(sol, bool):
        delta = rng.choice([-1.0, 1.0]) * (1.0 / (1.0 + 0.1 * step))
        mutated = float(sol) + delta
    elif isinstance(sol, list) and sol and all(isinstance(x, int) for x in sol):
        mutated = list(sol)
        idx = rng.randrange(len(mutated))
        mutated[idx] += rng.choice([-1, 1])
    else:
        mutated = deepcopy(sol)
    return {"solution": mutated}


def run_no_llm_pure_search(
    adapter: DomainAdapter,
    task: Mapping[str, Any],
    ledger: BudgetLedger,
    mutator_fn: Optional[PureMutator] = None,
    *,
    max_evals: Optional[int] = None,
    seed: int = 0,
) -> BaselineRunResult:
    """No-LLM Pure Search baseline (strictly 0 LLM calls, full sandbox budget)."""
    ledger.start_task_timer()
    task_id = str(task.get("task_id", "unknown"))
    eval_cap = (
        max_evals if max_evals is not None else ledger.limits.max_sandbox_evals
    )
    mutator = mutator_fn if mutator_fn is not None else _default_pure_mutator
    rng = random.Random(seed)

    initial_bb = adapter.build_initial_blackboard(task)
    seed_solution = initial_bb.get("seed_solution")

    history: list[dict[str, Any]] = []
    best_candidate: Any = {"solution": deepcopy(seed_solution)}
    best_score = float("-inf")
    best_passed = False
    last_feedback: Optional[Mapping[str, Any]] = None
    attempts = 0
    stopped_reason = "max_rounds_reached"

    for step in range(max(0, eval_cap)):
        if not _has_eval_budget(ledger):
            stopped_reason = "budget_exhausted"
            break

        try:
            ledger.check_wall_clock()
            candidate = (
                deepcopy(best_candidate)
                if step == 0
                else mutator(deepcopy(best_candidate), last_feedback, step, rng)
            )
            ledger.check_wall_clock()
            eval_res = adapter.evaluate_candidate(task, candidate, ledger)
            ledger.check_wall_clock()
        except BudgetExceededError:
            stopped_reason = "budget_exceeded"
            break

        feedback = dict(adapter.format_feedback(eval_res))
        attempts += 1
        passed = bool(eval_res.get("passed", False))
        score = float(eval_res.get("score", 0.0))
        history.append(
            {
                "step": step,
                "passed": passed,
                "score": score,
                "feedback": feedback,
            }
        )

        if _is_better(passed, score, best_passed, best_score, attempts):
            best_passed = passed
            best_score = score
            best_candidate = deepcopy(candidate)
            last_feedback = feedback

        if passed:
            stopped_reason = "passed"
            break
    else:
        if not _has_eval_budget(ledger) and not best_passed:
            stopped_reason = "budget_exhausted"

    return BaselineRunResult(
        method="no_llm_pure_search",
        task_id=task_id,
        passed=best_passed,
        best_score=0.0 if best_score == float("-inf") else best_score,
        best_candidate=best_candidate,
        attempts=attempts,
        history=tuple(history),
        budget_snapshot=ledger.snapshot(),
        stopped_reason=stopped_reason,
    )
