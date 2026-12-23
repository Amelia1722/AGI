"""Track A (non-LLM search / world-model / algorithm optimization) DomainAdapter.

Shares the immutable `BudgetLedger` contract while operating in pure Python
with strictly zero LLM invocations (`llm_calls == 0`).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from m2_hyper_rsi.m2_cg.contracts import (
    Blackboard,
    BudgetExceededError,
    BudgetLedger,
)


AlgoEvaluator = Callable[[Any], tuple[bool, float, dict[str, Any]]]


@dataclass(frozen=True)
class AlgoTask:
    """Pure-Python algorithmic search / optimization task for Track A."""

    task_id: str
    split: str
    description: str
    seed_solution: Any
    evaluator: AlgoEvaluator
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public task view (excluding callable internals)."""
        return {
            "task_id": self.task_id,
            "split": self.split,
            "description": self.description,
            "seed_solution": deepcopy(self.seed_solution),
            "metadata": dict(self.metadata),
        }


def _quadratic_target_evaluator(target: float, tol: float = 1e-3) -> AlgoEvaluator:
    def _eval(solution: Any) -> tuple[bool, float, dict[str, Any]]:
        if not isinstance(solution, (int, float)) or isinstance(solution, bool):
            return False, 0.0, {"error": "solution must be a real number"}
        val = float(solution)
        if not math.isfinite(val):
            return False, 0.0, {"error": "solution must be finite"}
        err = abs(val - target)
        score = 1.0 / (1.0 + err)
        passed = err <= tol
        return passed, score, {"abs_error": err, "target_dim": 1}

    return _eval


def _vector_l1_evaluator(target: tuple[int, ...]) -> AlgoEvaluator:
    def _eval(solution: Any) -> tuple[bool, float, dict[str, Any]]:
        if not isinstance(solution, (list, tuple)) or len(solution) != len(target):
            return (
                False,
                0.0,
                {"error": f"expected sequence of length {len(target)}"},
            )
        try:
            vec = [int(x) for x in solution]
        except (TypeError, ValueError):
            return False, 0.0, {"error": "elements must be integers"}
        dist = sum(abs(a - b) for a, b in zip(vec, target))
        score = 1.0 / (1.0 + float(dist))
        return dist == 0, score, {"l1_distance": dist}

    return _eval


def default_algo_tasks() -> list[AlgoTask]:
    """Return lightweight deterministic pure-Python tasks for Track A."""
    return [
        AlgoTask(
            task_id="algo_dev_scalar_0",
            split="dev",
            description="Find scalar x minimizing |x - 7.0| within tolerance 1e-3.",
            seed_solution=0.0,
            evaluator=_quadratic_target_evaluator(target=7.0, tol=1e-3),
            metadata={"family": "scalar_opt", "step_hint": 1.0},
        ),
        AlgoTask(
            task_id="algo_dev_vec_1",
            split="dev",
            description="Find 3-integer vector matching hidden discrete schedule.",
            seed_solution=[0, 0, 0],
            evaluator=_vector_l1_evaluator(target=(2, -1, 3)),
            metadata={"family": "discrete_vector"},
        ),
        AlgoTask(
            task_id="algo_val_scalar_0",
            split="val",
            description="Find scalar x minimizing |x - (-3.5)| within tolerance 1e-3.",
            seed_solution=0.0,
            evaluator=_quadratic_target_evaluator(target=-3.5, tol=1e-3),
            metadata={"family": "scalar_opt", "step_hint": 0.5},
        ),
        AlgoTask(
            task_id="algo_test_vec_0",
            split="test",
            description="Find 3-integer vector matching test discrete schedule.",
            seed_solution=[0, 0, 0],
            evaluator=_vector_l1_evaluator(target=(1, 4, -2)),
            metadata={"family": "discrete_vector"},
        ),
    ]


class AlgoDomainAdapter:
    """Track A DomainAdapter implementation (0 LLM calls, pure-Python evaluation)."""

    domain_id: str = "track_a_algo"

    def __init__(self, tasks: Optional[Sequence[AlgoTask]] = None) -> None:
        task_list = list(tasks) if tasks is not None else default_algo_tasks()
        self._tasks_by_id: dict[str, AlgoTask] = {}
        self._splits: dict[str, list[AlgoTask]] = {}
        for item in task_list:
            if item.task_id in self._tasks_by_id:
                raise ValueError(f"Duplicate AlgoTask task_id: '{item.task_id}'")
            self._tasks_by_id[item.task_id] = item
            self._splits.setdefault(item.split, []).append(item)

    def load_tasks(
        self, split: str, limit: Optional[int] = None
    ) -> Sequence[Mapping[str, Any]]:
        """Load public task specifications for a split."""
        items = self._splits.get(split, [])
        if limit is not None:
            items = items[: max(0, limit)]
        return [item.to_public_dict() for item in items]

    def build_initial_blackboard(self, task: Mapping[str, Any]) -> Blackboard:
        """Construct the initial Blackboard for a Track A task."""
        public_task = {
            "task_id": str(task.get("task_id", "unknown")),
            "split": str(task.get("split", "dev")),
            "description": str(task.get("description", "")),
            "metadata": dict(task.get("metadata", {})),
        }
        return Blackboard(
            state={
                "domain_id": self.domain_id,
                "task": public_task,
                "seed_solution": deepcopy(task.get("seed_solution")),
                "archive": [],
                "prior_errors": [],
            }
        )

    def _extract_solution(self, candidate: Any) -> Any:
        if isinstance(candidate, Mapping) and "solution" in candidate:
            return candidate["solution"]
        return candidate

    def evaluate_candidate(
        self,
        task: Mapping[str, Any],
        candidate: Any,
        ledger: BudgetLedger,
    ) -> Mapping[str, Any]:
        """Evaluate a candidate in pure Python under the shared BudgetLedger (0 LLM calls)."""
        task_id = str(task.get("task_id", ""))
        algo_task = self._tasks_by_id.get(task_id)
        if algo_task is None:
            raise KeyError(f"Unknown Track A task_id: '{task_id}'")

        llm_calls_before = ledger.llm_calls
        ledger.record_sandbox_eval(1)
        solution = self._extract_solution(candidate)

        start_ns = time.perf_counter_ns()
        try:
            passed, score, details = algo_task.evaluator(solution)
            error: Optional[str] = (
                str(details["error"])
                if isinstance(details, Mapping) and "error" in details
                else None
            )
        except BudgetExceededError:
            raise
        except Exception as exc:
            passed = False
            score = 0.0
            details = {}
            error = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        ledger.record_wall_ms(elapsed_ms)

        llm_calls_used = ledger.llm_calls - llm_calls_before
        return {
            "task_id": task_id,
            "passed": bool(passed),
            "score": float(score),
            "elapsed_ms": round(elapsed_ms, 4),
            "llm_calls_used": llm_calls_used,
            "error": error,
            "details": dict(details) if isinstance(details, Mapping) else {},
        }

    def format_feedback(self, eval_result: Mapping[str, Any]) -> Mapping[str, Any]:
        """Convert raw evaluation metrics into compact diagnostic feedback."""
        passed = bool(eval_result.get("passed", False))
        score = float(eval_result.get("score", 0.0))
        error = eval_result.get("error")
        summary = "passed" if passed else (str(error) if error else f"score={score:.4f}")
        return {
            "passed": passed,
            "score": score,
            "error": error,
            "summary": summary,
            "details": dict(eval_result.get("details", {})),
        }
