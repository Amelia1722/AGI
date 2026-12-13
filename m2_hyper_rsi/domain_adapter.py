"""Domain-neutral Adapter ABI and strict payload validation for Phase M2 (G-M2-4).

Cleanroom standard-library-only module with zero domain-specific vocabulary.
Guarantees:
- Finite numeric validation (rejects NaN / +Inf / -Inf and non-JSON-safe types).
- Deep-copy snapshot isolation to prevent caller/callee mutation leaks.
- Standardized eval_report and parent-relative history entry schemas.
"""
from __future__ import annotations

import abc
import copy
import math
from typing import Any


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_finite(obj: Any, path: str = "root") -> None:
    """Recursively validate that obj is JSON-safe and contains only finite numbers."""
    if obj is None or isinstance(obj, (bool, str)):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            validate_finite(item, path=f"{path}[{idx}]")
        return
    if isinstance(obj, tuple):
        for idx, item in enumerate(obj):
            validate_finite(item, path=f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for key, val in obj.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string dict key at {path}: {key!r}")
            validate_finite(val, path=f"{path}.{key}")
        return
    raise ValueError(f"Non-JSON-serializable value at {path}: {type(obj).__name__}")


def sanitize_snapshot(obj: Any, path: str = "root") -> Any:
    """Validate finiteness/JSON-safety and return an isolated deep copy."""
    validate_finite(obj, path=path)
    return copy.deepcopy(obj)


def validate_eval_report(report: dict[str, Any]) -> dict[str, Any]:
    """Validate and defensively copy a domain-neutral evaluation report."""
    if not isinstance(report, dict):
        raise ValueError(f"eval_report must be dict, got {type(report).__name__}")

    if "score" not in report or not _is_strict_number(report["score"]):
        raise ValueError("eval_report.score must be a finite int or float")
    score = float(report["score"])
    if not math.isfinite(score):
        raise ValueError(f"eval_report.score must be finite, got {score!r}")

    raw_tasks = report.get("per_task_scores")
    if not isinstance(raw_tasks, dict):
        raise ValueError("eval_report.per_task_scores must be a dict[str, float]")
    norm_tasks: dict[str, float] = {}
    for task_id, task_val in raw_tasks.items():
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"Invalid task id in per_task_scores: {task_id!r}")
        if not _is_strict_number(task_val):
            raise ValueError(f"per_task_scores[{task_id!r}] must be int or float")
        fval = float(task_val)
        if not math.isfinite(fval):
            raise ValueError(f"per_task_scores[{task_id!r}] is non-finite: {fval!r}")
        norm_tasks[task_id] = fval

    for counter_key in ("crash_count", "timeout_count"):
        cval = report.get(counter_key)
        if not _is_strict_int(cval) or cval < 0:
            raise ValueError(f"eval_report.{counter_key} must be int >= 0, got {cval!r}")

    sanitized = sanitize_snapshot(report, path="eval_report")
    sanitized["score"] = score
    sanitized["per_task_scores"] = norm_tasks
    sanitized["crash_count"] = int(report["crash_count"])
    sanitized["timeout_count"] = int(report["timeout_count"])
    return sanitized


def build_history_entry(
    step: int,
    parent_eval: dict[str, Any],
    cand_eval: dict[str, Any],
    edit_summary: dict[str, Any],
    promoted: bool,
    *,
    parent_id: str = "",
    candidate_id: str = "",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a domain-neutral history record with parent-relative per_task_deltas."""
    if not _is_strict_int(step) or step < 0:
        raise ValueError(f"step must be int >= 0, got {step!r}")
    if not isinstance(promoted, bool):
        raise ValueError(f"promoted must be bool, got {type(promoted).__name__}")
    if not isinstance(edit_summary, dict):
        raise ValueError(f"edit_summary must be dict, got {type(edit_summary).__name__}")
    if not isinstance(parent_id, str) or not isinstance(candidate_id, str):
        raise ValueError("parent_id and candidate_id must be str")

    parent_clean = validate_eval_report(parent_eval)
    cand_clean = validate_eval_report(cand_eval)
    edit_clean = sanitize_snapshot(edit_summary, path="edit_summary")

    score_delta = float(cand_clean["score"] - parent_clean["score"])
    if not math.isfinite(score_delta):
        raise ValueError(f"Non-finite score_delta: {score_delta!r}")

    parent_tasks = parent_clean["per_task_scores"]
    cand_tasks = cand_clean["per_task_scores"]
    per_task_deltas: dict[str, float] = {}
    for task_id in sorted(set(parent_tasks.keys()) & set(cand_tasks.keys())):
        delta = float(cand_tasks[task_id] - parent_tasks[task_id])
        if not math.isfinite(delta):
            raise ValueError(f"Non-finite delta for task {task_id!r}: {delta!r}")
        per_task_deltas[task_id] = delta

    entry: dict[str, Any] = {
        "step": step,
        "parent_id": parent_id,
        "candidate_id": candidate_id,
        "parent_score": parent_clean["score"],
        "cand_score": cand_clean["score"],
        "score_delta": score_delta,
        "per_task_deltas": per_task_deltas,
        "crash_count": cand_clean["crash_count"],
        "timeout_count": cand_clean["timeout_count"],
        "edit_summary": edit_clean,
        "promoted": promoted,
    }
    if meta is not None:
        if not isinstance(meta, dict):
            raise ValueError(f"meta must be dict or None, got {type(meta).__name__}")
        entry["meta"] = sanitize_snapshot(meta, path="meta")

    return sanitize_snapshot(entry, path="history_entry")


class DomainAdapter(abc.ABC):
    """Abstract domain-neutral adapter contract for M2/M3 interoperability."""

    @abc.abstractmethod
    def domain_contract(self) -> dict[str, Any]:
        """Return a JSON-safe, domain-neutral contract description."""

    @abc.abstractmethod
    def initial_candidate(self) -> str:
        """Return the initial candidate source code or seed representation."""

    @abc.abstractmethod
    def evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        """Evaluate candidate_code under budget_state and return an eval_report."""

    @abc.abstractmethod
    def build_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract sanitized stepping-stone entries from archive."""

    def safe_domain_contract(self) -> dict[str, Any]:
        """Return a validated, deep-copied domain contract."""
        contract = self.domain_contract()
        if not isinstance(contract, dict):
            raise ValueError(f"domain_contract must return dict, got {type(contract).__name__}")
        return sanitize_snapshot(contract, path="domain_contract")

    def safe_evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        """Run evaluate() with sanitized budget_state and validated eval_report."""
        if not isinstance(candidate_code, str):
            raise ValueError("candidate_code must be str")
        if not isinstance(budget_state, dict):
            raise ValueError("budget_state must be dict")
        safe_budget = sanitize_snapshot(budget_state, path="budget_state")
        raw_report = self.evaluate(candidate_code, safe_budget)
        return validate_eval_report(raw_report)

    def safe_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run build_stepping_stones() with isolated archive snapshot."""
        if not isinstance(archive, list):
            raise ValueError("archive must be list")
        safe_archive = sanitize_snapshot(archive, path="archive")
        stones = self.build_stepping_stones(safe_archive)
        if not isinstance(stones, list):
            raise ValueError("build_stepping_stones must return list")
        return sanitize_snapshot(stones, path="stepping_stones")
