"""Minimal M3 Partner DomainAdapter for Phase M2 Gate G-M2-4 interoperability.

Pure standard-library adapter enabling zero-byte-unmodified import and execution
of M2-evolved meta_agent modules inside M3 partner evaluation workflows.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import (
    DomainAdapter,
    sanitize_snapshot,
    validate_eval_report,
)
from m2_hyper_rsi.m2_sandbox import audit_meta_agent_ast
from m2_hyper_rsi.meta_search_abi import (
    SearchDomainAdapter,
    audit_search_meta_ast,
    run_meta_search,
)

PartnerEvaluatorFn = Callable[[str, dict[str, Any]], dict[str, Any]]


def load_meta_agent_zero_byte(
    path: str | Path,
    expected_sha256: str | None = None,
    *,
    abi: str = "prompt",
) -> str:
    """Load a meta_agent file verbatim (0-byte modification) and verify AST constitution.

    abi:
      - "prompt": legacy 4-function DomainAdapter ABI (diagnose/select_lineage/build_proposal_spec/decide_promotion)
      - "search": executable M2-v2 MetaSearch ABI (init_state/propose_step/update_state/select_final)
      - "auto": accept either valid prompt ABI or valid search ABI
    """
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Zero-byte integrity mismatch for {file_path}: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    code = raw_bytes.decode("utf-8")
    if abi == "prompt":
        ok_ast, errs = audit_meta_agent_ast(code)
    elif abi == "search":
        ok_ast, errs = audit_search_meta_ast(code)
    elif abi == "auto":
        ok_p, errs_p = audit_meta_agent_ast(code)
        if ok_p:
            ok_ast, errs = True, []
        else:
            ok_s, errs_s = audit_search_meta_ast(code)
            ok_ast = ok_s
            errs = [] if ok_s else (errs_p + errs_s)
    else:
        raise ValueError(f"Unsupported abi mode: {abi!r}")
    if not ok_ast:
        raise ValueError(f"meta_agent failed constitutional AST audit ({abi}): {errs}")
    return code


def load_search_meta_agent_zero_byte(
    path: str | Path,
    expected_sha256: str | None = None,
) -> str:
    """Explicit zero-byte loader for executable M2-v2 MetaSearch ABI modules."""
    return load_meta_agent_zero_byte(path, expected_sha256=expected_sha256, abi="search")


class M3PartnerSearchBridge:
    """Zero-byte bridge executing any M2-v2 SearchMeta module on an M3 SearchDomainAdapter."""

    def __init__(self, meta_path: str | Path, expected_sha256: str | None = None) -> None:
        self.meta_path = Path(meta_path)
        self.meta_code = load_search_meta_agent_zero_byte(
            self.meta_path, expected_sha256=expected_sha256
        )
        self.sha256 = hashlib.sha256(self.meta_path.read_bytes()).hexdigest()

    def optimize(
        self,
        adapter: SearchDomainAdapter,
        *,
        budget: int = 100,
        eval_budget: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        return run_meta_search(
            adapter,
            self.meta_code,
            budget=budget,
            eval_budget=eval_budget,
            seed=seed,
        )


def load_falsifier_meta_agent_zero_byte(
    path: str | Path,
    expected_sha256: str | None = None,
) -> str:
    """Explicit zero-byte loader for executable M2-v3 MetaFalsifier ABI modules."""
    from m2_hyper_rsi.m2_v3_falsification_abi import audit_falsifier_meta_ast

    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Zero-byte integrity mismatch for {file_path}: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    code = raw_bytes.decode("utf-8")
    ok_ast, errs = audit_falsifier_meta_ast(code)
    if not ok_ast:
        raise ValueError(f"meta_falsifier failed constitutional AST audit: {errs}")
    return code


class M3ActiveFalsificationBridge:
    """Zero-byte bridge executing an M2-v3 MetaFalsifier module on any ActiveFalsificationWorldEnv (G-M2-4)."""

    def __init__(self, meta_path: str | Path, expected_sha256: str | None = None) -> None:
        self.meta_path = Path(meta_path)
        self.meta_code = load_falsifier_meta_agent_zero_byte(
            self.meta_path, expected_sha256=expected_sha256
        )
        self.sha256 = hashlib.sha256(self.meta_path.read_bytes()).hexdigest()

    def run_episode(
        self,
        env: Any,
        *,
        seed: int = 0,
        n_candidates_per_step: int = 24,
        refit_interval: int = 4,
    ) -> dict[str, Any]:
        from m2_hyper_rsi.m2_v3_falsification_abi import run_active_falsification_episode

        return run_active_falsification_episode(
            env,
            self.meta_code,
            seed=seed,
            n_candidates_per_step=n_candidates_per_step,
            refit_interval=refit_interval,
        )


def load_falsifier_v4_zero_byte(
    path: str | Path,
    expected_sha256: str | None = None,
) -> str:
    """Explicit zero-byte loader for modality-free M2-v4 MetaFalsifier modules."""
    from m2_hyper_rsi.m2_v4_falsification_abi import audit_falsifier_v4_ast

    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Zero-byte integrity mismatch for {file_path}: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    code = raw_bytes.decode("utf-8")
    ok_ast, errs = audit_falsifier_v4_ast(code)
    if not ok_ast:
        raise ValueError(f"meta_falsifier_v4 failed constitutional AST audit: {errs}")
    return code


class M3ModalityFreeFalsificationBridge:
    """Zero-byte bridge executing any M2-v4 modality-free MetaFalsifier on a ModalityFreeActiveEnv."""

    def __init__(self, meta_path: str | Path, expected_sha256: str | None = None) -> None:
        self.meta_path = Path(meta_path)
        self.meta_code = load_falsifier_v4_zero_byte(self.meta_path, expected_sha256=expected_sha256)
        self.sha256 = hashlib.sha256(self.meta_path.read_bytes()).hexdigest()

    def run_episode(
        self,
        env: Any,
        *,
        seed: int = 0,
        n_candidates_per_step: int = 24,
        refit_interval: int = 4,
    ) -> dict[str, Any]:
        from m2_hyper_rsi.m2_v4_falsification_abi import run_v4_episode

        return run_v4_episode(
            env,
            self.meta_code,
            seed=seed,
            n_candidates_per_step=n_candidates_per_step,
            refit_interval=refit_interval,
        )


class M3PartnerAdapter(DomainAdapter):
    """Minimal DomainAdapter bridging M2 hyper_loop to M3 partner metrics."""

    def __init__(
        self,
        initial_policy_code: str,
        evaluator_fn: PartnerEvaluatorFn,
        *,
        contract_spec: dict[str, Any] | None = None,
        max_stones: int = 3,
    ) -> None:
        if not isinstance(initial_policy_code, str) or not initial_policy_code.strip():
            raise ValueError("initial_policy_code must be a non-empty str")
        if not callable(evaluator_fn):
            raise ValueError("evaluator_fn must be callable")
        if not isinstance(max_stones, int) or isinstance(max_stones, bool) or max_stones < 0:
            raise ValueError("max_stones must be int >= 0")

        self._initial_policy_code = initial_policy_code
        self._evaluator_fn = evaluator_fn
        self._max_stones = max_stones
        default_contract: dict[str, Any] = {
            "interface": "partner_policy_module",
            "metrics": ["preference_alignment", "hard_constraint_pass", "soft_constraint_pass"],
            "objective": "maximize composite partner score with zero hard-constraint crashes",
        }
        self._contract = sanitize_snapshot(
            contract_spec if contract_spec is not None else default_contract,
            path="contract_spec",
        )

    def domain_contract(self) -> dict[str, Any]:
        return sanitize_snapshot(self._contract, path="domain_contract")

    def initial_candidate(self) -> str:
        return self._initial_policy_code

    def evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        safe_budget = sanitize_snapshot(budget_state, path="budget_state")
        try:
            raw = self._evaluator_fn(candidate_code, safe_budget)
        except Exception as exc:
            return validate_eval_report(
                {
                    "score": 0.0,
                    "mean_score": 0.0,
                    "per_task_scores": {"partner_eval_error": 0.0},
                    "crash_count": 1,
                    "timeout_count": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        if not isinstance(raw, dict):
            return validate_eval_report(
                {
                    "score": 0.0,
                    "mean_score": 0.0,
                    "per_task_scores": {"partner_eval_error": 0.0},
                    "crash_count": 1,
                    "timeout_count": 0,
                    "error": f"evaluator_fn returned non-dict: {type(raw).__name__}",
                }
            )
        normalized = dict(raw)
        normalized.setdefault("mean_score", normalized.get("score", 0.0))
        return validate_eval_report(normalized)

    def build_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._max_stones == 0:
            return []
        stones = [
            item
            for item in archive
            if isinstance(item, dict)
            and item.get("is_stepping_stone") is True
            and (item.get("eval") or {}).get("crash_count", 0) == 0
        ]
        return sanitize_snapshot(stones[-self._max_stones :], path="stepping_stones")
