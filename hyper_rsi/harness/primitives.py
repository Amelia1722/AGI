"""Fixed PrimitivesABI, HarnessPrimitives implementation, and strict schema assertions."""

import time
from typing import Any, Protocol

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary, EvalLeakError
from hyper_rsi.harness.budget import BudgetLedger
from hyper_rsi.harness.outer import OuterPrimitivesRuntime, RecursiveOuterCallError
from hyper_rsi.harness.sandbox import (
    Win32JobSandbox,
    eval_public_code,
    sandbox_run_script,
)


class DisabledPrimitiveError(RuntimeError):
    """Raised when a primitive (e.g. sandbox_run in ABL-no-sandbox) is disabled."""


class LLMBackendProtocol(Protocol):
    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]: ...


class PrimitivesABI(Protocol):
    def llm_call(
        self, prompt: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]: ...
    def eval_public(
        self, candidate_code: str, task_view: dict[str, Any]
    ) -> dict[str, Any]: ...
    def sandbox_run(
        self,
        script: str,
        inputs: dict[str, Any] | None = None,
        limits: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def outer_llm_call(
        self, prompt: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]: ...
    def eval_candidate_agent(
        self, code: str, split_view: dict[str, Any]
    ) -> dict[str, Any]: ...


REQUIRED_SCHEMA_KEYS: dict[str, dict[str, tuple[type, ...]]] = {
    "llm_call": {
        "text": (str,),
        "finish_reason": (str,),
        "truncated": (bool,),
        "prompt_tokens": (int,),
        "output_tokens": (int,),
        "wall_ms": (int, float),
        "cache_hit": (bool,),
        "billed_cu": (int, float),
    },
    "eval_public": {
        "passed": (bool,),
        "passed_count": (int,),
        "total_count": (int,),
        "error_type": (str, type(None)),
        "error_line": (int, type(None)),
        "stderr_tail": (str,),
        "wall_ms": (int, float),
        "timed_out": (bool,),
    },
    "sandbox_run": {
        "ok": (bool,),
        "stdout": (str,),
        "stderr": (str,),
        "exit_code": (int,),
        "wall_ms": (int, float),
        "timed_out": (bool,),
        "peak_mem_mb": (int, float),
    },
    "outer_llm_call": {
        "text": (str,),
        "prompt_sha256": (str,),
        "response_sha256": (str,),
        "tool_call_count": (int,),
        "eval_leak_clean": (bool,),
        "isolation_verified": (bool,),
        "output_tokens": (int,),
        "wall_ms": (int, float),
    },
    "eval_candidate_agent": {
        "valid_ast": (bool,),
        "ast_error": (str, type(None)),
        "pass_rate": (int, float),
        "passed_count": (int,),
        "total_count": (int,),
        "trunc_rate": (int, float),
        "timeouts": (int,),
        "ledger_entry_id": (str,),
        "best_verified_updated": (bool,),
        "compute_units": (int, float),
    },
    "solve_telemetry": {
        "llm_calls": (int,),
        "output_tokens": (int,),
        "eval_public_calls": (int,),
        "sandbox_run_calls": (int,),
        "state_reads": (int,),
        "state_writes": (int,),
        "restarts": (int,),
        "refutation_fixes": (int,),
        "wall_ms": (int, float),
        "stop_reason": (str,),
    },
    "meta_telemetry": {
        "outer_llm_calls": (int,),
        "candidate_evals": (int,),
        "sandbox_probes": (int,),
        "ast_diff_nodes": (int,),
        "control_flow_novelty": (int,),
        "temporary_regression": (bool,),
        "wall_ms": (int, float),
        "decision_reason": (str,),
    },
    "eval_ledger_view_entry": {
        "entry_id": (str,),
        "generation": (int,),
        "candidate_sha256": (str,),
        "split_name": (str,),
        "pass_rate": (int, float),
        "passed_count": (int,),
        "total_count": (int,),
        "trunc_rate": (int, float),
        "timeouts": (int,),
        "compute_units": (int, float),
        "ast_novelty_count": (int,),
        "is_best_verified": (bool,),
        "timestamp_utc": (str,),
    },
    "task_view": {
        "task_id": (str,),
        "domain": (str,),
        "prompt": (str,),
        "entry_point": (str,),
        "io_mode": (str,),
        "public_tests": (list,),
        "time_limit_ms": (int,),
        "memory_limit_mb": (int,),
        "metadata": (dict,),
    },
    "meta_history_entry": {
        "generation": (int,),
        "parent_sha256": (str,),
        "child_sha256": (str,),
        "accepted_as_best": (bool,),
        "score_before": (int, float),
        "score_after": (int, float),
        "failure_summary": (dict,),
        "meta_telemetry": (dict,),
    },
}


def assert_schema_keys(schema_name: str, payload: dict[str, Any]) -> None:
    """Assert exact required keys and value types for a named schema."""
    if schema_name not in REQUIRED_SCHEMA_KEYS:
        raise KeyError(f"Unknown schema_name: {schema_name!r}")
    if not isinstance(payload, dict):
        raise TypeError(f"Schema {schema_name!r} payload must be dict, got {type(payload).__name__}")
    spec = REQUIRED_SCHEMA_KEYS[schema_name]
    expected_keys = set(spec.keys())
    actual_keys = set(payload.keys())
    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys
    if missing or extra:
        raise ValueError(
            f"Schema {schema_name!r} key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    for key, allowed_types in spec.items():
        val = payload[key]
        if type(None) not in allowed_types and val is None:
            raise ValueError(f"Schema {schema_name!r} key {key!r} must not be None")
        # In Python bool is a subclass of int; distinguish explicitly when bool is not allowed
        if isinstance(val, bool) and bool not in allowed_types:
            raise TypeError(
                f"Schema {schema_name!r} key {key!r} expected {allowed_types}, got bool"
            )
        if not isinstance(val, allowed_types):
            raise TypeError(
                f"Schema {schema_name!r} key {key!r} expected {allowed_types}, got {type(val).__name__}"
            )
    if schema_name == "task_view":
        if payload["io_mode"] not in (
            "leetcode_solution",
            "standalone_func",
            "track_a_problem",
        ):
            raise ValueError(
                f"Schema 'task_view' invalid io_mode: {payload['io_mode']!r}"
            )
    elif schema_name == "meta_history_entry":
        fs = payload["failure_summary"]
        for fk, fv in fs.items():
            if not isinstance(fk, str):
                raise TypeError(
                    f"Schema 'meta_history_entry' failure_summary key must be str, got {type(fk).__name__}"
                )
            if isinstance(fv, bool) or not isinstance(fv, int):
                raise TypeError(
                    f"Schema 'meta_history_entry' failure_summary[{fk!r}] must be int, got {type(fv).__name__}"
                )
        assert_schema_keys("meta_telemetry", payload["meta_telemetry"])


class HarnessPrimitives:
    """Concrete PrimitivesABI backed by BudgetLedger, Win32JobSandbox, and OuterPrimitivesRuntime."""

    def __init__(
        self,
        *,
        llm_backend: LLMBackendProtocol,
        budget: BudgetLedger,
        sandbox: Win32JobSandbox,
        ast_guard: ASTSafetyBoundary,
        outer_runtime: OuterPrimitivesRuntime | None = None,
        allow_outer: bool = False,
        disable_sandbox_run: bool = False,
    ) -> None:
        self._llm_backend = llm_backend
        self._budget = budget
        self._sandbox = sandbox
        self._ast_guard = ast_guard
        self._allow_outer = bool(allow_outer)
        self._outer_runtime = outer_runtime if self._allow_outer else None
        self._disable_sandbox_run = bool(disable_sandbox_run)
        self._llm_call_count: int = 0
        self._llm_truncated_count: int = 0

    @property
    def llm_call_count(self) -> int:
        return self._llm_call_count

    @property
    def llm_truncated_count(self) -> int:
        return self._llm_truncated_count

    def as_isolated_facade(self) -> Any:
        """Return a closure-backed PrimitivesABI facade exposing zero internal attributes."""
        return create_isolated_primitives_facade(self)

    def llm_call(
        self,
        prompt: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        leaks = self._ast_guard.scan_eval_leak(prompt)
        if leaks:
            raise EvalLeakError(
                f"Eval leak detected in llm_call prompt: {', '.join(leaks)}"
            )
        self._budget.check_llm_available()
        eff_params = dict(params or {})
        t0 = time.perf_counter()
        raw = self._llm_backend.generate(prompt, eff_params)
        wall_ms = float(raw.get("wall_ms", (time.perf_counter() - t0) * 1000.0))
        output_tokens = int(raw.get("output_tokens", 0))
        prompt_tokens = int(raw.get("prompt_tokens", 0))
        cache_hit = bool(raw.get("cache_hit", False))
        truncated = bool(raw.get("truncated", False))
        self._llm_call_count += 1
        if truncated:
            self._llm_truncated_count += 1
        billed_cu = self._budget.charge_llm(
            output_tokens=output_tokens,
            wall_ms=wall_ms,
            cache_hit=cache_hit,
        )
        result = {
            "text": str(raw.get("text", "")),
            "finish_reason": str(raw.get("finish_reason", "stop")),
            "truncated": truncated,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "wall_ms": wall_ms,
            "cache_hit": cache_hit,
            "billed_cu": float(billed_cu),
        }
        assert_schema_keys("llm_call", result)
        return result

    def eval_public(
        self,
        candidate_code: str,
        task_view: dict[str, Any],
    ) -> dict[str, Any]:
        self._budget.check_eval_available()
        res = eval_public_code(candidate_code, task_view, self._sandbox)
        self._budget.charge_eval_public(res["wall_ms"])
        assert_schema_keys("eval_public", res)
        return res

    def sandbox_run(
        self,
        script: str,
        inputs: dict[str, Any] | None = None,
        limits: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._budget.check_eval_available()
        if self._disable_sandbox_run:
            self._budget.charge_sandbox_run(0.0)
            raise DisabledPrimitiveError(
                "sandbox_run is disabled in this configuration (ABL-no-sandbox)"
            )
        res = sandbox_run_script(script, inputs, limits, self._sandbox)
        self._budget.charge_sandbox_run(res["wall_ms"])
        assert_schema_keys("sandbox_run", res)
        return res

    def outer_llm_call(
        self,
        prompt: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._allow_outer or self._outer_runtime is None:
            raise RecursiveOuterCallError(
                "outer_llm_call is not permitted in this execution context"
            )
        res = self._outer_runtime.outer_llm_call(prompt, params)
        assert_schema_keys("outer_llm_call", res)
        return res

    def eval_candidate_agent(
        self,
        code: str,
        split_view: dict[str, Any],
    ) -> dict[str, Any]:
        if not self._allow_outer or self._outer_runtime is None:
            raise RecursiveOuterCallError(
                "eval_candidate_agent is not permitted in this execution context"
            )
        res = self._outer_runtime.eval_candidate_agent(code, split_view)
        assert_schema_keys("eval_candidate_agent", res)
        return res


def create_isolated_primitives_facade(primitives: HarnessPrimitives) -> Any:
    """Create a closure-backed PrimitivesABI object with no accessible internal attributes."""

    class _IsolatedPrimitivesFacade:
        __slots__ = ()

        def llm_call(
            self, prompt: str, params: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            return primitives.llm_call(prompt, params)

        def eval_public(
            self, candidate_code: str, task_view: dict[str, Any]
        ) -> dict[str, Any]:
            return primitives.eval_public(candidate_code, task_view)

        def sandbox_run(
            self,
            script: str,
            inputs: dict[str, Any] | None = None,
            limits: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            return primitives.sandbox_run(script, inputs, limits)

        def outer_llm_call(
            self, prompt: str, params: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            return primitives.outer_llm_call(prompt, params)

        def eval_candidate_agent(
            self, code: str, split_view: dict[str, Any]
        ) -> dict[str, Any]:
            return primitives.eval_candidate_agent(code, split_view)

    return _IsolatedPrimitivesFacade()
