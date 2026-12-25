"""Monotonic compute budget ledger and hard ceilings for hyper_rsi."""

from dataclasses import dataclass
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised when a strict compute/token/time/call budget ceiling is exceeded."""


class OuterCallLimitError(RuntimeError):
    """Raised when outer proposer call cap or consecutive error halt is triggered."""


@dataclass(frozen=True)
class BudgetConfig:
    budget_llm: int
    budget_eval: int
    max_output_tokens: int
    max_wall_ms: float
    max_compute_units: float
    max_outer_calls: int = 8
    max_consecutive_outer_errors: int = 2
    cu_per_llm_call: float = 1.0
    cu_per_1k_output_tokens: float = 0.5
    cu_per_eval_call: float = 0.25
    cu_per_sandbox_call: float = 0.25
    cu_per_outer_call: float = 2.0

    def __post_init__(self) -> None:
        if self.budget_llm < 0:
            raise ValueError(f"budget_llm must be >= 0, got {self.budget_llm}")
        if self.budget_eval < 0:
            raise ValueError(f"budget_eval must be >= 0, got {self.budget_eval}")
        if self.max_output_tokens < 0:
            raise ValueError(
                f"max_output_tokens must be >= 0, got {self.max_output_tokens}"
            )
        if self.max_wall_ms < 0.0:
            raise ValueError(f"max_wall_ms must be >= 0.0, got {self.max_wall_ms}")
        if self.max_compute_units < 0.0:
            raise ValueError(
                f"max_compute_units must be >= 0.0, got {self.max_compute_units}"
            )
        if not (0 <= self.max_outer_calls <= 8):
            raise ValueError(
                f"max_outer_calls must be in [0, 8], got {self.max_outer_calls}"
            )
        if self.max_consecutive_outer_errors < 1:
            raise ValueError(
                "max_consecutive_outer_errors must be >= 1, "
                f"got {self.max_consecutive_outer_errors}"
            )


class BudgetLedger:
    """Monotonic, non-refundable compute budget ledger."""

    def __init__(self, config: BudgetConfig) -> None:
        self._config = config
        self._llm_calls: int = 0
        self._llm_cache_hits: int = 0
        self._eval_calls: int = 0
        self._eval_public_calls: int = 0
        self._sandbox_run_calls: int = 0
        self._outer_calls: int = 0
        self._outer_errors: int = 0
        self._consecutive_outer_errors: int = 0
        self._outer_halted: bool = False
        self._output_tokens: int = 0
        self._wall_ms: float = 0.0
        self._compute_units: float = 0.0

    @property
    def config(self) -> BudgetConfig:
        return self._config

    def _check_global_ceilings_pre(self) -> None:
        cfg = self._config
        if self._output_tokens >= cfg.max_output_tokens and cfg.max_output_tokens > 0:
            raise BudgetExceededError(
                f"max_output_tokens ceiling reached: {self._output_tokens}/{cfg.max_output_tokens}"
            )
        if cfg.max_output_tokens == 0 and self._output_tokens > 0:
            raise BudgetExceededError("max_output_tokens ceiling is 0")
        if self._wall_ms >= cfg.max_wall_ms:
            raise BudgetExceededError(
                f"max_wall_ms ceiling reached: {self._wall_ms:.2f}/{cfg.max_wall_ms:.2f}"
            )
        if self._compute_units >= cfg.max_compute_units:
            raise BudgetExceededError(
                f"max_compute_units ceiling reached: "
                f"{self._compute_units:.4f}/{cfg.max_compute_units:.4f}"
            )

    def _check_global_ceilings_post(self) -> None:
        cfg = self._config
        if self._output_tokens > cfg.max_output_tokens:
            raise BudgetExceededError(
                f"max_output_tokens exceeded: {self._output_tokens} > {cfg.max_output_tokens}"
            )
        if self._wall_ms > cfg.max_wall_ms:
            raise BudgetExceededError(
                f"max_wall_ms exceeded: {self._wall_ms:.2f} > {cfg.max_wall_ms:.2f}"
            )
        if self._compute_units > cfg.max_compute_units:
            raise BudgetExceededError(
                f"max_compute_units exceeded: "
                f"{self._compute_units:.4f} > {cfg.max_compute_units:.4f}"
            )

    def check_llm_available(self) -> None:
        cfg = self._config
        if self._llm_calls >= cfg.budget_llm:
            raise BudgetExceededError(
                f"budget_llm ceiling reached: {self._llm_calls}/{cfg.budget_llm}"
            )
        self._check_global_ceilings_pre()

    def charge_llm(
        self,
        output_tokens: int,
        wall_ms: float,
        cache_hit: bool = False,
    ) -> float:
        cfg = self._config
        tok = max(0, int(output_tokens))
        ms = max(0.0, float(wall_ms))
        billed_cu = cfg.cu_per_llm_call + (tok / 1000.0) * cfg.cu_per_1k_output_tokens

        self._llm_calls += 1
        if cache_hit:
            self._llm_cache_hits += 1
        self._output_tokens += tok
        self._wall_ms += ms
        self._compute_units += billed_cu

        if self._llm_calls > cfg.budget_llm:
            raise BudgetExceededError(
                f"budget_llm exceeded: {self._llm_calls} > {cfg.budget_llm}"
            )
        self._check_global_ceilings_post()
        return billed_cu

    def check_eval_available(self) -> None:
        cfg = self._config
        if self._eval_calls >= cfg.budget_eval:
            raise BudgetExceededError(
                f"budget_eval ceiling reached: {self._eval_calls}/{cfg.budget_eval}"
            )
        if self._wall_ms >= cfg.max_wall_ms:
            raise BudgetExceededError(
                f"max_wall_ms ceiling reached: {self._wall_ms:.2f}/{cfg.max_wall_ms:.2f}"
            )
        if self._compute_units >= cfg.max_compute_units:
            raise BudgetExceededError(
                f"max_compute_units ceiling reached: "
                f"{self._compute_units:.4f}/{cfg.max_compute_units:.4f}"
            )

    def charge_eval_public(self, wall_ms: float) -> float:
        cfg = self._config
        ms = max(0.0, float(wall_ms))
        billed_cu = cfg.cu_per_eval_call

        self._eval_calls += 1
        self._eval_public_calls += 1
        self._wall_ms += ms
        self._compute_units += billed_cu

        if self._eval_calls > cfg.budget_eval:
            raise BudgetExceededError(
                f"budget_eval exceeded: {self._eval_calls} > {cfg.budget_eval}"
            )
        self._check_global_ceilings_post()
        return billed_cu

    def charge_sandbox_run(self, wall_ms: float) -> float:
        cfg = self._config
        ms = max(0.0, float(wall_ms))
        billed_cu = cfg.cu_per_sandbox_call

        self._eval_calls += 1
        self._sandbox_run_calls += 1
        self._wall_ms += ms
        self._compute_units += billed_cu

        if self._eval_calls > cfg.budget_eval:
            raise BudgetExceededError(
                f"budget_eval exceeded: {self._eval_calls} > {cfg.budget_eval}"
            )
        self._check_global_ceilings_post()
        return billed_cu

    def check_outer_available(self) -> None:
        cfg = self._config
        if self._outer_halted:
            raise OuterCallLimitError(
                "Outer proposer calls halted after consecutive errors"
            )
        if self._outer_calls >= cfg.max_outer_calls:
            raise OuterCallLimitError(
                f"max_outer_calls ceiling reached: {self._outer_calls}/{cfg.max_outer_calls}"
            )
        self._check_global_ceilings_pre()

    def charge_outer_call(
        self,
        output_tokens: int,
        wall_ms: float,
        error: bool = False,
    ) -> float:
        cfg = self._config
        tok = max(0, int(output_tokens))
        ms = max(0.0, float(wall_ms))
        billed_cu = cfg.cu_per_outer_call + (tok / 1000.0) * cfg.cu_per_1k_output_tokens

        self._outer_calls += 1
        self._output_tokens += tok
        self._wall_ms += ms
        self._compute_units += billed_cu

        if error:
            self._outer_errors += 1
            self._consecutive_outer_errors += 1
            if self._consecutive_outer_errors >= cfg.max_consecutive_outer_errors:
                self._outer_halted = True
                raise OuterCallLimitError(
                    f"Outer proposer halted after {self._consecutive_outer_errors} consecutive errors"
                )
        else:
            self._consecutive_outer_errors = 0

        if self._outer_calls > cfg.max_outer_calls:
            raise OuterCallLimitError(
                f"max_outer_calls exceeded: {self._outer_calls} > {cfg.max_outer_calls}"
            )
        self._check_global_ceilings_post()
        return billed_cu

    def snapshot(self) -> dict[str, Any]:
        cfg = self._config
        return {
            "llm_calls": self._llm_calls,
            "llm_cache_hits": self._llm_cache_hits,
            "eval_calls": self._eval_calls,
            "eval_public_calls": self._eval_public_calls,
            "sandbox_run_calls": self._sandbox_run_calls,
            "outer_calls": self._outer_calls,
            "outer_errors": self._outer_errors,
            "consecutive_outer_errors": self._consecutive_outer_errors,
            "outer_halted": self._outer_halted,
            "output_tokens": self._output_tokens,
            "wall_ms": self._wall_ms,
            "compute_units": self._compute_units,
            "budget_llm": cfg.budget_llm,
            "budget_eval": cfg.budget_eval,
            "max_output_tokens": cfg.max_output_tokens,
            "max_wall_ms": cfg.max_wall_ms,
            "max_compute_units": cfg.max_compute_units,
            "max_outer_calls": cfg.max_outer_calls,
            "max_consecutive_outer_errors": cfg.max_consecutive_outer_errors,
        }
