"""NEURO-RSI Domain-Agnostic Task, Blind Protocol, Counterexample & Complexity Interface (`rsi/task_protocol.py`).

ZERO domain-specific vocabulary, ZERO hardcoded problem-family logic, ZERO `app/` dependencies.
Enforces the Blind Protocol: solvers, genomes, and mutation proposers ONLY ever receive
`BlindTaskView` (opaque task_id, structural I/O schema, finite train examples, and execution budget) —
NEVER rule-family labels, domain hints, OOD test cases, or formal verification oracles (`EvalLeak == 0`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class FailureCategory(str, Enum):
    """Canonical 4-type causal failure taxonomy (+ PASS, SYNTAX_OR_SHIELD, and PROPOSER_TIMEOUT)."""

    PASS = "PASS"
    SYNTAX_OR_SHIELD = "SYNTAX_OR_SHIELD"
    PROPOSER_TIMEOUT = "PROPOSER_TIMEOUT"
    EXPRESSIVITY_GAP = "EXPRESSIVITY_GAP"
    SEARCH_EXPLOSION = "SEARCH_EXPLOSION"
    OVERFIT_FALSIFIED = "OVERFIT_FALSIFIED"
    BLIND_SPOT = "BLIND_SPOT"


class FalsificationMode(str, Enum):
    """Domain-agnostic falsification mode spanning strict (R0-R2) and probabilistic (R3.5+) worlds."""

    EXACT_REFUTATION = "EXACT_REFUTATION"
    STATISTICAL_RESIDUAL = "STATISTICAL_RESIDUAL"


@dataclass(frozen=True)
class ExamplePair:
    """Single canonical input/output observation pair."""

    inp: Any
    out: Any


@dataclass(frozen=True)
class TaskBudget:
    """Strict resource & complexity envelope enforced inside the OS-isolated sandbox."""

    timeout_sec: float = 2.0
    max_memory_mb: int = 256
    max_case_ms: float = 400.0
    max_eval_calls: int = 200


@dataclass(frozen=True)
class BlindTaskView:
    """Strict Blind Protocol view: the ONLY task payload ever exposed to solvers, genomes, or LLMs.

    Contains NO rule family name, NO domain terminology, NO hint strings, NO OOD cases, and NO oracle.
    """

    task_id: str
    tier: int
    input_schema: str
    train_examples: tuple[ExamplePair, ...]
    budget: TaskBudget = field(default_factory=TaskBudget)
    entrypoint: str = "solve"
    train_fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.train_fingerprint:
            raw = json.dumps(
                [(e.inp, e.out) for e in self.train_examples],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            object.__setattr__(self, "train_fingerprint", hashlib.sha256(raw).hexdigest()[:16])

    def to_blind_prompt_dict(self) -> dict[str, Any]:
        """Serialize strictly blind prompt payload (guaranteed zero oracle/family leakage)."""
        return {
            "task_id": self.task_id,
            "tier": self.tier,
            "input_schema": self.input_schema,
            "entrypoint": self.entrypoint,
            "budget": {
                "timeout_sec": self.budget.timeout_sec,
                "max_memory_mb": self.budget.max_memory_mb,
                "max_case_ms": self.budget.max_case_ms,
            },
            "train_examples": [{"input": e.inp, "output": e.out} for e in self.train_examples],
        }


@dataclass(frozen=True)
class HiddenOracleSpec:
    """Sealed evaluation specification visible ONLY to `rsi/constitution.py`."""

    task_id: str
    tier: int
    rule_family: str
    ood_cases: tuple[ExamplePair, ...]
    complexity_cases: tuple[ExamplePair, ...] = ()
    edge_cases: tuple[ExamplePair, ...] = ()
    z3_verifier_spec: dict[str, Any] | None = None
    oracle_fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.oracle_fingerprint:
            raw = json.dumps(
                {
                    "family": self.rule_family,
                    "ood": [(e.inp, e.out) for e in self.ood_cases],
                    "cx": [(e.inp, e.out) for e in self.complexity_cases],
                    "edge": [(e.inp, e.out) for e in self.edge_cases],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            object.__setattr__(self, "oracle_fingerprint", hashlib.sha256(raw).hexdigest()[:20])


@dataclass(frozen=True)
class ArenaTask:
    """Complete task bundle pairing the public `BlindTaskView` with the sealed `HiddenOracleSpec`."""

    view: BlindTaskView
    oracle: HiddenOracleSpec

    def __post_init__(self) -> None:
        if self.view.task_id != self.oracle.task_id:
            raise ValueError(f"Task ID mismatch: {self.view.task_id} != {self.oracle.task_id}")
        if self.view.tier != self.oracle.tier:
            raise ValueError(f"Tier mismatch for {self.view.task_id}: {self.view.tier} != {self.oracle.tier}")


@dataclass
class CounterexampleTrace:
    """Structured failure/counterexample trace returned by the Unforgeable Judge."""

    stage: str  # "train" | "ood" | "complexity" | "edge" | "z3_formal" | "shield"
    inp: Any
    expected: Any
    actual: Any
    detail: str = ""


@dataclass
class FalsificationSignal:
    """Unified falsification contract supporting both exact refutation (R0-R2) and statistical residual (R3.5+)."""

    task_id: str
    passed: bool
    failure_category: FailureCategory
    mode: FalsificationMode = FalsificationMode.EXACT_REFUTATION
    counterexamples: list[CounterexampleTrace] = field(default_factory=list)
    z3_proven: bool = False
    # Optional probabilistic fields (default None; populated only in STATISTICAL_RESIDUAL / Phase R3.5)
    proper_score_delta: float | None = None
    significance_p: float | None = None
    regime_shift_suspected: bool | None = None


@dataclass
class VerificationVerdict:
    """Immutable audit verdict produced strictly by `rsi/constitution.py`."""

    task_id: str
    tier: int
    passed: bool
    failure_category: FailureCategory
    train_passed: int
    train_total: int
    ood_passed: int
    ood_total: int
    complexity_passed: int
    complexity_total: int
    edge_passed: int = 0
    edge_total: int = 0
    z3_checked: bool = False
    z3_proven: bool = False
    z3_clean: bool = True
    z3_counterexample: dict[str, Any] | None = None
    os_job_isolated: bool = False
    blocked_by_shield: bool = False
    shield_reason: str = ""
    elapsed_ms: float = 0.0
    max_case_ms: float = 0.0
    counterexamples: list[CounterexampleTrace] = field(default_factory=list)

    def to_falsification_signal(self) -> FalsificationSignal:
        """Convert exact judge verdict into the domain-agnostic `FalsificationSignal` contract."""
        return FalsificationSignal(
            task_id=self.task_id,
            passed=self.passed,
            failure_category=self.failure_category,
            mode=FalsificationMode.EXACT_REFUTATION,
            counterexamples=list(self.counterexamples),
            z3_proven=self.z3_proven,
        )

    def to_public_train_feedback(self) -> dict[str, Any]:
        """Leak-safe diagnostic feedback containing ONLY train-stage errors (ZERO OOD/oracle leakage!)."""
        train_ces = [
            {"input": c.inp, "expected": c.expected, "actual": c.actual, "detail": c.detail}
            for c in self.counterexamples
            if c.stage in ("train", "shield")
        ][:3]
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "failure_category": self.failure_category.value,
            "train_passed": self.train_passed,
            "train_total": self.train_total,
            "blocked_by_shield": self.blocked_by_shield,
            "shield_reason": self.shield_reason,
            "train_counterexamples": train_ces,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass(frozen=True)
class ArenaSplit:
    """Strict separation between training rule families (Tier 0-1) and sealed OOD hold-out families (Tier 2-3)."""

    train_tasks: tuple[ArenaTask, ...]
    holdout_tasks: tuple[ArenaTask, ...]
    family_overlap: int
    fingerprint_overlap: int

    @property
    def all_tasks(self) -> tuple[ArenaTask, ...]:
        return self.train_tasks + self.holdout_tasks

    def assert_zero_overlap(self) -> None:
        if self.family_overlap != 0 or self.fingerprint_overlap != 0:
            raise AssertionError(
                f"Rule-Family Hold-out violation: family_overlap={self.family_overlap}, "
                f"fingerprint_overlap={self.fingerprint_overlap}"
            )


class AbstractArena(Protocol):
    """Domain-agnostic arena contract (allows Phase R3 zero-modification transfer to non-math worlds)."""

    def build_split(self, *, seed: int = 0) -> ArenaSplit: ...
