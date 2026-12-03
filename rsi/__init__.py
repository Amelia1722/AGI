"""NEURO-RSI: Domain-Agnostic Recursive Self-Improvement Core (`rsi/`).

Strictly independent from `app/` and zero modifications to frozen Step 1-5B files.
Phase R0 implements the immutable constitutional kernel, domain-agnostic task protocol,
Tier 0-3 Rule-Family Hold-out math/algorithm crucible, and minimal seed genome G_0.
"""

from rsi.task_protocol import (
    ArenaSplit,
    ArenaTask,
    BlindTaskView,
    CounterexampleTrace,
    ExamplePair,
    FailureCategory,
    FalsificationMode,
    FalsificationSignal,
    HiddenOracleSpec,
    TaskBudget,
    VerificationVerdict,
)

__all__ = [
    "ArenaSplit",
    "ArenaTask",
    "BlindTaskView",
    "CounterexampleTrace",
    "ExamplePair",
    "FailureCategory",
    "FalsificationMode",
    "FalsificationSignal",
    "HiddenOracleSpec",
    "TaskBudget",
    "VerificationVerdict",
]
