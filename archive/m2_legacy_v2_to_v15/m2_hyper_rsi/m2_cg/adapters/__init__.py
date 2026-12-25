"""Track A (non-LLM) and Track B (pure-function code synthesis) domain adapters for M2-CG."""

from m2_hyper_rsi.m2_cg.adapters.algo_adapter import (
    AlgoDomainAdapter,
    AlgoTask,
    default_algo_tasks,
)
from m2_hyper_rsi.m2_cg.adapters.code_adapter import (
    CodeDomainAdapter,
    CodeTask,
    MAX_BASE_PASS_RATE,
    MAX_TRUNCATION_RATE,
    MAX_VRAM_MIB,
    MIN_BASE_PASS_RATE,
    ModelQualificationResult,
    default_code_tasks,
    evaluate_model_qualification,
)

__all__ = [
    "AlgoDomainAdapter",
    "AlgoTask",
    "CodeDomainAdapter",
    "CodeTask",
    "MAX_BASE_PASS_RATE",
    "MAX_TRUNCATION_RATE",
    "MAX_VRAM_MIB",
    "MIN_BASE_PASS_RATE",
    "ModelQualificationResult",
    "default_algo_tasks",
    "default_code_tasks",
    "evaluate_model_qualification",
]
