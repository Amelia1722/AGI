"""ULLA: Unified Local Learning Architecture core package."""

from ulla.core import (
    KolenPollackLinear,
    SeparatedEligibilityTrace,
    ULLAConfig,
    VariationalMDLRegularizer,
    clip_update_norm,
    is_finite_tensor,
)
from ulla.curvature import (
    BlockKFACMemoryCurvature,
    CurvatureConfig,
    block_mdl_prune_indices,
    compute_true_fisher_output_blocks,
    prune_linear_pair_blocks,
    zero_contribution_grow_pair,
)
from ulla.gate import GateConfig, GateOutput, SurpriseChangePointGate
from ulla.serialization import (
    compute_file_sha256,
    load_module_checkpoint,
    load_ulla_checkpoint,
    save_module_checkpoint,
    save_ulla_checkpoint,
    verify_checkpoint_integrity,
)

__all__ = [
    "BlockKFACMemoryCurvature",
    "CurvatureConfig",
    "GateConfig",
    "GateOutput",
    "KolenPollackLinear",
    "SeparatedEligibilityTrace",
    "SurpriseChangePointGate",
    "ULLAConfig",
    "VariationalMDLRegularizer",
    "block_mdl_prune_indices",
    "clip_update_norm",
    "compute_file_sha256",
    "compute_true_fisher_output_blocks",
    "is_finite_tensor",
    "load_module_checkpoint",
    "load_ulla_checkpoint",
    "prune_linear_pair_blocks",
    "save_module_checkpoint",
    "save_ulla_checkpoint",
    "verify_checkpoint_integrity",
    "zero_contribution_grow_pair",
]
