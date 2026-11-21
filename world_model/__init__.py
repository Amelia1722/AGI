"""NEURO-AIF Step 3 World Model Package."""

from world_model.factorized_rssm import (
    FactorizedCIBRSSM,
    RSSMConfig,
    audit_disentanglement_r2,
    compute_cib_rssm_loss,
)

__all__ = [
    "FactorizedCIBRSSM",
    "RSSMConfig",
    "audit_disentanglement_r2",
    "compute_cib_rssm_loss",
]