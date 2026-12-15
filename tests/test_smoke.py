"""Minimal smoke test for Neuro world model (`FactorizedCIBRSSM` + `LatentEFEHeads`).

Verifies within 5-10 seconds:
1. Forward & loss contain no NaN/Inf.
2. Gradients reach all trainable parameters cleanly.
3. When CUDA is available, peak VRAM stays <= 5,632 MiB (RTX 3080 budget).
"""

from __future__ import annotations

import torch

from world_model.factorized_rssm import FactorizedCIBRSSM, RSSMConfig, compute_cib_rssm_loss
from world_model.latent_efe_heads import EFEHeadsConfig, LatentEFEHeads, concat_endo_state

MAX_VRAM_MIB = 5632.0


def test_neuro_world_model_smoke() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    rssm_cfg = RSSMConfig()
    rssm = FactorizedCIBRSSM(rssm_cfg).to(device)
    efe_heads = LatentEFEHeads(
        endo_flat_dim=rssm.endo_flat_dim,
        deter_dim=rssm_cfg.deter_dim,
        n_actions=rssm_cfg.n_actions,
        cfg=EFEHeadsConfig(),
    ).to(device)

    bsz, seq_len = 2, 3
    rgb_seq = torch.rand(bsz, seq_len, 3, 64, 64, device=device)
    act_seq = torch.randint(0, rssm_cfg.n_actions, (bsz, seq_len - 1), device=device)

    out = rssm.forward_sequence(rgb_seq, act_seq, deterministic=False)
    rssm_loss, _ = compute_cib_rssm_loss(out, rgb_seq, act_seq, rssm_cfg)

    for key, tensor in out.items():
        assert torch.isfinite(tensor).all(), f"Non-finite value in RSSM output '{key}'"
    assert torch.isfinite(rssm_loss).all(), "Non-finite RSSM loss"

    # Exercise LatentEFEHeads on endogenous state (z_endo, h)
    h0 = rssm.init_state(bsz, device=device)
    h1 = rssm.transition_step(out["z_endo"][:, 0], act_seq[:, 0], h0)
    feat = concat_endo_state(out["z_endo"][:, 1], h1)
    rew = efe_heads.predict_reward(feat)
    cont = efe_heads.predict_continue_logit(feat)
    val = efe_heads.predict_value(feat)
    pol = efe_heads.policy_logits(feat)

    for name, tensor in (("reward", rew), ("continue", cont), ("value", val), ("policy", pol)):
        assert torch.isfinite(tensor).all(), f"Non-finite value in EFE head '{name}'"

    total_loss = rssm_loss + (rew.pow(2).mean() + cont.pow(2).mean() + val.pow(2).mean() + pol.pow(2).mean())
    assert torch.isfinite(total_loss).all(), "Non-finite total loss"

    rssm.zero_grad(set_to_none=True)
    efe_heads.zero_grad(set_to_none=True)
    total_loss.backward()

    for model_name, model in (("FactorizedCIBRSSM", rssm), ("LatentEFEHeads", efe_heads)):
        trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert trainable_params, f"No trainable parameters in {model_name}"
        for name, param in trainable_params:
            assert param.grad is not None, f"Missing gradient for {model_name}.{name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {model_name}.{name}"

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
        assert peak_alloc_mib <= MAX_VRAM_MIB, f"Peak allocated VRAM {peak_alloc_mib:.1f} MiB > {MAX_VRAM_MIB} MiB"
        assert peak_reserved_mib <= MAX_VRAM_MIB, f"Peak reserved VRAM {peak_reserved_mib:.1f} MiB > {MAX_VRAM_MIB} MiB"
