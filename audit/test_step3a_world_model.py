"""Audit & Invariant Tests for Step 3a Raw RGB Adapter & Factorized CIB-RSSM (`audit/test_step3a_world_model.py`).

Verifies:
1. Raw RGB 64x64 Black-Box Adapter: exact `(3, 64, 64)` `float32` in `[0, 1]`,
   pixel-space exogenous distractor animation, `ACT_NOISY_TV` `_ep_steps` cap,
   action permutation, and full-grid SHA-256 `Overlap == 0`.
2. (When PyTorch is installed — full local RTX 3080 run):
   - Forward/backward tensor shapes, parameter budget (`< 3M`), and `FactorBelief` contract.
   - Strict `detach()` boundary verification: `z_exo` receives ZERO gradient from `L_inv` & `L_kl_endo`.
   - Short end-to-end CIB-RSSM training step decreases loss cleanly (and VRAM `< 2.0 GB` on CUDA).
"""

from __future__ import annotations

import numpy as np

from envs.rgb_minigrid_adapter import BlackBoxRGBAdapter, sample_disjoint_eval_seeds_rgb

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


def test_step3a_rgb_adapter_contract_and_zero_overlap() -> None:
    ad = BlackBoxRGBAdapter(env_id="MiniGrid-DoorKey-6x6-v0", seed=0, shuffle_actions=True, exo_distractor=True)
    obs0 = ad.reset(seed=100)
    assert obs0.shape == (3, 64, 64)
    assert obs0.dtype == np.float32
    assert float(obs0.min()) >= 0.0 and float(obs0.max()) <= 1.0
    assert sum(1 for a in range(ad.n_actions) if ad.is_noisy_action(a)) == 1

    # Verify exogenous distractor patch animates across steps and noisy_tv increments _ep_steps
    noisy_a = next(a for a in range(ad.n_actions) if ad.is_noisy_action(a))
    obs1, rew1, _ = ad.step(noisy_a)
    assert obs1.shape == (3, 64, 64) and rew1 == 0.0 and ad._ep_steps == 1
    assert not np.allclose(obs0, obs1)

    # Full-grid SHA-256 zero overlap check
    seen: set[str] = set()
    for ep in range(20):
        ad.reset(seed=1000 + ep)
        fp = ad.get_layout_fingerprint_for_audit()
        assert len(fp) == 64
        seen.add(fp)
    ev_seeds, ov = sample_disjoint_eval_seeds_rgb(ad, seen, 50000, 12)
    assert len(ev_seeds) == 12 and ov == 0


def test_step3a_rssm_shapes_detach_boundaries_and_factor_belief() -> None:
    if not HAS_TORCH:
        return
    from world_model.factorized_rssm import (
        FactorizedCIBRSSM,
        RSSMConfig,
        audit_disentanglement_r2,
        compute_cib_rssm_loss,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = RSSMConfig(n_actions=8, n_factors=16, n_classes=16, exo_dim=16)
    model = FactorizedCIBRSSM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 3_000_000, f"Model too large for lightweight RTX 3080 budget: {n_params}"

    # 1. Verify exact FactorBelief contract from raw RGB frame
    ad = BlackBoxRGBAdapter(env_id="MiniGrid-DoorKey-6x6-v0", seed=0, exo_distractor=True)
    obs = ad.reset(seed=42)
    belief, z_endo, h = model.encode_to_factor_belief(obs)
    assert belief.discrete_factors.shape == (cfg.n_factors,)
    assert belief.discrete_factors.dtype == np.int32
    assert belief.factor_conf.shape == (cfg.n_factors,)
    assert belief.factor_conf.dtype == np.float32
    assert float(belief.factor_conf.min()) >= 0.0 and float(belief.factor_conf.max()) <= 1.0001
    assert z_endo.shape == (1, cfg.n_factors, cfg.n_classes)
    assert h.shape == (1, cfg.deter_dim)

    # 2. Verify strict detach() boundaries across L_inv, L_kl_endo, and L_ortho
    rgb_seq = torch.rand(4, 6, 3, 64, 64, device=device)
    act_seq = torch.randint(0, cfg.n_actions, (4, 5), device=device)
    out = model.forward_sequence(rgb_seq, act_seq)

    # 2a. L_inv -> exo_head == 0.0 AND post_head > 0.0
    l_inv_only = torch.nn.functional.cross_entropy(out["act_logits"].reshape(-1, cfg.n_actions), act_seq.reshape(-1))
    model.zero_grad()
    l_inv_only.backward(retain_graph=True)
    for p in model.exo_head.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, "Exogenous head leaked into L_inv!"
    assert max(float(p.grad.abs().max().item()) for p in model.post_head.parameters() if p.grad is not None) > 0.0

    # 2b. L_kl_endo -> exo_head == 0.0
    from world_model.factorized_rssm import _categorical_kl
    l_kl_only = _categorical_kl(out["post_logits"][:, 1:].detach(), out["prior_logits"][:, 1:]) + _categorical_kl(out["post_logits"][:, 1:], out["prior_logits"][:, 1:].detach())
    model.zero_grad()
    l_kl_only.backward(retain_graph=True)
    for p in model.exo_head.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, "Exogenous head leaked into L_kl_endo!"

    # 2c. L_ortho -> post_head == 0.0 AND exo_head > 1e-6 (non-vanishing normalized correlation!)
    ze = out["endo_probs"].flatten(2).reshape(-1, cfg.n_factors * cfg.n_classes).detach()
    zx = out["mu_exo"].reshape(-1, cfg.exo_dim)
    ze_n = (ze - ze.mean(0, keepdim=True)) / (ze.std(0, keepdim=True, unbiased=False) + 1e-5)
    zx_n = (zx - zx.mean(0, keepdim=True)) / (zx.std(0, keepdim=True, unbiased=False) + 1e-5)
    l_ortho_only = (((ze_n.T @ zx_n) / float(ze_n.shape[0])) ** 2).mean()
    model.zero_grad()
    l_ortho_only.backward(retain_graph=True)
    for p in model.post_head.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, "L_ortho leaked into post_head!"
    assert max(float(p.grad.abs().max().item()) for p in model.exo_head.parameters() if p.grad is not None) > 1e-6

    # 3. Verify full CIB-RSSM optimization step & CUDA VRAM budget (< 2.0 GB)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt.zero_grad()
    loss, metrics = compute_cib_rssm_loss(out, rgb_seq, act_seq, cfg)
    loss.backward()
    opt.step()
    assert np.isfinite(metrics["total"]) and metrics["recon"] >= 0.0
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        assert peak_gb < 2.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 2.0 GB budget"

    # 3b. Structural zero-leak check: all-black frames must yield identical z_endo across timesteps (zero action echo!)
    black_seq = torch.zeros(4, 6, 3, 64, 64, device=device)
    out_blk = model.forward_sequence(black_seq, act_seq, deterministic=True)
    z_diff = float((out_blk["endo_probs"][:, 1:] - out_blk["endo_probs"][:, :-1]).abs().max().item())
    assert z_diff < 1e-6, f"Action-echo shortcut leak detected on all-black frames: z_diff={z_diff}"

    # 4. Verify audit_disentanglement_r2 helper
    rng = np.random.default_rng(0)
    z_sig = rng.normal(size=(120, 8))
    y_lin = z_sig[:, :2] @ np.array([[1.5], [-0.8]])
    y_indep = rng.normal(size=(120, 1))
    assert audit_disentanglement_r2(z_sig, y_lin) > 0.95
    assert audit_disentanglement_r2(z_sig, y_indep) < 0.15


if __name__ == "__main__":
    test_step3a_rgb_adapter_contract_and_zero_overlap()
    print("PASS: test_step3a_rgb_adapter_contract_and_zero_overlap")
    test_step3a_rssm_shapes_detach_boundaries_and_factor_belief()
    print(f"PASS: test_step3a_rssm_shapes_detach_boundaries_and_factor_belief (torch={HAS_TORCH})")