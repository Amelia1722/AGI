"""Audit-Proof Invariant Tests for Step 3c End-to-End Raw RGB Latent EFE Control."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

from envs.rgb_minigrid_adapter import BlackBoxRGBAdapter


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in offline VM")
def test_step3c_gradient_isolation_zero_exo_and_detached_wm() -> None:
    """Verify EFE heads have ZERO gradient into `z_exo` and ZERO gradient into `FactorizedCIBRSSM`."""
    from world_model.factorized_rssm import FactorizedCIBRSSM, RSSMConfig
    from world_model.latent_efe_heads import (
        EFEHeadsConfig,
        LatentEFEHeads,
        compute_efe_heads_loss,
        fast_encode_z_endo_sequence,
        roll_h_sequence,
    )

    torch.manual_seed(0)
    r_cfg = RSSMConfig(n_actions=8)
    rssm = FactorizedCIBRSSM(r_cfg)
    heads = LatentEFEHeads(rssm.endo_flat_dim, r_cfg.deter_dim, r_cfg.n_actions, EFEHeadsConfig(imag_horizon=3))

    rgb_seq = torch.rand(4, 6, 3, 64, 64)
    act_seq = torch.randint(0, 8, (4, 5))
    rew_seq = torch.zeros(4, 5)
    rew_seq[:, -1] = 1.0
    epi_seq = torch.full((4, 5), 0.02)
    done_seq = torch.zeros(4, 5)
    done_seq[:, -1] = 1.0
    valid_mask = torch.ones(4, 5)
    valid_mask[0, 3:] = 0.0

    rssm.eval()
    out_det = rssm.forward_sequence(rgb_seq, act_seq, deterministic=True)
    z_fast = fast_encode_z_endo_sequence(rssm, rgb_seq, deterministic=True)
    assert torch.allclose(z_fast, out_det["z_endo"], atol=1e-5)

    rssm.train()
    out = rssm.forward_sequence(rgb_seq, act_seq, deterministic=False)
    h_seq = roll_h_sequence(rssm, out["z_endo"], act_seq)

    out["mu_exo"].retain_grad()
    out["z_endo"].retain_grad()

    rssm.zero_grad()
    heads.zero_grad()
    loss, metrics = compute_efe_heads_loss(
        rssm, heads, out["z_endo"], h_seq, act_seq, rew_seq, epi_seq, done_seq, valid_mask=valid_mask
    )
    loss.backward()

    exo_grad_norm = sum(p.grad.abs().sum().item() for p in rssm.exo_head.parameters() if p.grad is not None)
    assert exo_grad_norm == 0.0, f"z_exo leaked into EFE heads: grad_norm={exo_grad_norm}"
    assert out["mu_exo"].grad is None or float(out["mu_exo"].grad.abs().sum().item()) == 0.0

    wm_grad_norm = sum(p.grad.abs().sum().item() for p in rssm.parameters() if p.grad is not None)
    assert wm_grad_norm == 0.0, f"EFE loss leaked into RSSM weights: grad_norm={wm_grad_norm}"

    for name, mod in [
        ("reward_head", heads.reward_head),
        ("continue_head", heads.continue_head),
        ("value_head", heads.value_head),
        ("policy_head", heads.policy_head),
    ]:
        g_norm = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
        assert g_norm > 0.0, f"{name} received zero gradient!"

    assert np.isfinite(metrics["efe_total"])


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in offline VM")
def test_step3c_fp32_ortho_warmup_ambiguity_and_checkpoint() -> None:
    """Verify FP32 default, ortho warmup, ambiguity penalty, unpadded WM sampler, and checkpoint round-trip."""
    from core.rgb_latent_planner import EpisodeReplayBuffer, RGBLatentEFEPlanner, RGBLatentPlannerConfig
    from world_model.factorized_rssm import RSSMConfig
    from world_model.latent_efe_heads import EFEHeadsConfig

    default_cfg = RGBLatentPlannerConfig()
    assert default_cfg.use_bf16 is False, "WM updates must default to FP32"
    assert default_cfg.ortho_warmup_steps == 50
    assert default_cfg.ambiguity_weight > 0.0 and default_cfg.eval_ambiguity_penalty > 0.0

    buf = EpisodeReplayBuffer(n_actions=8, max_episodes=10, seed=0)
    buf.add_episode(
        np.full((5, 3, 64, 64), 0.99, dtype=np.float32),
        np.zeros(4, dtype=np.int64),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    buf.add_episode(
        np.full((13, 3, 64, 64), 0.25, dtype=np.float32),
        np.arange(12, dtype=np.int64) % 8,
        np.zeros(12, dtype=np.float32),
        np.zeros(12, dtype=np.float32),
        np.zeros(12, dtype=np.float32),
    )
    wm_b = buf.sample_wm_batch(batch_size=8, seq_len=8)
    assert wm_b["rgbs"].shape == (8, 8, 3, 64, 64)
    assert np.allclose(wm_b["rgbs"], 0.25), "sample_wm_batch must exclude short episodes that require padding!"

    ad = BlackBoxRGBAdapter(env_id="MiniGrid-Empty-Random-6x6-v0", seed=7, shuffle_actions=True, exo_distractor=True)
    planner = RGBLatentEFEPlanner(
        rssm_cfg=RSSMConfig(n_actions=8, lambda_ortho=2.0),
        efe_cfg=EFEHeadsConfig(imag_horizon=3),
        planner_cfg=RGBLatentPlannerConfig(
            seq_len=8, wm_batch_size=4, efe_batch_size=4, ortho_warmup_steps=2, use_bf16=False
        ),
        device="cpu",
        seed=7,
    )
    assert planner.effective_wm_cfg().lambda_ortho == 0.0
    assert planner._compute_ambiguity_cost(0.10) == 0.0  # zero before WM is trained

    for ep_seed in [10, 11]:
        obs = ad.reset(seed=ep_seed)
        planner.reset_episode()
        rgbs, acts, rews, epis, dones = [obs], [], [], [], []
        for _ in range(12):
            a, belief, _ = planner.select_action(obs, eval_mode=False, explore_only=False)
            assert belief.discrete_factors.shape == (16,)
            assert 0 <= a < 8
            nobs, r, d = ad.step(a)
            epi_t = planner.score_outcome(nobs)
            acts.append(a)
            rews.append(float(r))
            epis.append(float(epi_t))
            dones.append(1.0 if d else 0.0)
            rgbs.append(nobs)
            obs = nobs
            if d:
                break
        planner.replay.add_episode(
            np.stack(rgbs, axis=0),
            np.array(acts, dtype=np.int64),
            np.array(rews, dtype=np.float32),
            np.array(epis, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    wm_m = planner.train_world_model_steps(n_steps=2)
    assert planner.wm_steps_done == 2
    assert planner.effective_wm_cfg().lambda_ortho == 2.0
    # After WM training, high residual (> tau) incurs positive ambiguity cost, low residual incurs 0.0
    assert planner._compute_ambiguity_cost(0.01) == 0.0
    assert planner._compute_ambiguity_cost(0.09) > 0.05

    efe_m = planner.train_efe_heads_steps(n_steps=1)
    assert np.isfinite(wm_m["total"]) and np.isfinite(efe_m["efe_total"])

    obs0 = ad.reset(seed=999)
    planner.reset_episode()
    a1, _, _ = planner.select_action(obs0, eval_mode=True)
    planner.reset_episode()
    a2, _, _ = planner.select_action(obs0, eval_mode=True)
    assert a1 == a2, "eval_mode action selection must be deterministic"

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "step3c_ckpt.pkl")
        d1 = planner.save_atomic(p, extra={"test": True})

        planner2 = RGBLatentEFEPlanner(
            rssm_cfg=RSSMConfig(n_actions=8, lambda_ortho=2.0),
            efe_cfg=EFEHeadsConfig(imag_horizon=3),
            planner_cfg=RGBLatentPlannerConfig(
                seq_len=8, wm_batch_size=4, efe_batch_size=4, ortho_warmup_steps=2, use_bf16=False
            ),
            device="cpu",
            seed=123,
        )
        _, d2 = planner2.load_atomic(p)
        assert d1 == d2
        assert planner2.wm_steps_done == 2
        planner2.reset_episode()
        a3, _, _ = planner2.select_action(obs0, eval_mode=True)
        assert a3 == a1, "Loaded checkpoint must reproduce exact eval_mode action"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in offline VM")
def test_step3c_eval_first_disjoint_split_zero_overlap() -> None:
    """Verify eval-first layout partitioning guarantees Overlap == 0 even on compact grids."""
    from step3c_rgb_control_benchmark import _sample_eval_first_disjoint_seeds

    ad = BlackBoxRGBAdapter(env_id="MiniGrid-Empty-Random-6x6-v0", seed=0, exo_distractor=True)
    tr_seeds, ev_seeds, ev_fps, ov = _sample_eval_first_disjoint_seeds(ad, n_eval=8, n_train=20)
    assert ov == 0
    assert len(tr_seeds) == 20 and len(ev_seeds) == 8 and len(ev_fps) == 8