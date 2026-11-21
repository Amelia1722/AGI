"""Step 4B P0/P1/Low Regression Guard Tests (`audit/test_step4b_p0_regression.py`).

Verifies:
1. `_compute_post_shift_metrics` rejects false `idx=0` recovery on diverging trajectories
   and detects genuine sustained recovery accurately.
2. `OnlineXiEstimator` does not enter false-positive shock-reset thrashing loops
   (`_shift_events <= 4`) on single-shift 120-step episodes (including `permute_actions=True`).
3. `ContinuousPhysicsAdapter` layout SHA-256 fingerprint omits raw `seed` and preserves
   `Overlap == 0` under `sample_disjoint_eval_seeds_step4b`.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch

from envs.continuous_physics_adapter import (
    ContinuousPhysicsAdapter,
    ContinuousPhysicsConfig,
    sample_disjoint_eval_seeds_step4b,
)
from step4b_continuous_mpc_benchmark import _compute_post_shift_metrics
from world_model.continuous_mpc import AdaptiveMPPIAgent, ContinuousMPCConfig


def test_step4b_recovery_steps_rejects_false_zero_on_diverging_trajectory() -> None:
    """Verify diverging post-shift cost never gets fake RecoverySteps=0."""
    pre = [0.20] * 40
    # Low cost right at shift_step (idx=0..2) before diverging to 4.0..8.0
    diverging_post = [0.15, 0.20, 0.25] + [4.0 + 0.05 * i for i in range(77)]
    psc_div, rec_div = _compute_post_shift_metrics(pre + diverging_post, shift_step=40)
    assert psc_div > 3.5
    assert rec_div == len(diverging_post), f"Diverging trajectory falsely scored RecoverySteps={rec_div}"

    # Genuine sustained recovery starting at post idx=10
    recovering_post = [0.20, 0.60, 1.50, 2.20, 1.90, 1.40, 1.10, 0.90, 0.80, 0.72] + [0.35] * 70
    psc_rec, rec_rec = _compute_post_shift_metrics(pre + recovering_post, shift_step=40)
    assert psc_rec < 0.70
    assert 8 <= rec_rec <= 12, f"Expected recovery around idx=10, got {rec_rec}"


def test_step4b_online_xi_no_shock_reset_thrashing_permuted() -> None:
    """Verify OnlineXiEstimator avoids false-positive shock-reset loops on permute_actions=True."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_ad = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="mid_episode_shift", max_steps=120, permute_actions=True, seed=1)
    )
    ev_ad = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="unseen_eval_shift", max_steps=120, permute_actions=True, seed=1)
    )
    tr_seeds, ev_seeds, _, ov = sample_disjoint_eval_seeds_step4b(
        ev_ad, n_eval=2, n_train=6, eval_regime="unseen_eval_shift", train_regime="mid_episode_shift"
    )
    assert ov == 0

    agent = AdaptiveMPPIAgent(
        cfg=ContinuousMPCConfig(obs_dim=6, action_dim=2, device=device, seed=1, num_samples=128)
    )
    for s in tr_seeds:
        obs, info = tr_ad.reset(seed=s)
        agent.reset_episode(obs, info, freeze_learning=False)
        for _ in range(120):
            a = agent.select_action(obs, eval_mode=False)
            nobs, r, d, si = tr_ad.step(a)
            agent.observe_transition(obs, a, nobs, r, d, si, freeze_learning=False)
            obs = nobs
            if d:
                break
        agent.end_episode(freeze_learning=False)

    for s in ev_seeds:
        obs, info = ev_ad.reset(seed=s)
        agent.reset_episode(obs, info, freeze_learning=True)
        for _ in range(120):
            a = agent.select_action(obs, eval_mode=True)
            nobs, r, d, si = ev_ad.step(a)
            agent.observe_transition(obs, a, nobs, r, d, si, freeze_learning=True)
            obs = nobs
            if d:
                break
        assert agent.xi_estimator._shift_events <= 4, (
            f"Shock-reset thrashing detected: _shift_events={agent.xi_estimator._shift_events}"
        )


def test_step4b_layout_fingerprint_omits_seed_and_preserves_zero_overlap() -> None:
    """Verify SHA-256 fingerprint payload hashes physical layout only (no raw seed)."""
    src = inspect.getsource(ContinuousPhysicsAdapter.reset)
    fp_section = src.split("fp_payload")[1].split("fp_bytes")[0]
    assert '"seed"' not in fp_section and "'seed'" not in fp_section, (
        "fp_payload must hash physical/initial-state layout only without raw ep_seed"
    )

    ad = ContinuousPhysicsAdapter(ContinuousPhysicsConfig(regime="unseen_eval_shift", seed=0))
    tr_s, ev_s, ev_fps, ov = sample_disjoint_eval_seeds_step4b(
        ad, n_eval=8, n_train=16, eval_regime="unseen_eval_shift", train_regime="mid_episode_shift"
    )
    assert ov == 0 and len(tr_s) == 16 and len(ev_s) == 8 and len(ev_fps) == 8
