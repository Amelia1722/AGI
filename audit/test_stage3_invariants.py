"""Stage 3 Audit-Proof Invariant Tests for NEURO-AIF (`ContinualSleepAgent`).

Standalone pytest suite for Stage 3 (`neuro_aif_continual_c4.py`), designed to be
run directly or appended to `D:\\AI\\AGI\\audit\\test_invariants.py`.

Tests 4 core invariants:
1. `test_zero_overlap_stage3`: Zero train-eval layout fingerprint overlap across Task 1, Task 2, and Combined.
2. `test_frozen_eval_does_not_mutate_long_term_params_stage3`: Frozen evaluation (`freeze_learning=True`)
   causes zero mutation to any long-term parameter, SWS rule, or REM bridge state.
3. `test_action_permutation_stage3`: Action-permutation invariance (`shuffle_actions=True`) preserves
   causal channel discovery, SWS/REM consolidation, and zero-shot combined solving.
4. `test_patch_channel_permutation_stage3`: Simultaneous 49-patch permutation and 3-channel permutation
   preserves channel-agnostic causal discovery and zero-shot combined solving.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

import neuro_aif_continual_c4 as s3  # noqa: E402


LONG_TERM_ATTRS_STAGE3: tuple[str, ...] = (
    "p_clean",
    "frozen_mask",
    "act_alea_var",
    "act_trials",
    "act_changes",
    "act_dims_sum",
    "rew_action_counts",
    "pickup_op_counts",
    "drop_op_counts",
    "unlock_op_counts",
    "m_flow",
    "patch_int_counts",
    "rew_patch_counts",
    "dense_patch_changes",
    "dense_patch_nonzero",
    "self_tok_counts",
    "bg_tok_counts",
    "goal_tok_counts",
    "active_causal_logs",
    "active_locked_barriers",
    "active_open_barriers",
    "active_portable_toks",
    "sws_consolidated_rules",
    "rem_bridge_open_weights",
    "rem_bridge_next_sigs",
    "rem_stitched_chain_len",
)


def _snapshot_attrs(obj: Any, attrs: tuple[str, ...]) -> dict[str, Any]:
    return {k: copy.deepcopy(getattr(obj, k)) for k in attrs}


def _assert_snapshots_equal(before: dict[str, Any], after: dict[str, Any]) -> None:
    assert before.keys() == after.keys()
    for k in before:
        b, a = before[k], after[k]
        if isinstance(b, np.ndarray):
            assert np.array_equal(b, a), f"Long-term ndarray `{k}` mutated during frozen eval"
        else:
            assert b == a, f"Long-term attribute `{k}` mutated during frozen eval: {b!r} != {a!r}"


def _train_stage3_agent(
    seed: int = 0,
    train_episodes: int = 35,
    shuffle_actions: bool = False,
    patch_perm: np.ndarray | None = None,
    chan_perm: np.ndarray | None = None,
) -> tuple[
    s3.ContinualSleepAgent,
    s3.BlackBoxContinualAdapter,
    s3.BlackBoxContinualAdapter,
    s3.BlackBoxContinualAdapter,
    set[tuple[Any, ...]],
    set[tuple[Any, ...]],
]:
    def _wrap(ad: s3.BlackBoxContinualAdapter) -> s3.BlackBoxContinualAdapter:
        if patch_perm is None and chan_perm is None:
            return ad
        orig_to_obs = ad._to_obs_vec
        pp = patch_perm if patch_perm is not None else np.arange(49)
        cp = chan_perm if chan_perm is not None else np.arange(3)

        def _perm_obs(img: np.ndarray, direction: int, is_noisy_tv: bool) -> np.ndarray:
            vec = orig_to_obs(img, direction, is_noisy_tv)
            patches = vec[:147].reshape(49, 3)[pp][:, cp].reshape(-1)
            return np.concatenate([patches, vec[147:]]).astype(np.float32)

        ad._to_obs_vec = _perm_obs  # type: ignore[method-assign]
        return ad

    ad_t1 = _wrap(s3.BlackBoxContinualAdapter(task_mode="task1", seed=seed, shuffle_actions=shuffle_actions))
    ad_t2 = _wrap(s3.BlackBoxContinualAdapter(task_mode="task2", seed=seed + 100, shuffle_actions=shuffle_actions))
    ad_cb = _wrap(s3.BlackBoxContinualAdapter(task_mode="combined", seed=seed + 200, shuffle_actions=shuffle_actions))
    ad_t2._action_perm = ad_t1._action_perm.copy()
    ad_cb._action_perm = ad_t1._action_perm.copy()

    agent = s3.ContinualSleepAgent(obs_dim=ad_t1.obs_dim, condition="mtca_sws_rem", seed=seed + 300)
    seen_t1, _ = s3._train_phase(agent, ad_t1, seed * 10000, train_episodes, 180)
    agent.sleep_consolidate()
    agent.start_new_task_phase()
    seen_t2, _ = s3._train_phase(agent, ad_t2, seed * 10000 + 2000, train_episodes, 180)
    agent.sleep_consolidate()
    return agent, ad_t1, ad_t2, ad_cb, seen_t1, seen_t2


def test_zero_overlap_stage3() -> None:
    ad_t1 = s3.BlackBoxContinualAdapter(task_mode="task1", seed=0)
    ad_t2 = s3.BlackBoxContinualAdapter(task_mode="task2", seed=100)
    ad_cb = s3.BlackBoxContinualAdapter(task_mode="combined", seed=200)
    agent = s3.ContinualSleepAgent(obs_dim=ad_t1.obs_dim, condition="mtca_sws_rem", seed=300)

    seen_t1, _ = s3._train_phase(agent, ad_t1, 0, 20, 180)
    ev1, ov1 = s3._sample_disjoint_eval_seeds(ad_t1, seen_t1, 5000, 16)
    agent.sleep_consolidate()
    agent.start_new_task_phase()

    seen_t2, _ = s3._train_phase(agent, ad_t2, 2000, 20, 180)
    ev2, ov2 = s3._sample_disjoint_eval_seeds(ad_t2, seen_t2, 7000, 16)
    ev_cb, ov3 = s3._sample_disjoint_eval_seeds(ad_cb, seen_t1 | seen_t2, 9000, 16)

    assert len(ev1) == 16 and ov1 == 0
    assert len(ev2) == 16 and ov2 == 0
    assert len(ev_cb) == 16 and ov3 == 0


def test_frozen_eval_does_not_mutate_long_term_params_stage3() -> None:
    agent, _ad_t1, _ad_t2, ad_cb, seen_t1, seen_t2 = _train_stage3_agent(seed=0, train_episodes=35)
    ev_cb, ov = s3._sample_disjoint_eval_seeds(ad_cb, seen_t1 | seen_t2, 9000, 6)
    assert ov == 0

    before = _snapshot_attrs(agent, LONG_TERM_ATTRS_STAGE3)
    for s in ev_cb:
        obs_v = ad_cb.reset(seed=s)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _ in range(280):
            act = agent.select_action(u_t, eval_mode=True)
            nxt_obs_v, rew, done = ad_cb.step(act)
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt_obs_v, freeze_learning=True)
            obs_v = nxt_obs_v
            if done:
                break
    after = _snapshot_attrs(agent, LONG_TERM_ATTRS_STAGE3)
    _assert_snapshots_equal(before, after)


def test_action_permutation_stage3() -> None:
    agent, _ad_t1, _ad_t2, ad_cb, seen_t1, seen_t2 = _train_stage3_agent(
        seed=1, train_episodes=45, shuffle_actions=True
    )
    assert len(agent.sws_consolidated_rules) >= 2
    assert agent.rem_stitched_chain_len >= 2

    ev_cb, ov = s3._sample_disjoint_eval_seeds(ad_cb, seen_t1 | seen_t2, 19000, 12)
    assert ov == 0
    solve_rate, ev_noise, _ = s3._eval_task(agent, ad_cb, ev_cb, 280)
    assert solve_rate >= 0.75, f"Expected >= 0.75 under action permutation, got {solve_rate:.3f}"
    assert ev_noise <= 0.05


def test_patch_channel_permutation_stage3() -> None:
    rng = np.random.default_rng(2026)
    patch_perm = rng.permutation(49)
    chan_perm = np.array([2, 0, 1], dtype=np.int64)  # ch1 -> idx 0, ch2 -> idx 1, ch0 -> idx 2

    agent, _ad_t1, _ad_t2, ad_cb, seen_t1, seen_t2 = _train_stage3_agent(
        seed=0,
        train_episodes=45,
        shuffle_actions=False,
        patch_perm=patch_perm,
        chan_perm=chan_perm,
    )
    discovered_channels = {r["c_star"] for r in agent.sws_consolidated_rules}
    # `chan_perm[new_c]` gives the original channel index placed at `new_c`
    assert {int(chan_perm[c]) for c in discovered_channels} == {1, 2}
    assert agent.rem_stitched_chain_len >= 2

    ev_cb, ov = s3._sample_disjoint_eval_seeds(ad_cb, seen_t1 | seen_t2, 9000, 12)
    assert ov == 0
    solve_rate, ev_noise, _ = s3._eval_task(agent, ad_cb, ev_cb, 280)
    assert solve_rate >= 0.75, f"Expected >= 0.75 under patch+channel permutation, got {solve_rate:.3f}"
    assert ev_noise <= 0.05


def test_task_phase_erasure_and_next_episode_reset_stage3() -> None:
    ad_t1 = s3.BlackBoxContinualAdapter(task_mode="task1", seed=0)
    agent = s3.ContinualSleepAgent(obs_dim=ad_t1.obs_dim, condition="mtca_sws_rem", seed=300)
    s3._train_phase(agent, ad_t1, 0, 45, 180)
    assert len(agent.active_causal_logs) > 0
    assert len(agent.node_obs) > 0

    agent.sleep_consolidate()
    n_rules_before = len(agent.sws_consolidated_rules)
    assert n_rules_before >= 1
    p_clean_before = agent.p_clean.copy() if agent.p_clean is not None else None

    # 1. Immediately after start_new_task_phase(): raw Task 1 active buffers must be erased
    agent.start_new_task_phase()
    assert agent.active_causal_logs == []
    assert agent.active_locked_barriers == []
    assert agent.active_open_barriers == []
    assert agent.active_portable_toks == []
    assert len(agent.sws_consolidated_rules) == n_rules_before
    if p_clean_before is not None:
        assert np.array_equal(agent.p_clean, p_clean_before)

    # 2. At start of next episode (reset_episode()): episodic buffers must be completely cleared
    agent.reset_episode()
    assert agent.prototypes == []
    assert agent.node_obs == []
    assert agent.trans_to == {}
    assert float(np.sum(agent.n_sa)) == 0.0
    assert float(np.sum(agent.self_loop_sa)) == 0.0
    assert float(np.sum(agent.n_u)) == 0.0
    assert float(np.sum(np.abs(agent.mem_trace))) == 0.0
    assert agent.ep_failed_pairs == set()
    assert agent.ep_last_pickup_inv is None
    assert agent.ep_rejected_items == set()
    assert agent.ep_crossed_with_item == set()
    assert agent.ep_just_unlocked_tok is None
    assert agent.ep_pending_cross_tok is None
    assert agent.ep_post_cross_fwd == 0
    assert agent.ep_crossed_open_toks == set()
    assert agent.ep_unlocked_count == 0
    assert agent.ep_satisfied_schema_idxs == set()