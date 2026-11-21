"""Audit & Invariant Tests for Step 2b HierarchicalCausalPlanner (`audit/test_step2b_hierarchical.py`).

Verifies:
1. Frozen-eval zero-mutation across all 41 long-term attributes after post-CIB warm-up.
2. Episodic reset & atomic checkpoint round-trip trajectory/reward equivalence on
   `MiniGrid-ObstructedMaze-1Dlhb-v0`.
3. Initial-layout full-grid SHA-256 `Overlap == 0` on `MiniGrid-MultiRoom-N6-v0`.
4. Dynamic variable-length episodic graph capacity (`> 450` nodes without truncation).
5. Structured instruction reversal (`GoalSpec` flip) across 16/16 paired layouts with zero retraining.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np

from core.checkpoint import load_checkpoint, save_checkpoint_atomic
from core.hierarchical_planner import HierarchicalCausalPlanner
from envs.blackbox_step2_adapter import BlackBoxStep2Adapter, sample_disjoint_eval_seeds_step2
from neuro_aif_general_planner import FactorBelief, GoalSpec, _tok_to_id


def _run_ep(
    agent: HierarchicalCausalPlanner,
    ad: BlackBoxStep2Adapter,
    seed: int,
    eval_mode: bool,
    max_t: int = 120,
) -> tuple[bool, int, str, list[int]]:
    obs = ad.reset(seed=seed)
    init_fp = ad.get_layout_fingerprint_for_audit()
    agent.reset_episode()
    _, u = agent.encode_latent(obs, prev_act=None)
    acts: list[int] = []
    for t in range(max_t):
        a = agent.select_action(u, eval_mode=eval_mode)
        acts.append(a)
        nobs, rew, done = ad.step(a)
        u = agent.observe_transition(obs, u, a, rew, nobs, freeze_learning=eval_mode, done=done)
        obs = nobs
        if done:
            return rew > 0.0, t + 1, init_fp, acts
    return False, max_t, init_fp, acts


def test_step2b_frozen_eval_41_attrs_invariance() -> None:
    ad = BlackBoxStep2Adapter("MiniGrid-MultiRoom-N6-v0", seed=0, shuffle_actions=True)
    agent = HierarchicalCausalPlanner(obs_dim=ad.obs_dim, n_actions=ad.n_actions, use_hierarchy=True, seed=0)

    for ep in range(25):
        _run_ep(agent, ad, 100 + ep, eval_mode=False, max_t=80)
        if agent.p_clean is not None and float(np.sum(agent.act_trials)) >= 40.0:
            break

    assert agent.p_clean is not None
    assert float(np.sum(agent.act_trials)) > 0.0

    lt_attrs = [
        "p_clean", "w_proj", "frozen_mask", "stat_deltas", "stat_steps",
        "act_alea_var", "act_trials", "act_changes", "act_dims_sum",
        "rew_action_counts", "m_flow", "patch_int_counts", "rew_patch_counts",
        "dense_patch_changes", "dense_patch_nonzero", "sparse_patch_changes",
        "self_tok_counts", "bg_tok_counts", "goal_spec", "pickup_op_counts",
        "drop_op_counts", "effect_op_counts", "portable_tids", "schemas",
        "interventional_logs", "_log_seq", "intervention_counts",
        "schema_goal_credits", "trap_risk_counts", "sws_consolidated_rules",
        "rem_chained_open_tids", "rem_chained_next_sigs", "rem_chain_len",
        "rem_plan_stages", "learned_c_star",
        "vis_patch_int_counts", "vis_act_dims_sum", "vis_act_changes",
        "class_effect_sigs", "transformable_tids", "external_goal_spec",
    ]
    snap = {k: copy.deepcopy(getattr(agent, k)) for k in lt_attrs}

    for ep in range(3):
        _run_ep(agent, ad, 50000 + ep, eval_mode=True, max_t=60)

    for k in lt_attrs:
        cur = getattr(agent, k)
        if isinstance(cur, np.ndarray):
            assert np.array_equal(cur, snap[k]), f"Array {k} mutated during frozen eval"
        elif isinstance(cur, list) and cur and isinstance(cur[0], np.ndarray):
            assert len(cur) == len(snap[k]) and all(np.array_equal(a, b) for a, b in zip(cur, snap[k]))
        else:
            assert cur == snap[k], f"Attr {k} mutated during frozen eval"


def test_step2b_episode_reset_and_checkpoint_roundtrip() -> None:
    ad = BlackBoxStep2Adapter("MiniGrid-ObstructedMaze-1Dlhb-v0", seed=0, shuffle_actions=False)
    agent = HierarchicalCausalPlanner(obs_dim=ad.obs_dim, n_actions=ad.n_actions, use_hierarchy=True, seed=0)
    for ep in range(15):
        _run_ep(agent, ad, 200 + ep, eval_mode=False, max_t=60)
        if agent.p_clean is not None and float(np.sum(agent.act_trials)) >= 20.0:
            break

    agent.reset_episode()
    assert agent.ep_epoch == 0
    assert len(agent.ep_node_epoch) == 0
    assert len(agent.ep_landmarks) == 0
    assert len(agent.ep_crossed_landmarks) == 0
    assert len(agent.ep_landmark_post_tid) == 0
    assert agent.ep_pending_landmark is None
    assert agent.ep_last_pickup_u is None

    ref_agent = copy.deepcopy(agent)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hier.pkl"
        d1 = save_checkpoint_atomic(p, {"agent": agent})
        loaded, d2 = load_checkpoint(p)
        assert d1 == d2
        restored: HierarchicalCausalPlanner = loaded["agent"]

    ad1 = BlackBoxStep2Adapter("MiniGrid-ObstructedMaze-1Dlhb-v0", seed=7, shuffle_actions=False)
    ad2 = BlackBoxStep2Adapter("MiniGrid-ObstructedMaze-1Dlhb-v0", seed=7, shuffle_actions=False)
    ok1, st1, _, acts1 = _run_ep(ref_agent, ad1, seed=999, eval_mode=True, max_t=40)
    ok2, st2, _, acts2 = _run_ep(restored, ad2, seed=999, eval_mode=True, max_t=40)
    assert ok1 == ok2 and st1 == st2 and acts1 == acts2, "Checkpoint restore diverged in trajectory"


def test_step2b_zero_overlap_and_hierarchical_execution() -> None:
    ad = BlackBoxStep2Adapter("MiniGrid-MultiRoom-N6-v0", seed=0, shuffle_actions=False)
    agent = HierarchicalCausalPlanner(obs_dim=ad.obs_dim, n_actions=ad.n_actions, use_hierarchy=True, seed=0)
    seen: set[str] = set()
    for ep in range(15):
        _, _, init_fp, _ = _run_ep(agent, ad, 1000 + ep, eval_mode=False, max_t=120)
        seen.add(init_fp)
    ev_seeds, ov = sample_disjoint_eval_seeds_step2(ad, seen, 50000, 8)
    assert ov == 0
    for s in ev_seeds[:4]:
        _run_ep(agent, ad, s, eval_mode=True, max_t=120)


def test_step2b_dynamic_node_growth_beyond_450() -> None:
    agent = HierarchicalCausalPlanner(obs_dim=163, n_actions=8, use_hierarchy=True, seed=0)
    rng = np.random.default_rng(123)
    dummy_b = FactorBelief(
        discrete_factors=np.zeros(49, dtype=np.int32),
        factor_conf=np.zeros(49, dtype=np.float32),
        working_mem=(),
    )
    for i in range(520):
        z = rng.normal(0.0, 2.0, size=agent.latent_dim * 2).astype(np.float32)
        u = agent._quantize_latent(z, dummy_b, tol=0.01)
        agent.n_u[u] += 1.0
    assert len(agent.prototypes) == 520
    assert agent.max_nodes >= 520
    assert agent.n_sa.shape[0] == agent.max_nodes


def test_step2b_structured_instruction_reversal_16_pairs() -> None:
    """Verify zero-shot target flipping across 16/16 paired layouts when external GoalSpec reverses."""
    agent = HierarchicalCausalPlanner(obs_dim=163, n_actions=8, use_hierarchy=True, seed=0)
    rng = np.random.default_rng(42)
    tid_a = _tok_to_id((6, 2, 0))  # target A
    tid_b = _tok_to_id((6, 1, 0))  # target B
    flips = 0
    for _ in range(16):
        factors = np.full(49, _tok_to_id((1, 0, 0)), dtype=np.int32)
        p_self = 27
        cand_idxs = [i for i in range(49) if i != p_self]
        pos_a, pos_b = rng.choice(cand_idxs, size=2, replace=False)
        factors[int(pos_a)] = tid_a
        factors[int(pos_b)] = tid_b
        belief = FactorBelief(discrete_factors=factors, factor_conf=(factors != 0).astype(np.float32), working_mem=())

        agent.set_external_goal_spec(GoalSpec(target_factors={tid_a: 1}, precision=5.0))
        hits_a = agent._efe_patch_targets(belief, p_self)
        top_a = max(hits_a, key=lambda x: x[1])[0] if hits_a else -1

        agent.set_external_goal_spec(GoalSpec(target_factors={tid_b: 1}, precision=5.0))
        hits_b = agent._efe_patch_targets(belief, p_self)
        top_b = max(hits_b, key=lambda x: x[1])[0] if hits_b else -1

        if top_a == int(pos_a) and top_b == int(pos_b):
            flips += 1
    assert flips == 16, f"Expected 16/16 instruction reversal flips, got {flips}/16"


if __name__ == "__main__":
    for fn in [
        test_step2b_frozen_eval_41_attrs_invariance,
        test_step2b_episode_reset_and_checkpoint_roundtrip,
        test_step2b_zero_overlap_and_hierarchical_execution,
        test_step2b_dynamic_node_growth_beyond_450,
        test_step2b_structured_instruction_reversal_16_pairs,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")