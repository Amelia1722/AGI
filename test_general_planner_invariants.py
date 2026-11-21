"""
Invariant & Audit Test Suite for Step 1 GeneralFactorCausalPlanner
=================================================================
Verifies:
1. Zero train/eval layout fingerprint overlap on BlackBoxContinualAdapter.
2. Frozen eval (eval_mode=True, freeze_learning=True) zero-mutation of all
   long-term, schema, and SWS/REM parameters.
3. Action permutation invariance (shuffle_actions=True) on Continual C4.
4. Spatial patch (49) + feature channel (3) permutation invariance on Continual C4.
5. Task-phase raw-log erasure (start_new_task_phase) & episodic reset (reset_episode).
"""

from __future__ import annotations

import copy
import numpy as np

from neuro_aif_continual_c4 import BlackBoxContinualAdapter, _sample_disjoint_eval_seeds
from neuro_aif_general_planner import GeneralFactorCausalPlanner


def _run_ep(
    agent: GeneralFactorCausalPlanner,
    adapter: BlackBoxContinualAdapter,
    seed: int,
    eval_mode: bool,
    max_ep_t: int = 250,
    obs_perm: np.ndarray | None = None,
) -> tuple[bool, int]:
    obs = adapter.reset(seed=seed)
    if obs_perm is not None:
        obs = obs[obs_perm]
    agent.reset_episode()
    _, u_t = agent.encode_latent(obs, prev_act=None)
    for step in range(max_ep_t):
        act = agent.select_action(u_t, eval_mode=eval_mode)
        next_obs, rew, done = adapter.step(act)
        if obs_perm is not None:
            next_obs = next_obs[obs_perm]
        u_next = agent.observe_transition(obs, u_t, act, rew, next_obs, freeze_learning=eval_mode, done=done)
        obs, u_t = next_obs, u_next
        if done:
            return rew > 0.0, step + 1
    return False, max_ep_t


def _make_patch_channel_perm(obs_dim: int, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p_perm = rng.permutation(49)
    c_perm = rng.permutation(3)
    idx = np.arange(obs_dim)
    grid = idx[:147].reshape(49, 3)[p_perm][:, c_perm].reshape(147)
    idx[:147] = grid
    return idx


def test_zero_overlap_general() -> None:
    a1 = BlackBoxContinualAdapter("task1", seed=0, shuffle_actions=False)
    seen: set[tuple] = set()
    for ep in range(30):
        a1.reset(seed=1000 + ep)
        seen.add(a1.get_layout_fingerprint_for_audit())
    ev_seeds, _ = _sample_disjoint_eval_seeds(a1, seen, 50000, 16)
    overlap = 0
    for s in ev_seeds:
        a1.reset(seed=s)
        if a1.get_layout_fingerprint_for_audit() in seen:
            overlap += 1
    assert overlap == 0, f"Expected 0 overlap, got {overlap}"


def test_frozen_eval_does_not_mutate_long_term_params_general() -> None:
    a1 = BlackBoxContinualAdapter("task1", seed=0, shuffle_actions=False)
    agent = GeneralFactorCausalPlanner(obs_dim=a1.obs_dim, sleep_condition="mtca_sws_rem", continual_cap=24, seed=0)
    for ep in range(45):
        _run_ep(agent, a1, 1000 + ep, eval_mode=False)
    agent.sleep_consolidate()

    lt_attrs = [
        "p_clean",
        "w_proj",
        "frozen_mask",
        "stat_deltas",
        "stat_steps",
        "act_alea_var",
        "act_trials",
        "act_changes",
        "act_dims_sum",
        "rew_action_counts",
        "m_flow",
        "patch_int_counts",
        "rew_patch_counts",
        "dense_patch_changes",
        "dense_patch_nonzero",
        "sparse_patch_changes",
        "self_tok_counts",
        "bg_tok_counts",
        "goal_spec",
        "pickup_op_counts",
        "drop_op_counts",
        "effect_op_counts",
        "portable_tids",
        "schemas",
        "interventional_logs",
        "_log_seq",
        "intervention_counts",
        "schema_goal_credits",
        "trap_risk_counts",
        "sws_consolidated_rules",
        "rem_chained_open_tids",
        "rem_chained_next_sigs",
        "rem_chain_len",
        "rem_plan_stages",
        "learned_c_star",
    ]
    snap = {k: copy.deepcopy(getattr(agent, k)) for k in lt_attrs}

    for ep in range(8):
        _run_ep(agent, a1, 50000 + ep, eval_mode=True)

    for k in lt_attrs:
        cur = getattr(agent, k)
        if isinstance(cur, np.ndarray):
            assert np.array_equal(cur, snap[k]), f"Long-term array {k} mutated during frozen eval"
        elif isinstance(cur, list) and cur and isinstance(cur[0], np.ndarray):
            assert len(cur) == len(snap[k]) and all(np.array_equal(a, b) for a, b in zip(cur, snap[k])), f"Long-term list {k} mutated during frozen eval"
        else:
            assert cur == snap[k], f"Long-term attribute {k} mutated during frozen eval"


def test_action_permutation_general() -> None:
    a1 = BlackBoxContinualAdapter("task1", seed=0, shuffle_actions=True)
    a2 = BlackBoxContinualAdapter("task2", seed=0, shuffle_actions=True)
    ac = BlackBoxContinualAdapter("combined", seed=0, shuffle_actions=True)
    agent = GeneralFactorCausalPlanner(obs_dim=a1.obs_dim, sleep_condition="mtca_sws_rem", continual_cap=24, seed=0)

    seen1 = set()
    for ep in range(60):
        _run_ep(agent, a1, 1000 + ep, eval_mode=False)
        seen1.add(a1.get_layout_fingerprint_for_audit())
    ev1, ov1 = _sample_disjoint_eval_seeds(a1, seen1, 50000, 16)
    assert ov1 == 0
    agent.sleep_consolidate()
    agent.start_new_task_phase()

    seen2 = set()
    for ep in range(60):
        _run_ep(agent, a2, 11000 + ep, eval_mode=False)
        seen2.add(a2.get_layout_fingerprint_for_audit())
    ev2, ov2 = _sample_disjoint_eval_seeds(a2, seen2, 70000, 16)
    assert ov2 == 0
    t2 = float(np.mean([_run_ep(agent, a2, s, eval_mode=True)[0] for s in ev2]))
    agent.sleep_consolidate()
    agent.start_new_task_phase()

    t1_post = float(np.mean([_run_ep(agent, a1, s, eval_mode=True)[0] for s in ev1]))
    evc, ovc = _sample_disjoint_eval_seeds(ac, seen1 | seen2, 90000, 16)
    assert ovc == 0
    comb = float(np.mean([_run_ep(agent, ac, s, eval_mode=True)[0] for s in evc]))

    assert t1_post >= 0.80, f"Action permutation T1_Post={t1_post:.3f} < 0.80"
    assert t2 >= 0.80, f"Action permutation T2={t2:.3f} < 0.80"
    assert comb >= 0.75, f"Action permutation CombZS={comb:.3f} < 0.75"


def test_patch_channel_permutation_general() -> None:
    t1_posts, t2s, combs = [], [], []
    for seed in (0, 1):
        a1 = BlackBoxContinualAdapter("task1", seed=seed, shuffle_actions=False)
        perm = _make_patch_channel_perm(a1.obs_dim, seed=77 + seed)
        a2 = BlackBoxContinualAdapter("task2", seed=seed, shuffle_actions=False)
        ac = BlackBoxContinualAdapter("combined", seed=seed, shuffle_actions=False)
        agent = GeneralFactorCausalPlanner(obs_dim=a1.obs_dim, sleep_condition="mtca_sws_rem", continual_cap=24, seed=seed)

        base = 1000 * (seed + 1)
        seen1 = set()
        for ep in range(60):
            _run_ep(agent, a1, base + ep, eval_mode=False, obs_perm=perm)
            seen1.add(a1.get_layout_fingerprint_for_audit())
        ev1, ov1 = _sample_disjoint_eval_seeds(a1, seen1, base + 50000, 16)
        assert ov1 == 0
        agent.sleep_consolidate()
        agent.start_new_task_phase()

        seen2 = set()
        for ep in range(60):
            _run_ep(agent, a2, base + 10000 + ep, eval_mode=False, obs_perm=perm)
            seen2.add(a2.get_layout_fingerprint_for_audit())
        ev2, ov2 = _sample_disjoint_eval_seeds(a2, seen2, base + 70000, 16)
        assert ov2 == 0
        t2s.append(float(np.mean([_run_ep(agent, a2, s, eval_mode=True, obs_perm=perm)[0] for s in ev2])))
        agent.sleep_consolidate()
        agent.start_new_task_phase()

        t1_posts.append(float(np.mean([_run_ep(agent, a1, s, eval_mode=True, obs_perm=perm)[0] for s in ev1])))
        evc, ovc = _sample_disjoint_eval_seeds(ac, seen1 | seen2, base + 90000, 16)
        assert ovc == 0
        combs.append(float(np.mean([_run_ep(agent, ac, s, eval_mode=True, obs_perm=perm)[0] for s in evc])))

    t1_post, t2, comb = float(np.mean(t1_posts)), float(np.mean(t2s)), float(np.mean(combs))
    assert t1_post >= 0.80, f"Patch/channel permutation T1_Post={t1_post:.3f} < 0.80"
    assert t2 >= 0.80, f"Patch/channel permutation T2={t2:.3f} < 0.80"
    assert comb >= 0.75, f"Patch/channel permutation CombZS={comb:.3f} < 0.75"


def test_task_phase_erasure_and_next_episode_reset_general() -> None:
    a1 = BlackBoxContinualAdapter("task1", seed=0, shuffle_actions=False)
    agent = GeneralFactorCausalPlanner(obs_dim=a1.obs_dim, sleep_condition="mtca_sws_rem", continual_cap=24, seed=0)
    for ep in range(50):
        _run_ep(agent, a1, 1000 + ep, eval_mode=False)

    assert len(agent.interventional_logs) > 0
    assert len(agent.schemas) > 0
    assert len(agent.portable_tids) > 0

    agent.sleep_consolidate()
    sws_rules_before = copy.deepcopy(agent.sws_consolidated_rules)
    assert len(sws_rules_before) >= 1

    agent.start_new_task_phase()
    assert len(agent.interventional_logs) == 0
    assert len(agent.schemas) == 0
    assert len(agent.portable_tids) == 0
    assert agent.learned_c_star is None
    assert agent._precond_cache is None
    assert len(agent.intervention_counts) == 0
    assert len(agent.schema_goal_credits) == 0
    assert agent.sws_consolidated_rules == sws_rules_before
    assert agent.p_clean is not None

    agent.reset_episode()
    assert len(agent.prototypes) == 0
    assert len(agent.node_beliefs) == 0
    assert float(np.sum(agent.n_sa)) == 0.0
    assert len(agent.trans_to) == 0
    assert len(agent.ep_working_mem) == 0
    assert len(agent.ep_post_effect_tids) == 0
    assert len(agent.ep_failed_local) == 0
    assert len(agent.ep_rejected_items) == 0
    assert len(agent.ep_crossed_open_states) == 0
    assert len(agent.ep_crossed_rem_bridges) == 0
    assert len(agent.ep_trap_tids) == 0
    assert len(agent.ep_satisfied_schema_idxs) == 0


if __name__ == "__main__":
    for fn in [
        test_zero_overlap_general,
        test_frozen_eval_does_not_mutate_long_term_params_general,
        test_action_permutation_general,
        test_patch_channel_permutation_general,
        test_task_phase_erasure_and_next_episode_reset_general,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")