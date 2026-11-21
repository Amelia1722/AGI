"""Audit & Invariant Tests for Step 2a Infrastructure (`audit/test_step2a_adapter.py`).

Verifies:
1. Full-grid SHA-256 layout fingerprinting (`Overlap == 0`, including `enc.shape` & `box.contains`)
   on `MultiRoom-N6` and `ObstructedMaze-1Dlhb`.
2. Full 8-action space execution including `pickup(3)`, `drop(4)`, and `noisy_tv(7)` step counting.
3. Action permutation (`shuffle_actions=True`) & deterministic structured instruction channel.
4. Atomic checkpoint round-trip & corruption detection (`save_checkpoint_atomic` / `load_checkpoint`).
5. `GeneralFactorCausalPlanner(n_actions=8)` post-CIB (`p_clean is not None`, `sum(act_trials) > 0`)
   frozen-eval zero-mutation across all 35 long-term attributes.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np

from core import GeneralFactorCausalPlanner, load_checkpoint, save_checkpoint_atomic
from envs import (
    N_ACTIONS_STEP2,
    BlackBoxStep2Adapter,
    sample_disjoint_eval_seeds_step2,
)


def test_step2a_full_grid_fingerprint_zero_overlap() -> None:
    for env_id in ("MiniGrid-MultiRoom-N6-v0", "MiniGrid-ObstructedMaze-1Dlhb-v0"):
        ad = BlackBoxStep2Adapter(env_id=env_id, seed=0, shuffle_actions=False)
        seen: set[str] = set()
        for ep in range(30):
            ad.reset(seed=1000 + ep)
            fp = ad.get_layout_fingerprint_for_audit()
            assert isinstance(fp, str) and len(fp) == 64
            seen.add(fp)
        ev_seeds, ov = sample_disjoint_eval_seeds_step2(ad, seen, 50000, 16)
        assert len(ev_seeds) == 16
        assert ov == 0, f"Expected 0 overlap on {env_id}, got {ov}"


def test_step2a_drop_action_and_8_actions() -> None:
    ad = BlackBoxStep2Adapter(env_id="MiniGrid-ObstructedMaze-1Dlhb-v0", seed=0, shuffle_actions=False)
    assert ad.n_actions == 8 == N_ACTIONS_STEP2
    assert ad.is_noisy_action(7) and not ad.is_noisy_action(4)
    obs0 = ad.reset(seed=42)
    assert obs0.shape == (ad.obs_dim,)

    # Exercise all 8 actions including pickup(3), drop(4), toggle(5), done(6), noisy_tv(7)
    for act in range(N_ACTIONS_STEP2):
        o_next, rew, done = ad.step(act)
        assert o_next.shape == (ad.obs_dim,)
        assert isinstance(rew, float) and isinstance(done, bool)
        if done:
            ad.reset(seed=42)

    # Verify noisy_tv increments _ep_steps so episodes cannot run infinitely
    ad.reset(seed=42)
    steps_before = ad._ep_steps
    _, rew_tv, _ = ad.step(7)
    assert rew_tv == 0.0
    assert ad._ep_steps == steps_before + 1


def test_step2a_action_permutation_and_mission_channel() -> None:
    ad_no_m = BlackBoxStep2Adapter("MiniGrid-MultiRoom-N6-v0", seed=3, shuffle_actions=True, include_mission_channel=False)
    ad_with_m = BlackBoxStep2Adapter("MiniGrid-MultiRoom-N6-v0", seed=3, shuffle_actions=True, include_mission_channel=True)
    assert ad_with_m.obs_dim == ad_no_m.obs_dim + 16
    assert sum(1 for a in range(8) if ad_no_m.is_noisy_action(a)) == 1
    o1 = ad_with_m.reset(seed=10)
    o2 = ad_with_m.reset(seed=10)
    assert np.allclose(o1[-16:], o2[-16:])


def test_step2a_atomic_checkpoint_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "step2_state.pkl"
        payload = {"step": 120, "weights": np.arange(12, dtype=np.float32), "meta": {"env": "MultiRoom-N6"}}
        d1 = save_checkpoint_atomic(ckpt_path, payload)
        loaded, d2 = load_checkpoint(ckpt_path)
        assert d1 == d2
        assert loaded["step"] == 120
        assert np.array_equal(loaded["weights"], payload["weights"])
        assert loaded["meta"] == payload["meta"]
        leftovers = list(Path(tmpdir).glob("*.tmp"))
        assert len(leftovers) == 0

        # Verify corruption detection raises ValueError
        raw = bytearray(ckpt_path.read_bytes())
        raw[-1] ^= 0xFF
        ckpt_path.write_bytes(bytes(raw))
        failed_corrupt = False
        try:
            load_checkpoint(ckpt_path)
        except Exception:
            failed_corrupt = True
        assert failed_corrupt, "Corrupted checkpoint should fail integrity verification"


def test_step2a_planner_8_actions_frozen_eval_invariance() -> None:
    ad = BlackBoxStep2Adapter(
        env_id="MiniGrid-ObstructedMaze-1Dlhb-v0",
        seed=0,
        shuffle_actions=True,
        include_mission_channel=True,
    )
    agent = GeneralFactorCausalPlanner(obs_dim=ad.obs_dim, n_actions=ad.n_actions, seed=0)

    # Warm-up until CIB projection (p_clean) has converged AND post-CIB action trials are populated
    for ep in range(25):
        obs = ad.reset(seed=100 + ep)
        agent.reset_episode()
        _, u = agent.encode_latent(obs, prev_act=None)
        for _ in range(80):
            act = agent.select_action(u, eval_mode=False)
            nobs, rew, done = ad.step(act)
            u = agent.observe_transition(obs, u, act, rew, nobs, freeze_learning=False, done=done)
            obs = nobs
            if done:
                break
        if agent.p_clean is not None and float(np.sum(agent.act_trials)) >= 40.0:
            break

    assert agent.p_clean is not None, "CIB p_clean failed to converge during warm-up"
    assert agent.frozen_mask is not None, "frozen_mask should be initialized after CIB"
    assert float(np.sum(agent.act_trials)) > 0.0, "Post-CIB act_trials must be populated before frozen eval"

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
    ]
    snap = {k: copy.deepcopy(getattr(agent, k)) for k in lt_attrs}

    for ep in range(3):
        obs = ad.reset(seed=50000 + ep)
        agent.reset_episode()
        _, u = agent.encode_latent(obs, prev_act=None)
        for _ in range(60):
            act = agent.select_action(u, eval_mode=True)
            nobs, rew, done = ad.step(act)
            u = agent.observe_transition(obs, u, act, rew, nobs, freeze_learning=True, done=done)
            obs = nobs
            if done:
                break

    for k in lt_attrs:
        cur = getattr(agent, k)
        if isinstance(cur, np.ndarray):
            assert np.array_equal(cur, snap[k]), f"Long-term array {k} mutated during 8-action frozen eval"
        elif isinstance(cur, list) and cur and isinstance(cur[0], np.ndarray):
            assert len(cur) == len(snap[k]) and all(np.array_equal(a, b) for a, b in zip(cur, snap[k]))
        else:
            assert cur == snap[k], f"Long-term attribute {k} mutated during 8-action frozen eval"


if __name__ == "__main__":
    for fn in [
        test_step2a_full_grid_fingerprint_zero_overlap,
        test_step2a_drop_action_and_8_actions,
        test_step2a_action_permutation_and_mission_channel,
        test_step2a_atomic_checkpoint_roundtrip,
        test_step2a_planner_8_actions_frozen_eval_invariance,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")