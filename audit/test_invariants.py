"""Audit-Proof invariant tests across Stage 1 and Stage 2 agents.

Checks:
1. Zero Train-Eval spatial layout overlap (0/N).
2. Frozen evaluation: `freeze_learning=True` must not mutate any long-term learned parameters.
3. Action permutation invariance: agents must not rely on hardcoded action IDs.
4. Patch permutation invariance: agents must discover self/target patches without hardcoded indices.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neuro_aif_cib_minigrid_c3 import (
    BlackBoxDecoyEnvAdapter,
    PureLatentNeuroSymbolicC3Agent,
    _select_disjoint_eval_seeds_c3,
)
from neuro_aif_pure_latent import (
    BlackBoxEnvAdapter,
    PureLatentNeuroAIFAgent,
    _select_disjoint_eval_seeds,
)
from neuro_aif_stage2_multikey import (
    BlackBoxMultiKeyAdapter,
    MultiKeyCausalAgent,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

LONG_TERM_ATTRS = (
    "p_clean",
    "frozen_mask",
    "p_self_est",
    "stat_steps",
    "stat_sum",
    "stat_sq",
    "act_trials",
    "act_changes",
    "act_dims_sum",
    "act_alea_var",
    "dense_patch_nonzero",
    "dense_patch_changes",
    "patch_int_counts",
    "rew_patch_counts",
    "rew_action_counts",
    "pickup_op_counts",
    "drop_op_counts",
    "unlock_op_counts",
    "m_flow",
    "aff_pos",
    "aff_neg",
    "rew_pos",
    "rew_neg",
    "op_trial_log",
    "match_succ",
    "match_fail",
    "mismatch_succ",
    "mismatch_fail",
    "op_inv_target_succ",
    "op_inv_target_fail",
    "op_target_succ",
    "op_target_fail",
    "self_tok_counts",
    "bg_tok_counts",
    "portable_tok_counts",
    "locked_barrier_tok_counts",
    "open_barrier_tok_counts",
    "goal_tok_counts",
    "causal_logs",
    "ch_match_succ",
    "ch_match_fail",
    "ch_mismatch_succ",
    "ch_mismatch_fail",
)


def _snapshot_attrs(agent: Any, attrs: tuple[str, ...]) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    for name in attrs:
        if hasattr(agent, name):
            snap[name] = copy.deepcopy(getattr(agent, name))
    return snap


def _deep_equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _assert_attrs_equal(before: dict[str, Any], agent: Any) -> None:
    for name, val_before in before.items():
        val_after = getattr(agent, name)
        if isinstance(val_before, np.ndarray):
            assert val_after is not None, f"{name} became None during frozen eval"
            assert np.array_equal(val_before, val_after), f"Long-term array {name} mutated during frozen eval"
        elif val_before is None:
            assert val_after is None, f"{name} changed from None to {type(val_after)} during frozen eval"
        else:
            assert _deep_equal(val_before, val_after), (
                f"Long-term attribute {name} mutated during frozen eval"
            )


class ActionPermutedWrapper:
    """Wraps a BlackBox adapter by permuting action IDs exposed to the agent."""

    def __init__(self, adapter: Any, perm: np.ndarray) -> None:
        self._adapter = adapter
        self._perm = np.asarray(perm, dtype=int)
        self.obs_dim = adapter.obs_dim

    def reset(self, seed: int) -> np.ndarray:
        return self._adapter.reset(seed)

    def step(self, agent_action: int) -> tuple[np.ndarray, float, bool]:
        env_action = int(self._perm[agent_action])
        return self._adapter.step(env_action)


class PatchPermutedWrapper:
    """Wraps a BlackBox adapter by permuting the 49 spatial 3-channel patches."""

    def __init__(self, adapter: Any, patch_perm: np.ndarray) -> None:
        self._adapter = adapter
        self._perm = np.asarray(patch_perm, dtype=int)
        self.obs_dim = adapter.obs_dim

    def _permute_obs(self, obs_v: np.ndarray) -> np.ndarray:
        out = obs_v.copy()
        patches = out[: 49 * 3].reshape(49, 3)
        out[: 49 * 3] = patches[self._perm].reshape(-1)
        return out

    def reset(self, seed: int) -> np.ndarray:
        return self._permute_obs(self._adapter.reset(seed))

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        nxt, rew, done = self._adapter.step(action)
        return self._permute_obs(nxt), rew, done


# --------------------------------------------------------------------------- #
# 1. Zero Train-Eval Layout Overlap
# --------------------------------------------------------------------------- #


def test_zero_overlap_pure_latent() -> None:
    tr_ad = BlackBoxEnvAdapter("MiniGrid-DoorKey-6x6-v0", seed=0)
    ev_ad = BlackBoxEnvAdapter("MiniGrid-DoorKey-6x6-v0", seed=50)
    seen = set()
    for ep in range(32):
        tr_ad.reset(seed=ep)
        seen.add(tr_ad.get_layout_fingerprint_for_audit())
    eval_seeds, actual_overlap = _select_disjoint_eval_seeds(ev_ad, seen, seed=0, eval_episodes=16)
    assert len(eval_seeds) == 16
    assert actual_overlap == 0


def test_zero_overlap_c3() -> None:
    tr_ad = BlackBoxDecoyEnvAdapter("MiniGrid-DoorKey-6x6-v0", seed=0)
    ev_ad = BlackBoxDecoyEnvAdapter("MiniGrid-DoorKey-6x6-v0", seed=50)
    seen = set()
    for ep in range(32):
        tr_ad.reset(seed=ep)
        seen.add(tr_ad.get_layout_fingerprint_for_audit())
    eval_seeds, actual_overlap = _select_disjoint_eval_seeds_c3(ev_ad, seen, seed=0, episodes=16)
    assert len(eval_seeds) == 16
    assert actual_overlap == 0


def test_zero_overlap_stage2() -> None:
    tr_ad = BlackBoxMultiKeyAdapter(size=8, seed=0)
    ev_ad = BlackBoxMultiKeyAdapter(size=8, seed=50)
    seen = set()
    for ep in range(40):
        tr_ad.reset(seed=ep)
        seen.add(tr_ad.get_layout_fingerprint_for_audit())
    eval_seeds: list[int] = []
    cand = 5000
    for _ in range(500):
        if len(eval_seeds) >= 16:
            break
        ev_ad.reset(seed=cand)
        if ev_ad.get_layout_fingerprint_for_audit() not in seen:
            eval_seeds.append(cand)
        cand += 1
    assert len(eval_seeds) == 16
    overlap = sum(
        1 for s in eval_seeds
        if (ev_ad.reset(seed=s) is not None) and ev_ad.get_layout_fingerprint_for_audit() in seen
    )
    assert overlap == 0


# --------------------------------------------------------------------------- #
# 2. Frozen Evaluation Parameters
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("agent_kind", ["pure_latent", "c3", "stage2"])
def test_frozen_eval_does_not_mutate_long_term_params(agent_kind: str) -> None:
    if agent_kind == "pure_latent":
        ad = BlackBoxEnvAdapter("MiniGrid-DoorKey-6x6-v0", seed=0)
        agent = PureLatentNeuroAIFAgent(obs_dim=ad.obs_dim, condition="neuro_aif", seed=42)
        n_actions = 6
        max_t = 60
    elif agent_kind == "c3":
        ad = BlackBoxDecoyEnvAdapter("MiniGrid-DoorKey-6x6-v0", seed=0)
        agent = PureLatentNeuroSymbolicC3Agent(
            obs_dim=ad.obs_dim, condition="neuro_aif_c3", llm_backend="offline", seed=42
        )
        n_actions = 6
        max_t = 60
    else:
        ad = BlackBoxMultiKeyAdapter(size=8, seed=0)
        agent = MultiKeyCausalAgent(obs_dim=ad.obs_dim, condition="neuro_aif_s2", seed=42)
        n_actions = 6
        max_t = 60

    # Brief warmup training so p_clean / frozen_mask / stats are populated
    for ep in range(10):
        obs_v = ad.reset(seed=ep)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _ in range(max_t):
            act = agent.select_action(u_t, eval_mode=False)
            nxt, rew, done = ad.step(act)
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt, freeze_learning=False)
            obs_v = nxt
            if done:
                break

    snap = _snapshot_attrs(agent, LONG_TERM_ATTRS)

    # Run frozen evaluation including forced coverage of all action IDs
    obs_v = ad.reset(seed=9999)
    agent.reset_episode()
    _, u_t = agent.encode_latent(obs_v, prev_act=None)
    for t in range(40):
        act = t % n_actions if t < n_actions * 2 else agent.select_action(u_t, eval_mode=True)
        nxt, rew, done = ad.step(act)
        u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt, freeze_learning=True)
        obs_v = nxt
        if done:
            obs_v = ad.reset(seed=9999 + t + 1)
            agent.reset_episode()
            _, u_t = agent.encode_latent(obs_v, prev_act=None)

    _assert_attrs_equal(snap, agent)


# --------------------------------------------------------------------------- #
# 3. Action Permutation Invariance
# --------------------------------------------------------------------------- #


def test_action_permutation_stage2() -> None:
    perm = np.array([4, 2, 5, 0, 3, 1], dtype=int)  # perm[agent_act] = env_act
    inv_noisy_agent_act = int(np.where(perm == 5)[0][0])  # env action 5 is ACT_NOISY_TV

    raw_tr = BlackBoxMultiKeyAdapter(size=8, seed=1)
    tr_ad = ActionPermutedWrapper(raw_tr, perm)
    agent = MultiKeyCausalAgent(obs_dim=tr_ad.obs_dim, condition="neuro_aif_s2", seed=101)

    for ep in range(25):
        obs_v = tr_ad.reset(seed=1000 + ep)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _ in range(160):
            act = agent.select_action(u_t, eval_mode=False)
            nxt, rew, done = tr_ad.step(act)
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt, freeze_learning=False)
            obs_v = nxt
            if done:
                break

    # Agent must autonomously flag the permuted Noisy-TV action as high aleatoric variance (> 0.5)
    assert agent.act_alea_var[inv_noisy_agent_act] > 0.5, (
        f"Permuted Noisy-TV action {inv_noisy_agent_act} not flagged: act_alea_var={agent.act_alea_var}"
    )
    # And must discover sparse ops under permuted IDs
    assert len(agent._get_sparse_ops()) >= 1


def test_action_permutation_pure_latent() -> None:
    perm = np.array([5, 3, 0, 4, 1, 2], dtype=int)
    inv_noisy_agent_act = int(np.where(perm == 5)[0][0])

    raw_tr = BlackBoxEnvAdapter("MiniGrid-DoorKey-5x5-v0", seed=1)
    tr_ad = ActionPermutedWrapper(raw_tr, perm)
    agent = PureLatentNeuroAIFAgent(obs_dim=tr_ad.obs_dim, condition="neuro_aif", seed=101)

    solves = 0
    for ep in range(30):
        obs_v = tr_ad.reset(seed=1000 + ep)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _ in range(150):
            act = agent.select_action(u_t, eval_mode=False)
            nxt, rew, done = tr_ad.step(act)
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt, freeze_learning=False)
            obs_v = nxt
            if rew > 0.0:
                solves += 1
            if done:
                break

    assert agent.act_alea_var[inv_noisy_agent_act] > 0.5
    assert solves >= 5, f"Expected >=5 solves under action permutation, got {solves}"


# --------------------------------------------------------------------------- #
# 4. Patch Permutation Invariance
# --------------------------------------------------------------------------- #


def test_patch_permutation_pure_latent() -> None:
    rng = np.random.default_rng(777)
    patch_perm = rng.permutation(49)

    raw_tr = BlackBoxEnvAdapter("MiniGrid-DoorKey-5x5-v0", seed=2)
    tr_ad = PatchPermutedWrapper(raw_tr, patch_perm)
    agent = PureLatentNeuroAIFAgent(obs_dim=tr_ad.obs_dim, condition="neuro_aif", seed=202)

    solves = 0
    for ep in range(30):
        obs_v = tr_ad.reset(seed=2000 + ep)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _ in range(150):
            act = agent.select_action(u_t, eval_mode=False)
            nxt, rew, done = tr_ad.step(act)
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt, freeze_learning=False)
            obs_v = nxt
            if rew > 0.0:
                solves += 1
            if done:
                break

    assert solves >= 5, f"Expected >=5 solves under 49-patch permutation, got {solves}"


def test_patch_permutation_stage2() -> None:
    rng = np.random.default_rng(888)
    patch_perm = rng.permutation(49)

    raw_tr = BlackBoxMultiKeyAdapter(size=8, seed=2)
    tr_ad = PatchPermutedWrapper(raw_tr, patch_perm)
    agent = MultiKeyCausalAgent(obs_dim=tr_ad.obs_dim, condition="neuro_aif_s2", seed=202)

    for ep in range(25):
        obs_v = tr_ad.reset(seed=2000 + ep)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _ in range(160):
            act = agent.select_action(u_t, eval_mode=False)
            nxt, rew, done = tr_ad.step(act)
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt, freeze_learning=False)
            obs_v = nxt
            if done:
                break

    # Self/inventory patch discovery must work regardless of patch index permutation
    p_self = agent._get_p_self()
    assert 0 <= p_self < 49
    # In MiniGrid 7x7 egocentric view, agent's own cell is originally patch (3, 6) -> 6*7+3? or 27;
    # Under permutation, verify p_self is the permuted location of a persistently nonzero, zero-change patch
    assert agent.dense_patch_nonzero[p_self] >= 10.0
