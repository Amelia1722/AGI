"""Audit-Proof Invariant & Breakthrough Tests for D8① (`MiniGrid-ObstructedMaze-1Dlhb-v0`)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PLANNER_PATH = REPO_ROOT / "core" / "compound_hierarchical_planner.py"


def test_d8_compound_planner_zero_domain_hardcoding_ast_audit() -> None:
    """Verify core/compound_hierarchical_planner.py contains ZERO hardcoded MiniGrid object/color/action names."""
    src = PLANNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:]
    exec_code = ast.unparse(tree)
    for forbidden in ("'box'", "'ball'", "'key'", "'door'", "'blue'", "'green'", "'purple'", "'ObstructedMaze'", "ACT_FORWARD", "ACT_PICKUP", "ACT_DROP", "ACT_TOGGLE"):
        assert forbidden not in exec_code, f"Domain hardcoding detected in compound planner: {forbidden}"


def test_d8_group_theoretic_fwd_shift_and_compound_rules_under_shuffle() -> None:
    """Verify group-theoretic fwd_act, self-supervised p_ahead, and Step 5A compound rules under --shuffle-actions."""
    from core.compound_hierarchical_planner import CompoundHierarchicalPlanner
    from envs.blackbox_step2_adapter import ACT_FORWARD, BlackBoxStep2Adapter

    ad = BlackBoxStep2Adapter(env_id="MiniGrid-ObstructedMaze-1Dlhb-v0", seed=0, shuffle_actions=True)
    ag = CompoundHierarchicalPlanner(obs_dim=ad.obs_dim, n_actions=ad.n_actions, seed=200)
    expected_fwd = ad._action_perm.index(ACT_FORWARD)

    for ep in range(15):
        obs = ad.reset(seed=ep)
        ag.reset_episode()
        _, u_t = ag.encode_latent(obs, prev_act=None)
        for _ in range(ad._max_steps):
            act = ag.select_action(u_t, eval_mode=False)
            nobs, rew, done = ad.step(act)
            u_t = ag.observe_transition(obs, u_t, act, rew, nobs, freeze_learning=False, done=done)
            obs = nobs
            if done:
                break

    assert ag._get_fwd_act() == expected_fwd, f"Wrong fwd_act: got {ag._get_fwd_act()}, expected {expected_fwd}"
    p_star = ag._get_p_star()
    assert p_star is not None
    p_ahead, nbrs = ag._get_p_star_neighbors(p_star)
    assert p_ahead is not None and len(nbrs) >= 1, f"Failed self-supervised spatial neighbor discovery: {p_ahead}, {nbrs}"
    assert ag.pickup_requires_empty_hand is True, "Failed to induce pickup empty_hand_and precondition!"


def test_d8_obstructed_maze_1dlhb_breakthrough_shuffled_overlap_zero_and_freeze() -> None:
    """D8① Breakthrough Gate: Real MiniGrid-ObstructedMaze-1Dlhb-v0 >= 70% under --shuffle-actions, Overlap==0, FreezeBitExact."""
    from step55_obstructed_maze_benchmark import run_obstructed_maze_benchmark

    out = run_obstructed_maze_benchmark(
        env_id="MiniGrid-ObstructedMaze-1Dlhb-v0",
        seeds=(0, 1),
        train_episodes=25,
        eval_episodes=10,
        shuffle_actions=True,
        agents=("compound_hierarchical",),
        verbose=False,
    )
    assert out["overlap"] == 0
    assert out["freeze_bit_exact"] is True
    res = out["agents"]["compound_hierarchical"]
    assert res["eval_solve"]["mean"] >= 0.70, f"1Dlhb EvalSolve below 70% gate: {res['eval_solve']}"
    assert res["eval_noise"] <= 0.05, f"1Dlhb EvalNoise > 0.05: {res['eval_noise']}"
