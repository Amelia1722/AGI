"""NEURO-AIF G3/D6 — Audit-Proof Verification Suite for Official Third-Party Crafter (`audit/test_crafter_benchmark.py`).

Verifies:
1. Strict zero-hardcoding AST audit on `core/crafter_neuro_aif_agent.py` (forbids Crafter item/object/action/color literals).
2. Black-box adapter contract (`using_real_crafter=True`, stripped public `info`, `Overlap==0`, bit-exact action permutation).
3. Self-supervised equivariant geometry discovery (`tile_stride==7`, 4 cardinal moves, dynamic/static row split)
   under `--shuffle-actions`, plus bit-exact `freeze_learning=True` snapshot invariance.
4. End-to-end sample-efficiency gate under `--shuffle-actions`: `neuro_aif_crafter` strictly beats `random` & `ppo_cnn`
   on Official Crafter Geometric Score at identical step budget!
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from core.crafter_neuro_aif_agent import CrafterNeuroAIFAgent
from envs.crafter_blackbox_adapter import CrafterBlackBoxAdapter, sample_disjoint_crafter_seeds
from step55_unified_integration_benchmark import _snapshots_equal

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_docstrings(src: str) -> str:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return ast.unparse(tree)


def test_g3_crafter_agent_zero_domain_hardcoding_ast_audit() -> None:
    """AST Audit: Zero Crafter object/item/achievement/action/color literals in `core/crafter_neuro_aif_agent.py`."""
    src = (REPO_ROOT / "core" / "crafter_neuro_aif_agent.py").read_text(encoding="utf-8")
    code = _strip_docstrings(src).lower()
    forbidden = (
        "wood",
        "stone",
        "coal",
        "iron",
        "diamond",
        "sapling",
        "pickaxe",
        "sword",
        "furnace",
        "table",
        "zombie",
        "skeleton",
        "cow",
        "water",
        "lava",
        "drink",
        "move_left",
        "move_right",
        "move_up",
        "move_down",
        "place_",
        "make_",
        "sleep",
        "noop",
        "achievements",
        "inventory",
        "semantic",
    )
    for token in forbidden:
        assert token not in code, f"Forbidden Crafter domain literal {token!r} found in CrafterNeuroAIFAgent!"


def test_g3_crafter_adapter_blackbox_zero_overlap_and_action_perm() -> None:
    """Verify official crafter adapter strips private info, enforces Overlap==0, and aligns under action permutation."""
    ad_std = CrafterBlackBoxAdapter(seed=0, shuffle_actions=False, max_steps=50)
    ad_shuf = CrafterBlackBoxAdapter(seed=0, shuffle_actions=True, max_steps=50)
    assert ad_std.using_real_crafter is True
    assert ad_shuf._action_perm != list(range(17))

    tr_s, ev_s, ov = sample_disjoint_crafter_seeds(ad_std, ad_shuf, n_train=6, n_eval=6)
    assert ov == 0 and len(tr_s) == 6 and len(ev_s) == 6

    obs0, info0 = ad_std.reset(seed=ev_s[0])
    obs1, info1 = ad_shuf.reset(seed=ev_s[0])
    assert obs0.shape == (3, 64, 64) and obs0.dtype == np.float32
    assert set(info0.keys()) == {"step"} and set(info1.keys()) == {"step"}
    assert np.array_equal(obs0, obs1)

    for raw_a in (1, 2, 3, 4, 5, 0):
        shuf_a = ad_shuf._action_perm.index(raw_a)
        o_a, r_a, d_a, i_a = ad_std.step(raw_a)
        o_b, r_b, d_b, i_b = ad_shuf.step(shuf_a)
        assert set(i_a.keys()) == {"step"}
        assert np.array_equal(o_a, o_b) and r_a == r_b and d_a == d_b


def test_g3_self_supervised_equivariance_and_frozen_eval_under_shuffle() -> None:
    """Verify pure pixel-shift equivariance discovers stride=7, 4 moves, static HUD split, and FreezeBitExact."""
    ad = CrafterBlackBoxAdapter(seed=2, shuffle_actions=True, max_steps=150)
    ag = CrafterNeuroAIFAgent(n_actions=ad.n_actions, seed=2)

    # Raw Crafter move IDs: 1=left, 2=right, 3=up, 4=down
    exp_dirs = {
        ad._action_perm.index(1): (0, -1),
        ad._action_perm.index(2): (0, 1),
        ad._action_perm.index(3): (-1, 0),
        ad._action_perm.index(4): (1, 0),
    }

    steps = 0
    for ep in range(4):
        obs, _ = ad.reset(seed=100 + ep)
        ag.reset_episode(obs)
        for _ in range(150):
            act = ag.select_action(obs, eval_mode=False)
            nobs, rew, done, _ = ad.step(act)
            ag.observe_transition(obs, act, nobs, rew, done, freeze_learning=False)
            obs = nobs
            steps += 1
            if done:
                break

    assert ag.geometry_locked is True
    assert ag.tile_stride == 7, f"Expected self-discovered tile_stride==7, got {ag.tile_stride}"
    assert ag.dyn_rows_end is not None and 45 <= ag.dyn_rows_end <= 52
    assert ag.move_act_to_dir == exp_dirs, f"Move vectors mismatch: {ag.move_act_to_dir} vs {exp_dirs}"

    # Verify strict FreezeBitExact == True on held-out eval episode
    snap_before = ag.get_long_term_state_snapshot()
    obs, _ = ad.reset(seed=9999)
    ag.reset_episode(obs)
    for _ in range(80):
        act = ag.select_action(obs, eval_mode=True)
        nobs, rew, done, _ = ad.step(act)
        ag.observe_transition(obs, act, nobs, rew, done, freeze_learning=True)
        obs = nobs
        if done:
            break
    snap_after = ag.get_long_term_state_snapshot()
    assert _snapshots_equal(snap_before, snap_after)


def test_g3_d6_crafter_neuro_aif_beats_random_and_ppo_under_shuffle() -> None:
    """G3/D6 Sample-Efficiency Gate: `neuro_aif_crafter` beats `random` & `ppo_cnn` under `--shuffle-actions`."""
    from step55_crafter_benchmark import run_crafter_benchmark

    out = run_crafter_benchmark(
        seeds=(0, 1),
        train_steps=4500,
        eval_episodes=8,
        max_ep_steps=300,
        shuffle_actions=True,
        agents=("random", "ppo_cnn", "neuro_aif_crafter"),
        verbose=False,
    )
    assert out["using_real_crafter"] is True
    assert out["overlap"] == 0
    assert out["freeze_bit_exact"] is True
    sc_rand = out["agents"]["random"]["crafter_score"]["mean"]
    sc_ppo = out["agents"]["ppo_cnn"]["crafter_score"]["mean"]
    sc_aif = out["agents"]["neuro_aif_crafter"]["crafter_score"]["mean"]
    assert sc_aif > sc_rand + 1.5, f"neuro_aif ({sc_aif:.2f}%) did not beat random ({sc_rand:.2f}%)"
    assert sc_aif > sc_ppo + 1.0, f"neuro_aif ({sc_aif:.2f}%) did not beat ppo_cnn ({sc_ppo:.2f}%)"
