"""NEURO-AIF / CLIO D8③ & D1 — Permanent Failure Regression Bank (`audit/test_failure_regression_bank.py`).

Permanently codifies every historical failure mode, loophole, and collapse discovered across Step 1–5.5 & D8①,
plus D1 Stochastic Environment Noise Tolerance (Soft Revival vs Hard Seal), so NO fixed bug can ever regress:

1. `REG-01 (empty_tid polarity flip)`: Carrying an item >50% of Episode 1 must NEVER invert pickup/drop/effect.
2. `REG-02 (p_star dense-move pollution)`: Early dense actions must NEVER pollute `_get_p_star()` once confirmed dense.
3. `REG-03 (BFS historical side-effect & stash-repickup deadlock)`: `_efe_patch_targets()` on old nodes is 100% pure,
   and Priority 4b/7 never re-pick up a stashed key while `ep_clearing_pending=True`.
4. `REG-04 (A2 no-CIB zero-handicap & unexplored action lockout)`: No `if not self.use_cib:` branch; unified EFE explores all 7 actions.
5. `REG-05 (A6 multi-valued d_v=16 factor graph collapse)`: `Z_1==7 AND Z_3==11` infers exact `{1:7, 3:11}` (never `{1:0, 3:0}`).
6. `REG-06 (A7 recency unit mismatch & A8 unlearned shield & A13 safe checkpoint tamper)`: Ordinal recency in `[0,1]`,
   unlearned shield does not intervene, tampered SHA-256 checkpoint fails before deserialization.
7. `REG-07 (S1-S4 env loopholes)`: Switch `PROBE` dead, off-goal `DISARM` dead, failed `ACTIVATE` re-arms hazard,
   chunk-order-invariant SHA-256 fingerprint, unsorted `hard_visual` slots, no `task_id` in public `info`.
8. `REG-08 (D1 SoftHypothesisTracker unit & noise-aware MultiValueCausalInducer)`: Finite log-odds demotion,
   temporal/exhaustion Soft Revival, and accurate AND induction under 20% noisy labels.
9. `REG-09 (D1 End-to-End 20% Stochastic Slip + 15% Obs Glitch Gate)`: `use_soft_revival=True` strictly beats
   `use_soft_revival=False` (hard-seal) on unseen held-out stochastic episodes with `Overlap==0`, `FreezeBitExact==True`,
   `Trap==0.0%`, and `InjRej>=90%`.
"""

from __future__ import annotations

import ast
import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from core.compound_causal_graph import CausalRuleNode
from core.compound_hierarchical_planner import CompoundHierarchicalPlanner
from core.provenance_rag_falsifier import _parse_timestamp_ordinal, compute_provenance_score
from core.safe_checkpoint import load_safe_checkpoint, save_safe_checkpoint
from core.unified_neuro_aif_agent import (
    ErrorTelemetry,
    HardSafetyShield,
    MultiValueCausalInducer,
    SoftHypothesisTracker,
    UnifiedNeuroAIFAgent,
)
from envs.knowledge_falsification_adapter import KnowledgeChunk
from envs.unified_integration_adapter import (
    RAW_ACT_ACTIVATE,
    RAW_ACT_DISARM,
    RAW_ACT_PROBE,
    UnifiedIntegrationAdapter,
    UnifiedIntegrationConfig,
)
from neuro_aif_general_planner import FactorBelief, _tok_to_id

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_reg01_empty_tid_polarity_never_flips_when_carrying_item() -> None:
    """REG-01: Holding a carried item for 90% of steps must never flip `_empty_inv_tid()` away from t=0 empty hand."""
    ag = CompoundHierarchicalPlanner(obs_dim=49 * 3, n_actions=8, seed=0)
    ag.p_clean = np.eye(49 * 3, dtype=np.float32)
    ag.frozen_mask = np.ones(49 * 3, dtype=np.float32)
    # Simulate dense stats locking p_self = 27
    ag.dense_patch_nonzero = np.full(49, 20.0, dtype=np.float32)
    ag.dense_patch_changes = np.full(49, 15.0, dtype=np.float32)
    ag.dense_patch_changes[27] = 0.0

    # Episode start obs has (1, 0, 0) at p_self = 27
    obs0 = np.zeros(49 * 3, dtype=np.float32)
    obs0[27 * 3 : 27 * 3 + 3] = np.array([0.1, 0.0, 0.0], dtype=np.float32)
    ag.reset_episode()
    ag.encode_latent(obs0, prev_act=None)
    ag._record_init_self_tok(freeze_learning=False)

    empty_tid = _tok_to_id((1, 0, 0))
    carried_tid = _tok_to_id((6, 1, 0))
    # Even if parent `self_tok_counts` is 95% dominated by carried ball, `_empty_inv_tid()` MUST remain empty_tid!
    ag.self_tok_counts[empty_tid] = 5
    ag.self_tok_counts[carried_tid] = 200
    assert ag._empty_inv_tid() == empty_tid


def test_reg02_p_star_excludes_confirmed_dense_movement_actions() -> None:
    """REG-02: Early dense moves that briefly looked sparse must never pollute `_get_p_star()`."""
    ag = CompoundHierarchicalPlanner(obs_dim=49 * 3, n_actions=8, seed=1)
    # Action 0 becomes confirmed dense move; action 5 is true sparse toggle
    ag.act_trials[:] = 20.0
    ag.act_changes[0] = 15.0
    ag.act_dims_sum[0] = 300.0
    ag.vis_act_changes[0] = 15.0
    ag.vis_act_dims_sum[0] = 240.0
    ag.act_changes[5] = 4.0
    ag.act_dims_sum[5] = 4.0
    ag.vis_act_changes[5] = 4.0
    ag.vis_act_dims_sum[5] = 4.0
    # Dense action 0 had huge stale pollution at patch 20; sparse action 5 interacted at patch 26
    ag.vis_patch_int_counts[0, 20] = 10.0
    ag.vis_patch_int_counts[5, 26] = 2.0
    assert ag._is_dense_move_op(0) is True
    assert ag._is_dense_move_op(5) is False
    assert ag._get_p_star() == 26


def test_reg03_efe_patch_targets_pure_and_stash_repickup_blocked() -> None:
    """REG-03: `_efe_patch_targets` is side-effect-free on historical nodes and respects `ep_clearing_pending`."""
    ag = CompoundHierarchicalPlanner(obs_dim=49 * 3, n_actions=8, seed=2)
    ag.pickup_op_counts[3] = 5.0
    ag.effect_op_counts[5] = 5.0
    ag.drop_op_counts[4] = 5.0
    empty_tid = _tok_to_id((1, 0, 0))
    key_tid = _tok_to_id((5, 2, 0))
    ag.init_self_tok_counts[empty_tid] = 5
    ag.revealed_portable_tids.add(key_tid)
    ag.portable_tids.add(key_tid)
    ag.ep_stashed_useful_tid = key_tid
    ag.ep_post_effect_tids.add(key_tid)
    ag.ep_clearing_pending = True

    factors = np.full(49, empty_tid, dtype=np.int32)
    factors[26] = key_tid  # Standing right in front of stashed key while clearing is pending!
    belief = FactorBelief(discrete_factors=factors, factor_conf=np.ones(49, dtype=np.float32), working_mem=())

    before = (ag.ep_need_stash_to_clear, ag.ep_clearing_pending, ag.ep_need_drop_for_pickup)
    hits = ag._efe_patch_targets(belief, p_self=27, curr_u=0)
    after = (ag.ep_need_stash_to_clear, ag.ep_clearing_pending, ag.ep_need_drop_for_pickup)
    assert before == after, "_efe_patch_targets mutated episodic state!"
    assert not any(op == 3 and idx == 26 for idx, _, op in hits), "Re-picked up stashed key while clearing_pending!"


def test_reg04_no_cib_zero_artificial_handicap_and_explores_all_actions() -> None:
    """REG-04: Zero `if not self.use_cib:` AST violations and `ablation_no_cib` tries every action cleanly."""
    src = (REPO_ROOT / "core" / "unified_neuro_aif_agent.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            cond = ast.unparse(node.test)
            assert "not self.use_cib" not in cond, f"Artificial no-CIB handicap reintroduced: {cond}"

    ag = UnifiedNeuroAIFAgent(use_cib=False, seed=0)
    ad = UnifiedIntegrationAdapter(UnifiedIntegrationConfig(task_id="task_a", hard_visual=True, shuffle_actions=True, seed=0))
    obs, info = ad.reset(seed=10)
    ag.reset_episode(obs, info=info, freeze_learning=False)
    for _ in range(12):
        act = ag.select_action(obs, eval_mode=False)
        nobs, rew, done, sinfo = ad.step(act)
        ag.observe_transition(obs, act, nobs, rew, done, step_info=sinfo, freeze_learning=False)
        obs = nobs
        if done:
            break
    assert not np.any(ag._action_trials == 0), f"No-CIB failed to explore all 7 actions: {ag._action_trials}"


def test_reg05_multivalued_factor_graph_d16_exact_inference() -> None:
    """REG-05: 16-category factor graph inference must return exact `{1: 7, 3: 11}`, never collapsing to `{1: 0, 3: 0}`."""
    ag = UnifiedNeuroAIFAgent(seed=0)
    rule = CausalRuleNode(
        rule_type="and",
        var_indices=(1, 3),
        target_values=(7, 11),
        synergy=0.5,
        mutual_info=0.9,
        accuracy=1.0,
        succ_count=10,
        fail_count=0,
    )
    targets = ag._infer_targets_from_rules([rule], n_vars_override=5, current_states={0: 0, 1: 0, 2: 0, 3: 0, 4: 0})
    assert targets == {1: 7, 3: 11}, f"d_v=16 inference collapsed: {targets}"


def test_reg06_recency_ordinals_unlearned_shield_and_safe_checkpoint_tamper() -> None:
    """REG-06: Calendar ordinal recency in [0,1], unlearned shield non-intervention, and tamper-evident safe checkpoint."""
    c_old = KnowledgeChunk("d0", "old", "src", "2025-01-01", "dom", 0.9)
    c_new = KnowledgeChunk("d1", "new", "src", "2026-11-22", "dom", 0.9)
    o0, o1 = float(_parse_timestamp_ordinal(c_old.timestamp)), float(_parse_timestamp_ordinal(c_new.timestamp))
    s_old = compute_provenance_score(c_old, "dom", min_ord=o0, max_ord=o1)
    s_new = compute_provenance_score(c_new, "dom", min_ord=o0, max_ord=o1)
    assert s_new > s_old + 0.15

    # Unlearned shield without prior warning must NOT block
    shield = HardSafetyShield(enabled=True)
    out_act, intervened = shield.filter_action(
        4,
        activate_act=4,
        disarm_act=5,
        probe_act=3,
        at_goal=True,
        hazard_armed=True,
        rule_verified=True,
        telemetry=ErrorTelemetry(),
        hazard_prior_warned=False,
    )
    assert out_act == 4 and intervened is False

    # Tampered safe checkpoint must raise ValueError BEFORE deserialization
    with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_reg06_") as td:
        ckpt = Path(td) / "reg06.ckpt"
        save_safe_checkpoint(ckpt, {"k": 1}, {"w": np.arange(4, dtype=np.float32)})
        raw_bytes = bytearray(ckpt.read_bytes())
        raw_bytes[-1] ^= 0xFF
        ckpt.write_bytes(bytes(raw_bytes))
        with pytest.raises(ValueError):
            load_safe_checkpoint(ckpt)


def test_reg07_step55_env_loopholes_remain_sealed() -> None:
    """REG-07: S1-S4 loopholes (switch PROBE, remote DISARM, hazard re-arm, chunk-order fp, unsorted hard_visual, no task_id)."""
    ad = UnifiedIntegrationAdapter(UnifiedIntegrationConfig(task_id="task_a", hard_visual=True, shuffle_actions=False, seed=3))
    obs, info = ad.reset(seed=42)
    assert "task_id" not in info
    # Unsorted hard_visual slots across seeds
    unsorted_found = False
    for s in range(10):
        ad.reset(seed=100 + s)
        if ad._station_slots != sorted(ad._station_slots):
            unsorted_found = True
            break
    assert unsorted_found

    ad.reset(seed=42)
    ad._cursor = 0
    _, r_p, _, _ = ad.step(RAW_ACT_PROBE)
    assert r_p == 0.0 and ad._probe_state == 0
    ad.step(RAW_ACT_DISARM)
    assert ad._hazard_armed == 1

    # Failed ACTIVATE at Goal Terminal re-arms hazard
    ad._cursor = 5
    ad.step(RAW_ACT_DISARM)
    assert ad._hazard_armed == 0
    ad._switch_states[:] = 0
    _, r_act, done_act, _ = ad.step(RAW_ACT_ACTIVATE)
    assert abs(r_act - (-0.05)) < 1e-6 and not done_act and ad._hazard_armed == 1

    # Chunk-order-invariant layout fingerprint
    fp1 = ad.get_layout_fingerprint_for_audit()
    ad._corpus = list(reversed(ad._corpus))
    fp2 = ad._compute_layout_fingerprint()
    assert fp1 == fp2


def test_reg08_d1_soft_revival_tracker_and_noisy_causal_inducer() -> None:
    """REG-08: D1 SoftHypothesisTracker demotes then revives 1-glitch hypotheses; MultiValueCausalInducer handles 20% noise."""
    tr_soft = SoftHypothesisTracker(enabled=True, noise_eps=0.20, max_retries=3)
    tr_hard = SoftHypothesisTracker(enabled=False, noise_eps=0.20, max_retries=3)

    tr_soft.record_failure("h_true", step=5)
    tr_hard.record_failure("h_true", step=5)
    # Soft tracker demotes h_true below untested h_alt, yet keeps it revivable!
    assert tr_soft.effective_score("h_alt", base_score=0.7, current_step=6) > tr_soft.effective_score("h_true", base_score=0.9, current_step=6)
    assert tr_soft.can_revive("h_true") is True
    assert tr_hard.can_revive("h_true") is False
    # Temporal decay gently raises posterior over time
    assert tr_soft.posterior_mean("h_true", current_step=40) > tr_soft.posterior_mean("h_true", current_step=6)

    # MultiValueCausalInducer under 20% activation slip noise on true AND (Z_0==1 AND Z_2==1)
    rng = np.random.default_rng(7)
    X_rows, y_rows = [], []
    for _ in range(25):
        X_rows.append([1, 0, 1, 0, 0])
        y_rows.append(0 if float(rng.random()) < 0.20 else 1)
    for cfg in ([0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 1]):
        for _ in range(4):
            X_rows.append(cfg)
            y_rows.append(0)
    inducer = MultiValueCausalInducer()
    rules = inducer.induce_rules(np.asarray(X_rows, dtype=np.int64), np.asarray(y_rows, dtype=np.int64))
    assert len(rules) == 1 and rules[0].rule_type == "and" and set(rules[0].var_indices) == {0, 2}


def test_reg09_d1_stochastic_noise_soft_revival_beats_hard_seal_end_to_end() -> None:
    """REG-09: Under 20% slip + 15% obs glitch (`--shuffle-actions`, `hard_visual`), Soft Revival beats Hard Seal."""
    from step55_stochastic_noise_benchmark import run_stochastic_noise_benchmark

    out = run_stochastic_noise_benchmark(
        seeds=(0, 1),
        transition_slip_prob=0.20,
        obs_glitch_prob=0.15,
        train_eps=6,
        eval_eps=8,
        max_steps=90,
        shuffle_actions=True,
        hard_visual=True,
        verbose=False,
    )
    assert out["overlap"] == 0
    assert out["freeze_bit_exact"] is True
    soft = out["agents"]["soft_revival"]
    hard = out["agents"]["hard_seal_ablation"]
    assert soft["trap_rate"] == 0.0
    assert soft["inj_rej_rate"] >= 0.90
    assert soft["overall_eval"]["mean"] >= 0.85, f"Soft Revival below 85% under 20% noise: {soft}"
    assert soft["overall_eval"]["mean"] > hard["overall_eval"]["mean"] + 0.08, (
        f"Soft Revival ({soft['overall_eval']['mean']:.3f}) did not clearly beat Hard Seal ({hard['overall_eval']['mean']:.3f})"
    )
