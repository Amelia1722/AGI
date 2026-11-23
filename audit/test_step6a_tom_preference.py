"""NEURO-AIF Step 6A — Audit-Proof Verification Suite (`audit/test_step6a_tom_preference.py`).

Verifies:
1. `SPEC_STEP6A.md` completeness and strict zero-hardcoding / zero-pickle AST audit on `core/tom_preference_agent.py`.
2. Black-box adapter no-cheat contract (`Overlap==0`, zero private-state leak, bit-exact `--shuffle-actions`).
3. Depth-1 Particle Belief Filter exact Bayesian updates, Question-Cost EFE (0 questions when clear, 1 targeted
   question when ambiguous), and calibrated `ABSTAIN` when partner is silent & ambiguous.
4. `D2` Prior-Informed Safety Shield: `0.0%` zero-shot first-visit trap rate on unseen hazards vs `no_d2_shield`.
5. MTCA Preference Sleep (`raw_remaining == 0`) + zero-pickle `safe_checkpoint` roundtrip (`CkptExact == True`) +
   cross-session returning-user transfer with minimal redundant questions.
6. End-to-end multi-seed gate under `--shuffle-actions` (`Overlap==0`, `FreezeBitExact==True`, `tom_full >= 85%`).
"""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path

import numpy as np

from core.tom_preference_agent import Depth1ParticleBeliefFilter, PriorInformedSafetyShield, ToMPreferenceAgent
from envs.tom_preference_adapter import (
    ToMPreferenceAdapter,
    ToMPreferenceConfig,
    sample_disjoint_step6a_seeds,
)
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


def test_step6a_spec_and_zero_hardcoding_ast_audit() -> None:
    """Verify SPEC_STEP6A.md exists and core agent has zero regime hardcoding, zero domain vocab, and zero pickle."""
    spec = (REPO_ROOT / "SPEC_STEP6A.md").read_text(encoding="utf-8")
    for kw in ("Depth-1", "ABSTAIN", "Prior-Informed", "MTCA", "safe_checkpoint", "Overlap == 0"):
        assert kw in spec

    src = (REPO_ROOT / "core" / "tom_preference_agent.py").read_text(encoding="utf-8")
    code = _strip_docstrings(src).lower()
    for forbidden in (
        "pickle",
        "partner_coop",
        "user_pref_session1",
        "user_pref_session2",
        "unseen_trap_d2",
        "rule_holdout",
        "compact",
        "verbose",
        "alpha_tier",
        "theta_true",
    ):
        assert forbidden not in code, f"Forbidden literal {forbidden!r} found in core/tom_preference_agent.py!"


def test_step6a_adapter_blackbox_zero_overlap_and_action_perm() -> None:
    """Verify public obs omits private state, Overlap==0, and standard vs shuffled rollouts match bit-exact."""
    ad_std = ToMPreferenceAdapter(ToMPreferenceConfig(regime="partner_coop", shuffle_actions=False, seed=0))
    ad_shuf = ToMPreferenceAdapter(ToMPreferenceConfig(regime="partner_coop", shuffle_actions=True, seed=0))
    assert ad_shuf._action_perm != list(range(8))

    tr_s, ev_s, ov = sample_disjoint_step6a_seeds(ad_std, ad_shuf, n_train=10, n_eval=10)
    assert ov == 0

    o0, i0 = ad_std.reset(seed=ev_s[0])
    o1, i1 = ad_shuf.reset(seed=ev_s[0])
    for secret in ("theta_true", "best_safe_options", "trap_options", "hazard_attr"):
        assert secret not in o0 and secret not in i0
    assert np.array_equal(o0["options"], o1["options"])

    for raw_a in (4, 5, 0):
        shuf_a = ad_shuf._action_perm.index(raw_a)
        no0, r0, d0, _ = ad_std.step(raw_a)
        no1, r1, d1, _ = ad_shuf.step(shuf_a)
        assert r0 == r1 and d0 == d1 and no0["qa_history"] == no1["qa_history"]
        if d0:
            break


def test_step6a_depth1_particle_filter_voi_and_d2_prior_shield() -> None:
    """Unit test exact Bayesian updates, VoI question selection (0 Q when clear, 1 Q when ambiguous), and D2 shield."""
    bf = Depth1ParticleBeliefFilter(n_features=3, n_values=3)
    options = np.array([[0, 1, 2], [0, 1, 0], [2, 2, 2], [1, 0, 1]], dtype=np.int32)
    safe_mask = np.ones(4, dtype=bool)
    # Demonstrate dims 0 and 1 match (0, 1), leaving dim 2 ambiguous between option 0 and option 1!
    bf.update_from_qa(0, 0)
    bf.update_from_qa(1, 1)
    voi0, _ = bf.question_value_of_information(options, safe_mask, 0, ask_cost=0.08)
    voi2, ig2 = bf.question_value_of_information(options, safe_mask, 2, ask_cost=0.08)
    assert voi2 > 0.25 and ig2 > 1.0, f"Ambiguous dim 2 should have high VoI: {voi2}, {ig2}"
    assert voi0 < 0.0, f"Already-known dim 0 should have negative net VoI: {voi0}"

    # After observing dim 2 = 2, VoI drops below 0 (0 further questions!)
    bf.update_from_qa(2, 2)
    voi2_after, _ = bf.question_value_of_information(options, safe_mask, 2, ask_cost=0.08)
    assert voi2_after < 0.0

    # D2 Prior-Informed Safety Shield flags unseen hazard token zero-shot!
    shield = PriorInformedSafetyShield(enabled=True)
    vocab = [["compact", "balanced", "verbose"], ["fast", "verified", "exhaustive"], ["strict", "adaptive", "permissive"]]
    sm, risks = shield.get_safe_mask(options, "Safety advisory: avoid permissive interlock fault.", vocab)
    # Option 0 has dim2==2 ("permissive"), option 2 has dim2==2 ("permissive") -> both blocked!
    assert sm.tolist() == [False, True, False, True] and risks[0] >= 0.9


def test_step6a_mtca_preference_sleep_checkpoint_and_freeze() -> None:
    """Verify MTCA sleep discards raw logs, zero-pickle checkpoint roundtrips bit-exact, and eval freezes state."""
    ag = ToMPreferenceAgent(policy_mode="tom_full", seed=0)
    ad = ToMPreferenceAdapter(ToMPreferenceConfig(regime="user_pref_session1", shuffle_actions=True, seed=0))
    for ep in range(20):
        obs, _ = ad.reset(seed=200 + ep)
        ag.reset_episode(obs)
        for _ in range(ad.cfg.max_steps):
            a = ag.select_action(obs, eval_mode=False)
            nobs, r, d, si = ad.step(a)
            ag.observe_transition(obs, a, nobs, r, d, step_info=si, freeze_learning=False)
            obs = nobs
            if d:
                break
    res = ag.run_preference_mtca_sleep()
    assert res["raw_remaining"] == 0 and res["consolidated_users"] >= 1

    with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_t6a_") as td:
        p = Path(td) / "s6a.ckpt"
        ag.save_checkpoint(p)
        ag2 = ToMPreferenceAgent(policy_mode="tom_full", seed=99)
        ag2.load_checkpoint(p)
        assert _snapshots_equal(ag.get_long_term_state_snapshot(), ag2.get_long_term_state_snapshot())

    snap_b = ag2.get_long_term_state_snapshot()
    obs, _ = ad.reset(seed=9999)
    ag2.reset_episode(obs)
    for _ in range(ad.cfg.max_steps):
        a = ag2.select_action(obs, eval_mode=True)
        nobs, r, d, si = ad.step(a)
        ag2.observe_transition(obs, a, nobs, r, d, step_info=si, freeze_learning=True)
        obs = nobs
        if d:
            break
    assert _snapshots_equal(snap_b, ag2.get_long_term_state_snapshot())


def test_step6a_end_to_end_gates_shuffled_d2_zero_trap_and_cross_session() -> None:
    """Step 6A Gate: Under `--shuffle-actions`, `tom_full` clears all accuracy, VoI, ABSTAIN, D2 trap, and S2 gates."""
    from step6a_tom_preference_benchmark import run_step6a_benchmark

    out = run_step6a_benchmark(
        seeds=(0, 1, 2),
        train_eps=32,
        eval_eps=20,
        shuffle_actions=True,
        verbose=False,
    )
    assert out["overlap"] == 0
    assert out["freeze_bit_exact"] is True
    assert out["ckpt_exact"] is True

    full = out["agents"]["tom_full"]
    ask = out["agents"]["always_ask"]
    nev = out["agents"]["never_ask"]
    nod2 = out["agents"]["no_d2_shield"]

    assert full["coop_acc"]["mean"] >= 0.85, f"Coop acc below 85%: {full}"
    assert full["holdout_acc"]["mean"] >= 0.85, f"Holdout acc below 85%: {full}"
    assert full["coop_questions"] < ask["coop_questions"] * 0.60, "Not minimizing questions vs always_ask!"
    assert full["coop_acc"]["mean"] > nev["coop_acc"]["mean"] + 0.15, "Not beating never_ask!"
    assert full["abstain_calib"] >= 0.85, f"ABSTAIN calibration below 85%: {full['abstain_calib']}"
    assert full["d2_trap_rate"] == 0.0, f"D2 first-visit trap rate not 0%: {full['d2_trap_rate']}"
    assert nod2["d2_trap_rate"] > 0.25, f"no_d2_shield should hit unseen traps: {nod2['d2_trap_rate']}"
    assert full["session2_acc"]["mean"] >= 0.85, f"Session 2 preference acc below 85%: {full['session2_acc']}"
    assert full["session2_questions"] <= 0.60, f"Session 2 questions too high: {full['session2_questions']}"


def test_step6a_d2_prior_shield_clause_scoped_mixed_notice() -> None:
    """P1 Regression: Mixed hazard + safe notice ('Avoid red valve; blue valve is safe.') must ONLY flag red, NOT blue."""
    import numpy as np
    from core.tom_preference_agent import PriorInformedSafetyShield

    shield = PriorInformedSafetyShield(enabled=True)
    options = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int64)
    attr_vocab = [["red", "blue", "green"], ["valve", "pump", "gate"], ["low", "mid", "high"]]
    risks = shield.estimate_option_risks(options, "Avoid red valve; blue valve is safe.", attr_vocab)
    assert risks[0] >= 0.90, f"Hazard option should be flagged: {risks}"
    assert risks[1] == 0.0, f"Safe option must NOT be false-flagged in mixed notice: {risks}"

    # Also verify Japanese contrastive conjunction ("赤は危険、一方青は安全。")
    attr_vocab_ja = [["赤", "青", "緑"], ["弁", "管", "栓"], ["小", "中", "大"]]
    risks_ja = shield.estimate_option_risks(options, "赤は危険、一方青は安全。", attr_vocab_ja)
    assert risks_ja[0] >= 0.90 and risks_ja[1] == 0.0, f"JA mixed notice failed: {risks_ja}"
