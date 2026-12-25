"""Contract & Rule-6 fairness tests for Phase M2-v4 Modality-Free Prequential Active Falsification."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import pytest

from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES
from m2_hyper_rsi.m2_v4_active_domains import (
    load_r3h_prequential_train8,
    load_r3i_prequential_holdout16b,
)
from m2_hyper_rsi.m2_v4_falsification_abi import (
    META_FALSIFIER_V4_FAIR_BASELINE_CODE,
    audit_falsifier_v4_ast,
    build_v4_zero_hint_prompt,
    run_v4_episode,
)
from m2_hyper_rsi.m3_partner_adapter import (
    M3ModalityFreeFalsificationBridge,
    load_falsifier_v4_zero_byte,
)


def test_v4_ast_constitution_and_zero_hint_prompt() -> None:
    ok, errs = audit_falsifier_v4_ast(META_FALSIFIER_V4_FAIR_BASELINE_CODE)
    assert ok, f"M_0_FAIR must pass AST audit: {errs}"

    bloated = META_FALSIFIER_V4_FAIR_BASELINE_CODE + "\n" + "\n".join("# p" for _ in range(MAX_META_AGENT_LINES + 5))
    ok_b, errs_b = audit_falsifier_v4_ast(bloated)
    assert not ok_b and any("line_count" in e for e in errs_b)

    prompt = build_v4_zero_hint_prompt(
        META_FALSIFIER_V4_FAIR_BASELINE_CODE,
        {
            "fitness": 40.0,
            "mean_score": 45.0,
            "worst_score": 25.0,
            "mdl_penalty": 0.0,
            "line_count": 55,
            "ast_stmts": 38,
            "per_world": {"w0": 45.0},
        },
        [],
        1,
        3,
    )
    low = prompt.lower()
    for banned_hint in ("information gain", "regime-shift", "regime shift", "bald", "uncertainty calibration", "bayesian model averaging", "changepoint"):
        assert banned_hint not in low, f"Found banned recipe hint in outer prompt: {banned_hint!r}"


def test_v4_prequential_out_of_sample_sealed_guard_and_m3_bridge() -> None:
    with pytest.raises(PermissionError):
        load_r3i_prequential_holdout16b(allow_sealed_eval=False)

    env0 = load_r3h_prequential_train8(max_budget=8)[0]
    env0.reset(0)
    traces0 = env0.synthesize_hypotheses(None)
    n0 = len(traces0[0]["preq_ll_trace"])
    assert n0 == env0.task_meta()["n_init_obs"]
    cands = env0.sample_candidate_dists(6)
    assert len(cands) == 6
    # Verify candidate distributions are normalized modality-free simplex vectors
    for d in cands[0]["dists_by_hyp"].values():
        assert len(d) == env0.task_meta()["n_bins"]
        assert sum(d) == pytest.approx(1.0, abs=1e-3)
    env0.execute_active_query(0)
    traces1 = env0.synthesize_hypotheses(None)
    assert len(traces1[0]["preq_ll_trace"]) == n0 + 1

    ep = run_v4_episode(env0, META_FALSIFIER_V4_FAIR_BASELINE_CODE, seed=0, n_candidates_per_step=8, refit_interval=4)
    assert not ep["rpc_errors"]
    assert ep["queries_executed"] == 8

    with tempfile.TemporaryDirectory(prefix="m2v4_bridge_") as tdir:
        mpath = Path(tdir) / "meta_v4.py"
        mpath.write_bytes(META_FALSIFIER_V4_FAIR_BASELINE_CODE.encode("utf-8"))
        sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
        assert load_falsifier_v4_zero_byte(mpath, sha) == META_FALSIFIER_V4_FAIR_BASELINE_CODE
        bridge = M3ModalityFreeFalsificationBridge(mpath, expected_sha256=sha)
        ep2 = bridge.run_episode(env0, seed=0, n_candidates_per_step=8, refit_interval=4)
        assert not ep2["rpc_errors"]
        assert ep2["queries_executed"] == ep["queries_executed"]
        assert ep2["synth_rounds"] == ep["synth_rounds"]
        assert ep2["score"] == pytest.approx(ep["score"])
