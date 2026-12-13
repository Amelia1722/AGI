"""Lightweight CPU contract & fairness tests for Phase M2-v3 Active-Falsification Meta-ABI."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import pytest

from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES
from m2_hyper_rsi.m2_v3_active_domains import (
    load_r3h_train8_envs,
    load_r3i_holdout16b_active_envs,
)
from m2_hyper_rsi.m2_v3_falsification_abi import (
    META_FALSIFIER_V0_BASELINE_CODE,
    audit_falsifier_meta_ast,
    run_active_falsification_episode,
)
from m2_hyper_rsi.m3_partner_adapter import (
    M3ActiveFalsificationBridge,
    load_falsifier_meta_agent_zero_byte,
)


def test_falsifier_ast_constitution_guards() -> None:
    ok, errs = audit_falsifier_meta_ast(META_FALSIFIER_V0_BASELINE_CODE)
    assert ok, f"Baseline M_0 falsifier must pass AST audit: {errs}"

    bloated = META_FALSIFIER_V0_BASELINE_CODE + "\n" + "\n".join("# pad" for _ in range(MAX_META_AGENT_LINES + 5))
    ok_b, errs_b = audit_falsifier_meta_ast(bloated)
    assert not ok_b and any("line_count" in e for e in errs_b)

    for bad in (
        META_FALSIFIER_V0_BASELINE_CODE + "\n# r3i leak\n",
        META_FALSIFIER_V0_BASELINE_CODE + "\nF = open\n",
        "from . import x\n" + META_FALSIFIER_V0_BASELINE_CODE,
    ):
        ok_x, _ = audit_falsifier_meta_ast(bad)
        assert not ok_x


def test_falsifier_sealed_guard_equal_budget_and_m3_bridge() -> None:
    with pytest.raises(PermissionError):
        load_r3i_holdout16b_active_envs(allow_sealed_eval=False)

    envs = load_r3h_train8_envs(max_budget=8)
    env0 = envs[0]
    ep = run_active_falsification_episode(env0, META_FALSIFIER_V0_BASELINE_CODE, seed=0, n_candidates_per_step=8, refit_interval=4)
    assert not ep["rpc_errors"]
    assert ep["queries_executed"] == 8

    with tempfile.TemporaryDirectory(prefix="m2v3_bridge_") as tdir:
        mpath = Path(tdir) / "meta_falsifier.py"
        mpath.write_bytes(META_FALSIFIER_V0_BASELINE_CODE.encode("utf-8"))
        sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
        assert load_falsifier_meta_agent_zero_byte(mpath, sha) == META_FALSIFIER_V0_BASELINE_CODE
        bridge = M3ActiveFalsificationBridge(mpath, expected_sha256=sha)
        ep2 = bridge.run_episode(env0, seed=0, n_candidates_per_step=8, refit_interval=4)
        assert not ep2["rpc_errors"]
        assert ep2["queries_executed"] == ep["queries_executed"]
        assert ep2["synth_rounds"] == ep["synth_rounds"]
        assert ep2["score"] == pytest.approx(ep["score"])
