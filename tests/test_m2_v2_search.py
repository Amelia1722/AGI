"""Lightweight CPU contract tests for M2-v2 executable 0-API meta-search ABI & Train domains."""
from __future__ import annotations

import pytest

from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES
from m2_hyper_rsi.meta_search_abi import (
    META_SEARCH_V0_GREEDY_CODE,
    audit_search_meta_ast,
    run_meta_search,
)
from m2_hyper_rsi.search_domains_train import (
    ListFunctionsDSLSearchAdapter,
    R3HCausalModelSearchAdapter,
)


def test_search_meta_ast_constitution_and_m0() -> None:
    ok, errs = audit_search_meta_ast(META_SEARCH_V0_GREEDY_CODE)
    assert ok, f"M0 search meta must pass AST audit: {errs}"

    bloated = META_SEARCH_V0_GREEDY_CODE + "\n" + "\n".join("# pad" for _ in range(MAX_META_AGENT_LINES + 5))
    ok_b, errs_b = audit_search_meta_ast(bloated)
    assert not ok_b
    assert any("line_count" in e for e in errs_b)

    vocab_leak = META_SEARCH_V0_GREEDY_CODE + "\n# r3h leak\n"
    ok_v, errs_v = audit_search_meta_ast(vocab_leak)
    assert not ok_v
    assert any("banned_domain_vocab" in e for e in errs_v)


def test_m0_reproducible_0api_runs_on_both_train_domains() -> None:
    lf = ListFunctionsDSLSearchAdapter()
    r1 = run_meta_search(lf, META_SEARCH_V0_GREEDY_CODE, budget=30, seed=0)
    r2 = run_meta_search(lf, META_SEARCH_V0_GREEDY_CODE, budget=30, seed=0)
    assert not r1["rpc_errors"]
    assert r1["final_train_score"] == pytest.approx(r2["final_train_score"])
    assert r1["final_val_score"] == pytest.approx(r2["final_val_score"])
    assert r1["final_train_score"] >= r1["initial_score"]

    r3h = R3HCausalModelSearchAdapter()
    c1 = run_meta_search(r3h, META_SEARCH_V0_GREEDY_CODE, budget=30, seed=0)
    c2 = run_meta_search(r3h, META_SEARCH_V0_GREEDY_CODE, budget=30, seed=0)
    assert not c1["rpc_errors"]
    assert c1["final_train_score"] == pytest.approx(c2["final_train_score"])
    assert c1["final_val_score"] == pytest.approx(c2["final_val_score"])
    assert c1["final_train_score"] >= c1["initial_score"]


def test_search_meta_evolver_rejects_bloated_and_runs_real_domains() -> None:
    import tempfile
    from pathlib import Path
    from m2_hyper_rsi.meta_search_evolver import (
        SearchMetaEvolverConfig,
        evolve_search_meta_agent,
    )

    adapters = {
        "d0": ListFunctionsDSLSearchAdapter(),
        "d1": R3HCausalModelSearchAdapter(),
    }
    bloated = META_SEARCH_V0_GREEDY_CODE + "\n" + "\n".join("# pad" for _ in range(MAX_META_AGENT_LINES + 5))
    with tempfile.TemporaryDirectory(prefix="m2v2_ev_test_") as tdir:
        ckpt = Path(tdir) / "ckpt.json"
        res = evolve_search_meta_agent(
            adapters=adapters,
            proposer=lambda _p, _s: f"```python\n{bloated}\n```",
            config=SearchMetaEvolverConfig(
                inner_budget=20,
                seeds=(0,),
                max_steps=1,
                checkpoint_path=str(ckpt),
            ),
        )
        assert ckpt.exists()
        assert res["cum_calls"] == 1
        assert res["history"][0]["constitutional_pass"] is False
        assert res["history"][0]["promoted"] is False
        assert res["best_code"] == META_SEARCH_V0_GREEDY_CODE


def test_search_meta_security_nan_and_archive_bounds() -> None:
    from m2_hyper_rsi.meta_search_evolver import SearchMetaEvolverConfig, evaluate_search_meta_real

    # Alias reference to open / relative import / forbidden attr must all be rejected
    for snippet in (
        META_SEARCH_V0_GREEDY_CODE + "\nF = open\n",
        "from . import foo\n" + META_SEARCH_V0_GREEDY_CODE,
        META_SEARCH_V0_GREEDY_CODE + "\ndef _bad(x):\n    return x.system('echo')\n",
    ):
        ok, _errs = audit_search_meta_ast(snippet)
        assert not ok

    # soft_stmt_limit < 1 must raise ValueError
    with pytest.raises(ValueError):
        SearchMetaEvolverConfig(soft_stmt_limit=0)

    # NaN in returned meta_state must not crash outer evolver
    nan_meta = r'''
import math
def init_state(domain_meta, budget):
    return {"x": math.nan}
def propose_step(state, archive, history, budget_left):
    return {"action": "mutate", "parent_id": "c0", "op_id": "op_0"}
def update_state(state, parent_eval, cand_eval, step_info, archive):
    return {"state": state, "keep_in_archive": False, "is_stepping_stone": False, "promote_champion": False}
def select_final(archive, history, state):
    return {"candidate_id": "c0"}
'''
    ev = evaluate_search_meta_real(
        nan_meta,
        {"r3h": R3HCausalModelSearchAdapter()},
        SearchMetaEvolverConfig(inner_budget=10, seeds=(0,)),
    )
    assert ev["rpc_errors"]
    assert ev["fitness"] == pytest.approx(-100.0)

    # Archive pruning with champion_id == "c0" and max_archive_size == 2 must not duplicate c0 or exceed cap
    stone_meta = r'''
def init_state(domain_meta, budget):
    return {"ops": domain_meta["operator_ids"], "step": 0}
def propose_step(state, archive, history, budget_left):
    return {"action": "mutate", "parent_id": "c0", "op_id": state["ops"][0]}
def update_state(state, parent_eval, cand_eval, step_info, archive):
    ns = dict(state); ns["step"] = state["step"] + 1
    return {"state": ns, "keep_in_archive": True, "is_stepping_stone": True, "promote_champion": False}
def select_final(archive, history, state):
    ids = [a["id"] for a in archive]
    assert len(ids) == len(set(ids)), f"duplicate archive ids: {ids}"
    assert len(ids) <= 2, f"archive exceeded cap: {len(ids)}"
    return {"candidate_id": "c0"}
'''
    res = run_meta_search(
        R3HCausalModelSearchAdapter(),
        stone_meta,
        budget=10,
        seed=0,
        max_archive_size=2,
    )
    assert not res["rpc_errors"]
    assert res["archive_size"] <= 2


def test_ood_1d_arc_sealed_guard_and_m3_search_adapter() -> None:
    from m2_hyper_rsi.search_domains_ood import M3PartnerSearchAdapter, OneDARCGridSearchAdapter

    with pytest.raises(PermissionError):
        OneDARCGridSearchAdapter()

    m3 = M3PartnerSearchAdapter()
    res = run_meta_search(m3, META_SEARCH_V0_GREEDY_CODE, budget=20, seed=0)
    assert not res["rpc_errors"]
    assert res["final_train_score"] >= res["initial_score"]
    assert res["final_val_score"] is not None


def test_cop_ood_adapter_sealed_guard_and_train4_smoke() -> None:
    import json
    import tempfile
    from pathlib import Path
    from m2_hyper_rsi.cop_ood_adapter import (
        COPInstanceSearchAdapter,
        DEFAULT_COP_MANIFEST,
        load_cop_instances,
    )

    with pytest.raises(PermissionError):
        load_cop_instances("holdout16")

    insts, sha = load_cop_instances("train4")
    manifest = json.loads(DEFAULT_COP_MANIFEST.read_text(encoding="utf-8"))
    assert len(insts) == 4
    assert sha == manifest["train4"]["sha256"]

    # Fail-closed on missing manifest and tampered sha256
    with tempfile.TemporaryDirectory(prefix="m2v2_cop_manifest_") as tdir:
        missing_path = Path(tdir) / "missing_manifest.json"
        with pytest.raises(FileNotFoundError):
            load_cop_instances("train4", manifest_path=missing_path)

        bad_manifest = dict(manifest)
        bad_manifest["train4"] = dict(manifest["train4"], sha256="0" * 64)
        bad_path = Path(tdir) / "bad_manifest.json"
        bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
        with pytest.raises(ValueError):
            load_cop_instances("train4", manifest_path=bad_path)

    ad = COPInstanceSearchAdapter(insts[0])
    res = run_meta_search(ad, META_SEARCH_V0_GREEDY_CODE, budget=25, seed=0)
    assert not res["rpc_errors"]
    assert res["final_train_score"] >= res["initial_score"]
