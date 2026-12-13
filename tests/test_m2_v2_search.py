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
    res = run_meta_search(ad, META_SEARCH_V0_GREEDY_CODE, budget=25, eval_budget=26, seed=0)
    assert not res["rpc_errors"]
    assert res["total_objective_evals"] == 26
    assert res["final_train_score"] >= res["initial_score"]


def test_equal_eval_budget_charges_extra_eval_cost_and_m3_bridge() -> None:
    import hashlib
    import tempfile
    from pathlib import Path
    from m2_hyper_rsi.code_evolution_domain import (
        ListFunctionsASTCodeAdapter,
        R3ISymbolicCodeEvolutionAdapter,
        load_r3i_holdout16b,
        render_r3i_program_source,
        score_r3i_world_preds,
    )
    from m2_hyper_rsi.m3_partner_adapter import (
        M3PartnerSearchBridge,
        load_meta_agent_zero_byte,
        load_search_meta_agent_zero_byte,
    )
    from m2_hyper_rsi.meta_search_abi import SearchDomainAdapter

    # 1. Verify hidden extra evals are strictly charged against eval_budget
    class _ExtraCostAdapter(SearchDomainAdapter):
        def __init__(self) -> None:
            self._extra = 0

        def domain_meta(self) -> dict:
            return {"n_tasks": 1, "operator_ids": ["op_0"], "supports_crossover": False}

        def initial_candidate(self) -> dict:
            return {"v": 0}

        def evaluate(self, candidate: dict) -> dict:
            return {"score": float(candidate["v"]), "per_task_scores": {"t0": float(candidate["v"])}, "crash_count": 0, "timeout_count": 0}

        def apply_operator(self, candidate: dict, op_id: str, rng) -> dict:
            self._extra += 3  # hidden extra probes must be charged
            return {"v": int(candidate["v"]) + 1}

        def crossover(self, cand_a: dict, cand_b: dict, rng) -> dict:
            return dict(cand_a)

        def consume_extra_eval_cost(self) -> int:
            val = self._extra
            self._extra = 0
            return val

    res_ex = run_meta_search(_ExtraCostAdapter(), META_SEARCH_V0_GREEDY_CODE, budget=20, eval_budget=10, seed=0)
    assert res_ex["steps_executed"] < 20
    assert res_ex["total_objective_evals"] <= 13  # stops immediately once >= eval_budget

    # 2. Verify M3PartnerSearchBridge and explicit ABI loader work cleanly
    with tempfile.TemporaryDirectory(prefix="m2v2_bridge_") as tdir:
        mpath = Path(tdir) / "meta_search.py"
        mpath.write_bytes(META_SEARCH_V0_GREEDY_CODE.encode("utf-8"))
        sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
        assert load_search_meta_agent_zero_byte(mpath, sha) == META_SEARCH_V0_GREEDY_CODE
        assert load_meta_agent_zero_byte(mpath, sha, abi="auto") == META_SEARCH_V0_GREEDY_CODE
        with pytest.raises(ValueError):
            load_meta_agent_zero_byte(mpath, sha, abi="prompt")
        bridge = M3PartnerSearchBridge(mpath, expected_sha256=sha)
        lf = ListFunctionsASTCodeAdapter()
        rlf = bridge.optimize(lf, budget=15, eval_budget=16, seed=0)
        assert not rlf["rpc_errors"]
        assert rlf["total_objective_evals"] == 16

    # 3. Verify R3-I Holdout 16B sealed guard and standalone Python source emission
    with pytest.raises(PermissionError):
        load_r3i_holdout16b(allow_sealed_eval=False)

    r3i = R3ISymbolicCodeEvolutionAdapter(allow_sealed_eval=False)
    rr = run_meta_search(r3i, META_SEARCH_V0_GREEDY_CODE, budget=12, eval_budget=13, seed=0)
    assert not rr["rpc_errors"]
    assert rr["total_objective_evals"] == 13
    src = render_r3i_program_source(rr["final_candidate"])
    assert "m2_hyper_rsi" not in src
    ns: dict = {}
    exec(compile(src, "<test_r3i_standalone>", "exec"), ns)
    w0 = r3i._train_worlds[0]
    sc = score_r3i_world_preds(w0, ns["solve_world"](w0))
    assert sc == pytest.approx(rr["final_train_eval"]["per_task_scores"][w0["world_id"]])
