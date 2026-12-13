"""CPU-only contract, isolation, sealed-guard, and equal-budget tests for Phase M2-v5."""
from __future__ import annotations

import pytest

from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES
from m2_hyper_rsi.m2_v5_domains import load_1d_arc_tasks, load_list_functions_tasks
from m2_hyper_rsi.m2_v5_synth_abi import (
    META_SYNTH_V5_FAIR_BASELINE_CODE,
    audit_first_order_python_ast,
    audit_synth_v5_ast,
    build_v5_zero_hint_prompt,
    eval_first_order_program,
    run_v5_task_synthesis,
)
from m2_hyper_rsi.run_m2_v5_step import evaluate_meta_on_tasks, paired_signflip_pvalue


def test_v5_ast_constitution_and_zero_hint_outer_prompt() -> None:
    ok, errs = audit_synth_v5_ast(META_SYNTH_V5_FAIR_BASELINE_CODE)
    assert ok, f"M_0_FAIR failed AST audit: {errs}"

    # Reject domain vocab & >600 lines
    bad_domain = META_SYNTH_V5_FAIR_BASELINE_CODE + "\n# list_functions 1d_arc\n"
    ok_d, errs_d = audit_synth_v5_ast(bad_domain)
    assert not ok_d and any("banned_synth_domain_vocab" in e for e in errs_d)

    bloated = META_SYNTH_V5_FAIR_BASELINE_CODE + "\n" + "\n".join("# x" for _ in range(MAX_META_AGENT_LINES + 5))
    ok_b, errs_b = audit_synth_v5_ast(bloated)
    assert not ok_b and any("line_count" in e for e in errs_b)

    # Zero-hint outer prompt check
    prompt = build_v5_zero_hint_prompt(
        META_SYNTH_V5_FAIR_BASELINE_CODE,
        {
            "fitness": 40.0,
            "mean_eval_acc": 42.0,
            "exact_solve_rate": 37.5,
            "overfit_rate": 12.5,
            "avg_llm_calls": 3.1,
            "zero_pass_rate": 6.25,
            "ast_fail_rate": 0.0,
            "line_count": 75,
            "ast_stmts": 55,
            "per_task_anon": {"t00": 0.0, "t01": 50.0},
        },
        [],
        1,
        3,
    )
    low = prompt.lower()
    for banned in ("reflexion", "lookup table", "memoriz", "list_functions", "1d_arc", "temperature", "branching"):
        assert banned not in low, f"Found banned hint/domain vocab in outer prompt: {banned!r}"


def test_v5_sealed_holdout_guards_and_real_train_loader() -> None:
    with pytest.raises(PermissionError):
        load_list_functions_tasks(split="holdout", allow_sealed_eval=False)
    with pytest.raises(PermissionError):
        load_1d_arc_tasks(split="holdout", allow_sealed_eval=False)

    train_lf = load_list_functions_tasks(split="train", limit=3)
    assert len(train_lf) == 3
    assert len(train_lf[0]["train_pairs"]) == 8
    assert len(train_lf[0]["eval_pairs"]) == 8


def test_v5_first_order_isolation_and_equal_budget_win32_job_execution() -> None:
    # AST blocks unsafe 1st-order imports
    ok_bad, errs_bad, _ = audit_first_order_python_ast("import os\ndef transform(x): return x\n")
    assert not ok_bad and any("forbidden_import:os" in e for e in errs_bad)

    # Isolated execution catches runtime errors and returns counterexample traces
    ev_err = eval_first_order_program("def transform(x):\n    return [x[99]]\n", [([1, 2], [2, 1])])
    assert ev_err["crashes"] == 1 and ev_err["pass_rate"] == 0.0

    # End-to-end Win32 Job Object execution of M_0_FAIR with deterministic mock 1st-order proposer
    synthetic_task = {
        "task_id": "contract_smoke_rev",
        "train_pairs": [([1, 2, 3], [3, 2, 1]), ([4, 5], [5, 4])],
        "eval_pairs": [([9, 8, 7], [7, 8, 9]), ([10], [10])],
    }

    def mock_proposer(prompt: str, step_idx: int, seed: int) -> str:
        _ = prompt, seed
        if step_idx == 0:
            return "```python\ndef transform(x):\n    return list(x)\n```"
        return "```python\ndef transform(x):\n    return list(reversed(x))\n```"

    res = run_v5_task_synthesis(synthetic_task, META_SYNTH_V5_FAIR_BASELINE_CODE, mock_proposer, budget=4, seed=0)
    assert res["rpc_errors"] == []
    assert res["llm_calls_used"] == 2
    assert res["sandbox_evals_used"] == 2
    assert res["eval_pass_rate"] == 100.0
    assert res["eval_exact_solve"] == 100.0

    # Multi-task evaluator + exact permutation p-value sanity
    ev_sum = evaluate_meta_on_tasks(META_SYNTH_V5_FAIR_BASELINE_CODE, [synthetic_task], mock_proposer, budget=4)
    assert ev_sum["mean_eval_acc"] == 100.0
    assert ev_sum["zero_pass_rate"] == 0.0
    assert ev_sum["ast_fail_rate"] == 0.0
    assert ev_sum["total_sandbox_evals"] == ev_sum["total_llm_calls"] == 2
    assert abs(paired_signflip_pvalue([10.0] * 8) - (2.0 / 256.0)) < 1e-9


def test_m0_fair_prefers_valid_ast_over_syntax_error_parent() -> None:
    """Verify M_0_FAIR never selects an ast_ok=False (ast_stmts=0) attempt over a valid 0%-pass attempt."""
    ns: dict[str, object] = {}
    exec(compile(META_SYNTH_V5_FAIR_BASELINE_CODE, "m0_fair.py", "exec"), ns)
    plan_fn = ns["plan_next_attempt"]
    state = ns["init_meta"]({"n_train": 2}, 4)
    archive = [
        {
            "attempt_idx": 0,
            "code": "def transform(x:\n",
            "ast_ok": False,
            "ast_stats": {"ast_stmts": 0},
            "train_pass_rate": 0.0,
            "error": "syntax_error",
            "traces": [],
        },
        {
            "attempt_idx": 1,
            "code": "def transform(x):\n    y = list(x)\n    return y\n",
            "ast_ok": True,
            "ast_stats": {"ast_stmts": 4},
            "train_pass_rate": 0.0,
            "error": "",
            "traces": [{"inp": [1, 2], "exp": [2, 1], "got": [1, 2], "ok": False, "error": ""}],
        },
    ]
    plan = plan_fn(state, [[[1, 2], [2, 1]]], archive, 2)
    assert plan["parent_idx"] == 1

