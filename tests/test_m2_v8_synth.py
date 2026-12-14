"""CPU-only contract, equal-budget, AST-constitution, and causal skill-reuse tests for Phase M2-v8."""
from __future__ import annotations

from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES
from m2_hyper_rsi.m2_v8_meta_abi import (
    META_V8_FAIR_BASELINE_CODE,
    META_V8_UNIFORM_GP_CODE,
    audit_meta_v8_ast,
    build_v8_zero_hint_prompt,
    run_v8_synth_stream,
)
from m2_hyper_rsi.m2_v8_prog_dsl import eval_dsl_program


def test_v8_dsl_combinators_and_ast_constitution() -> None:
    ev = eval_dsl_program(
        [{"op": "filter_neq", "args": [0]}, {"op": "rev", "args": []}],
        [([0, 1, 0, 2, 3], [3, 2, 1]), ([4, 0, 5], [5, 4])],
    )
    assert ev["valid"] and ev["pass_rate"] == 100.0 and ev["depth"] == 2

    for code in (META_V8_FAIR_BASELINE_CODE, META_V8_UNIFORM_GP_CODE):
        ok, errs = audit_meta_v8_ast(code)
        assert ok, f"Baseline failed AST audit: {errs}"

    bad = META_V8_FAIR_BASELINE_CODE + "\n# 1d_arc list_functions\n"
    ok_d, errs_d = audit_meta_v8_ast(bad)
    assert not ok_d and any("banned_synth_domain_vocab" in e for e in errs_d)

    bloated = META_V8_FAIR_BASELINE_CODE + "\n" + "\n".join("# p" for _ in range(MAX_META_AGENT_LINES + 5))
    ok_b, errs_b = audit_meta_v8_ast(bloated)
    assert not ok_b and any("line_count" in e for e in errs_b)

    prompt = build_v8_zero_hint_prompt(
        META_V8_FAIR_BASELINE_CODE,
        {"fitness": 30.0, "exact_solve_rate": 30.0, "mean_eval_acc": 40.0, "avg_evals_per_task": 180.0, "final_skill_library_size": 0, "line_count": 100, "per_task_anon": {"t00": 0.0}},
        [],
        1,
        4,
    )
    low = prompt.lower()
    for banned in ("1d_arc", "list_functions", "gravity", "mirror", "color", "pixel"):
        assert banned not in low


def test_v8_win32_job_equal_budget_and_depth2_solve() -> None:
    tasks = [
        {
            "task_id": "syn_0",
            "domain": "test",
            "train_pairs": [([0, 1, 0, 2, 3], [3, 2, 1]), ([4, 0, 5, 0], [5, 4])],
            "eval_pairs": [([0, 7, 8, 0, 9], [9, 8, 7])],
        },
        {
            "task_id": "syn_1",
            "domain": "test",
            "train_pairs": [([1, 2, 3, 4], [2, 3, 4]), ([5, 6, 7], [6, 7])],
            "eval_pairs": [([9, 8, 7, 6], [8, 7, 6])],
        },
    ]
    res_f = run_v8_synth_stream(tasks, META_V8_FAIR_BASELINE_CODE, budget_evals=120, batch_size=32)
    res_g = run_v8_synth_stream(tasks, META_V8_UNIFORM_GP_CODE, budget_evals=120, batch_size=32)
    assert res_f["total_rpc_errors"] == 0
    assert res_g["total_rpc_errors"] == 0
    assert res_f["total_evals"] <= 240
    assert res_g["total_evals"] <= 240
    assert res_f["exact_solved_count"] >= 1
