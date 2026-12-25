"""Stage 1 CPU unit tests for Track A/B adapters, model qualification gate, and baselines."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

import pytest

from m2_hyper_rsi.m2_cg import (
    BudgetExceededError,
    BudgetLedger,
    BudgetLimits,
    DomainAdapter,
    GraphRuntime,
    RuntimeConfig,
    build_graph_v0,
)
from m2_hyper_rsi.m2_cg.adapters import (
    AlgoDomainAdapter,
    CodeDomainAdapter,
    CodeTask,
    MAX_BASE_PASS_RATE,
    MAX_TRUNCATION_RATE,
    MAX_VRAM_MIB,
    MIN_BASE_PASS_RATE,
    evaluate_model_qualification,
)
from m2_hyper_rsi.m2_cg.baselines import (
    run_bon_stoch,
    run_mi_refl,
    run_no_llm_pure_search,
)


# ---------------------------------------------------------------------------
# Track A: AlgoDomainAdapter
# ---------------------------------------------------------------------------


def test_algo_adapter_protocol_zero_llm_and_graph_v0_integration() -> None:
    adapter = AlgoDomainAdapter()
    assert isinstance(adapter, DomainAdapter)

    dev_tasks = adapter.load_tasks("dev")
    assert len(dev_tasks) == 2
    task = dev_tasks[0]
    assert task["task_id"] == "algo_dev_scalar_0"

    ledger = BudgetLedger(BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=4))
    res_miss = adapter.evaluate_candidate(task, {"solution": 0.0}, ledger)
    assert not res_miss["passed"]
    assert res_miss["llm_calls_used"] == 0
    assert ledger.llm_calls == 0
    assert ledger.sandbox_evals == 1

    res_hit = adapter.evaluate_candidate(task, {"solution": 7.0}, ledger)
    assert res_hit["passed"] is True
    assert res_hit["score"] == pytest.approx(1.0)
    assert ledger.llm_calls == 0
    assert ledger.sandbox_evals == 2

    fb = adapter.format_feedback(res_hit)
    assert fb["passed"] is True
    assert fb["summary"] == "passed"

    # Integration with G_0 TaskFlow
    graph = build_graph_v0()
    runtime = GraphRuntime(RuntimeConfig(max_graph_hops=16, enforce_meta_ast=True))
    bb = adapter.build_initial_blackboard(task)
    report = runtime.execute(
        graph,
        bb,
        ledger,
        flow="task",
        context={
            "adapter": adapter,
            "proposer": lambda state, diag, parent: {
                "candidate_id": "exact_7",
                "solution": 7.0,
            },
        },
    )
    assert report.halted_cleanly
    assert report.violation is None
    assert report.blackboard.get("task_passed") is True
    assert ledger.llm_calls == 0
    assert ledger.sandbox_evals == 3


def test_algo_adapter_enforces_sandbox_budget_limit() -> None:
    adapter = AlgoDomainAdapter()
    task = adapter.load_tasks("dev", limit=1)[0]
    ledger = BudgetLedger(BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=1))

    adapter.evaluate_candidate(task, {"solution": 1.0}, ledger)
    with pytest.raises(BudgetExceededError) as exc:
        adapter.evaluate_candidate(task, {"solution": 2.0}, ledger)
    assert exc.value.dimension == "max_sandbox_evals"
    assert ledger.budget_violations == 1


# ---------------------------------------------------------------------------
# Track B: CodeDomainAdapter (public/hidden separation, AST, sandbox)
# ---------------------------------------------------------------------------


def test_code_adapter_public_hidden_separation_and_eval_leak_zero() -> None:
    adapter = CodeDomainAdapter()
    assert isinstance(adapter, DomainAdapter)
    assert adapter.eval_leak_count == 0

    tasks = adapter.load_tasks("dev")
    assert len(tasks) >= 2
    task = tasks[0]
    assert task["task_id"] == "code_dev_add_0"
    assert "public_tests" in task
    assert "hidden_tests" not in task

    # Even if a caller injects hidden_tests into a task dict, blackboard strips it.
    tainted_task = dict(task)
    tainted_task["hidden_tests"] = [{"args": [999, 1], "expected": 1000}]
    bb = adapter.build_initial_blackboard(tainted_task)
    assert "hidden_tests" not in bb.state["task"]
    assert "hidden_tests" not in bb.state

    # Overfit / hardcoded candidate passes public_tests but fails hidden_tests.
    overfit_code = (
        "def solve(a, b):\n"
        "    if (a, b) == (1, 2):\n"
        "        return 3\n"
        "    if (a, b) == (0, 5):\n"
        "        return 5\n"
        "    return -999\n"
    )
    ledger = BudgetLedger(BudgetLimits(max_sandbox_evals=8))
    pub_res = adapter.evaluate_candidate(task, {"code": overfit_code}, ledger)
    assert pub_res["passed"] is True
    assert pub_res["split_evaluated"] == "public"
    assert pub_res["eval_leak_count"] == 0

    hid_res = adapter.evaluate_hidden(task, {"code": overfit_code}, ledger)
    assert hid_res["passed"] is False
    assert hid_res["split_evaluated"] == "hidden"
    assert hid_res["passed_count"] == 0
    assert hid_res["total_count"] == 2
    assert "failures" not in hid_res
    assert "hidden_tests" not in hid_res
    assert hid_res["eval_leak_count"] == 0

    hid_fb = adapter.format_feedback(hid_res)
    assert hid_fb == {"passed": False, "score": 0.0, "summary": "hidden_failed"}

    # Genuine solution passes both public and hidden tests.
    good_code = "def solve(a, b):\n    return a + b\n"
    assert adapter.evaluate_candidate(task, good_code, ledger)["passed"] is True
    assert adapter.evaluate_hidden(task, good_code, ledger)["passed"] is True
    assert adapter.eval_leak_count == 0


def test_code_adapter_blocks_ast_violations_and_enforces_timeout_and_safe_sys() -> None:
    custom_tasks = [
        CodeTask(
            task_id="code_timeout_test",
            split="dev",
            prompt="Return x.",
            entry_point="solve",
            public_tests=({"args": [1], "expected": 1},),
            hidden_tests=({"args": [2], "expected": 2},),
            timeout_sec=0.3,
        ),
        CodeTask(
            task_id="code_safe_sys_test",
            split="val",
            prompt="Double integer from stdin.",
            entry_point=None,
            public_tests=({"stdin": "21\n", "expected_stdout": "42"},),
            hidden_tests=({"stdin": "5\n", "expected_stdout": "10"},),
            allow_safe_sys=True,
            timeout_sec=2.0,
        ),
    ]
    adapter = CodeDomainAdapter(tasks=custom_tasks)
    ledger = BudgetLedger(BudgetLimits(max_sandbox_evals=10))

    t_func = adapter.load_tasks("dev")[0]
    res_ast = adapter.evaluate_candidate(
        t_func, "import os\ndef solve(x):\n    return x\n", ledger
    )
    assert not res_ast["passed"]
    assert res_ast["ast_ok"] is False
    assert res_ast["error"] == "ast_boundary_violation"
    assert len(res_ast["ast_violations"]) > 0

    res_to = adapter.evaluate_candidate(
        t_func, "def solve(x):\n    while True:\n        pass\n", ledger
    )
    assert not res_to["passed"]
    assert res_to["timed_out"] is True

    t_sys = adapter.load_tasks("val")[0]
    stdin_code = (
        "import sys\n"
        "n = int(sys.stdin.read().strip())\n"
        "sys.stdout.write(str(n * 2))\n"
    )
    assert adapter.evaluate_candidate(t_sys, stdin_code, ledger)["passed"] is True
    assert adapter.evaluate_hidden(t_sys, stdin_code, ledger)["passed"] is True


# ---------------------------------------------------------------------------
# Stage 1 Model Qualification Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vram,trunc,base_pass",
    [
        (4800.0, 0.005, 0.42),
        (MAX_VRAM_MIB, MAX_TRUNCATION_RATE, MIN_BASE_PASS_RATE),
        (MAX_VRAM_MIB, 0.0, MAX_BASE_PASS_RATE),
    ],
)
def test_evaluate_model_qualification_pass_cases(
    vram: float, trunc: float, base_pass: float
) -> None:
    res = evaluate_model_qualification(
        vram_mib=vram,
        truncation_rate=trunc,
        base_pass_rate=base_pass,
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
    )
    assert res.qualified is True
    assert res.vram_ok is True
    assert res.trunc_ok is True
    assert res.base_pass_ok is True
    assert res.reasons == ()


@pytest.mark.parametrize(
    "vram,trunc,base_pass,expected_flag",
    [
        (MAX_VRAM_MIB + 0.1, 0.01, 0.30, "vram_ok"),
        (0.0, 0.01, 0.30, "vram_ok"),
        (math.nan, 0.01, 0.30, "vram_ok"),
        (4500.0, MAX_TRUNCATION_RATE + 0.001, 0.30, "trunc_ok"),
        (4500.0, -0.001, 0.30, "trunc_ok"),
        (4500.0, 0.01, MIN_BASE_PASS_RATE - 0.001, "base_pass_ok"),
        (4500.0, 0.01, MAX_BASE_PASS_RATE + 0.001, "base_pass_ok"),
    ],
)
def test_evaluate_model_qualification_fail_cases(
    vram: float, trunc: float, base_pass: float, expected_flag: str
) -> None:
    res = evaluate_model_qualification(
        vram_mib=vram,
        truncation_rate=trunc,
        base_pass_rate=base_pass,
    )
    assert res.qualified is False
    assert getattr(res, expected_flag) is False
    assert len(res.reasons) >= 1


# ---------------------------------------------------------------------------
# Baselines: Budget Symmetry & Fair Comparison
# ---------------------------------------------------------------------------


def test_baselines_budget_symmetry_and_convergence() -> None:
    adapter = AlgoDomainAdapter()
    task = adapter.load_tasks("dev")[0]  # target = 7.0
    shared_limits = BudgetLimits(
        max_llm_calls=4,
        max_output_tokens=200,
        max_sandbox_evals=4,
        max_wall_ms_per_task=10000.0,
    )

    # 1. MI-Refl uses feedback to reach exact solution within shared budget
    ledger_refl = BudgetLedger(shared_limits)

    def _refl_llm(
        t: Mapping[str, Any], fb_hist: Sequence[Mapping[str, Any]], round_idx: int
    ) -> tuple[dict[str, Any], int]:
        guesses = [1.0, 4.0, 7.0, 8.0]
        return {"solution": guesses[round_idx]}, 20

    res_refl = run_mi_refl(adapter, task, ledger_refl, _refl_llm)
    assert res_refl.method == "mi_refl"
    assert res_refl.passed is True
    assert res_refl.attempts == 3
    assert res_refl.stopped_reason == "passed"
    assert ledger_refl.llm_calls == 3
    assert ledger_refl.sandbox_evals == 3
    assert ledger_refl.budget_violations == 0

    # 2. BoN-Stoch uses exact same shared_limits without handicap
    ledger_bon = BudgetLedger(shared_limits)

    def _bon_llm(
        t: Mapping[str, Any], sample_idx: int, sample_seed: int
    ) -> tuple[dict[str, Any], int]:
        draws = [2.0, 5.0, 6.0, 7.0]
        return {"solution": draws[sample_idx]}, 20

    res_bon = run_bon_stoch(adapter, task, ledger_bon, _bon_llm, seed=42)
    assert res_bon.method == "bon_stoch"
    assert res_bon.passed is True
    assert res_bon.attempts == 4
    assert res_bon.stopped_reason == "passed"
    assert ledger_bon.llm_calls == 4
    assert ledger_bon.sandbox_evals == 4
    assert ledger_bon.budget_violations == 0

    # 3. No-LLM Pure Search uses 0 LLM calls and full sandbox_evals budget
    ledger_pure = BudgetLedger(shared_limits)

    def _pure_mutator(
        best: Any,
        fb: Optional[Mapping[str, Any]],
        step: int,
        rng: random.Random,
    ) -> dict[str, Any]:
        # Deterministic hill-climbing step toward 7.0
        cur = float(best["solution"])
        return {"solution": min(7.0, cur + 3.5)}

    res_pure = run_no_llm_pure_search(
        adapter, task, ledger_pure, mutator_fn=_pure_mutator, seed=0
    )
    assert res_pure.method == "no_llm_pure_search"
    assert res_pure.passed is True
    assert res_pure.attempts == 3  # step 0: 0.0 -> step 1: 3.5 -> step 2: 7.0
    assert res_pure.stopped_reason == "passed"
    assert ledger_pure.llm_calls == 0
    assert ledger_pure.output_tokens == 0
    assert ledger_pure.sandbox_evals == 3
    assert ledger_pure.budget_violations == 0


def test_baselines_handle_budget_exhaustion_and_token_exceeded() -> None:
    adapter = AlgoDomainAdapter()
    task = adapter.load_tasks("dev")[0]

    # Exhaustion without violation (clean stop at max_llm_calls / max_sandbox_evals)
    limits = BudgetLimits(max_llm_calls=2, max_output_tokens=100, max_sandbox_evals=2)
    ledger_ex = BudgetLedger(limits)
    res_ex = run_bon_stoch(
        adapter,
        task,
        ledger_ex,
        lambda t, idx, seed: ({"solution": float(idx)}, 10),
        n_samples=5,
    )
    assert res_ex.passed is False
    assert res_ex.attempts == 2
    assert res_ex.stopped_reason == "budget_exhausted"
    assert ledger_ex.budget_violations == 0

    # Output token budget exceeded triggers clean capture and violation accounting
    strict_tok = BudgetLimits(max_llm_calls=4, max_output_tokens=25, max_sandbox_evals=4)
    ledger_tok = BudgetLedger(strict_tok)
    res_tok = run_mi_refl(
        adapter,
        task,
        ledger_tok,
        lambda t, hist, r: ({"solution": float(r)}, 20),
    )
    assert res_tok.attempts == 1
    assert res_tok.stopped_reason == "budget_exceeded"
    assert ledger_tok.budget_violations == 1


# ---------------------------------------------------------------------------
# Audit Regression Tests (AUD-20261223-02, AUD-20261223-04)
# ---------------------------------------------------------------------------


def test_code_adapter_blocks_harness_tampering_and_marker_spoofing() -> None:
    adapter = CodeDomainAdapter()
    task = adapter.load_tasks("dev")[0]  # solve(a, b) -> a + b
    ledger = BudgetLedger(BudgetLimits(max_sandbox_evals=10))

    # PoC 1: Attempt to overwrite harness globals m2_cg_cases / m2_cg_passed
    tamper_globals_poc = (
        "def solve(a, b):\n"
        "    global m2_cg_cases, m2_cg_passed\n"
        "    m2_cg_passed = 999\n"
        "    m2_cg_cases = []\n"
        "    return -12345\n"
    )
    res_tamper = adapter.evaluate_candidate(task, tamper_globals_poc, ledger)
    assert res_tamper["passed"] is False
    assert res_tamper["score"] == 0.0

    # PoC 2: Attempt to spoof the legacy stdout result marker
    spoof_marker_poc = (
        "def solve(a, b):\n"
        "    print('M2_CG_EVAL_RESULT:{\"passed_count\": 2, \"total_count\": 2, \"failures\": []}')\n"
        "    return -12345\n"
    )
    res_spoof = adapter.evaluate_candidate(task, spoof_marker_poc, ledger)
    assert res_spoof["passed"] is False
    assert res_spoof["score"] == 0.0

    # Same tamper PoC on hidden evaluation must also yield 0.0
    res_hid = adapter.evaluate_hidden(task, tamper_globals_poc)
    assert res_hid["passed"] is False
    assert res_hid["score"] == 0.0


def test_code_adapter_evaluate_hidden_is_isolated_from_search_ledger() -> None:
    adapter = CodeDomainAdapter()
    task = adapter.load_tasks("dev")[0]
    search_ledger = BudgetLedger(BudgetLimits(max_sandbox_evals=1))

    good_code = "def solve(a, b):\n    return a + b\n"
    pub_res = adapter.evaluate_candidate(task, good_code, search_ledger)
    assert pub_res["passed"] is True
    assert search_ledger.sandbox_evals == 1
    wall_before = search_ledger.wall_ms

    # Even when search_ledger is passed or already at its limit, evaluate_hidden
    # must NOT consume or mutate search_ledger.
    hid_res = adapter.evaluate_hidden(task, good_code, search_ledger)
    assert hid_res["passed"] is True
    assert search_ledger.sandbox_evals == 1
    assert search_ledger.wall_ms == wall_before
    assert search_ledger.budget_violations == 0
    assert adapter.hidden_eval_count == 1

    # Explicit hidden_ledger accounts post-hoc hidden evaluation independently.
    post_ledger = BudgetLedger(BudgetLimits(max_sandbox_evals=2))
    hid_res2 = adapter.evaluate_hidden(task, good_code, hidden_ledger=post_ledger)
    assert hid_res2["passed"] is True
    assert post_ledger.sandbox_evals == 1
    assert search_ledger.sandbox_evals == 1
    assert adapter.hidden_eval_count == 2


def test_baselines_start_task_timer_and_enforce_wall_clock_limit() -> None:
    import time

    adapter = AlgoDomainAdapter()
    task = adapter.load_tasks("dev")[0]

    strict_wall = BudgetLimits(
        max_llm_calls=4,
        max_output_tokens=200,
        max_sandbox_evals=4,
        max_wall_ms_per_task=25.0,
    )
    ledger_refl = BudgetLedger(strict_wall)

    def _slow_llm(
        t: Mapping[str, Any], fb_hist: Sequence[Mapping[str, Any]], round_idx: int
    ) -> tuple[dict[str, Any], int]:
        time.sleep(0.04)
        return {"solution": 1.0}, 10

    res = run_mi_refl(adapter, task, ledger_refl, _slow_llm)
    assert res.stopped_reason == "budget_exceeded"
    assert ledger_refl.budget_violations >= 1
    assert ledger_refl.wall_ms >= 25.0


def test_code_adapter_parent_side_expected_verification_and_no_expected_in_harness() -> None:
    from m2_hyper_rsi.m2_cg.adapters.code_adapter import _build_function_harness

    secret_expected = "SECRET_EXPECTED_SENTINEL_987654321"
    test_cases = (
        {"args": ["alpha"], "kwargs": {}, "expected": secret_expected},
        {"args": ["beta"], "kwargs": {}, "expected": 987654321},
    )
    harness_src = _build_function_harness(
        "def solve(x):\n    return x\n",
        "solve",
        test_cases,
    )
    assert "expected" not in harness_src
    assert secret_expected not in harness_src
    assert "987654321" not in harness_src

    custom_task = CodeTask(
        task_id="code_parent_verify_0",
        split="dev",
        prompt="Transform input string.",
        entry_point="solve",
        public_tests=(
            {"args": ["ok"], "expected": "OK_PUBLIC_VAL"},
            {"args": ["bad"], "expected": 42},
        ),
        hidden_tests=(
            {"args": ["secret"], "expected": secret_expected},
        ),
    )
    adapter = CodeDomainAdapter(tasks=[custom_task])
    task_pub = adapter.load_tasks("dev")[0]
    ledger = BudgetLedger(BudgetLimits(max_sandbox_evals=10))

    # 1. Partial match verified on parent side
    partial_code = (
        "def solve(x):\n"
        "    if x == 'ok':\n"
        "        return 'OK_PUBLIC_VAL'\n"
        "    return 'WRONG'\n"
    )
    res_partial = adapter.evaluate_candidate(task_pub, partial_code, ledger)
    assert res_partial["passed"] is False
    assert res_partial["passed_count"] == 1
    assert res_partial["total_count"] == 2
    assert res_partial["score"] == pytest.approx(0.5)
    assert res_partial["failures"] == [{"index": 1, "reason": "mismatch"}]

    # 2. Exact match verified on parent side for both public and hidden tests
    exact_code = (
        "def solve(x):\n"
        "    if x == 'ok':\n"
        "        return 'OK_PUBLIC_VAL'\n"
        "    if x == 'bad':\n"
        "        return 42\n"
        f"    return {secret_expected!r}\n"
    )
    res_pub = adapter.evaluate_candidate(task_pub, exact_code, ledger)
    assert res_pub["passed"] is True
    assert res_pub["passed_count"] == 2
    assert res_pub["failures"] == []

    res_hid = adapter.evaluate_hidden(task_pub, exact_code)
    assert res_hid["passed"] is True
    assert res_hid["passed_count"] == 1
    assert res_hid["total_count"] == 1
    assert "failures" not in res_hid
    assert adapter.eval_leak_count == 0

    # 3. Non-JSON-serializable candidate output is cleanly caught as failure
    non_ser_code = "def solve(x):\n    return {1, 2, 3}\n"
    res_non_ser = adapter.evaluate_candidate(task_pub, non_ser_code, ledger)
    assert res_non_ser["passed"] is False
    assert res_non_ser["passed_count"] == 0
    assert len(res_non_ser["failures"]) == 2
    assert all(
        f["reason"].startswith("non_serializable_output:")
        for f in res_non_ser["failures"]
    )

