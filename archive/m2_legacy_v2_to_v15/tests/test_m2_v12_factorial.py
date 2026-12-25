"""Unit tests for Phase M2-v12 stress-timed TEST_GEN, TLE detection, and probe AST auditing."""
from __future__ import annotations

from m2_hyper_rsi.m2_v12_factorial_abi import (
    audit_v12_probe_expr_ast,
    eval_v12_gen_tests_for_candidate,
    parse_v12_gen_tests,
)


def test_v12_stress_probe_audit_and_parser() -> None:
    # Medium-scale pure literal stress call allowed up to 1200 chars
    big_list = list(range(40))
    expr = f"Solution().solve(nums={big_list!r})"
    assert audit_v12_probe_expr_ast(expr) is True
    assert audit_v12_probe_expr_ast("Solution().solve(nums=[1]*100)") is False
    assert audit_v12_probe_expr_ast("__import__('os').system('x')") is False

    raw = (
        "```python\n"
        "assert Solution().solve(nums=[1, 2, 3]) == 6\n"
        f"Solution().solve(nums={big_list!r})\n"
        "```\n"
    )
    parsed = parse_v12_gen_tests(raw, max_tests=8, entry_point="Solution().solve")
    assert len(parsed) == 2
    assert parsed[0]["has_expected"] is True and parsed[0]["is_stress"] is False
    assert parsed[1]["has_expected"] is False and parsed[1]["is_stress"] is True


def test_v12_tle_detection_in_gen_tests() -> None:
    task = {
        "entry_point": "Solution().solve",
        "method_name": "solve",
        "prelude": "from typing import List\n",
        "test_imports": [],
    }
    gen_tests = [{"call_expr": "Solution().solve(n=30)", "has_expected": False, "expected_repr": "", "is_stress": True}]
    fast_code = "class Solution:\n    def solve(self, n: int) -> int:\n        return n * (n + 1) // 2\n"
    slow_code = "class Solution:\n    def solve(self, n: int) -> int:\n        while True:\n            pass\n"

    r_fast = eval_v12_gen_tests_for_candidate(fast_code, task, gen_tests, timeout_sec=1.0)
    assert len(r_fast) == 1 and r_fast[0]["ok"] is True and r_fast[0]["timed_out"] is False and r_fast[0]["elapsed_ms"] >= 0.0

    r_slow = eval_v12_gen_tests_for_candidate(slow_code, task, gen_tests, timeout_sec=0.6)
    assert len(r_slow) == 1 and r_slow[0]["ok"] is False and r_slow[0]["timed_out"] is True and r_slow[0]["is_slow"] is True


def test_v12_single_testgen_cap_on_empty_parse() -> None:
    from m2_hyper_rsi.m2_v12_factorial_abi import run_v12_task_stream

    meta = '''
def init_episode(meta_cfg: dict) -> dict:
    return {"factor_a": bool(meta_cfg.get("factor_a", True))}
def select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict:
    return {"state": dict(state), "helper_ids": []}
def select_next_action(state: dict, task_view: dict, archive: list[dict], gen_tests: list[dict], llm_step: int, budget_llm: int) -> dict:
    if not gen_tests and llm_step <= budget_llm - 2:
        return {"state": dict(state), "action": "gen_tests", "parent_idx": None, "explore": False, "edge_fail_idx": None}
    return {"state": dict(state), "action": "stop", "parent_idx": 0, "explore": False, "edge_fail_idx": None}
def propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict:
    return {"state": dict(state), "candidates": []}
def propose_diff_probes(state: dict, task_view: dict, archive: list[dict], max_probes: int) -> dict:
    return {"state": dict(state), "probe_exprs": []}
def on_task_finished(state: dict, task_view: dict, archive: list[dict], diff_matrix: dict | None) -> dict:
    return {"state": dict(state), "selected_idx": 0, "reason": "ok", "extracted_helpers": []}
'''
    tasks = [
        {
            "task_id": "t_cap",
            "domain": "mock",
            "difficulty": "Medium",
            "entry_point": "Solution().solve",
            "method_name": "solve",
            "prelude": "",
            "spec_prompt": "def solve(self, x): pass",
            "public_asserts": ["assert Solution().solve(1) == 1"],
            "hidden_test_code": "assert Solution().solve(2) == 2\n",
            "test_imports": [],
        }
    ]

    def _prop(prompt: str, llm_step: int, seed: int, **kw) -> str:
        if "stress calls" in prompt:
            return "```python\n# unparseable non-literal\nSolution().solve([1]*50)\n```"
        return "```python\nclass Solution:\n    def solve(self, x):\n        return x\n```"

    res = run_v12_task_stream(tasks, meta, _prop, budget_llm=6, budget_eval=16)
    assert res["total_testgen_calls"] == 1
    assert res["total_rpc_errors"] == 0
