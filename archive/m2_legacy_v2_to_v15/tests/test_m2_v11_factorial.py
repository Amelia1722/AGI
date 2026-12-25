"""Unit tests for Phase M2-v11 4-factor ABI (S*/CodeT TEST_GEN, canonical AST dedup, probe AST audit, 16-pattern switches)."""
from __future__ import annotations

import itertools

from m2_hyper_rsi.m2_v11_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    audit_graph_v11_ast,
    audit_v11_probe_expr_ast,
    parse_v11_gen_tests,
    run_v11_task_stream,
)
from m2_hyper_rsi.run_m2_v11_step import compute_v11_factorial16_analysis


def _mock_v11_tasks() -> list[dict]:
    return [
        {
            "task_id": "v11_t1",
            "domain": "mock_algo",
            "difficulty": "Medium",
            "entry_point": "Solution().solve",
            "method_name": "solve",
            "prelude": "from typing import List\nfrom collections import Counter\n",
            "prompt": "class Solution:\n    def solve(self, nums: List[int]) -> int:\n        '''Return sum of distinct positive ints.'''\n",
            "public_asserts": [
                "assert Solution().solve(nums=[1, 2, 3]) == 6",
                "assert Solution().solve(nums=[2, 2, 1]) == 3",
            ],
            "hidden_test_code": "assert Solution().solve(nums=[-5, 0, 2, 2]) == 2\nassert Solution().solve(nums=[-1, -2]) == 0\n",
            "test_imports": [],
        },
        {
            "task_id": "v11_t2",
            "domain": "mock_algo",
            "difficulty": "Medium",
            "entry_point": "Solution().solve2",
            "method_name": "solve2",
            "prelude": "from typing import List\n",
            "prompt": "class Solution:\n    def solve2(self, nums: List[int]) -> int:\n        '''Return double sum of distinct positive ints.'''\n",
            "public_asserts": [
                "assert Solution().solve2(nums=[1, 2]) == 6",
                "assert Solution().solve2(nums=[2, 2]) == 4",
            ],
            "hidden_test_code": "assert Solution().solve2(nums=[-3, 4, 4]) == 8\n",
            "test_imports": [],
        },
    ]


_MOCK_V11_META = '''"""Mock 4-factor v11 meta graph verifying TEST_GEN, canonical dedup, pure helper extraction, and surgical repair."""
from __future__ import annotations

def init_episode(meta_cfg: dict) -> dict:
    return {"factor_a": bool(meta_cfg.get("factor_a", True))}

def select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict:
    avail = list(task_view.get("available_helpers") or [])
    return {"state": dict(state), "helper_ids": [str(h["id"]) for h in avail[:max_helpers]]}

def select_next_action(state: dict, task_view: dict, archive: list[dict], gen_tests: list[dict], llm_step: int, budget_llm: int) -> dict:
    _ = task_view, budget_llm
    passing = [i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99]
    if passing:
        if not state.get("factor_a", True):
            return {"state": dict(state), "action": "stop", "parent_idx": passing[0], "explore": False, "edge_fail_idx": None}
        if not gen_tests:
            return {"state": dict(state), "action": "gen_tests", "parent_idx": None, "explore": False, "edge_fail_idx": None}
        if len(passing) < 2 and llm_step <= 3:
            return {"state": dict(state), "action": "solve", "parent_idx": None, "explore": True, "edge_fail_idx": None}
        return {"state": dict(state), "action": "stop", "parent_idx": passing[0], "explore": False, "edge_fail_idx": None}
    return {"state": dict(state), "action": "solve", "parent_idx": 0 if archive else None, "explore": False, "edge_fail_idx": None}

def propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict:
    _ = task_view, archive, max_candidates
    return {"state": dict(state), "candidates": []}

def propose_diff_probes(state: dict, task_view: dict, archive: list[dict], max_probes: int) -> dict:
    _ = task_view, archive, max_probes
    return {"state": dict(state), "probe_exprs": []}

def on_task_finished(state: dict, task_view: dict, archive: list[dict], diff_matrix: dict | None) -> dict:
    _ = task_view
    sel = 0
    if diff_matrix and diff_matrix.get("rows"):
        rows = diff_matrix["rows"]
        best_s = -1.0
        for k, r_list in rows.items():
            s = sum(1.0 for r in r_list if r.get("matched_exp")) + 0.2 * sum(1.0 for r in r_list if r.get("ok"))
            if s > best_s:
                best_s, sel = s, int(k)
    helpers = [{"name": "pos_uniq_sum", "signature": "def pos_uniq_sum(nums):", "code": "def pos_uniq_sum(nums):\\n    return sum(x for x in set(nums) if x > 0)\\n"}]
    return {"state": dict(state), "selected_idx": sel, "reason": "v11_test_select", "extracted_helpers": helpers}
'''


def test_v11_probe_ast_audit_and_parser() -> None:
    assert audit_v11_probe_expr_ast("Solution().solve(nums=[1, 2, 3])") is True
    assert audit_v11_probe_expr_ast("candidate(nums=[1, 2, 3])") is True
    assert audit_v11_probe_expr_ast("candidate([1, -2], 3)") is True
    # Forbidden calls/attrs/lambdas/nested non-literal args must be rejected
    assert audit_v11_probe_expr_ast("__import__('os').system('echo hi')") is False
    assert audit_v11_probe_expr_ast("open('x.txt')") is False
    assert audit_v11_probe_expr_ast("candidate(eval('1+1'))") is False
    assert audit_v11_probe_expr_ast("candidate([x for x in range(10)])") is False
    assert audit_v11_probe_expr_ast("OtherCls().solve([1])") is False

    raw = (
        "```python\n"
        "assert Solution().solve(nums=[-5, 0, 2, 2]) == 2\n"
        "assert candidate(nums=[-1, -2]) == 0\n"
        "assert eval('1+1') == 2\n"
        "assert Solution().solve(nums=[-5, 0, 2, 2]) == 2\n"
        "```\n"
    )
    parsed = parse_v11_gen_tests(raw, max_tests=8, entry_point="Solution().solve")
    assert len(parsed) == 2
    assert parsed[0]["call_expr"] == "Solution().solve(nums=[-5, 0, 2, 2])"
    assert parsed[1]["call_expr"] == "Solution().solve(nums=[-1, -2])"
    assert parsed[0]["has_expected"] is True
    assert parsed[0]["expected_repr"] == "2"


def test_v11_ast_audit_and_all16_orthogonal_switches() -> None:
    ok_b, errs_b = audit_graph_v11_ast(META_GRAPH_V11_FAIR_BASELINE_CODE)
    assert ok_b, errs_b
    ok_m, errs_m = audit_graph_v11_ast(_MOCK_V11_META)
    assert ok_m, errs_m

    bad_dom = META_GRAPH_V11_FAIR_BASELINE_CODE + "\n# leetcode hack\n"
    ok_bad, _ = audit_graph_v11_ast(bad_dom)
    assert not ok_bad

    tasks = _mock_v11_tasks()

    def _proposer(prompt: str, llm_step: int, seed: int, **kwargs) -> str:
        _ = seed
        if "Write 6 to 8 concise, diverse, constraint-valid edge-case Python assertions" in prompt:
            if "solve2" in prompt:
                return "```python\nassert candidate(nums=[-3, 4, 4]) == 8\n```"
            return "```python\nassert candidate(nums=[-5, 0, 2, 2]) == 2\nassert candidate(nums=[-1, -2]) == 0\n```"
        if "solve2" in prompt:
            if "pos_uniq_sum" in prompt:
                return "```python\nclass Solution:\n    def solve2(self, nums):\n        return 2 * pos_uniq_sum(nums)\n```"
            return "```python\nclass Solution:\n    def solve2(self, nums):\n        return 2 * sum(set(nums))\n```"
        # Task 1: step 0 passes public but fails negative numbers; explore step fixes negatives
        if kwargs.get("temperature_override") is not None:
            return "```python\nclass Solution:\n    def solve(self, nums):\n        return sum(x for x in set(nums) if x > 0)\n```"
        return "```python\nclass Solution:\n    def solve(self, nums):\n        return sum(set(nums))\n```"

    arms = {}
    for fa, fb, fc, fd in itertools.product((0, 1), repeat=4):
        key = f"{fa}{fb}{fc}{fd}"
        res = run_v11_task_stream(
            tasks,
            META_GRAPH_V11_FAIR_BASELINE_CODE if key in ("0000", "0001") else _MOCK_V11_META,
            _proposer,
            budget_llm=5,
            budget_eval=16,
            factor_a_spec_mbr=bool(fa),
            factor_b_helper_lib=bool(fb),
            factor_c_tree_search=bool(fc),
            factor_d_ast_repair=bool(fd),
        )
        assert res["total_rpc_errors"] == 0
        assert res["total_llm_calls"] <= 5 * len(tasks)
        assert res["total_sandbox_evals"] <= 16 * len(tasks)
        arms[key] = res

    # Verify Factor A' TEST_GEN rescued Task 1 (1000/1111 solve Task 1; 0000 fails Task 1)
    assert arms["0000"]["mean_eval_acc"] == 0.0
    assert arms["1000"]["total_testgen_calls"] >= 1
    assert arms["1111"]["mean_eval_acc"] == 100.0
    assert arms["1111"]["total_helper_injections"] == 1
    assert arms["1011"]["total_helper_injections"] == 0

    analysis = compute_v11_factorial16_analysis(arms)
    assert analysis["main_effects"]["A_spec_mbr"]["mean_effect_pt"] > 0.0
    assert analysis["main_effects"]["B_helper_lib"]["mean_effect_pt"] > 0.0
