"""CPU-only unit tests for Phase M2-v10 4-Factor Orthogonal ABI, Frozen Benchmarks, and 2^4=16 Analysis."""
from __future__ import annotations

import itertools
import pytest

from m2_hyper_rsi.m2_v10_benchmarks import (
    LEETCODE_STDLIB_PRELUDE,
    load_v10_leetcode_tasks,
    load_v10_mbppplus_tasks,
)
from m2_hyper_rsi.m2_v10_factorial_abi import (
    META_GRAPH_V10_FAIR_BASELINE_CODE,
    audit_graph_v10_ast,
    run_v10_task_stream,
)
from m2_hyper_rsi.run_m2_v10_step import compute_factorial16_analysis


def test_v10_ast_constitution_and_sealed_guards() -> None:
    ok, errs = audit_graph_v10_ast(META_GRAPH_V10_FAIR_BASELINE_CODE)
    assert ok, f"M_0_FAIR failed AST audit: {errs}"

    for banned in ("leetcode", "livecodebench", "mbppplus", "1d_arc", "color"):
        ok_b, errs_b = audit_graph_v10_ast(META_GRAPH_V10_FAIR_BASELINE_CODE + f"\n# {banned}\n")
        assert not ok_b and any("banned" in e for e in errs_b)

    with pytest.raises(PermissionError):
        load_v10_leetcode_tasks(split="holdout", limit=2)
    with pytest.raises(PermissionError):
        load_v10_mbppplus_tasks(limit=2)

    tr = load_v10_leetcode_tasks(split="train", limit=3)
    assert len(tr) == 3
    for t in tr:
        assert "Solution" in t["entry_point"] and len(t["public_asserts"]) >= 2 and t["hidden_test_code"]


def test_v10_four_orthogonal_factors_win32_job() -> None:
    tasks = [
        {
            "task_id": "t_diff_mbr",
            "domain": "algo",
            "difficulty": "Medium",
            "entry_point": "Solution().maxPair",
            "method_name": "maxPair",
            "spec_prompt": "Return max element of nums (0 if empty).",
            "prelude": LEETCODE_STDLIB_PRELUDE,
            "test_imports": [],
            "public_asserts": ["assert Solution().maxPair(nums=[1, 3, 2]) == 3"],
            "hidden_test_code": "assert Solution().maxPair(nums=[5, 2]) == 5\nassert Solution().maxPair(nums=[]) == 0\n",
        },
        {
            "task_id": "t_helper_and_repair",
            "domain": "algo",
            "difficulty": "Medium",
            "entry_point": "Solution().countGe",
            "method_name": "countGe",
            "spec_prompt": "Count items >= k.",
            "prelude": LEETCODE_STDLIB_PRELUDE,
            "test_imports": [],
            "public_asserts": ["assert Solution().countGe(nums=[1, 2, 3], k=2) == 2"],
            "hidden_test_code": "assert Solution().countGe(nums=[2, 2, 1], k=2) == 2\n",
        },
    ]

    def mock_proposer(prompt: str, step_idx: int, seed: int, *, temperature_override: float | None = None) -> str:
        _ = step_idx, seed
        if "maxPair" in prompt:
            if temperature_override is None:
                # Passes public [1,3,2]==3, crashes on empty []!
                return "```python\nclass Solution:\n    def maxPair(self, nums):\n        return max(nums)\n```"
            # Verification branch handles empty [] cleanly!
            return "```python\nclass Solution:\n    def maxPair(self, nums):\n        return max(nums) if nums else 0\n```"
        # Off-by-one > instead of >= -> Factor D repairs it!
        return "```python\nclass Solution:\n    def countGe(self, nums, k):\n        return sum(1 for v in nums if v > k)\n```"

    smoke_graph = '''"""Minimal 4-factor smoke graph."""
from __future__ import annotations
import ast, copy

def init_episode(meta_cfg: dict) -> dict:
    return {"cfg": dict(meta_cfg)}

def select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict:
    hs = list(task_view.get("available_helpers") or [])
    return {"state": dict(state), "helper_ids": [h["id"] for h in hs[:max_helpers]]}

def select_next_branch(state: dict, task_view: dict, archive: list[dict], llm_step: int, budget_llm: int) -> dict:
    _ = task_view, llm_step, budget_llm
    passing = [i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99]
    if len(passing) == 1:
        return {"state": dict(state), "action": "continue", "parent_idx": None, "explore": True}
    if len(passing) >= 2:
        return {"state": dict(state), "action": "stop", "parent_idx": passing[0], "explore": False}
    return {"state": dict(state), "action": "continue", "parent_idx": 0, "explore": False}

def propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict:
    _ = task_view
    if not archive:
        return {"state": dict(state), "candidates": []}
    code = str(archive[0].get("code", ""))
    tree = ast.parse(code)
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Gt):
            tc = copy.deepcopy(tree)
            for n2 in ast.walk(tc):
                if isinstance(n2, ast.Compare) and len(n2.ops) == 1 and isinstance(n2.ops[0], ast.Gt):
                    n2.ops[0] = ast.GtE()
            ast.fix_missing_locations(tc)
            return {"state": dict(state), "candidates": [{"code": ast.unparse(tc) + "\\n", "source": "rep_cmp"}]}
    return {"state": dict(state), "candidates": []}

def propose_diff_probes(state: dict, task_view: dict, archive: list[dict], max_probes: int) -> dict:
    _ = archive, max_probes
    ep = str(task_view.get("entry_point", ""))
    if "maxPair" in ep:
        return {"state": dict(state), "probe_exprs": ["Solution().maxPair(nums=[])"]}
    return {"state": dict(state), "probe_exprs": []}

def on_task_finished(state: dict, task_view: dict, archive: list[dict], diff_matrix: dict | None) -> dict:
    _ = task_view
    passing = [i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99]
    sel = passing[0] if passing else 0
    if diff_matrix and diff_matrix.get("rows"):
        best_s = -1
        for k, res in diff_matrix["rows"].items():
            ok_cnt = sum(1 for r in res if r.get("ok"))
            if ok_cnt > best_s:
                best_s = ok_cnt
                sel = int(k)
    helper = {"name": "_safe_max", "signature": "def _safe_max(xs):", "code": "def _safe_max(xs):\\n    return max(xs) if xs else 0\\n"}
    return {"state": dict(state), "selected_idx": sel, "reason": "mbr_non_crash", "extracted_helpers": [helper]}
'''

    # 0000: fails task 0 (crashes on []), fails task 1 (no AST repair) -> 0%
    r0000 = run_v10_task_stream(
        tasks, META_GRAPH_V10_FAIR_BASELINE_CODE, mock_proposer,
        budget_llm=3, budget_eval=12,
        factor_a_diff_mbr=False, factor_b_helper_lib=False, factor_c_tree_search=False, factor_d_ast_repair=False,
    )
    assert r0000["mean_eval_acc"] == 0.0 and r0000["total_rpc_errors"] == 0

    # 1111: Factor A catches empty-list crash via diff probe (solves task 0), Factor D repairs > to >= (solves task 1), Factor B registers helper -> 100%!
    r1111 = run_v10_task_stream(
        tasks, smoke_graph, mock_proposer,
        budget_llm=3, budget_eval=12,
        factor_a_diff_mbr=True, factor_b_helper_lib=True, factor_c_tree_search=True, factor_d_ast_repair=True,
    )
    assert r1111["total_rpc_errors"] == 0
    assert r1111["mean_eval_acc"] == 100.0
    assert r1111["total_diff_evals"] >= 2
    assert r1111["final_helper_library_size"] == 1
    assert r1111["total_helper_injections"] == 1


def test_v10_factorial16_analysis_math() -> None:
    # Construct exact synthetic additive + A*C interaction data across 16 arms
    arms = {}
    for a, b, c, d in itertools.product((0, 1), repeat=4):
        code = f"{a}{b}{c}{d}"
        score = 40.0 + 10.0 * a + 4.0 * b + 8.0 * c + 2.0 * d + 6.0 * (a * c)
        arms[code] = {
            "mean_eval_acc": score,
            "total_llm_calls": 20,
            "per_task": [{"eval_pass_rate": score}],
        }
    an = compute_factorial16_analysis(arms)
    # Main effect of A = 10 + 0.5*6 = 13.0; Main effect of C = 8 + 0.5*6 = 11.0; Interaction A x C = 0.5*6 = 3.0
    assert abs(an["main_effects"]["A_diff_mbr"]["mean_effect_pt"] - 13.0) < 1e-6
    assert abs(an["main_effects"]["B_helper_lib"]["mean_effect_pt"] - 4.0) < 1e-6
    assert abs(an["main_effects"]["C_tree_search"]["mean_effect_pt"] - 11.0) < 1e-6
    assert abs(an["main_effects"]["D_ast_repair"]["mean_effect_pt"] - 2.0) < 1e-6
    assert abs(an["pairwise_interactions"]["A_diff_mbr__x__C_tree_search"]["interaction_pt"] - 3.0) < 1e-6
    assert abs(an["pairwise_interactions"]["B_helper_lib__x__D_ast_repair"]["interaction_pt"] - 0.0) < 1e-6
