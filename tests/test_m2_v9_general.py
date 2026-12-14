"""CPU-only unit tests for Phase M2-v9 General Python Synthesis RSI ABI and Frozen Benchmarks."""
from __future__ import annotations

import pytest

from m2_hyper_rsi.m2_v9_benchmarks import (
    load_humaneval_tasks,
    load_mbpp_tasks,
    load_v9_list_functions_tasks,
)
from m2_hyper_rsi.m2_v9_general_abi import (
    META_GRAPH_V9_FAIR_BASELINE_CODE,
    audit_graph_v9_ast,
    build_v9_zero_hint_prompt,
    eval_general_python_hidden,
    eval_general_python_public,
    run_v9_task_stream,
)


def test_v9_ast_constitution_and_zero_hint_prompt() -> None:
    ok, errs = audit_graph_v9_ast(META_GRAPH_V9_FAIR_BASELINE_CODE)
    assert ok, f"M_0_FAIR failed AST audit: {errs}"

    for bad_word in ("mbpp", "humaneval", "1d_arc", "color", "grid"):
        ok_b, errs_b = audit_graph_v9_ast(META_GRAPH_V9_FAIR_BASELINE_CODE + f"\n# {bad_word}\n")
        assert not ok_b and any("banned" in e for e in errs_b)

    prompt = build_v9_zero_hint_prompt(
        META_GRAPH_V9_FAIR_BASELINE_CODE,
        {
            "fitness": 50.0,
            "mean_eval_acc": 50.0,
            "total_llm_calls": 20,
            "total_sandbox_evals": 60,
            "solved_zero_llm_count": 0,
            "solved_by_repair_count": 1,
            "final_skill_library_size": 0,
            "line_count": 120,
            "per_task_anon": {"t00": 0.0, "t01": 100.0},
        },
        [],
        1,
        4,
    )
    low = prompt.lower()
    for banned in ("mbpp", "humaneval", "1d_arc", "list_functions"):
        assert banned not in low


def test_v9_frozen_benchmarks_sealed_guards() -> None:
    with pytest.raises(PermissionError):
        load_mbpp_tasks(split="holdout", limit=2)
    with pytest.raises(PermissionError):
        load_humaneval_tasks(limit=2)

    train_mbpp = load_mbpp_tasks(split="train", limit=3)
    assert len(train_mbpp) == 3
    for t in train_mbpp:
        assert t["entry_point"] and t["public_asserts"] and t["hidden_test_code"]

    lf_tr = load_v9_list_functions_tasks(split="train", limit=2)
    assert len(lf_tr) == 2 and lf_tr[0]["entry_point"] == "transform"


def test_v9_general_evaluator_types_and_security() -> None:
    # Works on arbitrary Python types (str, dict, tuple)
    code_ok = "def word_counts(s):\n    d = {}\n    for w in s.split():\n        d[w] = d.get(w, 0) + 1\n    return d\n"
    pub = eval_general_python_public(
        code_ok,
        "word_counts",
        ["assert word_counts('a b a') == {'a': 2, 'b': 1}"],
    )
    assert pub["ast_ok"] and pub["passed"] == 1 and pub["pass_rate"] == 100.0

    hid = eval_general_python_hidden(
        code_ok,
        "word_counts",
        "assert word_counts('x x y') == {'x': 2, 'y': 1}\nassert word_counts('') == {}\n",
    )
    assert hid["passed_all"] is True

    # Rejects unsafe imports (os)
    bad = "import os\ndef word_counts(s):\n    return {}\n"
    ev_bad = eval_general_python_public(bad, "word_counts", ["assert word_counts('') == {}"])
    assert not ev_bad["ast_ok"]


def test_v9_win32_job_equal_budget_repair_and_search_restart() -> None:
    tasks = [
        {
            "task_id": "gen_str_len_gt",
            "domain": "general",
            "split": "train",
            "entry_point": "count_long",
            "spec_prompt": "Count strings in xs with length >= k.",
            "test_imports": [],
            "public_asserts": ["assert count_long(['a', 'ab', 'abc'], 2) == 2"],
            "hidden_test_code": "assert count_long(['', 'xx', 'yyy'], 2) == 2\nassert count_long([], 1) == 0\n",
        },
        {
            "task_id": "gen_restart_task",
            "domain": "general",
            "split": "train",
            "entry_point": "double_str",
            "spec_prompt": "Repeat string s twice.",
            "test_imports": [],
            "public_asserts": ["assert double_str('hi') == 'hihi'"],
            "hidden_test_code": "assert double_str('ab') == 'abab'\nassert double_str('') == ''\n",
        },
    ]

    temps_seen: list[float | None] = []

    def mock_proposer(prompt: str, step_idx: int, seed: int, *, temperature_override: float | None = None) -> str:
        _ = seed
        temps_seen.append(temperature_override)
        if "count_long" in prompt:
            # Off-by-one comparison (> instead of >=) -> M_0_FAIR cmp_flip repairs it in 1 eval!
            return "```python\ndef count_long(xs, k):\n    return sum(1 for w in xs if len(w) > k)\n```"
        if temperature_override is not None:
            # Diverse fresh restart succeeds!
            return "```python\ndef double_str(s):\n    return s + s\n```"
        return "```python\ndef double_str(s):\n    return s\n```"

    # M_0_FAIR repairs task 0 via cmp_flip, fails task 1 (never restarts with parent=None)
    res_m0 = run_v9_task_stream(tasks, META_GRAPH_V9_FAIR_BASELINE_CODE, mock_proposer, budget_llm=2, budget_eval=8)
    assert res_m0["total_rpc_errors"] == 0
    assert res_m0["mean_eval_acc"] == 50.0
    assert res_m0["solved_by_repair_count"] == 1
    assert res_m0["total_llm_calls"] == 3  # 1 on task 0 + 2 on task 1

    # Search-control graph triggers fresh restart (parent_idx=None) when step 0 gets 0% pass
    restart_graph = '''"""Minimal search-restart smoke graph."""
from __future__ import annotations

def init_episode(meta_cfg: dict) -> dict:
    return {"skills": []}

def propose_pre_llm_candidates(state: dict, task_view: dict, max_candidates: int) -> dict:
    _ = task_view, max_candidates
    return {"state": dict(state), "candidates": []}

def select_reflexion_parent(state: dict, task_view: dict, archive: list[dict], llm_step: int) -> dict:
    _ = task_view, llm_step
    if archive and max(float(it.get("public_pass_rate", 0.0)) for it in archive) <= 0.0:
        return {"state": dict(state), "parent_idx": None}
    return {"state": dict(state), "parent_idx": 0}

def propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict:
    _ = task_view, archive, max_candidates
    return {"state": dict(state), "candidates": []}

def on_task_finished(state: dict, task_view: dict, archive: list[dict]) -> dict:
    _ = task_view
    best_i = max(range(len(archive)), key=lambda i: float(archive[i].get("public_pass_rate", 0.0))) if archive else 0
    return {"state": dict(state), "selected_idx": best_i, "reason": "best"}
'''
    temps_seen.clear()
    res_srch = run_v9_task_stream(tasks, restart_graph, mock_proposer, budget_llm=2, budget_eval=8)
    assert res_srch["total_rpc_errors"] == 0
    assert res_srch["per_task"][1]["eval_exact_solve"] is True
    assert any(t is not None for t in temps_seen)
