"""Level 1 CPU-only unit tests for M2-v15 Stage 2 (`01xx` / `lib` ABI & bugfix probe).

Constraints:
  - Pure synthetic tasks + deterministic mock proposer only (0 LLM calls).
  - Zero contact with sealed datasets, weights, or external network/files.
  - Fast execution (< 5 seconds on CPU).
"""
from __future__ import annotations

import ast
import inspect
from typing import Any

from m2_hyper_rsi.m2_sandbox import scan_banned_domain_vocab
from m2_hyper_rsi.m2_v10_factorial_abi import (
    BANNED_V10_DOMAIN_VOCAB,
    audit_helper_snippet_ast,
)
from m2_hyper_rsi.m2_v15_lib_abi import (
    build_helper_meta,
    build_sanitized_spec_tokens,
    extract_pure_helpers,
    select_helpers_probe,
    sha256_text,
)

_EMPTY_SHA = sha256_text("")

_TASK1_SOLUTION_WITH_HELPER = '''def merge_sorted_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


def normalize_intervals(intervals):
    return merge_sorted_intervals(intervals)
'''

_TASK1_SOLUTION_WITH_UNSAFE_HELPER = '''def bad_import_helper(intervals):
    import os
    out = []
    for item in intervals:
        if item:
            out.append(item)
    return out


def bad_eval_helper(intervals):
    acc = []
    for item in intervals:
        val = eval(str(item))
        acc.append(val)
    return acc


def normalize_intervals(intervals):
    return list(intervals)
'''

_TASK2_SOLUTION_USING_HELPER = '''def total_interval_span(intervals):
    merged = merge_sorted_intervals(intervals)
    total = 0
    for start, end in merged:
        total += end - start
    return total
'''

_TASK2_SOLUTION_STANDALONE = '''def total_interval_span(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    cur_s, cur_e = ordered[0]
    total = 0
    for start, end in ordered[1:]:
        if start <= cur_e:
            if end > cur_e:
                cur_e = end
        else:
            total += cur_e - cur_s
            cur_s, cur_e = start, end
    total += cur_e - cur_s
    return total
'''


def _synthetic_tasks() -> list[dict[str, Any]]:
    return [
        {
            "task_id": "synth_t01",
            "entry_point": "normalize_intervals",
            "method_name": "normalize_intervals",
            "param_names": ["intervals"],
            "spec_prompt": (
                "Given a collection of closed intervals, merge all overlapping intervals "
                "and return sorted disjoint intervals."
            ),
            "public_asserts": [
                "assert normalize_intervals([(1, 3), (2, 5), (7, 9)]) == [(1, 5), (7, 9)]",
                "assert normalize_intervals([]) == []",
            ],
        },
        {
            "task_id": "synth_t02",
            "entry_point": "total_interval_span",
            "method_name": "total_interval_span",
            "param_names": ["intervals"],
            "spec_prompt": (
                "Compute the total covered span across merged overlapping intervals."
            ),
            "public_asserts": [
                "assert total_interval_span([(1, 4), (2, 6), (8, 10)]) == 7",
                "assert total_interval_span([]) == 0",
            ],
        },
    ]


def _mock_proposer(task_id: str, selected_helper_sigs: list[str]) -> str:
    if task_id == "synth_t01":
        return _TASK1_SOLUTION_WITH_HELPER
    if selected_helper_sigs:
        return _TASK2_SOLUTION_USING_HELPER
    return _TASK2_SOLUTION_STANDALONE


def _eval_synthetic_in_memory(code: str, public_asserts: list[str], helpers_code: str) -> bool:
    ns: dict[str, Any] = {"__builtins__": __builtins__}
    if helpers_code:
        exec(compile(helpers_code, "<helpers>", "exec"), ns)
    exec(compile(code, "<candidate>", "exec"), ns)
    for asrc in public_asserts:
        exec(compile(asrc, "<assert>", "exec"), ns)
    return True


def _run_synthetic_arm(
    arm_code: str,
    tasks: list[dict[str, Any]],
    *,
    budget_llm: int = 4,
    budget_eval: int = 8,
) -> dict[str, Any]:
    """Minimal isolated factorial arm runner for Level 1 verification (arms 0000/0010/0100/0110)."""
    assert len(arm_code) == 4 and set(arm_code) <= {"0", "1"}
    factor_b_lib = arm_code[1] == "1"

    helper_registry: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    total_llm = 0
    total_eval = 0

    for task in tasks:
        if not factor_b_lib:
            helper_registry.clear()

        spec_tokens = build_sanitized_spec_tokens(str(task["spec_prompt"]), max_tokens=48)
        available = [
            {
                "id": hid,
                "name": h["name"],
                "signature": h["signature"],
                "arg_count": h["arg_count"],
                "ast_stmts": h["ast_stmts"],
                "param_names": list(h["param_names"]),
                "hits": h["hits"],
            }
            for hid, h in helper_registry.items()
        ]
        task_view = {
            "entry_point": task["entry_point"],
            "method_name": task["method_name"],
            "param_names": list(task["param_names"]),
            "spec_tokens": spec_tokens,
            "available_helpers": available,
        }

        selected_sigs: list[str] = []
        injected_helpers_code = ""
        if factor_b_lib and available:
            chosen_ids = select_helpers_probe(task_view, available, max_k=3)
            chosen_ids = [hid for hid in chosen_ids if hid in helper_registry][:3]
            if chosen_ids:
                selected_sigs = [helper_registry[hid]["signature"] for hid in chosen_ids]
                injected_helpers_code = "\n\n".join(helper_registry[hid]["code"] for hid in chosen_ids) + "\n"

        injected_sha = sha256_text(injected_helpers_code)

        # Single deterministic mock LLM proposal + 1 sandbox evaluation within equal budget
        llm_used = 1
        evals_used = 1
        code = _mock_proposer(str(task["task_id"]), selected_sigs)
        passed = _eval_synthetic_in_memory(code, list(task["public_asserts"]), injected_helpers_code)

        assert llm_used <= budget_llm
        assert evals_used <= budget_eval
        total_llm += llm_used
        total_eval += evals_used

        if factor_b_lib and passed:
            extracted = extract_pure_helpers(code, method_name=str(task["method_name"]), min_ast_stmts=5, max_helpers=2)
            for h in extracted:
                hid = str(h["id"])
                if hid in helper_registry:
                    helper_registry[hid]["hits"] += 1
                else:
                    helper_registry[hid] = h

        rows.append(
            {
                "task_id": task["task_id"],
                "passed": passed,
                "llm_calls_used": llm_used,
                "sandbox_evals_used": evals_used,
                "injected_helpers_sha256": injected_sha,
                "selected_helper_count": len(selected_sigs),
                "registry_size_after": len(helper_registry),
            }
        )

    return {
        "arm": arm_code,
        "rows": rows,
        "total_llm_calls": total_llm,
        "total_sandbox_evals": total_eval,
        "final_registry_size": len(helper_registry),
    }


def test_helper_extraction_purity_and_ast_audit() -> None:
    """1. Non-trivial pure helper (ast_stmts >= 5) passes extraction + AST audit; impure helpers are rejected."""
    extracted = extract_pure_helpers(
        _TASK1_SOLUTION_WITH_HELPER,
        method_name="normalize_intervals",
        min_ast_stmts=5,
        max_helpers=2,
    )
    assert len(extracted) == 1
    h = extracted[0]
    assert h["name"] == "merge_sorted_intervals"
    assert h["arg_count"] == 1
    assert h["param_names"] == ["intervals"]
    assert h["ast_stmts"] >= 5
    assert audit_helper_snippet_ast(h["code"], h["name"]) is True

    # Verify build_helper_meta works on both source string and ast.FunctionDef node
    meta_from_src = build_helper_meta(h["code"])
    fn_node = ast.parse(h["code"]).body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    meta_from_node = build_helper_meta(fn_node)
    assert meta_from_src == meta_from_node
    assert meta_from_src["arg_count"] == 1
    assert meta_from_src["ast_stmts"] >= 5
    assert meta_from_src["param_names"] == ["intervals"]

    # Impure helpers (imports / forbidden calls like eval) must be rejected
    rejected = extract_pure_helpers(
        _TASK1_SOLUTION_WITH_UNSAFE_HELPER,
        method_name="normalize_intervals",
        min_ast_stmts=3,
        max_helpers=4,
    )
    assert rejected == []


def test_probe_docstring_purity_and_zero_banned_vocab() -> None:
    """select_helpers_probe declares human_bugfix_probe, uses pure stdlib, 0 banned vocab, and 0 prompt generation."""
    doc = inspect.getdoc(select_helpers_probe) or ""
    assert "human_bugfix_probe" in doc

    src = inspect.getsource(select_helpers_probe)
    assert scan_banned_domain_vocab(src) == []
    low = src.lower()
    for term in sorted(BANNED_V10_DOMAIN_VOCAB):
        assert term not in low, f"banned domain term found in select_helpers_probe: {term}"

    # Ensure return type is strictly list[str] of helper IDs (no prompt text generation)
    res = select_helpers_probe(
        {"spec_tokens": ["merge", "intervals", "sorted"], "method_name": "total_interval_span", "param_names": ["intervals"]},
        [{"id": "h_abc123", "name": "merge_sorted_intervals", "arg_count": 1, "ast_stmts": 9, "param_names": ["intervals"], "hits": 1}],
        max_k=3,
    )
    assert res == ["h_abc123"]


def test_01xx_arms_fire_helper_injection() -> None:
    """2. In 0100 and 0110 arms, helper extraction + selection triggers injected_helpers_sha256 != sha('')."""
    tasks = _synthetic_tasks()
    for arm in ("0100", "0110"):
        res = _run_synthetic_arm(arm, tasks)
        assert res["rows"][0]["passed"] is True
        assert res["rows"][0]["injected_helpers_sha256"] == _EMPTY_SHA
        assert res["rows"][0]["registry_size_after"] == 1

        assert res["rows"][1]["passed"] is True
        assert res["rows"][1]["selected_helper_count"] == 1
        assert res["rows"][1]["injected_helpers_sha256"] != _EMPTY_SHA


def test_0000_and_0010_arms_have_zero_helper_leakage() -> None:
    """3. In 0000 and 0010 arms, helpers never leak (registry stays 0, injected_helpers_sha256 == sha(''))."""
    tasks = _synthetic_tasks()
    # Run 0110 first to confirm zero cross-arm state bleed into 0000 / 0010
    _ = _run_synthetic_arm("0110", tasks)

    for arm in ("0000", "0010"):
        res = _run_synthetic_arm(arm, tasks)
        assert res["final_registry_size"] == 0
        for row in res["rows"]:
            assert row["passed"] is True
            assert row["selected_helper_count"] == 0
            assert row["registry_size_after"] == 0
            assert row["injected_helpers_sha256"] == _EMPTY_SHA


def test_spec_tokens_domain_agnostic_and_bounded_48() -> None:
    """4. build_sanitized_spec_tokens enforces <=48 tokens, excludes numbers/codes, and strips domain proper nouns."""
    noisy_words = [f"alpha{idx}" for idx in range(20)]
    clean_words = [f"tok{'abcdef'[i % 6]}{'ghijkl'[i // 6 % 6]}{'mnopqr'[i // 36 % 6]}" for i in range(80)]
    spec = (
        "LeetCode LiveCodeBench CodeForces AtCoder MBPP HumanEval EvalPlus BigCodeBench "
        "knapsack tsp mealy junta iohmm holdout16 r3d_task 1darc color pixel grid "
        "100 1000000007 0x1f 1e9 https://example.com/problem/42 "
        + " ".join(noisy_words)
        + " "
        + " ".join(clean_words)
    )
    tokens = build_sanitized_spec_tokens(spec, max_tokens=64)
    assert len(tokens) <= 48
    assert len(tokens) == 48
    assert len(set(tokens)) == len(tokens)
    for tok in tokens:
        assert tok.isalpha()
        assert tok == tok.lower()
        assert not any(ch.isdigit() for ch in tok)
        assert scan_banned_domain_vocab(tok) == []
        assert tok not in BANNED_V10_DOMAIN_VOCAB


def test_equal_budget_invariant_across_helper_selection() -> None:
    """5. Budget counters (llm_calls_used, sandbox_evals_used) are invariant to helper selection."""
    tasks = _synthetic_tasks()
    res_0000 = _run_synthetic_arm("0000", tasks, budget_llm=4, budget_eval=8)
    res_0010 = _run_synthetic_arm("0010", tasks, budget_llm=4, budget_eval=8)
    res_0100 = _run_synthetic_arm("0100", tasks, budget_llm=4, budget_eval=8)
    res_0110 = _run_synthetic_arm("0110", tasks, budget_llm=4, budget_eval=8)

    for res in (res_0010, res_0100, res_0110):
        assert res["total_llm_calls"] == res_0000["total_llm_calls"]
        assert res["total_sandbox_evals"] == res_0000["total_sandbox_evals"]
        for r_arm, r_base in zip(res["rows"], res_0000["rows"]):
            assert r_arm["llm_calls_used"] == r_base["llm_calls_used"]
            assert r_arm["sandbox_evals_used"] == r_base["sandbox_evals_used"]
