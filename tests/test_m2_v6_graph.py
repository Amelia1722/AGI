"""CPU-only contract, equal-budget, and causal skill-library tests for Phase M2-v6."""
from __future__ import annotations

from m2_hyper_rsi.m2_sandbox import MAX_META_AGENT_LINES
from m2_hyper_rsi.m2_v6_graph_abi import (
    META_GRAPH_V6_FAIR_BASELINE_CODE,
    _select_best_parent_for_fixed_prompt,
    audit_graph_v6_ast,
    build_v6_zero_hint_prompt,
    run_v6_task_stream,
)


def test_v6_ast_constitution_and_zero_hint_prompt() -> None:
    ok, errs = audit_graph_v6_ast(META_GRAPH_V6_FAIR_BASELINE_CODE)
    assert ok, f"M_0_FAIR failed AST audit: {errs}"

    bad = META_GRAPH_V6_FAIR_BASELINE_CODE + "\n# 1d_arc list_functions\n"
    ok_d, errs_d = audit_graph_v6_ast(bad)
    assert not ok_d and any("banned_synth_domain_vocab" in e for e in errs_d)

    bloated = META_GRAPH_V6_FAIR_BASELINE_CODE + "\n" + "\n".join("# p" for _ in range(MAX_META_AGENT_LINES + 5))
    ok_b, errs_b = audit_graph_v6_ast(bloated)
    assert not ok_b and any("line_count" in e for e in errs_b)

    prompt = build_v6_zero_hint_prompt(
        META_GRAPH_V6_FAIR_BASELINE_CODE,
        {"fitness": 30.0, "mean_eval_acc": 30.0, "exact_solve_rate": 30.0, "total_llm_calls": 40, "total_sandbox_evals": 120, "solved_zero_llm_count": 0, "final_skill_library_size": 0, "line_count": 90, "per_task_anon": {"t00": 0.0}},
        [],
        1,
        3,
    )
    low = prompt.lower()
    for banned in ("1d_arc", "list_functions", "color remap", "shift offset", "mirror", "gravity"):
        assert banned not in low


def test_v6_equal_budget_and_causal_skill_reuse_win32_job() -> None:
    # Two tasks sharing an underlying rule: LLM succeeds ONLY on task 0, fails on task 1.
    # A causal skill-library graph extracts task 0's verified transform(x) and solves task 1 in 0 LLM calls!
    tasks = [
        {
            "task_id": "t_rev_0",
            "category": "cat_a",
            "train_pairs": [([1, 2, 3], [3, 2, 1]), ([4, 5], [5, 4])],
            "eval_pairs": [([9, 8, 7], [7, 8, 9])],
        },
        {
            "task_id": "t_rev_1",
            "category": "cat_a",
            "train_pairs": [([10, 20, 30], [30, 20, 10]), ([7, 8], [8, 7])],
            "eval_pairs": [([1, 9, 4], [4, 9, 1])],
        },
    ]

    call_count = {"n": 0}

    def mock_proposer(prompt: str, step_idx: int, seed: int) -> str:
        _ = prompt, step_idx, seed
        call_count["n"] += 1
        if call_count["n"] == 1:
            return "```python\ndef transform(x):\n    return list(reversed(x))\n```"
        return "```python\ndef transform(x):\n    return list(x)\n```"

    # M_0_FAIR solves task 0 (1 LLM call) but fails task 1 (3 LLM calls -> 0% eval)
    res_m0 = run_v6_task_stream(tasks, META_GRAPH_V6_FAIR_BASELINE_CODE, mock_proposer, budget_llm=3, budget_eval=8)
    assert res_m0["total_rpc_errors"] == 0
    assert res_m0["mean_eval_acc"] == 50.0
    assert res_m0["solved_zero_llm_count"] == 0
    assert res_m0["total_llm_calls"] == 4  # 1 on task 0 + 3 on task 1

    # Simple skill-reusing graph solves task 0 (1 LLM call) and solves task 1 in 0 LLM calls!
    skill_graph = r'''"""Minimal skill-library smoke graph."""
from __future__ import annotations

def init_episode(meta_cfg: dict) -> dict:
    return {"skills": []}

def propose_pre_llm_candidates(state: dict, train_pairs: list, max_candidates: int) -> dict:
    _ = train_pairs
    cands = [{"code": s, "source": "skill_lib_verbatim"} for s in (state.get("skills") or [])[:max_candidates]]
    return {"state": dict(state), "candidates": cands}

def propose_local_repairs(state: dict, train_pairs: list, archive: list[dict], max_candidates: int) -> dict:
    _ = train_pairs, archive, max_candidates
    return {"state": dict(state), "candidates": []}

def on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict:
    _ = train_pairs
    ns = dict(state)
    skills = list(ns.get("skills") or [])
    best_i = 0
    best_pr = -1.0
    for i, it in enumerate(archive):
        if it.get("ast_ok") and float(it.get("train_pass_rate", 0.0)) > best_pr:
            best_pr = float(it["train_pass_rate"])
            best_i = i
    if archive and archive[best_i].get("ast_ok") and best_pr >= 99.99:
        c = archive[best_i]["code"]
        if c not in skills:
            skills.append(c)
    ns["skills"] = skills
    return {"state": ns, "selected_idx": best_i, "reason": "best_and_store"}
'''
    call_count["n"] = 0
    res_sk = run_v6_task_stream(tasks, skill_graph, mock_proposer, budget_llm=3, budget_eval=8)
    assert res_sk["total_rpc_errors"] == 0
    assert res_sk["mean_eval_acc"] == 100.0
    assert res_sk["solved_zero_llm_count"] == 1
    assert res_sk["total_llm_calls"] == 1
    assert res_sk["final_skill_library_size"] == 1

    # Ablation with enable_skill_library=False drops back to 50.0%
    call_count["n"] = 0
    res_ab = run_v6_task_stream(tasks, skill_graph, mock_proposer, budget_llm=3, budget_eval=8, enable_skill_library=False)
    assert res_ab["mean_eval_acc"] == 50.0
    assert res_ab["solved_zero_llm_count"] == 0


def test_v6_m0_fair_local_ast_repair_works() -> None:
    """Verify M_0_FAIR has zero handicap and actively repairs 1-edit AST off-by-one bugs."""
    tasks = [
        {
            "task_id": "t_shift_2",
            "category": "cat_x",
            "train_pairs": [([1, 2, 3], [3, 4, 5]), ([0, 4], [2, 6])],
            "eval_pairs": [([5, 6], [7, 8])],
        }
    ]

    def off_by_one_proposer(prompt: str, step_idx: int, seed: int) -> str:
        _ = prompt, step_idx, seed
        return "```python\ndef transform(x):\n    return [v + 1 for v in x]\n```"

    res = run_v6_task_stream(tasks, META_GRAPH_V6_FAIR_BASELINE_CODE, off_by_one_proposer, budget_llm=2, budget_eval=8)
    assert res["total_rpc_errors"] == 0
    assert res["mean_eval_acc"] == 100.0
    assert res["total_llm_calls"] == 1
    assert res["solved_by_repair_count"] == 1


def test_v6_reflexion_parent_not_poisoned_by_zero_pass_skill() -> None:
    """0%-pass library skills must never displace the LLM's own draft as Reflexion parent."""
    archive = [
        {"source": "skill_lib_verbatim", "ast_ok": True, "train_pass_rate": 0.0, "ast_stats": {"ast_stmts": 2}, "traces": [{"exp": [1, 2], "got": [9, 9]}]},
        {"source": "llm_step_0", "ast_ok": True, "train_pass_rate": 0.0, "ast_stats": {"ast_stmts": 12}, "traces": [{"exp": [1, 2], "got": [1, 3]}]},
    ]
    best = _select_best_parent_for_fixed_prompt(archive)
    assert best is not None and best["source"] == "llm_step_0"


def test_local_ollama_deterministic_cache_and_stop_fence(monkeypatch) -> None:
    """Deterministic prompt cache preserves total_calls accounting and closes stop-trimmed fences."""
    import json
    import tempfile
    from pathlib import Path
    from m2_hyper_rsi import m2_v5_local_llm as llm_mod
    from m2_hyper_rsi.hyper_loop import extract_candidate_code

    http_calls = {"n": 0}

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=120.0):
        _ = timeout
        http_calls["n"] += 1
        sent = json.loads(req.data.decode("utf-8"))
        assert sent["options"]["stop"] == ["\n```\n", "\n```\r\n"]
        return _FakeResp(
            {
                "response": "```python\ndef transform(x):\n    return list(reversed(x))",
                "done_reason": "stop",
                "eval_count": 18,
                "eval_duration": 200_000_000,
            }
        )

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm_mod, "query_gpu_vram_mib", lambda: 4200)

    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "ollama_cache.json"
        p1 = llm_mod.LocalOllamaProposer(
            model="qwen3.5:9b",
            temperature=0.0,
            num_predict=256,
            num_ctx=1536,
            stop=["\n```\n", "\n```\r\n"],
            cache_path=cache_file,
            vram_check_interval=10,
        )
        out1 = p1("prompt_A", 0, 101)
        out2 = p1("prompt_A", 1, 101)  # identical prompt+seed -> cache hit
        assert out1 == out2
        assert out1.endswith("\n```")
        assert "def transform(x):" in extract_candidate_code(out1)
        assert http_calls["n"] == 1
        assert p1.live_calls == 1 and p1.cache_hits == 1 and p1.total_calls == 2

        # Reload from disk cache in a fresh proposer instance
        p2 = llm_mod.LocalOllamaProposer(
            model="qwen3.5:9b",
            temperature=0.0,
            num_predict=256,
            num_ctx=1536,
            stop=["\n```\n", "\n```\r\n"],
            cache_path=cache_file,
            vram_check_interval=10,
        )
        out3 = p2("prompt_A", 0, 101)
        assert out3 == out1
        assert http_calls["n"] == 1
        assert p2.live_calls == 0 and p2.cache_hits == 1 and p2.total_calls == 1
