"""Unit, wiring, isolation, and constitutional security tests for Phase M2-v13 Pure HyperAgents."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from m2_hyper_rsi.m2_pure_baselines import M_0_FAIR_CODE, M_0_SIMPLE_CODE
from m2_hyper_rsi.m2_pure_host import (
    PureMetaAgentSession,
    audit_meta_agent_code,
    audit_pure_prelude_ast,
    audit_sandbox_script_ast,
    build_pure_zero_hint_prompt,
    classify_hidden_fail_kind,
    eval_pure_hidden,
    eval_pure_public,
    exact_two_sided_sign_test_p,
    exec_pure_sandbox_run,
    run_pure_task_stream,
)
from m2_hyper_rsi.run_m2_v13_pure import evaluate_anti_wrapper_substance, load_v13_splits
from m2_hyper_rsi.verify_proposer_isolation import verify_proposer_transcript


def _dummy_mbpp_task() -> dict:
    return {
        "task_id": "dummy_mbpp_1",
        "domain": "mbpp_plus",
        "difficulty": "Standard",
        "entry_point": "hyp_len",
        "method_name": "hyp_len",
        "starter_code": "def hyp_len(a, b):",
        "spec_prompt": "Return int(math.isqrt(a*a + b*b)).",
        "spec_text": "Return int(math.isqrt(a*a + b*b)).",
        "prelude": "",
        "test_imports": ["import math"],
        "public_asserts": ["assert hyp_len(3, 4) == 5", "assert hyp_len(5, 12) == 13"],
        "hidden_test_code": "assert hyp_len(8, 15) == 17\nassert hyp_len(0, 0) == 0\n",
    }


def test_candidate5_memory_readout() -> None:
    path = Path(__file__).resolve().parents[1] / "sandbox_outputs/m2_v13_pure/m_best_v13.py"
    if not path.is_file():
        pytest.skip("Local candidate unavailable")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "5e865cc75ed8543dc989e6bc1f5c679cb4b3d896a83a171259844c7af76575e0"
    dummy = _dummy_mbpp_task()
    view = {k: dummy[k] for k in ("spec_text", "entry_point", "starter_code", "public_asserts")}
    view["anon_id"] = "t00"
    budget = {"budget_llm": 1, "budget_eval": 1}

    def probe(field: str) -> tuple[str, bool]:
        calls: list[str] = []

        def record(op: str, args: dict[str, Any]) -> dict[str, Any]:
            assert op == "llm_call"
            calls.append(hashlib.sha256(json.dumps([op, args], sort_keys=True).encode()).hexdigest())
            return {"ok": False, "text": "", "error": "probe", "budget_left": {"llm": 0, "eval": 1}}

        session = PureMetaAgentSession(raw.decode("utf-8"))
        try:
            session.start()
            initial = session.init_meta_state(budget)
            assert initial["ok"]
            state = initial["result"]
            if field in state["fail_counts"]:
                state["fail_counts"][field] = 1
            elif field:
                state[field] = ["probe"] if field == "ast_notes" else 1
            response = session.solve_task(view, state, budget, record, max_total_rpcs=1)
            assert response["ok"] and response["rpc_count"] == len(calls) == 1
            used = response["result"]["trace_summary"]["used_meta_state"]
            assert type(used) is bool
            return calls[0], used
        finally:
            session.close()

    base, used = probe("")
    assert not used
    for field in ("tasks_seen", "verify_fixes", "wrong", "ast", "timeout", "crash", "ast_notes"):
        digest, reported = probe(field)
        changed = digest != base
        print(field, digest[:12], changed, reported)
        assert changed == reported == (field in {"timeout", "crash", "ast_notes"})


def test_frozen_dataset_split_counts_and_zero_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    train = load_v13_splits("train")
    dev = load_v13_splits("dev")
    assert len(train) == 24
    assert len(dev) == 16
    assert {t["task_id"] for t in train}.isdisjoint({t["task_id"] for t in dev})

    with pytest.raises(PermissionError):
        load_v13_splits("sealed", allow_sealed_eval=False)

    from m2_hyper_rsi import run_m2_v13_pure as runner

    def fake_lc(*, split: str, difficulty: str, limit: int, allow_sealed_eval: bool) -> list[dict[str, str]]:
        assert (split, difficulty, limit, allow_sealed_eval) == ("holdout", "medium", 100, True)
        return [{"task_id": f"lc{i}", "domain": "leetcode_algo"} for i in range(limit)]

    def fake_mbpp(*, limit: int, allow_sealed_eval: bool) -> list[dict[str, str]]:
        assert (limit, allow_sealed_eval) == (80, True)
        return [{"task_id": f"mb{i}", "domain": "mbpp_plus"} for i in range(limit)]

    monkeypatch.setattr(runner, "load_v10_leetcode_tasks", fake_lc)
    monkeypatch.setattr(runner, "load_v10_mbppplus_tasks", fake_mbpp)
    sealed = load_v13_splits("sealed", allow_sealed_eval=True)
    assert [t["task_id"] for t in sealed[80:]] == [f"lc{i}" for i in range(60, 100)]
    assert len(sealed) == 120
    mbpp_cnt = sum(1 for t in sealed if t["domain"] == "mbpp_plus")
    lc_cnt = sum(1 for t in sealed if t["domain"] == "leetcode_algo")
    assert mbpp_cnt == 80
    assert lc_cnt == 40


def test_ast_and_tokenize_comment_contamination_blocking() -> None:
    ok_s, errs_s = audit_meta_agent_code(M_0_SIMPLE_CODE)
    assert ok_s, errs_s
    ok_f, errs_f = audit_meta_agent_code(M_0_FAIR_CODE)
    assert ok_f, errs_f

    # Comment contamination matching M2-v12 real failure must be mechanically blocked
    contaminated = M_0_FAIR_CODE + "\n# preserves M2-v11's proven +13.33pt seed/step cadence\n"
    ok_c, errs_c = audit_meta_agent_code(contaminated)
    assert not ok_c
    assert any("13.33" in e or "v11" in e or "m2_v11" in e for e in errs_c)

    # Domain name inside docstring must be blocked
    dom_leak = M_0_FAIR_CODE.replace("2-function pure ABI", "LeetCode helper")
    ok_d, errs_d = audit_meta_agent_code(dom_leak)
    assert not ok_d
    assert any("leetcode" in e for e in errs_d)


def test_prelude_extra_and_sandbox_script_auditors() -> None:
    ok_empty, _ = audit_pure_prelude_ast("")
    assert ok_empty
    ok_fn, _ = audit_pure_prelude_ast("def add1(x):\n    return x + 1\n")
    assert ok_fn
    ok_imp, errs_imp = audit_pure_prelude_ast("import os\ndef f(x):\n    return x\n")
    assert not ok_imp
    assert any("import" in e for e in errs_imp)
    ok_stmt, errs_stmt = audit_pure_prelude_ast("x = 1\ndef f(a):\n    return a + x\n")
    assert not ok_stmt
    assert any("non_func_toplevel" in e for e in errs_stmt)

    ok_scr, _ = audit_sandbox_script_ast("import time\nt0 = time.perf_counter()\nprint(round(t0, 2))\n")
    assert ok_scr
    ok_bad_scr, errs_bad = audit_sandbox_script_ast("import os\nprint(os.getcwd())\n")
    assert not ok_bad_scr
    assert any("forbidden_import" in e for e in errs_bad)


def test_three_site_wiring_test_imports_prelude_extra_and_value_traces() -> None:
    task = _dummy_mbpp_task()
    prelude_extra = "def _sq(x):\n    return x * x\n"
    good_code = "def hyp_len(a, b):\n    return int(math.isqrt(_sq(a) + _sq(b)))\n"
    bad_code = "def hyp_len(a, b):\n    return a + b\n"

    # 1. eval_public: good code passes using both `test_imports` (`math`) and `prelude_extra` (`_sq`)
    pub_ok = eval_pure_public(good_code, task, prelude_extra)
    assert pub_ok["ok"] and pub_ok["ast_ok"] and pub_ok["pass_rate"] == 100.0
    assert pub_ok["error"] == ""

    # 2. eval_public: bad code captures got_repr / exp_repr / got_type / exp_type / assert_src
    pub_bad = eval_pure_public(bad_code, task, "")
    assert pub_bad["ok"] and pub_bad["ast_ok"] and pub_bad["pass_rate"] == 0.0
    assert len(pub_bad["traces"]) == 2
    t0 = pub_bad["traces"][0]
    assert t0["assert_src"] == "assert hyp_len(3, 4) == 5"
    assert t0["got_repr"] == "7" and t0["exp_repr"] == "5"
    assert t0["got_type"] == "int" and t0["exp_type"] == "int"
    assert t0["error_type"] == "AssertionError" and "got=7" in t0["error_msg"]

    # 3. sandbox_run: 3-arg AST audited + uses `test_imports` + `prelude_extra` + `time`
    sr = exec_pure_sandbox_run(
        good_code,
        "import time\nt0 = time.perf_counter()\nassert hyp_len(6, 8) == 10\nprint('OK', hyp_len(6, 8))\n",
        task,
        prelude_extra,
    )
    assert sr["ok"] and sr["ast_ok"] and "OK 10" in sr["stdout"]

    # 4. hidden judge: identical 3-site wiring (`test_imports` + `prelude_extra`)
    hid = eval_pure_hidden(good_code, task, prelude_extra)
    assert hid["passed_all"] is True
    assert classify_hidden_fail_kind(good_code, hid) == "ok"


def test_bidirectional_rpc_timeout_separation_and_hard_budgets() -> None:
    task = _dummy_mbpp_task()
    # Meta-agent calls slow host tool (0.45s) while worker local turn timeout is 0.35s -> must NOT time out
    meta_code = r'''
def init_meta_state(meta_cfg: dict) -> dict:
    return {"seen": 0}

def solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict:
    r = tools.llm_call("p1", temperature=0.0, stop_fence=False)
    ev = tools.eval_public(r["text"], "")
    sr = tools.sandbox_run(r["text"], "print(hyp_len(3, 4))", "")
    # Exhaust eval budget intentionally to verify hard cap
    for _ in range(10):
        sr2 = tools.sandbox_run(r["text"], "print(1)", "")
        if sr2.get("error_msg") == "budget_eval_exceeded":
            break
    ns = dict(meta_state)
    ns["seen"] = int(ns.get("seen", 0)) + 1
    return {
        "code": r["text"],
        "prelude_extra": "",
        "meta_state": ns,
        "trace_summary": {
            "strategy_tag": "test_srun",
            "used_sandbox_run": True,
            "used_meta_state": True,
            "n_candidates_tried": 1,
        },
    }
'''

    def slow_mock_llm(prompt: str, *, temperature: float = 0.0, stop_fence: bool = False, seed: int = 0) -> dict:
        time.sleep(0.45)  # Longer than turn_timeout_sec=0.35s
        return {"ok": True, "text": "def hyp_len(a, b):\n    return int(math.isqrt(a*a + b*b))\n", "error": "", "prompt_truncated": False}

    res = run_pure_task_stream(
        [task],
        meta_code,
        slow_mock_llm,
        budget_llm=2,
        budget_eval=4,
        turn_timeout_sec=0.35,
    )
    assert res["total_rpc_errors"] == 0
    assert res["budget_violations"] == 0
    assert res["hidden_exact_acc"] == 100.0
    assert res["total_sandbox_evals"] == 4
    assert res["total_sandbox_run"] == 3
    assert res["wiring_warnings"] == []

    # Verify disable_sandbox_run=True still charges eval budget and prevents infinite loops
    res_dis = run_pure_task_stream(
        [task],
        meta_code,
        slow_mock_llm,
        budget_llm=2,
        budget_eval=4,
        disable_sandbox_run=True,
        turn_timeout_sec=0.35,
    )
    assert res_dis["total_rpc_errors"] == 0
    assert res_dis["budget_violations"] == 0
    assert res_dis["total_sandbox_evals"] == 4


def test_worker_local_infinite_loop_killed_and_meta_state_64kib_rollback() -> None:
    task = _dummy_mbpp_task()
    hang_code = r'''
def init_meta_state(meta_cfg: dict) -> dict:
    return {}

def solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict:
    while True:
        pass
'''
    res_h = run_pure_task_stream(
        [task],
        hang_code,
        lambda *a, **k: {"ok": True, "text": "", "error": "", "prompt_truncated": False},
        budget_llm=2,
        budget_eval=4,
        turn_timeout_sec=0.35,
    )
    assert res_h["total_rpc_errors"] == 1
    assert "worker_local_compute_timeout" in res_h["per_task"][0]["rpc_error"]

    bloat_code = r'''
def init_meta_state(meta_cfg: dict) -> dict:
    return {"ok": 1}

def solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict:
    return {
        "code": "def hyp_len(a, b):\n    return int(math.isqrt(a*a + b*b))\n",
        "prelude_extra": "",
        "meta_state": {"huge": "x" * 70000},
        "trace_summary": {"strategy_tag": "bloat", "used_sandbox_run": False, "used_meta_state": True, "n_candidates_tried": 1},
    }
'''
    res_b = run_pure_task_stream(
        [task],
        bloat_code,
        lambda *a, **k: {"ok": True, "text": "", "error": "", "prompt_truncated": False},
        budget_llm=2,
        budget_eval=4,
    )
    assert res_b["total_state_errors"] == 1
    assert res_b["final_meta_state_bytes"] <= 65536


def test_m0_fair_stagnation_and_immediate_stop_semantics() -> None:
    task = _dummy_mbpp_task()
    temps_seen: list[float] = []
    calls = 0

    def mock_llm(prompt: str, *, temperature: float = 0.0, stop_fence: bool = False, seed: int = 0) -> dict:
        nonlocal calls
        calls += 1
        temps_seen.append(temperature)
        # Fail first 3 attempts (step 0 -> best_pr=0, stagnation=0; step 1 -> stagnation=1; step 2 -> stagnation=2),
        # so step 3 triggers temp=0.55 island restart, then succeeds on step 3 and stops immediately!
        if calls < 4:
            return {"ok": True, "text": "```python\ndef hyp_len(a, b):\n    return 0\n```", "error": "", "prompt_truncated": False}
        return {"ok": True, "text": "```python\ndef hyp_len(a, b):\n    return int(math.isqrt(a*a + b*b))\n```", "error": "", "prompt_truncated": False}

    res = run_pure_task_stream([task], M_0_FAIR_CODE, mock_llm, budget_llm=8, budget_eval=24)
    assert res["hidden_exact_acc"] == 100.0
    assert res["total_llm_calls"] == 4
    assert temps_seen == [0.0, 0.0, 0.0, 0.55]


def test_exact_two_sided_sign_test_p_values() -> None:
    assert abs(exact_two_sided_sign_test_p(9, 1) - 0.021484375) < 1e-9
    assert abs(exact_two_sided_sign_test_p(8, 0) - 0.0078125) < 1e-9
    assert abs(exact_two_sided_sign_test_p(11, 1) - 0.00634765625) < 1e-9
    assert exact_two_sided_sign_test_p(0, 0) == 1.0


def test_proposer_isolation_verifier_passes_clean_and_blocks_all_4_violations() -> None:
    with tempfile.TemporaryDirectory(prefix="m2_v13_iso_test_") as td:
        tmp_path = Path(td)
        prompt_txt = build_pure_zero_hint_prompt(
            M_0_FAIR_CODE,
            {"fitness": 50.0, "hidden_exact_acc": 50.0, "public_pass_acc": 60.0, "overfit_gap": 10.0, "per_task_anon": []},
            [],
            1,
            6,
        )
        p_file = tmp_path / "outer_prompt_step_1.txt"
        p_file.write_text(prompt_txt, encoding="utf-8")

        envelope = (
            "The following is a <SYSTEM_MESSAGE>\n\n"
            f"<SYSTEM_MESSAGE>\n[Message] timestamp=2026-12-15T00:00:00Z sender=abc priority=HIGH content={prompt_txt}\n</SYSTEM_MESSAGE>"
        )
        reply = f"```python\n{M_0_FAIR_CODE}\n```"

        # 1. Clean transcript PASS
        t_clean = tmp_path / "transcript_full.jsonl"
        t_clean.write_text(
            json.dumps({"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": envelope}) + "\n"
            + json.dumps({"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "response": reply, "tool_calls": []}) + "\n",
            encoding="utf-8",
        )
        cand_out = tmp_path / "cand_step_1.py"
        v_ok = verify_proposer_transcript(t_clean, p_file, write_extracted_to=cand_out)
        assert v_ok["ok"], v_ok
        v_ok2 = verify_proposer_transcript(t_clean, p_file, candidate_code_path=cand_out)
        assert v_ok2["ok"], v_ok2

        # 2. Violation: tool_call_count > 0
        t_tool = tmp_path / "t_tool.jsonl"
        t_tool.write_text(
            json.dumps({"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": envelope}) + "\n"
            + json.dumps({"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "response": reply, "tool_calls": [{"name": "read_file"}]}) + "\n",
            encoding="utf-8",
        )
        v_t = verify_proposer_transcript(t_tool, p_file)
        assert not v_t["ok"] and v_t["tool_call_count"] == 1

        # 3. Violation: prompt tampered by 1 byte
        p_tampered = tmp_path / "p_tampered.txt"
        p_tampered.write_text(prompt_txt + "\n# extra hint", encoding="utf-8")
        v_p = verify_proposer_transcript(t_clean, p_tampered)
        assert not v_p["ok"] and not v_p["prompt_match"]

        # 4. Violation: parent manual edit on candidate file
        cand_out.write_text(cand_out.read_text(encoding="utf-8") + "\n# parent edit\n", encoding="utf-8")
        v_e = verify_proposer_transcript(t_clean, p_file, candidate_code_path=cand_out)
        assert not v_e["ok"] and not v_e["candidate_match"]

        # 5. Violation: contamination comment inside proposer reply
        bad_reply = f"```python\n{M_0_FAIR_CODE}\n# M2-v11 13.33pt\n```"
        t_contam = tmp_path / "t_contam.jsonl"
        t_contam.write_text(
            json.dumps({"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": envelope}) + "\n"
            + json.dumps({"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "response": bad_reply, "tool_calls": []}) + "\n",
            encoding="utf-8",
        )
        v_c = verify_proposer_transcript(t_contam, p_file)
        assert not v_c["ok"] and not v_c["ast_audit_ok"]

        # 6. Violation: 2nd-turn additional input message (hint injection bypass attempt)
        t_multi = tmp_path / "t_multi.jsonl"
        t_multi.write_text(
            json.dumps({"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": envelope}) + "\n"
            + json.dumps({"step_index": 1, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": "secret extra hint"}) + "\n"
            + json.dumps({"step_index": 2, "source": "MODEL", "type": "PLANNER_RESPONSE", "response": reply, "tool_calls": []}) + "\n",
            encoding="utf-8",
        )
        v_m = verify_proposer_transcript(t_multi, p_file)
        assert not v_m["ok"] and any("multiple_input_messages" in e for e in v_m["errors"])


def test_anti_wrapper_gate_rejects_prompt_only_tweak_and_accepts_sandbox_graph() -> None:
    prompt_only_code = M_0_FAIR_CODE.replace("Write a clean, correct, efficient", "Carefully write a fast, bug-free")
    dummy_m = {"hidden_exact_acc": 50.0, "total_llm_calls": 80, "total_sandbox_run": 0, "pct_tasks_using_meta_state": 0.0, "final_meta_state_bytes": 20, "per_task_anon": []}
    res_wrap = evaluate_anti_wrapper_substance(M_0_FAIR_CODE, prompt_only_code, dummy_m, dummy_m, dummy_m)
    assert res_wrap["passed"] is False
    assert res_wrap["non_string_ast_changed"] is False

    graph_code = M_0_FAIR_CODE.replace(
        "if ev.get(\"ast_ok\") and float(ev.get(\"pass_rate\", 0.0)) >= 100.0",
        "sr_chk = tools.sandbox_run(cand_code, 'print(1)', '')\n        if sr_chk.get('ok') and ev.get(\"ast_ok\") and float(ev.get(\"pass_rate\", 0.0)) >= 100.0",
    )
    mb_active = {**dummy_m, "hidden_exact_acc": 62.5, "total_sandbox_run": 18}
    res_ok = evaluate_anti_wrapper_substance(M_0_FAIR_CODE, graph_code, mb_active, dummy_m, mb_active)
    assert res_ok["passed"] is True
    assert res_ok["srun_diff_behavior"] is True


def test_real_dataset_spec_prompt_wiring_and_outer_prompt_budget_schema() -> None:
    smoke_tasks = load_v13_splits("smoke")
    assert len(smoke_tasks) == 4
    assert "spec_prompt" in smoke_tasks[0] and smoke_tasks[0]["spec_prompt"].strip()
    seen_prompts: list[str] = []

    def mock_llm(prompt: str, *, temperature: float = 0.0, stop_fence: bool = False, seed: int = 0) -> dict:
        seen_prompts.append(prompt)
        return {"ok": True, "text": "```python\nclass Solution:\n    pass\n```", "error": "", "prompt_truncated": False}

    res = run_pure_task_stream([smoke_tasks[0]], M_0_FAIR_CODE, mock_llm, budget_llm=1, budget_eval=2)
    assert res["total_rpc_errors"] == 0
    assert seen_prompts and smoke_tasks[0]["spec_prompt"][:40] in seen_prompts[0]
    outer_p = build_pure_zero_hint_prompt(M_0_FAIR_CODE, res, [], 1, 6)
    assert "budget_left: {'llm': int, 'eval': int}" in outer_p


def test_stateless_ablation_physically_clears_module_globals_between_tasks() -> None:
    task = _dummy_mbpp_task()
    global_leak_meta = r'''
_GLOBAL_MEM = []

def init_meta_state(meta_cfg: dict) -> dict:
    return {}

def solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict:
    _GLOBAL_MEM.append(1)
    # Fail on 1st call, pass only if module global leaked across tasks
    code = (
        "def hyp_len(a, b):\n    return int(math.isqrt(a*a + b*b))\n"
        if len(_GLOBAL_MEM) > 1
        else "def hyp_len(a, b):\n    return 0\n"
    )
    return {
        "code": code,
        "prelude_extra": "",
        "meta_state": {},
        "trace_summary": {"strategy_tag": "global_test", "used_sandbox_run": False, "used_meta_state": False, "n_candidates_tried": 1},
    }
'''
    res_stateful = run_pure_task_stream(
        [task, task], global_leak_meta, lambda *a, **k: {"ok": True, "text": "", "error": "", "prompt_truncated": False},
        budget_llm=1, budget_eval=2, stateless=False,
    )
    assert res_stateful["n_solved"] == 1  # Task 2 saw leaked _GLOBAL_MEM

    res_stateless = run_pure_task_stream(
        [task, task], global_leak_meta, lambda *a, **k: {"ok": True, "text": "", "error": "", "prompt_truncated": False},
        budget_llm=1, budget_eval=2, stateless=True,
    )
    assert res_stateless["n_solved"] == 0  # Worker restarted: module global physically cleared



