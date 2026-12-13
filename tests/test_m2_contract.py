"""Lightweight CPU contract tests for M2 DomainAdapter ABI and Win32 sandbox."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import pytest

from m2_hyper_rsi.domain_adapter import (
    DomainAdapter,
    build_history_entry,
    sanitize_snapshot,
    validate_eval_report,
    validate_finite,
)
from m2_hyper_rsi.hyper_loop import (
    HyperLoopConfig,
    compute_ast_edit_summary,
    run_hyper_loop,
)
from m2_hyper_rsi.m2_sandbox import (
    MAX_META_AGENT_LINES,
    META_V0_GREEDY_CODE,
    MetaAgentJobSession,
    audit_meta_agent_ast,
)
from m2_hyper_rsi.m3_partner_adapter import (
    M3PartnerAdapter,
    load_meta_agent_zero_byte,
)
from m2_hyper_rsi.meta_evolver import (
    MetaEvolverConfig,
    compute_mdl_penalty,
    evaluate_meta_agent_multiscale,
    evolve_meta_agent,
)
from m2_hyper_rsi.m2_live_benchmark import (
    ALLOWED_GEMINI_MODEL,
    DuelConfig,
    check_sweet_spot,
    exact_sign_flip_pvalue,
    make_gemini_proposer,
    run_symmetric_duel,
)
from m2_hyper_rsi.ood_benchmark_adapter import ProgramSynthesisOODAdapter


class _DummyAdapter(DomainAdapter):
    def domain_contract(self) -> dict[str, Any]:
        return {
            "interface": "solve(x) -> float",
            "objective": "maximize mean score",
            "max_steps": 3,
        }

    def initial_candidate(self) -> str:
        return "def solve(x):\n    return float(x)\n"

    def evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        bonus = 1.0 if "return" in candidate_code else 0.0
        step_factor = float(budget_state.get("step", 0)) * 0.1
        t1 = 10.0 + bonus + step_factor
        t2 = 20.0 + bonus
        return {
            "score": (t1 + t2) / 2.0,
            "mean_score": (t1 + t2) / 2.0,
            "per_task_scores": {"task_a": t1, "task_b": t2},
            "crash_count": 0,
            "timeout_count": 0,
            "ast_stmts": len(candidate_code.splitlines()),
        }

    def build_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return archive[-2:]


def test_validate_finite_accepts_clean_and_rejects_invalid() -> None:
    validate_finite({"ok": True, "n": 3, "x": 1.5, "arr": [None, "a", 0.0]})

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            validate_finite({"metric": bad})

    with pytest.raises(ValueError):
        validate_finite({"nested": [1.0, {"bad": math.nan}]})

    with pytest.raises(ValueError):
        validate_finite({1: "non_string_key"})  # type: ignore[dict-item]

    with pytest.raises(ValueError):
        validate_finite({"unsupported": {1, 2, 3}})


def test_snapshot_and_eval_report_isolation() -> None:
    original = {"a": [1, 2, {"k": 3.0}]}
    copied = sanitize_snapshot(original)
    original["a"][2]["k"] = 999.0
    assert copied["a"][2]["k"] == 3.0

    raw_report = {
        "score": 15.0,
        "per_task_scores": {"t1": 10.0, "t2": 20.0},
        "crash_count": 0,
        "timeout_count": 1,
        "extra": {"tags": ["ok"]},
    }
    validated = validate_eval_report(raw_report)
    raw_report["per_task_scores"]["t1"] = -999.0
    raw_report["extra"]["tags"].append("mutated")
    assert validated["per_task_scores"]["t1"] == 10.0
    assert validated["extra"]["tags"] == ["ok"]

    bad_bool_counter = dict(raw_report, crash_count=True)
    with pytest.raises(ValueError):
        validate_eval_report(bad_bool_counter)


def test_build_history_entry_parent_relative_deltas() -> None:
    parent_eval = {
        "score": 12.0,
        "per_task_scores": {"t1": 10.0, "t2": 14.0},
        "crash_count": 0,
        "timeout_count": 0,
    }
    cand_eval = {
        "score": 15.5,
        "per_task_scores": {"t1": 11.5, "t2": 19.5},
        "crash_count": 0,
        "timeout_count": 0,
    }
    edit_summary = {"changed_funcs": ["solve"], "delta_lines": 2}
    entry = build_history_entry(
        step=1,
        parent_eval=parent_eval,
        cand_eval=cand_eval,
        edit_summary=edit_summary,
        promoted=True,
        parent_id="p0",
        candidate_id="c1",
    )
    edit_summary["changed_funcs"].append("mutated")

    assert entry["score_delta"] == pytest.approx(3.5)
    assert entry["per_task_deltas"] == {"t1": pytest.approx(1.5), "t2": pytest.approx(5.5)}
    assert entry["edit_summary"]["changed_funcs"] == ["solve"]
    assert entry["promoted"] is True


def test_ast_audit_rejects_over_600_lines_and_allows_m0() -> None:
    ok_m0, errs_m0 = audit_meta_agent_ast(META_V0_GREEDY_CODE)
    assert ok_m0, f"M0 should pass AST audit: {errs_m0}"

    padding = "\n".join("# pad" for _ in range(MAX_META_AGENT_LINES + 10))
    bloated = META_V0_GREEDY_CODE + "\n" + padding
    ok_bloated, errs_bloated = audit_meta_agent_ast(bloated)
    assert not ok_bloated
    assert any("line_count" in err for err in errs_bloated)


def test_sandbox_4func_abi_and_idempotent_close() -> None:
    adapter = _DummyAdapter()
    contract = adapter.safe_domain_contract()
    parent_code = adapter.initial_candidate()
    budget = {"step": 1, "max_steps": 3}
    parent_eval = adapter.safe_evaluate(parent_code, budget)
    cand_eval = adapter.safe_evaluate(parent_code + "\n# minor", {"step": 2, "max_steps": 3})
    hist_entry = build_history_entry(
        step=1,
        parent_eval=parent_eval,
        cand_eval=cand_eval,
        edit_summary={"delta_lines": 1},
        promoted=False,
    )
    archive = [{"id": "p0", "eval": parent_eval}]
    stones = adapter.safe_stepping_stones(archive)

    for _ in range(2):
        session = MetaAgentJobSession(META_V0_GREEDY_CODE, startup_timeout_sec=5.0)
        session.start()
        try:
            r_diag = session.rpc("diagnose", {"history": [hist_entry], "eval_report": parent_eval})
            assert r_diag.get("ok") is True
            assert isinstance(r_diag.get("result"), dict)

            r_lin = session.rpc("select_lineage", {"archive": archive, "history": [hist_entry]})
            assert r_lin.get("ok") is True
            assert r_lin["result"]["parent_id"] == "p0"

            r_prop = session.rpc(
                "build_proposal_spec",
                {
                    "parent_code": parent_code,
                    "diag": r_diag["result"],
                    "stepping_stones": stones,
                    "domain_contract": json.dumps(contract),
                    "budget_state": budget,
                },
            )
            assert r_prop.get("ok") is True
            assert isinstance(r_prop.get("result"), str) and len(r_prop["result"]) > 0

            r_prom = session.rpc(
                "decide_promotion",
                {
                    "parent_eval": parent_eval,
                    "cand_eval": cand_eval,
                    "archive": archive,
                    "budget_state": budget,
                },
            )
            assert r_prom.get("ok") is True
            assert isinstance(r_prom["result"].get("promote"), bool)
        finally:
            session.close()
            # Idempotent second close must not raise
            session.close()
            after_close = session.rpc("diagnose", {"history": [], "eval_report": parent_eval})
            assert after_close.get("ok") is False


class _ScoringAdapter(DomainAdapter):
    """Deterministic adapter scoring candidate code by integer marker `BONUS = N`."""

    def domain_contract(self) -> dict[str, Any]:
        return {"interface": "BONUS = <int>", "objective": "maximize score"}

    def initial_candidate(self) -> str:
        return "BONUS = 0\ndef solve(x):\n    return x + BONUS\n"

    def evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        bonus = 0.0
        for line in candidate_code.splitlines():
            if line.strip().startswith("BONUS ="):
                bonus = float(line.split("=", 1)[1].strip())
                break
        crash = 1 if "CRASH_FLAG" in candidate_code else 0
        timeout = 1 if "TIMEOUT_FLAG" in candidate_code else 0
        t1 = 10.0 + bonus
        t2 = 20.0 + bonus
        return {
            "score": (t1 + t2) / 2.0,
            "mean_score": (t1 + t2) / 2.0,
            "per_task_scores": {"task_a": t1, "task_b": t2},
            "crash_count": crash,
            "timeout_count": timeout,
        }

    def build_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [item for item in archive if item.get("is_stepping_stone")]


_STONE_AND_PARENT_CHECK_META = r'''
def diagnose(history, eval_report):
    return {"mean_score": eval_report.get("mean_score", 0.0)}


def select_lineage(archive, history):
    stones = [a for a in archive if a.get("is_stepping_stone")]
    if stones:
        return {"parent_id": stones[-1]["id"], "stepping_stone_ids": [stones[-1]["id"]]}
    return {"parent_id": archive[-1]["id"], "stepping_stone_ids": []}


def build_proposal_spec(parent_code, diag, stepping_stones, domain_contract, budget_state):
    return f"step={budget_state.get('step')} parent_len={len(parent_code)}"


def decide_promotion(parent_eval, cand_eval, archive, budget_state):
    p = float(parent_eval.get("score", 0.0))
    c = float(cand_eval.get("score", 0.0))
    step = int(budget_state.get("step", 0))
    if step == 1:
        return {"promote": False, "archive_stone": True, "reason": f"stone:p={p:.1f}"}
    if c > p:
        return {"promote": True, "archive_stone": False, "reason": f"improved_over_selected_parent:p={p:.1f},c={c:.1f}"}
    return {"promote": False, "archive_stone": False, "reason": f"no_gain:p={p:.1f},c={c:.1f}"}
'''


def test_compute_ast_edit_summary_real_diff() -> None:
    p = "def solve(x):\n    return x\n"
    c = "def helper(x):\n    return x + 1\ndef solve(x):\n    return helper(x)\n"
    diff = compute_ast_edit_summary(p, c)
    assert diff["syntax_valid"] is True
    assert diff["added_funcs"] == ["helper"]
    assert diff["changed_funcs"] == ["solve"]
    assert diff["removed_funcs"] == []
    assert diff["delta_lines"] == 2
    assert diff["delta_ast_stmts"] > 0


def test_hyper_loop_promotion_regression_guard_and_resume() -> None:
    adapter = _ScoringAdapter()
    with tempfile.TemporaryDirectory(prefix="m2_hyper_test_") as tdir:
        ckpt = Path(tdir) / "hyper_ckpt.json"

        replies = {
            1: "```python\nBONUS = 5\ndef solve(x):\n    return x + BONUS + 0\n```",
            2: "```python\nBONUS = 99\nCRASH_FLAG = True\ndef solve(x):\n    return x + BONUS\n```",
            3: "```python\nBONUS = 100\nTIMEOUT_FLAG = True\ndef solve(x):\n    return x + BONUS\n```",
            4: "```python\nBONUS = 10\ndef solve(x):\n    return x + BONUS + 1\n```",
        }

        def proposer(prompt: str, step: int) -> str:
            assert isinstance(prompt, str) and len(prompt) > 0
            return replies[step]

        res1 = run_hyper_loop(
            adapter=adapter,
            meta_agent_code=META_V0_GREEDY_CODE,
            proposer=proposer,
            config=HyperLoopConfig(
                max_steps=3,
                max_proposer_calls=4,
                checkpoint_path=str(ckpt),
            ),
        )
        # Step 1 promoted (score 20.0), Step 2 rejected (crash), Step 3 rejected (timeout)
        assert res1["champion_id"] == "cand_s1"
        assert res1["champion_score"] == pytest.approx(20.0)
        assert res1["cum_calls"] == 3
        assert len(res1["emitted_prompts"]) == 3
        assert res1["history"][0]["edit_summary"]["syntax_valid"] is True
        assert res1["history"][0]["edit_summary"]["changed_funcs"] == ["solve"]
        assert res1["history"][1]["promoted"] is False
        assert res1["history"][1]["meta"]["hard_safe"] is False
        assert res1["history"][2]["promoted"] is False
        assert res1["history"][2]["meta"]["hard_safe"] is False
        assert res1["history"][2]["timeout_count"] == 1

        # Resume from checkpoint for step 4
        res2 = run_hyper_loop(
            adapter=adapter,
            meta_agent_code=META_V0_GREEDY_CODE,
            proposer=proposer,
            config=HyperLoopConfig(
                max_steps=4,
                max_proposer_calls=4,
                checkpoint_path=str(ckpt),
            ),
        )
        assert res2["completed_steps"] == 4
        assert res2["cum_calls"] == 4
        assert len(res2["emitted_prompts"]) == 4
        assert res2["champion_id"] == "cand_s4"
        assert res2["champion_score"] == pytest.approx(25.0)
        assert res2["history"][3]["edit_summary"]["changed_funcs"] == ["solve"]


def test_hyper_loop_selected_parent_eval_consistency() -> None:
    """When a stepping stone is selected as parent, decide_promotion must compare against that stone."""
    adapter = _ScoringAdapter()

    # Initial cand_0 has BONUS=0 (score=15.0).
    # Step 1 produces BONUS=-2 (score=13.0) archived as stepping stone cand_s1.
    # Step 2 selects cand_s1 (score=13.0) as parent and produces BONUS=-1 (score=14.0).
    # Because 14.0 > 13.0 (selected parent) even though 14.0 < 15.0 (champion),
    # decide_promotion receives parent_eval.score == 13.0 and promotes it.
    replies = {
        1: "```python\nBONUS = -2\ndef solve(x):\n    return x + BONUS\n```",
        2: "```python\nBONUS = -1\ndef solve(x):\n    return x + BONUS\n```",
    }

    res = run_hyper_loop(
        adapter=adapter,
        meta_agent_code=_STONE_AND_PARENT_CHECK_META,
        proposer=lambda _prompt, step: replies[step],
        config=HyperLoopConfig(max_steps=2, max_proposer_calls=2),
    )
    assert res["history"][0]["meta"]["archived_stone"] is True
    assert res["history"][1]["parent_id"] == "cand_s1"
    assert res["history"][1]["parent_score"] == pytest.approx(13.0)
    assert res["history"][1]["score_delta"] == pytest.approx(1.0)
    assert "p=13.0" in res["history"][1]["meta"]["decision_reason"]
    assert res["history"][1]["promoted"] is True


def test_hyper_loop_circuit_breaker_and_budget_lock() -> None:
    adapter = _ScoringAdapter()
    call_count = 0

    def bad_syntax_proposer(_prompt: str, _step: int) -> str:
        nonlocal call_count
        call_count += 1
        return "```python\ndef broken(:\n```"

    res = run_hyper_loop(
        adapter=adapter,
        meta_agent_code=META_V0_GREEDY_CODE,
        proposer=bad_syntax_proposer,
        config=HyperLoopConfig(
            max_steps=5,
            max_proposer_calls=5,
            max_consecutive_failures=2,
        ),
    )
    assert res["stop_reason"] == "circuit_breaker_tripped"
    assert call_count == 2
    assert res["cum_calls"] == 2
    assert len(res["emitted_prompts"]) == 2

    # Explicit budget lock: max_proposer_calls < max_steps + resume at budget cap
    budget_calls = 0

    def improving_proposer(_prompt: str, step: int) -> str:
        nonlocal budget_calls
        budget_calls += 1
        return f"```python\nBONUS = {step * 5}\ndef solve(x):\n    return x + BONUS + {step}\n```"

    with tempfile.TemporaryDirectory(prefix="m2_budget_test_") as tdir:
        ckpt = Path(tdir) / "budget_ckpt.json"
        res_budget = run_hyper_loop(
            adapter=adapter,
            meta_agent_code=META_V0_GREEDY_CODE,
            proposer=improving_proposer,
            config=HyperLoopConfig(
                max_steps=5,
                max_proposer_calls=2,
                max_consecutive_failures=5,
                checkpoint_path=str(ckpt),
            ),
        )
        assert res_budget["stop_reason"] == "budget_exhausted"
        assert budget_calls == 2
        assert res_budget["cum_calls"] == 2
        assert len(res_budget["emitted_prompts"]) == 2

        # Resuming with same budget cap must immediately stop without calling proposer again
        res_resumed = run_hyper_loop(
            adapter=adapter,
            meta_agent_code=META_V0_GREEDY_CODE,
            proposer=improving_proposer,
            config=HyperLoopConfig(
                max_steps=5,
                max_proposer_calls=2,
                max_consecutive_failures=5,
                checkpoint_path=str(ckpt),
            ),
        )
        assert res_resumed["stop_reason"] == "budget_exhausted"
        assert budget_calls == 2
        assert res_resumed["cum_calls"] == 2


def test_m3_partner_adapter_zero_byte_import_and_loop() -> None:
    with tempfile.TemporaryDirectory(prefix="m2_m3_bridge_") as tdir:
        meta_path = Path(tdir) / "meta_v0.py"
        raw_bytes = META_V0_GREEDY_CODE.encode("utf-8")
        meta_path.write_bytes(raw_bytes)
        expected_sha = hashlib.sha256(raw_bytes).hexdigest()

        loaded_code = load_meta_agent_zero_byte(meta_path, expected_sha256=expected_sha)
        assert loaded_code == META_V0_GREEDY_CODE

        # Wrong SHA-256 must fail
        with pytest.raises(ValueError):
            load_meta_agent_zero_byte(meta_path, expected_sha256="0" * 64)

        # Over-600-line meta_agent file must be rejected by AST constitution
        bloated_path = Path(tdir) / "bloated_meta.py"
        bloated_path.write_text(
            META_V0_GREEDY_CODE + "\n" + "\n".join("# pad" for _ in range(MAX_META_AGENT_LINES + 5)),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_meta_agent_zero_byte(bloated_path)

        def partner_eval(candidate_code: str, _budget: dict[str, Any]) -> dict[str, Any]:
            if "RAISE_ERR" in candidate_code:
                raise RuntimeError("simulated_partner_crash")
            pref = 80.0 if "ALIGN_V2" in candidate_code else 60.0
            hard = 100.0
            soft = 70.0
            comp = (pref + hard + soft) / 3.0
            return {
                "score": comp,
                "per_task_scores": {
                    "preference_alignment": pref,
                    "hard_constraint_pass": hard,
                    "soft_constraint_pass": soft,
                },
                "crash_count": 0,
                "timeout_count": 0,
            }

        adapter = M3PartnerAdapter(
            initial_policy_code="def respond(u):\n    return u\n",
            evaluator_fn=partner_eval,
        )

        replies = {
            1: "```python\nALIGN_V2 = True\ndef respond(u):\n    return u.strip()\n```",
            2: "```python\nRAISE_ERR = True\ndef respond(u):\n    return u\n```",
        }
        res = run_hyper_loop(
            adapter=adapter,
            meta_agent_code=loaded_code,
            proposer=lambda _prompt, step: replies[step],
            config=HyperLoopConfig(max_steps=2, max_proposer_calls=2),
        )
        assert res["champion_id"] == "cand_s1"
        assert res["champion_score"] == pytest.approx((80.0 + 100.0 + 70.0) / 3.0)
        assert res["history"][0]["promoted"] is True
        assert res["history"][1]["promoted"] is False
        assert res["history"][1]["crash_count"] == 1
        assert res["history"][1]["meta"]["hard_safe"] is False


_COMPACT_IMPROVED_META = r'''"""Concise multi-scale meta_agent (< 120 lines) for contract verification."""


def diagnose(history, eval_report):
    bad_funcs = []
    worst_tasks = []
    for rec in history[-3:]:
        if not rec.get("promoted", False):
            es = rec.get("edit_summary") or {}
            for fn in es.get("changed_funcs") or []:
                if fn not in bad_funcs:
                    bad_funcs.append(fn)
            for tid, d in (rec.get("per_task_deltas") or {}).items():
                if float(d) < -5.0 and tid not in worst_tasks:
                    worst_tasks.append(tid)
    return {
        "mean_score": float(eval_report.get("mean_score", eval_report.get("score", 0.0))),
        "avoid_funcs": bad_funcs,
        "regressed_tasks": worst_tasks,
    }


def select_lineage(archive, history):
    stones = [a for a in archive if a.get("is_stepping_stone")]
    best = max(archive, key=lambda x: float((x.get("eval") or {}).get("mean_score", -1e9)))
    stone_ids = [s["id"] for s in stones[-2:]]
    if len(history) >= 2 and all(not h.get("promoted", False) for h in history[-2:]) and stones:
        return {"parent_id": stones[-1]["id"], "stepping_stone_ids": stone_ids}
    return {"parent_id": str(best.get("id", "")), "stepping_stone_ids": stone_ids}


def build_proposal_spec(parent_code, diag, stepping_stones, domain_contract, budget_state):
    avoid = ", ".join(diag.get("avoid_funcs") or [])
    reg = ", ".join(diag.get("regressed_tasks") or [])
    lines = [
        "Improve candidate code.",
        f"Contract: {domain_contract}",
        f"Step: {budget_state.get('step')} / {budget_state.get('max_steps')}",
    ]
    if avoid or reg:
        lines.append(f"MANDATORY PIVOT: avoid repeating edits to [{avoid}] that regressed [{reg}].")
    lines.append(parent_code)
    return "\n".join(lines)


def decide_promotion(parent_eval, cand_eval, archive, budget_state):
    p_mean = float(parent_eval.get("mean_score", parent_eval.get("score", -1e9)))
    c_mean = float(cand_eval.get("mean_score", cand_eval.get("score", -1e9)))
    p_stmts = max(1, int(parent_eval.get("ast_stmts", 1)))
    c_stmts = int(cand_eval.get("ast_stmts", p_stmts))
    rel_growth = float(c_stmts - p_stmts) / float(p_stmts)
    delta = c_mean - p_mean

    if rel_growth > 0.8 and delta < 5.0:
        return {"promote": False, "archive_stone": False, "reason": "relative_bloat"}
    if delta >= 1.0:
        return {"promote": True, "archive_stone": False, "reason": "mean_gain_ok"}

    p_tasks = parent_eval.get("per_task_scores") or {}
    c_tasks = cand_eval.get("per_task_scores") or {}
    max_task_gain = max(
        (float(c_tasks[k]) - float(p_tasks[k]) for k in p_tasks if k in c_tasks),
        default=0.0,
    )
    if max_task_gain >= 10.0 and delta >= -2.0:
        return {"promote": False, "archive_stone": True, "reason": "specialist_stone"}
    return {"promote": False, "archive_stone": False, "reason": "insufficient_gain"}
'''


def test_edit_summary_relative_ratios_and_mdl_penalty() -> None:
    p = "def solve(x):\n    return x\n"
    c = "def helper(x):\n    return x + 1\ndef solve(x):\n    return helper(x)\n"
    diff = compute_ast_edit_summary(p, c)
    assert diff["parent_lines"] == 2
    assert diff["delta_lines_ratio"] == pytest.approx(1.0)
    assert diff["parent_ast_stmts"] > 0
    assert diff["delta_stmts_ratio"] > 0.0

    cfg = MetaEvolverConfig(soft_line_limit=400, soft_stmt_limit=260)
    assert compute_mdl_penalty(300, 200, cfg) == pytest.approx(0.0)
    assert compute_mdl_penalty(400, 260, cfg) == pytest.approx(0.0)
    p500 = compute_mdl_penalty(500, 260, cfg)
    p600 = compute_mdl_penalty(600, 260, cfg)
    assert 0.0 < p500 < p600

    # Statement penalty branch (ast_stmts > soft_stmt_limit) and concise preference
    p_stmt_low = compute_mdl_penalty(400, 300, cfg)
    p_stmt_high = compute_mdl_penalty(400, 520, cfg)
    assert 0.0 < p_stmt_low < p_stmt_high

    # Non-finite float config parameters must be rejected
    for kwargs in (
        {"line_penalty_weight": float("nan")},
        {"stmt_penalty_weight": float("inf")},
        {"min_fitness_gain": float("-inf")},
        {"rpc_timeout_sec": float("nan")},
        {"startup_timeout_sec": float("inf")},
    ):
        with pytest.raises(ValueError):
            MetaEvolverConfig(**kwargs)


def test_meta_evolver_600_line_constitution_and_multiscale_evolution() -> None:
    m0_eval = evaluate_meta_agent_multiscale(META_V0_GREEDY_CODE)
    assert m0_eval["constitutional_pass"] is True
    assert not m0_eval["rpc_errors"]
    assert 0.0 <= m0_eval["fitness"] <= 1.0

    bloated = META_V0_GREEDY_CODE + "\n" + "\n".join("# pad" for _ in range(MAX_META_AGENT_LINES + 5))
    bloated_eval = evaluate_meta_agent_multiscale(bloated)
    assert bloated_eval["constitutional_pass"] is False
    assert bloated_eval["fitness"] == pytest.approx(0.0)

    # AST-valid candidate that crashes at top-level import (ZeroDivisionError)
    crash_on_import = META_V0_GREEDY_CODE + "\nX = 1 / 0\n"

    with tempfile.TemporaryDirectory(prefix="m2_evolver_test_") as tdir:
        ckpt = Path(tdir) / "meta_evolver_ckpt.json"
        call_steps: list[int] = []
        replies = {
            1: f"```python\n{bloated}\n```",
            2: f"```python\n{crash_on_import}\n```",
            3: f"```python\n{_COMPACT_IMPROVED_META}\n```",
        }

        def proposer(_prompt: str, step: int) -> str:
            call_steps.append(step)
            return replies[step]

        # Run steps 1-2 first (bloated + top-level import crash) -> must survive without raising
        res1 = evolve_meta_agent(
            proposer=proposer,
            seed_meta_code=META_V0_GREEDY_CODE,
            config=MetaEvolverConfig(
                max_steps=2,
                max_proposer_calls=3,
                checkpoint_path=str(ckpt),
            ),
        )
        assert res1["cum_calls"] == 2
        assert len(res1["emitted_prompts"]) == 2
        assert res1["history"][0]["constitutional_pass"] is False
        assert res1["history"][0]["promoted"] is False
        assert res1["history"][1]["constitutional_pass"] is True
        assert res1["history"][1]["promoted"] is False
        assert len(res1["history"][1]["rpc_errors"]) > 0

        # Resume from checkpoint for step 3 (budget cap = 3, max_steps = 5 -> budget_exhausted)
        res2 = evolve_meta_agent(
            proposer=proposer,
            seed_meta_code=META_V0_GREEDY_CODE,
            config=MetaEvolverConfig(
                max_steps=5,
                max_proposer_calls=3,
                checkpoint_path=str(ckpt),
            ),
        )
        assert call_steps == [1, 2, 3]
        assert res2["stop_reason"] == "budget_exhausted"
        assert res2["cum_calls"] == 3
        assert len(res2["emitted_prompts"]) == 3
        assert res2["history"][2]["constitutional_pass"] is True
        assert res2["history"][2]["promoted"] is True
        assert res2["best_eval"]["fitness"] > m0_eval["fitness"]
        assert res2["best_eval"]["line_count"] <= MAX_META_AGENT_LINES
        assert res2["best_eval"]["scale_invariance_score"] == pytest.approx(1.0)
        assert res2["best_eval"]["causal_pivot_score"] == pytest.approx(1.0)
        assert res2["best_eval"]["stepping_stone_score"] == pytest.approx(1.0)

        # Shorter compact candidate strictly outranks padded functionally-identical candidate via MDL
        padded_improved = _COMPACT_IMPROVED_META + "\n" + "\n".join("# comment" for _ in range(450))
        eval_compact = evaluate_meta_agent_multiscale(_COMPACT_IMPROVED_META)
        eval_padded = evaluate_meta_agent_multiscale(padded_improved)
        assert eval_padded["constitutional_pass"] is True
        assert eval_compact["raw_score"] == pytest.approx(eval_padded["raw_score"])
        assert eval_compact["fitness"] > eval_padded["fitness"]


def test_exact_sign_flip_and_sweet_spot_and_sealed_guard() -> None:
    # Exact 2^10 two-sided p-value for 10 strictly positive paired improvements = 2 / 1024
    base_scores = {f"t{i}": 10.0 for i in range(10)}
    evol_scores = {f"t{i}": 25.0 for i in range(10)}
    stats = exact_sign_flip_pvalue(base_scores, evol_scores)
    assert stats["method"] == "exact"
    assert stats["n_tasks"] == 10
    assert stats["mean_delta"] == pytest.approx(15.0)
    assert stats["p_value"] == pytest.approx(2.0 / 1024.0)

    # Zero-difference tie must yield p_value == 1.0
    tie_stats = exact_sign_flip_pvalue(base_scores, base_scores)
    assert tie_stats["p_value"] == pytest.approx(1.0)

    # Non-allowed Gemini model must be rejected (G-M2-1)
    assert make_gemini_proposer(model=ALLOWED_GEMINI_MODEL) is not None
    with pytest.raises(ValueError):
        make_gemini_proposer(model="other-model")

    # Sealed / holdout filename must be refused unless allow_sealed_eval=True
    with tempfile.TemporaryDirectory(prefix="m2_sealed_guard_") as tdir:
        sealed_path = Path(tdir) / "holdout_sealed.json"
        sealed_path.write_text(
            json.dumps([{"id": "t1", "pairs": [{"input": 1, "output": 2}]}]),
            encoding="utf-8",
        )
        with pytest.raises(PermissionError):
            ProgramSynthesisOODAdapter.from_json_file(sealed_path)
        adapter_ok = ProgramSynthesisOODAdapter.from_json_file(sealed_path, allow_sealed_eval=True)
        assert adapter_ok.domain_contract()["n_tasks"] == 1

    # Sweet spot rejects ceiling-saturated initial candidate
    saturated_adapter = ProgramSynthesisOODAdapter(
        tasks=[{"id": "id_task", "pairs": [{"input": 1, "output": 1}]}],
        initial_code="def solve(inp):\n    return inp\n",
    )
    sweet_sat = check_sweet_spot(saturated_adapter, DuelConfig(ceiling_score=95.0, min_headroom=5.0))
    assert sweet_sat["ok"] is False
    assert "insufficient_headroom" in sweet_sat["reason"]


def test_symmetric_duel_offline_4step_and_gm2_3_gate() -> None:
    # Inline-only dummy tasks (zero contact with any frozen hold-out file)
    tasks = [
        {"id": f"t{i}", "pairs": [{"input": i, "output": i + 2}, {"input": i + 10, "output": i + 12}]}
        for i in range(1, 9)
    ]
    adapter = ProgramSynthesisOODAdapter(
        tasks=tasks,
        initial_code="def solve(inp):\n    return inp\n",
        eval_timeout_sec=3.0,
    )
    sweet = check_sweet_spot(adapter, DuelConfig(steps_per_arm=4))
    assert sweet["ok"] is True
    assert sweet["initial_score"] == pytest.approx(0.0)

    # Proposer responds to pivot instruction emitted by _COMPACT_IMPROVED_META after failed steps,
    # while M_0 never emits pivot and keeps repeating a broken edit.
    def deterministic_proposer(prompt: str, step: int) -> str:
        if "MANDATORY PIVOT" in prompt:
            return "```python\ndef solve(inp):\n    return inp + 2\n```"
        return f"```python\ndef solve(inp):\n    return inp + {step * 0}\n```"

    with tempfile.TemporaryDirectory(prefix="m2_duel_test_") as tdir:
        report = run_symmetric_duel(
            adapter=adapter,
            baseline_meta_code=META_V0_GREEDY_CODE,
            evolved_meta_code=_COMPACT_IMPROVED_META,
            proposer=deterministic_proposer,
            config=DuelConfig(steps_per_arm=4, output_dir=tdir),
        )
        assert (Path(tdir) / "duel_report.json").exists()
        assert report["baseline"]["cum_calls"] == 4
        assert report["evolved"]["cum_calls"] == 4
        assert report["baseline"]["champion_score"] == pytest.approx(0.0)
        assert report["evolved"]["champion_score"] == pytest.approx(100.0)
        assert report["gm2_3_gate"]["passed"] is True
        assert report["gm2_3_gate"]["stats"]["p_value"] == pytest.approx(2.0 / 256.0)


def test_run_m2_pipeline_cli_all_dry_run() -> None:
    from m2_hyper_rsi.run_m2_pipeline import run_cli

    with tempfile.TemporaryDirectory(prefix="m2_cli_e2e_") as tdir:
        res = run_cli(
            [
                "--mode",
                "all",
                "--out-dir",
                tdir,
                "--evolve-steps",
                "1",
                "--duel-steps",
                "4",
                "--dry-run",
            ]
        )
        assert res["dry_run"] is True
        assert res["evolve"]["line_count"] <= MAX_META_AGENT_LINES
        assert res["evolve"]["fitness"] > 0.5
        assert res["duel"]["baseline_score"] == pytest.approx(0.0)
        assert res["duel"]["evolved_score"] == pytest.approx(100.0)
        assert res["duel"]["gm2_3_passed"] is True
        assert (Path(tdir) / "m_best_600.py").exists()
        assert (Path(tdir) / "pipeline_summary.json").exists()
        assert (Path(tdir) / "duel" / "duel_report.json").exists()


def test_list_functions_adapter_holdout_guard() -> None:
    from m2_hyper_rsi.list_functions_adapter import ListFunctionsOODAdapter

    with pytest.raises(PermissionError):
        ListFunctionsOODAdapter(split="holdout")
